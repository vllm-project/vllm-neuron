# SPDX-License-Identifier: Apache-2.0
"""Transformers modeling backend for vLLM Neuron.

Serves a Hugging Face ``*ForCausalLM`` with the modeling code of transformers,
as vLLM's Transformers modeling backend does on GPU (``--model-impl
transformers``). transformers builds the model and loads its checkpoint; vLLM
Neuron provides the paged KV cache and the attention over it, through a
function registered in the transformers ``AttentionInterface``. The runner
compiles the whole forward with ``torch.compile``, as for the native models.

Prototype scope:

- decoder-only text models whose attention goes through the
  ``AttentionInterface`` (``model_class.is_backend_compatible()``);
- tensor parallelism from the model's ``base_model_tp_plan`` (``colwise`` and
  ``rowwise`` linear layers; embeddings and LM head stay replicated);
- causal attention, optionally sliding-window, soft-capped, or with attention
  sinks. Segmented prefill (prompt chunks over the cache) runs vLLM Neuron's
  segmented attention, an NKI kernel. Single-step prefill and decode use
  PyTorch ops: the KV cache of a sequence is gathered from its block table on
  each decode step;
- LFM2-style hybrids, whose short-convolution layers keep their state in a
  paged cache too (transformers 5.22.0 or later);
- mixture of experts, with the experts sharded over the ranks.
"""

import contextlib
import logging
import re

import torch
import torch.nn.functional as F
import transformers
from packaging.version import Version
from torch import nn
from transformers import AttentionInterface, AutoModelForCausalLM, PretrainedConfig
from transformers.conversion_mapping import get_model_conversion_mapping
from transformers.core_model_loading import (
    Concatenate,
    MergeModulelist,
    WeightConverter,
    rename_source_key,
)
from transformers.integrations.moe import ExpertsInterface, batched_mm_experts_forward
from vllm.config import (
    CacheConfig,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.distributed.parallel_state import (
    get_tp_group,
    model_parallel_is_initialized,
)

import vllm_neuron.functional as NF
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader, set_weight_loader

logger = logging.getLogger(__name__)

ATTN_IMPLEMENTATION = "neuron_paged"
EXPERTS_IMPLEMENTATION = "neuron"
# The first transformers release whose LFM2 decoder layers pass the attention
# kwargs (and so the paged-state metadata) on to their short convolutions.
MIN_TRANSFORMERS_FOR_SHORT_CONVS = "5.22.0"


def _layer_name(layer_idx: int, kind: str = "self_attn") -> str:
    # The name the runner keys attn_metadata and the KV caches by.
    return f"layers.{layer_idx}.{kind}"


def _layer_metadata(module: nn.Module, metadata: dict | None, kind: str) -> dict:
    """The attention metadata of the layer of ``module``.

    It reaches the module through the kwargs of the model's forward, which some
    decoder layers do not pass on (e.g. Nemotron's).
    """
    if metadata is None:
        raise NotImplementedError(
            f"{type(module).__name__} (layer {module.layer_idx}) received no "
            "attention metadata: its decoder layer does not pass the attention "
            "kwargs on, which the Transformers backend needs."
        )
    return metadata[_layer_name(module.layer_idx, kind)]


class _Probe:
    """The attention metadata of the startup probe forward
    (``TransformersForCausalLM._check_cache_layers``): each cache layer records
    its call, the shapes of its key and value, and its sliding window, instead
    of running."""

    def __init__(self):
        self.calls: list[tuple[int, str, tuple, tuple]] = []
        self.sliding_windows: dict[int, int | None] = {}

    def attention(
        self, module, query, key, value, sliding_window
    ) -> tuple[torch.Tensor, None]:
        self.calls.append(
            (module.layer_idx, "self_attn", tuple(key.shape), tuple(value.shape))
        )
        self.sliding_windows[module.layer_idx] = sliding_window
        _, num_heads, num_tokens, _ = query.shape
        return query.new_zeros(1, num_tokens, num_heads, value.shape[-1]), None

    def conv(self, module, hidden_states) -> torch.Tensor:
        self.calls.append((module.layer_idx, "conv", (), ()))
        return hidden_states


def _write_kv(
    cache: torch.Tensor,
    states: torch.Tensor,
    block_indices: torch.Tensor,
    position_indices: torch.Tensor,
) -> None:
    """Scatter ``states`` [1, H, T, D] into ``cache`` [num_blocks, H, block_size, D]."""
    _, num_heads, num_tokens, head_dim = states.shape
    head_indices = torch.arange(
        num_heads, dtype=torch.long, device=states.device
    ).repeat_interleave(num_tokens)
    cache.index_put_(
        (
            block_indices.repeat(num_heads),
            head_indices,
            position_indices.repeat(num_heads),
        ),
        states[0].reshape(num_heads * num_tokens, head_dim).to(cache.dtype),
    )


def _gather_kv(cache: torch.Tensor, block_table: torch.Tensor) -> torch.Tensor:
    """Gather each sequence's cache: [num_blocks, H, BS, D] -> [R, H, MB * BS, D]."""
    num_seqs, max_blocks = block_table.shape
    _, num_heads, block_size, head_dim = cache.shape
    # Unused entries hold -1 (read-side sentinel): point them at block 0. The
    # attention mask drops their positions.
    block_ids = torch.where(block_table < 0, 0, block_table).reshape(-1).to(torch.long)
    gathered = cache.index_select(0, block_ids)
    return (
        gathered.view(num_seqs, max_blocks, num_heads, block_size, head_dim)
        .permute(0, 2, 1, 3, 4)
        .reshape(num_seqs, num_heads, max_blocks * block_size, head_dim)
    )


def _attend(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    allowed: torch.Tensor,
    scaling: float,
    softcap: float | None,
    sinks: torch.Tensor | None,
) -> torch.Tensor:
    """Masked attention. query [R, Hq, Sq, D], key/value [R, Hkv, Sk, D], allowed [R, Sq, Sk]."""
    num_seqs, num_q_heads, q_len, head_dim = query.shape
    num_kv_heads, kv_len = key.shape[1], key.shape[2]
    # Each KV head attends for its group of query heads at once, rather than
    # K/V being repeated for every query head.
    grouped = query.reshape(num_seqs, num_kv_heads, -1, head_dim)  # [R, Hkv, G * Sq, D]
    scores = torch.matmul(grouped, key.transpose(-1, -2)).float() * scaling
    scores = scores.view(num_seqs, num_q_heads, q_len, kv_len)
    if softcap is not None:
        scores = torch.tanh(scores / softcap) * softcap
    scores = scores.masked_fill(~allowed.unsqueeze(1), torch.finfo(scores.dtype).min)
    if sinks is not None:
        # Per-head sink logit (gpt-oss): takes part in the softmax, adds no value.
        sink = sinks.float().view(1, -1, 1, 1).expand(*scores.shape[:-1], 1)
        probs = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
    else:
        probs = torch.softmax(scores, dim=-1)
    probs = probs.to(value.dtype).view(num_seqs, num_kv_heads, -1, kv_len)
    return torch.matmul(probs, value).view(num_seqs, num_q_heads, q_len, head_dim)


def neuron_paged_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float | None = None,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    softcap: float | None = None,
    s_aux: torch.Tensor | None = None,
    neuron_attn_metadata: dict | None = None,
    neuron_positions: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``AttentionInterface`` function over the vLLM Neuron paged KV cache.

    transformers calls it with the projected, rotated states of all the tokens
    of the step flattened into a batch of one: query [1, Hq, T, D], key and
    value [1, Hkv, T, D]. It writes key and value to the paged cache at the
    step's slots, then attends:

    - prefill (one sequence, no prior cache): vLLM Neuron's flash attention
      kernel, causal over the step's own tokens; the padding the runner
      appends comes last, so no real token sees it;
    - segmented prefill (one sequence, a prompt chunk after those in the
      cache): vLLM Neuron's segmented attention kernel, which reads the cache
      in segments of ``kv_segment_size`` tokens;
    - decode: each sequence attends over its cache, gathered through its block
      table, up to its own position.

    Returns the attention output [1, T, Hq, D].
    """
    if isinstance(neuron_attn_metadata, _Probe):
        return neuron_attn_metadata.attention(module, query, key, value, sliding_window)
    meta = _layer_metadata(module, neuron_attn_metadata, "self_attn")
    _, num_q_heads, num_tokens, head_dim = query.shape
    if scaling is None:
        scaling = head_dim**-0.5

    k_cache, v_cache = module.k_cache, module.v_cache
    block_size = meta["block_size"]
    block_indices, position_indices = paged_slot_indices(
        meta["slot_mapping"], block_size, k_cache.shape[0]
    )
    _write_kv(k_cache, key, block_indices, position_indices)
    _write_kv(v_cache, value, block_indices, position_indices)

    is_decode = meta["max_query_len"] <= meta["decode_token_threshold"]
    if not is_decode and meta.get("kv_segment_size") and softcap is None:
        out = NF.segmented_attention(
            query[0],
            k_cache=k_cache,
            v_cache=v_cache,
            block_tables=meta["block_table_tensor"][:1].to(torch.int32),  # one sequence
            prior_tokens=meta["cached_seq_len"],
            block_size=block_size,
            kv_segment_size=meta["kv_segment_size"],
            scale=scaling,
            sliding_window=sliding_window,
            sink=None if s_aux is None else s_aux.view(-1, 1),
            allow_vector_exp=False,
        )  # [Hq, T, D]
        return out.transpose(0, 1).unsqueeze(0), None

    if not is_decode and not meta.get("kv_segment_size") and softcap is None:
        # Prefill with no prior cache: one sequence. The runner pads after the
        # real tokens, so a causal mask keeps the padding out of the real
        # outputs.
        q, k, v = query[0], key[0].to(query.dtype), value[0].to(query.dtype)
        scale = scaling
        if sliding_window is not None:
            # The kernel needs scale=1.0 with a sliding window: scale Q first.
            q, scale = q * scaling, 1.0
        out = NF.flash_attention(
            q,
            k,
            v,
            scale=scale,
            causal_mask=True,
            sliding_window=sliding_window,
            sink=None if s_aux is None else s_aux.view(-1, 1).to(query.dtype),
            tp_q=True,
            tp_k=True,
            tp_out=False,  # q, k, v and out are all [H, T, D]
            allow_vector_exp=False,
        )  # [Hq, T, D]
        return out.transpose(0, 1).unsqueeze(0), None

    if is_decode or meta.get("kv_segment_size"):
        block_table = meta["block_table_tensor"]
        if not is_decode:
            # A prefill step schedules a single sequence.
            block_table = block_table[:1]
        num_seqs = block_table.shape[0]
        seq_len = num_tokens // num_seqs
        q = query[0].view(num_q_heads, num_seqs, seq_len, head_dim).transpose(0, 1)
        k = _gather_kv(k_cache, block_table).to(query.dtype)
        v = _gather_kv(v_cache, block_table).to(query.dtype)
        q_pos = neuron_positions.view(num_seqs, seq_len, 1)
        k_pos = torch.arange(k.shape[2], device=query.device).view(1, 1, -1)
        if is_decode and meta.get("swa_kv_pos_offset") is not None:
            # A sliding-window decode gets the block table trimmed to the
            # window, which starts swa_kv_pos_offset tokens into the sequence.
            k_pos = k_pos + meta["swa_kv_pos_offset"].view(-1, 1, 1)
    else:
        # Prefill with no prior cache and a softcap, which the kernel lacks.
        num_seqs, seq_len = 1, num_tokens
        q, k, v = query, key, value
        # Causal by token index: the runner pads after the real tokens, and
        # with no prior cache index and position agree on the real tokens.
        q_pos = torch.arange(num_tokens, device=query.device).view(1, -1, 1)
        k_pos = q_pos.view(1, 1, -1)

    allowed = k_pos <= q_pos
    if sliding_window is not None:
        allowed = allowed & (k_pos > q_pos - sliding_window)

    out = _attend(q, k, v, allowed, scaling, softcap, s_aux)  # [R, Hq, S, D]
    out = out.transpose(0, 1).reshape(num_q_heads, num_tokens, head_dim)
    return out.transpose(0, 1).unsqueeze(0), None


AttentionInterface.register(ATTN_IMPLEMENTATION, neuron_paged_attention_forward)


def _is_short_conv(module: nn.Module) -> bool:
    """An LFM2-style gated short convolution: ``in_proj`` -> B, C, x; ``C * conv(B * x)``."""
    return (
        getattr(module, "layer_idx", None) is not None
        and isinstance(getattr(module, "conv", None), nn.Conv1d)
        and isinstance(getattr(module, "in_proj", None), nn.Linear)
        and isinstance(getattr(module, "out_proj", None), nn.Module)
    )


def _conv_state_head_size(width: int, num_entries: int, block_size: int) -> int:
    """Row width of a key-only cache block that holds ``num_entries`` vectors of ``width``.

    A block has ``block_size`` rows. Each vector takes the largest number of
    rows that divides ``width`` and ``block_size`` and still fits ``num_entries``
    vectors per block, so that a block is also a whole number of vectors.
    """
    if block_size < num_entries:
        raise ValueError(
            f"A KV-cache block of {block_size} tokens cannot hold the "
            f"{num_entries} inputs of a short-convolution state."
        )
    rows = max(
        r
        for r in range(1, block_size // num_entries + 1)
        if width % r == 0 and block_size % r == 0
    )
    return width // rows


class _PagedShortConv(nn.Module):
    """An LFM2 short convolution whose state lives in the paged cache.

    The transformers module keeps a per-sequence conv state: the last
    ``kernel_size - 1`` inputs ``B * x`` of the convolution. Here the state goes
    to a key-only paged cache, which vLLM manages like a KV cache, through the
    sequence's block table. Each block keeps ``kernel_size - 1`` entries: the
    input at position ``p`` goes to entry ``p % (kernel_size - 1)`` of the block
    that holds ``p``. That is ``(kernel_size - 1) / block_size`` of the memory
    of a cache with one entry per token.

    A step writes the last ``kernel_size - 1`` tokens of each sequence, which
    its next step reads, and the last ``kernel_size - 1`` positions of each
    block, which a sequence that reuses the full block through the prefix cache
    reads. Each token takes its window (its predecessors and itself) from the
    step's own tokens, and reads from the cache only the positions before the
    step. Those are the last positions written to their block, so no later
    position has replaced them. Prefill, segmented prefill and batched decode
    all take this one path.
    """

    def __init__(self, short_conv: nn.Module):
        super().__init__()
        self.layer_idx = short_conv.layer_idx
        self.in_proj = short_conv.in_proj
        self.conv = short_conv.conv
        self.out_proj = short_conv.out_proj

    def forward(
        self,
        hidden_states: torch.Tensor,
        neuron_attn_metadata: dict | None = None,
        neuron_positions: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if isinstance(neuron_attn_metadata, _Probe):
            return neuron_attn_metadata.conv(self, hidden_states)
        meta = _layer_metadata(self, neuron_attn_metadata, "conv")
        b, c, x = self.in_proj(hidden_states[0]).chunk(3, dim=-1)  # [T, W] each
        bx = b * x
        num_tokens, width = bx.shape
        kernel_size = self.conv.kernel_size[0]
        num_entries = kernel_size - 1

        cache = self.conv_cache  # [num_blocks, 1, block_size, width // rows]
        num_blocks, _, block_size, row_width = cache.shape
        rows = width // row_width  # cache rows per entry
        if num_entries * rows > block_size:
            raise ValueError(
                f"The conv cache was laid out for another block size than {block_size}."
            )
        # Reads take an entry as one row of a view: one indirect copy per token,
        # not one per cache row.
        entries_per_block = block_size // rows
        flat_entries = cache.view(num_blocks * entries_per_block, width)

        block_table = meta["block_table_tensor"]
        slot_mapping = meta["slot_mapping"]
        if meta["max_query_len"] <= meta["decode_token_threshold"]:
            # Decode: the tokens of each sequence are contiguous, one row each.
            seq_len = num_tokens // block_table.shape[0]
        else:
            # A prefill step schedules a single sequence.
            seq_len = num_tokens
        seq = torch.arange(num_tokens, device=bx.device) // seq_len
        positions = neuron_positions.view(-1)
        # First position of the sequence in the step.
        step_start = positions[seq * seq_len]

        # Depthwise causal convolution; tap kernel_size - 1 is the token itself.
        weight = self.conv.weight[:, 0, :].float()  # [W, K]
        out = bx.float() * weight[:, -1]
        for lag in range(1, kernel_size):
            pos = positions - lag
            in_step = torch.cat([bx.new_zeros(lag, width), bx])[:num_tokens]
            safe_pos = pos.clamp(min=0)
            blocks = block_table[seq, safe_pos // block_size].to(torch.long)
            # Unused block-table entries hold -1; their positions are not read.
            blocks = torch.where(blocks < 0, 0, blocks)
            cached = flat_entries.index_select(
                0, blocks * entries_per_block + safe_pos % num_entries
            )
            cached = cached * (pos >= 0).unsqueeze(-1)
            value = torch.where(
                (pos >= step_start).unsqueeze(-1), in_step, cached.to(bx.dtype)
            )
            out = out + value.float() * weight[:, -1 - lag]
        if self.conv.bias is not None:
            out = out + self.conv.bias.float()

        # After the reads, write straight into the cache (a write through the
        # view would copy the whole cache back) each real token that is among
        # the last num_entries of its sequence or of its block. Where both
        # are in one block, the block's are among the sequence's, so no two
        # writes take one entry. One write per token keeps the shape static:
        # the others, and the padding the runner appends after the real tokens
        # (the null block 0, or slot -1), go to slot -1.
        num_seqs = num_tokens // seq_len
        real = (slot_mapping >= block_size) & (slot_mapping < num_blocks * block_size)
        num_real = real.view(num_seqs, seq_len).sum(-1, keepdim=True)
        local = torch.arange(seq_len, device=bx.device)
        last_of_seq = (local >= num_real - num_entries).reshape(-1)
        last_of_block = positions % block_size >= block_size - num_entries
        slots = torch.where(real & (last_of_seq | last_of_block), slot_mapping, -1)
        blocks, _ = paged_slot_indices(slots, block_size, num_blocks)
        entry = positions % num_entries
        row_offsets = torch.arange(rows, device=bx.device)
        _write_kv(
            cache,
            bx.reshape(1, 1, -1, row_width),
            blocks.to(torch.long).repeat_interleave(rows),
            ((entry * rows).unsqueeze(-1) + row_offsets).reshape(-1),
        )
        return self.out_proj(c * out.to(c.dtype)).unsqueeze(0)


def _use_paged_short_convs(model: nn.Module) -> None:
    """Replace the short convolutions of ``model`` with ``_PagedShortConv``."""
    for name, module in list(model.named_modules()):
        if _is_short_conv(module) and not isinstance(module, _PagedShortConv):
            parent_name, _, attr = name.rpartition(".")
            setattr(model.get_submodule(parent_name), attr, _PagedShortConv(module))


def neuron_experts_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """``ExpertsInterface`` function: gathered experts for a few tokens, all experts for many.

    transformers' ``batched_mm`` gathers the weights of each (token, expert)
    pair. That suits a decode step, but at prefill sizes the copies outgrow the
    experts themselves: a 4096-token prefill of LFM2-24B-A2B would gather ~77
    GB per layer at TP 4. Past half the expert count in pairs, every token goes
    through every expert instead, as two dense matmuls, the expert outputs
    scaled by the routing weights (zero for unrouted experts). Both paths have
    static shapes and the choice depends on the token count only, so each
    bucket compiles into a static graph.
    """
    num_tokens, top_k = top_k_index.shape
    num_experts = self.gate_up_proj.shape[0]
    if 2 * num_tokens * top_k <= num_experts:
        return batched_mm_experts_forward(
            self, hidden_states, top_k_index, top_k_weights
        )
    if (
        not self.has_gate
        or self.has_bias
        or self.is_transposed
        # Experts modules only have this attribute since transformers 5.18.
        or getattr(self, "has_post_expert_norm", False)
    ):
        raise NotImplementedError(
            f"{type(self).__name__}: the dense experts path supports gated experts "
            "without bias, transposed weights or post-expert norm"
        )
    # [T, H] x [E * 2I, H] -> [T, E, 2I] -> gate -> [T, E, I]
    gate_up = F.linear(hidden_states, self.gate_up_proj.flatten(0, 1))
    act = self._apply_gate(gate_up.view(num_tokens, num_experts, -1))
    expert_ids = torch.arange(num_experts, device=hidden_states.device)
    routing = (
        (top_k_index.unsqueeze(-1) == expert_ids) * top_k_weights.unsqueeze(-1)
    ).sum(1)  # [T, E]
    act = act * routing.unsqueeze(-1).to(act.dtype)
    # [T, E * I] x [H, E * I] -> [T, H]: the sum over experts is in the matmul.
    down = self.down_proj.transpose(0, 1).flatten(1)
    return F.linear(act.flatten(1), down).to(hidden_states.dtype)


ExpertsInterface.register(EXPERTS_IMPLEMENTATION, neuron_experts_forward)


def _shard_size(size: int, parts: int, what: str) -> int:
    """``size // parts``, refusing a remainder, which the sharding would drop."""
    if size % parts:
        raise NotImplementedError(
            f"Cannot shard {what} evenly over tensor_parallel_size: {size} is not "
            f"a multiple of {parts}."
        )
    return size // parts


# The attribute of a sharded parameter that says which part of the full tensor
# it holds, as (indices, dim): the concatenation along dim of full[index] for
# each index. The weight load takes the same part of the checkpoint tensor.
_SHARD_ATTR = "_neuron_tp_shard"


def _part(ndim: int, dim: int, start: int, stop: int) -> tuple[slice, ...]:
    """The index of ``[start, stop)`` along ``dim`` of an ``ndim``-dim tensor."""
    index = [slice(None)] * ndim
    index[dim] = slice(start, stop)
    return tuple(index)


def _take(tensor, indices: list[tuple[slice, ...]], dim: int) -> torch.Tensor:
    """The concatenation along ``dim`` of ``tensor[index]`` for each index: of a
    tensor, or of a safetensors slice, which reads only those parts."""
    pieces = [tensor[index] for index in indices]
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=dim)


def _shard_param(
    full: torch.Tensor, indices: list[tuple[slice, ...]], dim: int = 0
) -> nn.Parameter:
    """The shard of ``full`` that ``indices`` and ``dim`` select (see ``_take``),
    with the weight loader that takes the same shard of the checkpoint tensor."""
    param = nn.Parameter(_take(full, indices, dim).contiguous(), requires_grad=False)
    setattr(param, _SHARD_ATTR, (indices, dim))
    set_weight_loader(
        param,
        SafetensorsWeightLoader(
            transform=lambda slices, rank: _take(slices[0], indices, dim)
        ),
    )
    return param


def _merged_expert_place(converter: WeightConverter, key: str) -> tuple | None:
    """The (source pattern, expert) of checkpoint ``key`` under ``converter``,
    if it only stacks per-expert tensors (``MergeModulelist(dim=0)``), then
    concatenates the stacks of its source patterns (``Concatenate(dim=1)``),
    as for the experts of Mixtral or Qwen3-MoE; None otherwise."""
    ops = converter.operations
    patterns = converter.source_patterns
    if not ops or not isinstance(ops[0], MergeModulelist) or ops[0].dim != 0:
        return None
    if len(ops) == 1:
        if len(patterns) != 1:
            return None
    elif len(ops) != 2 or not isinstance(ops[1], Concatenate) or ops[1].dim != 1:
        return None
    for i, pattern in enumerate(patterns):
        match = re.search(re.escape(pattern).replace(r"\*", r"(\d+)") + "$", key)
        if match and len(match.groups()) == 1:
            return i, int(match.group(1))
    return None


class _MergedExperts:
    """The tensor that ``_merged_expert_place``'s conversions make of
    per-expert checkpoint slices, ordered by pattern then expert: indexing it
    reads only the parts it selects of each slice."""

    def __init__(self, slices: list, num_patterns: int):
        num_experts = len(slices) // num_patterns
        self._stacks = [
            slices[i * num_experts : (i + 1) * num_experts] for i in range(num_patterns)
        ]

    def __getitem__(self, index: tuple[slice, ...]) -> torch.Tensor:
        experts, rows, *rest = index
        sizes = [stack[0].get_shape()[0] for stack in self._stacks]
        start, stop, step = rows.indices(sum(sizes))
        assert step == 1, index
        pieces, offset = [], 0
        for stack, size in zip(self._stacks, sizes):
            lo, hi = max(start, offset), min(stop, offset + size)
            if lo < hi:
                rows_of_stack = (slice(lo - offset, hi - offset), *rest)
                pieces.append(torch.stack([s[rows_of_stack] for s in stack[experts]]))
            offset += size
        return torch.cat(pieces, dim=1)


def _load_merged_experts(param: nn.Parameter, num_patterns: int) -> None:
    """Give ``param`` the weight loader that stacks its per-expert checkpoint
    tensors (see ``_MergedExperts``), reading its shard only."""
    indices, dim = getattr(
        param, _SHARD_ATTR, ([tuple(slice(None) for _ in param.shape)], 0)
    )
    set_weight_loader(
        param,
        SafetensorsWeightLoader(
            transform=lambda slices, rank: _take(
                _MergedExperts(slices, num_patterns), indices, dim
            )
        ),
    )


class _RowParallelLinear(nn.Module):
    """An ``nn.Linear`` sharded over its input features: all-reduces its output."""

    def __init__(self, linear: nn.Linear, rank: int, tp_size: int, tp_group):
        super().__init__()
        shard = _shard_size(
            linear.in_features, tp_size, "the input features of a row-parallel layer"
        )
        self.weight = _shard_param(
            linear.weight, [_part(2, 1, rank * shard, (rank + 1) * shard)]
        )
        # Added once, after the reduction.
        self.bias = linear.bias
        self.tp_group = tp_group

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.tp_group.all_reduce(F.linear(x, self.weight))
        return out if self.bias is None else out + self.bias


def _shard_colwise(linear: nn.Linear, rank: int, tp_size: int) -> None:
    """Keep this rank's slice of the output features of ``linear``."""
    shard = _shard_size(
        linear.out_features, tp_size, "the output features of a column-parallel layer"
    )
    start, stop = rank * shard, (rank + 1) * shard
    linear.weight = _shard_param(linear.weight, [_part(2, 0, start, stop)])
    if linear.bias is not None:
        linear.bias = _shard_param(linear.bias, [_part(1, 0, start, stop)])
    linear.out_features = shard


class _AllReduceOutput(nn.Module):
    """Sums the partial outputs of a module sharded over its input features.

    Wraps the experts of the ``moe_tp_experts`` style: each rank holds a slice
    of every expert's intermediate features, and the routing-weighted sum over
    experts is linear, so the partial sums only need adding once.
    """

    def __init__(self, module: nn.Module, tp_group):
        super().__init__()
        self.module = module
        self.tp_group = tp_group

    def forward(self, *args, **kwargs) -> torch.Tensor:
        return self.tp_group.all_reduce(self.module(*args, **kwargs))


class _GatherOutput(nn.Module):
    """A column-parallel ``nn.Linear`` whose output is all-gathered on its last
    dim (the ``colwise_gather_output`` style): what comes after it sees all the
    features, e.g. the halves of a fused ``gate_up_proj`` or all the heads.
    It holds the sharded weight and bias under their names in the linear.
    """

    def __init__(self, linear: nn.Linear, tp_group):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.tp_group = tp_group

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.tp_group.all_gather(F.linear(x, self.weight, self.bias), dim=-1)


def _head_sharding(text_config: PretrainedConfig, tp_size: int) -> tuple[int, int]:
    """For attention sharded by heads: the output features of a k/v projection,
    and how many ranks share each KV head."""
    num_heads = text_config.num_attention_heads
    num_kv_heads = getattr(text_config, "num_key_value_heads", None) or num_heads
    head_dim = getattr(text_config, "head_dim", None) or (
        text_config.hidden_size // num_heads
    )
    if num_heads % tp_size:
        raise NotImplementedError(
            f"num_attention_heads={num_heads} is not divisible by "
            f"tensor_parallel_size={tp_size}"
        )
    # With fewer KV heads than ranks, replicate them, as vLLM does: each rank
    # keeps the KV head its query heads attend with.
    kv_replicas = 1
    if num_kv_heads % tp_size:
        if tp_size % num_kv_heads:
            raise NotImplementedError(
                f"num_key_value_heads={num_kv_heads} and "
                f"tensor_parallel_size={tp_size} must divide one another"
            )
        kv_replicas = tp_size // num_kv_heads
    return num_kv_heads * head_dim, kv_replicas


def _shard_expert_param(
    module: nn.Module, attr: str, style: str, rank: int, tp_size: int
) -> None:
    """Shard the 3D expert parameter ``module.<attr>``, [E, out, in] (or [E, in, out])."""
    param = getattr(module, attr)
    if param.dim() != 3:
        raise NotImplementedError(
            f"Tensor-parallel style {style!r} of {attr} {param.shape}"
        )
    transposed = getattr(module, "is_transposed", False)
    out_dim, in_dim = (2, 1) if transposed else (1, 2)
    # A packed [gate; up] parameter splits each half (or each gate/up pair).
    parts = tp_size * (2 if style == "packed_colwise" else 1)
    dim = in_dim if style == "rowwise" else out_dim
    size = _shard_size(param.shape[dim], parts, f"{attr} {tuple(param.shape)}")
    if style == "packed_colwise" and getattr(module, "is_concatenated", True):
        # [gate; up]: keep this rank's slice of each half.
        half = param.shape[dim] // 2
        indices = [
            _part(3, dim, h * half + rank * size, h * half + (rank + 1) * size)
            for h in range(2)
        ]
    elif style in ("rowwise", "colwise", "packed_colwise"):
        # Interleaved [gate0, up0, gate1, up1, ...] slices like colwise.
        size = param.shape[dim] // tp_size
        indices = [_part(3, dim, rank * size, (rank + 1) * size)]
    else:
        raise NotImplementedError(f"Tensor-parallel style {style!r} of {attr}")
    setattr(module, attr, _shard_param(param, indices, dim))


def _shard_for_tensor_parallel(model: nn.Module, tp_group) -> None:
    """Shard ``model`` in place following its ``base_model_tp_plan``.

    The attention of transformers models reshapes its projections with
    ``view(..., -1, head_dim)``, so sharding the q/k/v projections by heads is
    enough for it to run on the local heads. Where the plan gathers them
    (``colwise_gather_output``), the attention runs all the heads on every rank.
    """
    rank, tp_size = tp_group.rank_in_group, tp_group.world_size
    text_config = model.config.get_text_config()
    head_sharding = None  # set at the first projection sharded by heads
    # vLLM replaces some transformers config classes with its own (e.g.
    # lfm2_moe), which carry no plan: fall back to the model's config class.
    tp_plan = (
        getattr(text_config, "base_model_tp_plan", None)
        or getattr(model.base_model.config_class, "base_model_tp_plan", None)
        or {}
    )
    if not tp_plan:
        raise NotImplementedError(
            f"{type(model).__name__} has no base_model_tp_plan: tensor parallelism "
            "is not supported for it"
        )
    patterns = [
        (re.compile("^" + re.escape(key).replace(r"\*", r"\d+") + "$"), style)
        for key, style in tp_plan.items()
    ]
    base_model = model.base_model
    # Plan entries can name parameters: the 3D weights of fused experts.
    for name, _ in list(base_model.named_parameters()):
        style = next((s for p, s in patterns if p.match(name)), None)
        if style is not None:
            module_name, _, attr = name.rpartition(".")
            module = base_model.get_submodule(module_name)
            _shard_expert_param(module, attr, style, rank, tp_size)
    for name, module in list(base_model.named_modules()):
        style = next((s for p, s in patterns if p.match(name)), None)
        # Replicated modules (e.g. Qwen3's per-head q/k norms) need no change
        # for inference: the gradient all-reduce only matters in training.
        if style is None or style == "replicated_with_grad_allreduce":
            continue
        if isinstance(module, nn.Embedding):
            # The embedding stays replicated, and so does a tied LM head
            # (transformers 5.17 to 5.19 plan "embedding_rowwise" for it).
            continue
        if style == "moe_tp_experts":
            if getattr(module, "has_bias", False):
                raise NotImplementedError(f"Tensor-parallel experts with bias ({name})")
            parent_name, _, attr = name.rpartition(".")
            parent = base_model.get_submodule(parent_name)
            setattr(parent, attr, _AllReduceOutput(module, tp_group))
            continue
        if not isinstance(module, nn.Linear) or style not in (
            "colwise",
            "rowwise",
            "colwise_gather_output",
            "rowwise_split_input",
        ):
            raise NotImplementedError(
                f"Tensor-parallel style {style!r} of {name} ({type(module).__name__})"
            )
        if style == "rowwise_split_input":
            # Its input is whole on every rank (a colwise_gather_output comes
            # before it): it stays replicated.
            continue
        parent_name, _, attr = name.rpartition(".")
        parent = base_model.get_submodule(parent_name)
        if style == "rowwise":
            setattr(parent, attr, _RowParallelLinear(module, rank, tp_size, tp_group))
        elif style == "colwise_gather_output":
            _shard_colwise(module, rank, tp_size)
            setattr(parent, attr, _GatherOutput(module, tp_group))
        elif type(parent).__name__.endswith("Attention"):
            if head_sharding is None:
                head_sharding = _head_sharding(text_config, tp_size)
            kv_features, kv_replicas = head_sharding
            if kv_replicas > 1 and module.out_features == kv_features:
                # A k/v projection: keep the one KV head of this rank.
                _shard_colwise(module, rank // kv_replicas, tp_size // kv_replicas)
            else:
                _shard_colwise(module, rank, tp_size)
        else:
            _shard_colwise(module, rank, tp_size)


def _shard_lm_head(model: nn.Module, tp_group) -> bool:
    """Shard the LM head over the vocabulary, as the native models do: each
    rank computes the logits of its vocabulary shard, and the sampler works on
    the shards (``Sampler(process_group=...)``). The logit transforms of the
    transformers models after the head (``final_logit_softcapping``,
    ``logit_scale``, ``logits_scaling``) are elementwise, so they apply to the
    shards as they are. False, and the head stays whole, if the vocabulary
    does not divide by the ranks.
    """
    head = model.get_output_embeddings()  # an nn.Linear (checked in __init__)
    if head.out_features % tp_group.world_size:
        return False
    # A tied head gets its own shard of the embedding, which stays whole.
    _shard_colwise(head, tp_group.rank_in_group, tp_group.world_size)
    return True


@contextlib.contextmanager
def _weights_on_meta():
    """Builds modules on the CPU, but puts each parameter and persistent buffer
    they register (what the checkpoint holds) on the meta device.

    Under the runner's meta device, the non-persistent buffers of a model (e.g.
    the rotary ``inv_freq``), which no checkpoint holds, would be meta too.
    Built on the CPU they hold their values, while the weights take no memory
    until they load.
    """
    register_parameter = nn.Module.register_parameter
    register_buffer = nn.Module.register_buffer

    def parameter_on_meta(module, name, param):
        if param is not None and param.device.type != "meta":
            param = nn.Parameter(param.to("meta"), requires_grad=param.requires_grad)
        register_parameter(module, name, param)

    def buffer_on_meta(module, name, tensor, persistent=True):
        if persistent and tensor is not None:
            tensor = tensor.to("meta")
        register_buffer(module, name, tensor, persistent)

    nn.Module.register_parameter = parameter_on_meta
    nn.Module.register_buffer = buffer_on_meta
    try:
        with torch.device("cpu"):
            yield
    finally:
        nn.Module.register_parameter = register_parameter
        nn.Module.register_buffer = register_buffer


def _tp_group():
    """vLLM's tensor-parallel group, or None outside a vLLM worker (one rank)."""
    return get_tp_group() if model_parallel_is_initialized() else None


def _unwrapped_name(name: str, wrapped: list[str]) -> str:
    """The name in the transformers model of a parameter of ``model``, where the
    modules at the paths ``wrapped`` went into an ``_AllReduceOutput``."""
    for path in wrapped:
        if name.startswith(path + ".module."):
            return path + name[len(path) + len(".module") :]
    return name


def _model_dtype(hf_config: PretrainedConfig) -> torch.dtype:
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is not None and isinstance(
        vllm_config.model_config.dtype, torch.dtype
    ):
        return vllm_config.model_config.dtype
    dtype = getattr(hf_config, "dtype", None)
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    return dtype if dtype in (torch.bfloat16, torch.float16) else torch.bfloat16


def _model_kwargs(hf_config: PretrainedConfig) -> dict:
    """The implementation kwargs of ``from_config`` and ``from_pretrained``."""
    kwargs = {"attn_implementation": ATTN_IMPLEMENTATION}
    text_config = hf_config.get_text_config()
    num_experts = next(
        (
            getattr(text_config, name)
            for name in ("num_experts", "num_local_experts", "n_routed_experts")
            if getattr(text_config, name, None)
        ),
        0,
    )
    if num_experts:
        # Mixture of experts: unlike the default grouped_mm (and its eager
        # fallback), neuron_experts_forward has shapes that do not depend on
        # the routing, so it compiles into a static graph.
        kwargs["experts_implementation"] = EXPERTS_IMPLEMENTATION
    return kwargs


def _remote_code_kwargs(hf_config: PretrainedConfig) -> dict:
    """vLLM's ``--trust-remote-code`` and ``--code-revision``, for a checkpoint
    whose ``auto_map`` points ``AutoModelForCausalLM`` at its own modeling code.

    ``code_revision`` goes only with trusted code: transformers hands it to the
    model constructor when it builds its own implementation instead.
    """
    vllm_config = get_current_vllm_config_or_none()
    model_config = vllm_config.model_config if vllm_config is not None else None
    class_ref = (getattr(hf_config, "auto_map", None) or {}).get("AutoModelForCausalLM")
    if model_config is None or class_ref is None:
        return {}
    if not model_config.trust_remote_code:
        return {"trust_remote_code": False}
    code_revision = model_config.code_revision
    # "<repo>--<module>.<class>" names the repository of the code, by default
    # the model's own.
    same_repo = "--" not in class_ref or class_ref.split("--")[0] == model_config.model
    if code_revision is None and same_repo:
        # Pin the model's own code to the model's revision, as from_pretrained does.
        code_revision = model_config.revision
    return {"trust_remote_code": True, "code_revision": code_revision}


# The layer types the paged attention (and the paged short conv) serve.
# Another type (linear attention, CCA, Mamba...) keeps a state that the
# backend has no cache for.
_LAYER_TYPES = frozenset({"full_attention", "sliding_attention", "conv"})


def _check_layer_types(hf_config: PretrainedConfig, max_model_len: int | None):
    """Refuse a config whose ``layer_types`` the backend would serve wrongly."""
    layer_types = set(getattr(hf_config, "layer_types", None) or ())
    unknown = layer_types - _LAYER_TYPES - {"chunked_attention"}
    if unknown:
        raise NotImplementedError(
            "The Transformers backend cannot serve layer types "
            f"{sorted(unknown)} of {hf_config.model_type}."
        )
    chunk = getattr(hf_config, "attention_chunk_size", None)
    if "chunked_attention" in layer_types and (
        max_model_len is None or chunk is None or max_model_len > chunk
    ):
        # The paged attention sees the whole context, not the current chunk.
        raise NotImplementedError(
            "The Transformers backend serves chunked attention only up to "
            f"attention_chunk_size ({chunk}); set --max-model-len to at most "
            f"that (max_model_len={max_model_len})."
        )


class TransformersForCausalLM(nn.Module):
    """A transformers ``*ForCausalLM`` behind the vLLM Neuron runner interface."""

    def __init__(
        self,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None,
        cache_config: CacheConfig | None = None,
    ):
        super().__init__()
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is not None:
            dcp_size = vllm_config.parallel_config.decode_context_parallel_size
            if dcp_size > 1:
                # Each rank would hold only its share of a sequence's KV blocks,
                # which the attention would read as the whole sequence.
                raise NotImplementedError(
                    "The Transformers backend does not support decode context "
                    f"parallelism (decode_context_parallel_size={dcp_size})."
                )
            cache_dtype = str(vllm_config.cache_config.cache_dtype)
            if cache_dtype.startswith("fp8"):
                # The attention writes K/V with a plain cast, and applies no
                # scale.
                raise NotImplementedError(
                    "The Transformers backend does not support an FP8 KV cache "
                    f"(kv_cache_dtype={cache_dtype!r}); use --kv-cache-dtype auto."
                )
        max_model_len = vllm_config.model_config.max_model_len if vllm_config else None
        _check_layer_types(hf_config, max_model_len)
        if getattr(hf_config, "is_decoder", False):
            # An encoder run as a decoder (BERT-style): its output is wrong on
            # the backend, for example Roberta-style ones number their
            # positions from pad_token_id + 1.
            raise NotImplementedError(
                f"The Transformers backend cannot serve {hf_config.model_type} "
                "as a decoder (is_decoder=True)."
            )
        self.config = hf_config
        self.neuron_config = neuron_config
        # Its block size lays out the short-convolution state. The platform
        # settles it after the model is built (update_block_size_for_backend),
        # so get_kv_spec reads it, not this constructor.
        self.cache_config = cache_config
        # The dtype is read back from self.model rather than kept as an
        # attribute: Dynamo's precompile cache replaces, by object id, every
        # non-tensor module attribute it does not guard on, and a torch.dtype
        # singleton then corrupts the dtype of every tensor it serializes.
        on_meta = torch.get_default_device().type == "meta"  # the runner's
        with _weights_on_meta() if on_meta else contextlib.nullcontext():
            self.model = AutoModelForCausalLM.from_config(
                hf_config,
                **_remote_code_kwargs(hf_config),
                **_model_kwargs(hf_config),
                dtype=_model_dtype(hf_config),
            )
        if not self.model.is_backend_compatible():
            # Its attention would not run over the paged KV cache.
            raise ValueError(
                f"{type(self.model).__name__} does not support custom attention "
                "functions, which the Transformers backend needs."
            )
        if any(_is_short_conv(m) for m in self.model.modules()) and Version(
            transformers.__version__
        ) < Version(MIN_TRANSFORMERS_FOR_SHORT_CONVS):
            raise NotImplementedError(
                f"{type(self.model).__name__} has short-convolution layers, which "
                "the Transformers backend supports from transformers "
                f"{MIN_TRANSFORMERS_FOR_SHORT_CONVS} (installed: "
                f"{transformers.__version__})."
            )
        head = self.model.get_output_embeddings()
        if not isinstance(head, nn.Linear) or not any(
            child is head for child in self.model.children()
        ):
            # BERT-style models wrap it in a head module (see is_decoder above).
            raise NotImplementedError(
                f"The Transformers backend cannot serve {type(self.model).__name__}"
                ": its output embeddings are not an nn.Linear on the model itself."
            )
        # The module structure is final from here, before any weight loads:
        # the runner compiles it on the CPU without loading the weights
        # (VLLM_NEURON_CPU_COMPILE).
        _use_paged_short_convs(self.model)
        self.model.eval()
        # Before the sharding, whose collectives the probe would run.
        self._check_cache_layers()
        tp_group = _tp_group()
        self._vocab_parallel = False
        if tp_group is not None and tp_group.world_size > 1:
            _shard_for_tensor_parallel(self.model, tp_group)
            self._vocab_parallel = _shard_lm_head(self.model, tp_group)
        self._tp = tp_group

        ods_config = neuron_config.on_device_sampling_config if neuron_config else None
        self.sampler = (
            Sampler(
                ods_config,
                process_group=tp_group.device_group if self._vocab_parallel else None,
            )
            if ods_config is not None
            else None
        )
        self._gather_logits = neuron_config is not None and (
            neuron_config.max_logprobs != 0
            or neuron_config.debug_logits_dir is not None
        )

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ):
        return cls(hf_config, neuron_config, get_current_vllm_config().cache_config)

    def _cache_layers(self) -> dict[int, nn.Module]:
        """The modules that keep a paged cache, by layer index: one per decoder
        layer, either an attention or a short convolution."""
        layers = {}
        for module in self.model.modules():
            layer_idx = getattr(module, "layer_idx", None)
            if layer_idx is not None and (
                type(module).__name__.endswith("Attention") or _is_short_conv(module)
            ):
                layers[layer_idx] = module
        num_layers = self.config.get_text_config().num_hidden_layers
        if sorted(layers) != list(range(num_layers)):
            raise ValueError(
                f"Found attention or short-conv layers {sorted(layers)} in "
                f"{type(self.model).__name__}, expected one per decoder layer "
                f"(0..{num_layers - 1})."
            )
        return layers

    def _check_cache_layers(self) -> None:
        """Refuse a model whose cache layers do not run as the KV spec says.

        ``_cache_layers`` finds them by name, and ``get_kv_spec`` reads their
        heads off ``k_proj``. One forward of two tokens, on the meta device
        under the runner, checks that each calls the attention function (or is
        a short convolution) once per step, with the KV heads and head size of
        its ``LayerSpec``: e.g. a linear attention, which keeps its own state,
        does not call it; an MLA's key and value have different head sizes.
        """
        probe = _Probe()
        self._sliding_windows = probe.sliding_windows  # read by get_kv_spec
        device = self.model.get_input_embeddings().weight.device
        positions = torch.arange(2, device=device)
        with torch.no_grad():
            self.model(
                input_ids=torch.zeros(1, 2, dtype=torch.long, device=device),
                position_ids=positions.unsqueeze(0),
                use_cache=False,
                logits_to_keep=1,
                neuron_attn_metadata=probe,
                neuron_positions=positions,
            )
        specs = {spec.name: spec for spec in self.get_kv_spec().layers}
        calls = {}
        problems = []
        for layer_idx, kind, key_shape, value_shape in probe.calls:
            name = _layer_name(layer_idx, kind)
            calls[name] = calls.get(name, 0) + 1
            spec = specs.get(name)
            if spec is None or kind == "conv":
                continue
            _, num_kv_heads, _, head_size = key_shape
            if value_shape != key_shape:
                problems.append(
                    f"{name}: key {key_shape} and value {value_shape} differ in "
                    "shape (e.g. MLA), which the paged KV cache does not support"
                )
            elif (num_kv_heads, head_size) != (spec.num_kv_heads, spec.head_size):
                problems.append(
                    f"{name}: {num_kv_heads} KV heads of size {head_size}, but "
                    f"the KV spec has {spec.num_kv_heads} of size {spec.head_size}"
                )
        for name in specs:
            if calls.get(name, 0) != 1:
                problems.append(
                    f"{name}: runs the paged attention {calls.get(name, 0)} times "
                    "a step, not once (e.g. a linear attention, which keeps its "
                    "own state)"
                )
        problems += [f"{name}: has no KV cache" for name in calls if name not in specs]
        if problems:
            raise NotImplementedError(
                f"The Transformers backend cannot serve {type(self.model).__name__}: "
                + "; ".join(problems)
            )

    def get_kv_spec(self) -> KVSpec:
        text_config = self.config.get_text_config()
        block_size = self.cache_config.block_size if self.cache_config else 32
        layers = []
        for layer_idx, module in sorted(self._cache_layers().items()):
            if _is_short_conv(module):
                # Key-only: the last kernel_size - 1 convolution inputs B * x
                # per block (see _PagedShortConv).
                head_size = _conv_state_head_size(
                    module.conv.in_channels, module.conv.kernel_size[0] - 1, block_size
                )
                layers.append(
                    LayerSpec(
                        name=_layer_name(layer_idx, "conv"),
                        num_kv_heads=1,
                        head_size=head_size,
                        dtype=self.model.dtype,
                        key_only=True,
                    )
                )
                continue
            head_dim = getattr(module, "head_dim", None) or (
                text_config.hidden_size // text_config.num_attention_heads
            )
            k_proj = getattr(module, "k_proj", None)
            if isinstance(k_proj, nn.Linear):
                num_kv_heads = k_proj.out_features // head_dim
            else:
                num_kv_heads = getattr(text_config, "num_key_value_heads", None) or (
                    text_config.num_attention_heads
                )
            layers.append(
                LayerSpec(
                    name=_layer_name(layer_idx),
                    num_kv_heads=num_kv_heads,
                    head_size=head_dim,
                    dtype=self.model.dtype,
                    # A window-sized cache: the runner frees the blocks behind
                    # the window, and trims the decode block table to it.
                    sliding_window_size=self._sliding_windows.get(layer_idx),
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        for layer_idx, module in self._cache_layers().items():
            if _is_short_conv(module):
                (module.conv_cache,) = kv_caches[_layer_name(layer_idx, "conv")]
            else:
                module.k_cache, module.v_cache = kv_caches[_layer_name(layer_idx)]
                if module.k_cache.dim() != 4:
                    raise NotImplementedError(
                        "The Transformers backend does not support the packed FP8 "
                        "KV cache (neuron_config fp8_packed_kv)."
                    )

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load each rank's shards of the checkpoint.

        Where each weight of the model is a checkpoint tensor under the key
        renames of transformers, the ranks read the safetensors files through
        the OS page cache, each file once per host, and each rank takes its
        shards only (``load_sharded_pipelined``), as the native models do.
        Per-expert checkpoint tensors that transformers stacks are stacked
        the same way, from each rank's shards. Otherwise (another weight
        conversion, a pinned revision, remote code),
        transformers loads the whole checkpoint on each rank, which keeps its
        shards.
        """
        vllm_config = get_current_vllm_config_or_none()
        model_config = vllm_config.model_config if vllm_config is not None else None
        revision = model_config.revision if model_config is not None else None
        if revision in (None, "main") and not _remote_code_kwargs(self.config):
            # SafetensorsCheckpoint reads the default revision only.
            checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
            if self._load_sharded(checkpoint, device):
                return
        logger.info(
            "Loading the whole checkpoint %s on each rank with transformers",
            checkpoint_path,
        )
        # transformers loads the checkpoint, with its own key renames and
        # weight conversions; the runner moves the model to the device after.
        full_model = AutoModelForCausalLM.from_pretrained(
            checkpoint_path,
            config=self.config,
            **_remote_code_kwargs(self.config),
            **_model_kwargs(self.config),
            dtype=self.model.dtype,
            cache_dir=cache_dir,
            # The runner passes no revision: load the one the config came from.
            revision=revision,
        )
        self._load_from_full_model(full_model)

    def _checkpoint_keys(self, checkpoint: SafetensorsCheckpoint) -> dict | None:
        """The checkpoint key of each parameter and persistent buffer of
        ``self.model``, under the key renames of transformers, or the list of
        per-expert keys that it stacks (with the weight loader that does, see
        ``_load_merged_experts``); None if one is not a checkpoint tensor, or
        takes another conversion."""
        wrapped = [
            path
            for path, module in self.model.named_modules()
            if isinstance(module, _AllReduceOutput)
        ]
        # named_parameters lists a tied weight once: tie_weights restores it.
        names = [n for n, _ in self.model.named_parameters()]
        all_params = dict(self.model.named_parameters(remove_duplicate=False))
        names += [n for n in self.model.state_dict() if n not in all_params]
        by_hf_name = {_unwrapped_name(n, wrapped): n for n in names}
        transforms = get_model_conversion_mapping(self.model)
        converters = [t for t in transforms if isinstance(t, WeightConverter)]
        renamings = [t for t in transforms if not isinstance(t, WeightConverter)]
        keys = {}
        merged = {}  # name -> (number of source patterns, {(pattern, expert): key})
        for key in checkpoint.get_tensor_names():
            hf_name, source_pattern = rename_source_key(
                key,
                renamings,
                converters,
                self.model.base_model_prefix,
                dict.fromkeys(by_hf_name, True),
            )
            if hf_name not in by_hf_name:
                continue
            name = by_hf_name[hf_name]
            if source_pattern is None:
                keys[name] = key
                continue
            converter = next(
                c for c in converters if source_pattern in c.source_patterns
            )
            place = _merged_expert_place(converter, key)
            if place is None or name not in all_params:
                return None
            _, parts = merged.setdefault(name, (len(converter.source_patterns), {}))
            parts[place] = key
        for name, (num_patterns, parts) in merged.items():
            num_experts = len(parts) // num_patterns
            order = [(p, e) for p in range(num_patterns) for e in range(num_experts)]
            if sorted(parts) != order:
                return None  # an expert missing
            keys[name] = [parts[place] for place in order]
            _load_merged_experts(all_params[name], num_patterns)
        if self._vocab_parallel and self.config.get_text_config().tie_word_embeddings:
            # The sharded head no longer shares the embedding parameter: it
            # loads its shard of the embedding tensor.
            head, embed = self._head_and_embedding_names()
            if embed in keys:
                keys.setdefault(head, keys[embed])
        missing = [n for n in names if n not in keys]
        if missing:
            logger.info("Weights not found in the checkpoint: %s", missing[:5])
            return None
        return keys

    def _load_sharded(self, checkpoint: SafetensorsCheckpoint, device) -> bool:
        """Load through ``load_sharded_pipelined``; False if the checkpoint
        keys do not map to the weights (see ``_checkpoint_keys``)."""
        if checkpoint.is_dummy:
            keys = {}  # random weights: nothing is read
        else:
            keys = self._checkpoint_keys(checkpoint)
            if keys is None:
                return False
        tp_group = _tp_group()
        rank, world_size = (
            (tp_group.rank_in_group, tp_group.world_size) if tp_group else (0, 1)
        )
        result = checkpoint.load_sharded_pipelined(
            rank, world_size, self.model, keys, device
        )
        state = dict(result.state_dict)
        params = dict(self.model.named_parameters(remove_duplicate=False))
        for name, buffer in self.model.state_dict(keep_vars=True).items():
            if name in params:
                continue
            # A persistent buffer (e.g. LFM2-MoE's expert_bias).
            if checkpoint.is_dummy:
                state[name] = torch.zeros_like(buffer, device="cpu")
            else:
                state[name] = checkpoint.get_tensor(keys[name]).to(buffer.dtype)
        self.model.load_state_dict(state, strict=False, assign=True)
        self._tie_weights()
        return True

    def _load_from_full_model(self, full_model: nn.Module) -> None:
        """Load the weights of ``full_model`` (unsharded) into ``self.model``,
        each sharded parameter taking its part (``_SHARD_ATTR``)."""
        full_state = full_model.state_dict()
        wrapped = [
            path
            for path, module in self.model.named_modules()
            if isinstance(module, _AllReduceOutput)
        ]
        state = {}
        for name, tensor in self.model.state_dict(keep_vars=True).items():
            value = full_state[_unwrapped_name(name, wrapped)]
            shard = getattr(tensor, _SHARD_ATTR, None)
            state[name] = value if shard is None else _take(value, *shard).contiguous()
        self.model.load_state_dict(state, assign=True)
        self._tie_weights()

    def _head_and_embedding_names(self) -> tuple[str, str]:
        """The names of the LM head and input embedding weights."""
        head = self.model.get_output_embeddings()
        embed = self.model.get_input_embeddings()
        names = {id(m): n for n, m in self.model.named_modules()}
        return f"{names[id(head)]}.weight", f"{names[id(embed)]}.weight"

    def _tie_weights(self) -> None:
        # A vocabulary-parallel head holds its shard of a tied embedding:
        # tie_weights would put the whole embedding back in its place.
        if not self._vocab_parallel:
            self.model.tie_weights()

    def _full_vocab(self, logits: torch.Tensor) -> torch.Tensor:
        """The logits of the whole vocabulary, from those of this rank's shard."""
        return self._tp.all_gather(logits, dim=-1) if self._vocab_parallel else logits

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ):
        if spec_decode_metadata is not None:
            raise NotImplementedError("Speculative decoding is not supported yet.")
        positions = positions.to(torch.long)
        if inputs_embeds is not None and is_token_ids is not None:
            # Prompt embeddings replace the embeddings of the tokens that
            # is_token_ids marks False.
            embeds = NF.merge_prompt_embeds(
                self.model.get_input_embeddings()(input_ids),
                inputs_embeds,
                is_token_ids,
            )
            model_inputs = {"inputs_embeds": embeds.unsqueeze(0)}
        else:
            model_inputs = {"input_ids": input_ids.unsqueeze(0)}
        output = self.model(
            **model_inputs,
            position_ids=positions.unsqueeze(0),
            use_cache=False,
            logits_to_keep=sampling_positions,
            neuron_attn_metadata=attn_metadata,
            neuron_positions=positions,
        )
        # [num_reqs, vocab_size], or this rank's vocabulary shard.
        logits = output.logits[0]
        if self.sampler is None:
            return self._full_vocab(logits)
        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        return sampled_tokens, self._full_vocab(logits) if self._gather_logits else None
