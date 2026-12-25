# SPDX-License-Identifier: Apache-2.0
"""Qwen4-Exp MTP (multi-token prediction) draft module.

The checkpoint's ``mtp.*`` block (``mtp_num_hidden_layers = 1``): the target's pre-final-mixer multi stream
``[..., hc * H]`` at position ``t`` and the embedding of the token at ``t + 1`` are fused as
``fc_hidden(pre_fc_norm_hidden(streams))`` on every stream plus ``fc_embedding(pre_fc_norm_embedding(embed))``, then
one full-attention hyper-connection decoder layer (MoE MLP, no PLE) with its own KV, then ``hyper_connection_mixer``
and the target's LM head. The layer's output streams feed the next draft step. Follows upstream vLLM
``vllm/models/qwen4_exp/nvidia/mtp.py`` (``pre_fc_norm_hidden`` normalizes the whole ``hc * H`` vector once).

The embedding and LM head are the target's (``mtp_use_dedicated_embeddings = False``): the V2 MTP speculator calls
:meth:`Qwen4ExpMTP.alias_target_head` (``vllm_neuron.model.interfaces.MTPDraftModel``). The decoder layer is this
package's :class:`Qwen4ExpDecoderLayer` built as layer ``num_hidden_layers`` with type full attention, so its
tensor-parallel split (attention group, experts, shared expert) is the target's.
"""

from __future__ import annotations

import copy
import os

import torch
from torch import nn

from .config import FULL_ATTENTION, Qwen4ExpConfig
from .layers import Qwen4ExpDecoderLayer, Qwen4ExpGatedResidual, Qwen4ExpRMSNorm, _hcs_tag
from .parallel import all_gather_last, shard_pieces, sharded_lookup
from .v2 import _MTP_IDX_IN_TARGET

MTP_PREFIX = "mtp."


def compute_slot_mapping(positions: torch.Tensor, block_table_tensor: torch.Tensor, block_size: int) -> torch.Tensor:
    """KV cache slot of each position: ``block_id * block_size + position % block_size``.

    A position whose block number is past the end of the table, or whose block id is the inactive-block sentinel
    (-1), maps to PAD_SLOT_ID (-1), so its KV write is dropped. (A copy of the helper of the shared EAGLE3 draft.)
    """
    block_numbers = positions // block_size
    num_cols = block_table_tensor.shape[1]
    in_table = block_numbers < num_cols
    safe_block_numbers = torch.clamp(block_numbers, max=num_cols - 1)
    block_ids = block_table_tensor.gather(dim=1, index=safe_block_numbers.view(-1, 1)).view(-1)
    slot = block_ids * block_size + (positions % block_size)
    return torch.where((block_ids < 0) | ~in_table.view(-1), torch.full_like(slot, -1), slot)


def _select_rows(x: torch.Tensor, idx: torch.Tensor, one_token_rows: bool) -> torch.Tensor:
    """``torch.index_select(x, 0, idx)`` of ``x`` [t, W].

    In a draft graph with one token per row and W / 128 a power of two, neuronx-cc does not compile this gather
    (NCC_IBCG901). The same rows gathered from the [t, W / 128, 128] view compile and give the same values.
    """
    t, w = x.shape
    k = w // 128
    if one_token_rows and w % 128 == 0 and k > 0 and k & (k - 1) == 0:
        return torch.index_select(x.reshape(t, k, 128), 0, idx).reshape(idx.shape[0], w)
    return torch.index_select(x, 0, idx)


# The MTP draft argmax over the vocab shards. An all-gather of the [rows, vocab / W] logits and an argmax over
# [rows, vocab] is slow on GpSimd. Thus each rank takes the argmax over its own shard, and the ranks all-gather one
# (max value, local index) pair per row, packed as fp32 (bf16 / fp16 / fp32 values and indices < 2**24 are exact in
# fp32), in one all-gather of [rows, 2]. The first rank (in the gather's order = vocab order) with the largest value
# wins, with its local index. That is the same token as argmax over the whole vector (largest value, ties to the
# lowest index; NaN counts as the largest): the shards are contiguous in rank order, so the first winning shard holds
# the lowest winning index.
def sharded_argmax(logits: torch.Tensor, tp) -> torch.Tensor:
    """argmax(-1) of ``logits`` [..., n] all-gathered over ``tp`` (vocab shard of n per rank), as int64 ``[...]``."""
    n = logits.shape[-1]
    if n * max(tp.size, 1) > 2**24:
        raise ValueError(f"sharded_argmax: vocab {n} x {tp.size} indices are not exact in fp32. Use a vocab below 2**24.")
    loc = logits.argmax(-1, keepdim=True)  # [..., 1]
    val = logits.gather(-1, loc)  # the value at loc itself (so ties / NaN compare across ranks as argmax saw them)
    pair = torch.cat([val.to(torch.float32), loc.to(torch.float32)], dim=-1)  # [..., 2]
    g = all_gather_last(pair, tp)  # [..., 2 * W], rank r at columns 2r, 2r + 1
    g = g.reshape(*g.shape[:-1], g.shape[-1] // 2, 2)  # (reshape: the gathered tensor need not be contiguous)
    r = g[..., 0].argmax(-1, keepdim=True)  # [..., 1]: the first rank with the largest value
    idx = g[..., 1].gather(-1, r)
    return (r * n + idx.to(torch.int64)).squeeze(-1)


class Qwen4ExpMTP(nn.Module):
    # MTPDraftModel: the draft owns no copy of the target's embedding table and LM head.
    shared_target_weights: tuple[str, ...] = ()
    num_speculative_tokens: int = 1
    kv_fill_only: bool = False

    def __init__(self, config: Qwen4ExpConfig):
        super().__init__()
        if config.num_mtp_layers > 1:  # the checkpoint's mtp_num_hidden_layers (served: all of them)
            raise ValueError(f"Qwen4-Exp MTP supports one MTP layer only (the checkpoint has {config.num_mtp_layers}). "
                             "Use a checkpoint with mtp_num_hidden_layers = 1.")
        self.config = config
        h, hc = config.hidden_size, config.hc_count
        self.hidden, self.hc = h, hc
        layer_config = copy.copy(config)
        layer_config.layer_types = list(config.layer_types) + [FULL_ATTENTION]
        self.layer_idx = config.num_hidden_layers
        self.fc_embedding = nn.Linear(h, h, bias=False)
        self.fc_hidden = nn.Linear(h, h, bias=False)
        self.pre_fc_norm_embedding = Qwen4ExpRMSNorm(h, config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen4ExpRMSNorm(hc * h, config.rms_norm_eps)
        self.layers = nn.ModuleList([Qwen4ExpDecoderLayer(layer_config, self.layer_idx, 0)])
        assert self.layers[0].ple is None
        self.hyper_connection_mixer = Qwen4ExpGatedResidual(config, use_combine=False)
        self._target: tuple = ()  # (target,): a tuple, so its modules are not registered here
        # The draft's three hyper-connection reads (its decoder layer's two and its mixer) are split by tokens over
        # the attention group in its prefill pass; its decode steps have fewer rows.
        _hcs_tag(self, self.config.attn_tp)

    @classmethod
    def from_configs(cls, config, start_layer_idx: int | None = None, neuron_config=None):
        """``config``: vLLM's draft config (the target checkpoint's, ``model_type`` qwen4_exp_mtp)."""
        c = Qwen4ExpConfig.from_configs(config, neuron_config)
        if start_layer_idx is not None and start_layer_idx != c.num_hidden_layers:
            raise ValueError(f"MTP layer index {start_layer_idx} != target layers {c.num_hidden_layers}. "
                             "Use the target's layer count as the start index.")
        return cls(c)

    def alias_target_head(self, target_model) -> None:
        """Use the target's (vocab-sharded) embedding table and LM head."""
        self._target = (target_model,)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return sharded_lookup(self._target[0].model.embed_tokens.weight, ids, self.config.tp)

    def fuse(self, streams: torch.Tensor, next_ids: torch.Tensor) -> torch.Tensor:
        """Layer input ``[..., hc * H]`` from target streams and the next tokens' ids."""
        e = self.fc_embedding(self.pre_fc_norm_embedding(self.embed(next_ids)))
        hs = self.pre_fc_norm_hidden(streams).unflatten(-1, (self.hc, self.hidden))
        return (self.fc_hidden(hs) + e.unsqueeze(-2)).flatten(-2)

    @property
    def target_hidden_size(self) -> int:
        """Width of the target's hidden state that the draft reads: the pre-final-mixer streams."""
        return self.hc * self.hidden

    @property
    def attn_layer_name(self) -> str:
        return f"layers.{self.layer_idx}.self_attn"

    def get_kv_spec(self):
        from vllm_neuron.model.kv_cache import KVSpec, LayerSpec

        attn = self.layers[0].self_attn
        layers = [LayerSpec(name=self.attn_layer_name, num_kv_heads=attn.num_kv_heads,
                            head_size=attn.head_dim, dtype=self.config.torch_dtype)]
        if not attn.dense and not _MTP_IDX_IN_TARGET:
            # QSA indexer: one raw key per token, replicated on every rank (as the target's). With
            # QWEN4_EXP_MTP_IDX_IN_TARGET on (the default) the target declares this cache (v2.get_kv_spec).
            layers.append(LayerSpec(name=self.attn_layer_name + ".indexer", num_kv_heads=1,
                                    head_size=self.config.indexer_head_dim, dtype=self.config.torch_dtype,
                                    key_only=True))
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        attn = self.layers[0].self_attn
        attn.k_cache, attn.v_cache = kv_caches[self.attn_layer_name][0], kv_caches[self.attn_layer_name][1]
        if not attn.dense:
            c = kv_caches[self.attn_layer_name + ".indexer"][0]
            attn.idx_cache = c.squeeze(0) if c.dim() == 5 else c  # [blocks, 1, block, D]

    @property
    def kv_layer_names(self) -> list[str]:
        """Every cache that the draft reads (the proposer passes these layers' metadata to ``forward``)."""
        return [layer.name for layer in self.get_kv_spec().layers]

    def _greedy(self, streams):
        logits = self._target[0].lm_head(self.hyper_connection_mixer(streams))
        return sharded_argmax(logits, self.config.tp).to(torch.int32)

    def forward(self, input_ids, positions, initial_target_hidden_states, attn_metadata=None,
                sampling_positions=None, rank=None, **kwargs):
        """V2 draft graph (hidden_state/draft_adapter.py): ``[R, K]`` greedy drafts.

        ``input_ids`` / ``positions`` ``[T]`` are R rows of equal length (the target step's tokens shifted by one, as
        the adapter builds them); ``initial_target_hidden_states`` ``[T, hc * H]`` the target's streams;
        ``sampling_positions`` ``[R]`` the flat index of each row's last accepted token. The first pass writes the
        draft K/V at every position; then K - 1 one-token steps on the layer's own output streams. Returns
        ``(drafts, drafts, None)``.
        """
        meta = attn_metadata[self.attn_layer_name]
        is_prefill = meta["max_query_len"] > meta["decode_token_threshold"]
        t = input_ids.shape[0]
        table = meta["block_table_tensor"]
        b = table.shape[0]
        if t % b:
            raise ValueError(f"qwen4_exp MTP: {t} tokens do not divide by {b} rows. Pad each row to the same length.")
        ids = input_ids.long().view(b, t // b)
        pos = positions.long().view(b, t // b)
        streams = initial_target_hidden_states.view(b, t // b, -1)
        layer = self.layers[0]
        out, _ = layer(self.fuse(streams, ids), pos, None, {"paged": meta, **_qsa_draft_idx(self, attn_metadata)}, None,
                       not is_prefill)
        sp = sampling_positions.long()
        h = _select_rows(out.reshape(t, -1), sp, t == b)  # [R, hc * H]: the row of each draft row's last token
        cur = torch.index_select(positions.long(), 0, sp)
        n = sp.shape[0]
        if self.kv_fill_only:
            z = torch.zeros((n, self.num_speculative_tokens), dtype=torch.int32, device=input_ids.device)
            return z, z, None
        tok = self._greedy(h)
        drafts = [tok]
        block_size = meta.get("block_size", layer.self_attn.k_cache.shape[2])
        for _ in range(self.num_speculative_tokens - 1):
            cur = cur + 1
            step = dict(meta)
            step.update(slot_mapping=compute_slot_mapping(cur, table, block_size), max_query_len=1, decode_token_threshold=1)
            o, _ = layer(self.fuse(h.view(n, 1, -1), tok.view(n, 1)), cur.view(n, 1), None,
                         {"paged": step, **_qsa_draft_idx(self, attn_metadata, cur)}, None, True)
            h = o.reshape(n, -1)
            tok = self._greedy(h)
            drafts.append(tok)
        out_drafts = torch.stack(drafts, dim=1)
        return out_drafts, out_drafts, None

    # ── Weights ──────────────────────────────────────────────────────────
    def load_weights(self, checkpoint_path: str, device=None, download_dir=None) -> set[str]:
        """Load ``mtp.*`` (this rank's slices only) from a HF safetensors checkpoint."""
        from safetensors import safe_open

        from .model_bf16 import _PER_EXPERT, Qwen4ExpForCausalLM, _load_per_expert

        weight_map = Qwen4ExpForCausalLM._weight_map(checkpoint_path)
        params = dict(self.named_parameters())
        dtype = self.config.torch_dtype
        tp = self.config.tp
        by_file: dict[str, list[tuple[str, str]]] = {}
        per_expert: dict[str, list[tuple[int, str, str, str, str]]] = {}
        for ckpt_name, file in weight_map.items():
            if not ckpt_name.startswith(MTP_PREFIX):
                continue
            name = ckpt_name[len(MTP_PREFIX):]
            expert = _PER_EXPERT.match(name)  # per-expert layout (the FP8 checkpoint)
            if expert:
                per_expert.setdefault(expert.group(1), []).append(
                    (int(expert.group(2)), expert.group(3), expert.group(4), ckpt_name, file))
                continue
            if name not in params:
                raise KeyError(f"checkpoint tensor {ckpt_name} has no MTP parameter {name}")
            by_file.setdefault(file, []).append((name, ckpt_name))
        state_dict: dict[str, torch.Tensor] = {}
        for file, items in sorted(by_file.items()):
            with safe_open(os.path.join(checkpoint_path, file), framework="pt") as f:
                for name, ckpt_name in items:
                    sl = f.get_slice(ckpt_name)
                    pieces = shard_pieces(ckpt_name, tuple(sl.get_shape()), self.config, tp,
                                          self.config.attn_tp)
                    t = torch.cat([sl[p] for p in pieces]) if len(pieces) > 1 else sl[pieces[0]]
                    state_dict[name] = Qwen4ExpForCausalLM._checked(params[name], t, name, dtype)
        for prefix, items in per_expert.items():
            state_dict.update(_load_per_expert(checkpoint_path, prefix, items, params, self.config, dtype))
        missing = set(params) - set(state_dict)
        if missing:
            raise ValueError(f"{len(missing)} MTP parameters are not in the checkpoint, e.g. {sorted(missing)[:5]}")
        self.load_state_dict(state_dict, strict=False, assign=True)
        return set(state_dict)


# ── QSA in the draft layer (long context) ────────────────────────────────────
# Past ``dense_attention_exact_len`` (max_model_len > 2051) the MTP layer runs QSA like the target's full-attention
# layers (the checkpoint has ``mtp.layers.0.self_attn.indexer.*``): its raw indexer keys go to their own key-only cache
# ``layers.{N}.self_attn.indexer``, written at the same slots as its K/V, and each draft step selects its own blocks.
# Drafts never change the output (the target verifies them); the draft's attention only changes the acceptance rate.


def _qsa_draft_idx(mtp: Qwen4ExpMTP, attn_metadata: dict, cur: torch.Tensor | None = None) -> dict:
    """Extra layer state for :meth:`Qwen4ExpMTP.forward`: ``{}`` when the draft layer is dense, else
    ``{"paged_idx": meta}`` with the indexer cache's metadata (``cur`` given: a one-token draft step at positions
    ``cur``, the slot mapping computed from the indexer cache's own block table).

    With QWEN4_EXP_MTP_IDX_IN_TARGET on (the default) the indexer cache uses the metadata of the draft's K/V layer
    (block table, slot mapping, block size), the same slots as its K/V.
    """
    attn = mtp.layers[0].self_attn
    if attn.dense:
        return {}
    if _MTP_IDX_IN_TARGET:
        attn_metadata = dict(attn_metadata)
        attn_metadata[mtp.attn_layer_name + ".indexer"] = attn_metadata[mtp.attn_layer_name]
    meta = attn_metadata[mtp.attn_layer_name + ".indexer"]
    if cur is None:
        return {"paged_idx": meta}
    step = dict(meta)
    step.update(slot_mapping=compute_slot_mapping(cur, meta["block_table_tensor"],
                                                  meta.get("block_size", attn.idx_cache.shape[2])),
                max_query_len=1, decode_token_threshold=1)
    return {"paged_idx": step}
