# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Mamba-2 Model for vLLM Neuron
=============================

Language model without attention and without MLP. Each layer is an RMSNorm and
a Mamba-2 mixer, with a residual connection in fp32.

Mixer compute path:

1. in_proj          NF.qkv_proj (NKI QKV projection kernel, no norm, no RoPE)
2. causal conv1d    ssm_ops.depthwise_conv1d (nkilib depthwise_conv1d kernel)
3. SSM recurrence   ssm_ops.selective_scan (nkilib selective_scan kernel)
4. gated group norm torch: ``norm(y * silu(z))`` for each SSM group
5. out_proj         NF.o_proj (NKI output projection kernel), then TP all-reduce

>>> PARALLELISM: TP <<<
- The heads, the SSM groups and the intermediate channels are sharded across
  TP ranks. Each rank holds ``n_groups / tp`` complete groups, so the gated
  group norm needs no collective.
- The mixer has no sequence parallelism. Each rank sees all tokens.
- out_proj is row parallel. An all-reduce combines the partial outputs.

Recurrent state (see ``state_cache.py``):
- Each mixer declares one paged cache (``LayerSpec``). The conv state
  ``[conv_dim / tp, conv_kernel - 1]`` and the SSM state
  ``[num_heads / tp, head_dim, state_size]`` of a request are in the first
  block of the request.
- The runner gives each step a ``[rows, seq]`` token layout: one row for each
  request, the real tokens of a row first, then padding. A prefill step has
  one row; a decode step has one token in each row. A real token has a slot
  outside the null block 0; a pad token has slot 0 or -1.
- A row that starts at position 0 is a new request and starts from a zero
  state. A row that starts later (a decode token, or the next chunk of a
  chunked prefill) continues from the state in its block. A pad token has
  ``dt == 0`` and a zero conv input, so it does not change the state.
"""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .checkpoint import IndexedSafetensorsCheckpoint
from .config import Mamba2Config
from .ssm_ops import depthwise_conv1d, selective_scan
from .state_cache import (
    STATE_HEAD_SIZE,
    read_state,
    state_block_ids,
    state_cache_heads,
    state_cells,
    write_state,
)


def layer_name(layer_idx: int) -> str:
    """Return the cache name of the mixer of one layer."""
    return f"layers.{layer_idx}.mixer"


def step_layout(
    positions: torch.Tensor, meta: dict
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Return the request rows, the real-token mask and the warm rows of a step.

    Args:
        positions: ``[rows * seq]`` positions.
        meta: The runner metadata of one mixer.

    Returns:
        ``(rows, valid, warm)``. ``valid`` is the ``[rows * seq]`` bool mask
        of the real tokens: a real token has a slot outside the null block 0.
        ``warm`` is ``[rows]`` bool, True for a row that continues a request
        (its first position is larger than 0).

    Example:
        >>> meta = {"block_table_tensor": torch.tensor([[3]]), "block_size": 32,
        ...         "slot_mapping": torch.tensor([101, 102, 0, -1])}
        >>> rows, valid, warm = step_layout(torch.tensor([5, 6, 0, 0]), meta)
        >>> rows, valid.tolist(), warm.tolist()
        (1, [True, True, False, False], [True])
    """
    rows = meta["block_table_tensor"].shape[0]
    tokens = positions.shape[0]
    if tokens % rows:
        raise ValueError(
            f"The step has {tokens} tokens for {rows} request rows. Each row "
            "must have the same padded length."
        )
    valid = meta["slot_mapping"][:tokens] >= meta["block_size"]
    warm = positions.reshape(rows, -1)[:, 0] > 0
    return rows, valid, warm


# =============================================================================
# Section 1: Normalization
# =============================================================================


class Mamba2RMSNorm(nn.Module):
    """RMSNorm with the HuggingFace Mamba-2 dtype behavior.

    The norm computes in fp32 and casts back to the input dtype before the
    weight multiply. The result dtype is the promoted dtype of the weight and
    the input, so an fp32 input gives an fp32 output.
    """

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


# =============================================================================
# Section 2: Mamba-2 mixer
# =============================================================================


class Mamba2Mixer(nn.Module):
    """Mamba-2 mixer with TP sharding of heads and groups.

    <-- MODEL-SPECIFIC:
    - in_proj output order: [gate z, x, B, C, dt]
    - The conv covers [x, B, C] and has a bias.
    - The SSM uses one scalar A for each head and a D skip for each head.
    - The gated norm is a group RMSNorm: ``norm(y * silu(z))`` for each group.
    """

    def __init__(self, config: Mamba2Config, layer_idx: int, block_size: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = layer_name(layer_idx)
        self.dtype = config.torch_dtype

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        check_tp_size(config, self.world_size)

        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.state_size = config.state_size
        self.conv_kernel = config.conv_kernel
        self.eps = config.layer_norm_epsilon
        self.time_step_limit = tuple(config.time_step_limit)
        self.group_size = config.intermediate_size // config.n_groups

        # >>> PARALLELISM: Per-rank sizes <<<
        self.num_heads = config.num_heads // self.world_size
        self.n_groups = config.n_groups // self.world_size
        self.intermediate = config.intermediate_size // self.world_size
        self.bc_size = self.n_groups * self.state_size
        self.conv_dim = self.intermediate + 2 * self.bc_size
        self.in_proj_size = 2 * self.intermediate + 2 * self.bc_size + self.num_heads
        self.channels_per_group = self.intermediate // self.n_groups

        # The per-rank state shapes, and the heads of a cache block that holds
        # them (state_cache.py).
        self.conv_state_shape = (self.conv_dim, self.conv_kernel - 1)
        self.ssm_state_shape = (self.num_heads, self.head_dim, self.state_size)
        self.cache_heads = state_cache_heads(
            state_cells(self.ssm_state_shape, self.conv_state_shape), block_size
        )
        self.block_size = block_size

        # Weights. in_proj and out_proj are stored transposed ([in, out]) for the
        # NKI projection kernels. The conv and SSM parameters are fp32; the
        # checkpoint stores them in bf16, so the cast is exact.
        self.in_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.in_proj_size, dtype=self.dtype)
        )
        self.conv1d_weight = nn.Parameter(
            torch.empty(self.conv_dim, self.conv_kernel, dtype=torch.float32)
        )
        self.conv1d_bias = nn.Parameter(torch.empty(self.conv_dim, dtype=torch.float32))
        self.A_log = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32))
        self.D = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32))
        self.norm_weight = nn.Parameter(
            torch.empty(self.intermediate, dtype=self.dtype)
        )
        self.out_proj_weight = nn.Parameter(
            torch.empty(self.intermediate, self.hidden_size, dtype=self.dtype)
        )

        # Bound by bind_kv_cache().
        self.k_cache: torch.Tensor | None = None
        self.v_cache: torch.Tensor | None = None

        self._setup_weight_loaders(config)

    # -- Weight loaders -------------------------------------------------------

    def _setup_weight_loaders(self, config: Mamba2Config) -> None:
        """>>> PARALLELISM: TP sharding of the mixer weights. <<<"""
        full_i = config.intermediate_size
        full_bc = config.n_groups * config.state_size
        i_local, bc_local, h_local = self.intermediate, self.bc_size, self.num_heads

        def in_proj_transform(slices, rank: int) -> torch.Tensor:
            # Checkpoint rows: [z (I), x (I), B (G*N), C (G*N), dt (H)].
            s = slices[0]
            b_off = 2 * full_i
            c_off = b_off + full_bc
            dt_off = c_off + full_bc
            rows = [
                s[rank * i_local : (rank + 1) * i_local],
                s[full_i + rank * i_local : full_i + (rank + 1) * i_local],
                s[b_off + rank * bc_local : b_off + (rank + 1) * bc_local],
                s[c_off + rank * bc_local : c_off + (rank + 1) * bc_local],
                s[dt_off + rank * h_local : dt_off + (rank + 1) * h_local],
            ]
            return torch.cat(rows, dim=0).T.contiguous()

        def conv_rows(s, rank: int) -> torch.Tensor:
            # Checkpoint channels: [x (I), B (G*N), C (G*N)].
            b_off = full_i
            c_off = full_i + full_bc
            return torch.cat(
                [
                    s[rank * i_local : (rank + 1) * i_local],
                    s[b_off + rank * bc_local : b_off + (rank + 1) * bc_local],
                    s[c_off + rank * bc_local : c_off + (rank + 1) * bc_local],
                ],
                dim=0,
            )

        def conv_weight_transform(slices, rank: int) -> torch.Tensor:
            # Checkpoint shape: [conv_dim, 1, conv_kernel].
            return conv_rows(slices[0], rank).reshape(-1, self.conv_kernel)

        def conv_bias_transform(slices, rank: int) -> torch.Tensor:
            return conv_rows(slices[0], rank)

        def head_transform(slices, rank: int) -> torch.Tensor:
            return slices[0][rank * h_local : (rank + 1) * h_local]

        def norm_transform(slices, rank: int) -> torch.Tensor:
            return slices[0][rank * i_local : (rank + 1) * i_local]

        set_weight_loader(
            self.in_proj_weight, SafetensorsWeightLoader(transform=in_proj_transform)
        )
        set_weight_loader(
            self.conv1d_weight, SafetensorsWeightLoader(transform=conv_weight_transform)
        )
        set_weight_loader(
            self.conv1d_bias, SafetensorsWeightLoader(transform=conv_bias_transform)
        )
        for param in (self.A_log, self.D, self.dt_bias):
            set_weight_loader(param, SafetensorsWeightLoader(transform=head_transform))
        set_weight_loader(
            self.norm_weight, SafetensorsWeightLoader(transform=norm_transform)
        )
        set_weight_loader(
            self.out_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=i_local,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def layer_spec(self, dtype: torch.dtype) -> LayerSpec:
        """Return the paged cache declaration of this mixer (state_cache.py)."""
        return LayerSpec(
            name=self.layer_name,
            num_kv_heads=self.cache_heads,
            head_size=STATE_HEAD_SIZE,
            dtype=dtype,
        )

    # -- Projections ----------------------------------------------------------

    def _in_proj(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run in_proj with the NKI QKV projection kernel. [T, H] -> [T, P]."""
        return NF.qkv_proj(hidden_states.unsqueeze(0), self.in_proj_weight).squeeze(0)

    def _out_proj(self, y: torch.Tensor) -> torch.Tensor:
        """Run out_proj with the NKI output projection kernel, then all-reduce."""
        output = NF.o_proj(y.unsqueeze(0), self.out_proj_weight).squeeze(0)
        # >>> PARALLELISM: Row-parallel out_proj <<<
        if self.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output

    # -- Helpers --------------------------------------------------------------

    def _discretize_dt(self, dt: torch.Tensor) -> torch.Tensor:
        """Return softplus(dt + dt_bias), clamped to time_step_limit. fp32."""
        dt = F.softplus(dt.float() + self.dt_bias)
        low, high = self.time_step_limit
        if not (low == 0.0 and high == float("inf")):
            dt = torch.clamp(dt, low, high)
        return dt

    def _ssm_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return A [I, N] and D [I] for each channel. fp32."""
        A = -torch.exp(self.A_log.float())
        A = A.repeat_interleave(self.head_dim)
        A = A[:, None].expand(self.intermediate, self.state_size).contiguous()
        D = self.D.float().repeat_interleave(self.head_dim)
        return A, D

    def _scan(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one selective scan for each local SSM group.

        Args:
            x, dt: [rows, I, L]
            B, C: [rows, G * N, L]
            state: [rows, I, N] fp32
        """
        A, D = self._ssm_params()
        ys, finals = [], []
        cpg, n = self.channels_per_group, self.state_size
        for g in range(self.n_groups):
            ch = slice(g * cpg, (g + 1) * cpg)
            st = slice(g * n, (g + 1) * n)
            y_g, final_g = selective_scan(
                x[:, ch].contiguous(),
                dt[:, ch].contiguous(),
                A[ch].contiguous(),
                B[:, st].contiguous(),
                C[:, st].contiguous(),
                D[ch].contiguous(),
                state[:, ch].contiguous(),
            )
            ys.append(y_g)
            finals.append(final_g)
        y = ys[0] if len(ys) == 1 else torch.cat(ys, dim=1)
        final = finals[0] if len(finals) == 1 else torch.cat(finals, dim=1)
        return y, final

    def _gated_norm(self, y: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Gated group RMSNorm. y: [T, I]. Return the model dtype."""
        input_dtype = y.dtype
        h = y.to(torch.float32) * F.silu(gate.to(torch.float32))
        t = h.shape[0]
        h = h.reshape(t, self.n_groups, self.group_size)
        variance = h.pow(2).mean(-1, keepdim=True)
        h = (h * torch.rsqrt(variance + self.eps)).reshape(t, self.intermediate)
        # HuggingFace casts to the input dtype before the weight multiply.
        out = self.norm_weight * h.to(input_dtype)
        return out.to(self.dtype)

    # -- Forward --------------------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        valid: torch.Tensor,
        warm: torch.Tensor,
        attn_metadata: dict,
    ) -> torch.Tensor:
        """Run the mixer for each request row of the step.

        Args:
            hidden_states: ``[T, hidden]`` in the model dtype.
            valid: ``[T]`` bool mask of the real tokens (``step_layout``).
            warm: ``[rows]`` bool, True for a row that continues a request.
            attn_metadata: The runner metadata by layer name.
        """
        if self.k_cache is None or self.v_cache is None:
            raise RuntimeError(
                f"The state cache of {self.layer_name} is not bound. Call "
                "bind_kv_cache()."
            )
        meta = attn_metadata[self.layer_name]
        rows = warm.shape[0]
        tokens = hidden_states.shape[0]
        seq = tokens // rows
        i, bc, k1 = self.intermediate, self.bc_size, self.conv_kernel - 1

        # A padding row reads and writes the null block 0.
        blocks = state_block_ids(meta["block_table_tensor"], self.k_cache.shape[0])
        conv_state, ssm_state = read_state(
            self.k_cache,
            self.v_cache,
            blocks,
            self.ssm_state_shape,
            self.conv_state_shape,
        )
        # A new request starts from a zero state.
        keep = warm.to(torch.float32)
        conv_state = conv_state * keep[:, None, None]
        ssm_state = ssm_state * keep[:, None, None, None]

        valid_rows = valid.view(rows, seq)
        num_valid = valid_rows.to(torch.int64).sum(dim=1)

        zxbcdt = self._in_proj(hidden_states)
        gate = zxbcdt[:, :i]
        xbc = zxbcdt[:, i : i + self.conv_dim]
        dt = zxbcdt[:, i + self.conv_dim :]

        # -- Causal conv: fp32 inside, rounded to the model dtype after the
        # SiLU, as HuggingFace runs it in the model dtype.
        xbc = xbc.to(torch.float32).reshape(rows, seq, self.conv_dim)
        xbc = torch.where(valid_rows[..., None], xbc, torch.zeros_like(xbc))
        img = torch.cat([conv_state, xbc.transpose(1, 2)], dim=2)
        conv = depthwise_conv1d(img, self.conv1d_weight)
        conv = F.silu(conv + self.conv1d_bias[None, :, None])
        conv = conv.to(self.dtype).to(torch.float32)  # [rows, conv_dim, seq]

        # The new conv state is the last (kernel - 1) inputs of each row.
        window = num_valid[:, None] + torch.arange(k1, device=img.device)[None, :]
        new_conv = torch.gather(
            img, 2, window[:, None, :].expand(rows, self.conv_dim, k1)
        )

        # -- SSM: a pad token has dt == 0 and keeps the state ------------------
        x = conv[:, :i]
        B = conv[:, i : i + bc]
        C = conv[:, i + bc :]
        dt = self._discretize_dt(dt) * valid[:, None].to(torch.float32)
        dt = dt.reshape(rows, seq, self.num_heads).repeat_interleave(
            self.head_dim, dim=2
        )
        dt = dt.transpose(1, 2).contiguous()  # [rows, I, seq]
        state = ssm_state.reshape(rows, i, self.state_size)
        y, final_ssm = self._scan(x, dt, B, C, state)

        write_state(
            self.k_cache,
            self.v_cache,
            blocks,
            new_conv,
            final_ssm.reshape(rows, *self.ssm_state_shape),
        )

        # -- Gated norm and out_proj ------------------------------------------
        y = y.transpose(1, 2).reshape(tokens, i)
        y = self._gated_norm(y, gate)
        return self._out_proj(y)


def check_tp_size(config: Mamba2Config, world_size: int) -> None:
    """Refuse a tensor-parallel degree that does not divide the sharded sizes."""
    if config.n_groups % world_size != 0:
        raise ValueError(
            f"n_groups ({config.n_groups}) is not divisible by the tensor "
            f"parallel size ({world_size}). Use a tensor parallel size that "
            "divides n_groups."
        )
    if config.vocab_size % world_size != 0:
        raise ValueError(
            f"vocab_size ({config.vocab_size}) is not divisible by the tensor "
            f"parallel size ({world_size})."
        )


# =============================================================================
# Section 3: Block and backbone
# =============================================================================


class Mamba2Block(nn.Module):
    """residual = h; h = mixer(norm(h)); h = residual (fp32) + h."""

    def __init__(self, config: Mamba2Config, layer_idx: int, block_size: int):
        super().__init__()
        self.residual_in_fp32 = config.residual_in_fp32
        self.norm = Mamba2RMSNorm(
            config.hidden_size, config.layer_norm_epsilon, config.torch_dtype
        )
        self.mixer = Mamba2Mixer(config, layer_idx, block_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        valid: torch.Tensor,
        warm: torch.Tensor,
        attn_metadata: dict,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.norm(hidden_states.to(self.norm.weight.dtype))
        if self.residual_in_fp32:
            residual = residual.to(torch.float32)
        hidden_states = self.mixer(hidden_states, valid, warm, attn_metadata)
        return residual + hidden_states


class Mamba2Backbone(nn.Module):
    """Embedding, the stack of Mamba-2 blocks and the final norm."""

    def __init__(self, config: Mamba2Config, block_size: int):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Vocab-sharded embedding <<<
        self.embeddings = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.embeddings.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embeddings.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )
        self.layers = nn.ModuleList(
            [
                Mamba2Block(config, i, block_size)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm_f = Mamba2RMSNorm(
            config.hidden_size, config.layer_norm_epsilon, config.torch_dtype
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, valid, warm = step_layout(positions, attn_metadata[layer_name(0)])

        # The mixer has no sequence parallelism, so do not scatter the tokens.
        hidden_states = self.embeddings(input_ids, scatter_tokens=False, rank=rank)
        for layer in self.layers:
            hidden_states = layer(hidden_states, valid, warm, attn_metadata)
        return self.norm_f(hidden_states)


# =============================================================================
# Section 4: Language model head
# =============================================================================


class Mamba2ForCausalLM(nn.Module):
    """Mamba-2 backbone with a column-parallel LM head and on-device sampling."""

    def __init__(self, config: Mamba2Config, block_size: int):
        super().__init__()
        self.config = config
        self.block_size = block_size
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        check_tp_size(config, self.world_size)
        self.backbone = Mamba2Backbone(config, block_size)

        neuron_config = config.neuron_config
        self.on_device_sampling_config = (
            neuron_config.on_device_sampling_config if neuron_config else None
        )
        self._gather_logits = neuron_config is not None and (
            neuron_config.max_logprobs != 0
            or neuron_config.debug_logits_dir is not None
        )

        # >>> PARALLELISM: Column-parallel LM head <<<
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=config.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )

        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise ValueError(
                "Mamba-2 does not support inputs_embeds. Give input_ids instead."
            )
        if spec_decode_metadata is not None:
            raise ValueError(
                "Mamba-2 on Neuron does not support speculative decoding. "
                "Remove the speculative config."
            )
        if attn_metadata is None:
            raise ValueError(
                "Mamba-2 got no attn_metadata. Give the cache metadata of the runner."
            )

        positions = positions.to(torch.int32)
        hidden_states = self.backbone(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank
        )
        hidden_states = torch.index_select(hidden_states, 0, sampling_positions)
        logits = self.lm_head(hidden_states.to(self.config.torch_dtype))

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)
        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig,
        block_size: int,
    ) -> "Mamba2ForCausalLM":
        """Build the model. ``block_size`` is the block of the paged cache."""
        return cls(Mamba2Config.from_configs(hf_config, neuron_config), block_size)

    # -- Recurrent state --------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        """Declare one paged cache for each mixer. The state uses its blocks."""
        return KVSpec(
            layers=[
                layer.mixer.layer_spec(self.config.torch_dtype)
                for layer in self.backbone.layers
            ]
        )

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        """Bind the K and V cache of each mixer."""
        for layer in self.backbone.layers:
            mixer = layer.mixer
            caches = kv_caches.get(mixer.layer_name)
            if caches is None:
                raise KeyError(
                    f"The state cache of {mixer.layer_name} is not initialized. "
                    "Check that get_kv_spec declares each mixer."
                )
            if len(caches) != 2:
                raise ValueError(
                    f"Layer {mixer.layer_name} received {len(caches)} cache "
                    "tensors. The mixer needs a K and a V tensor."
                )
            expected = (mixer.cache_heads, self.block_size, STATE_HEAD_SIZE)
            for tensor in caches:
                if tuple(tensor.shape[1:]) != expected:
                    raise ValueError(
                        f"Layer {mixer.layer_name} received a cache tensor of the "
                        f"shape {tuple(tensor.shape)}. The state layout needs "
                        f"[blocks, {expected[0]}, {expected[1]}, {expected[2]}]."
                    )
                if tensor.dtype != self.config.torch_dtype:
                    raise ValueError(
                        f"The cache of {mixer.layer_name} is {tensor.dtype}. The "
                        f"state layout needs {self.config.torch_dtype}."
                    )
            mixer.k_cache, mixer.v_cache = caches

    # -- Weight loading ---------------------------------------------------------

    def checkpoint_key_mappings(self) -> dict[str, str]:
        """Return the map from each parameter name to its checkpoint key."""
        mappings = {
            "backbone.embeddings.weight": "backbone.embeddings.weight",
            "backbone.norm_f.weight": "backbone.norm_f.weight",
            "lm_head.weight": (
                "backbone.embeddings.weight"
                if self.config.tie_word_embeddings
                else "lm_head.weight"
            ),
        }
        for i in range(len(self.backbone.layers)):
            p = f"backbone.layers.{i}"
            mappings[f"{p}.norm.weight"] = f"{p}.norm.weight"
            m = f"{p}.mixer"
            mappings[f"{m}.in_proj_weight"] = f"{m}.in_proj.weight"
            mappings[f"{m}.conv1d_weight"] = f"{m}.conv1d.weight"
            mappings[f"{m}.conv1d_bias"] = f"{m}.conv1d.bias"
            mappings[f"{m}.A_log"] = f"{m}.A_log"
            mappings[f"{m}.D"] = f"{m}.D"
            mappings[f"{m}.dt_bias"] = f"{m}.dt_bias"
            mappings[f"{m}.norm_weight"] = f"{m}.norm.weight"
            mappings[f"{m}.out_proj_weight"] = f"{m}.out_proj.weight"
        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load and shard the weights. Keep the dtype of each parameter."""
        checkpoint = IndexedSafetensorsCheckpoint(checkpoint_path, cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            self.rank, self.world_size, self, self.checkpoint_key_mappings(), device
        ).state_dict

        params = dict(self.named_parameters())
        for name, tensor in rank_sharded.items():
            target = params.get(name)
            if target is not None and tensor.dtype != target.dtype:
                rank_sharded[name] = tensor.to(target.dtype)

        missing = set(params) - set(rank_sharded)
        if missing:
            raise RuntimeError(
                f"Checkpoint load left {len(missing)} parameters without a value "
                f"(for example {sorted(missing)[:3]}). Check the checkpoint keys."
            )

        self.load_state_dict(rank_sharded, strict=False, assign=True)
