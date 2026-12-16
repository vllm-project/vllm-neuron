# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
MiMo-V2 decoder layers
======================

>>> PARALLELISM: TP over attention heads, EP-style expert sharding. <<<
- Attention: each rank owns ``num_heads / tp`` query heads. When tp is larger
  than the KV head count, each KV head is replicated on ``tp / num_kv`` ranks.
- Dense MLP (layer 0): the intermediate dim is sharded over the TP group.
- MoE: each rank owns ``n_routed_experts / tp`` complete experts. Every rank
  computes the router for all tokens and runs only its local experts.
- Each block ends with an fp32 all-reduce over the TP group.
- The residual stream between the blocks stays in fp32.
- There is no sequence parallelism. Every rank holds all tokens.

<-- MODEL-SPECIFIC:
- Q/K head_dim 192 and V head_dim 128. The fused qkv weight and the KV cache
  pad each head to ``weights.HEAD_PAD`` (256) columns. The Q/K columns are
  permuted, so that a rotate-half RoPE over 256 columns gives the partial
  RoPE of the checkpoint (see ``weights.qk_pad_columns``).
- The KV cache is bf16, the dtype that the NKI attention kernels read.
- Partial RoPE with a per-layer-type theta.
- Sliding-window layers have a learned sink logit for each head.
- The loader folds ``attention_value_scale`` into the V columns.

Kernel paths (each one falls back to torch when its gate is False):
- Prefill attention: ``NF.flash_attention``. The prefill holds the whole
  prompt (the factory rejects chunked prefill and prefix caching).
- Decode attention: ``NF.attention_decode`` with ``update_cache=False`` and
  ``W_out=None``. The layer writes the new K/V into the cache.
- Dense MLP: ``NF.mlp``.
- Router: ``router.router_noaux_tc``.
- Experts: ``NF.moe_cte`` in prefill and ``NF.moe_tkg`` in decode.
"""

import nki.language as nl
import torch
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.functional.attention.attention_cte import (
    _can_use_flash_attention_kernel,
)
from vllm_neuron.functional.attention.attention_decode import (
    _can_use_attention_block_kernel,
)
from vllm_neuron.functional.moe.moe_tkg import _can_use_kernel as _can_use_moe_tkg
from vllm_neuron.model.kv_cache import paged_slot_indices
from vllm_neuron.utils.hardware_config import get_logical_nc_config

from . import ops
from . import weights as W
from .config import MiMoV2Config
from .router import router_noaux_tc

# Tokens in one block of the blockwise MoE mapping.
MOE_BLOCK_SIZE = 256

# Partition rows of one SBUF tile. The decode attention kernel shards the
# prior keys over the logical cores in tiles of this size.
P_MAX = 128


def _layer_meta(attn_metadata: dict, layer_idx: int) -> dict:
    return attn_metadata[f"layers.{layer_idx}.self_attn"]


def is_prefill_meta(meta: dict) -> bool:
    """Return True if the metadata describes a prefill step."""
    return meta["max_query_len"] > meta["decode_token_threshold"]


def _group(tp_group):
    # A caller can give a layout object with ``world_size`` to build one rank
    # shard without a process group. Only ``forward`` needs a real group.
    return tp_group if tp_group is not None else get_tp_group()


def _all_reduce(group, x: torch.Tensor) -> torch.Tensor:
    if group.world_size == 1:
        return x
    return group.all_reduce(x)


def _rank_base(rank: torch.Tensor | None, count: int, device) -> torch.Tensor:
    # >>> PARALLELISM: Derive the local expert base from the rank tensor, so
    # that all ranks trace one graph. <<<
    if rank is None:
        return torch.zeros((), dtype=torch.int32, device=device)
    return rank.to(torch.int32).reshape(()) * count


class MiMoV2RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ops.rms_norm(x, self.weight, self.eps)


class MiMoV2Attention(nn.Module):
    def __init__(self, config: MiMoV2Config, layer_idx: int, tp_group=None):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_swa = config.is_swa_layer(layer_idx)
        swa = self.is_swa
        num_heads = (
            config.swa_num_attention_heads if swa else config.num_attention_heads
        )
        num_kv = config.swa_num_key_value_heads if swa else config.num_key_value_heads
        self.head_dim = config.swa_head_dim if swa else config.head_dim
        self.v_dim = config.swa_v_head_dim if swa else config.v_head_dim
        self.head_pad = W.HEAD_PAD
        self.num_heads = num_heads
        self.num_kv = num_kv
        self.rope_dim = config.rope_dim(layer_idx)
        self.rope_theta = config.swa_rope_theta if swa else config.rope_theta
        self.window = config.sliding_window if swa else None
        # The scale uses the real head_dim. The zero pad columns add nothing.
        self.scaling = self.head_dim**-0.5
        self.v_scale = config.attention_value_scale
        # The NKI attention kernels read bf16 weights and a bf16 KV cache.
        self.dtype = torch.bfloat16

        # >>> PARALLELISM: Head sharding with GQA replication <<<
        self.tp_group = _group(tp_group)
        tp = self.tp_group.world_size
        self.tp = tp
        self.heads_per_rank = num_heads // tp
        self.kv_per_rank = 1 if tp >= num_kv else num_kv // tp
        self.q_size = self.heads_per_rank * self.head_pad
        self.k_size = self.kv_per_rank * self.head_pad
        hidden = config.hidden_size
        self.qkv_weight = nn.Parameter(
            torch.empty(hidden, self.q_size + 2 * self.k_size, dtype=self.dtype)
        )
        self.o_weight = nn.Parameter(
            torch.empty(self.heads_per_rank * self.v_dim, hidden, dtype=self.dtype)
        )
        has_sink = (swa and config.add_swa_attention_sink_bias) or (
            not swa and config.add_full_attention_sink_bias
        )
        self.sink = (
            nn.Parameter(torch.zeros(self.heads_per_rank, dtype=torch.float32))
            if has_sink
            else None
        )
        self.k_cache = None
        self.v_cache = None

    def _project(self, x: torch.Tensor, positions: torch.Tensor):
        """Return fp32 q [Hq, T, P], k [Hkv, T, P] and v [Hkv, T, P] after RoPE."""
        tokens, pad = x.shape[0], self.head_pad
        qkv = x.float() @ self.qkv_weight.float()
        q, k, v = torch.split(qkv, [self.q_size, self.k_size, self.k_size], -1)
        q = q.view(tokens, self.heads_per_rank, pad).transpose(0, 1)
        k = k.view(tokens, self.kv_per_rank, pad).transpose(0, 1)
        v = v.view(tokens, self.kv_per_rank, pad).transpose(0, 1)
        # Use full-width tables. A concat of the rotated and the pass-through
        # dims fails the BIR verification of neuronx-cc at one decode token.
        cos, sin, rot = ops.padded_rope_tables(
            positions, self.rope_theta, self.rope_dim, pad
        )
        q = ops.apply_rope_full(q, cos, sin, rot)
        k = ops.apply_rope_full(k, cos, sin, rot)
        return q, k, v

    def _paged_attend(self, q, positions, meta, prefill: bool) -> torch.Tensor:
        block_table = meta["block_table_tensor"]
        tokens = q.shape[1]
        if prefill:
            # The scheduler puts one prefill sequence in each batch.
            batch = 1
            block_table = block_table[:1]
        else:
            batch = block_table.shape[0]
        steps = tokens // batch
        q = q.view(self.heads_per_rank, batch, steps, self.head_pad).transpose(0, 1)
        q_pos = positions.view(batch, steps)
        offset = meta.get("swa_kv_pos_offset") if not prefill else None
        if offset is None:
            offset = torch.zeros(batch, dtype=torch.int32, device=q.device)
        out = ops.paged_attention(
            q,
            self.k_cache,
            self.v_cache,
            block_table,
            q_pos,
            offset.view(batch),
            self.scaling,
            self.sink,
            self.window,
            self.v_dim,
        )  # [B, Hq, S, Dv]
        return out.permute(0, 2, 1, 3).reshape(tokens, self.heads_per_rank * self.v_dim)

    def _write_cache(self, k, v, meta) -> None:
        ops.write_paged_kv(
            self.k_cache, self.v_cache, k, v, meta["slot_mapping"], meta["block_size"]
        )

    def _prefill(self, x, positions, meta) -> torch.Tensor:
        if meta.get("kv_segment_size"):
            raise ValueError(
                "MiMo-V2 prefill attends to the tokens of one step only. "
                "Segmented prefill is not supported. Set max_num_batched_tokens "
                "to max_model_len."
            )
        q, k, v = self._project(x, positions)
        self._write_cache(k, v, meta)
        v_real = v[..., : self.v_dim]
        use_kernel = _can_use_flash_attention_kernel(v_real)
        # The kernel reads bf16. The torch fallback keeps fp32.
        dt = self.dtype if use_kernel else torch.float32
        # The padded columns from head_dim to HEAD_PAD are zero. Drop them.
        qk = slice(0, self.head_dim)
        out = NF.flash_attention(
            q[..., qk].transpose(1, 2).to(dt),  # [Hq, D, T]
            k[..., qk].transpose(1, 2).to(dt),  # [Hkv, D, T]
            v_real.to(dt).contiguous(),  # [Hkv, T, Dv]
            scale=self.scaling,
            causal_mask=True,
            sink=self.sink.view(-1, 1) if self.sink is not None else None,
            sliding_window=self.window,
            tp_q=False,
            tp_out=True,
        )  # [Hq, Dv, T]
        return out.permute(2, 0, 1).reshape(x.shape[0], -1)

    def _kernel_block_table(self, meta) -> torch.Tensor:
        # The kernel shards the prior keys over the logical cores. Each shard
        # must be a multiple of P_MAX keys. Add null blocks (id 0) on the right
        # until the table has this width. The kernel masks each key after
        # pos_ids, so the padded keys have no effect on the output.
        table = meta["block_table_tensor"].to(torch.int32)
        unit = get_logical_nc_config() * P_MAX
        block_len = self.v_cache.shape[2]
        width = table.shape[-1] * block_len
        extra = (-width % unit) // block_len if unit % block_len == 0 else 0
        if extra > 0:
            table = torch.nn.functional.pad(table, (0, extra), value=0)
        return table

    def _decode_kernel_eligible(self, x, meta) -> bool:
        # The kernel path writes one KV head per rank with a shared block table.
        if self.kv_per_rank != 1:
            return False
        table = self._kernel_block_table(meta)
        batch = table.shape[0]
        x3 = x.view(batch, x.shape[0] // batch, x.shape[1])
        return _can_use_attention_block_kernel(
            X=x3,
            V_cache=self.v_cache.squeeze(1),
            active_blocks_table=table,
            attention_dp=1,
        )

    def _decode_kernel(self, x, positions, meta) -> torch.Tensor:
        table = self._kernel_block_table(meta)
        batch = table.shape[0]
        tokens, hidden = x.shape
        steps = tokens // batch
        cos, sin, _ = ops.padded_rope_tables(
            positions, self.rope_theta, self.rope_dim, self.head_pad
        )
        # Keep the tables in fp32, as the prefill RoPE does. A bf16 cos or sin
        # value has a rounding error that is the same for each head and each
        # layer at one position. The kernel RoPE casts its inputs to fp32.
        cos_k, sin_k = ops.kernel_rope_tables(cos, sin, batch, steps, torch.float32)
        pos_ids = positions.view(1, tokens)
        start = None
        if self.window is not None:
            # The runner trims the SWA block table and gives the absolute
            # position of its first key. Move pos_ids into that frame. The
            # clamp keeps a padding row (position 0) inside the frame.
            offset = meta.get("swa_kv_pos_offset")
            if offset is not None:
                shift = offset.view(batch, 1).expand(batch, steps).reshape(1, tokens)
                pos_ids = torch.clamp(pos_ids - shift, min=0)
            start = torch.clamp(pos_ids - self.window + 1, min=0)
        k_cache = self.k_cache.squeeze(1)
        v_cache = self.v_cache.squeeze(1)
        out, k_new, v_new = NF.attention_decode(
            X=x.to(self.dtype).view(batch, steps, hidden),
            X_hidden_dim_actual=hidden,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_weight,
            bias_qkv=None,
            cos=cos_k,
            sin=sin_k,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=table,
            K_cache=k_cache,
            V_cache=v_cache,
            attention_mask=None,
            pos_ids=pos_ids.view(batch, steps).to(torch.float32),
            swa_start_pos_ids=(
                start.view(batch, steps).to(torch.float32)
                if start is not None
                else None
            ),
            softmax_scale=self.scaling,
            sink=self.sink.view(-1, 1) if self.sink is not None else None,
            update_cache=False,
            W_out=None,
            transposed_out=False,
            out_in_sb=False,
            attention_dp=1,
            kv_needs_a2a=False,
        )  # out [B, Hq, P, S], k_new [P, B, S], v_new [B, 1, S, P]

        # Write the new K/V. The kernel cannot update a cache with d_head > 128.
        pad = self.head_pad
        blocks, offsets = paged_slot_indices(
            meta["slot_mapping"], meta["block_size"], self.k_cache.shape[0]
        )
        heads = torch.zeros_like(blocks, dtype=torch.long)
        k_flat = k_new.permute(1, 2, 0).reshape(tokens, pad)
        v_flat = v_new.transpose(0, 1).reshape(tokens, pad)
        self.k_cache.index_put_(
            (blocks.long(), heads, offsets.long()), k_flat.to(self.k_cache.dtype)
        )
        self.v_cache.index_put_(
            (blocks.long(), heads, offsets.long()), v_flat.to(self.v_cache.dtype)
        )
        out = out[:, :, : self.v_dim, :].permute(0, 3, 1, 2)
        return out.reshape(tokens, self.heads_per_rank * self.v_dim)

    def _decode(self, x, positions, meta) -> torch.Tensor:
        if self._decode_kernel_eligible(x, meta):
            return self._decode_kernel(x, positions, meta)
        q, k, v = self._project(x, positions)
        self._write_cache(k, v, meta)
        return self._paged_attend(q, positions, meta, prefill=False)

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, attn_metadata: dict
    ) -> torch.Tensor:
        out = self.partial(x, positions, attn_metadata)
        # >>> PARALLELISM: Sum the head shards in fp32 <<<
        return _all_reduce(self.tp_group, out)

    def partial(
        self, x: torch.Tensor, positions: torch.Tensor, attn_metadata: dict
    ) -> torch.Tensor:
        """Return the fp32 output of the local heads before the all-reduce."""
        meta = _layer_meta(attn_metadata, self.layer_idx)
        if is_prefill_meta(meta):
            attn = self._prefill(x, positions, meta)
        else:
            attn = self._decode(x, positions, meta)
        return attn.float() @ self.o_weight.float()


class MiMoV2DenseMLP(nn.Module):
    def __init__(self, config: MiMoV2Config, tp_group=None):
        super().__init__()
        self.tp_group = _group(tp_group)
        shard = config.intermediate_size // self.tp_group.world_size
        # NF.mlp reads bf16 weights.
        h, dt = config.hidden_size, torch.bfloat16
        self.dtype = dt
        self.gate_weight = nn.Parameter(torch.empty(h, shard, dtype=dt))
        self.up_weight = nn.Parameter(torch.empty(h, shard, dtype=dt))
        self.down_weight = nn.Parameter(torch.empty(shard, h, dtype=dt))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _all_reduce(self.tp_group, self.partial(x))

    def partial(self, x: torch.Tensor) -> torch.Tensor:
        """Return the fp32 output of the local shard before the all-reduce."""
        hidden = x.to(self.dtype)
        return NF.mlp(
            hidden,
            self.gate_weight,
            self.up_weight,
            self.down_weight,
            act_fn=ActFnType.SiLU,
            # The kernel accumulates in fp32 and writes the hidden dtype (bf16).
            # It does not accept a torch.dtype for output_dtype.
        ).float()


class MiMoV2MoE(nn.Module):
    def __init__(self, config: MiMoV2Config, tp_group=None):
        super().__init__()
        self.tp_group = _group(tp_group)
        tp = self.tp_group.world_size
        self.top_k = config.num_experts_per_tok
        self.scaling = config.routed_scaling_factor
        self.num_local = config.n_routed_experts // tp
        h, i = config.hidden_size, config.moe_intermediate_size
        self.hidden_size, self.intermediate_size = h, i
        # The experts are dequantized at load time. moe_cte and moe_tkg read
        # bf16 weights.
        self.dtype = torch.bfloat16
        e = config.n_routed_experts
        # The router stays fp32, transposed to [H, E] for router_noaux_tc.
        self.router_weight = nn.Parameter(torch.empty(h, e, dtype=torch.float32))
        self.router_bias = nn.Parameter(torch.empty(e, dtype=torch.float32))
        n = self.num_local
        self.gate_up_weight = nn.Parameter(torch.empty(n, h, 2, i, dtype=self.dtype))
        self.down_weight = nn.Parameter(torch.empty(n, i, h, dtype=self.dtype))

    def forward(
        self,
        x: torch.Tensor,
        rank: torch.Tensor | None,
        prefill: bool = True,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _all_reduce(self.tp_group, self.partial(x, rank, prefill, positions))

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the fp32 affinities [T, E] and the expert ids [T, k]."""
        return router_noaux_tc(
            x.float(), self.router_weight, self.router_bias, self.top_k, self.scaling
        )

    def _local_ids(self, rank, device) -> torch.Tensor:
        base = _rank_base(rank, self.num_local, device)
        return base + torch.arange(self.num_local, dtype=torch.int32, device=device)

    def _prefill(self, x, affinities, rank, positions) -> torch.Tensor:
        hidden = x.to(self.dtype)
        local = NF.get_local_expert_affinities(
            affinities, self._local_ids(rank, x.device)
        )
        padding_mask = None
        if positions is not None:
            # The prefill bucket pads after the last real token.
            last = torch.argmax(positions)
            padding_mask = torch.arange(positions.shape[0], device=x.device) <= last
        masked, token_to_id, block_to_expert, conditions = NF.build_blockwise_mapping(
            expert_affinities=local,
            num_local_experts=self.num_local,
            num_experts_per_token=self.top_k,
            block_size=MOE_BLOCK_SIZE,
            moe_group=self.tp_group,
            tp_degree=1,
            padding_mask=padding_mask,
        )
        out = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=hidden,
            expert_affinities_masked=masked,
            gate_up_proj_weight=self.gate_up_weight,
            down_proj_weight=self.down_weight,
            activation_function=ActFnType.SiLU,
            block_size=MOE_BLOCK_SIZE,
            token_position_to_id=token_to_id.to(torch.int32),
            block_to_expert=block_to_expert.to(torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )
        return out[: x.shape[0]].float()

    def _decode(self, x, affinities, index, rank) -> torch.Tensor:
        hidden = x.to(self.dtype)
        # NF.moe_tkg has no torch fallback. Use the fused-layout torch path
        # when its kernel gate is False (CPU mode).
        eligible = _can_use_moe_tkg(hidden, self.down_weight)
        if not eligible:
            local = NF.get_local_expert_affinities(
                affinities, self._local_ids(rank, x.device)
            )
            return ops.fused_experts_forward(
                x, local, self.gate_up_weight, self.down_weight
            )
        rank_id = _rank_base(rank, 1, x.device).reshape(1, 1)
        out = NF.moe_tkg(
            hidden,
            self.gate_up_weight,
            self.down_weight,
            # The validated moe_tkg path reads bf16 affinities.
            affinities.to(self.dtype),
            index,
            is_all_expert=True,
            rank_id=rank_id,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            activation_fn=ActFnType.SiLU,
            # The kernel writes the hidden dtype (bf16). Its validation does
            # not accept an fp32 output. The all-reduce adds in fp32.
        )
        return out.float()

    def partial(
        self,
        x: torch.Tensor,
        rank: torch.Tensor | None,
        prefill: bool = True,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the fp32 output of the local experts before the all-reduce.

        The router uses ``x`` in fp32. The experts use ``x`` in bf16.
        """
        affinities, index = self.route(x)
        if prefill:
            return self._prefill(x, affinities, rank, positions)
        return self._decode(x, affinities, index, rank)


class MiMoV2DecoderLayer(nn.Module):
    def __init__(self, config: MiMoV2Config, layer_idx: int):
        super().__init__()
        h, eps, dt = config.hidden_size, config.layernorm_epsilon, config.torch_dtype
        self.layer_idx = layer_idx
        self.input_layernorm = MiMoV2RMSNorm(h, eps, dt)
        self.post_attention_layernorm = MiMoV2RMSNorm(h, eps, dt)
        self.self_attn = MiMoV2Attention(config, layer_idx)
        self.is_moe = config.is_moe_layer(layer_idx)
        self.mlp = MiMoV2MoE(config) if self.is_moe else MiMoV2DenseMLP(config)

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        rank: torch.Tensor | None,
    ) -> torch.Tensor:
        # ``hidden`` is the fp32 residual stream. Each block returns fp32.
        prefill = is_prefill_meta(_layer_meta(attn_metadata, self.layer_idx))
        residual = hidden
        hidden = self.input_layernorm(hidden)
        hidden = residual + self.self_attn(hidden, positions, attn_metadata)
        residual = hidden
        hidden = self.post_attention_layernorm(hidden)
        if self.is_moe:
            mlp = self.mlp(hidden, rank, prefill, positions)
        else:
            mlp = self.mlp(hidden)
        return residual + mlp
