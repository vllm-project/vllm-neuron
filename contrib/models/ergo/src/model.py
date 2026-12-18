# SPDX-License-Identifier: Apache-2.0
"""
Amazon Ergo (``ErgoForCausalLM``) text model for vLLM on Neuron.

Base: vllm_neuron/model/qwen3/model.py (dense TP, pre-RoPE QK-norm kernels).
Ergo-specific changes (transcribed from the vLLM Ergo reference + ops *_native):
  - 64 layers; layer i is global (NoPE, full causal) when (i+1) % 4 == 0, else
    local (interleaved RoPE, 512-token sliding window).
  - QK RMSNorm before RoPE. Interleaved RoPE is mapped to the kernels' half-split
    RoPE by permuting the head_dim of Q/K weights and the q/k norm weights.
  - Sandwich norms + learned residual mix, residual stream kept in fp32:
      branch = rms(branch) * post_w ; residual = bc*branch + rc*residual
  - Layer 0: dense ReLU^2 FFN (I=32768). Layers 1..: MoE, 256 experts top-8,
    sigmoid routing w/ selection bias, renorm, x2.83; non-gated ReLU^2 experts
    (I=4096) with per-expert output RMSNorm BEFORE the weighted sum; ReLU^2
    shared expert (I=8192) whose output is RMS-normed before being added.
  - Expert weights stay MXFP8 (e4m3 + UE8M0 scale per 32 along K) in HBM and
    are dequantized to bf16 inside the graph.

Parallelism: TP = world (64 on trn2.48xlarge). Attention heads / dense FFN /
shared expert / vocab sharded by TP; routed experts partitioned over the same
ranks (EP = TP, 4 experts per rank). The per-expert norm needs full expert
outputs, so each rank computes its local experts on ALL tokens ("all-expert")
and one collective sums [routed | shared] partials.

Hand-rolled (blockers): MoE expert compute + router — NF.moe_cte/moe_block_tkg
apply the affinity-weighted sum inside the kernel and have no per-expert output
norm hook, and do not take non-gated ReLU^2 in the decode kernel.
"""

import logging

import torch
from nkilib.core.utils.common_types import NormType
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import ErgoNeuronConfig

logger = logging.getLogger(__name__)


def _perm_interleave_to_half(d: int) -> torch.Tensor:
    """Index list mapping half-split layout <- interleaved layout:
    new[j] = old[perm[j]], perm = [0,2,4,...,d-2, 1,3,...,d-1]."""
    # Explicit CPU device: the model is built under torch.device("meta"), and a meta index tensor
    # captured by the weight-loader closures turned the permuted Q/K weights into NaN (B1).
    return torch.cat(
        [torch.arange(0, d, 2, device="cpu"), torch.arange(1, d, 2, device="cpu")]
    )


def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.to(torch.float32)
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.to(torch.float32)


def _relu2(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x.to(torch.float32)).square().to(torch.bfloat16)


def _loader(fn) -> SafetensorsWeightLoader:
    return SafetensorsWeightLoader(transform=fn)


# =============================================================================
# Norm / residual-mix parameters
# =============================================================================
class ErgoNorm(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size, dtype=torch.float32))


class ErgoResidualMix(nn.Module):
    """sigmoid(s) * branch + sqrt(1 - sigmoid(s)^2) * residual (stable form)."""

    def __init__(self, size: int):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(size, dtype=torch.float32))

    def coefs(self):
        s = self.scale.to(torch.float32)
        sig = torch.sigmoid(s)
        rc = torch.where(
            s < 1.0,
            torch.sqrt(torch.clamp(1.0 - sig * sig, min=0.0)),
            sig * torch.sqrt(2.0 * torch.exp(-s) + torch.exp(-2.0 * s)),
        )
        return sig, rc


class ErgoRotaryEmbedding(nn.Module):
    """Half-split cos/sin [T, Dh] (weights are permuted to make this equal to
    the checkpoint's interleaved RoPE)."""

    def __init__(self, config: ErgoNeuronConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim

    def forward(self, position_ids, device, dtype):
        inv = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device)
                / self.head_dim
            )
        )
        freqs = position_ids[:, None].float() * inv[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


# =============================================================================
# Attention
# =============================================================================
class ErgoAttention(nn.Module):
    def __init__(self, config: ErgoNeuronConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5
        self.eps = config.rms_norm_eps
        self.is_local = config.is_local_layer(layer_idx)
        self.sliding_window = config.local_attention_window if self.is_local else None

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.nh = self.num_attention_heads // self.world_size
        if self.world_size >= self.num_key_value_heads:
            self.nkh = 1
            self.kv_replicas = self.world_size // self.num_key_value_heads
        else:
            self.nkh = self.num_key_value_heads // self.world_size
            self.kv_replicas = 1
        self.num_key_value_heads_per_rank = self.nkh
        self.groups = self.nh // self.nkh

        self.q_size = self.nh * self.head_dim
        self.kv_size = self.nkh * self.head_dim
        self.qkv_split_indices = [self.q_size, self.q_size + self.kv_size]

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(
                self.hidden_size, self.q_size + 2 * self.kv_size, dtype=self.dtype
            )
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(self.q_size, self.hidden_size, dtype=self.dtype)
        )
        self.q_norm_weight = nn.Parameter(torch.ones(self.head_dim, dtype=self.dtype))
        self.k_norm_weight = nn.Parameter(torch.ones(self.head_dim, dtype=self.dtype))

        self.k_cache = None
        self.v_cache = None
        self.k_scale = None
        self.v_scale = None
        self.k_scale_float = 1.0
        self.v_scale_float = 1.0
        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        D, NQ, NKV = self.head_dim, self.num_attention_heads, self.num_key_value_heads
        perm = _perm_interleave_to_half(D)
        nh, nkh, rep = self.nh, self.nkh, self.kv_replicas

        def qkv(slices, rank):
            w = slices[0]  # [NQ*D + 2*NKV*D, H] (out, in)
            q = w[rank * nh * D : (rank + 1) * nh * D, :].view(nh, D, -1)[:, perm, :]
            kv0 = (rank // rep) * nkh if rep > 1 else rank * nkh
            k = w[NQ * D + kv0 * D : NQ * D + (kv0 + nkh) * D, :].view(nkh, D, -1)[
                :, perm, :
            ]
            v = w[(NQ + NKV) * D + kv0 * D : (NQ + NKV) * D + (kv0 + nkh) * D, :]
            out = torch.cat([q.reshape(nh * D, -1), k.reshape(nkh * D, -1), v], 0)
            return out.t().contiguous()

        def o(slices, rank):
            w = slices[0]  # [H, NQ*D] (out, in)
            return w[:, rank * nh * D : (rank + 1) * nh * D].t().contiguous()

        dt = self.dtype

        def norm(slices, rank):
            # ckpt q_norm/k_norm are F32, params are bf16. The pipelined loader does not convert a
            # transform's output dtype (F32 -> bf16 came out as NaN, B1), so cast here.
            return slices[0][:][perm].to(dt).contiguous()

        set_weight_loader(self.qkv_proj_weight, _loader(qkv))
        set_weight_loader(self.o_proj_weight, _loader(o))
        set_weight_loader(self.q_norm_weight, _loader(norm))
        set_weight_loader(self.k_norm_weight, _loader(norm))

    def _cos_sin(self, position_embeddings):
        cos, sin = position_embeddings
        if self.is_local:
            return cos, sin
        return torch.ones_like(cos), torch.zeros_like(sin)  # NoPE

    def forward(self, hidden_states, positions, position_embeddings, attn_metadata):
        name = f"layers.{self.layer_idx}.self_attn"
        if (
            attn_metadata[name]["max_query_len"]
            <= attn_metadata[name]["decode_token_threshold"]
        ):
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        return self.forward_prefill(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    def _write_kv(self, k, v, slot_mapping, block_size):
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        if self.k_cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            k_flat = (
                (k.reshape(-1, self.head_dim) * self.k_scale)
                .clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
                .to(self.k_cache.dtype)
            )
            v_flat = (
                (v.reshape(-1, self.head_dim) * self.v_scale)
                .clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
                .to(self.v_cache.dtype)
            )
        else:
            k_flat = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
            v_flat = v.reshape(-1, self.head_dim).to(self.v_cache.dtype)
        heads = torch.arange(
            self.nkh, dtype=torch.long, device=k.device
        ).repeat_interleave(slot_mapping.shape[0])
        idx = (block_indices.repeat(self.nkh), heads, position_indices.repeat(self.nkh))
        self.k_cache.index_put_(idx, k_flat)
        self.v_cache.index_put_(idx, v_flat)

    def forward_prefill(
        self, hidden_states, positions, position_embeddings, attn_metadata
    ):
        hidden_states = hidden_states.to(self.dtype)
        tokens = hidden_states.shape[0]
        cos, sin = self._cos_sin(position_embeddings)
        qkv = self._qkv_kernel(hidden_states, cos, sin)
        return self._prefill_attn(qkv, tokens, attn_metadata)

    def _qkv_kernel(self, hidden_states, cos, sin):
        return NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            cos_cache=cos.unsqueeze(0),
            sin_cache=sin.unsqueeze(0),
            num_q_heads=self.nh,
            num_kv_heads=self.nkh,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.eps,
            qk_norm_pre_rope_q_gamma=self.q_norm_weight.view(1, -1),
            qk_norm_pre_rope_k_gamma=self.k_norm_weight.view(1, -1),
        ).squeeze(0)

    def _prefill_attn(self, qkv, tokens, attn_metadata):
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, self.nh, self.head_dim).transpose(0, 1)
        k = k.view(tokens, self.nkh, self.head_dim).transpose(0, 1)
        v = v.view(tokens, self.nkh, self.head_dim).transpose(0, 1)

        name = f"layers.{self.layer_idx}.self_attn"
        md = attn_metadata[name]
        slot_mapping, block_size = md["slot_mapping"], md["block_size"]
        self._write_kv(k, v, slot_mapping, block_size)

        kv_segment_size = md.get("kv_segment_size")
        if kv_segment_size:
            attn = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=md["block_table_tensor"],
                prior_tokens=md.get("cached_seq_len"),
                block_size=block_size,
                kv_segment_size=kv_segment_size,
                scale=self.scaling / self.k_scale_float,
                sliding_window=self.sliding_window,
                tp_q=True,
                tp_out=True,
            )
            if self.v_scale_float != 1.0:
                attn = attn / self.v_scale_float
        else:
            k = k.repeat_interleave(self.groups, dim=0)
            v = v.repeat_interleave(self.groups, dim=0)
            attn = NF.flash_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v,
                scale=self.scaling,
                sliding_window=self.sliding_window,
                tp_q=False,
                tp_out=True,
            )
        out = NF.o_proj(attn.unsqueeze(0), self.o_proj_weight, None).squeeze(0)
        if self.world_size > 1:
            out = self.tp_group.reduce_scatter(out, dim=0)
        return out.contiguous()

    def forward_decode(
        self, hidden_states, positions, position_embeddings, attn_metadata
    ):
        name = f"layers.{self.layer_idx}.self_attn"
        md = attn_metadata[name]
        slot_mapping, block_size = md["slot_mapping"], md["block_size"]
        block_table = md["block_table_tensor"]
        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S = tokens // B
        S_ctx = md["max_blocks_per_seq"] * block_size
        X = hidden_states.to(self.dtype).view(B, S, hidden)

        cos, sin = self._cos_sin(position_embeddings)
        half = self.head_dim // 2
        cos_k = (
            cos[:, :half]
            .reshape(B, S, half)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )
        sin_k = (
            sin[:, :half]
            .reshape(B, S, half)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )

        pos = positions.reshape(1, B * S)
        start = None
        if self.sliding_window is not None:
            off = md.get("swa_kv_pos_offset")
            if off is not None:
                pos = torch.clamp(
                    pos - off.view(B, 1).expand(B, S).reshape(1, B * S), min=0
                )
            start = torch.clamp(pos - self.sliding_window + 1, min=0)
        mask = NF.gen_attention_decode_mask(
            pos_ids=pos.to(torch.float32),
            bs=B,
            q_head=self.nh,
            s_active=S,
            s_prior=S_ctx,
            start_pos=start.to(torch.float32) if start is not None else None,
            block_len=block_size,
            kv_heads=NF.cache_kv_heads(self.v_cache),
        )
        k_cache = (
            self.k_cache.squeeze(1)
            if (self.nkh == 1 and self.k_cache.dim() == 4)
            else self.k_cache
        )
        v_cache = (
            self.v_cache.squeeze(1)
            if (self.nkh == 1 and self.v_cache.dim() == 4)
            else self.v_cache
        )
        output, K_new, V_new = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.eps,
            rmsnorm_QK_pre_rope_W_Q=self.q_norm_weight.view(1, -1),
            rmsnorm_QK_pre_rope_W_K=self.k_norm_weight.view(1, -1),
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_k,
            sin=sin_k,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table.to(torch.int32),
            K_cache=k_cache,
            V_cache=v_cache,
            attention_mask=mask,
            softmax_scale=self.scaling / self.k_scale_float,
            sink=None,
            update_cache=False,
            W_out=self.o_proj_weight / self.v_scale_float,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            k_scale=self.k_scale,
            v_scale=self.v_scale,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )
        nkh = self.nkh
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        n = slot_mapping.shape[0]
        k_new = (
            K_new.permute(1, 2, 0)
            .reshape(B, nkh, S, self.head_dim)
            .transpose(0, 1)
            .reshape(-1, self.head_dim)
        )
        v_new = V_new.transpose(0, 1).reshape(-1, self.head_dim)
        heads = torch.arange(
            nkh, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(n)
        idx = (block_indices.repeat(nkh), heads, position_indices.repeat(nkh))
        self.k_cache.index_put_(idx, k_new.to(self.k_cache.dtype))
        self.v_cache.index_put_(idx, v_new.to(self.v_cache.dtype))
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output


# =============================================================================
# FFN: dense layer 0, MoE layers 1..
# =============================================================================
class ErgoDenseFFN(nn.Module):
    """Layer-0 dense ReLU^2 FFN, intermediate sharded by TP; returns PARTIALS."""

    def __init__(self, config: ErgoNeuronConfig):
        super().__init__()
        tp = get_tp_group().world_size
        H, I = config.hidden_size, config.first_dense_intermediate_size
        self.ip = I // tp
        self.up_weight = nn.Parameter(torch.empty(H, self.ip, dtype=config.torch_dtype))
        self.down_weight = nn.Parameter(
            torch.empty(self.ip, H, dtype=config.torch_dtype)
        )
        ip = self.ip
        # ckpt up.weight [I, H] (out,in); down.weight [H, I] (out,in)
        set_weight_loader(
            self.up_weight,
            _loader(lambda s, r: s[0][r * ip : (r + 1) * ip, :].t().contiguous()),
        )
        set_weight_loader(
            self.down_weight,
            _loader(lambda s, r: s[0][:, r * ip : (r + 1) * ip].t().contiguous()),
        )

    def partials(self, x):
        return _relu2(x @ self.up_weight) @ self.down_weight


class ErgoMoE(nn.Module):
    def __init__(self, config: ErgoNeuronConfig):
        super().__init__()
        tp = get_tp_group().world_size
        H, I, E = config.hidden_size, config.moe_intermediate_size, config.num_experts
        self.H, self.I, self.E, self.tp = H, I, E, tp
        self.L = E // tp
        self.top_k = config.num_experts_per_tok
        self.rsf = config.moe_routed_scaling_factor or 1.0
        self.eps = config.rms_norm_eps
        L = self.L
        # router (replicated, fp32)
        self.gate_weight = nn.Parameter(torch.empty(H, E, dtype=torch.float32))
        self.router_bias = nn.Parameter(torch.zeros(E, dtype=torch.float32))
        # local experts, MXFP8
        self.up_w = nn.Parameter(
            torch.empty(L, I, H, dtype=torch.float8_e4m3fn), requires_grad=False
        )
        self.up_s = nn.Parameter(
            torch.empty(L, I, H // 32, dtype=torch.uint8), requires_grad=False
        )
        self.down_w = nn.Parameter(
            torch.empty(L, H, I, dtype=torch.float8_e4m3fn), requires_grad=False
        )
        self.down_s = nn.Parameter(
            torch.empty(L, H, I // 32, dtype=torch.uint8), requires_grad=False
        )
        self.out_norm = nn.Parameter(torch.ones(L, H, dtype=torch.float32))
        # shared expert, TP-sharded intermediate
        Is = config.shared_intermediate_size
        self.isp = Is // tp
        isp = self.isp
        self.shared_up = nn.Parameter(torch.empty(H, isp, dtype=config.torch_dtype))
        self.shared_down = nn.Parameter(torch.empty(isp, H, dtype=config.torch_dtype))
        self.shared_norm = nn.Parameter(torch.ones(H, dtype=torch.float32))

        ex = lambda s, r: s[0][r * L : (r + 1) * L].contiguous()

        # B2: trn2 compiles with --experimental-unsafe-fp8e4m3fn-as-fp8e4m3, so a byte with exponent
        # 15 (|x| >= 256, ~5-9% of Ergo expert weights) reads as inf/NaN. Halve every value and add 1
        # to the UE8M0 block scale: same dequantized weight, max 224, exponent 15 never used. e4m3 and
        # e4m3fn agree on exponents 0..14; only the lowest subnormal bit is rounded.
        def ex_w(s, r):
            w = s[0][r * L : (r + 1) * L]
            return (w.to(torch.float32) * 0.5).to(torch.float8_e4m3fn).contiguous()

        def ex_s(s, r):
            return (
                (s[0][r * L : (r + 1) * L].to(torch.int16) + 1)
                .clamp(max=254)
                .to(torch.uint8)
                .contiguous()
            )

        for p in (self.up_w, self.down_w):
            set_weight_loader(p, _loader(ex_w))
        for p in (self.up_s, self.down_s):
            set_weight_loader(p, _loader(ex_s))
        set_weight_loader(self.out_norm, _loader(ex))
        set_weight_loader(
            self.gate_weight, _loader(lambda s, r: s[0][:].to(torch.float32))
        )
        # ckpt shared_up_proj [H, Is] (in,out); shared_down_proj [Is, H] (in,out)
        set_weight_loader(
            self.shared_up,
            _loader(lambda s, r: s[0][:, r * isp : (r + 1) * isp].contiguous()),
        )
        set_weight_loader(
            self.shared_down,
            _loader(lambda s, r: s[0][r * isp : (r + 1) * isp, :].contiguous()),
        )

    @staticmethod
    def _dequant(w8, s8):
        L, N, K = w8.shape
        scale = torch.exp2(s8.to(torch.float32) - 127.0).to(torch.bfloat16)
        return (
            w8.to(torch.bfloat16).view(L, N, K // 32, 32) * scale.unsqueeze(-1)
        ).view(L, N, K)

    def _affinities(self, x):
        """[T, E] fp32: renormalized, scaled sigmoid weights on the top-k
        experts selected by score + bias; 0 elsewhere. Iterative argmax
        (torch.topk lowers to an unsupported sort on trn2)."""
        logits = x.to(torch.float32) @ self.gate_weight
        scores = torch.sigmoid(logits)
        cur = scores + self.router_bias
        ids = torch.arange(self.E, device=x.device)
        sel = torch.zeros_like(scores, dtype=torch.bool)
        for _ in range(self.top_k):
            onehot = ids[None, :] == torch.argmax(cur, dim=-1, keepdim=True)
            sel = sel | onehot
            cur = cur.masked_fill(onehot, float("-inf"))
        w = scores * sel.to(scores.dtype)
        return w / w.sum(-1, keepdim=True) * self.rsf

    def partials(self, x, rank):
        """x: [T, H] bf16 (all tokens). Returns fp32 [T, H] routed partial
        (local experts) and bf16 [T, H] shared partial."""
        T = x.shape[0]
        aff = self._affinities(x).view(T, self.tp, self.L)
        local = torch.index_select(aff, 1, rank.reshape(1).to(torch.int64)).view(
            T, self.L
        )  # [T, L]
        wu = self._dequant(self.up_w, self.up_s)  # [L, I, H]
        wd = self._dequant(self.down_w, self.down_s)  # [L, H, I]
        h = torch.matmul(x.unsqueeze(0), wu.transpose(1, 2))  # [L, T, I]
        h = _relu2(h)
        y = torch.matmul(h, wd.transpose(1, 2)).to(torch.float32)  # [L, T, H]
        y = (
            y
            * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
            * self.out_norm.unsqueeze(1)
        )
        y = y.to(torch.bfloat16).to(torch.float32)
        routed = (y * local.t().unsqueeze(-1)).sum(0)  # [T, H] fp32
        shared = _relu2(x @ self.shared_up) @ self.shared_down  # [T, H] bf16 partial
        return routed, shared


# =============================================================================
# Decoder layer
# =============================================================================
class ErgoDecoderLayer(nn.Module):
    def __init__(self, config: ErgoNeuronConfig, layer_idx: int):
        super().__init__()
        H = config.hidden_size
        self.layer_idx = layer_idx
        self.eps = config.rms_norm_eps
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.attention_norm = ErgoNorm(H)
        self.self_attn = ErgoAttention(config, layer_idx)
        self.post_attention_norm = ErgoNorm(H)
        self.post_attention_residual = ErgoResidualMix(H)
        self.ffn_norm = ErgoNorm(H)
        self.post_ffn_norm = ErgoNorm(H)
        self.post_ffn_residual = ErgoResidualMix(H)
        self.is_moe = config.is_moe_layer(layer_idx)
        self.mlp = ErgoMoE(config) if self.is_moe else ErgoDenseFFN(config)

    def _mix(self, branch, residual, post_norm, mix):
        branch = _rms(branch, post_norm.weight, self.eps)
        bc, rc = mix.coefs()
        return bc * branch + rc * residual

    def forward(self, residual, positions, position_embeddings, attn_metadata, rank):
        name = f"layers.{self.layer_idx}.self_attn"
        md = attn_metadata[name]
        is_prefill = md["max_query_len"] > md["decode_token_threshold"]

        x = _rms(residual, self.attention_norm.weight, self.eps).to(torch.bfloat16)
        a = self.self_attn(x, positions, position_embeddings, attn_metadata)
        residual = self._mix(
            a, residual, self.post_attention_norm, self.post_attention_residual
        )
        f_in = _rms(residual, self.ffn_norm.weight, self.eps).to(torch.bfloat16)

        if is_prefill and self.world_size > 1:
            f_in = self.tp_group.all_gather(f_in, dim=0)
        H = f_in.shape[-1]
        if self.is_moe:
            routed, shared = self.mlp.partials(f_in, rank)
            packed = torch.cat([routed, shared.to(torch.float32)], dim=-1)
        else:
            packed = self.mlp.partials(f_in).to(torch.float32)
        if self.world_size > 1:
            if is_prefill:
                packed = self.tp_group.reduce_scatter(packed, dim=0)
            else:
                self.tp_group.all_reduce(packed)
        if self.is_moe:
            routed = packed[:, :H].to(torch.bfloat16).to(torch.float32)
            s = packed[:, H:]
            s = (
                s
                * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + self.eps)
                * self.mlp.shared_norm
            )
            branch = (routed + s.to(torch.bfloat16).to(torch.float32)).to(
                torch.bfloat16
            )
        else:
            branch = packed.to(torch.bfloat16)
        return self._mix(branch, residual, self.post_ffn_norm, self.post_ffn_residual)


# =============================================================================
# Backbone + LM head
# =============================================================================
class ErgoModel(nn.Module):
    def __init__(self, config: ErgoNeuronConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=torch.float32,
            tp_group=self.tp_group.device_group,
        )
        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
                pad_shard=True,
            ),
        )
        self.layers = nn.ModuleList(
            [ErgoDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = ErgoNorm(config.hidden_size)
        self.rotary_emb = ErgoRotaryEmbedding(config)
        self.aux_hidden_state_layers = []

    def forward(
        self,
        input_ids,
        positions,
        attn_metadata=None,
        rank=None,
        inputs_embeds=None,
        is_token_ids=None,
    ):
        md = attn_metadata["layers.0.self_attn"]
        is_prefill = md["max_query_len"] > md["decode_token_threshold"]
        residual = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        ).to(torch.float32)
        position_embeddings = self.rotary_emb(
            positions, device=residual.device, dtype=torch.bfloat16
        )
        if rank is None:
            rank = torch.zeros(1, dtype=torch.int32, device=residual.device)
        for layer in self.layers:
            residual = layer(
                residual, positions, position_embeddings, attn_metadata, rank
            )
        h = _rms(residual, self.norm.weight, self.config.rms_norm_eps).to(
            torch.bfloat16
        )
        if is_prefill and self.world_size > 1:
            h = self.tp_group.all_gather(h, dim=0)
        return h, []


class ErgoForCausalLMNeuron(nn.Module):
    def __init__(self, config: ErgoNeuronConfig):
        super().__init__()
        self.config = config
        self.model = ErgoModel(config)
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._gather_logits = (nc is not None and nc.max_logprobs != 0) or (
            nc is not None and nc.debug_logits_dir is not None
        )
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
                self.on_device_sampling_config, process_group=self.tp_group.device_group
            )

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        positions,
        inputs_embeds=None,
        is_token_ids=None,
        attn_metadata=None,
        sampling_positions=None,
        sampling_params=None,
        spec_decode_metadata=None,
        logit_mask=None,
        rank=None,
        **kwargs,
    ):
        positions = positions.to(torch.int32)
        md = attn_metadata["layers.0.self_attn"]
        is_prefill = md["max_query_len"] > md["decode_token_threshold"]
        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt Length ({T}) must be > world_size ({self.world_size}) for SP."
            )
        h, _ = self.model(input_ids, positions, attn_metadata=attn_metadata, rank=rank)
        h = torch.index_select(h, 0, sampling_positions)
        logits = self.lm_head(h)
        if self.on_device_sampling_config is None:
            return logits
        sampled = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        gathered = (
            self.tp_group.all_gather(logits, dim=1) if self._gather_logits else None
        )
        return sampled, gathered

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        return cls(ErgoNeuronConfig.from_configs(hf_config, neuron_config))

    def get_kv_spec(self):
        return KVSpec(
            layers=[
                LayerSpec(
                    name=f"layers.{i}.self_attn",
                    num_kv_heads=l.self_attn.nkh,
                    head_size=l.self_attn.head_dim,
                    dtype=l.self_attn.dtype,
                    sliding_window_size=l.self_attn.sliding_window,
                    chunk_size=None,
                )
                for i, l in enumerate(self.model.layers)
            ]
        )

    def bind_kv_cache(self, kv_caches):
        for i, l in enumerate(self.model.layers):
            l.self_attn.k_cache, l.self_attn.v_cache = kv_caches[
                f"layers.{i}.self_attn"
            ]

    def load_weights(self, checkpoint_path, device, cache_dir):
        m = {
            "model.embed_tokens.weight": "tok_embeddings.weight",
            "lm_head.weight": "output.weight",
            "model.norm.weight": "norm.weight",
        }
        for i, layer in enumerate(self.model.layers):
            p, c = f"model.layers.{i}", f"layers.{i}"
            m[f"{p}.self_attn.qkv_proj_weight"] = f"{c}.attention.wqkv.weight"
            m[f"{p}.self_attn.o_proj_weight"] = f"{c}.attention.wo.weight"
            m[f"{p}.self_attn.q_norm_weight"] = f"{c}.attention.q_norm.weight"
            m[f"{p}.self_attn.k_norm_weight"] = f"{c}.attention.k_norm.weight"
            for n in (
                "attention_norm",
                "post_attention_norm",
                "ffn_norm",
                "post_ffn_norm",
            ):
                m[f"{p}.{n}.weight"] = f"{c}.{n}.weight"
            for n in ("post_attention_residual", "post_ffn_residual"):
                m[f"{p}.{n}.scale"] = f"{c}.{n}.scale"
            f = f"{c}.feed_forward"
            if layer.is_moe:
                m[f"{p}.mlp.gate_weight"] = f"{f}.gate_kernel"
                m[f"{p}.mlp.router_bias"] = f"{f}.router_bias"
                m[f"{p}.mlp.up_w"] = f"{f}.up_proj"
                m[f"{p}.mlp.up_s"] = f"{f}.up_proj_scale"
                m[f"{p}.mlp.down_w"] = f"{f}.down_proj"
                m[f"{p}.mlp.down_s"] = f"{f}.down_proj_scale"
                m[f"{p}.mlp.out_norm"] = f"{f}.expert_output_norm.scale"
                m[f"{p}.mlp.shared_up"] = f"{f}.shared_up_proj"
                m[f"{p}.mlp.shared_down"] = f"{f}.shared_down_proj"
                m[f"{p}.mlp.shared_norm"] = f"{f}.shared_expert_output_norm.scale"
            else:
                m[f"{p}.mlp.up_weight"] = f"{f}.up.weight"
                m[f"{p}.mlp.down_weight"] = f"{f}.down.weight"
        ckpt = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        sd = ckpt.load_sharded_pipelined(
            self.rank, self.world_size, self, m, device
        ).state_dict
        self._load_kv_cache_scales(device)
        self.load_state_dict(sd, strict=False, assign=True)
        if self.rank == 0:
            missing = sorted(set(self.state_dict()) - set(sd))
            if missing:
                logger.warning(
                    "Ergo: %d parameters not loaded: %s", len(missing), missing[:20]
                )

    def load_weights_lite(self, checkpoint_path, device, cache_dir):
        self._load_kv_cache_scales(device)

    def _load_kv_cache_scales(self, device):
        from vllm.config import get_current_vllm_config

        from vllm_neuron.utils.dtype_utils import QUANTIZED_KV_CACHE_DTYPES

        if (
            get_current_vllm_config().cache_config.cache_dtype
            not in QUANTIZED_KV_CACHE_DTYPES
        ):
            return
        for layer in self.model.layers:
            a = layer.self_attn
            a.k_scale = torch.ones(1, 1, dtype=torch.bfloat16, device=device)
            a.v_scale = torch.ones(1, 1, dtype=torch.bfloat16, device=device)
            a.k_scale_float = a.v_scale_float = 1.0
