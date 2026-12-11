# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Step-3.7-Flash shared layers: parallel layout, RMSNorm, RoPE, dense MLP.

>>> PARALLELISM <<<
The model runs on one TP group of ``world`` ranks (TP 64 on one
``trn2.48xlarge`` at LNC 2). The attention head counts (64 and 96) and the KV
head count (8) do not divide by 64, so the model splits the group into
``ep_degree`` replicas of a ``tp_sub``-rank sub-group:

- Attention, the dense MLP and the shared expert shard by ``tp_sub``. Each
  replica holds the same shard. The output projection weights are divided by
  ``ep_degree`` at load time, so one all-reduce over the full group gives the
  correct sum. ``ep_degree`` is a power of two, so the division is exact.
- The routed experts shard by ``ep_degree`` on the expert dimension and by
  ``tp_sub`` on the intermediate dimension.

Rank ``r`` has ``ep_rank = r // tp_sub`` and ``sub_rank = r % tp_sub``.
"""

import math
from dataclasses import dataclass

import nki.language as nl
import torch
import torch.nn.functional as F
from nkilib.core.mlp.mlp_parameters import TKG_BS_SEQLEN_THRESHOLD
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.functional.mlp import _can_use_kernel as mlp_can_use_kernel
from vllm_neuron.functional.moe.moe_cte import _can_use_moe_cte_kernel
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

from .config import Step3p7Config

DEFAULT_TP_SUB = 4

# Tokens in each block of the blockwise MoE CTE kernel.
MOE_CTE_BLOCK_SIZE = 256


@dataclass(frozen=True)
class ParallelLayout:
    world: int
    rank: int
    tp_sub: int
    ep_degree: int

    @property
    def sub_rank(self) -> int:
        return self.rank % self.tp_sub

    @property
    def ep_rank(self) -> int:
        return self.rank // self.tp_sub


def make_layout(config: Step3p7Config, world: int, rank: int) -> ParallelLayout:
    """Build the layout. A neuron_config ep_degree above 1 overrides the default.

    Example:
        >>> make_layout(cfg, 64, 5)
        ParallelLayout(world=64, rank=5, tp_sub=4, ep_degree=16)
    """
    nc = config.neuron_config
    ep = getattr(nc, "ep_degree", 1) if nc is not None else 1
    if ep > 1:
        tp_sub = world // ep
    else:
        tp_sub = min(DEFAULT_TP_SUB, world)
        ep = world // tp_sub
    if tp_sub < 1 or tp_sub * ep != world:
        raise ValueError(
            f"World size {world} does not divide into tp_sub {tp_sub} x ep {ep}. "
            "Use a world size that is a multiple of the ep_degree."
        )
    if ep & (ep - 1):
        raise ValueError(
            f"ep_degree {ep} is not a power of two. The replica output scale "
            "is then not exact. Use a power-of-two world size."
        )
    return ParallelLayout(world=world, rank=rank, tp_sub=tp_sub, ep_degree=ep)


def row_loader(
    shard_rows: int, sub_rank: int, scale: float = 1.0, transpose_cols: bool = False
) -> SafetensorsWeightLoader:
    """Load one shard of a 2D weight. Concatenate the shards of all slices.

    With ``transpose_cols`` the shard is on dim 1 (a row-parallel weight).
    """

    def transform(slices, rank):
        start, end = sub_rank * shard_rows, (sub_rank + 1) * shard_rows
        parts = []
        for s in slices:
            part = s[:, start:end] if transpose_cols else s[start:end, :]
            parts.append(part)
        out = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
        if scale != 1.0:
            out = (out.float() * scale).to(out.dtype)
        return out

    return SafetensorsWeightLoader(transform=transform)


def transposed_row_loader(
    shard_rows: int, sub_rank: int, scale: float = 1.0, transpose_cols: bool = False
) -> SafetensorsWeightLoader:
    """Load one shard of a 2D weight like ``row_loader``, then transpose it.

    The NKI kernels take the input dim first: [H, I] for gate and up, and
    [I, H] for down.
    """
    inner = row_loader(shard_rows, sub_rank, scale, transpose_cols)

    def transform(slices, rank):
        return inner.transform(slices, rank).t().contiguous()

    return SafetensorsWeightLoader(transform=transform)


def fp32_loader() -> SafetensorsWeightLoader:
    """Load a full tensor and convert it to fp32. The conversion is exact."""
    return SafetensorsWeightLoader(transform=lambda slices, rank: slices[0][:].float())


def permuted_fp32_loader(order: list[int]) -> SafetensorsWeightLoader:
    """Load a 1D tensor in the dim ``order`` and convert it to fp32."""

    def transform(slices, rank):
        # Make the index at load time. The runner builds the model in a meta
        # device context. A meta index on a CPU tensor gives no error, but it
        # returns memory that is not initialized.
        full = slices[0][:]
        index = torch.tensor(order, dtype=torch.long, device=full.device)
        return full[index].float()

    return SafetensorsWeightLoader(transform=transform)


class Step3p7RMSNorm(nn.Module):
    """Zero-centered RMSNorm: fp32 normalization, then a ``(1 + weight)`` scale.

    The weight is kept in fp32. The bf16 checkpoint value converts exactly.
    """

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim, dtype=torch.float32))
        self.weight.weight_loader = fp32_loader()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * (1.0 + self.weight.float())).type_as(x)


def compute_inv_freq(config: Step3p7Config, layer_type: str) -> torch.Tensor:
    """Compute the RoPE inverse frequencies for one layer type in fp32.

    The llama3 branch applies the llama 3.1 frequency smoothing.
    """
    params = config.rope_parameters[layer_type]
    dim = config.rotary_dim(layer_type)
    base = float(params["rope_theta"])
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if params.get("rope_type", "default") != "llama3":
        return inv_freq
    factor = float(params["factor"])
    low = float(params["low_freq_factor"])
    high = float(params["high_freq_factor"])
    old_len = float(params["original_max_position_embeddings"])
    low_wavelen = old_len / low
    high_wavelen = old_len / high
    wavelen = 2 * math.pi / inv_freq
    inv_l = torch.where(wavelen > low_wavelen, inv_freq / factor, inv_freq)
    smooth = (old_len / wavelen - low) / (high - low)
    smoothed = (1 - smooth) * inv_l / factor + smooth * inv_l
    is_medium = ~(wavelen < high_wavelen) & ~(wavelen > low_wavelen)
    return torch.where(is_medium, smoothed, inv_l)


def rope_cos_sin(
    config: Step3p7Config, layer_type: str, positions: torch.Tensor, dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cos and sin of shape [T, rotary_dim], computed in fp32."""
    inv_freq = compute_inv_freq(config, layer_type).to(positions.device)
    freqs = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def all_rope_tables(config: Step3p7Config, positions: torch.Tensor, dtype) -> dict:
    tables = {}
    for layer_type in sorted(set(config.layer_types)):
        tables[layer_type] = rope_cos_sin(config, layer_type, positions, dtype)
    return tables


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_partial_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply RoPE to the first ``cos.shape[-1]`` dims of ``x`` [T, N, D].

    ``cos`` and ``sin`` have shape [T, rotary_dim].
    """
    rot_dim = cos.shape[-1]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    x_rot = x_rot * cos + _rotate_half(x_rot) * sin
    if x_pass.shape[-1] == 0:
        return x_rot
    return torch.cat([x_rot, x_pass], dim=-1)


def rope_head_permutation(head_dim: int, rotary_dim: int) -> list[int]:
    """Return the head-dim order that gives the kernel layout of a partial RoPE.

    The checkpoint rotates the pairs ``(i, i + rotary_dim / 2)`` of the first
    ``rotary_dim`` dims. The QKV kernels rotate the pairs ``(i, i + head_dim /
    2)`` of all dims. The new order is ``[rot_lo, pass_lo, rot_hi, pass_hi]``,
    so each rotary pair is a kernel pair. Each pass pair gets cos 1 and sin 0
    from ``kernel_rope_tables``. Q and K use the same order, so ``q . k`` does
    not change. Entry ``j`` is the checkpoint dim at position ``j``.

    Example:
        >>> rope_head_permutation(8, 4)
        [0, 1, 4, 5, 2, 3, 6, 7]
    """
    passthrough = head_dim - rotary_dim
    if rotary_dim % 2 or passthrough % 2 or passthrough < 0:
        raise ValueError(
            f"Rotary dim {rotary_dim} and head dim {head_dim} do not give even "
            "rotary and pass parts. Use an even rotary dim that is not larger "
            "than the head dim."
        )
    half_rot, half_pass = rotary_dim // 2, passthrough // 2
    order = list(range(half_rot))
    order += list(range(rotary_dim, rotary_dim + half_pass))
    order += list(range(half_rot, rotary_dim))
    order += list(range(rotary_dim + half_pass, head_dim))
    return order


def kernel_rope_tables(
    cos: torch.Tensor, sin: torch.Tensor, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand cos and sin [T, rotary_dim] to the kernel layout [T, head_dim].

    The result applies to the dims in the ``rope_head_permutation`` order. A
    pass pair gets cos 1 and sin 0, so the rotation keeps it. With
    ``rotary_dim == head_dim`` the result is the input.

    Example:
        >>> cos, sin = rope_cos_sin(config, "full_attention", positions, dtype)
        >>> cos_k, sin_k = kernel_rope_tables(cos, sin, config.head_dim)
    """
    half_rot = cos.shape[-1] // 2
    half_pass = (head_dim - cos.shape[-1]) // 2
    if half_pass == 0:
        return cos, sin
    ones = cos.new_ones(cos.shape[0], half_pass)
    zeros = sin.new_zeros(sin.shape[0], half_pass)
    cos_half = torch.cat([cos[:, :half_rot], ones], dim=-1)
    sin_half = torch.cat([sin[:, :half_rot], zeros], dim=-1)
    return torch.cat([cos_half, cos_half], dim=-1), torch.cat(
        [sin_half, sin_half], dim=-1
    )


def clamped_swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """SiLU gate times up, with the Step-3.7 clamp. A limit of 0 means no clamp."""
    gate = F.silu(gate)
    if limit:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    return gate * up


def silu_inverse(limit: float) -> float:
    """Return the gate value ``g >= 0`` with ``silu(g) == limit`` (Newton in fp64)."""
    g = float(limit)
    for _ in range(50):
        s = 1.0 / (1.0 + math.exp(-g))
        step = (g * s - limit) / (s + g * s * (1.0 - s))
        g -= step
        if abs(step) < 1e-12:
            break
    return g


def kernel_clamps(limit: float) -> dict:
    """Return the NKI clamp arguments that give the Step-3.7 clamp.

    HF clamps the SiLU output: ``min(silu(gate), L)``. The NKI MLP and MoE
    kernels clamp the gate before the activation. ``silu`` increases for
    ``g > -1.28``, and its minimum (-0.28) is below ``L``. Thus
    ``silu(min(g, silu_inverse(L)))`` is equal to ``min(silu(g), L)``.
    A limit of 0 means no clamp.
    """
    if not limit:
        return {
            "gate_clamp_upper_limit": None,
            "gate_clamp_lower_limit": None,
            "up_clamp_upper_limit": None,
            "up_clamp_lower_limit": None,
        }
    return {
        "gate_clamp_upper_limit": silu_inverse(limit),
        "gate_clamp_lower_limit": None,
        "up_clamp_upper_limit": float(limit),
        "up_clamp_lower_limit": -float(limit),
    }


def blockwise_moe_cte(
    x: torch.Tensor,
    affinities: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    top_k: int,
    limit: float,
) -> torch.Tensor:
    """Run the local experts on the blockwise ``NF.moe_cte`` kernel (prefill).

    ``affinities`` is [T, E_L] in fp32, with zeros for the experts that a token
    does not select. ``gate_up`` is [E_L, H, 2, I] and ``down`` is [E_L, I, H].
    Each rank computes all of its local experts with its own I shard, so the
    mapping uses ``tp_degree=1``. The caller does the all-reduce.
    """
    num_experts = gate_up.shape[0]
    masked, token_to_id, block_to_expert, conditions = NF.build_blockwise_mapping(
        expert_affinities=affinities,
        num_local_experts=num_experts,
        num_experts_per_token=top_k,
        block_size=MOE_CTE_BLOCK_SIZE,
        moe_group=get_tp_group(),
        tp_degree=1,
    )
    return NF.moe_cte(
        implementation=MoECTEImplementation.shard_on_block,
        conditions=conditions,
        hidden_states=x,
        expert_affinities_masked=masked,
        gate_up_proj_weight=gate_up,
        down_proj_weight=down,
        activation_function=ActFnType.SiLU,
        block_size=MOE_CTE_BLOCK_SIZE,
        token_position_to_id=token_to_id.to(torch.int32),
        block_to_expert=block_to_expert.to(torch.int32),
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        skip_token=True,
        is_tensor_update_accumulating=True,
        compute_dtype=nl.bfloat16,
        **kernel_clamps(limit),
    )


class Step3p7MLP(nn.Module):
    """Dense SwiGLU MLP (layers 0-2) and the shared expert of each MoE layer.

    The intermediate dim shards by ``tp_sub``. The output is a partial sum.
    The caller does the all-reduce.

    Set ``fp32_partial`` for the dense layers. The module then returns an fp32
    partial sum, and the caller reduces it in fp32. A bf16 all-reduce adds one
    rounding step for each rank. The caller casts the reduced sum to bf16.
    The torch path keeps the full fp32 partial. The nkilib MLP kernels round
    the partial of each rank to bf16 one time before the fp32 reduction.

    Dispatch
    --------
    - ``NF.mlp`` (nkilib TKG for ``T <= 96``, CTE above) is the main path.
    - The CTE MLP kernel has no clamp. A clamped MLP (the shared expert of
      layers 43 and 44) with ``T > 96`` runs as one expert on ``NF.moe_cte``,
      which supports the clamp.
    - The torch path runs only when ``can_run_kernel`` is False (CPU mode), or
      when the eligibility predicate of the selected kernel is False. The
      torch fallback of ``NF.mlp`` has no clamp, so this module keeps its own
      torch path.
    """

    def __init__(
        self,
        config: Step3p7Config,
        layout: ParallelLayout,
        intermediate_size: int,
        limit: float,
        fp32_partial: bool = False,
    ):
        super().__init__()
        if intermediate_size % layout.tp_sub:
            raise ValueError(
                f"Intermediate size {intermediate_size} does not divide by "
                f"tp_sub {layout.tp_sub}."
            )
        self.limit = limit
        self.fp32_partial = fp32_partial
        inter = intermediate_size // layout.tp_sub
        self.inter = inter
        hidden = config.hidden_size
        dtype = config.torch_dtype
        sub = layout.sub_rank
        # Kernel layout: gate and up [H, I], down [I, H].
        self.gate_proj_weight = nn.Parameter(torch.empty(hidden, inter, dtype=dtype))
        self.up_proj_weight = nn.Parameter(torch.empty(hidden, inter, dtype=dtype))
        self.down_proj_weight = nn.Parameter(torch.empty(inter, hidden, dtype=dtype))
        self.gate_proj_weight.weight_loader = transposed_row_loader(inter, sub)
        self.up_proj_weight.weight_loader = transposed_row_loader(inter, sub)
        self.down_proj_weight.weight_loader = transposed_row_loader(
            inter, sub, 1.0 / layout.ep_degree, transpose_cols=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[0]
        out_dtype = torch.float32 if self.fp32_partial else x.dtype
        if not can_run_kernel(x):
            return self.forward_torch(x)
        if self.limit and t > TKG_BS_SEQLEN_THRESHOLD:
            # The CTE MLP kernel asserts that no clamp is set.
            gate_up = torch.stack(
                [self.gate_proj_weight, self.up_proj_weight], dim=1
            ).unsqueeze(0)
            if not _can_use_moe_cte_kernel(
                MoECTEImplementation.shard_on_block, x, gate_up, None, None
            ):
                return self.forward_torch(x)
            ones = torch.ones((t, 1), dtype=torch.float32, device=x.device)
            out = blockwise_moe_cte(
                x, ones, gate_up, self.down_proj_weight.unsqueeze(0), 1, self.limit
            )
            return out.to(out_dtype)
        if not mlp_can_use_kernel(x, self.gate_proj_weight):
            return self.forward_torch(x)
        is_tkg = t <= TKG_BS_SEQLEN_THRESHOLD
        # The kernel needs an NKI dtype, not a torch dtype. None gives the
        # dtype of x. The CTE kernel rounds its output tile to bf16, then its
        # DMA writes the tile to the fp32 output. The TKG kernel loads x in
        # the output dtype, and its matmul then rejects fp32 x with bf16
        # weights. Thus TKG gives bf16, and this module casts it to fp32.
        # Both paths give the same bf16 partial, and the caller reduces it
        # in fp32.
        fp32_out = self.fp32_partial and not is_tkg
        out = NF.mlp(
            x,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            act_fn=ActFnType.SiLU,
            output_dtype=nl.float32 if fp32_out else None,
            **kernel_clamps(self.limit),
        )
        return out.to(out_dtype)

    def forward_torch(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the MLP in torch with the HF clamp order."""
        gate = torch.matmul(x, self.gate_proj_weight)
        up = torch.matmul(x, self.up_proj_weight)
        act = clamped_swiglu(gate, up, self.limit)
        if self.fp32_partial:
            return torch.matmul(act.float(), self.down_proj_weight.float())
        return torch.matmul(act, self.down_proj_weight)
