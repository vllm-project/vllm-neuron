# SPDX-License-Identifier: Apache-2.0
"""Latent MoE of Kimi-K3 (HF ``KimiSparseMoeBlock``).

* Router on the full hidden state, in fp32: ``sigmoid(x W^T)``, top-k on
  ``scores + e_score_correction_bias`` (``noaux_tc``, optional group limit), the
  weights are the unbiased scores of the chosen experts, renormalized and scaled.
* Latent experts: ``routed_expert_down_proj`` (hidden -> latent), SiTU experts in
  the latent width, the weighted sum, ``routed_expert_norm`` (RMSNorm), then
  ``routed_expert_up_proj`` (latent -> hidden).
* Shared experts (``num_shared_experts * moe_intermediate_size``) on the input.

Parallelism: without expert parallelism every rank holds every expert with a
TP shard of the intermediate dim; with ``--enable-expert-parallel`` each EP rank
holds a contiguous expert range (TP inside the EP group shards the intermediate
dim). Either way a rank's routed output is a partial sum, all-reduced over the
TP group before the latent norm. The router, the latent projections and the
latent norm are replicated.

The expert compute here is the dense reference form (every local expert on
every token, weighted by a sparse affinity matrix): static shapes, exact, and
``O(E_local * T)``. On Neuron, MXFP4 experts run in the SiTU blockwise MX kernel
instead (``kernels.py``, LNC2, prefill and decode), from the MXFP4 serving layout.
"""

from dataclasses import dataclass

import torch
from torch import nn

from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import set_weight_loader

from .layers import KimiMLP, KimiRMSNorm, Weight, all_reduce, situ_and_mul
from .weight_loaders import MX_TILE, e2m1_planes, expert_w13_loader, expert_w2_loader, mx_serving_loader


@dataclass
class MoEPlacement:
    """Expert placement of one rank."""

    ep_degree: int
    ep_rank: int
    tp_degree: int  # ranks that share one expert range
    tp_rank: int


def resolve_moe_placement(world_size: int, rank: int) -> MoEPlacement:
    """Read the expert placement from the vLLM and Neuron parallel state."""
    from vllm.config import get_current_vllm_config

    parallel_config = get_current_vllm_config().parallel_config
    if not getattr(parallel_config, "enable_expert_parallel", False):
        return MoEPlacement(1, 0, world_size, rank)
    if getattr(parallel_config, "data_parallel_size", 1) > 1:
        raise ValueError(
            "Kimi-K3 expert parallelism across data-parallel replicas is not supported. "
            "Set data_parallel_size=1, or disable --enable-expert-parallel."
        )
    from vllm_neuron.parallel.neuron_parallel_state import (
        get_neuron_ep_degree,
        get_neuron_ep_rank,
        get_neuron_ep_tp_group,
    )

    ep_tp = get_neuron_ep_tp_group()
    return MoEPlacement(
        get_neuron_ep_degree(), get_neuron_ep_rank(), ep_tp.world_size, ep_tp.rank_in_group
    )


def route(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    num_groups: int,
    topk_group: int,
    renormalize: bool,
    scaling: float,
    activation: str,
) -> torch.Tensor:
    """Dense affinities ``[T, E]`` (fp32, zero outside the top-k) of HF ``KimiMoEGate``."""
    logits = torch.matmul(x.float(), weight.float().t())
    scores = logits.sigmoid() if activation == "sigmoid" else logits.softmax(dim=-1)
    choice = scores + bias.float().unsqueeze(0)
    if num_groups > 1 and num_groups > topk_group:
        t, e = choice.shape
        group_scores = choice.view(t, num_groups, -1).topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores).scatter(1, group_idx, 1.0)
        score_mask = group_mask.unsqueeze(-1).expand(t, num_groups, e // num_groups)
        choice = choice.masked_fill(~score_mask.reshape(t, e).bool(), torch.finfo(torch.float32).min)
    idx = torch.topk(choice, k=top_k, dim=-1, sorted=False)[1]
    w = scores.gather(1, idx)
    if top_k > 1 and renormalize:
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-20)
    w = w * scaling
    return torch.zeros_like(scores).scatter(1, idx, w)


class KimiSparseMoeBlock(nn.Module):
    """Routed latent experts + shared experts. ``forward`` returns the full output."""

    def __init__(self, config, layer_idx: int, tp_group, world_size: int, rank: int):
        super().__init__()
        self.tp_group, self.world_size = tp_group, world_size
        dt = config.torch_dtype
        hsz = config.hidden_size
        self.latent = config.routed_expert_hidden_size is not None
        hm = config.moe_hidden_size
        e = self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_token
        self.num_groups = config.num_expert_group
        self.topk_group = config.topk_group
        self.renormalize = config.moe_renormalize
        self.scaling = config.routed_scaling_factor
        self.activation = config.moe_router_activation_func
        self.beta = config.activation_situ_beta
        self.linear_beta = config.activation_situ_linear_beta

        place = resolve_moe_placement(world_size, rank)
        if place.ep_degree * place.tp_degree != world_size:
            raise ValueError(
                f"EP degree ({place.ep_degree}) x expert TP degree ({place.tp_degree}) must "
                f"equal the TP world size ({world_size}): the routed output is all-reduced "
                "over the TP group."
            )
        if e % place.ep_degree:
            raise ValueError(f"num_experts ({e}) must divide by the EP degree ({place.ep_degree}).")
        inter = config.moe_intermediate_size
        if inter % place.tp_degree:
            raise ValueError(
                f"moe_intermediate_size ({inter}) must divide by the expert TP degree "
                f"({place.tp_degree})."
            )
        self.e_local = e // place.ep_degree
        self.ep_degree = place.ep_degree
        self.e_start = place.ep_rank * self.e_local  # loaders only: the graph reads the rank tensor
        self.i_local = inter // place.tp_degree
        local = list(range(self.e_start, self.e_start + self.e_local))
        if config.experts_mxfp4 and (self.i_local % 32 or hm % 32):
            raise ValueError(
                f"MXFP4 experts need the expert TP shard ({self.i_local}) and the latent "
                f"width ({hm}) to be multiples of 32."
            )

        self.gate = nn.Module()
        # Checkpoint dtype (BF16); route() computes in fp32, as HF does.
        self.gate.weight = nn.Parameter(torch.empty(e, hsz, dtype=dt), requires_grad=False)
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(e, dtype=torch.float32), requires_grad=False
        )
        if self.latent:
            self.routed_expert_down_proj = Weight((hm, hsz), dt)
            self.routed_expert_up_proj = Weight((hsz, hm), dt)
            self.routed_expert_norm = (
                KimiRMSNorm(hm, config.rms_norm_eps, dt) if config.latent_moe_use_norm else None
            )
        self.mxfp4 = config.experts_mxfp4
        # The Trn3 SiTU blockwise kernel tiles the latent and intermediate widths by 512.
        self.mx_kernel = (
            self.mxfp4
            and self.linear_beta is not None
            and hm % MX_TILE == 0
            and self.i_local % MX_TILE == 0
            and can_run_kernel("neuron")
        )
        if self.mx_kernel and get_logical_nc_config() != 2:
            raise ValueError(
                "The Kimi-K3 MXFP4 MoE kernel runs at LNC2 (its block loop needs both cores of a "
                f"logical NeuronCore); NEURON_LOGICAL_NC_CONFIG={get_logical_nc_config()}. "
                "Set NEURON_LOGICAL_NC_CONFIG=2."
            )
        self.ep_tp_degree = place.tp_degree
        if self.mxfp4:
            # Packed MXFP4 on device ([out, in/2] codes, [out, in/32] E8M0 scales),
            # dequantized in the graph to the exact BF16 values (e2m1_planes), or in
            # the kernel's MX serving layout (w13_mx_serving, w2_mx_serving).
            u8, u16 = torch.uint8, torch.uint16
            nd, ni = hm // MX_TILE, self.i_local // MX_TILE
            shapes = {
                "experts_w13_packed": ((self.e_local, 2 * self.i_local, hm // 2), u8),
                "experts_w13_scale": ((self.e_local, 2 * self.i_local, hm // 32), u8),
                "experts_w2_packed": ((self.e_local, hm, self.i_local // 2), u8),
                "experts_w2_scale": ((self.e_local, hm, self.i_local // 32), u8),
            }
            if self.mx_kernel:
                shapes = {
                    "experts_w13_packed": ((self.e_local, 128, 2, nd, self.i_local), u16),
                    "experts_w13_scale": ((self.e_local, 16, 2, nd, self.i_local), u8),
                    "experts_w2_packed": ((self.e_local, 128, ni, hm), u16),
                    "experts_w2_scale": ((self.e_local, 16, ni, hm), u8),
                }
            for name, (shape, dtype) in shapes.items():
                param = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
                proj, kind = name.split("_")[1], name.split("_")[2]
                make = expert_w13_loader if proj == "w13" else expert_w2_loader
                loader = make(local, e, self.i_local, place.tp_rank, hm, kind)
                if self.mx_kernel:
                    loader = mx_serving_loader(loader, proj, kind)
                set_weight_loader(param, loader)
                setattr(self, name, param)
        else:
            self.experts_w13 = nn.Parameter(
                torch.empty(self.e_local, 2 * self.i_local, hm, dtype=dt), requires_grad=False
            )
            self.experts_w2 = nn.Parameter(
                torch.empty(self.e_local, hm, self.i_local, dtype=dt), requires_grad=False
            )
            args = (local, e, self.i_local, place.tp_rank, hm, "weight")
            set_weight_loader(self.experts_w13, expert_w13_loader(*args))
            set_weight_loader(self.experts_w2, expert_w2_loader(*args))

        self.shared_experts = None
        if config.num_shared_experts is not None:
            self.shared_experts = KimiMLP(
                config, config.moe_intermediate_size * config.num_shared_experts, rank, world_size
            )

    def _local_affinities(self, aff: torch.Tensor) -> torch.Tensor:
        """Columns of this rank's experts. The traced graph is shared by all ranks
        (SPMD), so the expert offset comes from the EP rank tensor, not a constant."""
        if self.ep_degree == 1:
            return aff
        from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_group

        rank = get_neuron_ep_group().rank_in_group_tensor.reshape(1).to(torch.int64)
        idx = torch.arange(self.e_local, device=aff.device, dtype=torch.int64) + rank * self.e_local
        return torch.index_select(aff, 1, idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        aff = route(
            x,
            self.gate.weight,
            self.gate.e_score_correction_bias,
            self.top_k,
            self.num_groups,
            self.topk_group,
            self.renormalize,
            self.scaling,
            self.activation,
        )
        aff = self._local_affinities(aff)  # [T, E_local]
        h = self.routed_expert_down_proj(x) if self.latent else x
        if self.mx_kernel:
            from .kernels import latent_moe_situ

            if self.ep_degree > 1:
                from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_tp_group

                moe_group = get_neuron_ep_tp_group()
            else:
                moe_group = self.tp_group
            y = latent_moe_situ(
                h,
                aff,
                self.experts_w13_packed,
                self.experts_w13_scale,
                self.experts_w2_packed,
                self.experts_w2_scale,
                self.top_k,
                self.ep_degree,
                moe_group,
                self.ep_tp_degree,
                self.beta,
                self.linear_beta,
            ).float()  # [T, Hm], already affinity-weighted
        elif self.mxfp4:
            dt = x.dtype
            w13e, w13o = e2m1_planes(self.experts_w13_packed, self.experts_w13_scale, dt)
            gu = torch.einsum("th,eih->eti", h[:, 0::2], w13e) + torch.einsum(
                "th,eih->eti", h[:, 1::2], w13o
            )  # [E_l, T, 2 I_l]
            gate, up = gu.split(self.i_local, dim=-1)
            act = situ_and_mul(gate, up, self.beta, self.linear_beta)
            w2e, w2o = e2m1_planes(self.experts_w2_packed, self.experts_w2_scale, dt)
            y = torch.einsum("eti,ehi->eth", act[..., 0::2], w2e) + torch.einsum(
                "eti,ehi->eth", act[..., 1::2], w2o
            )  # [E_l, T, Hm]
        else:
            gu = torch.einsum("th,eih->eti", h, self.experts_w13)  # [E_l, T, 2 I_l]
            gate, up = gu.split(self.i_local, dim=-1)
            act = situ_and_mul(gate, up, self.beta, self.linear_beta)
            y = torch.einsum("eti,ehi->eth", act, self.experts_w2)  # [E_l, T, Hm]
        if not self.mx_kernel:
            y = torch.einsum("te,eth->th", aff, y.float())
        y = all_reduce(y, self.tp_group, self.world_size).to(x.dtype)
        if self.latent:
            if self.routed_expert_norm is not None:
                y = self.routed_expert_norm(y)
            y = self.routed_expert_up_proj(y)
        if self.shared_experts is not None:
            y = y + all_reduce(self.shared_experts(x), self.tp_group, self.world_size)
        return y
