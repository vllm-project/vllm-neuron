# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Step-3.7-Flash sparse MoE block: sigmoid router with a selection bias.

Routing
-------
The router selects ``top_k`` experts by ``sigmoid(logits) + bias`` and
weights them by ``sigmoid(logits)``, normalized over the selected experts and
multiplied by ``moe_router_scaling_factor``. ``selection_bias_router``
(``router.py``) runs the nkilib ``deepseek_v3_router`` kernel with one expert
group, which gives exactly this routing. The kernel does the matmul in fp32,
so the router weight is kept in fp32. The bf16 checkpoint value converts
exactly. The checkpoint sets ``need_fp32_gate``, and its modeling code also
computes the router logits in fp32.

>>> PARALLELISM <<<
Each EP group of ``tp_sub`` ranks owns ``E / ep_degree`` experts. The loader
permutes the router rows and the bias of each rank so that the local experts
come first. ``topk`` does not depend on the column order, so the graph is
the same on each rank (SPMD), and the local affinities are columns
``[0, num_local_experts)``. Each rank computes its local experts on the NKI
MoE kernels (see ``Step3p7MoE``) and returns a partial sum. One all-reduce
over the full group gives the output.
"""

import torch
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
from torch import nn

import vllm_neuron.functional as NF
from vllm_neuron.functional.moe.moe_cte import _can_use_moe_cte_kernel
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader, SliceView

from .config import Step3p7Config
from .layers import (
    ParallelLayout,
    Step3p7MLP,
    blockwise_moe_cte,
    clamped_swiglu,
    kernel_clamps,
)
from .router import selection_bias_router

# Largest token count for the all-expert moe_tkg kernel. A larger batch is a
# prefill and uses the blockwise moe_cte kernel.
MOE_TKG_MAX_TOKENS = 128


def local_first_permutation(num_experts: int, ep_rank: int, num_local: int) -> list:
    """Return the expert order with the local experts of ``ep_rank`` first.

    Example:
        >>> local_first_permutation(6, 1, 2)
        [2, 3, 0, 1, 4, 5]
    """
    local = list(range(ep_rank * num_local, (ep_rank + 1) * num_local))
    rest = [e for e in range(num_experts) if not (local[0] <= e <= local[-1])]
    return local + rest


def _permuted_loader(perm: list, as_fp32: bool) -> SafetensorsWeightLoader:
    def transform(slices, rank):
        full = slices[0][:]
        out = full[torch.tensor(perm, dtype=torch.long, device=full.device)]
        return out.float() if as_fp32 else out

    return SafetensorsWeightLoader(transform=transform)


def _expert_loader(
    layout: ParallelLayout, num_local: int, inter_local: int, down: bool
) -> SafetensorsWeightLoader:
    """Load the local experts and the ``sub_rank`` shard of the intermediate dim.

    The result has the layout of the NKI MoE kernels. For gate_up, ``slices``
    holds the gate and the up tensors [E, I, H], and the result is
    [L, H, 2, I_local] (index 0 is the gate). For down, ``slices`` holds one
    tensor [E, H, I], and the result is [L, I_local, H].
    """
    e0 = layout.ep_rank * num_local
    i0 = layout.sub_rank * inter_local

    def transform(slices, rank):
        parts = []
        for s in slices:
            view = SliceView(s)
            if down:
                part = view[e0 : e0 + num_local, :, i0 : i0 + inter_local]
            else:
                part = view[e0 : e0 + num_local, i0 : i0 + inter_local, :]
            parts.append(part.permute(0, 2, 1))
        if down:
            return parts[0].contiguous()
        return torch.stack(parts, dim=2).contiguous()

    return SafetensorsWeightLoader(transform=transform)


class Step3p7MoE(nn.Module):
    """Routed experts and the shared expert of one MoE layer.

    Dispatch of the routed experts
    ------------------------------
    - ``T <= MOE_TKG_MAX_TOKENS`` (decode): the all-expert ``NF.moe_tkg``
      kernel. The kernel slices the affinities [T, E] at ``rank_id * E_L``.
      The local experts come first, so ``rank_id`` is 0 on each rank.
    - Larger ``T`` (prefill): ``NF.build_blockwise_mapping`` and the blockwise
      ``NF.moe_cte`` kernel.
    - The torch path runs only when ``can_run_kernel`` is False (CPU mode).
      ``NF.moe_tkg`` has no torch fallback.
    """

    def __init__(self, config: Step3p7Config, layout: ParallelLayout, layer_idx: int):
        super().__init__()
        num_experts = config.n_routed_experts
        if num_experts % layout.ep_degree:
            raise ValueError(
                f"{num_experts} experts do not divide by ep_degree "
                f"{layout.ep_degree}. Use an ep_degree that divides {num_experts}."
            )
        if config.moe_intermediate_size % layout.tp_sub:
            raise ValueError(
                f"Expert intermediate size {config.moe_intermediate_size} does not "
                f"divide by tp_sub {layout.tp_sub}."
            )
        self.top_k = config.num_experts_per_tok
        self.num_local = num_experts // layout.ep_degree
        self.inter_local = config.moe_intermediate_size // layout.tp_sub
        self.scaling_factor = config.moe_router_scaling_factor
        self.limit = config.swiglu_limits[layer_idx]
        hidden = config.hidden_size
        dt = config.torch_dtype
        perm = local_first_permutation(num_experts, layout.ep_rank, self.num_local)
        # The router kernel needs an fp32 weight [E, H].
        self.router_weight = nn.Parameter(
            torch.empty(num_experts, hidden, dtype=torch.float32)
        )
        self.router_bias = nn.Parameter(torch.empty(num_experts, dtype=torch.float32))
        self.router_weight.weight_loader = _permuted_loader(perm, as_fp32=True)
        self.router_bias.weight_loader = _permuted_loader(perm, as_fp32=True)
        self.gate_up_weight = nn.Parameter(
            torch.empty(self.num_local, hidden, 2, self.inter_local, dtype=dt)
        )
        self.down_weight = nn.Parameter(
            torch.empty(self.num_local, self.inter_local, hidden, dtype=dt)
        )
        self.gate_up_weight.weight_loader = _expert_loader(
            layout, self.num_local, self.inter_local, down=False
        )
        self.down_weight.weight_loader = _expert_loader(
            layout, self.num_local, self.inter_local, down=True
        )
        self.shared_experts = Step3p7MLP(
            config,
            layout,
            config.share_expert_dim,
            config.swiglu_limits_shared[layer_idx],
        )

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the scaled routing weights [T, E] (fp32) and the top-k index.

        Both use the local-first expert order of this rank. The weights
        include ``moe_router_scaling_factor``.
        """
        return selection_bias_router(
            x,
            self.router_weight,
            self.router_bias,
            top_k=self.top_k,
            scaling_factor=self.scaling_factor,
        )

    def routed(self, x: torch.Tensor, affinities: torch.Tensor) -> torch.Tensor:
        """Compute all local experts for all tokens in torch: [T, H] partial.

        This is the CPU path and the reference for the kernels.
        ``affinities`` already include the router scaling factor.
        """
        gate_up = torch.einsum("th,ehci->etci", x, self.gate_up_weight)
        act = clamped_swiglu(gate_up[:, :, 0], gate_up[:, :, 1], self.limit)
        weights = affinities.transpose(0, 1).unsqueeze(-1)
        act = (act.float() * weights).to(x.dtype)
        return torch.einsum("eti,eih->th", act, self.down_weight)

    def _routed_kernel(self, x, dense, top_idx):
        t = x.shape[0]
        # The router output already includes the scaling factor.
        if t <= MOE_TKG_MAX_TOKENS:
            return NF.moe_tkg(
                hidden_input=x,
                expert_gate_up_weights=self.gate_up_weight,
                expert_down_weights=self.down_weight,
                expert_affinities=dense,
                expert_index=top_idx.to(torch.int32),
                is_all_expert=True,
                rank_id=torch.zeros((1, 1), dtype=torch.int32, device=x.device),
                expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
                activation_fn=ActFnType.SiLU,
                # The kernel needs an NKI dtype. None gives the dtype of x.
                output_dtype=None,
                **kernel_clamps(self.limit),
            )
        if not _can_use_moe_cte_kernel(
            MoECTEImplementation.shard_on_block, x, self.gate_up_weight, None, None
        ):
            return self.routed(x, dense[:, : self.num_local])
        out = blockwise_moe_cte(
            x,
            dense[:, : self.num_local].contiguous(),
            self.gate_up_weight,
            self.down_weight,
            self.top_k,
            self.limit,
        )
        return out.to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the partial MoE output. The caller does the all-reduce."""
        dense, top_idx = self.route(x)
        if can_run_kernel(x):
            routed = self._routed_kernel(x, dense, top_idx)
        else:
            routed = self.routed(x, dense[:, : self.num_local])
        return routed + self.shared_experts(x)
