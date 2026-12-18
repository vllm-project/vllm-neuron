# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""DeepSeek-V4-Flash mixture of experts on Neuron.

Every rank computes the router for all tokens. The router weights are the
same on every rank, so every rank selects the same experts.

- The first ``num_hash_layers`` layers select experts with the fixed
  ``tid2eid[input_ids]`` table. The other layers select the top 6 of
  ``sqrt(softplus(logits)) + bias``.
- Expert parallelism: each rank holds ``n_experts / world_size`` complete
  routed experts. A rank applies its experts to all tokens and multiplies
  each output by the routing weight of that token. The weight is zero if the
  token did not select the expert.
- The shared expert is split on its intermediate dimension. Each rank pads
  its slice with zeros to a multiple of 128 for the kernel. The pad is exact.

The routed experts run in NKI kernels on a Neuron device:

- Prefill (more than ``TKG_MAX_TOKENS`` tokens): ``NF.moe_cte`` with the
  ``shard_on_block`` implementation. ``NF.build_blockwise_mapping`` puts the
  tokens of each local expert into blocks.
- Decode: ``NF.moe_tkg`` in all-expert mode. The kernel reads the local
  columns of the dense ``[T, n_experts]`` weights at ``rank_id``.

Both kernels apply ``silu(min(gate, 10)) * clamp(up, -10, 10)`` and multiply
the down projection by the routing weight (``POST_SCALE``). The torch path
serves the CPU mode.

The shared expert runs in ``dense.shared_expert``.

The output is the rank-local fp32 partial sum. The caller sums the partial
outputs of all ranks with an all-reduce.
"""

import nki.language as nl
import torch
import torch.nn.functional as F
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
from vllm_neuron.functional.topk import topk
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import set_weight_loader

from . import dense
from .config import DeepseekV4FlashConfig
from .weights import (
    cast_loader,
    fp4_down_loader,
    fp4_gate_up_loader,
    fp8_loader,
    local_experts,
    pad_to_tile,
    padded_kernel_layout,
)

# Largest token count that uses the decode kernel. A larger count uses the
# blockwise prefill kernel. The all-expert decode kernel keeps all tokens in
# SBUF, and 2048 tokens do not fit.
TKG_MAX_TOKENS = 128

# Tokens in each block of the blockwise prefill kernel.
CTE_BLOCK_SIZE = 256


def _kernel_refusal(x: torch.Tensor, gate_up: torch.Tensor) -> str:
    """Return the reason that the kernels cannot serve the inputs, or ``""``."""
    if not can_run_kernel(x):
        return "kernels cannot run"
    if x.dtype != torch.bfloat16 or gate_up.dtype != torch.bfloat16:
        return f"dtype x={x.dtype} weights={gate_up.dtype} is not bfloat16"
    if gate_up.shape[-1] % 16 != 0:
        return f"intermediate size {gate_up.shape[-1]} is not a multiple of 16"
    return ""


def can_use_nki_moe(x: torch.Tensor, gate_up: torch.Tensor) -> bool:
    """Return True if the routed experts run in the NKI kernels for ``x``."""
    if not can_run_kernel(x):
        return False
    return _kernel_refusal(x, gate_up) == ""


def _param(*shape: int, dtype: torch.dtype) -> nn.Parameter:
    return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)


def swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """Return ``silu(min(gate, limit)) * clamp(up, -limit, limit)``.

    Example:
        >>> y = swiglu(torch.randn(4, 8), torch.randn(4, 8), 10.0)
    """
    return F.silu(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)


class DeepseekV4MoE(nn.Module):
    """Routed experts and the shared expert of one layer.

    Example:
        >>> moe = DeepseekV4MoE(cfg, layer_idx=3, rank=0, world_size=64)
        >>> part = moe(x, input_ids)  # [T, hidden] fp32
    """

    def __init__(
        self, cfg: DeepseekV4FlashConfig, layer_idx: int, rank: int, world_size: int
    ):
        super().__init__()
        self.is_hash = cfg.mlp_is_hash[layer_idx]
        self.top_k = cfg.num_experts_per_tok
        self.limit = cfg.swiglu_limit
        self.scaling = cfg.routed_scaling_factor
        self.experts = local_experts(rank, world_size, cfg.n_routed_experts)
        inter = cfg.moe_intermediate_size
        if inter % world_size != 0:
            raise ValueError(
                f"Shared expert size {inter} is not divisible by tensor parallel "
                f"size {world_size}. Use a size that divides {inter}."
            )
        self.shared_inter = inter // world_size
        self._build_params(cfg, rank)

    def _build_params(self, cfg: DeepseekV4FlashConfig, rank: int) -> None:
        dt, h = cfg.torch_dtype, cfg.hidden_size
        inter, n_local = cfg.moe_intermediate_size, len(self.experts)
        self.gate_weight = _param(cfg.n_routed_experts, h, dtype=dt)
        set_weight_loader(self.gate_weight, cast_loader(dt))
        if self.is_hash:
            self.tid2eid = _param(cfg.vocab_size, self.top_k, dtype=torch.int32)
            set_weight_loader(self.tid2eid, cast_loader(torch.int32))
        else:
            self.gate_bias = _param(cfg.n_routed_experts, dtype=torch.float32)
            set_weight_loader(self.gate_bias, cast_loader(torch.float32))

        # Kernel layouts: gate-up [E_L, H, 2, I] (gate at 0, up at 1) and
        # down [E_L, I, H].
        self.gate_up_weight = _param(n_local, h, 2, inter, dtype=dt)
        self.down_weight = _param(n_local, inter, h, dtype=dt)
        set_weight_loader(self.gate_up_weight, fp4_gate_up_loader())
        set_weight_loader(self.down_weight, fp4_down_loader())

        # Kernel layouts of the shared expert: gate and up [H, I_pad], down
        # [I_pad, H]. The loaders fill the columns or rows after the local
        # slice with zeros.
        si = self.shared_inter
        si_pad = pad_to_tile(si)
        r0 = rank * si
        self.shared_w1 = _param(h, si_pad, dtype=dt)
        self.shared_w3 = _param(h, si_pad, dtype=dt)
        self.shared_w2 = _param(si_pad, h, dtype=dt)
        rows = fp8_loader(
            lambda r: (0, [(r0, r0 + si, 0, None)]), padded_kernel_layout(1, si_pad)
        )
        cols = fp8_loader(
            lambda r: (1, [(0, None, r0, r0 + si)]), padded_kernel_layout(0, si_pad)
        )
        set_weight_loader(self.shared_w1, rows)
        set_weight_loader(self.shared_w3, rows)
        set_weight_loader(self.shared_w2, cols)

    def route(
        self, x: torch.Tensor, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the routing weights ``[T, k]`` and expert IDs ``[T, k]``."""
        logits = x.float() @ self.gate_weight.float().t()
        scores = F.softplus(logits).sqrt()
        if self.is_hash:
            idx = self.tid2eid[input_ids.long()].long()
        else:
            biased = scores + self.gate_bias.float()
            _, idx = topk(biased, self.top_k, dim=1, gather_dim=1)
            idx = idx.long()
        w = scores.gather(1, idx)
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-20)
        return w * self.scaling, idx

    def local_weights(self, w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """Return the dense routing weight ``[n_local, T]`` of the local experts."""
        # Read the rank from the stamped rank tensor. A Python-int rank puts a
        # per-rank constant into the graph, and the SPMD graph must be the same
        # on all ranks.
        rank = get_tp_group().rank_in_group_tensor.to(torch.long)
        n_local = len(self.experts)
        ids = torch.arange(n_local, dtype=torch.long, device=idx.device)
        ids = ids + rank * n_local
        hit = idx.unsqueeze(0) == ids.view(-1, 1, 1)
        return (hit.float() * w.unsqueeze(0)).sum(dim=-1)

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        w, idx = self.route(x, input_ids)
        routed = self._routed(x, w, idx)
        shared = dense.shared_expert(
            x, self.shared_w1, self.shared_w3, self.shared_w2, self.limit
        )
        return routed + shared.float()

    def _routed(self, x, w, idx) -> torch.Tensor:
        """Return the fp32 sum of the local routed experts ``[T, hidden]``."""
        if not can_use_nki_moe(x, self.gate_up_weight):
            return self._routed_torch(x, w, idx)
        if x.shape[0] <= TKG_MAX_TOKENS:
            return self._routed_tkg(x, w, idx).float()
        return self._routed_cte(x, w, idx).float()

    def _routed_tkg(self, x, w, idx) -> torch.Tensor:
        # Dense weights [T, n_experts]. The kernel reads the columns
        # [E_L * rank_id, E_L * (rank_id + 1)).
        n_experts = self.gate_weight.shape[0]
        cols = torch.arange(n_experts, dtype=torch.long, device=idx.device)
        hit = idx.unsqueeze(-1) == cols.view(1, 1, -1)
        dense = (hit.float() * w.unsqueeze(-1)).sum(dim=1)
        rank_id = get_tp_group().rank_in_group_tensor.reshape(1, 1).to(torch.int32)
        return NF.moe_tkg(
            hidden_input=x,
            expert_gate_up_weights=self.gate_up_weight,
            expert_down_weights=self.down_weight,
            expert_affinities=dense,
            expert_index=idx.to(torch.int32),
            is_all_expert=True,
            rank_id=rank_id,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            activation_fn=ActFnType.SiLU,
            gate_clamp_upper_limit=self.limit,
            gate_clamp_lower_limit=None,
            up_clamp_upper_limit=self.limit,
            up_clamp_lower_limit=-self.limit,
        )

    def _routed_cte(self, x, w, idx) -> torch.Tensor:
        n_local = len(self.experts)
        affinities = self.local_weights(w, idx).t().contiguous()  # [T, E_L]
        masked, token_position_to_id, block_to_expert, conditions = (
            NF.build_blockwise_mapping(
                expert_affinities=affinities,
                num_local_experts=n_local,
                num_experts_per_token=self.top_k,
                block_size=CTE_BLOCK_SIZE,
                moe_group=get_tp_group(),
                tp_degree=1,
            )
        )
        return NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=x,
            expert_affinities_masked=masked,
            gate_up_proj_weight=self.gate_up_weight,
            down_proj_weight=self.down_weight,
            activation_function=ActFnType.SiLU,
            block_size=CTE_BLOCK_SIZE,
            token_position_to_id=token_position_to_id.to(torch.int32),
            block_to_expert=block_to_expert.to(torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            gate_clamp_upper_limit=self.limit,
            gate_clamp_lower_limit=None,
            up_clamp_upper_limit=self.limit,
            up_clamp_lower_limit=-self.limit,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )

    def _routed_torch(self, x, w, idx) -> torch.Tensor:
        dense_w = self.local_weights(w, idx)
        xe = x.unsqueeze(0).expand(len(self.experts), -1, -1)
        gate = torch.bmm(xe, self.gate_up_weight[:, :, 0, :])
        up = torch.bmm(xe, self.gate_up_weight[:, :, 1, :])
        y = torch.bmm(swiglu(gate, up, self.limit), self.down_weight)
        return (y.float() * dense_w.unsqueeze(-1)).sum(dim=0)
