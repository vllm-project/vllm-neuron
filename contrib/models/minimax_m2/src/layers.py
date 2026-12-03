# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
MiniMax-M2 building blocks
==========================

This module holds the norms, the partial RoPE, the router and the MoE block.
The norms and the RoPE are pure torch. The router runs a float32 NKI kernel on
a Neuron device and the same math in torch on CPU, so the CPU tests can
compare it with the HF module. The MoE block runs the NKI expert kernels on a
Neuron device.

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code.
  # <-- MODEL-SPECIFIC: ...    MiniMax-M2-specific code.
"""

from collections.abc import Callable

import nki.language as nl
import torch
import torch.nn.functional as F
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
from torch import nn

import vllm_neuron.functional as NF
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import set_weight_loader

from .config import MiniMaxM2Config
from .router import sigmoid_bias_topk_router
from .weight_loaders import experts_loader, gate_up_experts_loader


class MiniMaxM2RMSNorm(nn.Module):
    """RMSNorm that casts to the input dtype before the weight multiply.

    <-- MODEL-SPECIFIC: HF computes ``weight * x_norm.to(input_dtype)``.

    Example::

        >>> norm = MiniMaxM2RMSNorm(8, 1e-6, torch.float32)
        >>> norm(torch.ones(2, 8)).shape
        torch.Size([2, 8])
    """

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return rms_norm(hidden_states, self.weight, self.variance_epsilon)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply the HF MiniMax-M2 RMSNorm over the last dimension.

    Example::

        >>> rms_norm(torch.ones(1, 4), torch.ones(4), 1e-6).shape
        torch.Size([1, 4])
    """
    input_dtype = x.dtype
    xf = x.to(torch.float32)
    variance = xf.pow(2).mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(variance + eps)
    return weight * xf.to(input_dtype)


def sharded_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    full_width: int,
    all_reduce: Callable[[torch.Tensor], torch.Tensor] | None,
) -> torch.Tensor:
    """Apply an RMSNorm whose normalized width is split across ranks.

    Each rank holds a part of the channels. A padded (zero) channel adds zero
    to the sum of squares. ``all_reduce`` adds the partial sums of all ranks.
    The divisor is the real (not padded) width ``full_width``.

    Example::

        >>> x = torch.ones(2, 4)
        >>> sharded_rms_norm(x, torch.ones(4), 1e-6, 4, None).shape
        torch.Size([2, 4])
    """
    input_dtype = x.dtype
    xf = x.to(torch.float32)
    sum_sq = xf.pow(2).sum(-1, keepdim=True)
    if all_reduce is not None:
        sum_sq = all_reduce(sum_sq)
    xf = xf * torch.rsqrt(sum_sq / full_width + eps)
    return weight * xf.to(input_dtype)


class MiniMaxM2RotaryEmbedding(nn.Module):
    """Compute cos and sin for the rotary part of each head.

    <-- MODEL-SPECIFIC: the rotary width is ``rotary_dim`` (64), not head_dim.

    Example::

        >>> rope = MiniMaxM2RotaryEmbedding(MiniMaxM2Config())
        >>> cos, sin = rope(torch.arange(3), torch.device("cpu"), torch.float32)
        >>> cos.shape
        torch.Size([3, 64])
    """

    def __init__(self, config: MiniMaxM2Config):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.rotary_dim = config.rotary_dim

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        steps = torch.arange(0, self.rotary_dim, 2, dtype=torch.float, device=device)
        inv_freq = 1.0 / (self.rope_theta ** (steps / self.rotary_dim))
        positions = position_ids.reshape(-1)[None, :].float()
        freqs = (inv_freq[:, None] @ positions).transpose(0, 1)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


def apply_partial_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Rotate the first ``cos.shape[-1]`` channels of each head.

    ``x`` has the shape [T, heads, head_dim]. ``cos`` and ``sin`` have the
    shape [T, rotary_dim]. The other channels pass through.

    Example::

        >>> x = torch.ones(2, 1, 8)
        >>> c, s = torch.ones(2, 4), torch.zeros(2, 4)
        >>> torch.equal(apply_partial_rope(x, c, s), x)
        True
    """
    rot = cos.shape[-1]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    x_rot, x_pass = x[..., :rot], x[..., rot:]
    half = rot // 2
    rotated = torch.cat((-x_rot[..., half:], x_rot[..., :half]), dim=-1)
    x_rot = (x_rot * cos) + (rotated * sin)
    return torch.cat((x_rot, x_pass), dim=-1)


def router_select(
    hidden: torch.Tensor,
    gate_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the dense [T, E] routing weights and the [T, top_k] expert indices.

    <-- MODEL-SPECIFIC: sigmoid scores. The correction bias changes only the
    expert selection. The weights are the sigmoid scores of the selected
    experts, divided by their sum. An expert that is not selected gets 0.

    :func:`.router.sigmoid_bias_topk_router` runs the float32 NKI router
    kernel on a Neuron device. Otherwise it runs the same math in torch. The indices are
    int32, in the order of descending biased score.

    Example::

        >>> h = torch.randn(3, 8)
        >>> w, idx = router_select(h, torch.randn(4, 8), torch.zeros(4), 2)
        >>> torch.allclose(w.sum(-1), torch.ones(3)), tuple(idx.shape)
        (True, (3, 2))
    """
    return sigmoid_bias_topk_router(hidden, gate_weight, correction_bias, top_k)


def router_affinities(
    hidden: torch.Tensor,
    gate_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """Return only the dense [T, E] routing weights of :func:`router_select`.

    Example::

        >>> h = torch.randn(3, 8)
        >>> w = router_affinities(h, torch.randn(4, 8), torch.zeros(4), 2)
        >>> torch.allclose(w.sum(-1), torch.ones(3))
        True
    """
    return router_select(hidden, gate_weight, correction_bias, top_k)[0]


def local_experts_forward(
    hidden: torch.Tensor,
    affinities: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
) -> torch.Tensor:
    """Return the float32 sum of the local experts, scaled by the affinities.

    This is the torch path of the MoE block. The MoE block uses it only when
    ``can_run_kernel`` is false (CPU mode without the NKI simulator).

    ``hidden`` is [T, H]. ``affinities`` is [T, E_local]. ``gate_up`` is
    [E_local, H, 2, I] (index 0 is the gate, index 1 is the up projection).
    ``down`` is [E_local, I, H]. Each expert runs on all tokens. A token that
    did not select the expert has an affinity of 0.

    Example::

        >>> h = torch.randn(2, 4)
        >>> a = torch.zeros(2, 1)
        >>> local_experts_forward(
        ...     h, a, torch.randn(1, 4, 2, 3), torch.randn(1, 3, 4)
        ... ).abs().sum().item()
        0.0
    """
    out = torch.zeros(hidden.shape, dtype=torch.float32, device=hidden.device)
    for e in range(gate_up.shape[0]):
        act = F.silu(hidden @ gate_up[e, :, 0]) * (hidden @ gate_up[e, :, 1])
        y = act @ down[e]
        out = out + y.float() * affinities[:, e : e + 1]
    return out


class MiniMaxM2MoE(nn.Module):
    """Sparse MoE block with experts split across the tensor-parallel group.

    >>> PARALLELISM: EP over the TP group <<<
    - The router is replicated. Each rank computes the full affinity matrix.
    - Each rank holds ``num_local_experts / tp_size`` experts.
    - The rank tensor of the TP group gives the local expert offset, so all
      ranks trace the same graph (SPMD).
    - An all-reduce adds the partial outputs of all ranks in float32.

    Expert MLP paths:
    - Decode: the NKI ``moe_tkg`` kernel in all-expert mode (``NF.moe_tkg``).
    - Prefill: the blockwise mapping and the NKI ``moe_cte`` kernel
      (``NF.build_blockwise_mapping`` and ``NF.moe_cte``, shard on block).
    - Torch path (``local_experts_forward``): only when
      ``can_run_kernel(hidden_states)`` is false. ``NF.moe_tkg`` has no torch
      path of its own.

    Router: the float32 NKI kernel of :mod:`.router` on both phases. The
    shipped routers add their bias to the router logits, which changes the
    weights as well as the selection. MiniMax-M2 uses the correction bias for
    the expert selection only, so it uses this kernel instead. Decode gives
    the router indices to ``moe_tkg`` and does not run a second top-k.

    <-- MODEL-SPECIFIC: 256 experts, top-8, SwiGLU (w1, w3 -> w2), no shared
    expert, no biases.

    Example::

        >>> moe = MiniMaxM2MoE(MiniMaxM2Config(), tp_size=64, rank=0)
    """

    #: Tokens in each block of the prefill blockwise mapping.
    PREFILL_BLOCK_SIZE = 256

    def __init__(self, config: MiniMaxM2Config, tp_size: int, rank: int, group=None):
        super().__init__()
        self.tp_group = group
        self.top_k = config.num_experts_per_tok
        self.num_local = config.num_local_experts // tp_size
        # The torch path uses this offset. The kernel paths use the rank tensor.
        self.expert_offset = rank * self.num_local
        h, i, dt = config.hidden_size, config.intermediate_size, config.torch_dtype
        e = config.num_local_experts

        # <-- MODEL-SPECIFIC: the router stays in float32 for exact selection.
        self.gate_weight = nn.Parameter(torch.empty(e, h, dtype=torch.float32))
        self.e_score_correction_bias = nn.Parameter(torch.empty(e, dtype=torch.float32))
        self.gate_up_weight = nn.Parameter(
            torch.empty(self.num_local, h, 2, i, dtype=dt)
        )
        self.down_weight = nn.Parameter(torch.empty(self.num_local, i, h, dtype=dt))
        # Attach the FP8 expert loaders here, so that a standalone MoE block
        # loads in the same way as the MoE block of a decoder layer.
        set_weight_loader(self.gate_up_weight, gate_up_experts_loader(dt))
        set_weight_loader(self.down_weight, experts_loader(dt))

    def _rank_tensor(self, device: torch.device) -> torch.Tensor:
        """Return the TP rank as a 1-D int32 runtime tensor of shape (1,)."""
        if self.tp_group is None or self.tp_group.world_size == 1:
            return torch.zeros(1, dtype=torch.int32, device=device)
        return self.tp_group.rank_in_group_tensor.to(torch.int32)

    def forward(
        self, hidden_states: torch.Tensor, is_decode: bool = False
    ) -> torch.Tensor:
        aff, top_idx = router_select(
            hidden_states, self.gate_weight, self.e_score_correction_bias, self.top_k
        )
        if not can_run_kernel(hidden_states):
            local = aff[:, self.expert_offset : self.expert_offset + self.num_local]
            out = local_experts_forward(
                hidden_states, local, self.gate_up_weight, self.down_weight
            )
        elif is_decode:
            out = self._decode_experts(hidden_states, aff, top_idx)
        else:
            out = self._prefill_experts(hidden_states, aff)
        # >>> PARALLELISM: add the partial expert outputs in float32 <<<
        out = out.to(torch.float32)
        if self.tp_group is not None and self.tp_group.world_size > 1:
            out = self.tp_group.all_reduce(out)
        return out.to(hidden_states.dtype)

    def _decode_experts(
        self, hidden_states: torch.Tensor, aff: torch.Tensor, top_idx: torch.Tensor
    ) -> torch.Tensor:
        """Run the local experts with the NKI moe_tkg kernel (all-expert mode).

        The kernel reads the columns ``[rank * E_local, (rank + 1) * E_local)``
        of the dense affinities. An expert that a token did not select has an
        affinity of 0, so the post-scale gives 0 for that expert.

        ``top_idx`` comes from the router. In all-expert mode with
        ``mask_unselected_experts=False``, the kernel uses only its shape (K),
        so its values and order do not change the output.
        """
        rank_id = self._rank_tensor(hidden_states.device).reshape(1, 1)
        return NF.moe_tkg(
            hidden_input=hidden_states,
            expert_gate_up_weights=self.gate_up_weight,
            expert_down_weights=self.down_weight,
            expert_affinities=aff,
            expert_index=top_idx.to(torch.int32),
            is_all_expert=True,
            rank_id=rank_id,
            mask_unselected_experts=False,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            # ``output_dtype`` stays at its default (None), the dtype of
            # hidden_states: the kernel takes an NKI dtype, not a torch dtype.
            activation_fn=ActFnType.SiLU,
        )

    def _prefill_experts(
        self, hidden_states: torch.Tensor, aff: torch.Tensor
    ) -> torch.Tensor:
        """Run the local experts with the blockwise NKI moe_cte kernel."""
        # >>> PARALLELISM: SPMD local expert indices from the rank tensor <<<
        rank = self._rank_tensor(hidden_states.device)
        local_idx = (
            torch.arange(self.num_local, dtype=torch.int32, device=aff.device)
            + rank * self.num_local
        )
        local = NF.get_local_expert_affinities(aff, local_idx)
        # >>> PARALLELISM: EP only. Each rank holds full experts, so the
        # intermediate dimension is not sharded (tp_degree 1). <<<
        masked, token_position_to_id, block_to_expert, conditions = (
            NF.build_blockwise_mapping(
                expert_affinities=local,
                num_local_experts=self.num_local,
                num_experts_per_token=self.top_k,
                block_size=self.PREFILL_BLOCK_SIZE,
                moe_group=self.tp_group,
                tp_degree=1,
                padding_mask=None,
            )
        )
        out = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=hidden_states,
            expert_affinities_masked=masked,
            gate_up_proj_weight=self.gate_up_weight,
            down_proj_weight=self.down_weight,
            activation_function=ActFnType.SiLU,
            block_size=self.PREFILL_BLOCK_SIZE,
            token_position_to_id=token_position_to_id.to(torch.int32),
            block_to_expert=block_to_expert.to(torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )
        return out
