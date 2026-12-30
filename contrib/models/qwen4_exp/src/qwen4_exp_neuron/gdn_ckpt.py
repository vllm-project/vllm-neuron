# SPDX-License-Identifier: Apache-2.0
"""Prefill: the GDN prefix-cache checkpoint selected inside the delta-rule kernel, and the MoE router affinities of
this rank without the [T, E] scatter.

On by default; ``QWEN4_EXP_GDN_CKPT=0`` turns it off (read at import). ``install()`` rebinds two class attributes of
``layers``:

  Qwen4ExpGatedDeltaNet._delta_rule  -> delta_rule_ckpt: a prefix-cache checkpoint step (CKPT_OFFSETS set) runs ONE
                                        gdn_cte pass (kernels/gdn_cte_ckpt.py: every chunk state of a lane kept in
                                        SBUF, slot 0 = the initial state, and slot ckpt_slot[b] = clamp(offset // 128,
                                        0, S / 128) copied to a [B, Hv, Dk, Dv] checkpoint output by one dynamic DMA
                                        per (row, head)) instead of a checkpoint pass + a main pass. Other steps call
                                        the original.
  Qwen4ExpSparseMoe._routed_kernels  -> routed_kernels_local: for a prefill FP8 step with TP > 1, the top-k
                                        affinities of this rank's experts are built on [T, e] directly (one select per
                                        top-k slot) instead of a scatter into [T, E] and a column select. Other calls
                                        run the original.

Both are reached only by prefill graphs: _delta_rule is called by _forward after its t == 1 decode return (MTP verify
uses _gdn_verify_multi; the MTP draft has no GDN layer), and _routed_kernels by _forward_one after the fused
decode-MoE return (decode / verify / draft decode steps have at most _MOE_BLOCK_FUSED_MAX_T rows). No new Python
state is written in traced code: delta_rule_ckpt keeps the model's own protocol (the per-call ``_ckpt_na3`` dict that
``forward`` creates, and the CKPT_OUT entry that ``_forward`` creates), with the same keys.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from . import layers as L
from .kernels.gdn_cte_ckpt import gdn_cte_ckpt_sel

ENABLED = os.environ.get("QWEN4_EXP_GDN_CKPT", "1") != "0"

_ORIG: dict = {}


# ── the checkpoint state selected inside the kernel ──────────────────────────────────────────────────────────────
def delta_rule_ckpt(self, cte_args, x, t, g_log, beta):
    """``Qwen4ExpGatedDeltaNet._delta_rule`` with one delta-rule pass on a prefix-cache checkpoint step.

    The model's protocol: ``_forward`` calls this twice; the first call (phase 1, the gates masked past the offset) is
    the checkpoint pass, the second the main pass. Here the first call returns ``(None, None)`` without keeping its
    arguments, and the second runs gdn_cte_ckpt_sel on the main arguments: out, the final state, and the checkpoint
    state. The checkpoint state after ``offset`` inputs (a multiple of 128, v2.STATE_ALIGNMENT) is scratch slot
    ``offset // 128`` of the kernel (slot 0 = the initial state, slot c + 1 = the state after chunk c), clamped to
    [0, n].
    """
    st = getattr(self, "_ckpt_na3", None)
    if st is None or not (t % L.GDN_CTE_CHUNK == 0 and L._kernels_available(x)):
        return _ORIG["delta_rule"](self, cte_args, x, t, g_log, beta)
    if st["phase"] == 1:  # the checkpoint pass: its state comes from the main pass's kernel
        st.update(phase=2)
        return None, None
    st["phase"] = 3
    b = x.shape[0]
    args = {k: (v.contiguous() if k in ("query", "key", "value", "g_log", "beta") else v)
            for k, v in cte_args.items() if k != "recurrent_state"}
    s0 = cte_args["recurrent_state"]
    n = t // L.GDN_CTE_CHUNK
    slot = (L.CKPT_OFFSETS[0].reshape(-1).to(torch.int64) // L.GDN_CTE_CHUNK).clamp(min=0, max=n)
    slot = slot.to(torch.int32).reshape(b, 1).contiguous()  # [B, 1] whole chunks before the checkpoint
    out, state, rec_ckpt = L._nki(gdn_cte_ckpt_sel)(**args, initial_state=s0.contiguous(), ckpt_slot=slot)
    L.CKPT_OUT[id(self)] = (rec_ckpt, L.CKPT_OUT[id(self)][1])
    return out, state


# ── router: local affinities without the [T, E] scatter ─────────────────────────────────────────────────────────
def local_affinities(x, router_weights, top_k: int, rank, e: int) -> torch.Tensor:
    """``[T, e]`` fp32: the columns ``[rank * e, rank * e + e)`` of NF.router(..., activation="softmax",
    computation_dtype=float32, PRENORM_LINEAR_ACT_TOPK_RENORM_SCATTER) (its PyTorch path; top_k = 10 > the kernel's 8).

    The same ops as vllm_neuron.functional.moe.router up to the L1 renorm (linear, softmax, topk, renorm). The scatter
    of the top-k values into zeros [T, E] and the index_select of this rank's columns become one select per top-k
    slot on [T, e]: the top-k indices of a row are distinct, so each column takes at most one value, unchanged.
    """
    hs = x.to(torch.float32)  # NF.router: hidden_states.to(computation_dtype)
    logits = F.linear(hs.to(torch.float32), router_weights.T.to(torch.float32), None)
    probs = F.softmax(logits, dim=-1)  # _apply_activation("softmax")
    top_p, top_i = torch.topk(probs, top_k, dim=-1)
    top_p = top_p / top_p.sum(dim=-1, keepdim=True)
    li = top_i.to(torch.int32) - rank.to(torch.int32).reshape(1, 1) * e  # this rank's expert index, else outside [0, e)
    cols = torch.arange(e, device=x.device, dtype=torch.int32).view(1, e)
    aff = torch.zeros(x.shape[0], e, dtype=torch.float32, device=x.device)
    for j in range(top_k):
        aff = torch.where(li[:, j:j + 1] == cols, top_p[:, j:j + 1], aff)
    return aff


def routed_kernels_local(self, x: torch.Tensor, is_decode: bool) -> torch.Tensor:
    """``Qwen4ExpSparseMoe._routed_kernels`` for a prefill FP8 step with TP > 1 and kernels: local_affinities, then
    the prefill code of layers._routed_fp8 without get_local_expert_affinities (the affinities are already local).
    Every other call runs the original."""
    from vllm_neuron.utils.neuron_utils import can_run_kernel

    if is_decode or not self.experts.fp8 or self.tp.size <= 1 or not can_run_kernel(x):
        return _ORIG["routed_kernels"](self, x, is_decode)
    import vllm_neuron.functional as NF
    from vllm.distributed.parallel_state import get_tp_group

    g = self.gate
    router_weights = g._wio_t if g._wio_ready and 0 < x.shape[0] <= L._WEIGHTS_IN_OUT_MAX_T else g.weight.T
    ex = self.experts
    e, h, two_i = ex.gate_up_proj.shape  # e = local experts
    rank = L.rank_tensor(self.tp, x.device)
    affinities = local_affinities(x, router_weights, self.top_k, rank, e).to(x.dtype)
    gate_up = ex.gate_up_proj.view(e, h, 2, two_i // 2)
    down = ex.down_proj
    masked, token_position_to_id, block_to_expert, conditions = NF.build_blockwise_mapping(
        expert_affinities=affinities,
        num_local_experts=e,
        num_experts_per_token=self.top_k,
        block_size=L.MOE_CTE_BLOCK_SIZE,
        moe_group=get_tp_group(),
        tp_degree=1,
    )
    from .kernels.moe_cte_dynamic import default_static_blocks, moe_cte_dynamic  # call time (moe_prefill rebinds it)

    return moe_cte_dynamic(
        x, masked, gate_up, down, token_position_to_id.to(dtype=torch.int32),
        block_to_expert.to(dtype=torch.int32), conditions.to(dtype=torch.int32),
        L.MOE_CTE_BLOCK_SIZE, default_static_blocks(e), skip_token=True, skip_weight=False,
        gate_up_proj_scale=ex.gate_up_scale, down_proj_scale=ex.down_scale)


def install() -> bool:
    """Rebind the two class attributes when the switch is on (idempotent)."""
    if not ENABLED:
        return False
    _ORIG.setdefault("delta_rule", L.Qwen4ExpGatedDeltaNet._delta_rule)
    L.Qwen4ExpGatedDeltaNet._delta_rule = delta_rule_ckpt
    _ORIG.setdefault("routed_kernels", L.Qwen4ExpSparseMoe._routed_kernels)
    L.Qwen4ExpSparseMoe._routed_kernels = routed_kernels_local
    return True
