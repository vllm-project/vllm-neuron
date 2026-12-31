# SPDX-License-Identifier: Apache-2.0
"""The Trn3 SiTU blockwise MoE kernel path of ``moe.py`` (``kernels.latent_moe_situ``).

Oracles, all on CPU:

* the kernel's own PyTorch reference (``bwmm_shard_on_block_mx_torch_ref``) fed the
  serving layout, the reordered latent and the blockwise mapping exactly as
  ``latent_moe_situ`` builds them, against the torch expert path of
  ``KimiSparseMoeBlock.forward``: equal up to the MXFP8 activation rounding the
  kernel adds (tight when the dense path rounds its activations the same way);
* the kernel itself under the NKI CPU simulator at LNC2 (``NKI_SIMULATOR=1``).
"""

import os
from types import SimpleNamespace

import pytest
import torch

from _local_src import src_module

ref = pytest.importorskip(
    "nkilib.experimental.kimi_k3.situ_moe_kernel.core.moe.moe_cte.bwmm_shard_on_block_mx_torch"
)
import nki.language as nl  # noqa: E402
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.moe.moe_cte.moe_cte_utils import SkipMode  # noqa: E402
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.utils.common_types import ActFnType  # noqa: E402

BETA, LINEAR_BETA = 4.0, 25.0
GROUP = SimpleNamespace(rank_in_group_tensor=torch.zeros(1, dtype=torch.int32))  # a 1-rank EP-TP group


def _experts(gen, e, inter, hm):
    """Random codes (every byte value) and E8M0 scales of fused ``w13`` and ``w2``."""

    def mx(n, k):
        packed = torch.randint(0, 256, (e, n, k // 2), generator=gen, dtype=torch.uint8)
        scale = torch.randint(110, 120, (e, n, k // 32), generator=gen, dtype=torch.uint8)
        return packed, scale

    return mx(2 * inter, hm), mx(hm, inter)


def _affinities(gen, t, e, k, active_rows=None):
    idx = torch.rand(t, e, generator=gen).topk(k, dim=-1).indices
    aff = torch.zeros(t, e).scatter(1, idx, torch.rand(t, k, generator=gen))
    if active_rows is not None:
        aff[active_rows:] = 0  # tokens routed to other ranks only
    return aff


def _mxfp8(x, dim):
    """Quantize-dequantize to MXFP8 E4M3 in 32-wide blocks along ``dim`` (nkilib quantize_to_mx rule)."""
    x = x.float().movedim(dim, -1)
    b = x.unflatten(-1, (-1, 32))
    amax = b.abs().amax(-1, keepdim=True)
    scale = torch.exp2((torch.frexp(amax)[1] - 1 - 7).float())  # 2^(floor(log2 amax) - emax(E4M3))
    q = (b / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
    return q.flatten(-2).movedim(-1, dim)


def _dense(h, aff, p13, s13, p2, s2, inter):
    """The torch MXFP4 expert path of KimiSparseMoeBlock.forward (BF16)."""
    wl, layers = src_module("weight_loaders"), src_module("layers")
    dt = torch.bfloat16
    w13e, w13o = wl.e2m1_planes(p13, s13, dt)
    gu = torch.einsum("th,eih->eti", h[:, 0::2], w13e) + torch.einsum("th,eih->eti", h[:, 1::2], w13o)
    gate, up = gu.split(inter, dim=-1)
    act = layers.situ_and_mul(gate, up, BETA, LINEAR_BETA)
    w2e, w2o = wl.e2m1_planes(p2, s2, dt)
    y = torch.einsum("eti,ehi->eth", act[..., 0::2], w2e) + torch.einsum("eti,ehi->eth", act[..., 1::2], w2o)
    return torch.einsum("te,eth->th", aff, y.float())


def _dense_mxfp8(h, aff, p13, s13, p2, s2, inter):
    """The same experts in fp32 with the kernel's MXFP8 rounding of the latent and of the SiTU output."""
    wl, layers = src_module("weight_loaders"), src_module("layers")
    w13 = torch.stack([wl.dequant_mxfp4(p, s, torch.float32) for p, s in zip(p13, s13)])
    w2 = torch.stack([wl.dequant_mxfp4(p, s, torch.float32) for p, s in zip(p2, s2)])
    gate, up = torch.einsum("th,eih->eti", _mxfp8(h, -1), w13).split(inter, dim=-1)
    act = _mxfp8(layers.situ_and_mul(gate, up, BETA, LINEAR_BETA), -1)
    return torch.einsum("te,eth->th", aff.bfloat16().float(), torch.einsum("eti,ehi->eth", act, w2))


def _serving(p13, s13, p2, s2):
    wl = src_module("weight_loaders")
    return (wl.w13_mx_serving(p13, "packed"), wl.w13_mx_serving(s13, "scale"),
            wl.w2_mx_serving(p2, "packed"), wl.w2_mx_serving(s2, "scale"))


def _kernel_torch_ref(h, aff, w13, s13, w2, s2, top_k):
    """``latent_moe_situ`` with the kernel replaced by its torch reference."""
    from vllm_neuron.functional.moe.moe_blockwise import build_blockwise_mapping

    t, d = h.shape
    pad = -t % 128
    h = torch.nn.functional.pad(h, (0, 0, 0, pad + 1))
    aff = torch.nn.functional.pad(aff, (0, 0, 0, pad)).to(h.dtype)
    hk = h.reshape(-1, d // 512, 128, 4).permute(0, 3, 1, 2).reshape(-1, d)
    masked, tok, blk, cond = build_blockwise_mapping(aff, aff.shape[1], top_k, 128, GROUP, 1)
    out = ref.bwmm_shard_on_block_mx_torch_ref(
        hidden_states=hk, expert_affinities_masked=masked, gate_up_proj_weight=w13, down_proj_weight=w2,
        token_position_to_id=tok, block_to_expert=blk, conditions=torch.cat([cond, torch.zeros(2, dtype=cond.dtype)]),
        gate_up_proj_scale=s13, down_proj_scale=s2, block_size=128, top_k=top_k,
        activation_function=ActFnType.SiTU, skip_dma=SkipMode(True, True), situ_beta=BETA,
        situ_linear_beta=LINEAR_BETA, weight_dtype=nl.float4_e2m1fn_x4,
    )["output"]
    return out[0, :t]


def _rel(a, b):
    return ((a - b).norm() / b.norm()).item()


@pytest.mark.parametrize("t, active", [(128, None), (200, None), (1, None), (130, 3)])
def test_kernel_reference_matches_torch_experts(t, active):
    gen = torch.Generator().manual_seed(t)
    e, inter, hm, k = 4, 512, 1024, 2
    (p13, s13), (p2, s2) = _experts(gen, e, inter, hm)
    h = (torch.randn(t, hm, generator=gen) * 0.5).bfloat16()
    aff = _affinities(gen, t, e, k, active)
    got = _kernel_torch_ref(h, aff, *_serving(p13, s13, p2, s2), k).float()
    assert got.shape == (t, hm)
    # Same math with the kernel's MXFP8 activations: only the BF16 output rounding remains.
    assert _rel(got, _dense_mxfp8(h, aff, p13, s13, p2, s2, inter)) < 5e-3
    # Against the BF16 dense path: the MXFP8 activation rounding of the kernel.
    assert _rel(got, _dense(h, aff, p13, s13, p2, s2, inter)) < 6e-2


def test_kernel_reference_detects_layout_errors():
    """A wrong latent order (no reorder) is far off: the tight check above is a real layout check."""
    gen = torch.Generator().manual_seed(7)
    e, inter, hm, k, t = 4, 512, 1024, 2, 128
    (p13, s13), (p2, s2) = _experts(gen, e, inter, hm)
    h = (torch.randn(t, hm, generator=gen) * 0.5).bfloat16()
    aff = _affinities(gen, t, e, k)
    perm = h.reshape(t, hm // 512, 128, 4).permute(0, 3, 1, 2).reshape(t, hm)  # undone by the reorder
    got = _kernel_torch_ref(perm, aff, *_serving(p13, s13, p2, s2), k).float()
    assert _rel(got, _dense_mxfp8(h, aff, p13, s13, p2, s2, inter)) > 0.5


@pytest.mark.skipif(os.environ.get("NKI_SIMULATOR") != "1", reason="needs the NKI CPU simulator (NKI_SIMULATOR=1)")
@pytest.mark.parametrize("e, k", [(4, 2), (4, 1), (2, 2)])
@pytest.mark.parametrize("t, active", [(128, None), (127, None), (1, None), (130, 3), (128, 0), (512, None)])
def test_kernel_simulated_lnc2(t, active, e, k):
    kernels = src_module("kernels")
    gen = torch.Generator().manual_seed(100 + t)
    inter, hm = 512, 1024
    (p13, s13), (p2, s2) = _experts(gen, e, inter, hm)
    h = (torch.randn(t, hm, generator=gen) * 0.5).bfloat16()
    aff = _affinities(gen, t, e, k, active)
    w13, sc13, w2, sc2 = _serving(p13, s13, p2, s2)
    got = kernels.latent_moe_situ(h, aff, w13, sc13, w2, sc2, k, 1, GROUP, 1, BETA, LINEAR_BETA).float()
    assert got.shape == (t, hm)
    if active == 0:
        assert got.abs().max() == 0
        return
    want = _kernel_torch_ref(h, aff, w13, sc13, w2, sc2, k).float()
    rows = (got - want).norm(dim=1) / want.norm(dim=1).clamp_min(1e-30)
    routed = aff.any(dim=1)
    # The simulated kernel rounds its intermediates to BF16 before the MXFP8 casts: ~2% off its
    # torch reference (the same with the upstream SiLU activation), with no row lost.
    assert _rel(got, want) < 3e-2 and rows[routed].max() < 0.1
    assert got[~routed].abs().max() == 0 if (~routed).any() else True
    assert _rel(got, _dense(h, aff, p13, s13, p2, s2, inter)) < 6e-2


def test_mapping_safe_tokens_avoids_inexact_block_mapping():
    """The padded token count keeps the device block mapping exact: ``f_len = min(128, T // 16)``
    divides the block size (moe_blockwise.py; T = 384 / 768 / 1536 put tokens in wrong slots)."""
    kernels = src_module("kernels")
    for t in list(range(1, 4200)) + [8191, 8192, 8193, 16384]:
        n = kernels.mapping_safe_tokens(t)
        assert n >= t and n % kernels.BLOCK == 0
        f_len = min(128, n // 16)
        assert kernels.BLOCK % f_len == 0 and n % f_len == 0 and (n // f_len) % 16 == 0
    assert [kernels.mapping_safe_tokens(t) for t in (1, 128, 129, 300, 384, 2048, 2049)] == [
        128, 128, 256, 512, 512, 2048, 4096]


def test_mx_serving_loader_applies_layout():
    wl = src_module("weight_loaders")
    gen = torch.Generator().manual_seed(3)
    (p13, _), (p2, _) = _experts(gen, 2, 512, 1024)
    inner = SimpleNamespace(transform=lambda slices, rank: slices[0])
    assert torch.equal(wl.mx_serving_loader(inner, "w13", "packed").transform([p13], 0), wl.w13_mx_serving(p13, "packed"))
    assert torch.equal(wl.mx_serving_loader(inner, "w2", "packed").transform([p2], 0), wl.w2_mx_serving(p2, "packed"))


@pytest.mark.skipif(os.environ.get("NKI_SIMULATOR") != "1", reason="needs the NKI CPU simulator (NKI_SIMULATOR=1)")
def test_moe_block_kernel_path_simulated(monkeypatch):
    """KimiSparseMoeBlock on the kernel path (simulated, LNC2) against the same block on the dense path."""
    import kimi_test_utils as U
    from vllm.distributed.parallel_state import get_tp_group

    U.init_single_rank()
    U.set_mock_vllm_config()
    try:
        moe, wl = src_module("moe"), src_module("weight_loaders")
        text = U.tiny_text_config(mxfp4=True, moe_intermediate_size=512, routed_expert_hidden_size=1024,
                                  num_experts=4, num_experts_per_token=2)
        cfg = src_module("config").KimiK3Config.from_configs(U.vllm_hf_config(text))
        cfg.torch_dtype = torch.bfloat16
        g = get_tp_group()
        if getattr(g, "rank_in_group_tensor", None) is None:
            g.rank_in_group_tensor = torch.zeros(1, dtype=torch.int32)
        kern = moe.KimiSparseMoeBlock(cfg, 2, g, 1, 0)
        monkeypatch.setattr(moe, "can_run_kernel", lambda *a: False)
        dense = moe.KimiSparseMoeBlock(cfg, 2, g, 1, 0)
        assert kern.mx_kernel and not dense.mx_kernel
        gen = torch.Generator().manual_seed(11)
        (p13, s13), (p2, s2) = _experts(gen, 4, 512, 1024)
        for name, p in dense.named_parameters():
            if name.startswith("experts_"):
                continue
            p.data = (torch.randn(p.shape, generator=gen) * 0.02).to(p.dtype)
        dense.gate.e_score_correction_bias.data.zero_()
        if dense.routed_expert_norm is not None:
            dense.routed_expert_norm.weight.data.fill_(1.0)
        kern.load_state_dict({k: v for k, v in dense.state_dict().items() if not k.startswith("experts_")}, strict=False)
        dense.experts_w13_packed.data, dense.experts_w13_scale.data = p13, s13
        dense.experts_w2_packed.data, dense.experts_w2_scale.data = p2, s2
        kern.experts_w13_packed.data = wl.w13_mx_serving(p13, "packed")
        kern.experts_w13_scale.data = wl.w13_mx_serving(s13, "scale")
        kern.experts_w2_packed.data = wl.w2_mx_serving(p2, "packed")
        kern.experts_w2_scale.data = wl.w2_mx_serving(s2, "scale")
        x = torch.randn(130, cfg.hidden_size, generator=gen).bfloat16()
        with torch.no_grad():
            want, got = dense(x).float(), kern(x).float()
        assert _rel(got, want) < 6e-2
    finally:
        U.reset_process_state()
