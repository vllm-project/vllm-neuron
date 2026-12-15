# SPDX-License-Identifier: Apache-2.0
"""Vendored GELU-tanh MoE prefill kernel (``src/kernels/nkilib_moe_gelu``) and the decode kernel (nkilib ``moe_tkg``)
at the Gemma 4 26B-A4B TP=4 rank shape, on the NKI CPU simulator.

Shape: H 3072 (2816 padded to whole 512-column tiles), 128 experts, top-8, I 176 per rank, bf16, POST_SCALE
affinities. Reference: NumPy float32 with a bf16 intermediate. Checked:

- prefill (``bwmm_shard_on_block``, LNC 2, skip_token) at T 128 / 512 (block 128) and 2048 (block 256);
- the vendored ``output_dtype=float32`` option (float32 sum over a token's experts) is closer to float32 than the bf16 sum;
- the vendored copy's SiLU output is bitwise equal to the installed nkilib kernel (only the activation branch changed);
- the installed nkilib 2.34 kernel returns NaN for GELU-tanh (the reason for the copy; fails once nkilib is fixed, then
  drop the copy);
- H 2816 unpadded is out of bounds for the prefill kernel (why the weights are padded);
- decode (``moe_tkg``, LNC 2) with GELU-tanh: selective at T 1 / 4 and all-expert at T 16, at H 2816 and 3072.

Run with ``NKI_SIMULATOR=1``; skipped otherwise. Needs ``nki`` / ``nkilib`` 2.34, not vLLM (``pytest --noconftest``).
Simulator results only; hardware validation is still required.
"""

import importlib
import importlib.util
import os
import pathlib
import sys
import types

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1"
    or importlib.util.find_spec("nki") is None
    or importlib.util.find_spec("nkilib") is None,
    reason="needs NKI_SIMULATOR=1 and nki/nkilib",
)

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

_KDIR = (
    pathlib.Path(__file__).resolve().parents[2] / "src" / "kernels" / "nkilib_moe_gelu"
)
E, K, I_R = 128, 8, 176


def _vendored():
    name = "_gemma4_nkilib_moe_gelu"
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(_KDIR)]
        sys.modules[name] = pkg
    return importlib.import_module(f"{name}.bwmm_shard_on_block").bwmm_shard_on_block


def _bf16():
    import ml_dtypes

    return ml_dtypes.bfloat16


def _gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x**3)))


def _data(T, H, num_experts=E, seed=0):
    bf16 = _bf16()
    r = np.random.default_rng(seed)
    x = r.standard_normal((T, H)).astype(bf16)
    gu = (r.standard_normal((num_experts, H, 2, I_R)) / np.sqrt(H)).astype(bf16)
    dn = (r.standard_normal((num_experts, I_R, H)) / np.sqrt(I_R)).astype(bf16)
    logits = r.standard_normal((T, num_experts))
    idx = np.argsort(-logits, 1)[:, :K].astype(np.int32)
    w = np.exp(np.take_along_axis(logits, idx, 1))
    w /= w.sum(1, keepdims=True)
    aff = np.zeros((T, num_experts), np.float32)
    np.put_along_axis(aff, idx, w, 1)
    return x, gu, dn, aff, idx


def _ref(x, gu, dn, aff, act=_gelu):
    bf16 = _bf16()
    xf = x.astype(np.float32)
    out = np.zeros_like(xf)
    for e in range(gu.shape[0]):
        t = np.nonzero(aff[:, e])[0]
        if len(t):
            g = xf[t] @ gu[e, :, 0].astype(np.float32)
            u = xf[t] @ gu[e, :, 1].astype(np.float32)
            h = (act(g) * u).astype(bf16).astype(np.float32)
            out[t] += (h @ dn[e].astype(np.float32)) * aff[t, e : e + 1]
    return out


def _blocks(aff, B):
    T, n_exp = aff.shape
    N = -(-(T * K - (n_exp - 1)) // B) + n_exp - 1
    pos = np.full((N * B,), -1, np.int32)
    b2e = np.full((N,), n_exp - 1, np.int32)
    blk = 0
    for e in range(n_exp):
        toks = np.nonzero(aff[:, e])[0]
        for j in range(-(-len(toks) // B)):
            c = toks[j * B : (j + 1) * B]
            pos[blk * B : blk * B + len(c)] = c
            b2e[blk] = e
            blk += 1
    return pos, b2e


def _cte(kernel, act, x, gu, dn, aff, B, **kw):
    import nki
    import nki.language as nl
    from nkilib.core.moe.moe_cte.moe_cte_utils import SkipMode
    from nkilib.core.utils.common_types import ExpertAffinityScaleMode

    pos, b2e = _blocks(aff, B)
    out = nki.simulate(kernel)[2](
        hidden_states=x,
        expert_affinities_masked=aff.astype(_bf16()).reshape(-1, 1),
        gate_up_proj_weight=gu,
        down_proj_weight=dn,
        block_size=B,
        token_position_to_id=pos,
        block_to_expert=b2e.reshape(-1, 1),
        activation_function=act,
        skip_dma=SkipMode(True, False),
        compute_dtype=nl.bfloat16,
        is_tensor_update_accumulating=True,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        **kw,
    )
    return np.asarray(out).astype(np.float32)[: x.shape[0], 0, : x.shape[1]]


def _rel(out, ref):
    return float(
        np.linalg.norm(np.nan_to_num(out - ref, nan=1e9)) / np.linalg.norm(ref)
    )


@pytest.mark.parametrize("T, B", [(128, 128), (512, 128), (2048, 256)])
def test_prefill_gelu_tanh(T, B):
    from nkilib.core.utils.common_types import ActFnType

    x, gu, dn, aff, _ = _data(T, 3072, seed=T)
    aff = aff.astype(_bf16()).astype(np.float32)
    out = _cte(_vendored(), ActFnType.GELU_Tanh_Approx, x, gu, dn, aff, B)
    assert np.isfinite(out).all()
    assert _rel(out, _ref(x, gu, dn, aff)) < 1e-2


@pytest.mark.parametrize("T", [128, 512])
def test_prefill_fp32_accumulation(T):
    """output_dtype=float32 (the model's default): the top-8 sum is not rounded to bf16 after every expert. Closer to the
    float32 reference than the bf16 running sum (measured: 2.7e-3 vs 4.3e-3 relative L2)."""
    import nki.language as nl
    from nkilib.core.utils.common_types import ActFnType

    x, gu, dn, aff, _ = _data(T, 3072, seed=T)
    aff = aff.astype(_bf16()).astype(np.float32)
    ref = _ref(x, gu, dn, aff)
    bf = _rel(_cte(_vendored(), ActFnType.GELU_Tanh_Approx, x, gu, dn, aff, 128), ref)
    f32 = _rel(
        _cte(
            _vendored(),
            ActFnType.GELU_Tanh_Approx,
            x,
            gu,
            dn,
            aff,
            128,
            output_dtype=nl.float32,
        ),
        ref,
    )
    assert f32 < 3.5e-3
    assert f32 < 0.8 * bf


def test_prefill_silu_bitwise_equal_to_installed():
    from nkilib.core.moe.moe_cte.bwmm_shard_on_block import bwmm_shard_on_block as stock
    from nkilib.core.utils.common_types import ActFnType

    x, gu, dn, aff, _ = _data(128, 3072, num_experts=16)
    a = _cte(_vendored(), ActFnType.SiLU, x, gu, dn, aff, 128)
    b = _cte(stock, ActFnType.SiLU, x, gu, dn, aff, 128)
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32))


def test_installed_kernel_has_no_gelu():
    """nkilib 2.34: GELU-tanh never writes the intermediate tile. If this fails, the installed kernel is fixed."""
    from nkilib.core.moe.moe_cte.bwmm_shard_on_block import bwmm_shard_on_block as stock
    from nkilib.core.utils.common_types import ActFnType

    x, gu, dn, aff, _ = _data(128, 3072, num_experts=16)
    out = _cte(stock, ActFnType.GELU_Tanh_Approx, x, gu, dn, aff, 128)
    assert not np.isfinite(out).all() or _rel(out, _ref(x, gu, dn, aff)) > 0.5


def test_prefill_needs_whole_512_tiles():
    from nkilib.core.utils.common_types import ActFnType

    x, gu, dn, aff, _ = _data(128, 2816, num_experts=16)
    with pytest.raises(Exception, match="(?i)out-of-bound"):
        _cte(_vendored(), ActFnType.GELU_Tanh_Approx, x, gu, dn, aff, 128)


@pytest.mark.parametrize("H", [2816, 3072])
@pytest.mark.parametrize("T, all_experts", [(1, False), (4, False), (16, True)])
def test_decode_moe_tkg_gelu_tanh(H, T, all_experts):
    import nki
    from nkilib.core.moe.moe_tkg.moe_tkg import moe_tkg
    from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode

    n_exp = 16 if all_experts else E
    x, gu, dn, aff, idx = _data(T, H, num_experts=n_exp, seed=T)
    out = nki.simulate(moe_tkg)[2](
        hidden_input=x,
        expert_gate_up_weights=gu,
        expert_down_weights=dn,
        expert_affinities=aff,
        expert_index=np.zeros_like(idx) if all_experts else idx,
        is_all_expert=all_experts,
        rank_id=np.zeros((1, 1), np.int32) if all_experts else None,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        activation_fn=ActFnType.GELU_Tanh_Approx,
    )
    out = np.asarray(out).astype(np.float32)
    assert np.isfinite(out).all()
    assert _rel(out, _ref(x, gu, dn, aff)) < 1e-2
