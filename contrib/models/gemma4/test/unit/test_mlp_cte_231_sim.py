# SPDX-License-Identifier: Apache-2.0
"""Vendored nki-library 2.31 CTE MLP (``kernels/mlp_cte_231.py``) on the NKI CPU simulator.

Compared against the installed nki-library 2.34 ``mlp`` (same call the plugin's ``NF.mlp`` makes) and a float32 numpy
GeGLU with the fused RMS pre-norm, at the per-rank Gemma 4 31B shapes it is used for (H 5376; I 672 = TP32, 1344 = TP16).
Needs ``NKI_SIMULATOR=1``, nki and nkilib; runs without vLLM.
"""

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
_KERNELS = pathlib.Path(__file__).resolve().parents[2] / "src" / "kernels"


def _mod():
    name = "_gemma4_kernels_sim"
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(_KERNELS)]
        sys.modules[name] = pkg
    return importlib.import_module(f"{name}.mlp_cte_231")


def _ref(x, ln, g, u, d, eps=1e-6):
    x = x.astype(np.float32)
    h = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * ln.astype(np.float32)
    a = h @ g.astype(np.float32)
    gelu = 0.5 * a * (1 + np.tanh(0.7978845608028654 * (a + 0.044715 * a**3)))
    return (gelu * (h @ u.astype(np.float32))) @ d.astype(np.float32)


@pytest.mark.parametrize(
    "T, inter, lnc", [(512, 672, 2), (384, 1344, 2), (256, 672, 1), (64, 672, 2)]
)
def test_mlp_cte_231_matches_234_and_reference(T, inter, lnc):
    import ml_dtypes
    import nki
    from nkilib.core.mlp.mlp import mlp as mlp_234
    from nkilib.core.utils.common_types import ActFnType as A34
    from nkilib.core.utils.common_types import NormType as N34

    m = _mod()
    H = 5376
    rng = np.random.default_rng(T + inter)
    bf = ml_dtypes.bfloat16
    x = rng.standard_normal((1, T, H)).astype(bf)
    g = (rng.standard_normal((H, inter)) * 0.02).astype(bf)
    u = (rng.standard_normal((H, inter)) * 0.02).astype(bf)
    d = (rng.standard_normal((inter, H)) * 0.02).astype(bf)
    ln = (rng.standard_normal((1, H)) * 0.1 + 1).astype(bf)

    out_231 = nki.simulate(m.mlp_cte_231_kernel)[lnc](
        hidden_tensor=x,
        gate_proj_weights_tensor=g,
        up_proj_weights_tensor=u,
        down_proj_weights_tensor=d,
        normalization_weights_tensor=ln,
        activation_fn=m.ActFnType.GELU_Tanh_Approx,
        normalization_type=m.NormType.RMS_NORM,
        eps=1e-6,
    )
    out_234 = nki.simulate(nki.jit()(mlp_234))[lnc](
        hidden_tensor=x,
        gate_proj_weights_tensor=g,
        up_proj_weights_tensor=u,
        down_proj_weights_tensor=d,
        normalization_weights_tensor=ln,
        activation_fn=A34.GELU_Tanh_Approx,
        normalization_type=N34.RMS_NORM,
        eps=1e-6,
        force_cte_mode=True,
    )
    if isinstance(out_234, (list, tuple)):
        out_234 = out_234[0]
    a = np.asarray(out_231).astype(np.float32)
    b = np.asarray(out_234).astype(np.float32)
    ref = _ref(x[0], ln[0], g, u, d)
    assert a.shape == (1, T, H)
    scale = np.abs(ref).max()
    assert np.abs(a[0] - ref).max() <= 0.02 * scale
    # same algorithm, same bf16 rounding points: the two kernel versions agree to within a bf16 ulp or two
    assert np.abs(a - b).max() <= 0.01 * scale
