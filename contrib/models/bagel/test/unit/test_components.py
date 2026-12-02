# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""The float32-output helpers and the layout helpers of the model. CPU only.

These tests check:

1. ``linear_f32_out`` (``src/linear_f32_out.py``): the float32 result of the
   torch path against a float64 matmul, its input checks, and its kernel gate
   (the kernel does not run in CPU mode without the NKI simulator).
2. ``mlp_f32_out`` (``src/mlp_f32.py``): the float32 result of the torch path
   against a float64 SiLU-gated MLP, the token padding for the LNC cores, and
   the PSUM-bank check of the CTE kernel for each MLP chunk at TP 4.
3. The torch reference of the NKI kernel in ``src/kernels/linear_f32_out.py``.
4. The layout helpers of ``src/model.py``: the MLP chunk bounds and the decode
   row order.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/bagel/test/unit -v
"""

import importlib.util
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_bagel_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()

# The model at TP 4: 7 Q heads of 128 per rank, hidden size 3584, and an
# intermediate shard of 4736 columns per rank.
Q_SIZE = 7 * 128
HIDDEN = 3584
SHARD = 18944 // 4


def test_linear_f32_out_matches_float64():
    """The float32 result of x_t.T @ weight, from bf16 inputs."""
    linear = _local_src.load("linear_f32_out")
    torch.manual_seed(0)
    x_t = torch.randn(Q_SIZE, 37, dtype=torch.bfloat16)
    weight = torch.randn(Q_SIZE, 512, dtype=torch.bfloat16)

    out = linear.linear_f32_out(x_t, weight)
    assert out.dtype == torch.float32
    assert out.shape == (37, 512)
    expected = x_t.double().t() @ weight.double()
    torch.testing.assert_close(out.double(), expected, rtol=1e-5, atol=1e-4)

    # The kernel needs the NKI simulator in CPU mode.
    assert not linear._can_use_kernel(x_t, weight)


def test_linear_f32_out_rejects_bad_inputs():
    linear = _local_src.load("linear_f32_out")
    weight = torch.zeros(Q_SIZE, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="not 2D"):
        linear.linear_f32_out(torch.zeros(7, 128, 4, dtype=torch.bfloat16), weight)
    with pytest.raises(ValueError, match=r"Give x_t as \[K, T\]"):
        linear.linear_f32_out(torch.zeros(4, Q_SIZE, dtype=torch.bfloat16), weight)


def test_kernel_torch_reference():
    """The torch reference of the NKI kernel is the float32 matmul."""
    kernels = _local_src.load("kernels")
    torch.manual_seed(1)
    x_t = torch.randn(256, 5, dtype=torch.bfloat16)
    weight = torch.randn(256, 700, dtype=torch.bfloat16)
    out = kernels.linear_f32_out_torch_ref(x_t, weight)["out"]
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, x_t.float().t() @ weight.float())
    # One weight column block of K tiles fits in SBUF for the largest K of
    # the model: the attention output of 7 heads at TP 4, or the hidden size.
    assert max(Q_SIZE, HIDDEN) <= kernels.MAX_K


def test_mlp_f32_out_matches_float64():
    """The float32 SiLU-gated MLP, from bf16 inputs."""
    mlp = _local_src.load("mlp_f32")
    torch.manual_seed(2)
    x = torch.randn(5, 256, dtype=torch.bfloat16)
    gate = 0.1 * torch.randn(256, 384, dtype=torch.bfloat16)
    up = 0.1 * torch.randn(256, 384, dtype=torch.bfloat16)
    down = 0.1 * torch.randn(384, 256, dtype=torch.bfloat16)

    out = mlp.mlp_f32_out(x, gate, up, down)
    assert out.dtype == torch.float32
    assert out.shape == (5, 256)
    xd = x.double()
    expected = (
        torch.nn.functional.silu(xd @ gate.double()) * (xd @ up.double())
    ) @ down.double()
    torch.testing.assert_close(out.double(), expected, rtol=1e-5, atol=1e-5)

    # The kernel needs the NKI simulator in CPU mode.
    assert not mlp._can_use_kernel(x, gate)


def test_mlp_cte_limits_at_tp4():
    """Each MLP chunk of a TP 4 rank fits the PSUM banks of the CTE kernel."""
    mlp = _local_src.load("mlp_f32")
    model = _local_src.load("model")

    chunks = model.mlp_chunk_bounds(SHARD)
    assert chunks == [(0, 2432), (2432, 4736)]
    for lnc in (1, 2):
        for start, end in chunks:
            for tokens in (1, 4, 2048):
                assert mlp.cte_i_tiles_fit(tokens, HIDDEN, end - start, lnc)
    # The whole shard in one call would not fit.
    assert not mlp.cte_i_tiles_fit(2048, HIDDEN, SHARD, 1)

    # CTE splits the tokens across the LNC cores.
    assert mlp.num_pad_rows(1, 1) == 0
    assert mlp.num_pad_rows(1, 2) == 1
    assert mlp.num_pad_rows(4, 2) == 0
    assert mlp.num_pad_rows(3, 2) == 1


def test_mlp_chunk_bounds():
    """Chunks of at most 4096 columns, on 128-column tile boundaries."""
    model = _local_src.load("model")
    for size in (128, 2048, 4096, 4224, 4736, 9472, 18944):
        bounds = model.mlp_chunk_bounds(size)
        assert bounds[0][0] == 0
        assert bounds[-1][1] == size
        for (start, end), (next_start, _) in zip(bounds, bounds[1:]):
            assert end == next_start
        for start, end in bounds:
            assert 0 < end - start <= 4096
            assert start % 128 == 0
    assert model.mlp_chunk_bounds(9472) == [(0, 3200), (3200, 6400), (6400, 9472)]


def test_decode_rows_to_kt():
    """Decode rows [B * S, N * D] become the [N * D, B * S] kernel input."""
    model = _local_src.load("model")
    rows = torch.arange(3 * Q_SIZE, dtype=torch.float32).view(3, Q_SIZE)
    kt = model.decode_rows_to_kt(rows, Q_SIZE)
    assert kt.shape == (Q_SIZE, 3)
    assert torch.equal(kt[:, 1], rows[1])
    with pytest.raises(ValueError, match="identity W_out"):
        model.decode_rows_to_kt(torch.zeros(3, HIDDEN), Q_SIZE)
