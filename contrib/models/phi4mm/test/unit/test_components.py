# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Phi-4-multimodal text decoder: component tests (CPU).

1. ``test_rope_head_permutation``: the Q/K head-dim permutation that puts the
   96 rotary dims of HF into the half-split layout of the kernels.
2. ``test_rope_matches_hf``: the rotary tables, and Q rotated in the kernel
   layout, equal the rotary embedding of the transformers ``Phi3`` model
   after the permutation, for the short factors (positions below 4096) and
   the long factors (positions from 4096).
3. ``test_rope_graph_reads_no_tensor_data``: built under
   ``torch.device("meta")``, as the model runner builds it, the rotary module
   traces to a graph that reads no buffer and no tensor constant, and gives
   the same tables as a CPU build.
4. ``test_mlp_fp32_out_routes_to_cte``: the float32-output MLP of
   ``src/mlp_fp32_out.py`` calls the nkilib kernel in the CTE mode at a
   decode token count, pads the tokens to a multiple of the LNC degree, and
   drops the pad rows. The kernel is a stub.
5. ``test_mlp_fp32_out_nki_simulator``: the same call runs the real nkilib
   kernel in the NKI simulator at the TP 8 shapes of one rank, three-way
   against an FP32 computation and the torch fallback.
6. ``test_mlp_fp32_out_torch_fallback`` and ``test_decoder_mlp_reduces_fp32``:
   the fallback keeps the float32 sum, and ``Phi4MMMLP`` at TP > 1 reduces
   float32 partial sums and casts the result to bfloat16 once.

No Neuron hardware and no download are needed. Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/phi4mm/test/unit/test_components.py -v
"""

import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.model.neuron_config import NeuronConfig

from _local_src import src_module
from phi4mm_test_utils import PINNED_TEXT_CONFIG, reference_config

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

HEAD_DIM = 128
ROTARY_DIM = 96
# Per-rank MLP shapes at TP 8: hidden 3072, intermediate 8192 / 8.
HIDDEN = 3072
INTER_PER_RANK = 1024


def _src_config(use_long_rope: bool = False):
    return src_module("config").Phi4MMConfig.from_configs(
        PINNED_TEXT_CONFIG, NeuronConfig(), use_long_rope=use_long_rope
    )


# =============================================================================
# 1. to 3. Partial-rotary LongRoPE
# =============================================================================


def test_rope_head_permutation():
    perm = src_module("model").rope_head_permutation(HEAD_DIM, ROTARY_DIM)
    assert perm == (
        list(range(0, 48))
        + list(range(96, 112))
        + list(range(48, 96))
        + list(range(112, 128))
    )
    with pytest.raises(ValueError, match="Partial rotary"):
        src_module("model").rope_head_permutation(128, 95)


@pytest.mark.parametrize(
    "use_long_rope, start",
    [(False, 0), (True, 4096)],
    ids=["short_factors", "long_factors"],
)
def test_rope_matches_hf(use_long_rope: bool, start: int):
    """The tables and the rotated Q equal the transformers Phi3 rotary embedding.

    transformers selects the long factors when the sequence is longer than
    original_max_position_embeddings (4096), so the long-factor case uses
    positions from 4096. The two fp32 inv_freq formulas round in a different
    order, so a position p can differ by p times one fp32 ULP of inv_freq in
    the angle. The tolerance covers that; a layout or factor error gives a
    difference of order 1.
    """
    from transformers.models.phi3.modeling_phi3 import (
        Phi3RotaryEmbedding,
        apply_rotary_pos_emb,
    )

    model_module = src_module("model")
    config = _src_config(use_long_rope)
    rotary = model_module.Phi4MMRotaryEmbedding(config)
    positions = torch.arange(start, start + 4096, 7, dtype=torch.int64)
    cos_half, sin_half = rotary(positions, torch.device("cpu"), torch.float32)
    assert cos_half.shape == (positions.shape[0], HEAD_DIM // 2)

    hf_rotary = Phi3RotaryEmbedding(config=reference_config(PINNED_TEXT_CONFIG))
    x = torch.zeros(1, positions.shape[0], HEAD_DIM)
    hf_cos, hf_sin = hf_rotary(x, positions[None])
    hf_cos, hf_sin = hf_cos[0], hf_sin[0]  # [T, 96]
    assert hf_cos.shape[-1] == ROTARY_DIM

    tol = {"rtol": 0, "atol": 2e-3}
    # The rotary slots carry the attention factor (mscale), and the 16
    # pass-through slots of each half carry cos 1 and sin 0.
    torch.testing.assert_close(cos_half[:, :48], hf_cos[:, :48], **tol)
    torch.testing.assert_close(sin_half[:, :48], hf_sin[:, :48], **tol)
    torch.testing.assert_close(cos_half[:, 48:], torch.ones_like(cos_half[:, 48:]))
    torch.testing.assert_close(sin_half[:, 48:], torch.zeros_like(sin_half[:, 48:]))
    factor = PINNED_TEXT_CONFIG["rope_scaling"][
        "long_factor" if use_long_rope else "short_factor"
    ]
    assert rotary.factors == [float(f) for f in factor]

    # Q rotated in the kernel layout equals HF Q rotated, permuted.
    perm = torch.tensor(model_module.rope_head_permutation(HEAD_DIM, ROTARY_DIM))
    torch.manual_seed(0)
    q = torch.randn(3, positions.shape[0], HEAD_DIM)
    cos = torch.cat((cos_half, cos_half), dim=-1)
    sin = torch.cat((sin_half, sin_half), dim=-1)
    kernel = model_module._apply_rotary_emb(q[..., perm], cos, sin)
    hf_q, _ = apply_rotary_pos_emb(q[None], q[None], hf_cos[None], hf_sin[None])
    torch.testing.assert_close(kernel, hf_q[0][..., perm], rtol=0, atol=1e-2)


def test_rope_graph_reads_no_tensor_data():
    """Built on meta, the rotary forward traces with no buffer or constant read."""
    from torch.fx.experimental.proxy_tensor import make_fx

    rotary_cls = src_module("model").Phi4MMRotaryEmbedding
    positions = torch.arange(0, 4096, 61, dtype=torch.int64)
    reference = rotary_cls(_src_config())
    ref_cos, ref_sin = reference(positions, torch.device("cpu"), torch.float32)

    # The runner builds the model under the meta device, so the buffer can be
    # a meta tensor, without values.
    with torch.device("meta"):
        rotary = rotary_cls(_src_config())
    rotary = rotary.to("meta")
    assert rotary.inv_freq.is_meta
    assert "inv_freq" not in rotary.state_dict()
    assert len(rotary.inv_freq_values) == ROTARY_DIM // 2

    def rope(pos):
        return rotary(pos, torch.device("cpu"), torch.float32)

    graph = make_fx(rope)(positions)
    get_attrs = [n.target for n in graph.graph.nodes if n.op == "get_attr"]
    assert get_attrs == [], f"The RoPE graph reads tensor data: {get_attrs}"
    cos, sin = graph(positions)
    torch.testing.assert_close(cos, ref_cos, rtol=0, atol=0)
    torch.testing.assert_close(sin, ref_sin, rtol=0, atol=0)

    # load_weights writes the host copy of inv_freq after the meta build.
    rotary.materialize_inv_freq(torch.device("cpu"))
    assert rotary.inv_freq.device.type == "cpu"
    torch.testing.assert_close(
        rotary.inv_freq,
        reference._compute_inv_freq(torch.device("cpu")),
        rtol=0,
        atol=0,
    )


# =============================================================================
# 4. to 6. Float32-output MLP
# =============================================================================


def _mlp_inputs(num_tokens: int, seed: int = 0):
    torch.manual_seed(seed)
    hidden = torch.randn(num_tokens, HIDDEN, dtype=torch.bfloat16)
    gate = (0.02 * torch.randn(HIDDEN, INTER_PER_RANK)).to(torch.bfloat16)
    up = (0.02 * torch.randn(HIDDEN, INTER_PER_RANK)).to(torch.bfloat16)
    down = (0.02 * torch.randn(INTER_PER_RANK, HIDDEN)).to(torch.bfloat16)
    return hidden, gate, up, down


@pytest.mark.parametrize("lnc", [1, 2])
@pytest.mark.parametrize("num_tokens", [1, 4, 5])
def test_mlp_fp32_out_routes_to_cte(monkeypatch, lnc: int, num_tokens: int):
    """A decode-sized call reaches the CTE kernel with a float32 output."""
    from nkilib.core.utils.common_types import ComputationMode, QuantizationType

    mlp_module = src_module("mlp_fp32_out")
    captured = {}

    def capture_mlp(**kwargs):
        captured.update(kwargs)
        return kwargs["hidden_tensor"].to(torch.float32)

    monkeypatch.setattr(mlp_module, "can_run_kernel", lambda *a, **kw: True)
    monkeypatch.setattr(mlp_module, "get_logical_nc_config", lambda: lnc)
    monkeypatch.setattr(mlp_module, "wrapped_mlp", {lnc: capture_mlp})

    hidden, gate, up, down = _mlp_inputs(num_tokens)
    output = mlp_module.mlp_fp32_out(hidden, gate, up, down)

    assert captured, "mlp_fp32_out used the torch fallback, not the kernel"
    assert captured["mode"] is ComputationMode.PREFILL
    assert captured["output_dtype"] == "float32"
    assert captured["quantization_type"] is QuantizationType.NONE
    padded = captured["hidden_tensor"]
    assert padded.shape[0] == 1 and padded.shape[1] % lnc == 0
    assert padded.shape[1] - num_tokens == -num_tokens % lnc
    assert torch.equal(padded[0, :num_tokens], hidden)
    assert not padded[0, num_tokens:].any(), "the pad rows must be zero"
    assert output.shape == (num_tokens, HIDDEN)
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, hidden.float(), rtol=0, atol=0)


@pytest.mark.parametrize("num_tokens", [1, 4, 256])
def test_mlp_fp32_out_nki_simulator(monkeypatch, num_tokens: int):
    """The real CTE kernel runs in the NKI simulator, three-way against FP32.

    The baseline is the MLP in FP32 on the same BF16 inputs. The torch
    fallback, which rounds the gate and up products to BF16, is the
    same-dtype reference, and the kernel is the target
    (``assert_close_three_way`` with its default bounds).
    """
    from vllm_neuron.accuracy.testing import assert_close_three_way

    mlp_module = src_module("mlp_fp32_out")
    hidden, gate, up, down = _mlp_inputs(num_tokens, seed=num_tokens)
    x = hidden.float()
    baseline = (
        torch.nn.functional.silu(x @ gate.float()) * (x @ up.float())
    ) @ down.float()
    expected = mlp_module._torch_mlp_fp32_out(hidden, gate, up, down)

    monkeypatch.setenv("NKI_SIMULATOR", "1")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    assert mlp_module.can_use_cte_kernel(hidden, gate)
    output = mlp_module.mlp_fp32_out(hidden, gate, up, down)

    assert output.shape == (num_tokens, HIDDEN)
    assert output.dtype == torch.float32
    assert_close_three_way(
        baseline, expected, output, name=f"phi4mm_mlp_fp32_out_t{num_tokens}"
    )


def test_mlp_fp32_out_torch_fallback():
    """Outside the kernel, the down projection runs and returns in float32."""
    mlp_module = src_module("mlp_fp32_out")
    hidden, gate, up, down = _mlp_inputs(4)
    assert not mlp_module.can_use_cte_kernel(hidden, gate)

    output = mlp_module.mlp_fp32_out(hidden, gate, up, down)
    activated = torch.nn.functional.silu(hidden @ gate) * (hidden @ up)
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, activated.float() @ down.float(), rtol=0, atol=0)


class _RecordingTPGroup:
    """A TP group of 2 ranks that records the tensors that it reduces."""

    def __init__(self):
        self.world_size = 2
        self.rank_in_group = 0
        self.device_group = None
        self.reduced = []

    def all_reduce(self, tensor):
        self.reduced.append(tensor)
        return tensor * 2

    def all_gather(self, tensor, dim=0):
        return torch.cat([tensor, tensor], dim=dim)

    def reduce_scatter(self, tensor, dim=0):
        self.reduced.append(tensor)
        return 2 * tensor.chunk(2, dim=dim)[0]


@pytest.mark.parametrize("is_prefill", [False, True], ids=["decode", "prefill"])
def test_decoder_mlp_reduces_fp32(monkeypatch, is_prefill: bool):
    """At TP > 1 the TP reduction adds float32 sums, then casts to bf16 once."""
    model_module = src_module("model")
    group = _RecordingTPGroup()
    monkeypatch.setattr(model_module, "get_tp_group", lambda: group)

    mlp = model_module.Phi4MMMLP(_src_config())
    torch.manual_seed(3)
    hidden = torch.randn(4, HIDDEN, dtype=torch.bfloat16)
    with torch.no_grad():
        for param in (mlp.gate_proj_weight, mlp.up_proj_weight, mlp.down_proj_weight):
            param.copy_((0.02 * torch.randn(param.shape)).to(param.dtype))
        output = mlp(hidden, is_prefill=is_prefill)

    assert len(group.reduced) == 1
    assert group.reduced[0].dtype == torch.float32
    assert output.dtype == torch.bfloat16
    partial = src_module("mlp_fp32_out").mlp_fp32_out(
        torch.cat([hidden, hidden]) if is_prefill else hidden,
        mlp.gate_proj_weight,
        mlp.up_proj_weight,
        mlp.down_proj_weight,
    )
    expected = 2 * (partial[: hidden.shape[0]] if is_prefill else partial)
    torch.testing.assert_close(output, expected.to(torch.bfloat16), rtol=0, atol=0)
