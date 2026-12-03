# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Component tests of FlexOlmo against HuggingFace in CPU mode.

Each test runs the code under ``src/`` on 2 ``MPExecutor`` CPU ranks (TP 2,
with sequence parallelism in prefill) and compares it three ways with the HF
``transformers.models.flex_olmo`` modules: HF FP32 (baseline), HF BF16
(expected) and the contrib code in BF16 (actual), with
``vllm_neuron.accuracy.testing.assert_close_three_way``. The weights are
seeded synthetic tensors in the per-expert layout of the published
checkpoint, loaded through the real weight loaders.

CPU mode runs the torch fallbacks of the ``NF`` APIs and the torch expert
path of the decode MoE block, not the NKI kernels. So these tests check the
model code, the weight layout, the TP collectives and the paged KV cache
handling, not the kernels.

Two geometries run (``flex_olmo_test_utils``):

* ``tiny``: 1 KV head on each rank. Decode reads a 3D cache.
* ``tiny_gqa``: 2 KV heads on each rank. Decode keeps the 4D cache, and
  ``NF.attention_decode`` reads it through the shared block table. This is the
  layout of FlexOlmo-7x7B-1T at TP 8 (4 KV heads on each rank).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native pytest \\
        contrib/models/flex_olmo/test/unit/test_components.py -v
"""

from functools import partial

import pytest
import torch
from flex_olmo_test_utils import (
    TINY_DIMS,
    TINY_GQA_DIMS,
    TINY_TP,
    full_model_load,
    hf_layer_goldens,
    hf_model_goldens,
    layer_model_load,
    make_hidden_states,
    make_input_ids,
    num_cache_blocks,
    run_layer_prefill_decode,
    run_model_prefill_decode,
)

from vllm_neuron import envs

pytestmark = pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1."
)

GEOMETRIES = [
    pytest.param(TINY_DIMS, id="tiny"),
    pytest.param(TINY_GQA_DIMS, id="tiny_gqa"),
]

# Prefill length and decode steps. The prefill length is a multiple of the TP
# size, as sequence parallelism needs.
PREFILL_TOKENS = 128
DECODE_STEPS = 3


def _executor(model_load):
    from vllm_neuron.utils.executor import MPExecutor

    return MPExecutor(world_size=TINY_TP, model_load=model_load, device="cpu")


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("dims", GEOMETRIES)
def test_decoder_layer_prefill_decode(dims):
    """One decoder layer: a 128-token prefill and 3 decode steps against HF."""
    seed, layer_idx, T, D = 11, 0, PREFILL_TOKENS, DECODE_STEPS
    torch.manual_seed(42)

    x = make_hidden_states(dims, T + D, seed=seed + 100)
    gold32, gold16 = hf_layer_goldens(dims, layer_idx, seed, x)

    num_blocks = num_cache_blocks(T + D)
    executor = _executor(
        partial(layer_model_load, dims, layer_idx, seed, num_blocks, T // TINY_TP)
    )
    prefill_out, decode_out = run_layer_prefill_decode(
        executor, dims, layer_idx, x, T, num_blocks
    )
    actual = torch.cat([torch.cat(prefill_out, dim=0)] + decode_out, dim=0)
    assert actual.shape == gold16.shape

    for label, rows in [("prefill", slice(0, T)), ("decode", slice(T, T + D))]:
        assert_three_way(gold32[rows], gold16[rows], actual[rows], f"layer/{label}")

    # The residual dominates the layer output. Also compare the layer update.
    xf = x.float()
    assert_three_way(
        gold32 - xf, gold16.float() - xf, actual.float() - xf, "layer/delta"
    )


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("dims", GEOMETRIES)
def test_small_model_logits(dims):
    """A 2-layer model: the prefill and decode logits against the HF model."""
    seed, num_layers, T, D = 23, 2, PREFILL_TOKENS, DECODE_STEPS
    torch.manual_seed(42)

    input_ids = make_input_ids(dims, T + D, seed=seed + 100)
    gold32, gold16 = hf_model_goldens(dims, num_layers, seed, input_ids)

    num_blocks = num_cache_blocks(T + D)
    executor = _executor(partial(full_model_load, dims, num_layers, seed, num_blocks))
    actual = run_model_prefill_decode(executor, num_layers, input_ids, T, num_blocks)
    assert actual.shape == gold16.shape

    for label, rows in [("prefill", slice(0, T)), ("decode", slice(T, T + D))]:
        assert_three_way(gold32[rows], gold16[rows], actual[rows], f"model/{label}")

    # The greedy token must agree with the FP32 reference where FP32 has a
    # clear winner (a top-2 margin larger than the BF16 error).
    top2 = gold32.topk(2, dim=-1).values
    clear = (top2[:, 0] - top2[:, 1]) > 0.1
    assert clear.any()
    assert torch.equal(actual.float().argmax(-1)[clear], gold32.argmax(-1)[clear]), (
        "The greedy tokens differ from the FP32 reference."
    )


def assert_three_way(baseline, expected, actual, name: str) -> None:
    from vllm_neuron.accuracy.testing import assert_close_three_way

    assert_close_three_way([baseline], [expected], [actual], name=f"flex_olmo/{name}")
