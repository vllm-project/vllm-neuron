# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Kimi-VL weight-loading tests. CPU only, no checkpoint download.

These tests check:

1. The checkpoint mappings at the pinned size and TP 16: each of 16 CPU ranks
   builds the model of ``src/`` on the meta device. Every parameter has a
   mapping, every mapped key is a text decoder tensor of the pinned
   checkpoint, every text decoder tensor is read once, and every parameter
   has the shape and dtype that its sharding gives. The tensor list and
   shapes come from the safetensors headers of the pinned revision
   (``PINNED_TEXT_TENSORS`` in ``test/kimi_vl_test_utils.py``).
2. ``load_weights`` on a tiny checkpoint in the Kimi-VL layout at TP 4: every
   parameter shard of every rank equals the shard that the HF layout gives
   (``expected_shard``), with the routed experts split by expert (EP).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/kimi_vl/test/unit -v
"""

import functools
import importlib.util
import pathlib
import sys

import pytest

from vllm_neuron import envs
from vllm_neuron.utils.executor import MPExecutor


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_kimi_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("kimi_vl_test_utils")
_local_src.load("model")

# Parameters of the model: 3 for the embedding, the final norm and the LM
# head, 10 for each dense layer and 14 for each MoE layer.
#   layer norms: input, post-attention (2)
#   attention: q_proj, kv_a_proj, kv_a_layernorm, kv_b_proj, o_proj (5)
#   dense MLP: gate, up, down (3)
#   MoE: gate weight, correction bias, experts gate_up, experts down,
#        shared gate, up, down (7)
_DENSE_PARAMS = 2 + 5 + 3
_MOE_PARAMS = 2 + 5 + 7


def _num_params(num_layers: int, num_dense: int) -> int:
    return 3 + num_dense * _DENSE_PARAMS + (num_layers - num_dense) * _MOE_PARAMS


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail("Set VLLM_NEURON_CPU_MODE=1 for the Kimi-VL unit tests.")


def test_checkpoint_mappings_cover_pinned_checkpoint():
    executor = MPExecutor(
        world_size=utils.TP_SIZE,
        model_load=functools.partial(utils.pinned_model_mapping_check, "cpu"),
        device="cpu",
    )
    executor.dispatch()
    outputs = executor.collect(timeout=1200)
    text_tensors = len(utils.pinned_text_tensors())
    # 27 layers, layer 0 dense. The checkpoint has 5317 text decoder tensors
    # besides the 27 rotary inv_freq buffers.
    assert text_tensors == 5317
    expected = [_num_params(27, 1), text_tensors]
    assert [out.tolist() for out in outputs] == [expected] * utils.TP_SIZE


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    return utils.write_tiny_checkpoint(str(tmp_path_factory.mktemp("kimi_vl_tiny")))


def test_load_weights_gives_hf_shards(tiny_checkpoint):
    executor = MPExecutor(
        world_size=utils.TINY_TP,
        model_load=functools.partial(utils.tiny_model_load, tiny_checkpoint, "cpu"),
        device="cpu",
    )
    executor.dispatch("shards")
    outputs = executor.collect(timeout=600)
    num_layers = utils.TINY_TEXT_CONFIG["num_hidden_layers"]
    expected = _num_params(num_layers, 1)
    assert [int(out[0]) for out in outputs] == [expected] * utils.TINY_TP
