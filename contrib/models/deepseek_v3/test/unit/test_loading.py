# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""DeepSeek-V3 weight-loading tests. CPU only, no checkpoint download.

These tests check:

1. The checkpoint mappings at the pinned size and TP 16: each of 16 CPU ranks
   builds the model of ``src/`` on the meta device. Every parameter has a
   mapping, every mapped key is a tensor of the pinned checkpoint, every
   tensor is read once, and every parameter has the shape and dtype that its
   sharding gives. The tensor list and shapes come from the safetensors
   headers of the pinned revision (``PINNED_TENSORS`` in
   ``test/deepseek_v3_test_utils.py``).
2. ``load_weights`` on tiny checkpoints in the DeepSeek-V3 layout at TP 4,
   with a query LoRA and with a direct ``q_proj``: every parameter shard of
   every rank equals the shard that the HF layout gives (``expected_shard``),
   with the routed experts split by expert (EP). The tensors of the
   multi-token prediction layer after the last decoder layer stay unread.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/deepseek_v3/test/unit -v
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
    name = "contrib_deepseek_v3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("deepseek_v3_test_utils")
_local_src.load("model")

# Parameters of the model: 3 for the embedding, the final norm and the LM
# head, then per layer:
#   layer norms: input, post-attention (2)
#   attention with a query LoRA: q_a_proj, q_a_layernorm, q_b_proj,
#     kv_a_proj, kv_a_layernorm, kv_b_proj, o_proj (7); with a direct
#     q_proj: q_proj and the last four (5)
#   dense MLP: gate, up, down (3)
#   MoE: gate weight, correction bias, experts gate_up, experts down,
#        shared gate, up, down (7)


def _num_params(num_layers: int, num_dense: int, q_lora: bool) -> int:
    attention = 7 if q_lora else 5
    dense = 2 + attention + 3
    moe = 2 + attention + 7
    return 3 + num_dense * dense + (num_layers - num_dense) * moe


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail("Set VLLM_NEURON_CPU_MODE=1 for the DeepSeek-V3 unit tests.")


def test_checkpoint_mappings_cover_pinned_checkpoint():
    executor = MPExecutor(
        world_size=utils.TP_SIZE,
        model_load=functools.partial(utils.pinned_model_mapping_check, "cpu"),
        device="cpu",
    )
    executor.dispatch()
    outputs = executor.collect(timeout=1200)
    tensors = len(utils.pinned_tensors())
    # 16 layers, layer 0 dense: the 3105 tensors of the weight index.
    assert tensors == 3105
    expected = [_num_params(16, 1, q_lora=True), tensors]
    assert [out.tolist() for out in outputs] == [expected] * utils.TP_SIZE


@pytest.mark.parametrize(
    "overrides",
    [None, utils.TINY_DIRECT_Q_OVERRIDES],
    ids=["query_lora", "direct_q_proj"],
)
def test_load_weights_gives_hf_shards(overrides, tmp_path):
    checkpoint = utils.write_tiny_checkpoint(str(tmp_path), overrides=overrides)
    executor = MPExecutor(
        world_size=utils.TINY_TP,
        model_load=functools.partial(utils.tiny_model_load, checkpoint, "cpu"),
        device="cpu",
    )
    executor.dispatch("shards")
    outputs = executor.collect(timeout=600)
    num_layers = utils.TINY_CONFIG["num_hidden_layers"]
    expected = _num_params(num_layers, 1, q_lora=overrides is None)
    assert [int(out[0]) for out in outputs] == [expected] * utils.TINY_TP
