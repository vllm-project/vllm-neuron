# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Falcon weight-loading tests. CPU only, no checkpoint download.

These tests check:

1. The grouped QKV loader: at TP 32 and at TP 4, each rank gets the rows of its
   Q heads and its KV heads, in the order of the HF ``_split_heads`` of the
   Falcon-40B geometry.
2. The checkpoint mappings of the Falcon-40B model: every parameter of the
   model has a mapping, every mapping reads a tensor name of the HF model, and
   every HF tensor name is read, except the tied ``lm_head.weight``. The model
   is built on the meta device on 4 CPU ranks.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/falcon/test/unit -v
"""

import functools
import importlib.util
import pathlib
import sys

import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.utils.executor import MPExecutor


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_falcon_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("falcon_test_utils")
model_module = _local_src.load("model")


@pytest.fixture(autouse=True)
def _require_cpu_mode():
    if not envs.VLLM_NEURON_CPU_MODE:
        pytest.fail("Set VLLM_NEURON_CPU_MODE=1 for the Falcon unit tests.")


class _TensorSlice:
    """The part of the safetensors ``PySafeSlice`` interface that loaders use."""

    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor

    def get_shape(self):
        return list(self._tensor.shape)

    def __getitem__(self, index):
        return self._tensor[index]


@pytest.mark.parametrize("tp", [32, 4])
def test_grouped_qkv_loader_matches_hf_split(tp):
    """Each rank gets its Q heads and its KV heads in the HF row order."""
    from transformers.models.falcon.modeling_falcon import FalconAttention

    torch.manual_seed(42)
    hf_config = utils.hf_config()
    num_heads = hf_config.num_attention_heads
    num_kv = hf_config.num_kv_heads
    head_dim = hf_config.hidden_size // num_heads
    rows = (num_heads + 2 * num_kv) * head_dim
    in_dim = 16
    weight = torch.randn(rows, in_dim)

    with torch.device("meta"):
        hf_attn = FalconAttention(hf_config, layer_idx=0)
    # An identity input gives fused = weight.T, so the split is exact. For the
    # new decoder architecture, _split_heads gives each Q head its K and V.
    fused = weight.transpose(0, 1).unsqueeze(0)  # [1, in_dim, rows]
    q, k, v = hf_attn._split_heads(fused)  # each [1, in_dim, Nh, Dh]

    q_per_rank = num_heads // tp
    kv_per_rank = max(1, num_kv // tp)
    loader = model_module.falcon_qkv_weight_loader(tp, num_heads, num_kv, head_dim)
    for rank in range(tp):
        shard = loader.load([_TensorSlice(weight)], rank)
        assert shard.shape == (in_dim, (q_per_rank + 2 * kv_per_rank) * head_dim)
        q_heads = range(rank * q_per_rank, (rank + 1) * q_per_rank)
        # The first Q head of each KV group carries the K and V of the group.
        group = num_heads // num_kv
        kv_heads = sorted({h // group for h in q_heads})
        assert len(kv_heads) == kv_per_rank
        expected = torch.cat(
            [q[0, :, h] for h in q_heads]
            + [k[0, :, g * group] for g in kv_heads]
            + [v[0, :, g * group] for g in kv_heads],
            dim=-1,
        )
        torch.testing.assert_close(shard, expected, rtol=0, atol=0)


def test_checkpoint_mappings_cover_hf_names():
    """The mappings read only HF tensor names and give every parameter a source.

    Each of 4 CPU ranks builds the Falcon-40B model of src/ and the HF model on
    the meta device and runs the checks of ``MappingCheckHarness``.
    """
    executor = MPExecutor(
        world_size=utils.TINY_TP,
        model_load=functools.partial(utils.pinned_model_mapping_check, "cpu"),
        device="cpu",
    )
    executor.dispatch()
    outputs = executor.collect(timeout=600)
    # 3 embedding and final-norm parameters, 8 per layer, and the LM head.
    expected = 3 + 8 * utils.PINNED_CONFIG["num_hidden_layers"] + 1
    assert [int(out[0]) for out in outputs] == [expected] * utils.TINY_TP
