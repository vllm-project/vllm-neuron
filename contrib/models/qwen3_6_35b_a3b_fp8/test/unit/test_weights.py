# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""FP8 weight loaders and checkpoint mappings. CPU only.

The tests check:

1. ``read_fp8_shard`` gives, for any row and column range, the same BF16
   values as the FP8 dequantization of transformers (``Fp8Dequantize``) on
   the full tensor, and rejects a scale that is not one value for each
   128 x 128 block.
2. ``has_block_fp8_weights`` finds the scales of the FP8 tiny checkpoint and
   none in the BF16 one.
3. The mappings of every rank at TP 2 name only tensors of the tiny
   checkpoint, and the union of the ranks reads every text-model tensor.
   The vision tower is not read.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/qwen3_6_35b_a3b_fp8/test/unit/test_weights.py -v
"""

import importlib.util
import pathlib
import sys

import pytest
import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location."""
    name = "contrib_qwen3_6_35b_a3b_fp8_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
utils = _local_src.helper("qwen36_test_utils")
weights = _local_src.load("weights")
config_mod = _local_src.load("config")
model_mod = _local_src.load("model")


class _Slice:
    """A minimal stand-in for a safetensors ``PySafeSlice``."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def get_shape(self):
        return list(self.tensor.shape)

    def __getitem__(self, key):
        return self.tensor[key]


def _hf_dequant(weight, scale, dtype):
    from transformers.integrations.finegrained_fp8 import Fp8Dequantize

    return Fp8Dequantize(None)._dequantize_one(weight, scale, dtype)


@pytest.mark.parametrize(
    "rows, cols",
    [
        ((0, 512), (0, 256)),
        ((128, 384), (0, 256)),
        ((64, 192), (32, 160)),
        ((300, 301), (255, 256)),
    ],
    ids=["full", "aligned", "unaligned", "one_element"],
)
def test_read_fp8_shard_matches_hf_dequant(rows, cols):
    gen = torch.Generator().manual_seed(0)
    w = torch.randn(512, 256, generator=gen) * 0.05
    q, scale = utils.quantize_block_fp8(w)
    full = _hf_dequant(q, scale, torch.bfloat16)
    shard = weights.read_fp8_shard(_Slice(q), _Slice(scale), rows, cols, torch.bfloat16)
    assert shard.dtype == torch.bfloat16
    expected = full[rows[0] : rows[1], cols[0] : cols[1]]
    assert torch.equal(shard, expected)


def test_read_fp8_shard_rejects_other_block_size():
    q, scale = utils.quantize_block_fp8(torch.randn(256, 256))
    wrong = scale.repeat_interleave(2, dim=0)  # a [4, 2] grid: 64-row blocks
    with pytest.raises(ValueError, match="one scale for each 128 x 128 block"):
        weights.read_fp8_shard(
            _Slice(q), _Slice(wrong), (0, 256), (0, 256), torch.bfloat16
        )


def test_read_maybe_fp8_reads_plain_weight():
    w = torch.randn(8, 16, dtype=torch.bfloat16)
    out = weights.read_maybe_fp8([_Slice(w)], (2, 6), (4, 12), torch.bfloat16)
    assert torch.equal(out, w[2:6, 4:12])


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    return {
        fp8: utils.make_tiny_checkpoint(
            str(tmp_path_factory.mktemp(f"tiny_fp8_{fp8}")), fp8=fp8
        )
        for fp8 in (True, False)
    }


def test_block_fp8_detection(checkpoints):
    for fp8, path in checkpoints.items():
        names = set(utils.read_tensors(path))
        assert weights.has_block_fp8_weights(names, utils.PREFIX) is fp8
        assert not weights.has_block_fp8_weights(names, "model.visual")


@pytest.mark.parametrize("fp8", [True, False], ids=["fp8", "bf16"])
def test_mappings_cover_text_model(checkpoints, fp8):
    names = set(utils.read_tensors(checkpoints[fp8]))
    cfg = config_mod.Qwen36MoeConfig.from_configs(utils.tiny_hf_config())
    read = set()
    for rank in range(2):
        maps = model_mod.checkpoint_mappings(cfg, rank, 2, fp8)
        for keys in maps.values():
            keys = [keys] if isinstance(keys, str) else keys
            missing = [k for k in keys if k not in names]
            assert not missing, f"rank {rank} maps missing tensors {missing}"
            read.update(keys)
    text = {n for n in names if n.startswith(utils.PREFIX) or n == "lm_head.weight"}
    assert read == text
    assert not any(n.startswith("model.visual") for n in read)
