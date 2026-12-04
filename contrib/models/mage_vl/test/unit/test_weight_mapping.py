# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mappings of the Mage-VL contrib model against the real checkpoint.

1. ``test_mappings_cover_checkpoint``: every tensor of the checkpoint's
   safetensors index has exactly one mapping, and every mapped key is in the
   index.
2. ``test_mappings_cover_model_parameters``: the model built from the real
   config on the meta device has exactly the mapped parameters.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/mage_vl/test/unit -v
"""

import importlib.util
import pathlib
import sys
from functools import partial

import pytest
import torch
from torch import nn

from vllm_neuron import envs
from vllm_neuron.utils.executor import MPExecutor


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_mage_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("mage_vl_reference")
_model = _local_src.load("model")
_vision = _local_src.load("vision_encoder")


def _all_mappings(config: dict) -> dict:
    text = _model.MageVLForConditionalGeneration.build_text_weight_mappings(
        config["text_config"]["num_hidden_layers"],
        config.get("tie_word_embeddings", False),
    )
    vision = _vision.MageVLVisionModel.build_weight_mappings(
        config["vision_config"]["num_hidden_layers"]
    )
    return {**text, **{f"visual.{k}": v for k, v in vision.items()}}


def _keys(value) -> list[str]:
    return value if isinstance(value, list) else [value]


def test_mappings_cover_checkpoint():
    config = _reference.read_config()
    weight_map = _reference.read_weight_map()
    mapped = [k for v in _all_mappings(config).values() for k in _keys(v)]

    missing = sorted(k for k in mapped if k not in weight_map)
    assert not missing, f"Mapped keys missing from the checkpoint: {missing[:8]}"
    assert len(mapped) == len(set(mapped)), "A checkpoint key has two mappings"
    unmapped = sorted(set(weight_map) - set(mapped))
    assert not unmapped, f"Checkpoint keys without a mapping: {unmapped[:8]}"
    assert len(weight_map) == 696


class _ParamNames(nn.Module):
    """Build the model on the meta device and return its parameter names."""

    def __init__(self, config: dict):
        super().__init__()
        from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

        with torch.device("meta"):
            self.model = _model.MageVLForConditionalGeneration.from_configs(
                config,
                text_neuron_config=NeuronConfig(),
                encoder_neuron_config=EncoderNeuronConfig(
                    num_encoder_input_buckets=[1024],
                    encoder_attention_block_size=1024,
                    tp_size=1,
                ),
            )

    def forward(self, *args):
        names = sorted(name for name, _ in self.model.named_parameters())
        return torch.tensor([ord(c) for c in "\n".join(names)], dtype=torch.int32)


@pytest.mark.skipif(
    not envs.VLLM_NEURON_CPU_MODE,
    reason="This test builds the model in CPU mode (VLLM_NEURON_CPU_MODE=1).",
)
@pytest.mark.timeout(900)
def test_mappings_cover_model_parameters():
    config = _reference.read_config()
    executor = MPExecutor(
        world_size=1,
        model_load=partial(_ParamNames, config),
        device="cpu",
        encoder_tp_size=1,
        encoder_dp_size=1,
    )
    executor.dispatch()
    encoded = executor.collect(timeout=600)[0]
    names = set("".join(chr(c) for c in encoded.tolist()).split("\n"))
    assert set(_all_mappings(config)) == names
