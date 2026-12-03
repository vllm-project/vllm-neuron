# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Checkpoint key coverage of the MiniCPM-V text decoder. CPU only.

The weight mappings of the model must name exactly the ``llm.*`` tensors of
the pinned checkpoint index (the Llama text decoder and its ``lm_head``) and
none of the vision tower (``vpm.*``) or resampler (``resampler.*``) tensors.
The test reads ``model.safetensors.index.json`` of the pinned revision from
``MINICPMV_CHECKPOINT_DIR``, or downloads it from the Hub (no weights).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/minicpmv/test/unit -v
"""

import copy
import importlib.util
import pathlib
import sys

import torch


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_minicpmv_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("minicpmv_reference")

# 9 tensors in each layer (q, k, v, o, gate, up, down, 2 RMSNorms) and 3
# outside the layers (embedding, final RMSNorm, lm_head).
TENSORS_PER_LAYER = 9
TOP_LEVEL_TENSORS = 3


class _FakeTPGroup:
    world_size = 4
    rank_in_group = 0
    device_group = None


def test_mappings_cover_the_text_tensors(monkeypatch):
    """Each parameter maps to llm.* tensors, and each llm.* tensor is used."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    model_module = _local_src.load("model")
    monkeypatch.setattr(model_module, "get_tp_group", lambda: _FakeTPGroup())
    config = _local_src.load("config").MiniCPMVTextConfig.from_configs(
        copy.deepcopy(_reference.read_config_json()), NeuronConfig()
    )
    with torch.device("meta"):
        model = model_module.MiniCPMVTextForCausalLM(config)
    mappings = model.checkpoint_mappings()

    # Every parameter has an explicit mapping (no parameter name is a
    # checkpoint key, because the checkpoint keys have the llm. prefix).
    assert set(mappings) == {name for name, _ in model.named_parameters()}

    weight_map = _reference.read_weight_index()["weight_map"]
    text = set(_reference.text_keys(weight_map))
    assert len(text) == 32 * TENSORS_PER_LAYER + TOP_LEVEL_TENSORS == 291
    used = set()
    for value in mappings.values():
        used |= set(value if isinstance(value, list) else [value])
    assert used == text, (
        f"not mapped: {sorted(text - used)[:5]}, "
        f"not in checkpoint: {sorted(used - text)[:5]}"
    )

    # The rest of the checkpoint is the vision tower and the resampler.
    other = set(weight_map) - text
    assert other and all(
        key.split(".")[0] in _reference.OTHER_PREFIXES for key in other
    ), sorted(k for k in other if k.split(".")[0] not in _reference.OTHER_PREFIXES)
