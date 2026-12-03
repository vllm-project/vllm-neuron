# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mappings of the Qwen2.5-VL contrib model against the checkpoint. CPU only.

These tests check:

1. The text weight mappings of the pinned checkpoint name only tensors that
   its ``model.safetensors.index.json`` has, and cover every text decoder
   tensor of the index. The LM head maps to the tied embedding, because the
   checkpoint has no ``lm_head.weight``. The vision tower tensors
   (``visual.*``) are not mapped, so the load skips them.
2. The text prefix detection for the two key layouts: ``model.*``
   (transformers 4.x, the pinned checkpoint) and ``model.language_model.*``
   (transformers 5.x), and the mapping of an untied checkpoint.

The tests read the index of the pinned revision from
``QWEN2_5_VL_CHECKPOINT_DIR``, or download it from the HuggingFace Hub.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/qwen2_5_vl/test/unit -v
"""

import importlib.util
import pathlib
import sys

import pytest


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_qwen2_5_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("qwen2_5_vl_reference")

NUM_LAYERS = 36


def _mapped_keys(mappings: dict) -> set[str]:
    keys: set[str] = set()
    for value in mappings.values():
        keys.update(value if isinstance(value, list) else [value])
    return keys


def test_mappings_match_pinned_checkpoint_index():
    """Every mapped key is in the index, and every text tensor is mapped."""
    model = _local_src.load("model")
    weight_map = _reference.read_weight_map()
    names = set(weight_map)

    prefix = model.detect_text_prefix(names)
    assert prefix == "model"
    assert "lm_head.weight" not in names
    mappings = model.build_text_weight_mappings(NUM_LAYERS, prefix, True)

    mapped = _mapped_keys(mappings)
    assert mapped <= names, sorted(mapped - names)[:4]
    text_tensors = {n for n in names if not n.startswith("visual.")}
    assert mapped == text_tensors, sorted(text_tensors - mapped)[:4]
    assert mappings["lm_head.weight"] == "model.embed_tokens.weight"

    # 36 layers with 8 parameters each, plus the embedding, the final norm and
    # the LM head.
    assert len(mappings) == NUM_LAYERS * 8 + 3
    # The index has 432 layer tensors, the embedding, the final norm, and 390
    # vision tensors that the load skips.
    assert len(text_tensors) == NUM_LAYERS * 12 + 2
    assert len(names) - len(text_tensors) == 390


def test_qkv_mapping_order():
    """The fused QKV weight and bias read Q, K and V in this order."""
    model = _local_src.load("model")
    mappings = model.build_text_weight_mappings(1, "model", True)
    base = "model.layers.0.self_attn"
    assert mappings["language_model.layers.0.self_attn.qkv_proj_weight"] == [
        f"{base}.q_proj.weight",
        f"{base}.k_proj.weight",
        f"{base}.v_proj.weight",
    ]
    assert mappings["language_model.layers.0.self_attn.qkv_proj_bias"] == [
        f"{base}.q_proj.bias",
        f"{base}.k_proj.bias",
        f"{base}.v_proj.bias",
    ]


def test_text_prefix_of_both_layouts():
    """The prefix detection reads the 4.x and the 5.x key layouts."""
    model = _local_src.load("model")
    assert (
        model.detect_text_prefix({"model.norm.weight", "visual.merger.ln_q.weight"})
        == "model"
    )
    assert (
        model.detect_text_prefix(
            {"model.language_model.norm.weight", "model.visual.merger.ln_q.weight"}
        )
        == "model.language_model"
    )
    with pytest.raises(ValueError, match="no Qwen2.5-VL text norm weight"):
        model.detect_text_prefix({"transformer.ln_f.weight"})

    mappings = model.build_text_weight_mappings(1, "model.language_model", False)
    assert mappings["language_model.norm.weight"] == "model.language_model.norm.weight"
    assert mappings["lm_head.weight"] == "lm_head.weight"
