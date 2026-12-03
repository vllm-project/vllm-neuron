# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mappings of the DeepSeek-OCR text decoder against the pinned checkpoint. CPU only.

Every parameter mapping points at a tensor of the checkpoint's
``model.safetensors.index.json``, and every text tensor of the checkpoint has
exactly one parameter. The tensors without a parameter are the SAM and CLIP
vision towers, the projector and the two image separator tensors, which this
model does not implement.

The index comes from ``DEEPSEEK_OCR_CHECKPOINT_DIR`` or from the HuggingFace
Hub at the pinned revision (one small JSON file).

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/deepseek_ocr/test/unit -v
"""

import importlib.util
import pathlib
import sys
from collections import Counter


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_deepseek_ocr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("deepseek_ocr_reference")
_model = _local_src.load("model")
_config = _local_src.load("config")


def _flatten(mappings: dict) -> list[str]:
    keys: list[str] = []
    for value in mappings.values():
        keys.extend([value] if isinstance(value, str) else value)
    return keys


def test_mappings_cover_checkpoint_text_tensors():
    """The mappings read each text tensor once and leave only the vision tensors."""
    names = set(_reference.read_pinned_weight_map())
    config = _config.DeepseekOCRTextConfig.from_configs(_reference.pinned_config_dict())
    mappings = _model.build_text_weight_mappings(config)
    mapped = _flatten(mappings)

    missing = sorted(set(mapped) - names)
    assert not missing, f"Mapped keys that the checkpoint does not have: {missing[:4]}"
    repeated = [key for key, count in Counter(mapped).items() if count > 1]
    assert not repeated, f"Keys mapped more than once: {repeated[:4]}"
    unmapped = names - set(mapped)
    text_unmapped = sorted(
        n for n in unmapped if not n.startswith(_reference.VISION_PREFIXES)
    )
    assert not text_unmapped, f"Text tensors without a parameter: {text_unmapped[:4]}"
    for prefix in _reference.VISION_PREFIXES:
        assert any(n.startswith(prefix) for n in unmapped), prefix
    assert not any(n.startswith(_reference.VISION_PREFIXES) for n in mapped)

    # The checkpoint has 2710 tensors: 2234 of the text decoder and the LM
    # head, and 476 of the vision side.
    assert len(names) == 2710
    assert len(mapped) == 2234
    assert len(unmapped) == 476
    # Layer 0: 4 attention, 2 norms, 3 dense MLP. Layers 1-11: 4 attention,
    # 2 norms, the gate, 64 * 3 expert and 3 shared-expert tensors.
    assert len(mapped) == 3 + 9 + 11 * (4 + 2 + 1 + 64 * 3 + 3)
    assert mappings["lm_head.weight"] == "lm_head.weight"
    assert mappings["language_model.layers.11.self_attn.qkv_proj_weight"] == [
        "model.layers.11.self_attn.q_proj.weight",
        "model.layers.11.self_attn.k_proj.weight",
        "model.layers.11.self_attn.v_proj.weight",
    ]
    assert mappings["language_model.layers.1.mlp.router_weight"] == (
        "model.layers.1.mlp.gate.weight"
    )
    assert mappings["language_model.layers.0.mlp.down_proj_weight"] == (
        "model.layers.0.mlp.down_proj.weight"
    )
