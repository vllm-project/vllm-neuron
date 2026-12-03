# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mappings of the Qianfan-OCR text decoder against the pinned checkpoint. CPU only.

Every parameter mapping points at a tensor of the checkpoint's
``model.safetensors.index.json``, and every text tensor of the checkpoint has
exactly one parameter. The tensors without a parameter are the vision tower
(``vision_model.*``) and the projector (``mlp1.*``), which this model does not
implement.

The index comes from ``QIANFAN_OCR_CHECKPOINT_DIR`` or from the HuggingFace
Hub at the pinned revision.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/qianfan_ocr/test/unit -v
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
    name = "contrib_qianfan_ocr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("qianfan_ocr_reference")
_model = _local_src.load("model")


def _flatten(mappings: dict) -> list[str]:
    keys: list[str] = []
    for value in mappings.values():
        keys.extend([value] if isinstance(value, str) else value)
    return keys


def test_mappings_cover_checkpoint_text_tensors():
    names = set(_reference.read_weight_map())
    config = _reference.read_config_json()
    mappings = _model.build_text_weight_mappings(
        config["text_config"]["num_hidden_layers"]
    )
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
    assert any(n.startswith("vision_model.") for n in unmapped)
    assert any(n.startswith("mlp1.") for n in unmapped)
    assert all(n.startswith(_reference.TEXT_PREFIX) for n in mapped)

    # 36 layers with 11 text tensors each, plus the embedding, the final norm
    # and the LM head.
    assert len(mapped) == 36 * 11 + 3
    assert mappings["lm_head.weight"] == "language_model.lm_head.weight"
    assert mappings["language_model.layers.35.self_attn.qkv_proj_weight"] == [
        "language_model.model.layers.35.self_attn.q_proj.weight",
        "language_model.model.layers.35.self_attn.k_proj.weight",
        "language_model.model.layers.35.self_attn.v_proj.weight",
    ]
