# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mappings against the checkpoint index of the pinned revision. CPU only.

The mappings must read exactly the text decoder tensors of the checkpoint
(``language_model.*``) and leave the projector tensors unread. The audio
encoder of ultravox-v0_4 is not in the checkpoint (``audio_model_id`` names
``openai/whisper-medium``). The layout with ``text_model_id`` reads ``model.*``
of the text checkpoint, and with tied embeddings it reads no ``lm_head``.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/ultravox/test/unit -v
"""

import importlib.util
import pathlib
import re
import sys


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_ultravox_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("ultravox_reference")

NUM_LAYERS = 32


def _mapped_keys(mappings) -> set[str]:
    mapped = set()
    for keys in mappings.values():
        mapped.update([keys] if isinstance(keys, str) else keys)
    return mapped


def test_weight_mapping_covers_checkpoint_index():
    """The mappings read exactly the text decoder tensors of the checkpoint."""
    model = _local_src.load("model")
    weight_map = _reference.read_weight_map()
    mappings = model.build_text_weight_mappings(
        NUM_LAYERS, _reference.BUNDLED_TEXT_PREFIX, False
    )

    mapped = _mapped_keys(mappings)
    missing = sorted(k for k in mapped if k not in weight_map)
    assert missing == [], f"mapped keys missing from the checkpoint: {missing[:5]}"

    required = set(
        _reference.text_keys(weight_map, _reference.BUNDLED_TEXT_PREFIX, False)
    )
    assert sorted(required - mapped) == [], "text decoder tensors without a mapping"
    assert sorted(mapped - required) == [], "mappings outside the text decoder"

    # Only the projector stays unread.
    unmapped = {k for k in weight_map if k not in mapped}
    assert unmapped == {
        "multi_modal_projector.ln_pre.weight",
        "multi_modal_projector.linear_1.weight",
        "multi_modal_projector.linear_2.weight",
        "multi_modal_projector.ln_post.weight",
    }

    # Per layer: QKV weight, O projection, two layer norms and three MLP
    # weights. Plus the embedding, the final norm and lm_head.
    assert len(mappings) == NUM_LAYERS * 7 + 3
    # The checkpoint has 9 tensors per layer, the embedding, the final norm
    # and lm_head.
    assert len(required) == NUM_LAYERS * 9 + 3
    layer_ids = {
        int(m.group(1))
        for k in mapped
        if (m := re.match(r"language_model\.model\.layers\.(\d+)\.", k))
    }
    assert layer_ids == set(range(NUM_LAYERS))


def test_weight_mapping_of_text_model_id_layout():
    """The text_model_id layout reads model.* and, when tied, no lm_head."""
    model = _local_src.load("model")
    tied = model.build_text_weight_mappings(2, "", True)
    assert tied["lm_head.weight"] == "model.embed_tokens.weight"
    assert tied["language_model.norm.weight"] == "model.norm.weight"
    assert tied["language_model.layers.1.self_attn.qkv_proj_weight"] == [
        "model.layers.1.self_attn.q_proj.weight",
        "model.layers.1.self_attn.k_proj.weight",
        "model.layers.1.self_attn.v_proj.weight",
    ]
    assert all(not k.startswith("language_model.") for k in _mapped_keys(tied)), (
        "the text checkpoint has no language_model prefix"
    )

    untied = model.build_text_weight_mappings(2, "", False)
    assert untied["lm_head.weight"] == "lm_head.weight"
