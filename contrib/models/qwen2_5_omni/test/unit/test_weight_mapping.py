# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mapping of the Qwen2.5-Omni thinker against the real checkpoint. CPU only.

The test reads ``model.safetensors.index.json`` of the pinned revision (from
``QWEN2_5_OMNI_CHECKPOINT_DIR``, or downloaded from the HuggingFace Hub) and
checks the mappings of the model at TP 4:

- every mapped checkpoint key exists,
- every thinker text tensor and ``thinker.lm_head.weight`` has a mapping,
- no mapping reads a tensor outside the thinker text model (the vision and
  audio encoders, the talker and token2wav).

``test_tiny_model_cpu.py`` checks that every parameter of the built model
loads.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/qwen2_5_omni/test/unit -v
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
    name = "contrib_qwen2_5_omni_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("qwen2_5_omni_reference")

NUM_LAYERS = 28
# 18944 intermediate columns at TP 4 give chunks of 3200 and 1536 columns.
NUM_MLP_CHUNKS = 2


def test_weight_mapping_covers_checkpoint_index():
    """The mappings read exactly the thinker text tensors of the checkpoint."""
    model = _local_src.load("model")
    weight_map = _reference.read_weight_map()
    mappings = model.Qwen2_5OmniThinkerTextForCausalLM.build_text_weight_mappings(
        NUM_LAYERS, NUM_MLP_CHUNKS
    )

    mapped = set()
    for param, keys in mappings.items():
        for key in [keys] if isinstance(keys, str) else keys:
            assert key in weight_map, f"{param} maps to {key}, which is missing."
            mapped.add(key)

    required = set(_reference.thinker_text_keys(weight_map))
    assert sorted(required - mapped) == [], "thinker text tensors without a mapping"
    assert sorted(mapped - required) == [], "mappings outside the thinker text model"

    # The other components of the checkpoint stay unread.
    prefixes = {k.split(".")[0] for k in weight_map}
    assert {"thinker", "talker", "token2wav"} <= prefixes
    unmapped_thinker = {
        k.split(".")[1]
        for k in weight_map
        if k.startswith("thinker.") and k not in mapped
    }
    assert unmapped_thinker == {"audio_tower", "visual"}

    # Per layer: QKV weight, QKV bias, O projection, two norms and three
    # weights per MLP chunk. Plus the embedding, the final norm and lm_head.
    assert len(mappings) == NUM_LAYERS * (5 + 3 * NUM_MLP_CHUNKS) + 3
    # The checkpoint has 12 tensors per layer, the embedding, the final norm
    # and lm_head.
    assert len(required) == NUM_LAYERS * 12 + 3
    layer_ids = {
        int(m.group(1))
        for k in mapped
        if (m := re.match(r"thinker\.model\.layers\.(\d+)\.", k))
    }
    assert layer_ids == set(range(NUM_LAYERS))
