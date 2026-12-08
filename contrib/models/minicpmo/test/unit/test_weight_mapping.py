# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mapping of the MiniCPM-o text decoder against the real checkpoint. CPU only.

The test reads ``model.safetensors.index.json`` of the pinned revision (from
``MINICPMO_CHECKPOINT_DIR``, or downloaded from the HuggingFace Hub) and
checks the mappings of the model:

- every mapped checkpoint key exists,
- every ``llm.*`` tensor (the text decoder and its ``lm_head``) has a mapping,
- no mapping reads a tensor of the vision tower, the resampler, the audio
  tower, the audio projector or the TTS head.

``test_tiny_model_cpu.py`` checks that every parameter of the built model
loads.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/minicpmo/test/unit -v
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
    name = "contrib_minicpmo_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("minicpmo_reference")

NUM_LAYERS = 28


def test_weight_mapping_covers_checkpoint_index():
    """The mappings read exactly the llm.* tensors of the checkpoint."""
    model = _local_src.load("model")
    weight_map = _reference.read_weight_map()
    mappings = model.MiniCPMOTextForCausalLM.build_text_weight_mappings(NUM_LAYERS)

    mapped = set()
    for param, keys in mappings.items():
        for key in [keys] if isinstance(keys, str) else keys:
            assert key in weight_map, f"{param} maps to {key}, which is missing."
            mapped.add(key)

    required = set(_reference.text_keys(weight_map))
    assert sorted(required - mapped) == [], "llm.* tensors without a mapping"
    assert sorted(mapped - required) == [], "mappings outside the text decoder"

    # The other parts of the checkpoint stay unread.
    prefixes = {k.split(".")[0] for k in weight_map}
    assert prefixes == {"llm", *_reference.OTHER_PREFIXES}
    assert {k.split(".")[0] for k in weight_map if k not in mapped} == set(
        _reference.OTHER_PREFIXES
    )

    # Per layer: QKV weight, QKV bias, O projection, two norms and the gate, up
    # and down weights. Plus the embedding, the final norm and lm_head.
    assert len(mappings) == NUM_LAYERS * 8 + 3
    # The checkpoint has 12 tensors per layer, the embedding, the final norm
    # and lm_head.
    assert len(required) == NUM_LAYERS * 12 + 3
    layer_ids = {
        int(m.group(1))
        for k in mapped
        if (m := re.match(r"llm\.model\.layers\.(\d+)\.", k))
    }
    assert layer_ids == set(range(NUM_LAYERS))
    assert _reference.HF_LM_HEAD_KEY in mapped
