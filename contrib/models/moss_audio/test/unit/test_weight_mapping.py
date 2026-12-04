# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mapping of the MOSS-Audio text decoder against the real checkpoint. CPU only.

The test reads the tensor names of the pinned revision from its
``model.safetensors.index.json`` (the local file of
``MOSS_AUDIO_CHECKPOINT_PATH``, or the file on the HuggingFace Hub, with no
download of the weights) and checks the mappings of the model:

- every mapped checkpoint key exists,
- every ``language_model.*`` decoder tensor has a mapping,
- with the untied head of the checkpoint, the ``lm_head`` reads
  ``lm_head.weight``,
- no mapping reads a tensor of the audio encoder, the audio adapter or the
  DeepStack mergers.

``test_tiny_model_cpu.py`` checks that every parameter of the built model
loads.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/moss_audio/test/unit -v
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
    name = "contrib_moss_audio_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("moss_audio_reference")

NUM_LAYERS = 36


def test_weight_mapping_covers_checkpoint():
    """The mappings read exactly the text decoder tensors and the lm_head."""
    model = _local_src.load("model")
    names = set(_reference.read_tensor_names())
    assert _reference.read_config_json()["tie_word_embeddings"] is False
    mappings = model.MossAudioTextForCausalLM.build_text_weight_mappings(
        NUM_LAYERS, tie_word_embeddings=False
    )

    mapped = set()
    for param, keys in mappings.items():
        for key in [keys] if isinstance(keys, str) else keys:
            assert key in names, f"{param} maps to {key}, which is missing."
            mapped.add(key)

    required = set(_reference.text_keys(names)) | {_reference.HF_LM_HEAD_KEY}
    assert sorted(required - mapped) == [], "decoder tensors without a mapping"
    assert sorted(mapped - required) == [], "mappings outside the text decoder"

    # The untied lm_head reads its own tensor.
    assert mappings["lm_head.weight"] == _reference.HF_LM_HEAD_KEY

    # The audio encoder, the adapter and the DeepStack mergers stay unread.
    unmapped = {k.split(".")[0] for k in names if k not in mapped}
    assert unmapped == {
        "audio_adapter",
        "audio_encoder",
        "deepstack_audio_merger_list",
    }

    # Per layer: QKV weight, O projection, Q norm, K norm, two layer norms and
    # three MLP weights. Plus the embedding, the final norm and lm_head.
    assert len(mappings) == NUM_LAYERS * 9 + 3
    # The checkpoint has 11 decoder tensors per layer, the embedding and the
    # final norm, plus the lm_head.
    assert len(required) == NUM_LAYERS * 11 + 3
    layer_ids = {
        int(m.group(1))
        for k in mapped
        if (m := re.match(r"language_model\.layers\.(\d+)\.", k))
    }
    assert layer_ids == set(range(NUM_LAYERS))


def test_tied_mapping_reads_embedding():
    """With tied embeddings, the lm_head reads the embedding tensor."""
    model = _local_src.load("model")
    names = set(_reference.read_tensor_names())
    mappings = model.MossAudioTextForCausalLM.build_text_weight_mappings(
        NUM_LAYERS, tie_word_embeddings=True
    )
    embedding = f"{_reference.HF_TEXT_PREFIX}.embed_tokens.weight"
    assert mappings["lm_head.weight"] == embedding
    assert embedding in names
