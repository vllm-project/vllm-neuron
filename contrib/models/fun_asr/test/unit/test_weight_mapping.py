# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mapping of the Fun-ASR-Nano text decoder against the real checkpoint. CPU only.

The test reads the tensor names of the pinned revision (from the local file
of ``FUN_ASR_CHECKPOINT_DIR``, or from the safetensors header on the
HuggingFace Hub) and checks the mappings of the model:

- every mapped checkpoint key exists,
- every ``llm.model.*`` decoder tensor has a mapping,
- with the tied embeddings of the checkpoint, the ``lm_head`` reads the
  embedding, and ``llm.lm_head.weight`` stays unread,
- no mapping reads a tensor of the audio encoder or the audio adaptor.

``test_tiny_model_cpu.py`` checks that every parameter of the built model
loads.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/fun_asr/test/unit -v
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
    name = "contrib_fun_asr_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("fun_asr_reference")

NUM_LAYERS = 28


def test_weight_mapping_covers_checkpoint():
    """The mappings read exactly the text decoder tensors of the checkpoint."""
    model = _local_src.load("model")
    names = set(_reference.read_tensor_names())
    assert _reference.read_config_json()["tie_word_embeddings"] is True
    mappings = model.FunASRTextForCausalLM.build_text_weight_mappings(
        NUM_LAYERS, tie_word_embeddings=True
    )

    mapped = set()
    for param, keys in mappings.items():
        for key in [keys] if isinstance(keys, str) else keys:
            assert key in names, f"{param} maps to {key}, which is missing."
            mapped.add(key)

    required = set(_reference.text_keys(names))
    assert sorted(required - mapped) == [], "text decoder tensors without a mapping"
    assert sorted(mapped - required) == [], "mappings outside the text decoder"

    # The tied lm_head reads the embedding.
    assert (
        mappings["lm_head.weight"] == f"{_reference.HF_TEXT_PREFIX}.embed_tokens.weight"
    )

    # The separate head tensor, the audio encoder and the audio adaptor of the
    # checkpoint stay unread.
    unmapped = {".".join(k.split(".")[:2]) for k in names if k not in mapped}
    assert unmapped == {
        "llm.lm_head",
        "audio_encoder.encoders0",
        "audio_encoder.encoders",
        "audio_encoder.tp_encoders",
        "audio_encoder.after_norm",
        "audio_encoder.tp_norm",
        "audio_adaptor.linear1",
        "audio_adaptor.linear2",
        "audio_adaptor.blocks",
    }

    # Per layer: QKV weight, O projection, Q norm, K norm, two layer norms and
    # three MLP weights. Plus the embedding, the final norm and lm_head.
    assert len(mappings) == NUM_LAYERS * 9 + 3
    # The checkpoint has 11 decoder tensors per layer, the embedding and the
    # final norm.
    assert len(required) == NUM_LAYERS * 11 + 2
    layer_ids = {
        int(m.group(1))
        for k in mapped
        if (m := re.match(r"llm\.model\.layers\.(\d+)\.", k))
    }
    assert layer_ids == set(range(NUM_LAYERS))


def test_untied_mapping_reads_head_tensor():
    """Without tied embeddings, the lm_head reads ``llm.lm_head.weight``."""
    model = _local_src.load("model")
    names = set(_reference.read_tensor_names())
    mappings = model.FunASRTextForCausalLM.build_text_weight_mappings(
        NUM_LAYERS, tie_word_embeddings=False
    )
    assert mappings["lm_head.weight"] == _reference.HF_LM_HEAD_KEY
    assert _reference.HF_LM_HEAD_KEY in names
