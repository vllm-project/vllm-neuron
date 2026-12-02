# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mapping of the BAGEL text model against the real checkpoint. CPU only.

The test reads ``model.safetensors.index.json`` of the pinned revision (from
``BAGEL_CHECKPOINT_DIR``, or downloaded from the HuggingFace Hub) and checks
the mappings of the model:

- every mapped checkpoint key exists,
- every understanding tensor of the language model and the LM head has a
  mapping,
- no mapping reads a generation weight (``*_moe_gen``) or a tensor of the
  vision tower, the connector, the VAE or the image generation path.

``test_tiny_model_cpu.py`` checks that every parameter of the built model
loads.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/bagel/test/unit -v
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
    name = "contrib_bagel_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("bagel_reference")

NUM_LAYERS = 28
# 18944 / 4 = 4736 columns per rank at TP 4, in 2 chunks.
NUM_MLP_CHUNKS = 2


def test_weight_mapping_covers_checkpoint_index():
    """The mappings read exactly the understanding tensors of the language model."""
    model = _local_src.load("model")
    weight_map = _reference.read_weight_map()
    mappings = model.BagelTextForCausalLM.build_text_weight_mappings(
        NUM_LAYERS, NUM_MLP_CHUNKS
    )

    mapped = set()
    for param, keys in mappings.items():
        for key in [keys] if isinstance(keys, str) else keys:
            assert key in weight_map, f"{param} maps to {key}, which is missing."
            mapped.add(key)

    required = set(_reference.text_keys(weight_map))
    assert sorted(required - mapped) == [], "language model tensors without a mapping"
    assert sorted(mapped - required) == [], "mappings outside the language model"
    assert not any(_reference.GENERATION_KEY_PART in k for k in mapped)

    # The other parts of the checkpoint stay unread.
    unmapped = {k.split(".")[0] for k in weight_map if k not in mapped}
    assert unmapped == {
        "language_model",  # the generation weights (*_moe_gen)
        "vit_model",
        "vit_pos_embed",
        "connector",
        "latent_pos_embed",
        "llm2vae",
        "vae2llm",
        "time_embedder",
        "encoder",
        "decoder",
    }
    unmapped_text = [
        k for k in weight_map if k.startswith("language_model.") and k not in mapped
    ]
    assert unmapped_text
    assert all(_reference.GENERATION_KEY_PART in k for k in unmapped_text)

    # Per layer: QKV weight, QKV bias, O projection, Q norm, K norm, two layer
    # norms and three MLP weights for each chunk. Plus the embedding, the
    # final norm and the LM head.
    assert len(mappings) == NUM_LAYERS * (7 + 3 * NUM_MLP_CHUNKS) + 3
    # The understanding part of the checkpoint has 14 tensors per layer (Q, K
    # and V weights and biases, the O projection, two QK norms, two layer
    # norms and three MLP weights), the embedding, the final norm and the
    # LM head.
    assert len(required) == NUM_LAYERS * 14 + 3
    layer_ids = {
        int(m.group(1))
        for k in mapped
        if (m := re.match(r"language_model\.model\.layers\.(\d+)\.", k))
    }
    assert layer_ids == set(range(NUM_LAYERS))
