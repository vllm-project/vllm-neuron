# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mappings of the OpenCUA contrib model. CPU only.

These tests check the text weight mappings against the safetensors index of
the pinned checkpoint: every mapped key is in the index, every text weight is
mapped, the vision tower tensors and the stored RoPE buffers are not, and the
fused QKV weight and bias read Q, K and V in that order. The tests read
``model.safetensors.index.json`` from ``OPENCUA_CHECKPOINT_DIR``, or download
it from the HuggingFace Hub. No weights are downloaded.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/opencua/test/unit -v
"""

import importlib.util
import pathlib
import sys


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_opencua_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("opencua_reference")

NUM_LAYERS = 28
# MLP chunks of each rank at TP 4: 4736 columns in chunks of 4096 and 640.
NUM_MLP_CHUNKS = 2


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

    mappings = model.build_text_weight_mappings(NUM_LAYERS, NUM_MLP_CHUNKS, False)
    mapped = _mapped_keys(mappings)
    assert mapped <= names, sorted(mapped - names)[:4]
    # The checkpoint also stores a RoPE inv_freq buffer in each layer. The
    # model computes RoPE from rope_theta, so the load skips them.
    inv_freq = {n for n in names if n.endswith(".self_attn.rotary_emb.inv_freq")}
    assert len(inv_freq) == NUM_LAYERS
    text_tensors = {n for n in names if n.startswith("language_model.")} - inv_freq
    assert mapped == text_tensors, sorted(text_tensors - mapped)[:4]
    assert mappings["lm_head.weight"] == "language_model.lm_head.weight"

    # 28 layers with 5 attention and norm parameters and 3 x 2 MLP chunks
    # each, plus the embedding, the final norm and the LM head.
    assert len(mappings) == NUM_LAYERS * (5 + 3 * NUM_MLP_CHUNKS) + 3
    # The index has 12 weight tensors per layer, the embedding, the final
    # norm, the LM head, and 390 vision tower tensors that the load skips.
    assert len(text_tensors) == NUM_LAYERS * 12 + 3
    other = names - text_tensors - inv_freq
    assert all(n.startswith("vision_tower.") for n in other)
    assert len(other) == 390


def test_qkv_and_mlp_mapping():
    """The fused QKV weight and bias read Q, K and V in order; each MLP chunk
    reads the whole checkpoint weight."""
    model = _local_src.load("model")
    mappings = model.build_text_weight_mappings(1, 2, False)
    base = "language_model.model.layers.0"
    ours = "language_model.layers.0"
    assert mappings[f"{ours}.self_attn.qkv_proj_weight"] == [
        f"{base}.self_attn.q_proj.weight",
        f"{base}.self_attn.k_proj.weight",
        f"{base}.self_attn.v_proj.weight",
    ]
    assert mappings[f"{ours}.self_attn.qkv_proj_bias"] == [
        f"{base}.self_attn.q_proj.bias",
        f"{base}.self_attn.k_proj.bias",
        f"{base}.self_attn.v_proj.bias",
    ]
    for chunk in (0, 1):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            assert (
                mappings[f"{ours}.mlp.{proj}_chunks.{chunk}"]
                == f"{base}.mlp.{proj}.weight"
            )


def test_tied_mapping():
    """With tied embeddings, the LM head reads the embedding matrix."""
    model = _local_src.load("model")
    mappings = model.build_text_weight_mappings(1, 1, True)
    assert mappings["lm_head.weight"] == "language_model.model.embed_tokens.weight"
