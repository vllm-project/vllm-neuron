# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Weight mappings of the Cosmos3 text decoder against the pinned checkpoint. CPU only.

1. Every parameter mapping points at a tensor of
   ``transformer/diffusion_pytorch_model.safetensors.index.json``, and every
   tensor of ``transformer/`` has exactly one parameter or is a generation
   tower tensor. The generation tower rules match no mapped tensor.
2. The top-level ``model.safetensors.index.json`` puts every mapped tensor in
   a ``transformer/`` file, which the loader downloads and reads.
3. The LM head maps to ``lm_head.weight``, or to the embedding for a config
   with tied embeddings.

The indexes come from ``COSMOS3_CHECKPOINT_DIR`` or from the HuggingFace Hub at
the pinned revision.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
        pytest contrib/models/cosmos3/test/unit -v
"""

import fnmatch
import importlib.util
import pathlib
import sys
from collections import Counter

import pytest


def _load_local_src():
    """Load this model folder's ``test/_local_src.py`` by file location.

    Every contrib model ships a file with this name, so a plain
    ``import _local_src`` would bind whichever copy entered ``sys.modules``
    first. The per-model name used here cannot collide.
    """
    name = "contrib_cosmos3_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()
_reference = _local_src.helper("cosmos3_reference")
_weights = _local_src.load("weights")


def _flatten(mappings: dict) -> list[str]:
    keys: list[str] = []
    for value in mappings.values():
        keys.extend([value] if isinstance(value, str) else value)
    return keys


def test_mappings_cover_checkpoint_text_tensors():
    names = set(_reference.read_weight_map(_reference.TEXT_INDEX))
    config = _reference.read_config_json()
    mappings = _weights.build_text_weight_mappings(
        config["text_config"]["num_hidden_layers"], config["tie_word_embeddings"]
    )
    mapped = _flatten(mappings)

    missing = sorted(set(mapped) - names)
    assert not missing, f"Mapped keys that the checkpoint does not have: {missing[:4]}"
    repeated = [key for key, count in Counter(mapped).items() if count > 1]
    assert not repeated, f"Keys mapped more than once: {repeated[:4]}"
    assert not [k for k in mapped if _weights.is_generation_only_key(k)]

    unmapped = names - set(mapped)
    unknown = sorted(n for n in unmapped if not _weights.is_generation_only_key(n))
    assert not unknown, f"Tensors without a parameter: {unknown[:4]}"
    _weights.check_unexpected_keys(sorted(unmapped))
    # The generation tower: 11 tensors in each of the 36 layers, its final
    # norm, and the projections and embeddings of the time, video, audio and
    # action modules.
    assert sum(1 for n in unmapped if n.startswith("layers.")) == 36 * 11
    for name in (
        "norm_moe_gen.weight",
        "proj_in.weight",
        "time_embedder.linear_1.weight",
        "audio_proj_in.weight",
        "action_proj_in.fc.weight",
        "audio_modality_embed",
        "action_modality_embed",
    ):
        assert name in unmapped, name

    # 36 layers with 11 text tensors each, plus the embedding, the final norm
    # and the LM head.
    assert len(mapped) == 36 * 11 + 3
    assert mappings["lm_head.weight"] == "lm_head.weight"
    assert mappings["language_model.layers.35.self_attn.qkv_proj_weight"] == [
        "layers.35.self_attn.to_q.weight",
        "layers.35.self_attn.to_k.weight",
        "layers.35.self_attn.to_v.weight",
    ]


def test_loader_files_hold_every_mapped_tensor():
    root = _reference.read_weight_map(_reference.ROOT_INDEX)
    config = _reference.read_config_json()
    mappings = _weights.build_text_weight_mappings(
        config["text_config"]["num_hidden_layers"], config["tie_word_embeddings"]
    )
    for key in _flatten(mappings):
        file_name = root[key]
        assert file_name.startswith("transformer/"), (key, file_name)
        assert any(
            fnmatch.fnmatch(file_name, p) for p in _weights.TEXT_CHECKPOINT_PATTERNS
        ), file_name


def test_unmapped_text_key_is_an_error():
    with pytest.raises(RuntimeError, match="unmapped keys"):
        _weights.check_unexpected_keys(["layers.0.mlp.gate_up_proj.weight"])


def test_lm_head_mapping_for_tied_embeddings():
    mappings = _weights.build_text_weight_mappings(1, True)
    assert mappings["lm_head.weight"] == "embed_tokens.weight"
