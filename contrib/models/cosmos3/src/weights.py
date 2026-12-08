# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Checkpoint layout of Cosmos3: the text weight mappings and their files.

The Cosmos3 checkpoint keeps each component in its own directory. The text
decoder is in ``transformer/`` (``diffusion_pytorch_model-*.safetensors``)
together with the generation tower of the model, and the vision tower is in
``vision_encoder/``. The keys have no prefix and use these names:

- ``layers.N.self_attn.to_q`` / ``to_k`` / ``to_v`` / ``to_out``: the Q, K, V
  and O projections.
- ``layers.N.self_attn.norm_q`` / ``norm_k``: the per-head RMSNorm of Q and K.
- ``layers.N.input_layernorm``, ``layers.N.post_attention_layernorm``,
  ``layers.N.mlp.{gate,up,down}_proj``, ``embed_tokens``, ``norm`` and
  ``lm_head``.

The generation tower (the ``*_moe_gen`` copies of the layers, the
``add_*_proj``, ``to_add_out`` and ``norm_added_*`` projections, and the
time, audio and action modules) produces the video, sound and action outputs
of the model. Text generation does not use it, so the loader skips it.

<-- MODEL-SPECIFIC: every key name here is a Cosmos3 checkpoint key.
"""

from __future__ import annotations

import os
import re

#: The checkpoint directory of the text decoder.
TEXT_SUBFOLDER = "transformer"

#: The files that the text weight load reads from a Hub id: the safetensors
#: shards of ``transformer/`` and its index and config.
TEXT_CHECKPOINT_PATTERNS = [
    f"{TEXT_SUBFOLDER}/*.safetensors",
    f"{TEXT_SUBFOLDER}/*.json",
]

# Keys of the generation tower in transformer/. transformers'
# Cosmos3OmniPreTrainedModel ignores the same keys when it loads the
# checkpoint.
_GENERATION_ONLY_SUBSTRINGS = (
    "_moe_gen",
    ".add_q_proj.",
    ".add_k_proj.",
    ".add_v_proj.",
    ".to_add_out.",
    ".norm_added_q.",
    ".norm_added_k.",
)
_GENERATION_ONLY_PREFIXES = (
    "proj_in.",
    "proj_out.",
    "time_embedder.",
    "audio_proj_in.",
    "audio_proj_out.",
    "action_proj_in.",
    "action_proj_out.",
)
_GENERATION_ONLY_PATTERN = re.compile(r"^(audio|action)_modality_embed(\..*)?$")


def is_generation_only_key(key: str) -> bool:
    """Return True if a checkpoint key belongs to the generation tower.

    Example:
        >>> is_generation_only_key("layers.0.mlp_moe_gen.up_proj.weight")
        True
        >>> is_generation_only_key("layers.0.mlp.up_proj.weight")
        False
    """
    return (
        any(s in key for s in _GENERATION_ONLY_SUBSTRINGS)
        or key.startswith(_GENERATION_ONLY_PREFIXES)
        or _GENERATION_ONLY_PATTERN.match(key) is not None
    )


def build_text_weight_mappings(
    num_layers: int, tie_word_embeddings: bool
) -> dict[str, str | list[str]]:
    """Map each text parameter name to its checkpoint key or keys.

    Example:
        >>> m = build_text_weight_mappings(1, False)
        >>> m["language_model.layers.0.self_attn.q_layernorm.weight"]
        'layers.0.self_attn.norm_q.weight'
    """
    mappings: dict[str, str | list[str]] = {}
    for layer_id in range(num_layers):
        ckpt = f"layers.{layer_id}"
        ours = f"language_model.layers.{layer_id}"
        # Attention: separate Q, K, V → fused QKV
        mappings[f"{ours}.self_attn.qkv_proj_weight"] = [
            f"{ckpt}.self_attn.to_q.weight",
            f"{ckpt}.self_attn.to_k.weight",
            f"{ckpt}.self_attn.to_v.weight",
        ]
        mappings[f"{ours}.self_attn.o_proj_weight"] = f"{ckpt}.self_attn.to_out.weight"
        mappings[f"{ours}.self_attn.q_layernorm.weight"] = (
            f"{ckpt}.self_attn.norm_q.weight"
        )
        mappings[f"{ours}.self_attn.k_layernorm.weight"] = (
            f"{ckpt}.self_attn.norm_k.weight"
        )
        mappings[f"{ours}.input_layernorm.weight"] = f"{ckpt}.input_layernorm.weight"
        mappings[f"{ours}.post_attention_layernorm.weight"] = (
            f"{ckpt}.post_attention_layernorm.weight"
        )
        for proj in ("gate_proj", "up_proj", "down_proj"):
            mappings[f"{ours}.mlp.{proj}_weight"] = f"{ckpt}.mlp.{proj}.weight"
    mappings["language_model.embed_tokens.weight"] = "embed_tokens.weight"
    mappings["language_model.norm.weight"] = "norm.weight"
    mappings["lm_head.weight"] = (
        "embed_tokens.weight" if tie_word_embeddings else "lm_head.weight"
    )
    return mappings


def check_unexpected_keys(unexpected_keys: list[str]) -> None:
    """Reject checkpoint keys that are neither mapped nor generation-only.

    Raises:
        RuntimeError: If a key of ``transformer/`` has no parameter and is not
            a generation tower key. Such a key would be a text weight under a
            name that the mappings do not know.

    Example:
        >>> check_unexpected_keys(["proj_in.weight", "norm_moe_gen.weight"])
    """
    unknown = [k for k in unexpected_keys if not is_generation_only_key(k)]
    if unknown:
        raise RuntimeError(
            f"The Cosmos3 checkpoint has {len(unknown)} unmapped keys in "
            f"{TEXT_SUBFOLDER}/, for example {sorted(unknown)[:4]}. Supply the "
            "original Cosmos3 checkpoint."
        )


def resolve_text_checkpoint_dir(
    checkpoint_path: str, cache_dir: str | None = None, vllm_config=None
) -> str:
    """Return the local ``transformer/`` directory with the text weights.

    The Neuron model runner gives ``load_weights`` the ``--model`` value. The
    shared safetensors loader of vLLM Neuron reads only the files at the top
    of a directory or a Hub repository, and the Cosmos3 text weights are in
    ``transformer/``. For a local directory this returns its ``transformer/``
    subdirectory. For a Hub id it downloads the files of
    ``TEXT_CHECKPOINT_PATTERNS`` at the revision of the engine's model config
    (``--revision``; the default branch when it is unset), so the weights and
    the config are of the same revision, and returns their ``transformer/``
    directory. With ``--load-format dummy`` the loader reads no file, and the
    path is returned unchanged.

    Args:
        checkpoint_path: A local checkpoint directory or a Hub id.
        cache_dir: The download directory of the engine (``--download-dir``),
            or None for the HF cache.
        vllm_config: The vLLM config. None reads the current one.

    Returns:
        The directory for ``SafetensorsCheckpoint``.

    Raises:
        FileNotFoundError: If a local directory has no ``transformer/``.

    Example:
        >>> resolve_text_checkpoint_dir("/path/to/Cosmos3-Nano")  # doctest: +SKIP
        '/path/to/Cosmos3-Nano/transformer'
    """
    if vllm_config is None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
    load_config = getattr(vllm_config, "load_config", None)
    if getattr(load_config, "load_format", None) == "dummy":
        return checkpoint_path

    if os.path.isdir(checkpoint_path):
        text_dir = os.path.join(checkpoint_path, TEXT_SUBFOLDER)
        if not os.path.isdir(text_dir):
            raise FileNotFoundError(
                f"{checkpoint_path} has no {TEXT_SUBFOLDER}/ directory. Supply a "
                "snapshot of a Cosmos3 checkpoint, which keeps its text weights in "
                f"{TEXT_SUBFOLDER}/."
            )
        return text_dir

    model_config = getattr(vllm_config, "model_config", None)
    revision = getattr(model_config, "revision", None)

    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(
        checkpoint_path,
        revision=revision,
        cache_dir=cache_dir,
        allow_patterns=TEXT_CHECKPOINT_PATTERNS,
    )
    return os.path.join(snapshot, TEXT_SUBFOLDER)
