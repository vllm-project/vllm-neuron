# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the Qwen2.5-Omni thinker tests.

- The pinned checkpoint and its local resolution.
- The HuggingFace reference of the thinker text model: the HF
  ``Qwen2_5OmniThinkerTextModel`` and the separate thinker ``lm_head``. The
  full HF thinker class also builds the audio and vision towers, which the
  text path does not need, so the reference builds only these two parts and
  loads them with ``strict=True``.
- A tiny random checkpoint with the Qwen2.5-Omni key layout, for CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import torch
from torch import nn

MODEL_ID = "Qwen/Qwen2.5-Omni-7B"
# The HF revision that the tests and the README pin.
REVISION = "ae9e1690543ffd5c0221dc27f79834d0294cba00"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "QWEN2_5_OMNI_CHECKPOINT_DIR"

ARCHITECTURE = "Qwen2_5OmniModel"
HF_TEXT_PREFIX = "thinker.model"
HF_LM_HEAD_KEY = "thinker.lm_head.weight"

# The files that the reference and the tests read: the configs, the tokenizer
# and the safetensors shards. The checkpoint also has a speaker dictionary
# (spk_dict.pt) for the talker, which the text path does not use.
CHECKPOINT_PATTERNS = ["*.json", "*.safetensors", "merges.txt", "vocab.json"]


def local_checkpoint_dir() -> str | None:
    """Return the local snapshot of ``CHECKPOINT_ENV``, or None when it is unset."""
    path = os.environ.get(CHECKPOINT_ENV)
    if not path:
        return None
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise FileNotFoundError(
            f"{CHECKPOINT_ENV}={path} has no config.json. Set it to a local "
            f"snapshot of {MODEL_ID} at revision {REVISION}."
        )
    return path


def checkpoint_file(name: str) -> str:
    """Return the local path of one small checkpoint file, such as config.json."""
    local = local_checkpoint_dir()
    if local is not None:
        return os.path.join(local, name)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(MODEL_ID, name, revision=REVISION)


def resolve_checkpoint_dir() -> str:
    """Return a local directory with the configs, tokenizer and weights of REVISION."""
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=REVISION, allow_patterns=CHECKPOINT_PATTERNS
    )


def read_config_json() -> dict:
    """Return the ``config.json`` of the pinned checkpoint as a dict."""
    with open(checkpoint_file("config.json")) as f:
        return json.load(f)


def read_weight_map() -> dict[str, str]:
    """Return the safetensors index weight map of the pinned checkpoint."""
    with open(checkpoint_file("model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


def weight_map_of(checkpoint_dir: str) -> dict[str, str]:
    """Return the safetensors index weight map of a local checkpoint directory."""
    with open(os.path.join(checkpoint_dir, "model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


def thinker_text_keys(weight_map) -> list[str]:
    """Return the checkpoint keys of the thinker text decoder and lm_head."""
    keys = [
        k
        for k in weight_map
        if k.startswith(f"{HF_TEXT_PREFIX}.") and not k.endswith("rotary_emb.inv_freq")
    ]
    keys.append(HF_LM_HEAD_KEY)
    return keys


# ============================================================================
# HF reference of the thinker text model
# ============================================================================


def hf_text_config(config_source, attn_implementation: str = "sdpa"):
    """Return the HF thinker text config of a checkpoint directory or a config."""
    from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
        Qwen2_5OmniConfig,
    )

    if isinstance(config_source, (str, os.PathLike)):
        config = Qwen2_5OmniConfig.from_pretrained(config_source)
    else:
        config = config_source
    text_config = config.thinker_config.text_config
    text_config._attn_implementation = attn_implementation
    return text_config


class ThinkerTextReference(nn.Module):
    """HF thinker text model and the separate thinker lm_head.

    The forward signature matches what ``generate_reference_logits`` and
    ``generate_teacher_forced_logits`` of ``vllm_neuron.accuracy`` call.
    """

    def __init__(self, text_config):
        super().__init__()
        from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
            Qwen2_5OmniThinkerTextModel,
        )

        self.config = text_config
        self.model = Qwen2_5OmniThinkerTextModel(text_config)
        self.lm_head = nn.Linear(
            text_config.hidden_size, text_config.vocab_size, bias=False
        )

    def forward(
        self,
        input_ids,
        past_key_values=None,
        cache_position=None,
        use_cache=True,
        return_dict=True,
        **kwargs,
    ):
        # The HF text model takes the positions from the cache length, so
        # ``cache_position`` is not passed on.
        outputs = self.model(
            input_ids=input_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.lm_head(outputs.last_hidden_state)
        return SimpleNamespace(logits=logits, past_key_values=outputs.past_key_values)


def read_tensors(checkpoint_dir: str, names: list[str], dtype: torch.dtype) -> dict:
    """Read the named tensors from the safetensors shards of a checkpoint."""
    from safetensors import safe_open

    weight_map = weight_map_of(checkpoint_dir)
    by_file: dict[str, list[str]] = {}
    for name in names:
        by_file.setdefault(weight_map[name], []).append(name)
    out = {}
    for shard, shard_names in by_file.items():
        with safe_open(
            os.path.join(checkpoint_dir, shard), framework="pt", device="cpu"
        ) as f:
            for name in shard_names:
                out[name] = f.get_tensor(name).to(dtype)
    return out


def load_thinker_text_reference(
    checkpoint_dir: str, dtype: torch.dtype, config=None, attn_implementation="sdpa"
) -> ThinkerTextReference:
    """Load the HF thinker text reference with all layers and the lm_head.

    The signature matches the ``model_loader`` argument of
    ``get_cached_reference_goldens``. ``config`` is not used: the reference
    reads the thinker text config of the checkpoint. The loader reads every
    ``thinker.model.*`` tensor and ``thinker.lm_head.weight`` with
    ``strict=True``, so a missing or extra tensor fails the load.
    """
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
        Qwen2_5OmniRotaryEmbedding,
    )

    checkpoint_dir = os.fspath(checkpoint_dir)
    if not os.path.isdir(checkpoint_dir):
        checkpoint_dir = resolve_checkpoint_dir()
    text_config = hf_text_config(checkpoint_dir, attn_implementation)
    with torch.device("meta"):
        model = ThinkerTextReference(text_config)

    names = thinker_text_keys(weight_map_of(checkpoint_dir))
    tensors = read_tensors(checkpoint_dir, names, dtype)
    state = {}
    for name, tensor in tensors.items():
        if name == HF_LM_HEAD_KEY:
            state["lm_head.weight"] = tensor
        else:
            state["model." + name[len(HF_TEXT_PREFIX) + 1 :]] = tensor
    model.load_state_dict(state, strict=True, assign=True)

    # inv_freq is a non-persistent buffer, so the state dict does not hold it.
    # Build the rotary embedding again on the CPU.
    model.model.rotary_emb = Qwen2_5OmniRotaryEmbedding(config=text_config)
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.is_meta:
            raise RuntimeError(f"Reference tensor {name} is still on the meta device.")
    return model.to(dtype).eval()


# ============================================================================
# Tiny random checkpoint
# ============================================================================

# The head geometry of Qwen2.5-Omni-7B (28 Q heads, 4 KV heads, head_dim 128)
# with 2 layers, a small vocabulary and an intermediate size that gives two
# MLP chunks per rank at TP 4.
TINY_TEXT_CONFIG = {
    "hidden_size": 3584,
    "intermediate_size": 4 * (3200 + 128),
    "num_hidden_layers": 2,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "vocab_size": 1024,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "rope_scaling": {"mrope_section": [16, 24, 24], "rope_type": "default"},
    "tie_word_embeddings": False,
}


def tiny_omni_config(**text_overrides):
    """Return a Qwen2.5-Omni config whose thinker text decoder is tiny."""
    from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
        Qwen2_5OmniConfig,
    )

    text = dict(TINY_TEXT_CONFIG, **text_overrides)
    config = Qwen2_5OmniConfig(
        thinker_config={"text_config": text}, enable_audio_output=False
    )
    config.architectures = [ARCHITECTURE]
    return config


def save_tiny_checkpoint(path: str, seed: int = 42, **text_overrides) -> str:
    """Save a tiny random checkpoint with the thinker key layout and return the path.

    The weights are random with nonzero biases. The checkpoint holds the
    thinker text tensors and the separate ``thinker.lm_head.weight`` in BF16,
    plus one unrelated talker tensor that the model must skip.
    """
    from safetensors.torch import save_file

    config = tiny_omni_config(**text_overrides)
    torch.manual_seed(seed)
    reference = ThinkerTextReference(hf_text_config(config)).float()
    with torch.no_grad():
        for name, p in reference.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif name.endswith(".bias"):
                p.copy_(0.1 * torch.randn_like(p))
            else:
                p.copy_(0.02 * torch.randn_like(p))
    tensors = {}
    for name, tensor in reference.state_dict().items():
        if name == "lm_head.weight":
            key = HF_LM_HEAD_KEY
        elif name.startswith("model."):
            key = f"{HF_TEXT_PREFIX}.{name[len('model.') :]}"
        else:
            continue
        if key.endswith("rotary_emb.inv_freq"):
            continue
        tensors[key] = tensor.to(torch.bfloat16).contiguous()
    tensors["talker.model.norm.weight"] = torch.ones(8, dtype=torch.bfloat16)

    os.makedirs(path, exist_ok=True)
    save_file(tensors, os.path.join(path, "model.safetensors"))
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
        json.dump(
            {"metadata": {}, "weight_map": dict.fromkeys(tensors, "model.safetensors")},
            f,
        )
    config.save_pretrained(path)
    return path


# ============================================================================
# Attention metadata
# ============================================================================


def attn_metadata(
    num_layers: int,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
    max_query_len: int,
    cached_seq_len: int | None = None,
    kv_segment_size: int | None = None,
) -> dict:
    """Build the per-layer attention metadata that the model runner gives.

    Args:
        num_layers: Number of decoder layers.
        block_table: ``[B, max_blocks_per_seq]`` int32 block table.
        slot_mapping: ``[T]`` flat KV write slots, -1 for a padding token.
        block_size: Tokens per KV block.
        max_query_len: Largest number of new tokens of a sequence. 1 is decode.
        cached_seq_len: Tokens already in the cache (segmented prefill).
        kv_segment_size: KV segment size of a segmented prefill, else None.
    """
    entry = {
        "block_table_tensor": block_table.to(torch.int32),
        "slot_mapping": slot_mapping.to(torch.long),
        "max_query_len": max_query_len,
        "block_size": block_size,
        "max_blocks_per_seq": block_table.shape[1],
        "decode_token_threshold": 1,
    }
    if kv_segment_size:
        entry["cached_seq_len"] = torch.tensor([[cached_seq_len]], dtype=torch.int32)
        entry["kv_segment_size"] = kv_segment_size
    return {f"layers.{i}.self_attn": dict(entry) for i in range(num_layers)}
