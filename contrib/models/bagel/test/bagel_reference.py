# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the BAGEL tests.

- The pinned checkpoint and its local resolution.
- The HuggingFace reference of the language model. The installed transformers
  has no ``bagel`` model type, and the checkpoint ships no modeling code. For
  text input, the BAGEL forward is the forward of its language model with the
  understanding weights: a Qwen2 decoder with a per-head RMSNorm on Q and K
  before RoPE (``qk_norm``). The HF ``Qwen3ForCausalLM`` applies the same
  per-head RMSNorm before RoPE, and with ``attention_bias=True`` it has the
  Qwen2 bias on Q, K and V. It also gives the output projection a bias, which
  the BAGEL checkpoint does not have, so the reference sets that bias to zero.
  The reference loads every understanding tensor of the language model and
  the LM head with ``strict=True``.
- A tiny random checkpoint with the BAGEL key layout, for the CPU tests.
- The per-layer attention metadata that the model runner gives the model.
"""

from __future__ import annotations

import json
import os

import torch

MODEL_ID = "ByteDance-Seed/BAGEL-7B-MoT"
# The HF revision that the tests and the README pin.
REVISION = "5019f57d168e5816e8f3f701b17cc816bb7cf24b"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "BAGEL_CHECKPOINT_DIR"

ARCHITECTURE = "BagelForConditionalGeneration"
HF_TEXT_PREFIX = "language_model.model"
HF_LM_HEAD_KEY = "language_model.lm_head.weight"
# The key part of the generation weights of each text layer.
GENERATION_KEY_PART = "moe_gen"

# The files that the reference and the engine read: the configs, the tokenizer
# and the weights of ema.safetensors. The VAE weights (ae.safetensors) are for
# image generation only.
CHECKPOINT_PATTERNS = [
    "*.json",
    "ema.safetensors",
    "merges.txt",
    "vocab.json",
]
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
]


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


def text_keys(weight_map) -> list[str]:
    """Return the checkpoint keys of the language model and the LM head.

    These are the ``language_model.*`` keys without the generation weights.
    """
    return [
        k
        for k in weight_map
        if k.startswith("language_model.") and GENERATION_KEY_PART not in k
    ]


def register_bagel_config() -> None:
    """Register vLLM's BAGEL config class with transformers' ``AutoConfig``.

    The installed transformers has no ``bagel`` model type. vLLM ships the
    config class that it uses for the checkpoint.
    """
    from transformers import AutoConfig
    from vllm.transformers_utils.configs.bagel import BagelConfig

    AutoConfig.register("bagel", BagelConfig, exist_ok=True)


# ============================================================================
# HF reference of the language model
# ============================================================================


def hf_text_config(config_source, attn_implementation: str = "sdpa"):
    """Return the HF ``Qwen3Config`` of the BAGEL language model.

    Args:
        config_source: A checkpoint directory, or the raw ``config.json`` dict.
        attn_implementation: The HF attention backend.
    """
    from transformers import Qwen3Config

    if isinstance(config_source, (str, os.PathLike)):
        with open(os.path.join(config_source, "config.json")) as f:
            raw = json.load(f)
    else:
        raw = config_source
    llm = raw["llm_config"]
    if not llm.get("qk_norm", False):
        raise ValueError(
            "llm_config does not set qk_norm. The reference expects the BAGEL "
            "language model with the per-head QK RMSNorm."
        )
    if llm.get("rope_scaling"):
        raise ValueError("llm_config has rope_scaling. The reference supports none.")
    num_heads = llm["num_attention_heads"]
    config = Qwen3Config(
        vocab_size=llm["vocab_size"],
        hidden_size=llm["hidden_size"],
        intermediate_size=llm["intermediate_size"],
        num_hidden_layers=llm["num_hidden_layers"],
        num_attention_heads=num_heads,
        num_key_value_heads=llm["num_key_value_heads"],
        head_dim=llm.get("head_dim") or llm["hidden_size"] // num_heads,
        hidden_act=llm["hidden_act"],
        max_position_embeddings=llm["max_position_embeddings"],
        rms_norm_eps=llm["rms_norm_eps"],
        tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": llm["rope_theta"]},
        attention_bias=True,
        use_sliding_window=False,
        layer_types=["full_attention"] * llm["num_hidden_layers"],
        bos_token_id=llm.get("bos_token_id"),
        eos_token_id=llm.get("eos_token_id"),
    )
    config._attn_implementation = attn_implementation
    return config


def read_tensors(checkpoint_dir: str, names: list[str], dtype: torch.dtype) -> dict:
    """Read the named tensors from the safetensors files of a checkpoint."""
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


def load_text_reference(
    checkpoint_dir: str, dtype: torch.dtype, config=None, attn_implementation="sdpa"
):
    """Load the HF reference of the BAGEL language model and LM head.

    The signature matches the ``model_loader`` argument of
    ``get_cached_reference_goldens``. ``config`` is not used: the reference
    reads ``llm_config`` of the checkpoint. The loader reads every
    understanding tensor of the language model and the LM head, adds a zero
    output projection bias for each layer, and loads them with
    ``strict=True``, so a missing or extra tensor fails the load.
    """
    from transformers import Qwen3ForCausalLM
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    checkpoint_dir = os.fspath(checkpoint_dir)
    if not os.path.isdir(checkpoint_dir):
        checkpoint_dir = resolve_checkpoint_dir()
    text_config = hf_text_config(checkpoint_dir, attn_implementation)
    with torch.device("meta"):
        model = Qwen3ForCausalLM(text_config)

    names = text_keys(weight_map_of(checkpoint_dir))
    tensors = read_tensors(checkpoint_dir, names, dtype)
    state = {name[len("language_model.") :]: tensor for name, tensor in tensors.items()}
    for i in range(text_config.num_hidden_layers):
        state[f"model.layers.{i}.self_attn.o_proj.bias"] = torch.zeros(
            text_config.hidden_size, dtype=dtype
        )
    model.load_state_dict(state, strict=True, assign=True)

    # inv_freq is a non-persistent buffer, so the state dict does not hold it.
    # Build the rotary embedding again on the CPU.
    model.model.rotary_emb = Qwen3RotaryEmbedding(config=text_config)
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.is_meta:
            raise RuntimeError(f"Reference tensor {name} is still on the meta device.")
    return model.to(dtype).eval()


# ============================================================================
# Tiny random checkpoint
# ============================================================================

# The head geometry of BAGEL-7B-MoT (28 Q heads, 4 KV heads, head_dim 128,
# hidden size 3584) with 2 layers and a small vocabulary, so that TP 4 gives
# each rank 7 Q heads and 1 KV head. The intermediate size gives each rank a
# 4352-column shard, which the MLP runs in 2 chunks.
TINY_LLM_CONFIG = {
    "architectures": ["Qwen2ForCausalLM"],
    "bos_token_id": 151643,
    "eos_token_id": 151645,
    "hidden_act": "silu",
    "hidden_size": 3584,
    "intermediate_size": 4 * 4352,
    "max_position_embeddings": 4096,
    "max_window_layers": 2,
    "model_type": "qwen2",
    "num_attention_heads": 28,
    "num_hidden_layers": 2,
    "num_key_value_heads": 4,
    "qk_norm": True,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "sliding_window": 131072,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "use_cache": True,
    "use_sliding_window": False,
    "vocab_size": 1024,
}


def tiny_config_json(**llm_overrides) -> dict:
    """Return a BAGEL ``config.json`` dict whose language model is tiny."""
    return {
        "architectures": [ARCHITECTURE],
        "model_type": "bagel",
        "visual_gen": True,
        "visual_und": True,
        "llm_config": dict(TINY_LLM_CONFIG, **llm_overrides),
        "vit_config": {
            "hidden_size": 64,
            "image_size": 28,
            "intermediate_size": 128,
            "model_type": "siglip_vision_model",
            "num_attention_heads": 2,
            "num_hidden_layers": 1,
            "patch_size": 14,
            "num_channels": 3,
        },
        "vae_config": {"z_channels": 16, "downsample": 8},
        "latent_patch_size": 2,
        "max_latent_size": 32,
        "vit_max_num_patch_per_side": 70,
        "connector_act": "gelu_pytorch_tanh",
        "interpolate_pos": False,
        "timestep_shift": 1.0,
        "torch_dtype": "bfloat16",
    }


# Tensors of the other parts of the checkpoint. The text model must skip them.
_SKIPPED_TENSORS = {
    "vit_model.vision_model.embeddings.patch_embedding.weight": (64, 588),
    "vit_pos_embed.pos_embed": (4900, 64),
    "connector.fc1.weight": (64, 64),
    "latent_pos_embed.pos_embed": (1024, 64),
    "llm2vae.weight": (64, 64),
    "time_embedder.mlp.0.weight": (64, 64),
    "encoder.conv_in.weight": (8, 3, 3, 3),
    "decoder.conv_in.weight": (8, 16, 3, 3),
}


def save_tiny_checkpoint(path: str, seed: int = 42, **llm_overrides) -> str:
    """Save a tiny random checkpoint with the BAGEL key layout and return the path.

    The weights are random, with norm weights near 1. The checkpoint holds the
    understanding weights of the language model and the separate LM head in
    BF16. Each layer also has generation weights (``*_moe_gen``) with other
    random values, and the checkpoint has tensors of the vision tower, the
    connector, the VAE and the image generation path. The text model must skip
    all of them, so a wrong mapping changes the logits.
    """
    from safetensors.torch import save_file
    from transformers import Qwen3ForCausalLM

    config = tiny_config_json(**llm_overrides)
    torch.manual_seed(seed)
    reference = Qwen3ForCausalLM(hf_text_config(config)).float()
    with torch.no_grad():
        for name, p in reference.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
            else:
                p.copy_(0.02 * torch.randn_like(p))
    tensors = {}
    for name, tensor in reference.state_dict().items():
        if name.endswith("rotary_emb.inv_freq") or name.endswith("o_proj.bias"):
            continue
        key = f"language_model.{name}"
        tensors[key] = tensor.to(torch.bfloat16).contiguous()
        if name.startswith("model.layers."):
            # The generation weights of the same tensor, with the key layout of
            # the checkpoint: ``self_attn.q_proj_moe_gen.weight``,
            # ``input_layernorm_moe_gen.weight``, ``mlp_moe_gen.down_proj.weight``.
            if ".mlp." in key:
                gen_key = key.replace(".mlp.", f".mlp_{GENERATION_KEY_PART}.")
            else:
                head, leaf = key.rsplit(".", 1)
                gen_key = f"{head}_{GENERATION_KEY_PART}.{leaf}"
            tensors[gen_key] = (0.5 * torch.randn_like(tensor.float())).to(
                torch.bfloat16
            )
    tensors[f"{HF_TEXT_PREFIX}.norm_{GENERATION_KEY_PART}.weight"] = torch.ones(
        config["llm_config"]["hidden_size"], dtype=torch.bfloat16
    )
    for key, shape in _SKIPPED_TENSORS.items():
        tensors[key] = torch.ones(shape, dtype=torch.bfloat16)

    os.makedirs(path, exist_ok=True)
    save_file(tensors, os.path.join(path, "ema.safetensors"))
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
        json.dump(
            {"metadata": {}, "weight_map": dict.fromkeys(tensors, "ema.safetensors")},
            f,
        )
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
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
