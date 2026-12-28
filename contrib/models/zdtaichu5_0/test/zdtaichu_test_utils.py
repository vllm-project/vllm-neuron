# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the ZDTaichu5.0 contrib tests.

- The pinned text decoder config (``llm_config``) of ``TaichuAI/ZDTaichu5.0-9B``
  and the top-level fields that the implementation reads, so that the config
  tests need no download. The vision config is left out: the implementation
  does not read it.
- A random-weight tiny checkpoint with the ZDTaichu5.0 file layout: the
  ``language_model.`` key prefix, a vision tensor that the loader must skip,
  and a ``config.json`` whose ``llm_config`` holds the text decoder config.
- The HF reference: ``transformers`` ``Qwen3_5ForCausalLM``, which the remote
  ZDTaichu5.0 code calls for a text-only forward. Its parameter names are the
  checkpoint keys without the ``language_model.`` prefix.
- The step metadata of Model Runner V2 for direct calls of one layer.
"""

import json
import os
import shutil

import torch
from torch import nn

MODEL_ID = "TaichuAI/ZDTaichu5.0-9B"
HF_REVISION = "bc125a9819a421755f4dcebe498eb81c139b65a3"
CHECKPOINT_ENV = "ZDTAICHU5_0_CHECKPOINT"
ARCHITECTURE = "ZDTaichu5_0_ForConditionalGeneration"
CHECKPOINT_PREFIX = "language_model."

# The tensor-parallel degree of the integration test: 16 Q heads, 4 KV heads,
# 16 GDN key heads and 32 GDN value heads give 2 Q heads, one copy of one KV
# head, 2 key heads and 4 value heads on each rank.
DEVICE_TP = 8

# ``llm_config`` of config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_LLM_CONFIG = {
    "architectures": ["Qwen3_5ForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": None,
    "dtype": "bfloat16",
    "eos_token_id": None,
    "full_attention_interval": 4,
    "head_dim": 256,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "initializer_range": 0.02,
    "intermediate_size": 12288,
    "layer_types": ["linear_attention"] * 3
    + ["full_attention"]
    + ["linear_attention"] * 3
    + ["full_attention"]
    + ["linear_attention"] * 3
    + ["full_attention"]
    + ["linear_attention"] * 3
    + ["full_attention"]
    + ["linear_attention"] * 3
    + ["full_attention"]
    + ["linear_attention"] * 3
    + ["full_attention"]
    + ["linear_attention"] * 3
    + ["full_attention"]
    + ["linear_attention"] * 3
    + ["full_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "max_position_embeddings": 262144,
    "model_type": "qwen3_5_text",
    "mtp_loss_scaling_factor": 0.1,
    "mtp_num_layers": 1,
    "num_attention_heads": 16,
    "num_hidden_layers": 32,
    "num_key_value_heads": 4,
    "pad_token_id": 248044,
    "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
    "tie_word_embeddings": False,
    "use_cache": False,
    "mamba_ssm_dtype": "float32",
    "vocab_size": 248320,
}

# Top-level fields of config.json of MODEL_ID at HF_REVISION, verbatim, without
# the vision fields.
PINNED_TOP_CONFIG = {
    "architectures": [ARCHITECTURE],
    "dtype": "bfloat16",
    "eos_token_id": 248046,
    "hidden_size": 4096,
    "model_type": "zdtaichu5_0",
    "pad_token_id": 248044,
    "tie_word_embeddings": False,
    "llm_config": PINNED_LLM_CONFIG,
}

# The tiny checkpoint of the CPU tests: the ZDTaichu5.0 layer pattern (three
# GDN layers, then one attention layer) twice, with the head widths of the 9B
# model (256 for attention, RoPE on 64 of them; 128 for GDN keys and values),
# so that the NKI kernels accept the shapes in the NKI simulator, and its head
# ratios: 4 Q heads for each KV head and 2 GDN value heads for each key head.
# At TP 2 each rank has 2 Q heads, one copy of the KV head, 1 GDN key head and
# 2 GDN value heads.
TINY_TP = 2
TINY_LLM_OVERRIDES = {
    "vocab_size": 512,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 8,
    "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "max_position_embeddings": 4096,
    "pad_token_id": None,
}
COLLECT_TIMEOUT_S = 1800.0

_CONFIG_MODULE = "configuration_zdtaichu5_0"


# =============================================================================
# Checkpoints
# =============================================================================


def resolve_checkpoint() -> str:
    """Return the local directory of the pinned ZDTaichu5.0 checkpoint.

    ``ZDTAICHU5_0_CHECKPOINT`` points at a checkpoint that is already on disk.
    Without it, download the pinned revision from the HuggingFace Hub: the
    config, tokenizer and safetensors files (about 20 GB) and the config code
    of the checkpoint (``*.py``), which ``trust_remote_code`` loads.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        if not os.path.isfile(os.path.join(path, "config.json")):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={path!r} has no config.json. Set "
                f"{CHECKPOINT_ENV} to a directory with the checkpoint."
            )
        return path

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.py", "*.jinja"],
    )


def _write_config(directory: str, top_config: dict) -> str:
    """Write ``config.json`` with the test config class of ``configuration_zdtaichu5_0.py``."""
    os.makedirs(directory, exist_ok=True)
    shutil.copy(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)), f"{_CONFIG_MODULE}.py"
        ),
        os.path.join(directory, f"{_CONFIG_MODULE}.py"),
    )
    config = {"auto_map": {"AutoConfig": f"{_CONFIG_MODULE}.ZDTaichu5_0_Config"}}
    config.update(top_config)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return directory


def write_pinned_config(directory: str) -> str:
    """Write ``PINNED_TOP_CONFIG`` as ``config.json`` into ``directory``.

    The ``auto_map`` names the test config class instead of the remote code of
    the checkpoint, so that ``AutoConfig`` loads it with no download.
    """
    return _write_config(directory, PINNED_TOP_CONFIG)


def load_hf_config(directory: str):
    """Load the config of a checkpoint directory as vLLM does."""
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(directory, trust_remote_code=True)


def tiny_llm_config(**overrides) -> dict:
    """Return the text decoder config dict of the tiny checkpoint."""
    config = json.loads(json.dumps(PINNED_LLM_CONFIG))
    config.update(TINY_LLM_OVERRIDES)
    config.update(overrides)
    return config


def hf_text_config(llm_config: dict):
    """Build the HF ``Qwen3_5TextConfig`` of a text decoder config dict."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    cfg = dict(llm_config)
    for key in ("architectures", "model_type", "transformers_version"):
        cfg.pop(key, None)
    config = Qwen3_5TextConfig(**cfg)
    config._attn_implementation = "eager"
    return config


def make_tiny_checkpoint(directory: str, seed: int = 42, **llm_overrides) -> str:
    """Save a random-weight tiny ZDTaichu5.0 checkpoint in BF16 into ``directory``.

    The norm weights are random, so a wrong norm form (zero-centered or not)
    changes the output. ``A_log`` and ``dt_bias`` give decays in the range of a
    trained GDN. The projections have a larger scale than the HF init, so the
    mixers, not the embedding of the last token, decide the greedy tokens.
    The directory also gets the config class of ``configuration_zdtaichu5_0.py``,
    which the ``auto_map`` of ``config.json`` names.
    """
    from safetensors.torch import save_file
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    torch.manual_seed(seed)
    llm_config = tiny_llm_config(**llm_overrides)
    model = Qwen3_5ForCausalLM(hf_text_config(llm_config)).float()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.copy_(torch.randn_like(param) * 0.3)
            elif name.endswith("A_log"):
                param.copy_(torch.log(torch.empty_like(param).uniform_(0.5, 8.0)))
            elif name.endswith("dt_bias"):
                param.copy_(torch.randn_like(param) * 0.5)
            elif name.endswith("embed_tokens.weight"):
                param.normal_(0.0, 0.5)
            elif name.endswith("conv1d.weight"):
                param.normal_(0.0, 0.3)
            else:
                param.normal_(0.0, 0.08)

    state = {
        f"{CHECKPOINT_PREFIX}{k}": v.detach().to(torch.bfloat16).contiguous()
        for k, v in model.state_dict().items()
    }
    # A vision tensor: the loader must skip it.
    state["vision_model.dummy.weight"] = torch.zeros(4, dtype=torch.bfloat16)
    os.makedirs(directory, exist_ok=True)
    keys = sorted(state)
    half = len(keys) // 2
    shards = {
        "model-1-of-2.safetensors": keys[:half],
        "model-2-of-2.safetensors": keys[half:],
    }
    weight_map = {}
    for file_name, shard_keys in shards.items():
        save_file(
            {k: state[k] for k in shard_keys},
            os.path.join(directory, file_name),
            metadata={"format": "pt"},
        )
        weight_map.update({k: file_name for k in shard_keys})
    with open(os.path.join(directory, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)

    return _write_config(
        directory,
        {
            "architectures": [ARCHITECTURE],
            "model_type": "zdtaichu5_0",
            "dtype": "bfloat16",
            "tie_word_embeddings": False,
            "llm_config": llm_config,
        },
    )


def checkpoint_tensors(checkpoint: str) -> dict[str, torch.Tensor]:
    """Read every tensor of a checkpoint without the src loaders."""
    from safetensors.torch import load_file

    with open(os.path.join(checkpoint, "model.safetensors.index.json")) as f:
        files = sorted(set(json.load(f)["weight_map"].values()))
    tensors = {}
    for name in files:
        tensors.update(load_file(os.path.join(checkpoint, name)))
    return tensors


# =============================================================================
# HF reference
# =============================================================================


def load_hf_text_model(checkpoint: str, dtype: torch.dtype, config=None) -> nn.Module:
    """Load the HF ``Qwen3_5ForCausalLM`` text decoder of a checkpoint in ``dtype``.

    The loader reads the ``language_model.*`` tensors and removes the prefix.
    It keeps all layers and all checkpoint weights. The signature is the one
    of the ``model_loader`` argument of ``get_cached_reference_goldens``;
    ``config`` is not needed, because ``config.json`` holds the text config.
    """
    from safetensors import safe_open
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    del config
    with open(os.path.join(checkpoint, "config.json")) as f:
        text_config = hf_text_config(json.load(f)["llm_config"])
    text_config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(text_config)

    with open(os.path.join(checkpoint, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    by_file: dict[str, list[str]] = {}
    for key, file_name in weight_map.items():
        if key.startswith(CHECKPOINT_PREFIX):
            by_file.setdefault(file_name, []).append(key)
    state = {}
    for file_name, keys in sorted(by_file.items()):
        with safe_open(
            os.path.join(checkpoint, file_name), framework="pt", device="cpu"
        ) as f:
            for key in keys:
                state[key[len(CHECKPOINT_PREFIX) :]] = f.get_tensor(key).to(dtype)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(
            f"The HF reference load is not complete. Missing: {missing}. "
            f"Unexpected: {unexpected}."
        )
    # The rotary buffers were built on the meta device. Build them again.
    model.model.rotary_emb = type(model.model.rotary_emb)(text_config)
    return model.to(dtype).eval()


@torch.no_grad()
def hf_teacher_forced_logits(
    model: nn.Module, prompt: list[int], tokens: list[int]
) -> torch.Tensor:
    """Return the FP32 logits that select each of ``tokens``.

    One full-sequence forward over the prompt and the tokens, without a cache.
    Row ``i`` holds the logits after the prompt and ``tokens[:i]``.
    """
    ids = torch.tensor([prompt + tokens[:-1]], dtype=torch.long)
    logits = model(input_ids=ids, use_cache=False).logits[0].float()
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]


# =============================================================================
# Step metadata of Model Runner V2
# =============================================================================


def attention_metadata(
    max_query_len: int,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
) -> dict:
    """Return the metadata of an attention layer, as the forward adapter gives it."""
    return {
        "block_table_tensor": block_table.to(torch.int32),
        "slot_mapping": slot_mapping.to(torch.int64),
        "max_query_len": max_query_len,
        "block_size": block_size,
        "max_blocks_per_seq": block_table.shape[1],
        "decode_token_threshold": 1,
    }


def recurrent_metadata(
    max_query_len: int,
    read_pages: list[int],
    write_pages: list[int],
    cold: list[bool],
) -> dict:
    """Return the metadata of a GDN layer with one state page read and written per row.

    Page 0 is the null page: a row that reads it reads zeros, and a row that
    writes it writes nothing.
    """
    rows = len(read_pages)
    return {
        "block_table_tensor": torch.tensor(read_pages, dtype=torch.int32).view(rows, 1),
        "slot_mapping": torch.zeros(rows, dtype=torch.int64),
        "max_query_len": max_query_len,
        "block_size": 1,
        "max_blocks_per_seq": 1,
        "decode_token_threshold": 1,
        "recurrent_state_read_page_ids": torch.tensor(
            read_pages, dtype=torch.int32
        ).view(rows, 1),
        "recurrent_state_write_page_ids": torch.tensor(
            write_pages, dtype=torch.int32
        ).view(rows, 1),
        "recurrent_state_read_valid": torch.tensor(
            [p > 0 for p in read_pages], dtype=torch.bool
        ),
        "recurrent_state_write_valid_mask": torch.tensor(
            [[p > 0] for p in write_pages], dtype=torch.bool
        ),
        "recurrent_state_cold": torch.tensor(cold, dtype=torch.bool),
        "recurrent_cache_mode": "none",
        "recurrent_num_speculative_blocks": 0,
    }
