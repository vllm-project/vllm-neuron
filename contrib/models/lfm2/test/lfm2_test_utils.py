# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the LFM2 (LFM2-1.2B) contrib tests.

- The pinned ``config.json`` of ``LiquidAI/LFM2-1.2B``, so that the config and
  mapping tests need no download.
- A random-weight tiny checkpoint that keeps the LFM2-specific paths: the
  hybrid layer stack (short-conv layers and attention layers, with a conv
  layer first), the gated short convolution with ``conv_L_cache`` 3, the
  per-head QK-norm, head_dim 64, the adjusted MLP width and tied embeddings.
  Its 4 KV heads give 2 KV heads on each rank at TP 2, so decode runs the
  path with more than one KV head on a rank, as LFM2-1.2B does at TP 2 (4 KV
  heads on each rank).
- The paged-cache metadata of one layer, in the format of the model runner.

Every function that a worker calls is a top-level function, and each test
gives it to ``MPExecutor`` through ``functools.partial``, so that the worker
pool can pickle it.
"""

import json
import os
from pathlib import Path

import torch

MODEL_ID = "LiquidAI/LFM2-1.2B"
HF_REVISION = "40f3da0d0164913923aee9462c23077868b816a3"
CHECKPOINT_ENV = "LFM2_1_2B_CHECKPOINT"
ARCHITECTURE = "Lfm2ForCausalLM"

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": ["Lfm2ForCausalLM"],
    "block_auto_adjust_ff_dim": True,
    "block_dim": 2048,
    "block_ff_dim": 12288,
    "block_ffn_dim_multiplier": 1.0,
    "block_mlp_init_scale": 1.0,
    "block_multiple_of": 256,
    "block_norm_eps": 1e-05,
    "block_out_init_scale": 1.0,
    "block_use_swiglu": True,
    "block_use_xavier_init": True,
    "bos_token_id": 1,
    "conv_L_cache": 3,
    "conv_bias": False,
    "conv_dim": 2048,
    "conv_dim_out": 2048,
    "conv_use_xavier_init": True,
    "eos_token_id": 7,
    "full_attn_idxs": [2, 5, 8, 10, 12, 14],
    "hidden_size": 2048,
    "initializer_range": 0.02,
    "max_position_embeddings": 128000,
    "model_type": "lfm2",
    "norm_eps": 1e-05,
    "num_attention_heads": 32,
    "num_heads": 32,
    "num_hidden_layers": 16,
    "num_key_value_heads": 8,
    "pad_token_id": 0,
    "rope_theta": 1000000.0,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.54.0.dev0",
    "use_cache": True,
    "use_pos_enc": True,
    "vocab_size": 65536,
}

# Geometry that the model code derives from PINNED_CONFIG.
PINNED_LAYER_TYPES = [
    "full_attention" if i in PINNED_CONFIG["full_attn_idxs"] else "conv"
    for i in range(PINNED_CONFIG["num_hidden_layers"])
]
PINNED_MLP_WIDTH = 8192  # int(2 * 12288 / 3), rounded up to a multiple of 256

# The tensor-parallel degree of the integration test. LFM2-1.2B has 32 Q heads
# and 8 KV heads: TP 2 gives 16 Q heads and 4 KV heads on each rank, 1024 conv
# channels, 4096 MLP columns and 32768 LM head rows.
DEVICE_TP = 2

# The tiny checkpoint. 512 hidden channels give 256 conv channels on each rank
# at TP 2, two partition tiles of the short-conv kernel. 8 Q heads and 4 KV
# heads with head_dim 64 give 4 Q heads and 2 KV heads on each rank, so the
# QKV width of a rank (512) is a multiple of 128, as the decode kernel needs.
# block_ff_dim 1536 gives an MLP width of 1024 (int(2 * 1536 / 3)), the same
# adjustment as LFM2-1.2B. Layers 0 and 2 are conv layers, layers 1 and 3 are
# attention layers.
TINY_OVERRIDES = {
    "hidden_size": 512,
    "block_ff_dim": 1536,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "full_attn_idxs": [1, 3],
    "vocab_size": 512,
}
TINY_TP = 2
TINY_MLP_WIDTH = 1024

# Keys of PINNED_CONFIG that the HF config class does not read.
_UNUSED_KEYS = (
    "architectures",
    "model_type",
    "transformers_version",
    "block_dim",
    "conv_dim",
    "conv_dim_out",
    "num_heads",
    "block_norm_eps",
    "block_mlp_init_scale",
    "block_out_init_scale",
    "block_use_swiglu",
    "block_use_xavier_init",
    "conv_use_xavier_init",
    "use_pos_enc",
)

# Paged cache geometry of the component tests. The decode attention mask needs
# num_blocks * BLOCK_SIZE to be a multiple of 128.
BLOCK_SIZE = 32
COLLECT_TIMEOUT_S = 3600.0

# Worker environment of the two kernel paths in CPU mode. The NKI simulator
# needs a platform target.
NKI_SIMULATOR_ENV = {"NKI_SIMULATOR": "1", "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2"}
TORCH_FALLBACK_ENV = {"NKI_SIMULATOR": "0"}


# =============================================================================
# Checkpoints
# =============================================================================


def resolve_checkpoint() -> str:
    """Return the local directory of the pinned LFM2-1.2B checkpoint.

    ``LFM2_1_2B_CHECKPOINT`` points at a checkpoint that is already on disk.
    Without it, download the pinned revision from the HuggingFace hub (about
    2.3 GB).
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
        allow_patterns=["*.json", "*.safetensors", "*.jinja"],
    )


def write_pinned_config(directory: str) -> str:
    """Write ``PINNED_CONFIG`` as ``config.json`` into ``directory``."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(PINNED_CONFIG, f, indent=2)
    return directory


def load_hf_config(checkpoint: str):
    """Load the HF config with the eager attention implementation."""
    from transformers import AutoConfig

    hf_config = AutoConfig.from_pretrained(checkpoint)
    hf_config._attn_implementation = "eager"
    return hf_config


def tiny_hf_config(**overrides):
    """Return the HF ``Lfm2Config`` of the tiny checkpoint."""
    from transformers import Lfm2Config as HFLfm2Config

    values = {k: v for k, v in PINNED_CONFIG.items() if k not in _UNUSED_KEYS}
    values.update(TINY_OVERRIDES)
    values.update(overrides)
    config = HFLfm2Config(**values)
    config.architectures = [ARCHITECTURE]
    return config


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny LFM2 checkpoint in BF16 into ``directory``.

    The RMSNorm weights are random around 1, so that a missing or a wrong norm
    weight shows up in the outputs. The other weights have a larger scale than
    the HF init, which gives logits with clear margins.
    """
    from transformers import Lfm2ForCausalLM as HFLfm2ForCausalLM

    torch.manual_seed(seed)
    model = HFLfm2ForCausalLM(tiny_hf_config(**overrides))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif name.endswith("conv.conv.weight"):
                param.normal_(0.0, 0.5)
            else:
                param.normal_(0.0, 0.05)
    model.to(torch.bfloat16).save_pretrained(directory)
    return directory


def checkpoint_weight_map(checkpoint: str) -> dict[str, str]:
    """Return ``{tensor name: safetensors file}`` for a checkpoint directory."""
    from safetensors import safe_open

    index = os.path.join(checkpoint, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as f:
            return json.load(f)["weight_map"]
    out = {}
    for path in sorted(Path(checkpoint).glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for name in f.keys():
                out[name] = path.name
    return out


def read_checkpoint_tensors(checkpoint: str, names: list[str]) -> dict:
    """Read the named tensors from the checkpoint without the ``src/`` loaders."""
    from safetensors import safe_open

    weight_map = checkpoint_weight_map(checkpoint)
    out = {}
    for file_name in sorted({weight_map[n] for n in names}):
        with safe_open(
            os.path.join(checkpoint, file_name), framework="pt", device="cpu"
        ) as f:
            for name in names:
                if weight_map[name] == file_name:
                    out[name] = f.get_tensor(name)
    return out


# =============================================================================
# Paged-cache metadata
# =============================================================================


def layer_metadata(
    max_query_len: int,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    cached_seq_len: torch.Tensor | None = None,
    kv_segment_size: int | None = None,
) -> dict:
    """Build the metadata of one layer, in the same format as the model runner."""
    return {
        "max_query_len": max_query_len,
        "decode_token_threshold": 1,
        "slot_mapping": slot_mapping,
        "block_size": BLOCK_SIZE,
        "block_table_tensor": block_table,
        "max_blocks_per_seq": block_table.shape[1],
        "cached_seq_len": cached_seq_len,
        "kv_segment_size": kv_segment_size,
    }


def sample_hidden(sample_idx: int, num_tokens: int, hidden_size: int) -> torch.Tensor:
    """Return a seeded BF16 input of shape [num_tokens, hidden_size]."""
    torch.manual_seed(1000 + sample_idx)
    return torch.randn(num_tokens, hidden_size, dtype=torch.float32).to(torch.bfloat16)
