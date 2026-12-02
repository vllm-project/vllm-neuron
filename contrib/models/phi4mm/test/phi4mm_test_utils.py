# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Phi-4-multimodal text decoder tests.

This module holds:
  - The pinned checkpoint, its resolution, and readers for its files.
  - The HuggingFace reference of the text path: the ``Phi3ForCausalLM`` that
    transformers ships, built from the text fields of ``config.json`` and
    loaded with the base weights of the checkpoint (see
    ``load_reference_model``).
  - A random-weight tiny checkpoint in the layout of the real one, for the
    CPU tests.
"""

import json
import math
import os

import torch

MODEL_ID = "microsoft/Phi-4-multimodal-instruct"
HF_REVISION = "93f923e1a7727d1c4f446756212d9d3e8fcc5d81"
CHECKPOINT_ENV = "PHI4MM_CHECKPOINT_PATH"
ARCHITECTURE = "Phi4MMForCausalLM"

# Keys the golden cache on the reference and on the pinned revision.
GOLDEN_VARIANT = f"transformers-phi3-base-weights-rev-{HF_REVISION[:12]}"

# The tensor-parallel degree of the integration test. 24 Q heads and 8 KV
# heads: TP 8 gives 3 Q heads and 1 KV head on each rank.
DEVICE_TP = 8

# The text-decoder fields of config.json at HF_REVISION, verbatim. The file
# also holds the sections of the image and audio encoders and of the LoRA
# adapters (audio_processor, embd_layer, vision_lora, speech_lora), which the
# text decoder does not read.
PINNED_TEXT_CONFIG = {
    "architectures": ["Phi4MMForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 199999,
    "embd_pdrop": 0.0,
    "eos_token_id": 199999,
    "hidden_act": "silu",
    "hidden_size": 3072,
    "initializer_range": 0.02,
    "intermediate_size": 8192,
    "lm_head_bias": False,
    "max_position_embeddings": 131072,
    "mlp_bias": False,
    "model_type": "phi4mm",
    "num_attention_heads": 24,
    "num_hidden_layers": 32,
    "num_key_value_heads": 8,
    "original_max_position_embeddings": 4096,
    "pad_token_id": 199999,
    "partial_rotary_factor": 0.75,
    "resid_pdrop": 0.0,
    "rms_norm_eps": 1e-05,
    "rope_scaling": {
        "long_factor": [
            1,
            1.118320672,
            1.250641126,
            1.398617824,
            1.564103225,
            1.74916897,
            1.956131817,
            2.187582649,
            2.446418898,
            2.735880826,
            3.059592084,
            3.421605075,
            3.826451687,
            4.279200023,
            4.785517845,
            5.351743533,
            5.984965424,
            6.693110555,
            7.485043894,
            8.370679318,
            9.36110372,
            10.4687158,
            11.70738129,
            13.09260651,
            14.64173252,
            16.37415215,
            18.31155283,
            20.47818807,
            22.90118105,
            25.61086418,
            28.64115884,
            32.03,
            32.1,
            32.13,
            32.23,
            32.6,
            32.61,
            32.64,
            32.66,
            32.7,
            32.71,
            32.93,
            32.97,
            33.28,
            33.49,
            33.5,
            44.16,
            47.77,
        ],
        "short_factor": [1.0] * 48,
        "type": "longrope",
    },
    "rope_theta": 10000.0,
    "sliding_window": 262144,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "use_cache": True,
    "vocab_size": 200064,
}

# Parameters of one decoder layer: fused QKV, O, gate, up, down, two norms.
PARAMS_PER_LAYER = 7
# Base tensors of one decoder layer in the checkpoint: fused QKV, O, fused
# gate/up, down, two norms.
BASE_TENSORS_PER_LAYER = 6

# Checkpoint keys that the text decoder does not read: the LoRA adapters of
# the vision and speech modes, and the image and audio encoders.
UNMAPPED_KEY_MARKERS = ("lora_A", "lora_B", "embed_tokens_extend")

# The base weight of a LoRA-wrapped projection, ``<name>.base_layer.weight``
# in the checkpoint, is ``<name>.weight`` in transformers ``Phi3ForCausalLM``.
BASE_LAYER_KEY_MAPPING = {r"^(.*)\.base_layer\.weight$": r"\1.weight"}

# Files of the checkpoint repository that the tests read: the config, the
# tokenizer, the weight files, and the configuration code that vLLM loads
# with trust_remote_code. The LoRA adapter weights and the examples are not
# needed.
CHECKPOINT_PATTERNS = [
    "*.json",
    "model-*.safetensors",
    "merges.txt",
    "configuration_phi4mm.py",
]


# =============================================================================
# Checkpoint access
# =============================================================================


def resolve_checkpoint() -> str:
    """Return the local directory of the pinned checkpoint.

    ``PHI4MM_CHECKPOINT_PATH`` points at a copy that is already on disk.
    Without it, download the weight files and the configuration files of the
    pinned revision from the HuggingFace hub (about 11 GB).
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        if not os.path.isfile(os.path.join(path, "config.json")):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={path!r} has no config.json. Set "
                f"{CHECKPOINT_ENV} to the snapshot directory of {MODEL_ID}."
            )
        return path

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=HF_REVISION, allow_patterns=CHECKPOINT_PATTERNS
    )


def resolve_index_file() -> str:
    """Return ``model.safetensors.index.json`` of the pinned checkpoint.

    Read it from ``PHI4MM_CHECKPOINT_PATH`` when that is set, else download
    the one file (about 200 KB) of the pinned revision.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return os.path.join(path, "model.safetensors.index.json")

    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        MODEL_ID, "model.safetensors.index.json", revision=HF_REVISION
    )


def read_config(checkpoint: str) -> dict:
    """Return ``config.json`` of a checkpoint directory as a dict."""
    with open(os.path.join(checkpoint, "config.json")) as f:
        return json.load(f)


def load_tokenizer(checkpoint: str):
    """Load the tokenizer of the checkpoint without remote code.

    ``tokenizer_config.json`` names ``GPT2TokenizerFast`` and the repository
    ships ``tokenizer.json``, so the fast tokenizer loads directly.
    ``AutoTokenizer`` would first load ``config.json`` through the remote
    configuration code of the repository.
    """
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


# =============================================================================
# HuggingFace reference
# =============================================================================

# The config.json fields that the transformers Phi3 config takes.
_REFERENCE_CONFIG_KEYS = (
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "hidden_act",
    "max_position_embeddings",
    "original_max_position_embeddings",
    "rms_norm_eps",
    "rope_theta",
    "rope_scaling",
    "partial_rotary_factor",
    "tie_word_embeddings",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "sliding_window",
)


def reference_config(config_dict: dict):
    """Return the transformers ``Phi3Config`` of the text decoder.

    The text path of the HF ``Phi4MMForCausalLM`` (remote code, text input)
    is the Phi-3 decoder: fused QKV and gate/up projections, RMSNorm with an
    fp32 variance, partial rotary embedding with LongRoPE (long factors when
    the sequence is longer than ``original_max_position_embeddings``, and the
    attention factor ``sqrt(1 + ln(s) / ln(original))``), and an LM head tied
    to the embedding.
    """
    from transformers import Phi3Config

    return Phi3Config(
        **{k: config_dict[k] for k in _REFERENCE_CONFIG_KEYS if k in config_dict}
    )


def load_reference_model(model_checkpoint: str, dtype: torch.dtype, config=None):
    """Load the HuggingFace reference of the text decoder.

    The signature is the ``model_loader`` argument of
    ``get_cached_reference_goldens``. The remote modeling code of the
    checkpoint builds its LoRA adapters with ``peft``, which the vLLM Neuron
    0.32.0.1.3.0 image does not install, so the reference is the
    ``Phi3ForCausalLM`` that transformers ships, with the config from
    ``reference_config`` and the base weights of the checkpoint
    (``BASE_LAYER_KEY_MAPPING``). The LoRA adapter weights and the encoder
    weights are not loaded. The HF model also runs text input with the base
    weights only: its text mode unsets the LoRA adapter.

    ``config`` is not used: the reference reads ``config.json`` itself.
    """
    from transformers import Phi3ForCausalLM

    model = Phi3ForCausalLM.from_pretrained(
        model_checkpoint,
        config=reference_config(read_config(model_checkpoint)),
        dtype=dtype,
        attn_implementation="eager",
        key_mapping=BASE_LAYER_KEY_MAPPING,
    )
    model.eval()
    return model


# =============================================================================
# Tiny checkpoint in the layout of the real one
# =============================================================================

# The tiny checkpoint keeps head_dim 128, the partial rotary factor 0.75 (96
# rotary dims), LongRoPE with an attention factor, the tied LM head, and at
# TP 2 one KV head and two Q heads on each rank. original_max_position_embeddings
# is 64, so that a 128-token engine can use the long factors. The vocab (512)
# is a multiple of both TP sizes, as 200064 is.
TINY_OVERRIDES = {
    "hidden_size": 512,
    "intermediate_size": 1024,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 512,
    "max_position_embeddings": 4096,
    "original_max_position_embeddings": 64,
    "bos_token_id": 510,
    "eos_token_id": 511,
    "pad_token_id": 511,
}
TINY_TP = 2
# The rank of the LoRA adapter tensors in the tiny checkpoint.
TINY_LORA_RANK = 8


def tiny_rope_scaling() -> dict:
    """Return LongRoPE factors for the tiny checkpoint (48 per set).

    Both sets differ from 1, so that a wrong set or a missing factor changes
    the rotary tables.
    """
    short = [1.0 + 0.02 * i for i in range(48)]
    long = [1.0 + math.exp(0.08 * i) for i in range(48)]
    return {"type": "longrope", "short_factor": short, "long_factor": long}


def tiny_config_dict(**overrides) -> dict:
    """Return the ``config.json`` dict of the tiny checkpoint.

    ``model_type`` is ``phi3``, so that transformers and vLLM read the config
    without the remote configuration code of the real checkpoint. The
    ``architectures`` field names the Phi-4-multimodal architecture, which
    selects the factory of ``src/``.
    """
    values = {
        k: v
        for k, v in PINNED_TEXT_CONFIG.items()
        if k not in ("model_type", "rope_scaling")
    }
    values.update(TINY_OVERRIDES)
    values["rope_scaling"] = tiny_rope_scaling()
    values["model_type"] = "phi3"
    values.update(overrides)
    return values


def _lora_tensors(prefix: str, in_features: int, out_features: int) -> dict:
    """Return random vision and speech LoRA tensors of one projection.

    Both A and B are nonzero, so a loader that read them would change the
    outputs.
    """
    out = {}
    for mode in ("vision", "speech"):
        out[f"{prefix}.lora_A.{mode}.weight"] = 0.05 * torch.randn(
            TINY_LORA_RANK, in_features
        )
        out[f"{prefix}.lora_B.{mode}.weight"] = 0.05 * torch.randn(
            out_features, TINY_LORA_RANK
        )
    return out


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny checkpoint in the Phi-4-multimodal layout.

    The tensors use the key names of the real checkpoint: the base weight of
    each projection under ``base_layer``, the vision and speech LoRA tensors,
    and one tensor under ``model.embed_tokens_extend``. The RMSNorm weights
    are random around 1, so that a missing or a wrong norm weight shows up in
    the outputs. The other weights have a larger scale than the HF init, which
    gives logits with clear margins.
    """
    from safetensors.torch import save_file

    config = tiny_config_dict(**overrides)
    hidden = config["hidden_size"]
    inter = config["intermediate_size"]
    n_heads = config["num_attention_heads"]
    n_kv = config["num_key_value_heads"]
    head_dim = hidden // n_heads
    qkv_out = (n_heads + 2 * n_kv) * head_dim

    torch.manual_seed(seed)
    tensors = {
        "model.embed_tokens.weight": 0.05 * torch.randn(config["vocab_size"], hidden),
        "model.norm.weight": 1.0 + 0.1 * torch.randn(hidden),
        "model.embed_tokens_extend.image_embed.glb_GN": torch.randn(1, 1, 64),
    }
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}"
        shapes = {
            f"{p}.self_attn.qkv_proj": (qkv_out, hidden),
            f"{p}.self_attn.o_proj": (hidden, n_heads * head_dim),
            f"{p}.mlp.gate_up_proj": (2 * inter, hidden),
            f"{p}.mlp.down_proj": (hidden, inter),
        }
        for name, (out_features, in_features) in shapes.items():
            tensors[f"{name}.base_layer.weight"] = 0.05 * torch.randn(
                out_features, in_features
            )
            tensors.update(_lora_tensors(name, in_features, out_features))
        tensors[f"{p}.input_layernorm.weight"] = 1.0 + 0.1 * torch.randn(hidden)
        tensors[f"{p}.post_attention_layernorm.weight"] = 1.0 + 0.1 * torch.randn(
            hidden
        )

    os.makedirs(directory, exist_ok=True)
    save_file(
        {k: v.to(torch.bfloat16).contiguous() for k, v in tensors.items()},
        os.path.join(directory, "model.safetensors"),
        metadata={"format": "pt"},
    )
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return directory


def checkpoint_tensors(checkpoint: str) -> dict[str, torch.Tensor]:
    """Read every tensor of a single-file checkpoint (the tiny checkpoint)."""
    from safetensors.torch import load_file

    return load_file(os.path.join(checkpoint, "model.safetensors"))
