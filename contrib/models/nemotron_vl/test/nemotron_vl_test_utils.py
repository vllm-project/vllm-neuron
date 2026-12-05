# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Llama-3.1-Nemotron-Nano-VL contrib tests.

This file sits at the ``test/`` root because ``test/unit`` and
``test/integration`` both import it (``test/conftest.py`` puts this directory
on ``sys.path``). The implementation under ``src/`` is reached through
``_local_src``.

The helpers give:

- The pinned checkpoint (``MODEL_ID`` at ``HF_REVISION``) and its
  ``config.json`` (``PINNED_CONFIG``).
- ``resolve_checkpoint``: ``NEMOTRON_VL_CHECKPOINT`` points at a local copy of
  the checkpoint. Without it, the function downloads the config, tokenizer and
  weight files of the pinned revision from the Hugging Face Hub (about
  17.4 GB). The remote code files are not downloaded.
- ``register_in_process``: registers the config class and the factory of
  ``src/`` in this process, as ``plugin.register()`` does for an installed
  folder.
- ``load_text_reference_model``: the HF reference, a transformers
  ``LlamaForCausalLM`` built from ``llm_config`` and loaded with the
  ``language_model.`` tensors of the checkpoint. It reads ``config.json`` and
  the safetensors files directly and does not use ``src/``.
- ``make_tiny_checkpoint``: a random-weight checkpoint with the layout of the
  real one (``language_model.``, ``vision_model.`` and ``mlp1.`` tensors in one
  ``model.safetensors`` file, a ``config.json`` with remote-code ``auto_map``
  entries).
"""

from __future__ import annotations

import copy
import json
import os

import torch

from _local_src import src_module, src_package

MODEL_ID = "nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1"
HF_REVISION = "437f4e28b989cc2d9a16b6767cc930cdf48797ff"
CHECKPOINT_ENV = "NEMOTRON_VL_CHECKPOINT"
ARCHITECTURE = "Llama_Nemotron_Nano_VL"
MODEL_TYPE = "Llama_Nemotron_Nano_VL"

# The single-node TP of the integration test. 32 query heads and 8 KV heads
# give 4 query heads and 1 KV head on each of the 8 ranks.
TP_SIZE = 8

LANGUAGE_PREFIX = "language_model."
IMAGE_PREFIXES = ("vision_model.", "mlp1.")

# The checkpoint files that the tests read: config.json, the tokenizer files
# and model.safetensors. The remote code (*.py) and the example images are
# not needed.
CHECKPOINT_PATTERNS = ["*.json", "model.safetensors"]

# config.json of MODEL_ID at HF_REVISION. The vision_config is cut to its
# auto_map and a few fields; the text decoder does not read it.
PINNED_CONFIG = {
    "architectures": ["Llama_Nemotron_Nano_VL"],
    "auto_map": {
        "AutoConfig": "configuration.Llama_Nemotron_Nano_VL_Config",
        "AutoModel": "modeling.Llama_Nemotron_Nano_VL",
        "AutoModelForCausalLM": "modeling.Llama_Nemotron_Nano_VL",
    },
    "max_sequence_length": 16384,
    "downsample_ratio": 0.5,
    "force_image_size": 512,
    "patch_size": 16,
    "eos_token_id": [128001, 128008, 128009],
    "model_type": "Llama_Nemotron_Nano_VL",
    "ps_version": "v2",
    "template": "llama_3p1",
    "torch_dtype": "bfloat16",
    "image_tag_type": "internvl",
    "vit_hidden_size": 1280,
    "projector_hidden_size": 4096,
    "llm_config": {
        "architectures": ["LlamaForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 128000,
        "eos_token_id": [128001, 128008, 128009],
        "hidden_act": "silu",
        "hidden_size": 4096,
        "initializer_range": 0.02,
        "intermediate_size": 14336,
        "max_position_embeddings": 131072,
        "mlp_bias": False,
        "model_type": "llama",
        "num_attention_heads": 32,
        "num_hidden_layers": 32,
        "num_key_value_heads": 8,
        "pretraining_tp": 1,
        "rms_norm_eps": 1e-05,
        "rope_scaling": {
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "llama3",
        },
        "rope_theta": 500000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "transformers_version": "4.42.3",
        "use_cache": True,
        "vocab_size": 128512,
    },
    "vision_config": {
        "auto_map": {
            "AutoConfig": "nvidia/C-RADIOv2-H--hf_model.RADIOConfig",
            "AutoModel": "nvidia/C-RADIOv2-H--hf_model.RADIOModel",
        },
        "architectures": ["RADIOModel"],
        "max_resolution": 2048,
        "patch_size": 16,
        "preferred_resolution": [768, 768],
        "torch_dtype": "bfloat16",
        "version": "radio_v2.5-h",
    },
    "attn_implementation": "flash_attention_2",
}

# A tiny Llama decoder for the CPU tests. 8 query heads and 2 KV heads at TP 2
# give 4 query heads and 1 KV head per rank, the per-rank layout of the real
# model at TP 8. The llama3 RoPE scaling uses a short original length, so the
# scaling changes the frequencies at the tested positions.
TINY_TP = 2
TINY_TEXT_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "attention_bias": False,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "hidden_act": "silu",
    "hidden_size": 512,
    "head_dim": 64,
    "intermediate_size": 1024,
    "max_position_embeddings": 512,
    "mlp_bias": False,
    "model_type": "llama",
    "num_attention_heads": 8,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-05,
    "rope_scaling": {
        "factor": 8.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": 64,
        "rope_type": "llama3",
    },
    "rope_theta": 500000.0,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "vocab_size": 512,
}

# Image-path tensors of the tiny checkpoint (names as in the real checkpoint).
TINY_IMAGE_TENSORS = {
    "vision_model.radio_model.model.patch_generator.embedder.weight": (64, 48),
    "mlp1.0.weight": (64,),
    "mlp1.1.weight": (512, 64),
}


def resolve_checkpoint() -> str:
    """Return a local directory with the pinned checkpoint.

    Set ``NEMOTRON_VL_CHECKPOINT`` to use a local copy. Otherwise download the
    pinned revision from the Hugging Face Hub.
    """
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        if not os.path.isfile(os.path.join(local, "config.json")):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={local} has no config.json. Set the variable "
                "to a Llama-3.1-Nemotron-Nano-VL-8B-V1 checkpoint directory."
            )
        return local

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=HF_REVISION, allow_patterns=CHECKPOINT_PATTERNS
    )


def register_in_process():
    """Register the config class and the factory of ``src/`` in this process.

    Pass the class object to ``ModelRegistry``, not vLLM's ``"module:Class"``
    string form: vLLM inspects a string registration by importing it in a
    fresh interpreter, which cannot import a package that ``_local_src``
    loaded by file location.

    Returns:
        The factory class.
    """
    from transformers import AutoConfig
    from vllm import ModelRegistry

    hf_config = src_module("hf_config")
    AutoConfig.register(
        hf_config.MODEL_TYPE, hf_config.LlamaNemotronNanoVLConfig, exist_ok=True
    )
    factory = src_package().LlamaNemotronNanoVLForCausalLM
    ModelRegistry.register_model(ARCHITECTURE, factory)
    return factory


def read_text_config(checkpoint: str):
    """Return a transformers ``LlamaConfig`` built from the raw ``llm_config``.

    The config uses eager attention.
    """
    from transformers import LlamaConfig

    with open(os.path.join(checkpoint, "config.json")) as f:
        llm_config = dict(json.load(f)["llm_config"])
    llm_config.pop("attn_implementation", None)
    llm_config.pop("auto_map", None)
    return LlamaConfig(**llm_config, attn_implementation="eager")


def _safetensor_files(checkpoint: str) -> list[str]:
    files = sorted(
        os.path.join(checkpoint, name)
        for name in os.listdir(checkpoint)
        if name.endswith(".safetensors")
    )
    if not files:
        raise FileNotFoundError(f"No safetensors file in {checkpoint}.")
    return files


def checkpoint_tensor_names(checkpoint: str) -> list[str]:
    """Return the tensor names of all safetensors files of the checkpoint."""
    from safetensors import safe_open

    names: list[str] = []
    for path in _safetensor_files(checkpoint):
        with safe_open(path, framework="pt", device="cpu") as f:
            names.extend(f.keys())
    return names


def load_language_tensors(checkpoint: str) -> dict[str, torch.Tensor]:
    """Load the ``language_model.`` tensors, with the prefix removed."""
    from safetensors import safe_open

    tensors: dict[str, torch.Tensor] = {}
    for path in _safetensor_files(checkpoint):
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith(LANGUAGE_PREFIX):
                    tensors[key[len(LANGUAGE_PREFIX) :]] = f.get_tensor(key)
    return tensors


def load_text_reference_model(checkpoint: str, dtype, config=None):
    """Return the HF ``LlamaForCausalLM`` of the text decoder in ``dtype``.

    The function has the ``model_loader`` signature of
    ``get_cached_reference_goldens``. It loads every ``language_model.`` tensor
    with ``strict=True`` and no image-path tensor.

    Args:
        checkpoint: The checkpoint directory.
        dtype: The dtype of the reference (a ``torch.dtype`` or its name).
        config: A transformers ``LlamaConfig`` of the text decoder. None reads
            it from ``config.json``.
    """
    from transformers import LlamaForCausalLM
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    cfg = copy.deepcopy(config if config is not None else read_text_config(checkpoint))
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = LlamaForCausalLM(cfg)
    state = load_language_tensors(checkpoint)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    # The rotary buffers are not in the checkpoint. Build them on the CPU.
    model.model.rotary_emb = LlamaRotaryEmbedding(cfg)
    model = model.to(dtype).eval()
    on_meta = [n for n, t in model.state_dict().items() if t.is_meta]
    on_meta += [n for n, b in model.named_buffers() if b.is_meta]
    if on_meta:
        raise RuntimeError(f"Reference model has tensors on meta: {on_meta[:8]}")
    return model


def tiny_config_dict() -> dict:
    """``config.json`` of the tiny checkpoint: the pinned layout, tiny decoder."""
    config = copy.deepcopy(PINNED_CONFIG)
    config["llm_config"] = copy.deepcopy(TINY_TEXT_CONFIG)
    config["max_sequence_length"] = TINY_TEXT_CONFIG["max_position_embeddings"]
    config["eos_token_id"] = TINY_TEXT_CONFIG["eos_token_id"]
    return config


def make_tiny_checkpoint(path: str, seed: int = 0) -> str:
    """Write a random-weight tiny checkpoint with the layout of the real one.

    The norm weights get random values, so a norm that the loader drops
    changes the logits.

    Returns:
        ``path``.
    """
    from safetensors.torch import save_file
    from transformers import LlamaConfig, LlamaForCausalLM

    os.makedirs(path, exist_ok=True)
    torch.manual_seed(seed)
    text = LlamaConfig(**TINY_TEXT_CONFIG)
    model = LlamaForCausalLM(text)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
    tensors = {
        LANGUAGE_PREFIX + name: t.detach().to(torch.bfloat16).contiguous()
        for name, t in model.state_dict().items()
    }
    for name, shape in TINY_IMAGE_TENSORS.items():
        tensors[name] = torch.randn(shape).to(torch.bfloat16)
    save_file(tensors, os.path.join(path, "model.safetensors"))
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(tiny_config_dict(), f, indent=2)
    return path


def write_pinned_config(path: str) -> str:
    """Write ``PINNED_CONFIG`` as ``config.json`` into ``path`` (no weights)."""
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(PINNED_CONFIG, f, indent=2)
    return path


# =============================================================================
# MPExecutor model loads (top-level, so that functools.partial can pickle them)
# =============================================================================


class LoadProbe(torch.nn.Module):
    """Give the parent process selected tensors of one loaded rank."""

    def __init__(self, model: torch.nn.Module, coverage: torch.Tensor):
        super().__init__()
        self.model = model
        self.coverage = coverage

    @torch.no_grad()
    def forward(self, op: str):
        if op == "coverage":
            return self.coverage
        if op == "weights":
            layers = self.model.model.layers
            first, last = layers[0], layers[len(layers) - 1]
            return (
                first.self_attn.qkv_proj_weight,
                last.self_attn.qkv_proj_weight,
                first.self_attn.o_proj_weight,
                first.mlp.gate_proj_weight,
                first.mlp.up_proj_weight,
                first.mlp.down_proj_weight,
                first.input_layernorm.weight,
                last.post_attention_layernorm.weight,
                self.model.model.norm.weight,
                self.model.model.embed_tokens.weight,
                self.model.lm_head.weight,
            )
        raise ValueError(f"Unknown probe op {op!r}.")


def tiny_model_load(checkpoint_path: str) -> torch.nn.Module:
    """Build the model of ``checkpoint_path`` on one rank and load its shard.

    The coverage tensor holds ``[num_params, num_meta_or_empty,
    num_nonfinite, num_unreferenced_language_keys, num_referenced_image_keys,
    num_keys_without_prefix]``.
    """
    from transformers import AutoConfig

    from vllm_neuron.model.neuron_config import NeuronConfig

    register_in_process()
    impl_cls = src_module("model").NemotronVLForCausalLM
    hf_config = AutoConfig.from_pretrained(checkpoint_path)
    model = src_package().LlamaNemotronNanoVLForCausalLM.from_configs(
        hf_config, NeuronConfig()
    )
    assert type(model) is impl_cls
    model.load_weights(checkpoint_path, torch.device("cpu"), None)

    mappings = model.checkpoint_mappings()
    referenced = set()
    num_params = num_meta = num_nonfinite = 0
    for name, param in model.named_parameters():
        num_params += 1
        keys = mappings[name]
        referenced.update(keys if isinstance(keys, list) else [keys])
        if param.is_meta or param.numel() == 0:
            num_meta += 1
        elif not torch.isfinite(param.float()).all():
            num_nonfinite += 1
    names = set(checkpoint_tensor_names(checkpoint_path))
    language = {n for n in names if n.startswith(LANGUAGE_PREFIX)}
    image = {n for n in names if n.startswith(IMAGE_PREFIXES)}
    coverage = torch.tensor(
        [
            num_params,
            num_meta,
            num_nonfinite,
            len(language - referenced),
            len(image & referenced),
            len([k for k in referenced if not k.startswith(LANGUAGE_PREFIX)]),
        ]
    )
    return LoadProbe(model, coverage)
