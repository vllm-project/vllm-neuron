# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Solar Pro (SolarForCausalLM) tests.

This file holds the checkpoint helpers, the HuggingFace reference and the
random-weight tiny checkpoint that the tests in this folder share. It sits at
the ``test/`` root because ``test/unit`` and ``test/integration`` both import
it (``test/conftest.py`` puts this directory on ``sys.path``). The
implementation under ``src/`` is reached through ``_local_src``.

Checkpoint resolution
---------------------
``SOLAR_CHECKPOINT_PATH`` points at a local copy of the pinned revision.
Without it, the integration test downloads the pinned revision (about 44 GB),
and the CPU tests download only the metadata of the pinned revision
(``config.json``, the weight index, the tokenizer and the remote config and
modeling code, about 3 MB).

HuggingFace reference
---------------------
The checkpoint ships remote config and modeling code (``auto_map``). The
remote config code runs with transformers 5.17 (the version in the vLLM
Neuron 0.32.0.1.3.0 image). The remote modeling code does not run as it is:
it imports ``SlidingWindowCache`` from ``transformers.cache_utils``, which
transformers 5 no longer has, and it reads ``config.rope_scaling["type"]``,
while transformers 5 gives ``rope_scaling`` the default RoPE parameters in
place of None. The reference model is therefore the
transformers ``LlamaForCausalLM`` on the same weights, with the Solar block
skip connections added by forward pre-hooks on the decoder layers
(:func:`solar_reference_loader`). Solar has the Llama equations and the
Llama weight names apart from the block skip connections, and the sliding
window (2047) masks no key at the model lengths that the factory accepts.
The unit test ``test_reference_matches_remote_code`` checks this on CPU: it
runs the remote modeling code with stand-ins for those two transformers 4
behaviours (:func:`remote_model`) and compares its logits with the reference
for the same random weights.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import shutil
from pathlib import Path
from typing import Any

import torch
from torch import nn

from _local_src import src_module

MODEL_ID = "upstage/solar-pro-preview-instruct"
# The revision that the tests and the serve example in README.md pin.
HF_REVISION = "dd4bcf7006df9b1ce3f87711e702e4063832aae3"
ARCHITECTURE = "SolarForCausalLM"
CHECKPOINT_ENV = "SOLAR_CHECKPOINT_PATH"

# The goldens come from the transformers Llama model with the block skip
# connection hooks, not from the remote modeling code. The variant ties the
# cached goldens to that reference and to the pinned checkpoint revision.
REFERENCE_IMPL = "transformers_llama_with_solar_bskcn_hooks"
GOLDEN_VARIANT = f"{REFERENCE_IMPL}_rev_{HF_REVISION[:12]}"

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": ["SolarForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "auto_map": {
        "AutoConfig": "configuration_solar.SolarConfig",
        "AutoModelForCausalLM": "modeling_solar.SolarForCausalLM",
    },
    "bos_token_id": 1,
    "bskcn_1": [12, 20, 32, 44],
    "bskcn_2": [20, 32],
    "bskcn_3": [16, 24, 36, 48],
    "bskcn_4": [28, 40],
    "bskcn_tv": [0.9, 0.8],
    "eos_token_id": 32007,
    "hidden_act": "silu",
    "hidden_size": 5120,
    "initializer_range": 0.02,
    "intermediate_size": 17920,
    "max_position_embeddings": 4096,
    "mlp_bias": False,
    "model_type": "solar",
    "num_attention_heads": 40,
    "num_hidden_layers": 64,
    "num_key_value_heads": 10,
    "pretraining_tp": 1,
    "rms_norm_eps": 1e-05,
    "rope_scaling": None,
    "rope_theta": 10000.0,
    "sliding_window": 2047,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.44.2",
    "use_cache": True,
    "vocab_size": 32128,
}

# 9 parameter tensors in each layer (q, k, v, o, gate, up, down, 2 RMSNorms)
# and 3 outside the layers (embedding, final RMSNorm, lm_head).
PARAMS_PER_LAYER = 9
TOP_LEVEL_PARAMS = 3
# total_size of model.safetensors.index.json at HF_REVISION.
CHECKPOINT_TOTAL_SIZE = 44280064000

# The tensor-parallel degree of the integration test. 40 query heads and 10
# KV heads, padded with zero KV groups to 64 query heads and 16 KV heads, give
# each rank 8 query heads and 2 KV heads.
DEVICE_TP = 8

# The config, the weight index, the tokenizer and the remote code.
_METADATA_PATTERNS = ["*.json", "*.py", "tokenizer*"]

# The tiny checkpoint keeps head_dim 128 (hidden_size / num_attention_heads),
# the GQA group size 4, the default RoPE with rope_theta 1e4, the untied LM
# head and block skip connections that store, re-store and blend, as the
# checkpoint does: layer 2 stores both states, as layer 20 does in the
# checkpoint, and layers 3 and 4 blend them. 12 query heads and 3 KV heads at
# TP 2 pad to 16 query heads and 4 KV heads: each rank holds 8 query heads and
# 2 KV heads, the per-rank heads of solar-pro-preview-instruct at TP 8. Rank 1
# holds one real and one zero KV group.
TINY_OVERRIDES = {
    "hidden_size": 1536,
    "intermediate_size": 512,
    "num_hidden_layers": 5,
    "num_attention_heads": 12,
    "num_key_value_heads": 3,
    "vocab_size": 512,
    "bskcn_1": [0, 2],
    "bskcn_2": [2],
    "bskcn_3": [1, 3],
    "bskcn_4": [4],
}
TINY_E2E_TP = 2


# =============================================================================
# Checkpoints
# =============================================================================


def _checked(path: str) -> str:
    if not (Path(path) / "config.json").is_file():
        raise FileNotFoundError(
            f"{CHECKPOINT_ENV}={path!r} has no config.json. Set {CHECKPOINT_ENV} "
            f"to a local copy of {MODEL_ID} at revision {HF_REVISION}."
        )
    return path


def metadata_path() -> str:
    """Return a directory with the checkpoint metadata of the pinned revision.

    The directory holds ``config.json``, ``model.safetensors.index.json``, the
    tokenizer files and the remote code, and possibly the weights. Without
    ``SOLAR_CHECKPOINT_PATH``, download those files (about 3 MB) from the
    HuggingFace hub.
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return _checked(path)

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=HF_REVISION, allow_patterns=_METADATA_PATTERNS
    )


def resolve_checkpoint() -> str:
    """Return a local checkpoint directory with the weights, downloading if needed.

    The integration test uses this: ``SOLAR_CHECKPOINT_PATH`` if set,
    otherwise the pinned revision from the HuggingFace hub (about 44 GB).
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return _checked(path)

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=_METADATA_PATTERNS + ["*.safetensors"],
    )


def read_raw_config(checkpoint: str) -> dict:
    """Read ``config.json`` of a checkpoint as a dictionary."""
    with open(Path(checkpoint) / "config.json") as f:
        return json.load(f)


def read_weight_index(checkpoint: str) -> dict:
    """Read ``model.safetensors.index.json`` of a sharded checkpoint."""
    with open(Path(checkpoint) / "model.safetensors.index.json") as f:
        return json.load(f)


def load_remote_config(checkpoint: str):
    """Load the HF config with the checkpoint's remote config code."""
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)


def load_tokenizer(checkpoint: str):
    """Load the checkpoint tokenizer."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def src_config(checkpoint: str):
    """Return the ``SolarConfig`` of ``src/config.py`` for a checkpoint."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    config_cls = src_module("config").SolarConfig
    return config_cls.from_configs(
        str(Path(checkpoint) / "config.json"), NeuronConfig()
    )


# =============================================================================
# HuggingFace reference
# =============================================================================

# Keys of config.json that select the remote code, that the transformers
# Llama config names differently, or that only Solar has.
_NOT_LLAMA_KEYS = (
    "auto_map",
    "model_type",
    "architectures",
    "transformers_version",
    "rope_theta",
    "rope_scaling",
    "torch_dtype",
    "sliding_window",
    "bskcn_1",
    "bskcn_2",
    "bskcn_3",
    "bskcn_4",
    "bskcn_tv",
)


def llama_reference_config(config_dict: dict):
    """Return the transformers ``LlamaConfig`` for a Solar config dictionary.

    The head dimension is ``hidden_size // num_attention_heads``, and RoPE is
    the default type with ``rope_theta``. The block skip connections are not
    part of the Llama config: :func:`solar_reference_loader` adds them as
    forward pre-hooks.

    Args:
        config_dict: The content of a Solar ``config.json``.

    Returns:
        A ``transformers.LlamaConfig`` with ``architectures`` set to
        ``["LlamaForCausalLM"]``.

    Raises:
        ValueError: The config has RoPE scaling or projection biases, which
            this reference does not describe.
    """
    from transformers import LlamaConfig

    for key in ("rope_scaling", "attention_bias", "mlp_bias"):
        if config_dict.get(key):
            raise ValueError(
                f"The Llama reference does not describe a Solar config with "
                f"{key}={config_dict[key]!r}."
            )
    raw = {k: v for k, v in config_dict.items() if k not in _NOT_LLAMA_KEYS}
    config = LlamaConfig(
        **raw,
        head_dim=config_dict["hidden_size"] // config_dict["num_attention_heads"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": float(config_dict["rope_theta"]),
        },
        dtype=getattr(torch, config_dict.get("torch_dtype") or "bfloat16"),
    )
    config.architectures = ["LlamaForCausalLM"]
    return config


def load_llama_reference_config(checkpoint: str):
    """Return the transformers ``LlamaConfig`` of a checkpoint directory."""
    return llama_reference_config(read_raw_config(checkpoint))


def bskcn_pre_hook(layer_idx: int, state: dict, config_dict: dict):
    """Return a forward pre-hook that applies the Solar bskcn step of one layer.

    The order of the steps is the order of the layer loop of the remote
    ``SolarModel.forward``: store for ``bskcn_1``, store for ``bskcn_2``, then
    blend for ``bskcn_3`` and ``bskcn_4``. The remote code uses
    ``bskcn_tv[1]`` in eval mode. The hook of layer 0 clears the stored states,
    so each forward pass starts empty.
    """
    tv = float(config_dict["bskcn_tv"][1])
    in_1 = layer_idx in config_dict["bskcn_1"]
    in_2 = layer_idx in config_dict["bskcn_2"]
    in_3 = layer_idx in config_dict["bskcn_3"]
    in_4 = layer_idx in config_dict["bskcn_4"]

    def hook(module, args, kwargs):
        if layer_idx == 0:
            state.clear()
        hidden = args[0] if args else kwargs["hidden_states"]
        if in_1:
            state["b1"] = hidden
        if in_2:
            state["b2"] = hidden
        new = hidden
        if in_3:
            new = state["b1"] * tv + new * (1 - tv)
        if in_4:
            new = state["b2"] * tv + new * (1 - tv)
        if new is hidden:
            return None
        if args:
            return (new,) + tuple(args[1:]), kwargs
        kwargs = dict(kwargs)
        kwargs["hidden_states"] = new
        return args, kwargs

    return hook


def solar_reference_loader(
    model_checkpoint: str, dtype: torch.dtype, config: Any = None
) -> nn.Module:
    """Load the Solar reference model (transformers Llama + bskcn hooks) on CPU.

    ``get_cached_reference_goldens`` calls this function (its
    ``model_loader``) once for FP32 and then once for BF16. It frees the FP32
    model before it loads the BF16 model, so the two are never in memory
    together. It loads with SDPA attention, as the plugin's default loader
    does.

    The function raises if a parameter of the reference is not in the
    checkpoint, or if the checkpoint has a tensor that the reference does not
    load.

    Args:
        model_checkpoint: Local checkpoint directory.
        dtype: The dtype of the returned model.
        config: The reference ``LlamaConfig``. If None, the function builds it.

    Returns:
        The model in eval mode, with one bskcn pre-hook on each decoder layer.
    """
    from transformers import LlamaForCausalLM

    config_dict = read_raw_config(model_checkpoint)
    if config is None:
        config = llama_reference_config(config_dict)
    model, info = LlamaForCausalLM.from_pretrained(
        model_checkpoint,
        config=config,
        dtype=dtype,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    missing = list(info.get("missing_keys", []))
    unexpected = list(info.get("unexpected_keys", []))
    mismatched = list(info.get("mismatched_keys", []))
    if missing or unexpected or mismatched:
        raise RuntimeError(
            "The transformers Llama reference did not load the checkpoint "
            f"exactly: missing={missing[:8]} unexpected={unexpected[:8]} "
            f"mismatched={mismatched[:8]}. Check llama_reference_config."
        )
    model.eval()
    state: dict = {}
    for idx, layer in enumerate(model.model.layers):
        layer.register_forward_pre_hook(
            bskcn_pre_hook(idx, state, config_dict), with_kwargs=True
        )
    print(f"[solar] Loaded the transformers Llama reference with bskcn, dtype={dtype}")
    return model


class _SlidingWindowCache:
    """Stand-in for the ``transformers.cache_utils.SlidingWindowCache`` of transformers 4.

    The remote modeling code uses it only in ``isinstance`` checks. No object
    of this class exists, so those checks are False, as they are for a call
    without a cache.
    """


def _transformers4_rope_scaling(config) -> dict | None:
    """Return ``rope_scaling`` as transformers 4 gave it to the remote code.

    In transformers 5, ``config.rope_scaling`` is an alias of
    ``config.rope_parameters``, which holds ``{"rope_type": "default",
    "rope_theta": ...}`` for a config whose ``config.json`` has
    ``"rope_scaling": null``. The remote attention reads ``rope_scaling["type"]``
    for any value that is not None. Transformers 4 gave None for the default
    RoPE, and a ``{"type": ..., "factor": ...}`` dict otherwise.
    """
    params = config.rope_parameters
    if not params or params.get("rope_type", "default") == "default":
        return None
    out = {k: v for k, v in params.items() if k not in ("rope_type", "rope_theta")}
    out["type"] = params["rope_type"]
    return out


@contextlib.contextmanager
def remote_modeling_code(config_cls: type | None = None):
    """Make the remote modeling code import and build on transformers 5.

    While the block runs:

    - ``transformers.cache_utils.SlidingWindowCache`` exists (see
      :class:`_SlidingWindowCache`).
    - When ``config_cls`` (the remote config class) is given, its
      ``rope_scaling`` attribute reads as transformers 4 gave it (see
      :func:`_transformers4_rope_scaling`). The remote code reads it only
      when it builds the rotary embedding.

    Everything is restored at exit, so the stand-ins stay inside the test that
    uses them. The imported remote module keeps its own reference to the
    cache class.
    """
    import transformers.cache_utils

    added = not hasattr(transformers.cache_utils, "SlidingWindowCache")
    if added:
        transformers.cache_utils.SlidingWindowCache = _SlidingWindowCache
    old_rope_scaling = None
    if config_cls is not None:
        old_rope_scaling = config_cls.__dict__.get("rope_scaling")
        config_cls.rope_scaling = property(_transformers4_rope_scaling)
    try:
        yield
    finally:
        if added:
            del transformers.cache_utils.SlidingWindowCache
        if config_cls is not None:
            if old_rope_scaling is None:
                del config_cls.rope_scaling
            else:
                config_cls.rope_scaling = old_rope_scaling


def remote_model(checkpoint: str, dtype: torch.dtype) -> nn.Module:
    """Build a checkpoint's remote modeling code with its weights (eager attention).

    The model is built with the remote class directly, on CPU, and the weights
    are loaded with ``load_state_dict``. ``from_pretrained`` of transformers 5
    builds a model on the meta device, and then fills only the tensors of the
    checkpoint: the remote rotary embedding computes its ``inv_freq`` buffer
    in ``__init__`` and does not store it in the checkpoint, so that buffer
    would stay uninitialized.
    """
    from safetensors.torch import load_file
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    with remote_modeling_code():
        config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
        config._attn_implementation = "eager"
        model_cls = get_class_from_dynamic_module(
            "modeling_solar.SolarForCausalLM", checkpoint
        )
        with remote_modeling_code(type(config)):
            model = model_cls(config)
    state = {}
    for path in sorted(Path(checkpoint).glob("*.safetensors")):
        state.update(load_file(str(path)))
    model.load_state_dict(state, strict=True)
    return model.to(dtype).eval()


# =============================================================================
# Tiny checkpoint
# =============================================================================


def tiny_config_dict(**overrides) -> dict:
    """Return the Solar ``config.json`` of the tiny checkpoint."""
    config = copy.deepcopy(PINNED_CONFIG)
    config.update(TINY_OVERRIDES)
    config.update(overrides)
    return config


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny Solar checkpoint in BF16 into ``directory``.

    The weights come from the transformers Llama model, which has the Solar
    tensor names. ``config.json`` is a Solar config, and the directory gets
    the remote config and modeling code of the pinned revision, so vLLM loads
    it with ``trust_remote_code=True`` as it loads the real checkpoint.

    The RMSNorm weights are random around 1, so that a missing or a wrong norm
    weight shows up in the outputs. The other weights have a larger scale than
    the HF init, which gives logits with clear margins.
    """
    from transformers import LlamaForCausalLM

    config_dict = tiny_config_dict(**overrides)
    torch.manual_seed(seed)
    model = LlamaForCausalLM(llama_reference_config(config_dict))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            else:
                param.normal_(0.0, 0.05)
    model.to(torch.bfloat16).save_pretrained(directory)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)
    source = metadata_path()
    for name in ("configuration_solar.py", "modeling_solar.py"):
        shutil.copy(os.path.join(source, name), directory)
    return directory


def hf_teacher_forced_logits(
    model: nn.Module, prompt: list[int], tokens: list[int]
) -> torch.Tensor:
    """Return the FP32 logits of ``model`` that select each token of ``tokens``.

    Row i is the logit row after ``prompt + tokens[:i]``.
    """
    with torch.no_grad():
        ids = torch.tensor([prompt + tokens], dtype=torch.long)
        logits = model(input_ids=ids).logits[0].float()
    start = len(prompt) - 1
    return logits[start : start + len(tokens)]
