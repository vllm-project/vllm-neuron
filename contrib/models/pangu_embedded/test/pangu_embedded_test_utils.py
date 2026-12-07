# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the openPangu-Embedded (PanguEmbeddedForCausalLM) tests.

This file holds the checkpoint helpers, the HuggingFace reference, the
random-weight tiny checkpoint and the component harness that the tests in this
folder share. It sits at the ``test/`` root because ``test/unit`` and
``test/integration`` both import it (``test/conftest.py`` puts this directory
on ``sys.path``). The implementation under ``src/`` is reached through
``_local_src``.

Checkpoint resolution
---------------------
``PANGU_EMBEDDED_CHECKPOINT_PATH`` points at a local copy of the pinned
revision. Without it, the integration test downloads the pinned revision
(about 16 GB), and the CPU tests download only the metadata of the pinned
revision (``config.json``, the weight index, the tokenizer and the remote
config, tokenizer and modeling code, about 3 MB).

HuggingFace reference
---------------------
The checkpoint ships remote config, tokenizer and modeling code
(``auto_map``). The remote config and tokenizer code run with transformers
5.17 (the version in the vLLM Neuron 0.32.0.1.3.0 image). The remote modeling
code does not import on a CPU host: it imports ``torch_npu`` (the Ascend NPU
extension of PyTorch) and ``LossKwargs`` from ``transformers.utils``, which
transformers 5 no longer has. The reference model is therefore the
transformers ``LlamaForCausalLM`` on the same weights, with
``attention_bias=True`` (a bias on the Q, K, V and O projections) and
``mlp_bias=False`` (:func:`llama_reference_config`). openPangu-Embedded has
the Llama equations and the Llama weight names. The unit test
``test_llama_reference_matches_remote_code`` checks this on CPU: it imports
the remote modeling code with stand-ins for those two imports
(:func:`remote_modeling_code`) and compares its decoder layer and RMSNorm with
the transformers Llama ones for the same random weights.

Every function that an ``MPExecutor`` worker calls is a top-level function,
and each test gives it to the worker through ``functools.partial``, so that the
worker pool can pickle it.
"""

from __future__ import annotations

import contextlib
import copy
import importlib.machinery
import json
import os
import shutil
import sys
import types
import typing
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from _local_src import src_module

MODEL_ID = "FreedomIntelligence/openPangu-Embedded-7B-V1.1"
# The revision that the tests and the serve example in README.md pin.
HF_REVISION = "67013c4c5cd7467546e72cbc254ceac03f333cf7"
ARCHITECTURE = "PanguEmbeddedForCausalLM"
CHECKPOINT_ENV = "PANGU_EMBEDDED_CHECKPOINT_PATH"

# The goldens come from the transformers Llama model, not from the remote
# modeling code. The variant ties the cached goldens to that reference and to
# the pinned checkpoint revision.
REFERENCE_IMPL = "transformers_llama_attention_bias"
GOLDEN_VARIANT = f"{REFERENCE_IMPL}_rev_{HF_REVISION[:12]}"

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": ["PanguEmbeddedForCausalLM"],
    "auto_map": {
        "AutoConfig": "configuration_openpangu_dense.PanguEmbeddedConfig",
        "AutoModel": "modeling_openpangu_dense.PanguEmbeddedModel",
        "AutoModelForCausalLM": "modeling_openpangu_dense.PanguEmbeddedForCausalLM",
    },
    "bias": True,
    "attention_dropout": 0.0,
    "bos_token_id": 1,
    "pad_token_id": 0,
    "eos_token_id": 45892,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "initializer_range": 0.02,
    "intermediate_size": 12800,
    "max_position_embeddings": 32768,
    "model_type": "PanguEmbedded",
    "num_attention_heads": 32,
    "num_hidden_layers": 34,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-05,
    "rope_theta": 16000000.0,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.53.2",
    "use_cache": True,
    "vocab_size": 153376,
}

# 13 parameter tensors in each layer (the q, k, v and o weights and biases,
# gate, up, down, 2 RMSNorms) and 3 outside the layers (embedding, final
# RMSNorm, lm_head). Each layer also stores a RoPE buffer
# (``self_attn.rotary_emb.inv_freq``), which neither the HF models nor this
# implementation load: they compute the frequencies from ``rope_theta``.
PARAMS_PER_LAYER = 13
ROPE_BUFFER_SUFFIX = ".self_attn.rotary_emb.inv_freq"
TENSORS_PER_LAYER = PARAMS_PER_LAYER + 1
TOP_LEVEL_TENSORS = 3
# total_size of model.safetensors.index.json at HF_REVISION.
CHECKPOINT_TOTAL_SIZE = 16061784576
# Number of ids that the checkpoint tokenizer can decode (``len(tokenizer)``).
# It equals vocab_size: the LM head has no padding rows.
TOKENIZER_SIZE = 153376

# The tensor-parallel degree of the integration test: 32 query heads and 8 KV
# heads give each rank 4 query heads and 1 KV head.
DEVICE_TP = 8

# The config, the weight index, the tokenizer and the remote code.
_METADATA_PATTERNS = ["*.json", "*.py", "tokenizer*"]

# The tiny checkpoint keeps head_dim 128 (hidden_size / num_attention_heads),
# the Q/K/V and O bias, the default RoPE with rope_theta 1.6e7 and the untied
# LM head of the checkpoint. At TP 4 each rank holds 2 query heads, 1 KV head
# and an MLP intermediate dim of 1600, the per-rank KV heads and intermediate
# dim of openPangu-Embedded-7B-V1.1 at TP 8. At TP 2 each rank holds 4 query
# heads and 2 KV heads. The hidden size is a multiple of 256, so that the
# decode kernels can also split hidden / 128 over the 2 physical cores of a
# logical NeuronCore at LNC 2.
TINY_OVERRIDES = {
    "hidden_size": 1024,
    "intermediate_size": 6400,
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "vocab_size": 512,
}
TINY_TP = 2
TINY_E2E_TP = 4

LAYER_IDX = 0
LAYER_NAME = f"layers.{LAYER_IDX}.self_attn"
BLOCK_SIZE = 32
# The attention mask of the decode path needs num_blocks * BLOCK_SIZE to be a
# multiple of 128, and the decode kernel needs num_blocks to be a multiple of
# LNC * 128 (256 at LNC 2). The CPU tests use 256 blocks.
NUM_BLOCKS = 256
# Segmented prefill: the smallest KV segment size of the segmented-attention
# kernel. Each prefill chunk has this many tokens (padded), and the chunk
# attends to the earlier chunks through the KV cache.
SEGMENT_SIZE = 512
# The model runner keeps cache block 0 as a null block: padding tokens write
# their K/V there, and no sequence reads it. The tests use the same layout, so
# sequence block i is cache block i + 1.
NULL_BLOCK = 0
COLLECT_TIMEOUT_S = 3600.0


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
    ``PANGU_EMBEDDED_CHECKPOINT_PATH``, download those files (about 3 MB) from
    the HuggingFace hub.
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

    The integration test uses this: ``PANGU_EMBEDDED_CHECKPOINT_PATH`` if set,
    otherwise the pinned revision from the HuggingFace hub (about 16 GB).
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


def checkpoint_weight_map(checkpoint: str) -> dict[str, str]:
    """Return ``{tensor name: safetensors file}`` for a checkpoint directory."""
    from safetensors import safe_open

    index = Path(checkpoint) / "model.safetensors.index.json"
    if index.is_file():
        return read_weight_index(checkpoint)["weight_map"]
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


def load_remote_config(checkpoint: str):
    """Load the HF config with the checkpoint's remote config code."""
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)


def load_tokenizer(checkpoint: str):
    """Load the checkpoint tokenizer with its remote code."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def src_config(checkpoint: str):
    """Return the ``PanguEmbeddedConfig`` of ``src/config.py`` for a checkpoint."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    config_cls = src_module("config").PanguEmbeddedConfig
    return config_cls.from_configs(
        str(Path(checkpoint) / "config.json"), NeuronConfig()
    )


# =============================================================================
# HuggingFace reference
# =============================================================================

# Keys of config.json that select the remote code, or that the transformers
# Llama config names differently.
_NOT_LLAMA_KEYS = (
    "auto_map",
    "model_type",
    "architectures",
    "transformers_version",
    "bias",
    "rope_theta",
    "torch_dtype",
)


def llama_reference_config(config_dict: dict):
    """Return the transformers ``LlamaConfig`` for a PanguEmbedded config dictionary.

    The PanguEmbedded ``bias`` flag adds a bias to the Q, K, V and O
    projections, which is the transformers Llama ``attention_bias``. The MLP
    has no bias. The head dimension is ``hidden_size // num_attention_heads``,
    and RoPE is the default type with ``rope_theta``.

    Args:
        config_dict: The content of a PanguEmbedded ``config.json``.

    Returns:
        A ``transformers.LlamaConfig`` with ``architectures`` set to
        ``["LlamaForCausalLM"]``.

    Raises:
        ValueError: The config has RoPE scaling, an MLP bias or a separate
            ``qkv_bias`` flag, which the Llama reference does not describe.
    """
    from transformers import LlamaConfig

    for key in ("rope_scaling", "mlp_bias", "qkv_bias"):
        if config_dict.get(key) is not None:
            raise ValueError(
                f"The Llama reference does not describe a PanguEmbedded config "
                f"with {key}={config_dict[key]!r}."
            )
    raw = {k: v for k, v in config_dict.items() if k not in _NOT_LLAMA_KEYS}
    config = LlamaConfig(
        **raw,
        head_dim=config_dict["hidden_size"] // config_dict["num_attention_heads"],
        attention_bias=bool(config_dict.get("bias", False)),
        mlp_bias=False,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": float(config_dict["rope_theta"]),
        },
        dtype=config_dict.get("torch_dtype", "bfloat16"),
    )
    config.architectures = ["LlamaForCausalLM"]
    return config


def load_llama_reference_config(checkpoint: str):
    """Return the transformers ``LlamaConfig`` of a checkpoint directory."""
    return llama_reference_config(read_raw_config(checkpoint))


def llama_reference_loader(
    model_checkpoint: str, dtype: torch.dtype, config: Any = None
) -> nn.Module:
    """Load the transformers Llama reference model on CPU.

    ``get_cached_reference_goldens`` calls this function (its ``model_loader``)
    once for FP32 and then once for BF16. It frees the FP32 model before it
    loads the BF16 model, so the two are never in memory together. It loads
    with SDPA attention, as the plugin's default loader does.

    The function raises if a parameter of the reference is not in the
    checkpoint, or if the checkpoint has a tensor other than the RoPE buffers
    that the reference does not load.

    Args:
        model_checkpoint: Local checkpoint directory.
        dtype: The dtype of the returned model.
        config: The reference ``LlamaConfig``. If None, the function builds it.

    Returns:
        The model in eval mode.
    """
    from transformers import LlamaForCausalLM

    if config is None:
        config = load_llama_reference_config(model_checkpoint)
    model, info = LlamaForCausalLM.from_pretrained(
        model_checkpoint,
        config=config,
        dtype=dtype,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    unexpected = [
        k for k in info.get("unexpected_keys", []) if not k.endswith(ROPE_BUFFER_SUFFIX)
    ]
    missing = list(info.get("missing_keys", []))
    mismatched = list(info.get("mismatched_keys", []))
    if missing or unexpected or mismatched:
        raise RuntimeError(
            "The transformers Llama reference did not load the checkpoint "
            f"exactly: missing={missing[:8]} unexpected={unexpected[:8]} "
            f"mismatched={mismatched[:8]}. Check llama_reference_config."
        )
    model.eval()
    print(f"[pangu_embedded] Loaded the transformers Llama reference, dtype={dtype}")
    return model


class _LossKwargs(typing.TypedDict, total=False):
    """Stand-in for the ``transformers.utils.LossKwargs`` of transformers 4.

    The remote modeling code uses it only as a base class of a keyword-argument
    type hint (``KwargsForCausalLM``).
    """

    num_items_in_batch: int


_TORCH_NPU_MODULES = (
    "torch_npu",
    "torch_npu.contrib",
    "torch_npu.contrib.transfer_to_npu",
)


@contextlib.contextmanager
def remote_modeling_code():
    """Make the imports of the remote modeling code resolve on a CPU host.

    While the block runs:

    - ``torch_npu`` and ``torch_npu.contrib.transfer_to_npu`` are empty
      stand-in modules, and ``torch.npu.get_device_name()`` returns ``"cpu"``,
      so the remote code sets ``NPU_ATTN_INFR = False`` and takes its eager
      attention path. ``torch.npu.is_available()`` returns False, so
      transformers does not take an NPU path either.
    - ``transformers.utils.LossKwargs`` exists (see :class:`_LossKwargs`).

    Everything is removed again at exit, so the stand-ins stay inside the test
    that uses them. The imported remote module keeps working afterwards: it
    calls none of these names after its import.
    """
    import transformers.utils

    stubs = {}
    for name in _TORCH_NPU_MODULES:
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__spec__ = importlib.machinery.ModuleSpec(name, None)
            stubs[name] = module
    if len(stubs) == len(_TORCH_NPU_MODULES):
        stubs["torch_npu"].contrib = stubs["torch_npu.contrib"]
        stubs["torch_npu.contrib"].transfer_to_npu = stubs[
            "torch_npu.contrib.transfer_to_npu"
        ]
    sys.modules.update(stubs)
    added_npu = not hasattr(torch, "npu")
    if added_npu:
        torch.npu = types.SimpleNamespace(
            get_device_name=lambda *args, **kwargs: "cpu",
            is_available=lambda: False,
        )
    added_loss_kwargs = not hasattr(transformers.utils, "LossKwargs")
    if added_loss_kwargs:
        transformers.utils.LossKwargs = _LossKwargs
    try:
        yield
    finally:
        for name in stubs:
            sys.modules.pop(name, None)
        if added_npu:
            del torch.npu
        if added_loss_kwargs:
            del transformers.utils.LossKwargs


def remote_modeling_module(checkpoint: str) -> types.ModuleType:
    """Return the remote ``modeling_openpangu_dense`` module of a checkpoint."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    with remote_modeling_code():
        cls = get_class_from_dynamic_module(
            "modeling_openpangu_dense.PanguEmbeddedForCausalLM", checkpoint
        )
    return sys.modules[cls.__module__]


# =============================================================================
# Tiny checkpoint
# =============================================================================


def tiny_config_dict(**overrides) -> dict:
    """Return the PanguEmbedded ``config.json`` of the tiny checkpoint."""
    config = copy.deepcopy(PINNED_CONFIG)
    config.update(TINY_OVERRIDES)
    config.update(overrides)
    # The tiny checkpoint ships only the remote config code.
    config["auto_map"] = {
        "AutoConfig": "configuration_openpangu_dense.PanguEmbeddedConfig"
    }
    return config


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny PanguEmbedded checkpoint in BF16 into ``directory``.

    The weights come from the transformers Llama model with attention bias,
    which has the PanguEmbedded tensor names. ``config.json`` is a
    PanguEmbedded config with the remote config code of the pinned revision,
    so vLLM loads it with ``trust_remote_code=True`` as it loads the real
    checkpoint.

    The RMSNorm weights are random around 1, so that a missing or a wrong norm
    weight shows up in the outputs. The other weights have a larger scale than
    the HF init, which gives logits with clear margins. The biases have a
    standard deviation of 1, about the size of the projection outputs, so that
    a missing, misplaced or wrongly scaled bias shows up in the outputs.
    """
    from transformers import LlamaForCausalLM

    config_dict = tiny_config_dict(**overrides)
    torch.manual_seed(seed)
    model = LlamaForCausalLM(llama_reference_config(config_dict))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif name.endswith(".bias"):
                param.normal_(0.0, 1.0)
            else:
                param.normal_(0.0, 0.05)
    model.to(torch.bfloat16).save_pretrained(directory)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)
    shutil.copy(
        os.path.join(metadata_path(), "configuration_openpangu_dense.py"), directory
    )
    return directory


# =============================================================================
# HuggingFace references of one layer
# =============================================================================

_ATTENTION_TENSORS = [
    f"{proj}_proj.{kind}"
    for proj in ("q", "k", "v", "o")
    for kind in ("weight", "bias")
]


def sample_hidden(sample_idx: int, num_tokens: int, hidden_size: int) -> torch.Tensor:
    """Return a seeded BF16 input of shape [num_tokens, hidden_size]."""
    torch.manual_seed(1000 + sample_idx)
    return torch.randn(num_tokens, hidden_size, dtype=torch.float32).to(torch.bfloat16)


def attention_goldens(checkpoint: str, total_len: int, n_samples: int) -> dict:
    """Run the HF Llama causal attention (with bias) of layer 0 over ``total_len`` tokens.

    Row t is the reference output of token t, which attends to tokens 0..t.
    """
    from transformers.models.llama import modeling_llama

    hf_cfg = load_llama_reference_config(checkpoint)
    hf_cfg._attn_implementation = "eager"
    hf_attn = modeling_llama.LlamaAttention(hf_cfg, LAYER_IDX)
    prefix = f"model.layers.{LAYER_IDX}.self_attn."
    tensors = read_checkpoint_tensors(
        checkpoint, [prefix + n for n in _ATTENTION_TENSORS]
    )
    hf_attn.load_state_dict(
        {n: tensors[prefix + n] for n in _ATTENTION_TENSORS}, strict=True
    )
    hf_attn = hf_attn.to(torch.bfloat16).eval()
    hf_attn_fp32 = copy.deepcopy(hf_attn).float()
    rotary = modeling_llama.LlamaRotaryEmbedding(hf_cfg)

    mask32 = torch.triu(
        torch.full((total_len, total_len), torch.finfo(torch.float32).min), diagonal=1
    )[None, None]
    mask16 = mask32.clamp(min=torch.finfo(torch.bfloat16).min).to(torch.bfloat16)
    pos = torch.arange(total_len, dtype=torch.int64)[None]

    fp32_list, bf16_list = [], []
    for s in range(n_samples):
        h = sample_hidden(s, total_len, hf_cfg.hidden_size)[None]
        with torch.no_grad():
            cos32, sin32 = rotary(h.float(), pos)
            o32, _ = hf_attn_fp32(
                h.float(), position_embeddings=(cos32, sin32), attention_mask=mask32
            )
            cos16, sin16 = rotary(h, pos)
            o16, _ = hf_attn(
                h, position_embeddings=(cos16, sin16), attention_mask=mask16
            )
        fp32_list.append(o32[0].detach())
        bf16_list.append(o16[0].detach())
    return {"fp32": fp32_list, "bf16": bf16_list}


def assert_within_bf16_error(
    name: str,
    got: torch.Tensor,
    fp32: torch.Tensor,
    bf16: torch.Tensor,
    ratio: float = 5.0,
    floor_fraction: float = 0.01,
) -> None:
    """Assert that ``got`` is as close to FP32 as a BF16 reference is.

    The L-inf error of ``got`` against the FP32 reference must be at most
    ``ratio`` times the L-inf error of the BF16 reference against FP32. That
    error has a floor of ``floor_fraction`` of the largest FP32 value, about
    one BF16 ULP at that scale, so that a BF16 reference that happens to be
    very close does not make the bound unreachable.
    """
    got = got.float()
    fp32 = fp32.float()
    tgt_err = (got - fp32).abs().max().item()
    base_err = max(
        (bf16.float() - fp32).abs().max().item(),
        floor_fraction * fp32.abs().max().item(),
    )
    print(f"{name}: tgt_linf={tgt_err:.5f} base_linf={base_err:.5f}")
    assert tgt_err <= ratio * base_err, (
        f"{name}: the L-inf error {tgt_err:.5f} against FP32 is more than "
        f"{ratio}x the BF16 reference error {base_err:.5f}."
    )


# =============================================================================
# src/ modules on MPExecutor CPU ranks
# =============================================================================

# Worker environment of the two kernel paths in CPU mode. The NKI simulator
# needs a platform target.
NKI_SIMULATOR_ENV = {"NKI_SIMULATOR": "1", "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2"}
TORCH_FALLBACK_ENV = {"NKI_SIMULATOR": "0"}


def attention_mappings(layer_idx: int = LAYER_IDX) -> dict:
    prefix = f"model.layers.{layer_idx}.self_attn"
    return {
        "qkv_proj_weight": [
            f"{prefix}.q_proj.weight",
            f"{prefix}.k_proj.weight",
            f"{prefix}.v_proj.weight",
        ],
        "o_proj_weight": f"{prefix}.o_proj.weight",
        "qkv_proj_bias": [
            f"{prefix}.q_proj.bias",
            f"{prefix}.k_proj.bias",
            f"{prefix}.v_proj.bias",
        ],
        "o_proj_bias": f"{prefix}.o_proj.bias",
    }


def _load_shards(checkpoint: str, module: nn.Module, mappings: dict) -> None:
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    shards = SafetensorsCheckpoint(checkpoint, None).load_sharded(
        dist.get_rank(), dist.get_world_size(), module, mappings, "cpu"
    )
    missing = set(mappings) - set(shards.state_dict)
    if missing:
        raise AssertionError(f"The shard load did not give {sorted(missing)}.")
    module.load_state_dict(shards.state_dict, strict=False, assign=True)


class _AttentionHarness(nn.Module):
    """Give each rank its SP chunk for prefill, and the full input for decode."""

    def __init__(self, attn: nn.Module, rank: int, per_rank_prefill: int):
        super().__init__()
        self.attn = attn
        self.rank = rank
        self.per_rank_prefill = per_rank_prefill

    def forward(self, hidden_states, positions, cos, sin, attn_metadata):
        meta = attn_metadata[LAYER_NAME]
        if meta["max_query_len"] > meta["decode_token_threshold"]:
            start = self.rank * self.per_rank_prefill
            hidden_states = hidden_states[start : start + self.per_rank_prefill, :]
        out = self.attn(hidden_states, positions, (cos, sin), attn_metadata)
        return out.reshape(-1, out.shape[-1])


def load_attention(
    checkpoint: str,
    prefill_len: int,
    num_blocks: int,
    worker_env: dict[str, str] | None = None,
):
    """Load the layer-0 attention with its KV cache on one CPU rank.

    ``worker_env`` updates the environment of the worker process before the
    load. ``MPExecutor`` restores the environment at the next load, so the
    setting stays with this test.
    """
    if worker_env:
        os.environ.update(worker_env)
    cfg = src_config(checkpoint)
    attn = src_module("model").PanguEmbeddedAttention(cfg, layer_idx=LAYER_IDX)
    _load_shards(checkpoint, attn, attention_mappings())
    cache_shape = (
        num_blocks,
        attn.num_key_value_heads_per_rank,
        BLOCK_SIZE,
        cfg.head_dim,
    )
    attn.k_cache = torch.zeros(cache_shape, dtype=torch.bfloat16)
    attn.v_cache = torch.zeros(cache_shape, dtype=torch.bfloat16)
    return _AttentionHarness(
        attn, dist.get_rank(), prefill_len // dist.get_world_size()
    )


def _prefill_metadata(slot_mapping: torch.Tensor, block_table: torch.Tensor) -> dict:
    """Metadata of a single-step prefill, as the model runner builds it."""
    return {
        LAYER_NAME: {
            "max_query_len": slot_mapping.shape[0],
            "decode_token_threshold": 1,
            "slot_mapping": slot_mapping,
            "block_size": BLOCK_SIZE,
            "block_table_tensor": block_table,
            "max_blocks_per_seq": block_table.shape[1],
            "cached_seq_len": None,
            "kv_segment_size": None,
        }
    }


def _segmented_prefill_metadata(
    slot_mapping: torch.Tensor, cached_seq_len: int, block_table: torch.Tensor
) -> dict:
    """Metadata of one prefill chunk, as the model runner builds it."""
    return {
        LAYER_NAME: {
            "max_query_len": slot_mapping.shape[0],
            "decode_token_threshold": 1,
            "slot_mapping": slot_mapping,
            "block_size": BLOCK_SIZE,
            "block_table_tensor": block_table,
            "max_blocks_per_seq": block_table.shape[1],
            "cached_seq_len": torch.tensor([[cached_seq_len]], dtype=torch.int32),
            "kv_segment_size": SEGMENT_SIZE,
        }
    }


def _decode_metadata(slot: int, block_table: torch.Tensor) -> dict:
    return {
        LAYER_NAME: {
            "max_query_len": 1,
            "decode_token_threshold": 1,
            "slot_mapping": torch.tensor([slot], dtype=torch.long),
            "block_size": BLOCK_SIZE,
            "block_table_tensor": block_table,
            "max_blocks_per_seq": block_table.shape[1],
        }
    }


def _rope_tables(checkpoint: str, positions: torch.Tensor):
    rotary = src_module("model").PanguEmbeddedRotaryEmbedding(src_config(checkpoint))
    return rotary(positions, device=torch.device("cpu"), dtype=torch.bfloat16)


def _run_decode_steps(
    executor,
    h: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    first_pos: int,
    decode_steps: int,
    block_table: torch.Tensor,
    slot_offset: int,
) -> torch.Tensor:
    """Run decode steps for positions ``first_pos`` onward. Return [steps, H]."""
    steps = []
    for i in range(decode_steps):
        p = first_pos + i
        executor.dispatch(
            h[p : p + 1],
            positions[p : p + 1],
            cos[p : p + 1],
            sin[p : p + 1],
            _decode_metadata(slot_offset + p, block_table),
        )
        outs = [torch.as_tensor(o) for o in executor.collect(timeout=COLLECT_TIMEOUT_S)]
        # The all-reduce gives the same output on each rank.
        for rank in range(1, len(outs)):
            torch.testing.assert_close(outs[rank], outs[0], rtol=0, atol=0)
        steps.append(outs[0])
    return torch.cat(steps, dim=0)


def run_attention(
    checkpoint: str,
    world_size: int,
    prefill_len: int,
    decode_steps: int,
    n_samples: int,
    nki_simulator: bool = False,
):
    """Run a single-step prefill, then ``decode_steps`` decode steps.

    Sequence block i is cache block i + 1 (block 0 is the null block), so
    token t has the slot ``BLOCK_SIZE + t``.

    Returns:
        (prefill outputs, each [prefill_len, H]; decode outputs, each
        [decode_steps, H])
    """
    from vllm_neuron.utils.executor import MPExecutor

    seq_blocks = NUM_BLOCKS // 2
    assert prefill_len + decode_steps <= seq_blocks * BLOCK_SIZE
    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(
            load_attention,
            checkpoint,
            prefill_len,
            NUM_BLOCKS,
            NKI_SIMULATOR_ENV if nki_simulator else TORCH_FALLBACK_ENV,
        ),
        device="cpu",
    )
    total = prefill_len + decode_steps
    positions = torch.arange(total, dtype=torch.int32)
    cos, sin = _rope_tables(checkpoint, positions)
    block_table = torch.arange(1, 1 + seq_blocks, dtype=torch.int32)[None]
    slot_offset = (NULL_BLOCK + 1) * BLOCK_SIZE
    hidden_size = src_config(checkpoint).hidden_size

    prefill_out, decode_out = [], []
    for s in range(n_samples):
        h = sample_hidden(s, total, hidden_size)
        slots = slot_offset + torch.arange(prefill_len, dtype=torch.long)
        executor.dispatch(
            h[:prefill_len],
            positions[:prefill_len],
            cos[:prefill_len],
            sin[:prefill_len],
            _prefill_metadata(slots, block_table),
        )
        outs = executor.collect(timeout=COLLECT_TIMEOUT_S)
        prefill_out.append(torch.cat([torch.as_tensor(o) for o in outs], dim=0))
        decode_out.append(
            _run_decode_steps(
                executor,
                h,
                positions,
                cos,
                sin,
                prefill_len,
                decode_steps,
                block_table,
                slot_offset,
            )
        )
    return prefill_out, decode_out


def run_segmented_attention(
    checkpoint: str,
    world_size: int,
    prefill_len: int,
    decode_steps: int,
    n_samples: int,
    nki_simulator: bool,
):
    """Prefill in chunks of ``SEGMENT_SIZE`` tokens, then decode, for each sample.

    This is the segmented (chunked) prefill of the model runner: each chunk
    runs the ``kv_segment_size`` branch of
    ``PanguEmbeddedAttention.forward_prefill`` with ``cached_seq_len`` set to
    the number of earlier tokens, and attends to the earlier chunks through the
    paged KV cache. The last chunk is padded to ``SEGMENT_SIZE`` tokens. A
    padding token has position 0 and the padding slot -1, so
    ``paged_slot_indices`` sends its K/V to the null block. The decode steps
    then read the KV cache that the chunks wrote.

    With ``nki_simulator``, the workers run the NKI kernels in the simulator
    (the device code path). Without it, they run the torch fallbacks.

    Returns:
        (prefill outputs, each [prefill_len, H]; decode outputs, each
        [decode_steps, H])
    """
    from vllm_neuron.utils.executor import MPExecutor

    # The block table has 128 entries (4096 tokens, a multiple of 128).
    seq_blocks = NUM_BLOCKS // 2
    total = prefill_len + decode_steps
    assert total <= seq_blocks * BLOCK_SIZE
    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(
            load_attention,
            checkpoint,
            SEGMENT_SIZE,
            NUM_BLOCKS,
            NKI_SIMULATOR_ENV if nki_simulator else TORCH_FALLBACK_ENV,
        ),
        device="cpu",
    )
    positions = torch.arange(total, dtype=torch.int32)
    cos, sin = _rope_tables(checkpoint, positions)
    block_table = torch.arange(1, 1 + seq_blocks, dtype=torch.int32)[None]
    slot_offset = (NULL_BLOCK + 1) * BLOCK_SIZE
    hidden_size = src_config(checkpoint).hidden_size

    prefill_out, decode_out = [], []
    for s in range(n_samples):
        h = sample_hidden(s, total, hidden_size)
        rows = []
        for start in range(0, prefill_len, SEGMENT_SIZE):
            n = min(SEGMENT_SIZE, prefill_len - start)
            pad = SEGMENT_SIZE - n
            chunk_pos = torch.cat(
                [positions[start : start + n], torch.zeros(pad, dtype=torch.int32)]
            )
            chunk_cos, chunk_sin = _rope_tables(checkpoint, chunk_pos)
            chunk_h = torch.cat(
                [h[start : start + n], torch.zeros(pad, h.shape[1], dtype=h.dtype)]
            )
            slots = torch.cat(
                [
                    slot_offset + torch.arange(start, start + n, dtype=torch.long),
                    torch.full((pad,), -1, dtype=torch.long),
                ]
            )
            executor.dispatch(
                chunk_h,
                chunk_pos,
                chunk_cos,
                chunk_sin,
                _segmented_prefill_metadata(slots, start, block_table),
            )
            outs = executor.collect(timeout=COLLECT_TIMEOUT_S)
            out = torch.cat([torch.as_tensor(o) for o in outs], dim=0)
            rows.append(out[:n])
        prefill_out.append(torch.cat(rows, dim=0))
        decode_out.append(
            _run_decode_steps(
                executor,
                h,
                positions,
                cos,
                sin,
                prefill_len,
                decode_steps,
                block_table,
                slot_offset,
            )
        )
    return prefill_out, decode_out
