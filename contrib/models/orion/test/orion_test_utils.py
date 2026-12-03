# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Orion (OrionStarAI/Orion-14B-Base) tests.

This file holds the checkpoint helpers, the HuggingFace reference, the
random-weight tiny checkpoint and the component harness that the tests in this
folder share. It sits at the ``test/`` root because ``test/unit`` and
``test/integration`` both import it (``test/conftest.py`` puts this directory
on ``sys.path``). The implementation under ``src/`` is reached through
``_local_src``.

Checkpoint resolution
---------------------
``ORION_CHECKPOINT_PATH`` points at a local copy of the pinned revision.
Without it, the integration test downloads the pinned revision (about 29 GB),
and the CPU tests download only the metadata of the pinned revision
(``config.json``, the weight index, the tokenizer and the remote config,
tokenizer and modeling code, about 3 MB).

HuggingFace reference
---------------------
The checkpoint ships remote config, tokenizer and modeling code
(``auto_map``). The remote config and tokenizer code run with transformers
5.17. The remote modeling code does not import: it imports
``is_flash_attn_available`` from ``transformers.utils``, which transformers 5
no longer has. transformers has no built-in Orion model. The reference is
therefore :class:`OrionReference`, a plain PyTorch transcription of the math
of ``modeling_orion.py`` at the pinned revision that does not use the
``src/`` code:

- ``nn.LayerNorm`` with a weight and a bias for each norm, with the epsilon
  ``rms_norm_eps``.
- RoPE with ``rotate_half``. The cos and sin tables are computed in FP32 and
  cast to the activation dtype.
- Attention scores ``q @ k^T / sqrt(head_dim)`` with a causal mask, the
  softmax in FP32 and cast back to the query dtype.
- The MLP ``down(silu(gate(x)) * up(x))``, then the untied LM head. The logits
  are cast to FP32.

``OrionReference`` has the call interface that
``vllm_neuron.accuracy.goldens.reference_logits`` uses:
``model(input_ids, past_key_values=..., cache_position=..., return_dict=True,
use_cache=True)`` returns an object with ``logits`` and ``past_key_values``.

Every function that an ``MPExecutor`` worker calls is a top-level function,
and each test gives it to the worker through ``functools.partial``, so that the
worker pool can pickle it.
"""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from _local_src import src_module

MODEL_ID = "OrionStarAI/Orion-14B-Base"
# The revision that the tests and the serve example in README.md pin.
HF_REVISION = "b988a511e9c880a465e704c57e3f297a3e7ef282"
ARCHITECTURE = "OrionForCausalLM"
CHECKPOINT_ENV = "ORION_CHECKPOINT_PATH"

# The goldens come from OrionReference, not from the remote modeling code. The
# variant ties the cached goldens to that reference and to the pinned
# checkpoint revision.
REFERENCE_IMPL = "orion_torch_reference"
GOLDEN_VARIANT = f"{REFERENCE_IMPL}_rev_{HF_REVISION[:12]}"

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": ["OrionForCausalLM"],
    "auto_map": {
        "AutoConfig": "configuration_orion.OrionConfig",
        "AutoModelForCausalLM": "modeling_orion.OrionForCausalLM",
    },
    "bos_token_id": 1,
    "eos_token_id": 2,
    "hidden_act": "silu",
    "hidden_size": 5120,
    "model_type": "orion",
    "initializer_range": 0.02,
    "intermediate_size": 15360,
    "max_position_embeddings": 4096,
    "max_sequence_length": 4096,
    "num_attention_heads": 40,
    "num_hidden_layers": 40,
    "num_key_value_heads": 40,
    "pad_token_id": 0,
    "pretraining_tp": 1,
    "rms_norm_eps": 1e-05,
    "rope_scaling": None,
    "rope_theta": 10000.0,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.34.0",
    "use_cache": True,
    "vocab_size": 84608,
}

# 12 tensors in each layer (q, k, v, o, gate, up, down, the weight and the
# bias of 2 LayerNorms, and the RoPE inv_freq buffer) and 4 outside the
# layers (embedding, final LayerNorm weight and bias, lm_head).
TENSORS_PER_LAYER = 12
TOP_LEVEL_TENSORS = 4
INV_FREQ_SUFFIX = "rotary_emb.inv_freq"
# total_size of pytorch_model.bin.index.json at HF_REVISION.
CHECKPOINT_TOTAL_SIZE = 28997537011
BIN_INDEX = "pytorch_model.bin.index.json"

# The tensor-parallel degree of the integration test: 40 query heads and 40 KV
# heads give each rank 5 query heads and 5 KV heads.
DEVICE_TP = 8

# The config, the weight index, the tokenizer and the remote code.
_METADATA_PATTERNS = ["*.json", "*.py", "tokenizer*"]

# The tiny checkpoint keeps head_dim 128, the LayerNorms, the default RoPE,
# the untied LM head and multi-head attention. At TP 2 each rank holds 5 query
# heads, 5 KV heads and an MLP intermediate dim of 1920, the per-rank sizes of
# Orion-14B-Base at TP 8. The hidden size is a multiple of 256, so that the
# decode kernels can also split hidden / 128 over the 2 physical cores of a
# logical NeuronCore at LNC 2.
TINY_OVERRIDES = {
    "hidden_size": 1280,
    "intermediate_size": 3840,
    "num_hidden_layers": 2,
    "num_attention_heads": 10,
    "num_key_value_heads": 10,
    "vocab_size": 512,
}
TINY_TP = 2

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

    The directory holds ``config.json``, ``pytorch_model.bin.index.json``, the
    tokenizer files and the remote code, and possibly the weights. Without
    ``ORION_CHECKPOINT_PATH``, download those files (about 3 MB) from the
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

    The integration test uses this: ``ORION_CHECKPOINT_PATH`` if set,
    otherwise the pinned revision from the HuggingFace hub (about 29 GB).
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        return _checked(path)

    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=HF_REVISION,
        allow_patterns=_METADATA_PATTERNS + ["pytorch_model*.bin"],
    )


def read_raw_config(checkpoint: str) -> dict:
    """Read ``config.json`` of a checkpoint as a dictionary."""
    with open(Path(checkpoint) / "config.json") as f:
        return json.load(f)


def read_weight_index(checkpoint: str) -> dict:
    """Read ``pytorch_model.bin.index.json`` of a sharded checkpoint."""
    with open(Path(checkpoint) / BIN_INDEX) as f:
        return json.load(f)


def read_checkpoint_tensors(checkpoint: str, names: list[str]) -> dict:
    """Read the named tensors from the checkpoint without the ``src/`` loaders."""
    weight_map = read_weight_index(checkpoint)["weight_map"]
    out = {}
    for file_name in sorted({weight_map[n] for n in names}):
        shard = torch.load(
            os.path.join(checkpoint, file_name), map_location="cpu", weights_only=True
        )
        for name in names:
            if weight_map[name] == file_name:
                out[name] = shard[name]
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
    """Return the ``OrionConfig`` of ``src/config.py`` for a checkpoint."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    config_cls = src_module("config").OrionConfig
    return config_cls.from_configs(
        str(Path(checkpoint) / "config.json"), NeuronConfig()
    )


# =============================================================================
# HuggingFace reference (see the module docstring)
# =============================================================================


@dataclass
class ReferenceOutput:
    logits: torch.Tensor
    past_key_values: list


def reference_config(config_dict: dict) -> SimpleNamespace:
    """Return the reference config of an Orion ``config.json`` dictionary.

    It has ``torch_dtype`` (``get_cached_reference_goldens`` reads the target
    dtype from it) and the head size that the HF model derives.
    """
    raw = copy.deepcopy(config_dict)
    raw.setdefault("head_dim", raw["hidden_size"] // raw["num_attention_heads"])
    raw.setdefault("num_key_value_heads", raw["num_attention_heads"])
    raw["torch_dtype"] = getattr(torch, raw.get("torch_dtype") or "bfloat16")
    return SimpleNamespace(**raw)


def load_reference_config(checkpoint: str) -> SimpleNamespace:
    """Return the reference config of a checkpoint directory."""
    return reference_config(read_raw_config(checkpoint))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def reference_rope_tables(cfg: SimpleNamespace) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 cos and sin tables [max_position_embeddings, head_dim] of HF Orion."""
    d = cfg.head_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, d, 2).float() / d))
    t = torch.arange(cfg.max_position_embeddings, dtype=torch.float32)
    emb = torch.cat([torch.einsum("i,j->ij", t, inv_freq)] * 2, dim=-1)
    return emb.cos(), emb.sin()


class ReferenceLayer(nn.Module):
    """One Orion decoder layer of the reference."""

    def __init__(self, cfg: SimpleNamespace, dtype: torch.dtype):
        super().__init__()
        h = cfg.hidden_size
        nq = cfg.num_attention_heads
        nkv = cfg.num_key_value_heads
        d = cfg.head_dim
        inter = cfg.intermediate_size
        self.nq, self.nkv, self.d = nq, nkv, d
        self.input_layernorm = nn.LayerNorm(h, eps=cfg.rms_norm_eps, dtype=dtype)
        self.post_attention_layernorm = nn.LayerNorm(
            h, eps=cfg.rms_norm_eps, dtype=dtype
        )
        self.q_proj = nn.Linear(h, nq * d, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(h, nkv * d, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(h, nkv * d, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(nq * d, h, bias=False, dtype=dtype)
        self.gate_proj = nn.Linear(h, inter, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(h, inter, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(inter, h, bias=False, dtype=dtype)

    def attention(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_pos: torch.Tensor,
        cache: tuple | None,
    ) -> tuple[torch.Tensor, tuple]:
        """Causal attention of ``x`` [B, T, H] at positions ``q_pos`` [T]."""
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.nq, self.d).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.nkv, self.d).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.nkv, self.d).transpose(1, 2)

        c = cos[q_pos][None, None]
        s = sin[q_pos][None, None]
        q = q * c + _rotate_half(q) * s
        k = k * c + _rotate_half(k) * s

        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        new_cache = (k, v)

        rep = self.nq // self.nkv
        k_full = k.repeat_interleave(rep, dim=1)
        v_full = v.repeat_interleave(rep, dim=1)

        scores = torch.matmul(q, k_full.transpose(2, 3)) / math.sqrt(self.d)
        k_pos = torch.arange(k_full.shape[2], device=x.device)
        masked = k_pos[None, :] > q_pos[:, None]
        scores = scores.masked_fill(masked[None, None], torch.finfo(scores.dtype).min)
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(probs, v_full)
        out = out.transpose(1, 2).reshape(b, t, self.nq * self.d)
        return self.o_proj(out), new_cache

    def forward(self, x, cos, sin, q_pos, cache):
        residual = x
        h, new_cache = self.attention(self.input_layernorm(x), cos, sin, q_pos, cache)
        x = residual + h
        residual = x
        h = self.post_attention_layernorm(x)
        h = self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        return residual + h, new_cache


class OrionReference(nn.Module):
    """Plain-torch Orion causal LM for golden logits."""

    def __init__(self, cfg: SimpleNamespace, dtype: torch.dtype):
        super().__init__()
        self.config = cfg
        self.dtype = dtype
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=dtype)
        self.layers = nn.ModuleList(
            [ReferenceLayer(cfg, dtype) for _ in range(cfg.num_hidden_layers)]
        )
        self.norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, dtype=dtype)
        self.lm_head = nn.Linear(
            cfg.hidden_size, cfg.vocab_size, bias=False, dtype=dtype
        )
        self.cos_table, self.sin_table = reference_rope_tables(cfg)

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: list | None = None,
        cache_position: torch.Tensor | None = None,
        return_dict: bool = True,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> ReferenceOutput:
        t = input_ids.shape[1]
        if cache_position is None:
            past = 0 if past_key_values is None else past_key_values[0][0].shape[2]
            cache_position = torch.arange(past, past + t)
        q_pos = cache_position.to(torch.long)
        cos = self.cos_table.to(self.dtype)
        sin = self.sin_table.to(self.dtype)

        x = self.embed_tokens(input_ids)
        new_caches = []
        for i, layer in enumerate(self.layers):
            cache = None if past_key_values is None else past_key_values[i]
            x, new_cache = layer(x, cos, sin, q_pos, cache)
            new_caches.append(new_cache)
        x = self.norm(x)
        logits = self.lm_head(x).float()
        return ReferenceOutput(logits=logits, past_key_values=new_caches)


def hf_key_to_reference_key(key: str) -> str | None:
    """Map an HF Orion checkpoint key to an ``OrionReference`` state-dict key.

    Return None for a key without a parameter (the RoPE inv_freq buffer).
    """
    if key.endswith(INV_FREQ_SUFFIX):
        return None
    if key == "lm_head.weight":
        return key
    assert key.startswith("model."), f"Unexpected Orion checkpoint key {key}."
    key = key[len("model.") :]
    return key.replace(".self_attn.", ".").replace(".mlp.", ".")


def reference_to_hf_state_dict(model: OrionReference) -> dict[str, torch.Tensor]:
    """Return the state dict of ``model`` under the HF Orion key names.

    It includes the RoPE inv_freq buffers that the released checkpoint has.
    """
    cfg = model.config
    d = cfg.head_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, d, 2).float() / d))
    hf_keys = [
        "lm_head.weight",
        "model.embed_tokens.weight",
        "model.norm.weight",
        "model.norm.bias",
    ]
    out = {}
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}"
        hf_keys += [f"{p}.self_attn.{x}_proj.weight" for x in "qkvo"]
        hf_keys += [f"{p}.mlp.{x}_proj.weight" for x in ("gate", "up", "down")]
        for norm in ("input_layernorm", "post_attention_layernorm"):
            hf_keys += [f"{p}.{norm}.weight", f"{p}.{norm}.bias"]
        out[f"{p}.self_attn.{INV_FREQ_SUFFIX}"] = inv_freq.clone()
    state = model.state_dict()
    for key in hf_keys:
        out[key] = state[hf_key_to_reference_key(key)].clone()
    return out


def load_orion_reference(
    model_checkpoint: str, dtype: torch.dtype, config: Any = None
) -> OrionReference:
    """Load ``OrionReference`` with the checkpoint weights in ``dtype``.

    ``get_cached_reference_goldens`` calls this function (its ``model_loader``)
    once for FP32 and then once for BF16. It frees the FP32 model before it
    loads the BF16 model, so the two are never in memory together.

    Args:
        model_checkpoint: Local checkpoint directory with ``.bin`` shards.
        dtype: The dtype of the returned model.
        config: Unused; the config comes from ``config.json``.

    Returns:
        The model in eval mode.
    """
    cfg = load_reference_config(model_checkpoint)
    with torch.device("meta"):
        model = OrionReference(cfg, dtype)
    expected = set(model.state_dict())
    state = {}
    weight_map = read_weight_index(model_checkpoint)["weight_map"]
    for file_name in sorted(set(weight_map.values())):
        shard = torch.load(
            os.path.join(model_checkpoint, file_name),
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )
        for key, tensor in shard.items():
            ref_key = hf_key_to_reference_key(key)
            if ref_key is not None and ref_key in expected:
                state[ref_key] = tensor.to(dtype)
        del shard
    missing = sorted(expected - set(state))
    assert not missing, f"The Orion reference load did not fill {missing[:4]}."
    model.load_state_dict(state, strict=True, assign=True)
    # The meta-device constructor made the RoPE tables on meta. Make them again.
    model.cos_table, model.sin_table = reference_rope_tables(cfg)
    print(f"[orion] Loaded the PyTorch reference, dtype={dtype}")
    return model.eval()


# =============================================================================
# Tiny checkpoint
# =============================================================================


def tiny_config_dict(**overrides) -> dict:
    """Return the Orion ``config.json`` of the tiny checkpoint."""
    config = copy.deepcopy(PINNED_CONFIG)
    config.update(TINY_OVERRIDES)
    config.update(overrides)
    # The tiny checkpoint ships only the remote config code.
    config["auto_map"] = {"AutoConfig": "configuration_orion.OrionConfig"}
    return config


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny Orion checkpoint in BF16 into ``directory``.

    The layout is the one of the released checkpoint: two
    ``pytorch_model-0000N-of-00002.bin`` shards, ``pytorch_model.bin.index.json``,
    the RoPE inv_freq buffers, and ``config.json`` with the remote config code
    of the pinned revision, so vLLM loads it with ``trust_remote_code=True``
    as it loads the real checkpoint.

    The LayerNorm weights are random around 1 and the biases random around 0,
    so that a missing or a wrong norm weight or bias shows up in the outputs.
    The other weights have a larger scale than the HF init, which gives logits
    with clear margins.
    """
    config_dict = tiny_config_dict(**overrides)
    torch.manual_seed(seed)
    model = OrionReference(reference_config(config_dict), torch.float32)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif "norm" in name:
                param.copy_(0.1 * torch.randn_like(param))
            else:
                param.normal_(0.0, 0.05)
    state = {
        k: (v.to(torch.bfloat16) if not k.endswith(INV_FREQ_SUFFIX) else v)
        for k, v in reference_to_hf_state_dict(model).items()
    }
    # Shard 1: the embedding and layer 0. Shard 2: everything else.
    names = ["pytorch_model-00001-of-00002.bin", "pytorch_model-00002-of-00002.bin"]
    first = {
        k
        for k in state
        if k == "model.embed_tokens.weight" or k.startswith("model.layers.0.")
    }
    shards = [
        {k: v for k, v in state.items() if k in first},
        {k: v for k, v in state.items() if k not in first},
    ]
    weight_map = {}
    for name, shard in zip(names, shards):
        torch.save(shard, os.path.join(directory, name))
        weight_map.update({k: name for k in shard})
    total = sum(v.numel() * v.element_size() for v in state.values())
    with open(os.path.join(directory, BIN_INDEX), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)
    shutil.copy(os.path.join(metadata_path(), "configuration_orion.py"), directory)
    return directory


# =============================================================================
# References of one layer
# =============================================================================


def sample_hidden(sample_idx: int, num_tokens: int, hidden_size: int) -> torch.Tensor:
    """Return a seeded BF16 input of shape [num_tokens, hidden_size]."""
    torch.manual_seed(1000 + sample_idx)
    return torch.randn(num_tokens, hidden_size, dtype=torch.float32).to(torch.bfloat16)


def attention_goldens(checkpoint: str, total_len: int, n_samples: int) -> dict:
    """Run the reference causal attention of layer 0 over ``total_len`` tokens.

    Row t is the reference output of token t, which attends to tokens 0..t.
    """
    cfg = load_reference_config(checkpoint)
    prefix = f"model.layers.{LAYER_IDX}.self_attn."
    names = ["q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight"]
    tensors = read_checkpoint_tensors(checkpoint, [prefix + n for n in names])
    layers = {}
    for dtype in (torch.float32, torch.bfloat16):
        layer = ReferenceLayer(cfg, dtype)
        for n in names:
            module = getattr(layer, n.split(".")[0])
            module.weight.data = tensors[prefix + n].to(dtype)
        layers[dtype] = layer.eval()
    cos, sin = reference_rope_tables(cfg)
    q_pos = torch.arange(total_len)

    out = {"fp32": [], "bf16": []}
    for s in range(n_samples):
        h = sample_hidden(s, total_len, cfg.hidden_size)[None]
        with torch.no_grad():
            o32, _ = layers[torch.float32].attention(h.float(), cos, sin, q_pos, None)
            o16, _ = layers[torch.bfloat16].attention(
                h, cos.to(torch.bfloat16), sin.to(torch.bfloat16), q_pos, None
            )
        out["fp32"].append(o32[0].detach())
        out["bf16"].append(o16[0].detach())
    return out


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
    }


def _load_shards(checkpoint: str, module: nn.Module, mappings: dict) -> None:
    reader = src_module("bin_checkpoint").TorchBinCheckpoint(checkpoint)
    shards = reader.load_sharded(dist.get_rank(), module, mappings, "cpu")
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
    attn = src_module("model").OrionAttention(cfg, layer_idx=LAYER_IDX)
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
    rotary = src_module("model").OrionRotaryEmbedding(src_config(checkpoint))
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
    runs the ``kv_segment_size`` branch of ``OrionAttention.forward_prefill``
    with ``cached_seq_len`` set to the number of earlier tokens, and attends to
    the earlier chunks through the paged KV cache. The last chunk is padded to
    ``SEGMENT_SIZE`` tokens. A padding token has position 0 and the padding
    slot -1, so ``paged_slot_indices`` sends its K/V to the null block. The
    decode steps then read the KV cache that the chunks wrote.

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
