# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared constants and helpers for the StableLM (stabilityai/stablelm-3b-4e1t) tests.

It sits at the ``test/`` root because ``test/unit`` and ``test/integration``
both import it (``test/conftest.py`` puts this directory on ``sys.path``). The
implementation under ``src/`` is reached through ``test/_local_src.py``.

The helpers give:

- The pinned checkpoint (``MODEL_ID`` at ``HF_REVISION``) and its geometry.
  ``STABLELM_CHECKPOINT_PATH`` points at a local copy.
- Random-weight tiny checkpoints, so the CPU tests need no download. Both keep
  head_dim 80, the 0.25 rotary factor (rotary dim 20) and the LayerNorm with a
  bias. ``TINY_OVERRIDES`` is small (hidden 1280, 16 heads) and runs at TP 2.
  ``WIDE_OVERRIDES`` keeps the widths of the real model (hidden 2560, 32
  heads, intermediate 6912), so at TP 1 it calls the prefill QKV, O proj and
  MLP ops on the same chunks as the real model at TP 1.
- Independent HuggingFace references for layer 0 (attention and MLP). They
  come from the HF ``StableLm`` modules and the checkpoint tensors only. They
  do not use the code under ``src/``.
- Picklable ``model_load`` functions for ``MPExecutor``, the attention metadata
  of a prefill step and of a decode step, and ``run_*`` functions that return
  the FP32 HF, the BF16 HF and the Neuron-implementation outputs of one
  component for a three-way comparison.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import sys
from functools import partial
from pathlib import Path
from types import ModuleType

import torch
import torch.distributed as dist

MODEL_ID = "stabilityai/stablelm-3b-4e1t"
# Revision of the checkpoint that the tests validate. The golden cache key of
# the integration test includes it, so another revision cannot reuse a stale
# golden.
HF_REVISION = "fa4a6a92fca83c3b4223a3c9bf792887090ebfba"
CHECKPOINT_ENV = "STABLELM_CHECKPOINT_PATH"
ARCHITECTURE = "StableLmForCausalLM"

# 32 query heads and 32 KV heads. TP 1 keeps all 32 of each on one rank. TP 1
# is the tensor-parallel size of the integration test, on one trn2.48xlarge.
TP_SIZE = 1
# LNC 1, the default of vLLM Neuron 0.32.0.1.3.0, set explicitly by the
# integration test and the serve command: the rank of TP 1 is one physical
# NeuronCore with 12 GiB of HBM. The BF16 weights take about 5.2 GiB. The
# default KV budget of vLLM Neuron is the smaller of (HBM x 0.92 - weights) and
# 30% of (HBM x 0.92), about 3.3 GiB here. At 320 KiB per token that holds
# about 10,800 tokens, more than the 4 x 2,048 tokens of the batch-4 case.
LOGICAL_NC_CONFIG = 1

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": ["StableLmForCausalLM"],
    "bos_token_id": 0,
    "eos_token_id": 0,
    "hidden_act": "silu",
    "hidden_size": 2560,
    "initializer_range": 0.02,
    "intermediate_size": 6912,
    "max_position_embeddings": 4096,
    "model_type": "stablelm",
    "layer_norm_eps": 1e-05,
    "num_attention_heads": 32,
    "num_hidden_layers": 32,
    "num_key_value_heads": 32,
    "partial_rotary_factor": 0.25,
    "rope_theta": 10000,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.38.0",
    "use_cache": True,
    "use_qkv_bias": False,
    "vocab_size": 50304,
}

# Geometry of the pinned checkpoint (from PINNED_CONFIG).
HIDDEN_SIZE = 2560
INTERMEDIATE_SIZE = 6912
NUM_LAYERS = 32
NUM_HEADS = 32
NUM_KV_HEADS = 32
HEAD_DIM = 80
ROTARY_DIM = 20
# The decode kernel takes a 32-aligned rotary half, so the rotary width of
# the kernel layout is 64 (see src/model.py).
KERNEL_ROTARY_DIM = 64
VOCAB_SIZE = 50304
# 11 tensors in each layer (q, k, v, o, gate, up, down, 2 LayerNorms with a
# weight and a bias) and 4 outside the layers (embedding, final LayerNorm
# weight and bias, lm_head).
TENSORS_PER_LAYER = 11
TOP_LEVEL_TENSORS = 4
NUM_CHECKPOINT_TENSORS = TOP_LEVEL_TENSORS + TENSORS_PER_LAYER * NUM_LAYERS

# Small tiny checkpoint: 16 heads of size 80, run at TP 2 (8 heads per rank).
TINY_OVERRIDES = {
    "hidden_size": 1280,
    "intermediate_size": 1728,
    "num_hidden_layers": 2,
    "num_attention_heads": 16,
    "num_key_value_heads": 16,
    "vocab_size": 512,
}
TINY_TP = 2

# Wide tiny checkpoint: the widths of the real model with 2 layers and a small
# vocabulary, run at TP 1.
WIDE_OVERRIDES = {
    "num_hidden_layers": 2,
    "vocab_size": 512,
}
WIDE_TP = 1

LAYER_IDX = 0
BLOCK_SIZE = 32
# gen_attention_decode_mask needs a context (block table width x block size)
# that is a multiple of LNC x 128: at LNC 2 the decode kernel splits the
# context over the two physical cores. A multiple of 2 x 128 = 256 tokens
# suits LNC 1 and LNC 2, so the decode tests run the same context whatever
# NEURON_LOGICAL_NC_CONFIG the environment sets.
_P_MAX = 128
_MAX_LNC = 2
_CONTEXT_ALIGNMENT = _MAX_LNC * _P_MAX
COLLECT_TIMEOUT_S = 3600.0

_LOCAL_SRC_NAME = "contrib_stablelm_local_src"


# =============================================================================
# The src/ package
# =============================================================================


def local_src() -> ModuleType:
    """Return ``test/_local_src.py``, loaded by file location under a unique name.

    A plain ``import _local_src`` would resolve to whichever contrib model
    pytest collected first, so the helper is loaded under a name that is unique
    to this model.
    """
    if _LOCAL_SRC_NAME not in sys.modules:
        path = Path(__file__).resolve().parent / "_local_src.py"
        spec = importlib.util.spec_from_file_location(_LOCAL_SRC_NAME, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[_LOCAL_SRC_NAME] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[_LOCAL_SRC_NAME]
            raise
    return sys.modules[_LOCAL_SRC_NAME]


def src_package() -> ModuleType:
    """Return this model's ``src`` package."""
    return local_src().src_package()


def src_module(name: str) -> ModuleType:
    """Return a module of this model's ``src`` package, for example ``"model"``."""
    return local_src().src_module(name)


# =============================================================================
# Checkpoints
# =============================================================================


def local_checkpoint() -> str | None:
    """Return the directory in ``STABLELM_CHECKPOINT_PATH``, or None if unset."""
    path = os.environ.get(CHECKPOINT_ENV)
    if not path:
        return None
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise FileNotFoundError(
            f"{CHECKPOINT_ENV}={path!r} has no config.json. Set "
            f"{CHECKPOINT_ENV} to a directory with the checkpoint."
        )
    return path


def resolve_checkpoint() -> str:
    """Return the local directory of the pinned checkpoint.

    ``STABLELM_CHECKPOINT_PATH`` points at a checkpoint that is already on
    disk. Without it, download the pinned revision from the HuggingFace Hub
    (about 5.6 GB).
    """
    path = local_checkpoint()
    if path is not None:
        return path

    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=HF_REVISION)


def write_pinned_config(directory: str) -> str:
    """Write ``PINNED_CONFIG`` as ``config.json`` into ``directory``."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(PINNED_CONFIG, f, indent=2)
    return directory


def tiny_hf_config(overrides: dict):
    """Return the HF ``StableLmConfig`` of a tiny checkpoint."""
    from transformers import StableLmConfig as HFStableLmConfig

    values = {
        k: v
        for k, v in PINNED_CONFIG.items()
        if k not in ("architectures", "model_type", "transformers_version")
    }
    values.update(overrides)
    config = HFStableLmConfig(**values)
    config.architectures = [ARCHITECTURE]
    return config


def make_tiny_checkpoint(directory: str, overrides: dict, seed: int = 42) -> str:
    """Save a random-weight tiny StableLM checkpoint in BF16 into ``directory``.

    The LayerNorm weights and biases are random too, so that a missing bias
    or a wrong norm shows up in the outputs.
    """
    from transformers import StableLmForCausalLM as HFStableLmForCausalLM

    torch.manual_seed(seed)
    model = HFStableLmForCausalLM(tiny_hf_config(overrides))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "layernorm" in name or name.startswith("model.norm."):
                if name.endswith(".weight"):
                    param.copy_(1.0 + 0.1 * torch.randn_like(param))
                else:
                    param.copy_(0.1 * torch.randn_like(param))
    model.to(torch.bfloat16).save_pretrained(directory)
    return directory


def load_hf_config(checkpoint: str):
    """Load the HF config with the eager attention implementation."""
    from transformers import AutoConfig

    hf_config = AutoConfig.from_pretrained(checkpoint)
    hf_config._attn_implementation = "eager"
    return hf_config


def checkpoint_weight_map(checkpoint: str) -> dict[str, str]:
    """Return ``{tensor name: safetensors file}`` for a checkpoint directory."""
    from safetensors import safe_open

    index = os.path.join(checkpoint, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as f:
            return json.load(f)["weight_map"]
    with safe_open(
        os.path.join(checkpoint, "model.safetensors"), framework="pt", device="cpu"
    ) as f:
        return {name: "model.safetensors" for name in f.keys()}


def read_checkpoint_tensors(checkpoint: str, names: list[str]) -> dict:
    """Read the named tensors from the checkpoint, without the model's loaders."""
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


class FakeTPGroup:
    """Give the TP size and the rank without a process group."""

    def __init__(self, world_size: int, rank: int):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_group = None


def patch_tp_group(monkeypatch, world_size: int, rank: int) -> None:
    """Make ``get_tp_group()`` in ``src/model.py`` return a fake TP group."""
    monkeypatch.setattr(
        src_module("model"), "get_tp_group", lambda: FakeTPGroup(world_size, rank)
    )


# =============================================================================
# HuggingFace references
# =============================================================================


def load_hf_attention(checkpoint: str, layer_idx: int, dtype: torch.dtype):
    """Build the HF StableLmAttention for one layer with the checkpoint weights."""
    from transformers.models.stablelm.modeling_stablelm import (
        StableLmAttention as HFAttention,
    )

    hf_config = load_hf_config(checkpoint)
    prefix = f"model.layers.{layer_idx}.self_attn"
    names = [f"{prefix}.{p}_proj.weight" for p in ("q", "k", "v", "o")]
    tensors = read_checkpoint_tensors(checkpoint, names)
    attn = HFAttention(hf_config, layer_idx=layer_idx)
    attn.load_state_dict(
        {k.replace(f"{prefix}.", ""): v for k, v in tensors.items()}, strict=True
    )
    return attn.to(dtype).eval()


def load_hf_mlp(checkpoint: str, layer_idx: int, dtype: torch.dtype):
    """Build the HF StableLmMLP for one layer with the checkpoint weights."""
    from transformers.models.stablelm.modeling_stablelm import StableLmMLP as HFMLP

    hf_config = load_hf_config(checkpoint)
    prefix = f"model.layers.{layer_idx}.mlp"
    names = [f"{prefix}.{p}_proj.weight" for p in ("gate", "up", "down")]
    tensors = read_checkpoint_tensors(checkpoint, names)
    mlp = HFMLP(hf_config)
    mlp.load_state_dict(
        {k.replace(f"{prefix}.", ""): v for k, v in tensors.items()}, strict=True
    )
    return mlp.to(dtype).eval()


def hf_rotary(checkpoint: str):
    """Return the HF partial-RoPE module for this checkpoint."""
    from transformers.models.stablelm.modeling_stablelm import (
        StableLmRotaryEmbedding as HFRotaryEmbedding,
    )

    return HFRotaryEmbedding(config=load_hf_config(checkpoint))


def _causal_mask(seq_len: int) -> torch.Tensor:
    return torch.triu(
        torch.full((seq_len, seq_len), torch.finfo(torch.float32).min), diagonal=1
    )[None, None]


def hf_attention_prefill(checkpoint, hidden, cache_bf16=None, cache_fp32=None):
    """Run the HF attention prefill in BF16 and FP32. Return (bf16, fp32)."""
    seq_len = hidden.shape[1]
    hf_attn = load_hf_attention(checkpoint, LAYER_IDX, torch.bfloat16)
    hf_attn_fp32 = copy.deepcopy(hf_attn).float()
    positions = torch.arange(seq_len, dtype=torch.int64)[None]
    mask = _causal_mask(seq_len)
    with torch.no_grad():
        pe = hf_rotary(checkpoint)(hidden, positions)
        out_bf16, _ = hf_attn(
            hidden,
            attention_mask=mask.to(torch.bfloat16),
            position_ids=positions,
            past_key_values=cache_bf16,
            position_embeddings=pe,
        )
        out_fp32, _ = hf_attn_fp32(
            hidden.float(),
            attention_mask=mask,
            position_ids=positions,
            past_key_values=cache_fp32,
            position_embeddings=(pe[0].float(), pe[1].float()),
        )
    return out_bf16[0], out_fp32[0]


def hf_attention_decode(checkpoint, hidden, pos, cache, dtype):
    """Run one HF attention decode step against a filled DynamicCache."""
    hf_attn = load_hf_attention(checkpoint, LAYER_IDX, dtype)
    positions = torch.tensor([[pos]], dtype=torch.int64)
    with torch.no_grad():
        pe = hf_rotary(checkpoint)(hidden.to(dtype), positions)
        out, _ = hf_attn(
            hidden.to(dtype),
            attention_mask=None,
            position_ids=positions,
            past_key_values=cache,
            position_embeddings=pe,
        )
    return out[0]


# =============================================================================
# The implementation in src/, on MPExecutor ranks (CPU mode)
# =============================================================================


def table_blocks_for(total_tokens: int) -> int:
    """Return the block table width for ``total_tokens``.

    The width is a multiple of 8, so the context (width x 32) is a multiple of
    256, as ``gen_attention_decode_mask`` requires at LNC 1 and LNC 2. For
    example, 257 tokens take 9 blocks, padded to 16 (a 512-token context).
    """
    blocks = -(-total_tokens // BLOCK_SIZE)
    per_tile = _CONTEXT_ALIGNMENT // BLOCK_SIZE
    return -(-blocks // per_tile) * per_tile


def attn_metadata(
    slot_mapping: torch.Tensor, table_blocks: int, max_query_len: int
) -> dict:
    """Return the attention metadata of one step for layer ``LAYER_IDX``.

    Block 0 is the null block of the cache, as in the vLLM scheduler. The
    sequence uses blocks 1 to ``table_blocks``, so token ``t`` of the sequence
    is in slot ``BLOCK_SIZE + t``.
    """
    return {
        f"layers.{LAYER_IDX}.self_attn": {
            "max_query_len": max_query_len,
            "decode_token_threshold": 1,
            "slot_mapping": slot_mapping,
            "block_size": BLOCK_SIZE,
            "block_table_tensor": torch.arange(1, table_blocks + 1, dtype=torch.int32)[
                None
            ],
            "cached_seq_len": None,
            "kv_segment_size": None,
        }
    }


def attention_mappings(layer_idx: int) -> dict:
    """Return the checkpoint mappings for one StableLmAttention module."""
    prefix = f"model.layers.{layer_idx}.self_attn"
    return {
        "qkv_proj_weight": [
            f"{prefix}.q_proj.weight",
            f"{prefix}.k_proj.weight",
            f"{prefix}.v_proj.weight",
        ],
        "o_proj_weight": f"{prefix}.o_proj.weight",
    }


def mlp_mappings(layer_idx: int) -> dict:
    """Return the checkpoint mappings for one StableLmMLP module."""
    prefix = f"model.layers.{layer_idx}.mlp"
    return {
        "gate_proj_weight": f"{prefix}.gate_proj.weight",
        "up_proj_weight": f"{prefix}.up_proj.weight",
        "down_proj_weight": f"{prefix}.down_proj.weight",
    }


def impl_config(checkpoint: str):
    """Return the ``StableLmConfig`` of ``src/`` for a checkpoint."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    config_cls = src_module("config").StableLmConfig
    return config_cls.from_configs(load_hf_config(checkpoint), NeuronConfig())


def impl_rope(checkpoint: str, positions: torch.Tensor):
    """Return the cos/sin tables (BF16) of ``src/`` for ``positions``."""
    model_module = src_module("model")
    config = impl_config(checkpoint)
    rotary = model_module.StableLmRotaryEmbedding(
        config, model_module.kernel_rotary_dim_for(config.head_dim, config.rotary_dim)
    )
    return rotary(positions, device=torch.device("cpu"), dtype=torch.bfloat16)


def attention_load(checkpoint: str, prefill_len: int, num_blocks: int, device: str):
    """Top-level picklable model load: one StableLmAttention for this rank.

    The forward takes a ``phase``. In the prefill phase each rank gets its
    sequence-parallel slice of the prompt. The decode phase uses the full input.
    """
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    attention_cls = src_module("model").StableLmAttention
    rank = dist.get_rank()
    ws = dist.get_world_size()
    attn = attention_cls(impl_config(checkpoint), layer_idx=LAYER_IDX)
    sd = (
        SafetensorsCheckpoint(checkpoint, None)
        .load_sharded_pipelined(
            rank, ws, attn, attention_mappings(LAYER_IDX), torch.device(device)
        )
        .state_dict
    )
    attn.load_state_dict(sd, strict=False, assign=True)

    nkh = attn.num_key_value_heads_per_rank
    cache_shape = (num_blocks, nkh, BLOCK_SIZE, attn.head_dim)
    attn.k_cache = torch.zeros(cache_shape, dtype=torch.bfloat16, device=device)
    attn.v_cache = torch.zeros(cache_shape, dtype=torch.bfloat16, device=device)

    per_rank = prefill_len // ws
    original_forward = attn.forward

    def wrapped_forward(
        hidden_states, positions, position_embeddings, attn_metadata, phase
    ):
        if phase == "prefill":
            start = rank * per_rank
            hidden_states = hidden_states[start : start + per_rank]
        return original_forward(
            hidden_states, positions, position_embeddings, attn_metadata
        )

    attn.forward = wrapped_forward
    return attn


def mlp_load(checkpoint: str, num_tokens: int, device: str):
    """Top-level picklable model load: one StableLmMLP for this rank."""
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    mlp_cls = src_module("model").StableLmMLP
    rank = dist.get_rank()
    ws = dist.get_world_size()
    mlp = mlp_cls(impl_config(checkpoint))
    sd = (
        SafetensorsCheckpoint(checkpoint, None)
        .load_sharded_pipelined(
            rank, ws, mlp, mlp_mappings(LAYER_IDX), torch.device(device)
        )
        .state_dict
    )
    mlp.load_state_dict(sd, strict=False, assign=True)

    per_rank = num_tokens // ws
    original_forward = mlp.forward

    def wrapped_forward(hidden_states, phase):
        is_prefill = phase == "prefill"
        if is_prefill:
            start = rank * per_rank
            hidden_states = hidden_states[start : start + per_rank]
        return original_forward(hidden_states, is_prefill=is_prefill)

    mlp.forward = wrapped_forward
    return mlp


def _executor(model_load, world_size: int):
    from vllm_neuron.utils.executor import MPExecutor

    return MPExecutor(
        world_size=world_size,
        model_load=partial(model_load, device="cpu"),
        device="cpu",
    )


def _assert_ranks_equal(outputs: list[torch.Tensor], name: str) -> None:
    from vllm_neuron.accuracy.testing import assert_close

    for i in range(1, len(outputs)):
        assert_close(outputs[i], outputs[0], name=f"{name}/rank_{i}")


def run_attention_prefill(checkpoint: str, world_size: int, seq_len: int, seed: int):
    """Run the attention prefill on all ranks.

    Returns:
        ``(fp32 HF, bf16 HF, implementation)`` outputs, each ``[seq_len, hidden]``.
    """
    torch.manual_seed(seed)
    hidden_size = load_hf_config(checkpoint).hidden_size
    table_blocks = table_blocks_for(seq_len)
    hidden = torch.randn(1, seq_len, hidden_size, dtype=torch.bfloat16)
    positions = torch.arange(seq_len, dtype=torch.int64)

    ref_bf16, ref_fp32 = hf_attention_prefill(checkpoint, hidden)

    executor = _executor(
        partial(
            attention_load,
            checkpoint=checkpoint,
            prefill_len=seq_len,
            num_blocks=table_blocks + 1,
        ),
        world_size,
    )
    executor.dispatch(
        hidden[0],
        positions,
        impl_rope(checkpoint, positions),
        attn_metadata(positions + BLOCK_SIZE, table_blocks, seq_len),
        "prefill",
    )
    outputs = executor.collect(timeout=COLLECT_TIMEOUT_S)
    actual = torch.cat([torch.as_tensor(o).cpu() for o in outputs], dim=0)
    return ref_fp32, ref_bf16, actual


def run_attention_prefill_to_decode(
    checkpoint: str, world_size: int, prefill_len: int, seed: int
):
    """Run a prefill that fills the paged KV cache, then one decode step.

    The HF reference fills a ``DynamicCache`` with the same prompt and runs one
    decode step against it.

    Returns:
        ``(fp32 HF, bf16 HF, implementation)`` decode outputs, each ``[1, hidden]``.
    """
    from transformers import DynamicCache

    torch.manual_seed(seed)
    hidden_size = load_hf_config(checkpoint).hidden_size
    table_blocks = table_blocks_for(prefill_len + 1)
    prompt = torch.randn(1, prefill_len, hidden_size, dtype=torch.bfloat16)
    decode_hidden = torch.randn(1, 1, hidden_size, dtype=torch.bfloat16)

    cache_bf16, cache_fp32 = DynamicCache(), DynamicCache()
    hf_attention_prefill(checkpoint, prompt, cache_bf16, cache_fp32)
    ref_bf16 = hf_attention_decode(
        checkpoint, decode_hidden, prefill_len, cache_bf16, torch.bfloat16
    )
    ref_fp32 = hf_attention_decode(
        checkpoint, decode_hidden, prefill_len, cache_fp32, torch.float32
    )

    executor = _executor(
        partial(
            attention_load,
            checkpoint=checkpoint,
            prefill_len=prefill_len,
            num_blocks=table_blocks + 1,
        ),
        world_size,
    )
    prefill_positions = torch.arange(prefill_len, dtype=torch.int64)
    executor.dispatch(
        prompt[0],
        prefill_positions,
        impl_rope(checkpoint, prefill_positions),
        attn_metadata(prefill_positions + BLOCK_SIZE, table_blocks, prefill_len),
        "prefill",
    )
    executor.collect(timeout=COLLECT_TIMEOUT_S)

    decode_positions = torch.tensor([prefill_len], dtype=torch.int64)
    executor.dispatch(
        decode_hidden[0],
        decode_positions,
        impl_rope(checkpoint, decode_positions),
        attn_metadata(decode_positions + BLOCK_SIZE, table_blocks, 1),
        "decode",
    )
    outputs = [
        torch.as_tensor(o).cpu() for o in executor.collect(timeout=COLLECT_TIMEOUT_S)
    ]
    # The all-reduce gives the same decode output on each rank.
    _assert_ranks_equal(outputs, "attention_decode")
    return ref_fp32, ref_bf16, outputs[0].reshape(ref_bf16.shape)


def run_mlp(checkpoint: str, world_size: int, phase: str, num_tokens: int, seed: int):
    """Run the MLP on all ranks for the prefill or the decode phase.

    Returns:
        ``(fp32 HF, bf16 HF, implementation)`` outputs, each ``[num_tokens, hidden]``.
    """
    torch.manual_seed(seed)
    hidden_size = load_hf_config(checkpoint).hidden_size
    hidden = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16)

    hf_mlp = load_hf_mlp(checkpoint, LAYER_IDX, torch.bfloat16)
    hf_mlp_fp32 = copy.deepcopy(hf_mlp).float()
    with torch.no_grad():
        ref_bf16 = hf_mlp(hidden)
        ref_fp32 = hf_mlp_fp32(hidden.float())

    executor = _executor(
        partial(mlp_load, checkpoint=checkpoint, num_tokens=num_tokens), world_size
    )
    executor.dispatch(hidden, phase)
    outputs = [
        torch.as_tensor(o).cpu() for o in executor.collect(timeout=COLLECT_TIMEOUT_S)
    ]
    if phase == "prefill":
        actual = torch.cat(outputs, dim=0)
    else:
        _assert_ranks_equal(outputs, "mlp_decode")
        actual = outputs[0].reshape(ref_bf16.shape)
    return ref_fp32, ref_bf16, actual
