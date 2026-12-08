# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the K2 Horizon (IFM/K2-Horizon-7B) tests.

This file holds the checkpoint helpers, the HuggingFace reference, the
random-weight tiny checkpoint and the component harness that the tests in this
folder share. It sits at the ``test/`` root because ``test/unit`` and
``test/integration`` both import it (``test/conftest.py`` puts this directory
on ``sys.path``). The implementation under ``src/`` is reached through
``_local_src``.

Checkpoint resolution
---------------------
``K2_HORIZON_CHECKPOINT_PATH`` points at a local copy of the pinned revision.
Without it, the integration test downloads the pinned revision (about 18 GB),
and the CPU tests download only the metadata of the pinned revision
(``config.json``, the weight index, the tokenizer files and the remote config
and modeling code, about 21 MB).

HuggingFace reference
---------------------
transformers 5.17 has no ``k2_horizon`` model type. The checkpoint ships its
config and modeling code (``auto_map``), and both run on transformers 5.17,
so the reference is the checkpoint's own ``K2HorizonForCausalLM``, loaded
with ``trust_remote_code=True``. The tiny checkpoint of the CPU tests ships
the same two files, so the CPU tests compare against the same code.

Every function that an ``MPExecutor`` worker calls is a top-level function,
and each test gives it to the worker through ``functools.partial``, so that the
worker pool can pickle it.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

from _local_src import src_module

MODEL_ID = "IFM/K2-Horizon-7B"
# The revision that the tests and the serve example in README.md pin.
HF_REVISION = "4e551ff236eed827690a6804b6d360135347a835"
ARCHITECTURE = "K2HorizonForCausalLM"
CHECKPOINT_ENV = "K2_HORIZON_CHECKPOINT_PATH"

# Ties the cached goldens to the pinned checkpoint revision.
GOLDEN_VARIANT = f"rev_{HF_REVISION[:12]}"

# The remote code files of the checkpoint (``auto_map``).
REMOTE_CONFIG_FILE = "configuration_k2_horizon.py"
REMOTE_MODELING_FILE = "modeling_k2_horizon.py"

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "_name_or_path": "",
    "architectures": ["K2HorizonForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "attention_gate_func": None,
    "auto_map": {
        "AutoConfig": "configuration_k2_horizon.K2HorizonConfig",
        "AutoModel": "modeling_k2_horizon.K2HorizonModel",
        "AutoModelForCausalLM": "modeling_k2_horizon.K2HorizonForCausalLM",
    },
    "bos_token_id": 0,
    "chunk_size_feed_forward": 0,
    "decoder_sparse_step": 1,
    "dtype": "bfloat16",
    "eos_token_id": 1,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "id2label": {"0": "LABEL_0", "1": "LABEL_1"},
    "initializer_range": 0.02,
    "intermediate_size": 12288,
    "is_encoder_decoder": False,
    "label2id": {"LABEL_0": 0, "LABEL_1": 1},
    "layernorm_num_groups": 4,
    "max_position_embeddings": 524288,
    "mlp_only_layers": list(range(36)),
    "model_type": "k2_horizon",
    "moe_gate_bias": False,
    "moe_intermediate_size": 0,
    "mova_num_experts": 0,
    "mova_num_experts_per_tok": 0,
    "norm_topk_prob": True,
    "num_attention_heads": 32,
    "num_experts": 0,
    "num_experts_per_tok": 0,
    "num_hidden_layers": 36,
    "num_key_value_heads": 8,
    "num_shared_experts": 0,
    "output_attentions": False,
    "output_hidden_states": False,
    "output_router_logits": False,
    "pad_token_id": None,
    "problem_type": None,
    "query_key_norm": False,
    "return_dict": True,
    "rms_norm_eps": 1e-06,
    "rope_head_dim": 128,
    "rope_parameters": {"rope_theta": 10000000.0, "rope_type": "default"},
    "router_aux_loss_coef": 0.001,
    "router_scaling_factor": 1.0,
    "router_score_func": "sigmoid",
    "sliding_window": None,
    "tie_word_embeddings": False,
    "transformers_version": "5.4.0",
    "use_cache": True,
    "use_sliding_window": False,
    "vocab_size": 250624,
}

# 9 tensors in each layer (q, k, v, o, gate, up, down, 2 RMSNorms) and 3
# outside the layers (embedding, final RMSNorm, lm_head).
TENSORS_PER_LAYER = 9
TOP_LEVEL_TENSORS = 3
# total_size of model.safetensors.index.json at HF_REVISION.
CHECKPOINT_TOTAL_SIZE = 17998356480
# ``len(tokenizer)``: the tokenizer has a token for each of the vocab_size ids.
TOKENIZER_SIZE = 250624
# ``tokenizer.vocab_size``: the base vocabulary, without the 624 added
# (special) tokens. The plugin's ``create_offline_vllm_generate_fn`` requests
# this many logprobs, so the integration test requests all vocab_size ids
# itself.
TOKENIZER_BASE_VOCAB = 250000

# The tensor-parallel degree of the integration test: 32 query heads and 8 KV
# heads give each rank 4 query heads and 1 KV head.
DEVICE_TP = 8

# The config, the weight index, the tokenizer and the remote code.
_METADATA_PATTERNS = ["*.json", "*.py", "*.jinja"]

# The tiny checkpoint keeps the head geometry of K2-Horizon-7B (32 query
# heads and 8 KV heads of size 128, a full-width RoPE with theta 1e7), the
# 4-group RMSNorm, the dense layers (every layer in mlp_only_layers) and the
# untied LM head. At TP 8 each rank holds 4 query heads and 1 KV head, as
# K2-Horizon-7B has at TP 8; at TP 2 each rank holds 16 query heads and 4 KV
# heads. The hidden size is a multiple of 256, so that the decode kernels can
# also split hidden / 128 over the 2 physical cores of a logical NeuronCore at
# LNC 2.
TINY_OVERRIDES = {
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_hidden_layers": 2,
    "mlp_only_layers": [0, 1],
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

    The directory holds ``config.json``, ``model.safetensors.index.json``, the
    tokenizer files and the remote code, and possibly the weights. Without
    ``K2_HORIZON_CHECKPOINT_PATH``, download those files (about 21 MB) from the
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

    The integration test uses this: ``K2_HORIZON_CHECKPOINT_PATH`` if set,
    otherwise the pinned revision from the HuggingFace hub (about 18 GB).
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
    """Load the checkpoint tokenizer."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def src_config(checkpoint: str):
    """Return the ``K2HorizonConfig`` of ``src/config.py`` for a checkpoint."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    config_cls = src_module("config").K2HorizonConfig
    return config_cls.from_configs(
        str(Path(checkpoint) / "config.json"), NeuronConfig()
    )


# =============================================================================
# HuggingFace reference (the checkpoint's remote modeling code)
# =============================================================================


def remote_module(checkpoint: str):
    """Return the remote ``modeling_k2_horizon`` module of a checkpoint directory."""
    import sys

    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    cls = get_class_from_dynamic_module(
        "modeling_k2_horizon.K2HorizonForCausalLM", checkpoint
    )
    return sys.modules[cls.__module__]


def remote_reference_loader(
    model_checkpoint: str, dtype: torch.dtype, config=None
) -> nn.Module:
    """Load the remote ``K2HorizonForCausalLM`` of a checkpoint on CPU.

    The same load as the plugin's default golden loader: SDPA attention,
    ``trust_remote_code=True``, then a cast to ``dtype``.
    """
    from transformers import AutoModelForCausalLM

    kwargs = {"dtype": torch.bfloat16, "trust_remote_code": True}
    if config is not None:
        kwargs["config"] = config
    model = AutoModelForCausalLM.from_pretrained(
        model_checkpoint, attn_implementation="sdpa", **kwargs
    )
    if dtype != torch.bfloat16:
        model = model.to(dtype)
    model.eval()
    return model


# =============================================================================
# Tiny checkpoint
# =============================================================================


def tiny_config_dict(**overrides) -> dict:
    """Return the K2 Horizon ``config.json`` of the tiny checkpoint."""
    config = copy.deepcopy(PINNED_CONFIG)
    config.update(TINY_OVERRIDES)
    config.update(overrides)
    return config


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny K2 Horizon checkpoint in BF16 into ``directory``.

    The model is the remote ``K2HorizonForCausalLM`` of the pinned revision,
    and the directory gets its config and modeling code, so vLLM and the HF
    reference load it with ``trust_remote_code=True`` as they load the real
    checkpoint.

    The RMSNorm weights are random around 1, so that a missing or a wrong norm
    weight shows up in the outputs. The other weights have a larger scale than
    the HF init, which gives logits with clear margins.
    """
    metadata = metadata_path()
    config_dict = tiny_config_dict(**overrides)
    for name in (REMOTE_CONFIG_FILE, REMOTE_MODELING_FILE):
        shutil.copy(os.path.join(metadata, name), directory)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)

    config = load_remote_config(directory)
    model_cls = remote_module(directory).K2HorizonForCausalLM
    torch.manual_seed(seed)
    model = model_cls(config)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            else:
                param.normal_(0.0, 0.05)
    model.to(torch.bfloat16).save_pretrained(directory)
    # save_pretrained rewrites config.json; keep the plain checkpoint layout.
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)
    return directory


# =============================================================================
# HuggingFace references of one layer
# =============================================================================


def sample_hidden(sample_idx: int, num_tokens: int, hidden_size: int) -> torch.Tensor:
    """Return a seeded BF16 input of shape [num_tokens, hidden_size]."""
    torch.manual_seed(1000 + sample_idx)
    return torch.randn(num_tokens, hidden_size, dtype=torch.float32).to(torch.bfloat16)


def attention_goldens(checkpoint: str, total_len: int, n_samples: int) -> dict:
    """Run the remote HF causal attention of layer 0 over ``total_len`` tokens.

    Row t is the reference output of token t, which attends to tokens 0..t.
    """
    remote = remote_module(checkpoint)
    hf_cfg = load_remote_config(checkpoint)
    hf_cfg._attn_implementation = "eager"
    hf_attn = remote.K2HorizonAttention(hf_cfg, LAYER_IDX)
    prefix = f"model.layers.{LAYER_IDX}.self_attn."
    names = ["q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight"]
    tensors = read_checkpoint_tensors(checkpoint, [prefix + n for n in names])
    hf_attn.load_state_dict({n: tensors[prefix + n] for n in names}, strict=True)
    hf_attn = hf_attn.to(torch.bfloat16).eval()
    hf_attn_fp32 = copy.deepcopy(hf_attn).float()
    rotary = remote.K2HorizonRotaryEmbedding(hf_cfg)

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
    }


def _load_shards(checkpoint: str, module: nn.Module, mappings: dict) -> None:
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    shards = SafetensorsCheckpoint(checkpoint, None).load_sharded(
        dist.get_rank(), dist.get_world_size(), module, mappings, "cpu"
    )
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
    attn = src_module("model").K2HorizonAttention(cfg, layer_idx=LAYER_IDX)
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
    rotary = src_module("model").K2HorizonRotaryEmbedding(src_config(checkpoint))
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
    runs the ``kv_segment_size`` branch of ``K2HorizonAttention.forward_prefill``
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
