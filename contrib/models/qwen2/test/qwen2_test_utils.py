# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Qwen2 (Qwen2-7B-Instruct) contrib tests.

- The pinned ``config.json`` of ``Qwen/Qwen2-7B-Instruct``, so that the config
  and mapping tests need no download.
- A random-weight tiny checkpoint that keeps the Qwen2-specific paths: the
  Q/K/V biases, default RoPE with theta 1e6, head_dim 128, the SiLU gated MLP
  with the real intermediate size (18944) and an untied ``lm_head``. Its 4 KV
  heads give 1 KV head on each rank at TP 4 (the decode path of the
  integration test) and 2 at TP 2 (the per-head decode path), as
  Qwen2-7B-Instruct has. With the real intermediate size, each rank splits
  its MLP columns into the chunks of the real model: 2432 and 2304 at TP 4,
  3200, 3200 and 3072 at TP 2.
- The component harness: the layer-0 attention and MLP of the code under
  ``src/`` run on ``MPExecutor`` CPU ranks, and the HuggingFace
  ``transformers.models.qwen2`` modules give the reference. The HF modules
  are independent of the Neuron code. The attention runs a single-step
  prefill and decode steps (``run_attention``), or a prefill in segments of
  ``SEGMENT_SIZE`` tokens and decode steps (``run_segmented_attention``).

Every function that a worker calls is a top-level function, and each test
gives it to ``MPExecutor`` through ``functools.partial``, so that the worker
pool can pickle it.
"""

import copy
import json
import os
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

from _local_src import src_module

MODEL_ID = "Qwen/Qwen2-7B-Instruct"
HF_REVISION = "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
CHECKPOINT_ENV = "QWEN2_CHECKPOINT_PATH"
ARCHITECTURE = "Qwen2ForCausalLM"

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": ["Qwen2ForCausalLM"],
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "eos_token_id": 151645,
    "hidden_act": "silu",
    "hidden_size": 3584,
    "initializer_range": 0.02,
    "intermediate_size": 18944,
    "max_position_embeddings": 32768,
    "max_window_layers": 28,
    "model_type": "qwen2",
    "num_attention_heads": 28,
    "num_hidden_layers": 28,
    "num_key_value_heads": 4,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000.0,
    "sliding_window": 131072,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.41.2",
    "use_cache": True,
    "use_sliding_window": False,
    "vocab_size": 152064,
}

# 12 tensors in each layer (q, k and v with a weight and a bias, o, gate, up,
# down, 2 RMSNorms) and 3 outside the layers (embedding, final RMSNorm,
# lm_head).
TENSORS_PER_LAYER = 12
TOP_LEVEL_TENSORS = 3

# The tensor-parallel degree of the integration test. Qwen2-7B-Instruct has
# 28 Q heads and 4 KV heads, so each rank holds 7 Q heads and 1 KV head.
DEVICE_TP = 4

# The tiny checkpoint keeps head_dim 128, the Q/K/V biases, the real MLP
# intermediate size and, at TP 2, 2 KV heads on each rank (1 at TP 4). The
# vocab (512) is a multiple of both TP sizes, as 152064 is.
TINY_OVERRIDES = {
    "hidden_size": 1024,
    "intermediate_size": 18944,
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "max_window_layers": 2,
    "vocab_size": 512,
    # The real ids (151643, 151645) are outside the tiny vocabulary.
    "bos_token_id": 510,
    "eos_token_id": 511,
}
TINY_TP = 2
# Q, K and V biases of the tiny checkpoint: random, and larger than the
# weights, so that a missing or misplaced bias changes the outputs clearly.
TINY_BIAS_STD = 0.5

LAYER_IDX = 0
LAYER_NAME = f"layers.{LAYER_IDX}.self_attn"
BLOCK_SIZE = 32
# The attention mask of the decode path needs num_blocks * BLOCK_SIZE to be a
# multiple of 128, and the decode kernel needs num_blocks to be a multiple of
# LNC * 128 (256 at LNC 2). The CPU tests use the same 256 blocks.
NUM_BLOCKS = 256
# Segmented prefill: the smallest KV segment size of the segmented-attention
# kernel. Each prefill chunk has this many tokens (padded), and the chunk
# attends to the earlier chunks through the KV cache.
SEGMENT_SIZE = 512
# The model runner keeps cache block 0 as a null block: padding tokens write
# their K/V there, and no sequence reads it. The segmented-prefill runner uses
# the same layout, so sequence block i is cache block i + 1.
NULL_BLOCK = 0
COLLECT_TIMEOUT_S = 3600.0


# =============================================================================
# Checkpoints
# =============================================================================


def resolve_checkpoint() -> str:
    """Return the local directory of the pinned Qwen2-7B-Instruct checkpoint.

    ``QWEN2_CHECKPOINT_PATH`` points at a checkpoint that is already on disk.
    Without it, download the pinned revision from the HuggingFace hub (about
    15 GB).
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
        allow_patterns=["*.json", "*.safetensors", "merges.txt"],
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
    """Return the HF ``Qwen2Config`` of the tiny checkpoint."""
    from transformers import Qwen2Config as HFQwen2Config

    values = {
        k: v
        for k, v in PINNED_CONFIG.items()
        if k not in ("architectures", "model_type", "transformers_version")
    }
    values.update(TINY_OVERRIDES)
    values.update(overrides)
    config = HFQwen2Config(**values)
    config.architectures = [ARCHITECTURE]
    return config


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny Qwen2 checkpoint in BF16 into ``directory``.

    The RMSNorm weights are random around 1, so that a missing or a wrong norm
    weight shows up in the outputs. The Q/K/V biases have the scale
    ``TINY_BIAS_STD``. The other weights have a larger scale than the HF init,
    which gives logits with clear margins.
    """
    from transformers import Qwen2ForCausalLM as HFQwen2ForCausalLM

    torch.manual_seed(seed)
    model = HFQwen2ForCausalLM(tiny_hf_config(**overrides))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif name.endswith(".bias"):
                param.normal_(0.0, TINY_BIAS_STD)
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


def src_config(checkpoint: str):
    """Return the ``Qwen2Config`` of ``src/config.py`` for a checkpoint."""
    from vllm_neuron.model.neuron_config import NeuronConfig

    config_cls = src_module("config").Qwen2Config
    return config_cls.from_configs(load_hf_config(checkpoint), NeuronConfig())


# =============================================================================
# HuggingFace references
# =============================================================================


def sample_hidden(sample_idx: int, num_tokens: int, hidden_size: int) -> torch.Tensor:
    """Return a seeded BF16 input of shape [num_tokens, hidden_size]."""
    torch.manual_seed(1000 + sample_idx)
    return torch.randn(num_tokens, hidden_size, dtype=torch.float32).to(torch.bfloat16)


_ATTENTION_TENSORS = [
    "q_proj.weight",
    "q_proj.bias",
    "k_proj.weight",
    "k_proj.bias",
    "v_proj.weight",
    "v_proj.bias",
    "o_proj.weight",
]
_MLP_TENSORS = ["gate_proj.weight", "up_proj.weight", "down_proj.weight"]


def _hf_layer_module(checkpoint: str, kind: str):
    """Build the HF layer-0 attention or MLP with the checkpoint weights (BF16)."""
    from transformers.models.qwen2 import modeling_qwen2

    hf_cfg = load_hf_config(checkpoint)
    if kind == "attention":
        module = modeling_qwen2.Qwen2Attention(hf_cfg, LAYER_IDX)
        prefix = f"model.layers.{LAYER_IDX}.self_attn."
        names = _ATTENTION_TENSORS
    else:
        module = modeling_qwen2.Qwen2MLP(hf_cfg)
        prefix = f"model.layers.{LAYER_IDX}.mlp."
        names = _MLP_TENSORS
    tensors = read_checkpoint_tensors(checkpoint, [prefix + n for n in names])
    module.load_state_dict({n: tensors[prefix + n] for n in names}, strict=True)
    return module.to(torch.bfloat16).eval(), hf_cfg


def attention_goldens(
    checkpoint: str, prefill_len: int, decode_steps: int, n_samples: int
) -> dict:
    """Run HF causal attention over prefill_len + decode_steps tokens.

    Rows [0, prefill_len) are the prefill reference. Row prefill_len + i is the
    reference for decode step i, which attends to all earlier tokens.
    """
    from transformers.models.qwen2 import modeling_qwen2

    hf_attn, hf_cfg = _hf_layer_module(checkpoint, "attention")
    hf_attn_fp32 = copy.deepcopy(hf_attn).float()
    rotary = modeling_qwen2.Qwen2RotaryEmbedding(hf_cfg)

    total = prefill_len + decode_steps
    mask32 = torch.triu(
        torch.full((total, total), torch.finfo(torch.float32).min), diagonal=1
    )[None, None]
    mask16 = torch.triu(
        torch.full((total, total), torch.finfo(torch.bfloat16).min), diagonal=1
    )[None, None].to(torch.bfloat16)
    pos = torch.arange(total, dtype=torch.int64)[None]

    fp32_list, bf16_list = [], []
    for s in range(n_samples):
        h = sample_hidden(s, total, hf_cfg.hidden_size)[None]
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
    return {"all_fp32": fp32_list, "all_bf16": bf16_list}


def mlp_goldens(checkpoint: str, num_tokens: int, n_samples: int) -> dict:
    """Run the HF ``Qwen2MLP`` of layer 0 in FP32 and in BF16."""
    hf_mlp, hf_cfg = _hf_layer_module(checkpoint, "mlp")
    hf_mlp_fp32 = copy.deepcopy(hf_mlp).float()
    fp32_list, bf16_list = [], []
    for s in range(n_samples):
        h = sample_hidden(s, num_tokens, hf_cfg.hidden_size)
        with torch.no_grad():
            fp32_list.append(hf_mlp_fp32(h.float()).detach())
            bf16_list.append(hf_mlp(h).detach())
    return {"all_fp32": fp32_list, "all_bf16": bf16_list}


# =============================================================================
# src/ modules on MPExecutor CPU ranks
# =============================================================================


def attention_mappings(layer_idx: int = LAYER_IDX) -> dict:
    prefix = f"model.layers.{layer_idx}.self_attn"
    return {
        "qkv_proj_weight": [
            f"{prefix}.q_proj.weight",
            f"{prefix}.k_proj.weight",
            f"{prefix}.v_proj.weight",
        ],
        "qkv_proj_bias": [
            f"{prefix}.q_proj.bias",
            f"{prefix}.k_proj.bias",
            f"{prefix}.v_proj.bias",
        ],
        "o_proj_weight": f"{prefix}.o_proj.weight",
    }


def mlp_mappings(mlp: nn.Module, layer_idx: int = LAYER_IDX) -> dict:
    prefix = f"model.layers.{layer_idx}.mlp"
    mappings = {}
    for i in range(len(mlp.chunk_sizes)):
        mappings[f"gate_proj_weights.{i}"] = f"{prefix}.gate_proj.weight"
        mappings[f"up_proj_weights.{i}"] = f"{prefix}.up_proj.weight"
        mappings[f"down_proj_weights.{i}"] = f"{prefix}.down_proj.weight"
    return mappings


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


# Worker environment of the two kernel paths in CPU mode. The NKI simulator
# needs a platform target.
NKI_SIMULATOR_ENV = {"NKI_SIMULATOR": "1", "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2"}
TORCH_FALLBACK_ENV = {"NKI_SIMULATOR": "0"}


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
    attn = src_module("model").Qwen2Attention(cfg, layer_idx=LAYER_IDX)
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


def load_mlp(checkpoint: str, worker_env: dict[str, str] | None = None):
    """Load the layer-0 MLP on one CPU rank."""
    if worker_env:
        os.environ.update(worker_env)
    mlp = src_module("model").Qwen2MLP(src_config(checkpoint))
    _load_shards(checkpoint, mlp, mlp_mappings(mlp))
    return mlp


def _prefill_metadata(prefill_len: int, num_blocks: int) -> dict:
    return {
        LAYER_NAME: {
            "max_query_len": prefill_len,
            "decode_token_threshold": 1,
            "slot_mapping": torch.arange(prefill_len, dtype=torch.long),
            "block_size": BLOCK_SIZE,
            "block_table_tensor": torch.arange(num_blocks, dtype=torch.int32)[None],
            "max_blocks_per_seq": num_blocks,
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
    nki_simulator: bool,
):
    """Run a single-step prefill, then ``decode_steps`` decode steps, per sample.

    With ``nki_simulator``, the workers run the NKI kernels in the simulator
    (the device code path: the QKV kernel, the ``attention_cte`` kernel with
    the softmax scale of ``src/attention.py``, the O projection and the decode
    kernel). Without it, they run the torch fallbacks.

    Returns:
        (prefill outputs, each [prefill_len, H]; decode outputs, each
        [decode_steps, H])
    """
    from vllm_neuron.utils.executor import MPExecutor

    num_blocks = NUM_BLOCKS
    assert prefill_len + decode_steps <= (num_blocks - 1) * BLOCK_SIZE
    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(
            load_attention,
            checkpoint,
            prefill_len,
            num_blocks,
            NKI_SIMULATOR_ENV if nki_simulator else TORCH_FALLBACK_ENV,
        ),
        device="cpu",
    )
    cfg = src_config(checkpoint)
    rotary = src_module("model").Qwen2RotaryEmbedding(cfg)
    total = prefill_len + decode_steps
    positions = torch.arange(total, dtype=torch.int32)
    cos, sin = rotary(positions, device=torch.device("cpu"), dtype=torch.bfloat16)
    block_table = torch.arange(num_blocks, dtype=torch.int32)[None]

    prefill_out, decode_out = [], []
    for s in range(n_samples):
        h = sample_hidden(s, total, cfg.hidden_size)
        executor.dispatch(
            h[:prefill_len],
            positions[:prefill_len],
            cos[:prefill_len],
            sin[:prefill_len],
            _prefill_metadata(prefill_len, num_blocks),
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
                slot_offset=0,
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
    runs the ``kv_segment_size`` branch of ``Qwen2Attention.forward_prefill``
    with ``cached_seq_len`` set to the number of earlier tokens, and attends to
    the earlier chunks through the paged KV cache. The last chunk is padded to
    ``SEGMENT_SIZE`` tokens. A padding token has position 0 and writes its K/V
    into the null block, as in the model runner. The decode steps then read
    the KV cache that the chunks wrote.

    With ``nki_simulator``, the workers run the NKI kernels in the simulator
    (the QKV, segmented-attention, O projection and decode kernels). Without
    it, they run the torch fallbacks.

    Returns:
        (prefill outputs, each [prefill_len, H]; decode outputs, each
        [decode_steps, H])
    """
    from vllm_neuron.utils.executor import MPExecutor

    num_blocks = NUM_BLOCKS
    # The block table has 128 entries (4096 tokens, a multiple of 128).
    seq_blocks = num_blocks // 2
    total = prefill_len + decode_steps
    assert total <= seq_blocks * BLOCK_SIZE
    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(
            load_attention,
            checkpoint,
            SEGMENT_SIZE,
            num_blocks,
            NKI_SIMULATOR_ENV if nki_simulator else TORCH_FALLBACK_ENV,
        ),
        device="cpu",
    )
    cfg = src_config(checkpoint)
    rotary = src_module("model").Qwen2RotaryEmbedding(cfg)
    positions = torch.arange(total, dtype=torch.int32)
    cos, sin = rotary(positions, device=torch.device("cpu"), dtype=torch.bfloat16)
    # Sequence block i is cache block i + 1, so token t has slot
    # BLOCK_SIZE + t.
    block_table = torch.arange(1, 1 + seq_blocks, dtype=torch.int32)[None]
    slot_offset = (NULL_BLOCK + 1) * BLOCK_SIZE
    pad_slot = NULL_BLOCK * BLOCK_SIZE

    prefill_out, decode_out = [], []
    for s in range(n_samples):
        h = sample_hidden(s, total, cfg.hidden_size)
        rows = []
        for start in range(0, prefill_len, SEGMENT_SIZE):
            n = min(SEGMENT_SIZE, prefill_len - start)
            pad = SEGMENT_SIZE - n
            chunk_pos = torch.cat(
                [positions[start : start + n], torch.zeros(pad, dtype=torch.int32)]
            )
            chunk_cos, chunk_sin = rotary(
                chunk_pos, device=torch.device("cpu"), dtype=torch.bfloat16
            )
            chunk_h = torch.cat(
                [h[start : start + n], torch.zeros(pad, h.shape[1], dtype=h.dtype)]
            )
            slots = torch.cat(
                [
                    slot_offset + torch.arange(start, start + n, dtype=torch.long),
                    torch.full((pad,), pad_slot, dtype=torch.long),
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
                slot_offset=slot_offset,
            )
        )
    return prefill_out, decode_out


def run_mlp(
    checkpoint: str,
    world_size: int,
    num_tokens: int,
    is_prefill: bool,
    n_samples: int,
    nki_simulator: bool = False,
):
    """Run the MLP for each sample. Return the outputs, each [num_tokens, H].

    With ``nki_simulator``, the workers run the MLP kernel in the simulator.
    """
    from vllm_neuron.utils.executor import MPExecutor

    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(
            load_mlp,
            checkpoint,
            NKI_SIMULATOR_ENV if nki_simulator else TORCH_FALLBACK_ENV,
        ),
        device="cpu",
    )
    hidden_size = load_hf_config(checkpoint).hidden_size
    outputs = []
    for s in range(n_samples):
        h = sample_hidden(s, num_tokens, hidden_size)
        if is_prefill:
            chunks = h.chunk(world_size, dim=0)
            executor.dispatch_per_rank([(c, True) for c in chunks])
            outs = executor.collect(timeout=COLLECT_TIMEOUT_S)
            outputs.append(torch.cat([torch.as_tensor(o) for o in outs], dim=0))
        else:
            executor.dispatch(h, False)
            outs = executor.collect(timeout=COLLECT_TIMEOUT_S)
            outputs.append(torch.as_tensor(outs[0]))
    return outputs
