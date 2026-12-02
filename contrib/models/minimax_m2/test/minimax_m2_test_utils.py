# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the MiniMax-M2 CPU tests.

* ``PUBLISHED_CONFIG``: the architecture fields of the ``config.json`` of
  ``MiniMaxAI/MiniMax-M2.5``, so the config tests run without a download.
* ``TinyDims`` and ``write_tiny_checkpoint``: a seeded tiny checkpoint in the
  layout of the published one (FP8 e4m3 weights with one float32
  ``weight_scale_inv`` for each 128 x 128 block, the per-expert ``w1``/``w2``/
  ``w3`` keys, a float32 router weight and correction bias).
* ``hf_reference_config``: the transformers config for the HF reference. The
  checkpoint gives the RoPE width as ``rotary_dim``, which the transformers
  config does not read, so the helper writes ``partial_rotary_factor`` into
  ``rope_parameters``.
* ``ThreadGroup`` and ``run_ranks``: an all-reduce between threads. Each thread
  is one TP rank with its own weight shard.

The HF reference weights come from the transformers FP8 loader (or its
``Fp8Dequantize`` operation), never from the loaders in ``src/``.
"""

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import reduce

import torch

ARCHITECTURE = "MiniMaxM2ForCausalLM"
FP8_BLOCK = 128
FP8_MAX = 448.0

#: The architecture fields of config.json of MiniMaxAI/MiniMax-M2.5. Every
#: one of the 62 layers is full attention (``attn_type_list`` of all 1).
PUBLISHED_CONFIG = {
    "architectures": [ARCHITECTURE],
    "attn_type_list": [1] * 62,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 3072,
    "intermediate_size": 1536,
    "max_position_embeddings": 196608,
    "model_type": "minimax_m2",
    "mtp_transformer_layers": 1,
    "num_attention_heads": 48,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 62,
    "num_key_value_heads": 8,
    "num_local_experts": 256,
    "num_mtp_modules": 3,
    "qk_norm_type": "per_layer",
    "quantization_config": {
        "activation_scheme": "dynamic",
        "fmt": "float8_e4m3fn",
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
        "modules_to_not_convert": ["gate", "e_score_correction_bias", "lm_head"],
    },
    "rms_norm_eps": 1e-06,
    "rope_theta": 5000000,
    "rotary_dim": 64,
    "scoring_func": "sigmoid",
    "shared_intermediate_size": 0,
    "tie_word_embeddings": False,
    "use_cache": True,
    "use_mtp": True,
    "use_qk_norm": True,
    "use_routing_bias": True,
    "vocab_size": 200064,
}


@dataclass(frozen=True)
class TinyDims:
    """Dimensions of the tiny checkpoint.

    The defaults keep the MiniMax-M2 structure: head_dim 128 with a 64-wide
    rotary part, 2 KV heads with 3 Q heads each (padded to 8 slots, so TP 4
    gives 4 slots on each rank and two ranks with only zero heads), top-8
    sigmoid routing over 16 experts, and hidden and intermediate sizes that are
    multiples of the 128-wide FP8 block.
    """

    vocab_size: int = 512
    hidden_size: int = 256
    intermediate_size: int = 128
    num_hidden_layers: int = 2
    num_attention_heads: int = 6
    num_key_value_heads: int = 2
    head_dim: int = 128
    rotary_dim: int = 64
    num_local_experts: int = 16
    num_experts_per_tok: int = 8
    rope_theta: float = 5_000_000.0
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 4096


def tiny_config_dict(dims: TinyDims) -> dict:
    """Return a checkpoint ``config.json`` dict for ``dims``."""
    cfg = dict(PUBLISHED_CONFIG)
    cfg.update(asdict(dims))
    cfg["attn_type_list"] = [1] * dims.num_hidden_layers
    cfg["bos_token_id"] = 1
    cfg["eos_token_id"] = 2
    cfg["torch_dtype"] = "bfloat16"
    return cfg


def fp8_block_quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a float32 [out, in] weight to FP8 e4m3 with 128 x 128 block scales.

    Returns the FP8 weight and the float32 ``weight_scale_inv`` (the factor that
    dequantization multiplies by), with the shape [ceil(out/128), ceil(in/128)].
    """
    rows, cols = weight.shape
    nr, nc = -(-rows // FP8_BLOCK), -(-cols // FP8_BLOCK)
    scale = torch.empty(nr, nc, dtype=torch.float32)
    out = torch.empty(rows, cols, dtype=torch.float8_e4m3fn)
    for i in range(nr):
        for j in range(nc):
            r = slice(i * FP8_BLOCK, (i + 1) * FP8_BLOCK)
            c = slice(j * FP8_BLOCK, (j + 1) * FP8_BLOCK)
            block = weight[r, c].float()
            s = block.abs().max().clamp(min=1e-12) / FP8_MAX
            scale[i, j] = s
            out[r, c] = (block / s).to(torch.float8_e4m3fn)
    return out, scale


def tiny_state_dict(dims: TinyDims, seed: int) -> dict[str, torch.Tensor]:
    """Return a seeded state dict in the layout of the published checkpoint."""
    gen = torch.Generator().manual_seed(seed)

    def randn(*shape, scale=0.05):
        return torch.randn(*shape, generator=gen) * scale

    h, i, hd = dims.hidden_size, dims.intermediate_size, dims.head_dim
    q_out = dims.num_attention_heads * hd
    kv_out = dims.num_key_value_heads * hd
    state: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": randn(dims.vocab_size, h, scale=0.5).to(
            torch.bfloat16
        ),
        "model.norm.weight": (1.0 + randn(h, scale=0.1)).to(torch.bfloat16),
        "lm_head.weight": randn(dims.vocab_size, h, scale=0.1).to(torch.bfloat16),
    }

    def add_fp8(key: str, weight: torch.Tensor) -> None:
        fp8, scale = fp8_block_quantize(weight)
        state[f"{key}.weight"] = fp8
        state[f"{key}.weight_scale_inv"] = scale

    for layer in range(dims.num_hidden_layers):
        p = f"model.layers.{layer}"
        for norm in ("input_layernorm", "post_attention_layernorm"):
            state[f"{p}.{norm}.weight"] = (1.0 + randn(h, scale=0.1)).to(torch.bfloat16)
        att = f"{p}.self_attn"
        add_fp8(f"{att}.q_proj", randn(q_out, h))
        add_fp8(f"{att}.k_proj", randn(kv_out, h))
        add_fp8(f"{att}.v_proj", randn(kv_out, h))
        add_fp8(f"{att}.o_proj", randn(h, q_out))
        state[f"{att}.q_norm.weight"] = (1.0 + randn(q_out, scale=0.1)).to(
            torch.bfloat16
        )
        state[f"{att}.k_norm.weight"] = (1.0 + randn(kv_out, scale=0.1)).to(
            torch.bfloat16
        )
        moe = f"{p}.block_sparse_moe"
        state[f"{moe}.gate.weight"] = randn(dims.num_local_experts, h, scale=0.2)
        state[f"{moe}.e_score_correction_bias"] = randn(
            dims.num_local_experts, scale=0.05
        )
        for e in range(dims.num_local_experts):
            add_fp8(f"{moe}.experts.{e}.w1", randn(i, h, scale=0.1))
            add_fp8(f"{moe}.experts.{e}.w3", randn(i, h, scale=0.1))
            add_fp8(f"{moe}.experts.{e}.w2", randn(h, i, scale=0.1))
    return state


def write_tiny_checkpoint(directory: str, dims: TinyDims, seed: int) -> str:
    """Write a seeded tiny FP8 checkpoint to ``directory``. Return the directory."""
    from safetensors.torch import save_file

    os.makedirs(directory, exist_ok=True)
    state = tiny_state_dict(dims, seed)
    name = "model.safetensors"
    save_file(state, os.path.join(directory, name), metadata={"format": "pt"})
    with open(os.path.join(directory, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": {k: name for k in sorted(state)}}, f)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(tiny_config_dict(dims), f, indent=2)
    return directory


def write_dequantized_checkpoint(src_dir: str, dst_dir: str) -> str:
    """Write the transformers-dequantized float32 copy of an FP8 checkpoint.

    Each FP8 weight goes through the transformers ``Fp8Dequantize`` operation
    in float32, and the scales are dropped. The config loses its
    ``quantization_config``. The transformers model then loads the copy with
    its own key conversion, in float32 or bfloat16 (the bfloat16 load rounds
    the float32 product, as the transformers FP8 loader does).
    """
    from safetensors.torch import load_file, save_file

    state = load_file(os.path.join(src_dir, "model.safetensors"))
    out = {}
    for key, value in state.items():
        if key.endswith(".weight_scale_inv"):
            continue
        if value.dtype == torch.float8_e4m3fn:
            scale = state[key[: -len("weight")] + "weight_scale_inv"]
            value = hf_dequant(value, scale, torch.float32)
        out[key] = value.contiguous()
    os.makedirs(dst_dir, exist_ok=True)
    save_file(
        out, os.path.join(dst_dir, "model.safetensors"), metadata={"format": "pt"}
    )
    with open(os.path.join(src_dir, "config.json")) as f:
        cfg = json.load(f)
    cfg.pop("quantization_config", None)
    with open(os.path.join(dst_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    return dst_dir


def load_hf_reference(dequantized_dir: str, dtype: torch.dtype):
    """Load the transformers MiniMaxM2ForCausalLM from a dequantized copy."""
    from transformers import MiniMaxM2ForCausalLM as HFMiniMaxM2ForCausalLM

    with open(os.path.join(dequantized_dir, "config.json")) as f:
        cfg = hf_reference_config(json.load(f))
    model = HFMiniMaxM2ForCausalLM.from_pretrained(
        dequantized_dir, config=cfg, dtype=dtype
    )
    return model.eval()


def hf_reference_config(config_dict: dict, attn_implementation: str = "eager"):
    """Return the transformers ``MiniMaxM2Config`` for the HF reference.

    The checkpoint gives the RoPE width as ``rotary_dim``. The transformers
    config does not read that key, so its RoPE would cover all head channels.
    This function writes ``partial_rotary_factor = rotary_dim / head_dim`` into
    ``rope_parameters``. Only the config changes; the HF modeling code is used
    as it is.
    """
    from transformers import MiniMaxM2Config as HFMiniMaxM2Config

    cfg = HFMiniMaxM2Config(**config_dict)
    rope = dict(cfg.rope_parameters or {})
    rotary_dim = config_dict.get("rotary_dim")
    if rotary_dim and "partial_rotary_factor" not in rope:
        rope["partial_rotary_factor"] = rotary_dim / cfg.head_dim
    cfg.rope_parameters = rope
    cfg._attn_implementation = attn_implementation
    return cfg


def hf_dequant(
    weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Dequantize one FP8 weight with the transformers ``Fp8Dequantize`` operation."""
    from transformers.integrations.finegrained_fp8 import Fp8Dequantize

    return Fp8Dequantize(None)._dequantize_one(weight, scale, dtype)


class ThreadGroup:
    """All-reduce between threads. Each thread simulates one TP rank.

    Each rank adds the tensors of all ranks in rank order, so every rank
    gets the same result.
    """

    def __init__(self, world_size: int, timeout: float = 600.0):
        self.world_size = world_size
        self._slots: list[torch.Tensor | None] = [None] * world_size
        self._barrier = threading.Barrier(world_size, timeout=timeout)

    def view(self, rank: int) -> "_RankView":
        return _RankView(self, rank)

    def abort(self) -> None:
        self._barrier.abort()

    def all_reduce(self, rank: int, x: torch.Tensor) -> torch.Tensor:
        self._slots[rank] = x
        self._barrier.wait()
        total = reduce(torch.add, self._slots)
        self._barrier.wait()
        return total


class _RankView:
    def __init__(self, group: ThreadGroup, rank: int):
        self._group = group
        self.rank_in_group = rank
        self.world_size = group.world_size

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        return self._group.all_reduce(self.rank_in_group, x)


def run_ranks(fn, world_size: int) -> list:
    """Run ``fn(rank, group)`` on one thread for each rank.

    A failure on one rank aborts the barrier, so the other ranks stop too.
    """
    group = ThreadGroup(world_size)

    def task(rank):
        try:
            return fn(rank, group.view(rank))
        except BaseException:
            group.abort()
            raise

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        futures = [pool.submit(task, r) for r in range(world_size)]
        return [f.result() for f in futures]
