# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Kolibri 1 contrib tests.

* The pinned checkpoint: ``MODEL_ID``, ``HF_REVISION`` and ``CHECKPOINT_ENV``.
* ``REAL_CONFIG``: the ``config.json`` of ``Aleph-Alpha/Kolibri-1`` at
  ``HF_REVISION``, so that the config tests need no download.
* ``published_checkpoint_keys``: the tensor names of a checkpoint with the
  published layout (116,303 names for the real config).
* A tiny random-weight checkpoint in the published block FP8 layout
  (``TINY_CONFIG``, ``write_tiny_checkpoint``), which every CPU test can build
  in seconds.

Nothing here imports ``src/``.
"""

import json
import os

import torch

MODEL_ID = "Aleph-Alpha/Kolibri-1"
HF_REVISION = "59859a13334b0de9ba328799db7ea49f5161f460"
CHECKPOINT_ENV = "KOLIBRI1_CHECKPOINT_DIR"
ARCHITECTURE = "Kolibri1ForCausalLM"

FP8_BLOCK = [128, 128]
_LAYER_TYPES = (["sliding_attention"] * 4 + ["full_attention"]) * 10


def _quantization_config(num_layers: int) -> dict:
    return {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": list(FP8_BLOCK),
        "modules_to_not_convert": ["lm_head"]
        + [f"model.layers.{i}.mlp.gate" for i in range(num_layers)],
    }


# ``config.json`` of Aleph-Alpha/Kolibri-1 at HF_REVISION, without
# ``transformers_version``.
REAL_CONFIG = {
    "architectures": [ARCHITECTURE],
    "model_type": "kolibri1",
    "hidden_size": 2560,
    "num_hidden_layers": 50,
    "num_attention_heads": 48,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "hidden_act": "silu",
    "max_position_embeddings": 262144,
    "rms_norm_eps": 1e-06,
    "vocab_size": 128000,
    "rope_theta": 10000.0,
    "num_experts": 384,
    "num_experts_per_tok": 6,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "norm_topk_prob": False,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "tie_word_embeddings": False,
    "use_cache": True,
    "use_sliding_window": True,
    "sliding_window": 513,
    "layer_types": _LAYER_TYPES,
    "bos_token_id": None,
    "eos_token_id": 127906,
    "pad_token_id": 127901,
    "dtype": "bfloat16",
    "head_dtype": "float32",
    "quantization_config": _quantization_config(50),
}

# A 2-layer model with the published layout: one sliding-window layer (RoPE)
# and one full-attention layer (NoPE), block FP8 weights with 128 x 128
# scale blocks, 8 Q heads for 2 KV heads (head_dim 128), 16 experts (top 4)
# and a shared expert. The intermediate size (96) is not a multiple of the
# block, so the scale grid has a partial block, and at TP 4 each shard of the
# shared expert is a part of one block. At TP 4 each rank holds 2 Q heads and
# one KV head, 2 ranks share each KV head, and EP 4 gives 4 experts to each
# rank. The window (16) is far smaller than the real 513, so a short CPU
# prompt crosses it.
TINY_WINDOW = 16

# The router bias of the tiny checkpoint: +8 for 4 experts and -8 for the
# others. The router logits of the tiny model are about N(0, 1), so the top-4
# selection (on logits + bias) is these 4 experts for every token, with a gap
# far above any rounding difference, while the weights (sigmoid of the logits
# without the bias) depend on the token. With random biases the gap between
# the 4th and the 5th expert comes within a BF16 rounding of zero at some
# token, and a selection flip then changes the logits by far more than the
# rounding. At EP 4 (4 experts on each rank) rank 0 holds two selected
# experts, ranks 1 and 2 one each, and rank 3 none. The router's dynamic
# selection is checked on its own in test_kolibri1_config.py.
TINY_SELECTED_EXPERTS = (0, 1, 6, 11)
TINY_BIAS = 8.0
TINY_CONFIG = {
    **REAL_CONFIG,
    "hidden_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "max_position_embeddings": 512,
    "vocab_size": 512,
    "num_experts": 16,
    "num_experts_per_tok": 4,
    "moe_intermediate_size": 96,
    "shared_expert_intermediate_size": 96,
    "sliding_window": TINY_WINDOW,
    "layer_types": ["sliding_attention", "full_attention"],
    "eos_token_id": 2,
    "pad_token_id": 1,
    "quantization_config": _quantization_config(2),
}


def published_checkpoint_keys(config: dict) -> set[str]:
    """Return the tensor names of a checkpoint with the published layout."""
    fp8 = bool((config.get("quantization_config") or {}).get("quant_method"))

    def linear(name: str) -> list[str]:
        return [name, f"{name}_scale_inv"] if fp8 else [name]

    keys = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}"
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            keys.update(linear(f"{p}.self_attn.{proj}.weight"))
        keys.update({f"{p}.self_attn.q_norm.weight", f"{p}.self_attn.k_norm.weight"})
        for norm in (
            "input_layernorm",
            "post_attn_norm",
            "post_attention_layernorm",
            "post_ffn_norm",
        ):
            keys.add(f"{p}.{norm}.weight")
        keys.update({f"{p}.mlp.gate.weight", f"{p}.moe.router.expert_bias"})
        for proj in ("gate_proj", "up_proj", "down_proj"):
            keys.update(linear(f"{p}.mlp.shared_experts.{proj}.weight"))
            for e in range(config["num_experts"]):
                keys.update(linear(f"{p}.mlp.experts.{e}.{proj}.weight"))
    return keys


def quantize_block_fp8(
    weight: torch.Tensor, block: tuple[int, int] = tuple(FP8_BLOCK)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D weight to E4M3 with one float32 scale for each block.

    Returns ``(fp8_weight, scale_inv)``: ``fp8_weight * scale_inv`` (block by
    block) approximates ``weight``. A partial block at an edge has its own
    scale.
    """
    rows, cols = weight.shape
    bn, bk = block
    nb_r, nb_c = -(-rows // bn), -(-cols // bk)
    w = weight.to(torch.float32)
    scale = torch.empty(nb_r, nb_c, dtype=torch.float32)
    q = torch.empty(rows, cols, dtype=torch.float8_e4m3fn)
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    for i in range(nb_r):
        for j in range(nb_c):
            tile = w[i * bn : (i + 1) * bn, j * bk : (j + 1) * bk]
            s = tile.abs().max().clamp(min=1e-12) / fp8_max
            scale[i, j] = s
            q[i * bn : (i + 1) * bn, j * bk : (j + 1) * bk] = (tile / s).to(
                torch.float8_e4m3fn
            )
    return q, scale


def dequantize_block_fp8(
    weight: torch.Tensor, scale_inv: torch.Tensor, block=tuple(FP8_BLOCK)
) -> torch.Tensor:
    """Return the float32 value of a block FP8 weight (the full tensor)."""
    bn, bk = block
    s = scale_inv.to(torch.float32)
    s = s.repeat_interleave(bn, dim=0).repeat_interleave(bk, dim=1)
    rows, cols = weight.shape
    return weight.to(torch.float32) * s[:rows, :cols]


def make_tiny_tensors(config: dict, seed: int) -> dict[str, torch.Tensor]:
    """Return seeded random tensors for every key of the published layout.

    The linear weights are block FP8 with float32 scales. The norms, the
    router weight, the router bias, the embedding and the LM head are BF16, as
    in the published checkpoint.
    """
    gen = torch.Generator().manual_seed(seed)

    def randn(*shape, std):
        return torch.randn(*shape, generator=gen) * std

    hidden = config["hidden_size"]
    hd = config["head_dim"]
    n_q, n_kv = config["num_attention_heads"], config["num_key_value_heads"]
    inter = config["moe_intermediate_size"]
    shared = config["shared_expert_intermediate_size"]
    n_exp = config["num_experts"]
    vocab = config["vocab_size"]

    tensors: dict[str, torch.Tensor] = {}

    def linear(name: str, rows: int, cols: int, std: float):
        q, s = quantize_block_fp8(randn(rows, cols, std=std))
        tensors[name] = q
        tensors[f"{name}_scale_inv"] = s

    def norm(name: str, size: int):
        tensors[name] = (1.0 + randn(size, std=0.1)).to(torch.bfloat16)

    tensors["model.embed_tokens.weight"] = randn(vocab, hidden, std=1.0).to(
        torch.bfloat16
    )
    tensors["lm_head.weight"] = randn(vocab, hidden, std=0.05).to(torch.bfloat16)
    norm("model.norm.weight", hidden)
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}"
        linear(f"{p}.self_attn.q_proj.weight", n_q * hd, hidden, 0.06)
        linear(f"{p}.self_attn.k_proj.weight", n_kv * hd, hidden, 0.06)
        linear(f"{p}.self_attn.v_proj.weight", n_kv * hd, hidden, 0.06)
        linear(f"{p}.self_attn.o_proj.weight", hidden, n_q * hd, 0.03)
        norm(f"{p}.self_attn.q_norm.weight", hd)
        norm(f"{p}.self_attn.k_norm.weight", hd)
        for name in (
            "input_layernorm",
            "post_attn_norm",
            "post_attention_layernorm",
            "post_ffn_norm",
        ):
            norm(f"{p}.{name}.weight", hidden)
        tensors[f"{p}.mlp.gate.weight"] = randn(n_exp, hidden, std=0.06).to(
            torch.bfloat16
        )
        bias = torch.full((n_exp,), -TINY_BIAS)
        bias[list(TINY_SELECTED_EXPERTS)] = TINY_BIAS
        tensors[f"{p}.moe.router.expert_bias"] = bias.to(torch.bfloat16)
        linear(f"{p}.mlp.shared_experts.gate_proj.weight", shared, hidden, 0.06)
        linear(f"{p}.mlp.shared_experts.up_proj.weight", shared, hidden, 0.06)
        linear(f"{p}.mlp.shared_experts.down_proj.weight", hidden, shared, 0.06)
        for e in range(n_exp):
            base = f"{p}.mlp.experts.{e}"
            linear(f"{base}.gate_proj.weight", inter, hidden, 0.06)
            linear(f"{base}.up_proj.weight", inter, hidden, 0.06)
            linear(f"{base}.down_proj.weight", hidden, inter, 0.06)
    return tensors


def write_tiny_checkpoint(model_dir: str, seed: int = 42, config: dict = None) -> dict:
    """Write a seeded tiny checkpoint in the published layout. Return its config.

    The tensors go into two safetensors files with an index, as in the
    published checkpoint. The directory gets ``config.json`` and no tokenizer.
    """
    from safetensors.torch import save_file

    config = dict(config or TINY_CONFIG)
    tensors = make_tiny_tensors(config, seed)
    names = sorted(tensors)
    half = len(names) // 2
    weight_map = {}
    for idx, part in enumerate((names[:half], names[half:])):
        fname = f"model-{idx + 1:05d}-of-00002.safetensors"
        save_file(
            {k: tensors[k].contiguous() for k in part},
            os.path.join(model_dir, fname),
            metadata={"format": "pt"},
        )
        weight_map.update({k: fname for k in part})
    with open(os.path.join(model_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return config
