# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the MiMo-V2 tests.

* ``PUBLISHED_CONFIG``: the text decoder fields of the ``config.json`` of
  ``XiaomiMiMo/MiMo-V2.6-Flash-RL`` at the pinned revision, so the config
  tests run without a download.
* ``TINY_CONFIG`` and ``write_tiny_checkpoint``: a seeded 3-layer checkpoint
  in the layout of the published one: a fused FP8 ``qkv_proj`` stored in
  ``num_key_value_heads`` chunks ``[Q_c | K_c | V_c]`` with a scale grid for
  each chunk, an FP8 dense MLP, MXFP4 experts (FP8 experts with
  ``expert_format="fp8"``), bf16 ``o_proj``, sinks and router weights, an fp32
  router correction bias, and vision, audio and multi-token-prediction tensors
  that the text decoder does not read.
* ``reference_dequant``, ``reference_mxfp4``, ``split_fused_qkv`` and
  ``reference_weights``: the checkpoint converted to the plain
  ``[Q | K | V]`` layout of the remote code, written apart from ``src/``.
* ``MiMoV2Reference``: a torch transcription of the text decoder of the
  remote code of the checkpoint (``modeling_mimo_v2.py``,
  ``MiMoV2ForCausalLM``, eager attention), with the call interface that the
  golden helpers of ``vllm_neuron.accuracy`` use. ``SingleLoadReference`` is
  the ``model_loader`` of the integration test.
* ``transformers_flash_model``: the transformers ``MiMoV2FlashForCausalLM``
  (the same text decoder, with the split q/k/v layout) with the weights of a
  tiny checkpoint, to check the transcription.
* ``ThreadGroup`` and ``run_ranks``: the collectives of a TP group of threads.
* ``make_kv_caches``, ``make_metadata`` and ``run_prefill_then_decode``: a
  paged KV cache and the attention metadata built by hand, so that the CPU
  tests can run the model without the vLLM runner.
"""

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ARCHITECTURE = "MiMoV2ForCausalLM"
MODEL_ID = "XiaomiMiMo/MiMo-V2.6-Flash-RL"
FP8_BLOCK = 128
FP8_MAX = 448.0
MXFP4_GROUP = 32

_NUM_LAYERS = 48
_FULL_LAYERS = (0, 5, 11, 17, 23, 29, 35, 41, 47)

#: The vision and audio configs of the checkpoint. The text decoder does not
#: read them; the tiny checkpoint carries them so that the engine test sees a
#: config with both towers.
VISION_CONFIG = {
    "depth": 28,
    "fullatt_block_indexes": [0, 9, 18, 27],
    "hidden_act": "silu",
    "hidden_size": 1280,
    "in_chans": 3,
    "intermediate_size": 4608,
    "num_heads": 32,
    "num_key_value_heads": 8,
    "num_query_groups": 4,
    "out_hidden_size": 4096,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "spatial_patch_size": 16,
    "temporal_patch_size": 2,
    "tokens_per_second": 2,
    "use_sink": True,
    "visual_token_window_size": 64,
    "vit_window_attn_types": [-1, 0, 0, 0, 0, 1, 1, 1, 1] * 3 + [-1],
    "window_size": 128,
}
AUDIO_CONFIG = {
    "add_post_norm": True,
    "audio_channels": 20,
    "audio_segment_size": 6000,
    "group_size": 4,
    "input_full_attention": True,
    "input_local_attn_heads": 16,
    "input_local_dim": 1024,
    "input_local_head_dim": 64,
    "input_local_hidden_dropout": 0.0,
    "input_local_intermediate_size": 4096,
    "input_local_layers": 6,
    "out_hidden_size": 4096,
    "partial_rotary_factor": 1.0,
    "projection_layers": 2,
    "rope_theta": 640000,
    "speech_vocab_size": "1280",
    "speech_zeroemb_idx": "1024",
}

#: The text decoder fields of config.json of XiaomiMiMo/MiMo-V2.6-Flash-RL.
PUBLISHED_CONFIG = {
    "architectures": [ARCHITECTURE],
    "model_type": "mimo_v2",
    "quantization_config": {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "mxfp4_block_size": 32,
        "quant_method": "fp8",
        "store_dtype": "mxfp4",
        "weight_block_size": [128, 128],
        "ignored_layers": [
            f"model.layers.{i}.self_attn.o_proj" for i in range(_NUM_LAYERS)
        ],
    },
    "add_full_attention_sink_bias": False,
    "add_swa_attention_sink_bias": True,
    "attention_bias": False,
    "attention_chunk_size": 128,
    "attention_dropout": 0.0,
    "attention_projection_layout": "fused_qkv",
    "attention_value_scale": 0.707,
    "bos_token_id": None,
    "dtype": "bfloat16",
    "eos_token_id": 151645,
    "head_dim": 192,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "hybrid_block_size": None,
    "hybrid_layer_pattern": [0 if i in _FULL_LAYERS else 1 for i in range(48)],
    "intermediate_size": 16384,
    "layernorm_epsilon": 1e-06,
    "max_position_embeddings": 1048576,
    "moe_intermediate_size": 2048,
    "moe_layer_freq": [0] + [1] * (_NUM_LAYERS - 1),
    "moe_router_dtype": "bfloat16",
    "n_group": 1,
    "n_routed_experts": 256,
    "n_shared_experts": None,
    "norm_topk_prob": True,
    "num_attention_heads": 64,
    "num_experts_per_tok": 8,
    "num_hidden_layers": _NUM_LAYERS,
    "num_key_value_heads": 4,
    "num_nextn_predict_layers": 3,
    "pad_token_id": 151643,
    "partial_rotary_factor": 0.334,
    "rope_parameters": {
        "partial_rotary_factor": 0.334,
        "rope_theta": 10000000.0,
        "rope_type": "default",
        "type": "default",
    },
    "rope_theta": 10000000.0,
    "routed_scaling_factor": None,
    "scoring_func": "sigmoid",
    "sliding_window": 128,
    "sliding_window_size": 128,
    "swa_head_dim": 192,
    "swa_num_attention_heads": 64,
    "swa_num_key_value_heads": 8,
    "swa_rope_theta": 10000.0,
    "swa_v_head_dim": 128,
    "tie_word_embeddings": False,
    "topk_group": 1,
    "topk_method": "noaux_tc",
    "use_cache": True,
    "v_head_dim": 128,
    "vocab_size": 152576,
}

#: A 3-layer config with the published structure: a full-attention dense
#: layer, then two sliding-window MoE layers. head_dim 192 with 64 rotary
#: channels, v_head_dim 128, 2 KV heads in the full layer and 4 in the
#: sliding layers (so the fused qkv_proj has 2 chunks, and the full-layer
#: chunks of 704 rows have a scale grid of their own), top-2 of 8 experts.
TINY_CONFIG = {
    **{
        k: PUBLISHED_CONFIG[k]
        for k in (
            "architectures",
            "model_type",
            "add_full_attention_sink_bias",
            "add_swa_attention_sink_bias",
            "attention_bias",
            "attention_projection_layout",
            "attention_value_scale",
            "dtype",
            "head_dim",
            "hidden_act",
            "n_group",
            "n_shared_experts",
            "norm_topk_prob",
            "partial_rotary_factor",
            "rope_parameters",
            "rope_theta",
            "routed_scaling_factor",
            "scoring_func",
            "swa_head_dim",
            "swa_rope_theta",
            "swa_v_head_dim",
            "tie_word_embeddings",
            "topk_group",
            "topk_method",
            "v_head_dim",
        )
    },
    "quantization_config": {
        k: v
        for k, v in PUBLISHED_CONFIG["quantization_config"].items()
        if k != "ignored_layers"
    },
    "hidden_size": 256,
    "intermediate_size": 256,
    "moe_intermediate_size": 128,
    "max_position_embeddings": 4096,
    "num_attention_heads": 4,
    "swa_num_attention_heads": 4,
    "num_key_value_heads": 2,
    "swa_num_key_value_heads": 4,
    "num_hidden_layers": 3,
    "hybrid_layer_pattern": [0, 1, 1],
    "moe_layer_freq": [0, 1, 1],
    "layernorm_epsilon": 1e-6,
    "vocab_size": 512,
    "sliding_window": 8,
    "sliding_window_size": 8,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "num_nextn_predict_layers": 1,
    "bos_token_id": None,
    "eos_token_id": 2,
    "pad_token_id": 0,
    "vision_config": VISION_CONFIG,
    "audio_config": AUDIO_CONFIG,
}


# ── Checkpoint formats ──────────────────────────────────────────────────


def _block_scales(rows: int) -> int:
    return -(-rows // FP8_BLOCK)


def quantize_fp8_block(
    w: torch.Tensor, chunks: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight to FP8 e4m3 with one fp32 scale for each block.

    With ``chunks > 1`` the rows split into ``chunks`` equal chunks, and each
    chunk has its own grid of 128-row blocks; the last block of a chunk can be
    shorter. Returns the FP8 weight and the ``weight_scale_inv`` grid (the
    factor that dequantization multiplies by).
    """
    rows, cols = w.shape
    chunk_rows = rows // chunks
    q = torch.empty(rows, cols, dtype=torch.float8_e4m3fn)
    scales = []
    for c in range(chunks):
        for b in range(_block_scales(chunk_rows)):
            r0 = c * chunk_rows + b * FP8_BLOCK
            r1 = min(r0 + FP8_BLOCK, (c + 1) * chunk_rows)
            row = []
            for j in range(_block_scales(cols)):
                block = w[r0:r1, j * FP8_BLOCK : (j + 1) * FP8_BLOCK].float()
                s = block.abs().max().clamp(min=1e-12) / FP8_MAX
                q[r0:r1, j * FP8_BLOCK : (j + 1) * FP8_BLOCK] = (block / s).to(
                    torch.float8_e4m3fn
                )
                row.append(s)
            scales.append(torch.stack(row))
    return q, torch.stack(scales).float()


def reference_dequant(
    w: torch.Tensor, s: torch.Tensor, dtype: torch.dtype, chunks: int
) -> torch.Tensor:
    """Dequantize one full FP8 weight as ``(fp8.float() * scale).to(dtype)``.

    The scale of each row comes from a continuous grid of 128-row blocks, or,
    when the scale has ``chunks`` grids, from the grid of the row's chunk.
    """
    rows, cols = w.shape
    if s.shape[0] == _block_scales(rows):
        row_index = torch.arange(rows) // FP8_BLOCK
    else:
        chunk_rows = rows // chunks
        per_chunk = _block_scales(chunk_rows)
        if rows % chunks or s.shape[0] != chunks * per_chunk:
            raise ValueError(
                f"Unknown scale grid {tuple(s.shape)} for {tuple(w.shape)}."
            )
        r = torch.arange(rows)
        row_index = (r // chunk_rows) * per_chunk + (r % chunk_rows) // FP8_BLOCK
    if s.shape[1] != _block_scales(cols):
        raise ValueError(f"Unknown scale grid {tuple(s.shape)} for {tuple(w.shape)}.")
    col_index = torch.arange(cols) // FP8_BLOCK
    scale = s.float()[row_index][:, col_index]
    return (w.float() * scale).to(dtype)


def _e2m1_values() -> torch.Tensor:
    """Return the value of each 4-bit E2M1 code, from its bit fields.

    A code is ``s e e m``: the value is ``(-1)^s * m / 2`` for ``e == 0`` and
    ``(-1)^s * 2^(e - 1) * (1 + m / 2)`` otherwise.
    """
    values = []
    for code in range(16):
        sign = -1.0 if code >> 3 else 1.0
        exp, mant = (code >> 1) & 3, code & 1
        mag = mant / 2 if exp == 0 else 2.0 ** (exp - 1) * (1 + mant / 2)
        values.append(sign * mag)
    return torch.tensor(values, dtype=torch.float32)


def reference_mxfp4(
    packed: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Dequantize an MXFP4 weight from the E2M1 and E8M0 bit fields.

    The low nibble of a byte is the even column. Each group of 32 values along
    a row is multiplied by ``2^(scale - 127)``. Every product is exact in
    fp32 and in bf16.
    """
    rows, half = packed.shape
    codes = torch.stack(((packed & 0x0F).long(), (packed >> 4).long()), dim=-1)
    values = _e2m1_values()[codes.reshape(rows, 2 * half)]
    group_scale = torch.pow(2.0, scales.float() - 127)
    values = values.view(rows, -1, MXFP4_GROUP) * group_scale.unsqueeze(-1)
    return values.view(rows, 2 * half).to(dtype)


def split_fused_qkv(
    w: torch.Tensor, n_heads: int, n_kv: int, d: int, dv: int, chunks: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a fused ``qkv_proj`` of ``chunks`` ``[Q_c | K_c | V_c]`` chunks.

    Returns the plain ``q``, ``k`` and ``v`` weights, with the heads in order.
    """
    q_rows, k_rows = n_heads // chunks * d, n_kv // chunks * d
    c = w.view(chunks, -1, w.shape[-1])
    if c.shape[1] != q_rows + k_rows + n_kv // chunks * dv:
        raise ValueError(f"Unknown fused qkv_proj layout {tuple(w.shape)}.")
    q = c[:, :q_rows].reshape(-1, w.shape[-1])
    k = c[:, q_rows : q_rows + k_rows].reshape(-1, w.shape[-1])
    v = c[:, q_rows + k_rows :].reshape(-1, w.shape[-1])
    return q, k, v


def fuse_qkv_chunks(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, chunks: int
) -> torch.Tensor:
    """Interleave plain q, k and v weights into ``[Q_c | K_c | V_c]`` chunks."""
    parts = []
    for qc, kc, vc in zip(q.chunk(chunks), k.chunk(chunks), v.chunk(chunks)):
        parts += [qc, kc, vc]
    return torch.cat(parts)


def _kv_heads(c: dict, layer: int) -> int:
    swa = c["hybrid_layer_pattern"][layer] == 1
    return c["swa_num_key_value_heads"] if swa else c["num_key_value_heads"]


def tiny_state_dict(seed: int = 42, expert_format: str = "mxfp4"):
    """Return a seeded state dict of ``TINY_CONFIG`` in the published layout."""
    gen = torch.Generator().manual_seed(seed)
    c = TINY_CONFIG
    h, d, dv = c["hidden_size"], c["head_dim"], c["v_head_dim"]
    n_heads = c["num_attention_heads"]
    chunks = c["num_key_value_heads"]
    sd: dict[str, torch.Tensor] = {}

    def randn(*shape, scale=0.05):
        return torch.randn(*shape, generator=gen) * scale

    def fp8(name, w, n_chunks=1):
        q, s = quantize_fp8_block(w, n_chunks)
        sd[f"{name}.weight"] = q
        sd[f"{name}.weight_scale_inv"] = s

    def mxfp4(name, out_f, in_f):
        sd[f"{name}.weight"] = torch.randint(
            0, 256, (out_f, in_f // 2), generator=gen, dtype=torch.int32
        ).to(torch.uint8)
        sd[f"{name}.weight_scale"] = torch.randint(
            119, 124, (out_f, in_f // MXFP4_GROUP), generator=gen, dtype=torch.int32
        ).to(torch.uint8)

    sd["model.embed_tokens.weight"] = randn(c["vocab_size"], h, scale=1.0).to(
        torch.bfloat16
    )
    sd["lm_head.weight"] = randn(c["vocab_size"], h).to(torch.bfloat16)
    sd["model.norm.weight"] = (1 + randn(h, scale=0.1)).to(torch.bfloat16)
    for i in range(c["num_hidden_layers"]):
        p = f"model.layers.{i}"
        swa = c["hybrid_layer_pattern"][i] == 1
        n_kv = _kv_heads(c, i)
        for norm in ("input_layernorm", "post_attention_layernorm"):
            sd[f"{p}.{norm}.weight"] = (1 + randn(h, scale=0.1)).to(torch.bfloat16)
        a = f"{p}.self_attn"
        fused = fuse_qkv_chunks(
            randn(n_heads * d, h), randn(n_kv * d, h), randn(n_kv * dv, h), chunks
        )
        fp8(f"{a}.qkv_proj", fused, chunks)
        sd[f"{a}.o_proj.weight"] = randn(h, n_heads * dv).to(torch.bfloat16)
        if swa:
            sd[f"{a}.attention_sink_bias"] = randn(n_heads, scale=1.0).to(
                torch.bfloat16
            )
        m = f"{p}.mlp"
        if c["moe_layer_freq"][i] == 1:
            n_e, inter = c["n_routed_experts"], c["moe_intermediate_size"]
            sd[f"{m}.gate.weight"] = randn(n_e, h, scale=1.0).to(torch.bfloat16)
            sd[f"{m}.gate.e_score_correction_bias"] = randn(n_e, scale=0.1)
            for e in range(n_e):
                for proj, shape in (
                    ("gate_proj", (inter, h)),
                    ("up_proj", (inter, h)),
                    ("down_proj", (h, inter)),
                ):
                    name = f"{m}.experts.{e}.{proj}"
                    if expert_format == "mxfp4":
                        mxfp4(name, *shape)
                    else:
                        fp8(name, randn(*shape))
        else:
            inter = c["intermediate_size"]
            fp8(f"{m}.gate_proj", randn(inter, h))
            fp8(f"{m}.up_proj", randn(inter, h))
            fp8(f"{m}.down_proj", randn(h, inter))
    # The checkpoint also holds the multi-token-prediction modules, the vision
    # tower and the audio encoder. The text decoder does not read them.
    sd["model.mtp.layers.0.enorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
    sd["visual.patch_embed.proj.weight"] = torch.ones(8, 8, dtype=torch.bfloat16)
    sd["audio_encoder.projection.mlp.0.weight"] = torch.ones(8, dtype=torch.bfloat16)
    sd["speech_embeddings.0.weight"] = torch.ones(8, 8, dtype=torch.bfloat16)
    return sd


def write_tiny_checkpoint(
    path: str, seed: int = 42, expert_format: str = "mxfp4"
) -> str:
    """Write the tiny checkpoint (two shards and an index) into ``path``."""
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    sd = tiny_state_dict(seed, expert_format)
    names = sorted(sd)
    half = len(names) // 2
    shards = {
        "model-00001-of-00002.safetensors": names[:half],
        "model-00002-of-00002.safetensors": names[half:],
    }
    weight_map = {}
    for fname, keys in shards.items():
        save_file(
            {k: sd[k].contiguous() for k in keys},
            os.path.join(path, fname),
            metadata={"format": "pt"},
        )
        weight_map.update({k: fname for k in keys})
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)
    config = dict(TINY_CONFIG)
    if expert_format != "mxfp4":
        config["quantization_config"] = {
            **config["quantization_config"],
            "store_dtype": expert_format,
        }
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return path


def read_tensor(checkpoint_dir: str, name: str) -> torch.Tensor:
    """Read one tensor of a sharded safetensors checkpoint."""
    from safetensors import safe_open

    with open(os.path.join(checkpoint_dir, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    with safe_open(os.path.join(checkpoint_dir, weight_map[name]), "pt") as f:
        return f.get_tensor(name)


def dequantized_weight(
    checkpoint_dir: str, prefix: str, dtype: torch.dtype, chunks: int
) -> torch.Tensor:
    """Return ``<prefix>.weight`` of a checkpoint, dequantized if quantized."""
    w = read_tensor(checkpoint_dir, f"{prefix}.weight")
    try:
        s = read_tensor(checkpoint_dir, f"{prefix}.weight_scale_inv")
        return reference_dequant(w, s, dtype, chunks)
    except KeyError:
        pass
    try:
        s = read_tensor(checkpoint_dir, f"{prefix}.weight_scale")
        return reference_mxfp4(w, s, dtype)
    except KeyError:
        return w.to(dtype)


def reference_qkv(
    checkpoint_dir: str, layer: int, config: dict, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the plain q, k and v weights of one layer of a checkpoint."""
    chunks = config["num_key_value_heads"]
    fused = dequantized_weight(
        checkpoint_dir, f"model.layers.{layer}.self_attn.qkv_proj", dtype, chunks
    )
    return split_fused_qkv(
        fused,
        config["num_attention_heads"],
        _kv_heads(config, layer),
        config["head_dim"],
        config["v_head_dim"],
        chunks,
    )


# ── Reference model ─────────────────────────────────────────────────────


def _load_config(checkpoint_dir: str) -> dict:
    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        return json.load(f)


def reference_weights(
    checkpoint_dir: str, dtype: torch.dtype, workers: int = 16
) -> dict[str, torch.Tensor]:
    """Read the text decoder weights of a checkpoint for ``MiMoV2Reference``.

    The fused ``qkv_proj`` is split into ``q_proj``, ``k_proj`` and
    ``v_proj``. FP8 weights become ``(fp8.float() * scale).to(dtype)``. MXFP4
    expert weights are stored in bf16, which holds every MXFP4 value exactly,
    and ``MiMoV2Reference`` casts them to the compute dtype in each expert
    call; this gives the same result as an fp32 copy at half its memory.
    Other weights are cast to ``dtype``. The vision, audio and
    multi-token-prediction tensors are not read.
    """
    from safetensors import safe_open

    config = _load_config(checkpoint_dir)
    chunks = config["num_key_value_heads"]
    with open(os.path.join(checkpoint_dir, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    text = ("model.embed_tokens.", "model.layers.", "model.norm.", "lm_head.")
    by_file: dict[str, list[str]] = {}
    for key, fname in weight_map.items():
        if key.startswith(text) and not key.endswith("_scale_inv"):
            if not key.endswith(".weight_scale"):
                by_file.setdefault(fname, []).append(key)

    def read_file(fname):
        out = {}
        with safe_open(os.path.join(checkpoint_dir, fname), "pt") as f:
            names = set(f.keys())

            def get(name):
                if name in names:
                    return f.get_tensor(name)
                return read_tensor(checkpoint_dir, name)

            for key in by_file[fname]:
                w = f.get_tensor(key)
                base = key[: -len(".weight")] if key.endswith(".weight") else None
                if base and f"{key}_scale_inv" in weight_map:
                    w = reference_dequant(w, get(f"{key}_scale_inv"), dtype, chunks)
                elif base and f"{key}_scale" in weight_map:
                    w = reference_mxfp4(w, get(f"{key}_scale"), torch.bfloat16)
                else:
                    w = w.to(dtype)
                out[key] = w
        return out

    weights: dict[str, torch.Tensor] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(read_file, sorted(by_file)):
            weights.update(part)

    for i in range(config["num_hidden_layers"]):
        a = f"model.layers.{i}.self_attn"
        fused = weights.pop(f"{a}.qkv_proj.weight")
        q, k, v = split_fused_qkv(
            fused,
            config["num_attention_heads"],
            _kv_heads(config, i),
            config["head_dim"],
            config["v_head_dim"],
            chunks,
        )
        weights[f"{a}.q_proj.weight"] = q.contiguous()
        weights[f"{a}.k_proj.weight"] = k.contiguous()
        weights[f"{a}.v_proj.weight"] = v.contiguous()
    return weights


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, n, s, d = x.shape
    return x[:, :, None].expand(b, n, n_rep, s, d).reshape(b, n * n_rep, s, d)


class MiMoV2Reference:
    """A torch transcription of the MiMo-V2 text decoder of the remote code.

    The computation follows ``MiMoV2ForCausalLM`` of the checkpoint's
    ``modeling_mimo_v2.py`` with eager attention, in the model dtype:

    * RMSNorm: fp32 statistics, the normalized value rounded to the dtype and
      multiplied by the weight.
    * Attention: the plain ``[Q | K | V]`` projection, V multiplied by
      ``attention_value_scale``, rotate-half RoPE on the first
      ``int(head_dim * partial_rotary_factor)`` channels with cos and sin
      rounded to the dtype (theta ``rope_theta`` in the full layers and
      ``swa_rope_theta`` in the sliding layers), scores times
      ``head_dim ** -0.5`` plus an additive mask, the sink logit appended as a
      last column in the sliding layers, the row maximum subtracted, softmax
      in fp32 rounded to the dtype, the sink column dropped.
    * MoE: router logits in fp32, sigmoid scores, selection by the scores plus
      the correction bias, weights from the scores normalized over the top-k,
      the expert outputs times their weights added in fp32.
    * A sliding layer attends to the ``sliding_window`` last positions,
      including the query position.

    The call interface is the one ``generate_reference_logits`` and
    ``generate_teacher_forced_logits`` use: ``model(input_ids,
    cache_position=..., past_key_values=..., use_cache=True,
    return_dict=True)`` returns an object with ``logits`` and
    ``past_key_values``.
    """

    def __init__(self, config: dict, weights: dict[str, torch.Tensor], dtype):
        self.c = config
        self.w = weights
        self.dtype = dtype
        self.config = SimpleNamespace(dtype=dtype, torch_dtype=dtype)
        head_dim = config["head_dim"]
        factor = config.get("partial_rotary_factor")
        if factor is None:
            factor = (config.get("rope_parameters") or {}).get(
                "partial_rotary_factor", 1.0
            )
        self.rope_dim = int(head_dim * factor)
        theta = config.get("rope_theta")
        if theta is None:
            theta = config["rope_parameters"]["rope_theta"]
        self.theta = float(theta)
        self.swa_theta = float(config.get("swa_rope_theta") or theta)
        self.eps = config["layernorm_epsilon"]
        self.v_scale = config.get("attention_value_scale")
        scaling = config.get("routed_scaling_factor")
        self.routed_scaling = 1.0 if scaling is None else scaling

    def eval(self):
        return self

    def cast_(self, dtype: torch.dtype) -> "MiMoV2Reference":
        """Cast every weight to ``dtype`` in place, as a load in ``dtype`` does.

        MXFP4 expert weights stay in bf16 storage: bf16 holds them exactly.
        """
        for key, value in list(self.w.items()):
            if value.dtype != torch.bfloat16 or ".experts." not in key:
                self.w[key] = value.to(dtype)
        self.dtype = dtype
        self.config.dtype = self.config.torch_dtype = dtype
        return self

    def __call__(self, input_ids, **kwargs):
        return self.forward(input_ids, **kwargs)

    def _norm(self, x, name):
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.w[name] * h.to(x.dtype)

    def _linear(self, x, name):
        return F.linear(x, self.w[name].to(x.dtype))

    def _rope(self, positions, theta, dtype):
        dim = self.rope_dim
        inv = 1.0 / (
            theta ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim)
        )
        freqs = positions.float()[:, None] * inv[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def _attention(self, i, x, positions, cache):
        c = self.c
        p = f"model.layers.{i}.self_attn"
        swa = c["hybrid_layer_pattern"][i] == 1
        n_heads, n_kv = c["num_attention_heads"], _kv_heads(c, i)
        d, dv = c["head_dim"], c["v_head_dim"]
        b, t, _ = x.shape
        q = self._linear(x, f"{p}.q_proj.weight").view(b, t, n_heads, d)
        k = self._linear(x, f"{p}.k_proj.weight").view(b, t, n_kv, d)
        v = self._linear(x, f"{p}.v_proj.weight").view(b, t, n_kv, dv)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if self.v_scale is not None:
            v = v * self.v_scale
        cos, sin = self._rope(positions, self.swa_theta if swa else self.theta, x.dtype)
        cos, sin = cos[None, None], sin[None, None]
        rd = self.rope_dim
        q = torch.cat(
            (q[..., :rd] * cos + _rotate_half(q[..., :rd]) * sin, q[..., rd:]), -1
        )
        k = torch.cat(
            (k[..., :rd] * cos + _rotate_half(k[..., :rd]) * sin, k[..., rd:]), -1
        )
        if cache[i] is not None:
            k = torch.cat((cache[i][0], k), dim=2)
            v = torch.cat((cache[i][1], v), dim=2)
        cache[i] = (k, v)
        key = _repeat_kv(k, n_heads // n_kv)
        value = _repeat_kv(v, n_heads // n_kv)
        scores = torch.matmul(q, key.transpose(2, 3)) * (d**-0.5)
        k_pos = torch.arange(key.shape[2])
        allowed = k_pos[None, :] <= positions[:, None]
        if swa:
            allowed &= positions[:, None] - k_pos[None, :] < c["sliding_window"]
        mask = torch.zeros(allowed.shape, dtype=x.dtype)
        mask = mask.masked_fill(~allowed, torch.finfo(x.dtype).min)
        scores = scores + mask
        sink_name = f"{p}.attention_sink_bias"
        if sink_name in self.w:
            sinks = self.w[sink_name].reshape(1, -1, 1, 1).expand(b, -1, t, 1)
            scores = torch.cat((scores, sinks.to(scores.dtype)), dim=-1)
        scores = scores - scores.max(dim=-1, keepdim=True).values
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(x.dtype)
        if sink_name in self.w:
            probs = probs[..., :-1]
        out = torch.matmul(probs, value).transpose(1, 2).reshape(b, t, n_heads * dv)
        return self._linear(out, f"{p}.o_proj.weight")

    def _mlp(self, x, p):
        gate = self._linear(x, f"{p}.gate_proj.weight")
        up = self._linear(x, f"{p}.up_proj.weight")
        return self._linear(F.silu(gate) * up, f"{p}.down_proj.weight")

    def route(self, x, p):
        """Return the top-k expert ids and weights of the remote-code router."""
        c = self.c
        n_e, top_k = c["n_routed_experts"], c["num_experts_per_tok"]
        n_group = c.get("n_group") or 1
        topk_group = c.get("topk_group") or 1
        h = x.reshape(-1, x.shape[-1])
        logits = F.linear(h.float(), self.w[f"{p}.gate.weight"].float())
        scores = logits.sigmoid()
        choice = scores + self.w[f"{p}.gate.e_score_correction_bias"].unsqueeze(0)
        n = choice.shape[0]
        group_scores = choice.view(n, n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores).scatter_(1, group_idx, 1)
        score_mask = group_mask.unsqueeze(-1).expand(n, n_group, n_e // n_group)
        choice = choice.masked_fill(~score_mask.reshape(n, -1).bool(), float("-inf"))
        idx = torch.topk(choice, k=top_k, dim=-1, sorted=False)[1]
        weights = scores.gather(1, idx)
        if top_k > 1 and c.get("norm_topk_prob", True):
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return idx, weights * self.routed_scaling

    def _moe(self, x, p):
        shape = x.shape
        idx, weights = self.route(x, p)
        h = x.reshape(-1, shape[-1])
        out = torch.zeros(h.shape, dtype=weights.dtype)
        for e in range(self.c["n_routed_experts"]):
            tokens, slots = torch.where(idx == e)
            if tokens.numel() == 0:
                continue
            y = self._mlp(h[tokens], f"{p}.experts.{e}")
            out.index_add_(0, tokens, y * weights[tokens, slots].unsqueeze(-1))
        return out.to(x.dtype).view(shape)

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        cache_position=None,
        past_key_values=None,
        use_cache=True,
        return_dict=True,
        **kwargs,
    ):
        c = self.c
        n_layers = c["num_hidden_layers"]
        cache = past_key_values if past_key_values is not None else [None] * n_layers
        if cache_position is None:
            start = 0 if cache[0] is None else cache[0][0].shape[2]
            cache_position = torch.arange(start, start + input_ids.shape[1])
        positions = cache_position.long()
        x = F.embedding(input_ids, self.w["model.embed_tokens.weight"])
        for i in range(n_layers):
            p = f"model.layers.{i}"
            h = self._norm(x, f"{p}.input_layernorm.weight")
            x = x + self._attention(i, h, positions, cache)
            h = self._norm(x, f"{p}.post_attention_layernorm.weight")
            if c["moe_layer_freq"][i]:
                x = x + self._moe(h, f"{p}.mlp")
            else:
                x = x + self._mlp(h, f"{p}.mlp")
        x = self._norm(x, "model.norm.weight")
        logits = self._linear(x, "lm_head.weight")
        return SimpleNamespace(logits=logits, past_key_values=cache)


def load_reference(checkpoint_dir: str, dtype: torch.dtype) -> MiMoV2Reference:
    """Build ``MiMoV2Reference`` from a checkpoint directory in ``dtype``."""
    return MiMoV2Reference(
        _load_config(checkpoint_dir), reference_weights(checkpoint_dir, dtype), dtype
    )


class SingleLoadReference:
    """Load the reference one time in fp32, then cast that copy for bf16.

    ``get_cached_reference_goldens`` calls the loader once in fp32 and once in
    the target dtype. This loader keeps the fp32 model and casts its weights
    in place to the target dtype for the second call (``cast_``), as a load
    of the checkpoint in that dtype would give them. The MXFP4 expert weights
    stay in their exact bf16 storage in both passes.
    """

    def __init__(self):
        self._fp32 = None

    def __call__(self, model_checkpoint: str, dtype: torch.dtype, config=None):
        start = time.time()
        if dtype == torch.float32 or self._fp32 is None:
            model = load_reference(model_checkpoint, dtype)
            if dtype == torch.float32:
                self._fp32 = model
        else:
            model, self._fp32 = self._fp32, None
            model.cast_(dtype)
        print(f"[Goldens] {dtype} reference ready after {time.time() - start:.0f}s")
        return model


def flash_config(c: dict):
    """Return the transformers ``MiMoV2FlashConfig`` of a MiMo-V2 config dict.

    MiMo-V2-Flash has the text decoder of MiMo-V2 with the sliding layers at
    twice the KV heads of the full layers. The config uses eager attention,
    the attention of transformers that applies the sinks.
    """
    from transformers import MiMoV2FlashConfig

    if c["swa_num_key_value_heads"] != 2 * c["num_key_value_heads"]:
        raise ValueError("The transformers class needs twice the KV heads in SWA.")
    rope = {"rope_type": "default", "partial_rotary_factor": c["partial_rotary_factor"]}
    config = MiMoV2FlashConfig(
        vocab_size=c["vocab_size"],
        hidden_size=c["hidden_size"],
        intermediate_size=c["intermediate_size"],
        moe_intermediate_size=c["moe_intermediate_size"],
        num_hidden_layers=c["num_hidden_layers"],
        num_attention_heads=c["num_attention_heads"],
        num_key_value_heads=c["num_key_value_heads"],
        head_dim=c["head_dim"],
        v_head_dim=c["v_head_dim"],
        rms_norm_eps=c["layernorm_epsilon"],
        sliding_window=c["sliding_window"],
        attention_value_scale=c["attention_value_scale"],
        n_routed_experts=c["n_routed_experts"],
        num_experts_per_tok=c["num_experts_per_tok"],
        layer_types=[
            "sliding_attention" if t == 1 else "full_attention"
            for t in c["hybrid_layer_pattern"]
        ],
        mlp_layer_types=["sparse" if f else "dense" for f in c["moe_layer_freq"]],
        rope_parameters={
            "full_attention": {**rope, "rope_theta": float(c["rope_theta"])},
            "sliding_attention": {**rope, "rope_theta": float(c["swa_rope_theta"])},
        },
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    return config


def transformers_flash_model(checkpoint_dir: str, dtype=torch.float32):
    """Build the transformers ``MiMoV2FlashForCausalLM`` with a checkpoint's weights.

    The transformers class is an implementation of the same text decoder that
    is independent of the transcription above, with the split q/k/v layout.
    The experts become the stacked ``gate_up_proj`` and ``down_proj`` of
    transformers.
    """
    from transformers import MiMoV2FlashForCausalLM

    c = _load_config(checkpoint_dir)
    config = flash_config(c)
    model = MiMoV2FlashForCausalLM(config).to(dtype).eval()
    w = reference_weights(checkpoint_dir, dtype)
    sd = {}
    for key, value in w.items():
        if ".experts." in key or key.endswith("attention_sink_bias"):
            continue
        sd[key] = value.to(dtype)
    for i in range(c["num_hidden_layers"]):
        p = f"model.layers.{i}"
        sink = f"{p}.self_attn.attention_sink_bias"
        if sink in w:
            sd[f"{p}.self_attn.sinks"] = w[sink].to(dtype)
        if c["moe_layer_freq"][i]:
            n_e = c["n_routed_experts"]
            e = f"{p}.mlp.experts"
            sd[f"{e}.gate_up_proj"] = torch.stack(
                [
                    torch.cat(
                        (w[f"{e}.{j}.gate_proj.weight"], w[f"{e}.{j}.up_proj.weight"])
                    )
                    for j in range(n_e)
                ]
            ).to(dtype)
            sd[f"{e}.down_proj"] = torch.stack(
                [w[f"{e}.{j}.down_proj.weight"] for j in range(n_e)]
            ).to(dtype)
            sd[f"{p}.mlp.gate.e_score_correction_bias"] = w[
                f"{p}.mlp.gate.e_score_correction_bias"
            ].float()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if "rotary_emb" not in k]
    if missing or unexpected:
        raise RuntimeError(f"missing {missing[:4]}, unexpected {unexpected[:4]}")
    return model


def register_tiny_hf_config() -> type:
    """Register a transformers config class for ``model_type`` ``mimo_v2``.

    transformers has no config class for ``mimo_v2``; the published checkpoint
    ships one as remote code. The tiny checkpoint has no remote code, so the
    engine test registers this class, which keeps every ``config.json`` key as
    an attribute and maps ``rope_parameters`` to ``rope_scaling``, as the
    remote config does. Processes that the test forks inherit the
    registration.
    """
    from transformers import AutoConfig, PretrainedConfig

    class TinyMiMoV2HFConfig(PretrainedConfig):
        model_type = "mimo_v2"

        def __init__(self, **kwargs):
            rope = kwargs.pop("rope_parameters", None)
            if kwargs.get("rope_scaling") is None:
                kwargs["rope_scaling"] = rope
            super().__init__(**kwargs)

    AutoConfig.register("mimo_v2", TinyMiMoV2HFConfig, exist_ok=True)
    return TinyMiMoV2HFConfig


# ── TP threads ──────────────────────────────────────────────────────────


class ThreadGroup:
    """The collectives of a TP group in which each thread is one rank.

    Each rank combines the tensors of all ranks in rank order, so every rank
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

    def exchange(self, rank: int, x: torch.Tensor) -> list[torch.Tensor]:
        self._slots[rank] = x
        self._barrier.wait()
        values = list(self._slots)
        self._barrier.wait()
        return values


class _RankView:
    def __init__(self, group: ThreadGroup, rank: int):
        self._group = group
        self.rank_in_group = rank
        self.world_size = group.world_size

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        values = self._group.exchange(self.rank_in_group, x)
        out = values[0].clone()
        for v in values[1:]:
            out = out + v
        return out

    def all_gather(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        return torch.cat(self._group.exchange(self.rank_in_group, x), dim=dim)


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


# ── KV cache and attention metadata without the vLLM runner ─────────────

BLOCK_SIZE = 16
NUM_BLOCKS = 64
# The value of an empty cache slot. An unmasked read of an empty slot gives a
# large score, so a mask error shows. A finite value keeps a masked read (a
# zero weight times the value) finite.
EMPTY_SLOT_VALUE = 1.0e4


def make_kv_caches(model, num_blocks=NUM_BLOCKS, block_size=BLOCK_SIZE):
    """Allocate one K and one V cache for each layer and bind them to the model.

    The caches use the layout ``[num_blocks, kv_heads, block_size, slot]`` and
    start with ``EMPTY_SLOT_VALUE``.
    """
    caches = {}
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        shape = (num_blocks, attn.kv_per_rank, block_size, attn.padded_head_dim)
        k = torch.full(shape, EMPTY_SLOT_VALUE, dtype=attn.dtype)
        v = torch.full(shape, EMPTY_SLOT_VALUE, dtype=attn.dtype)
        caches[f"layers.{i}.self_attn"] = [k, v]
    model.bind_kv_cache(caches)
    return caches


def slots_for(block_row: torch.Tensor, positions: torch.Tensor, block_size: int):
    """Return the flat cache slot of each position of one sequence."""
    blocks = block_row[positions // block_size]
    return blocks * block_size + positions % block_size


def make_metadata(
    num_layers: int,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    max_query_len: int,
    block_size: int = BLOCK_SIZE,
    **extra,
) -> dict:
    """Build the per-layer attention metadata in the form of the 0.32 runner.

    The decode token threshold is 1: a step with one token for each sequence
    is a decode step, and a step with more tokens is a prefill step.
    """
    meta = {
        "block_table_tensor": block_table.to(torch.int32),
        "slot_mapping": slot_mapping.to(torch.int64),
        "max_query_len": max_query_len,
        "block_size": block_size,
        "decode_token_threshold": 1,
        **extra,
    }
    return {f"layers.{i}.self_attn": meta for i in range(num_layers)}


def block_table_for(num_seqs: int, blocks_per_seq: int) -> torch.Tensor:
    """Give each sequence its own blocks. Block 0 is the null block."""
    ids = torch.arange(num_seqs * blocks_per_seq) + 1
    return ids.view(num_seqs, blocks_per_seq)


def run_prefill_then_decode(
    model, prompts: torch.Tensor, decode_ids: torch.Tensor, rank=None
):
    """Prefill each prompt alone, then decode all sequences together.

    Args:
        model: The implementation with bound KV caches.
        prompts: ``[B, S]`` prompt token ids.
        decode_ids: ``[B, N]`` token ids to feed in the decode steps.
        rank: The TP rank tensor, or None at TP 1.

    Returns:
        ``[B, 1 + N, V]`` fp32 logits: the last prefill position, then each
        decode step.
    """
    n_layers = len(model.model.layers)
    b, s = prompts.shape
    n = decode_ids.shape[1]
    nblk = -(-(s + n) // BLOCK_SIZE)
    table = block_table_for(b, nblk)
    out = [[] for _ in range(b)]
    for i in range(b):
        pos = torch.arange(s)
        slots = slots_for(table[i], pos, BLOCK_SIZE)
        meta = make_metadata(n_layers, table[i : i + 1], slots, s)
        logits = model(
            input_ids=prompts[i], positions=pos, attn_metadata=meta, rank=rank
        )
        out[i].append(logits[-1].float())
    for step in range(n):
        pos = torch.full((b,), s + step)
        slots = torch.stack(
            [slots_for(table[i], pos[i : i + 1], BLOCK_SIZE)[0] for i in range(b)]
        )
        meta = make_metadata(n_layers, table, slots, 1)
        logits = model(
            input_ids=decode_ids[:, step], positions=pos, attn_metadata=meta, rank=rank
        )
        for i in range(b):
            out[i].append(logits[i].float())
    return torch.stack([torch.stack(o) for o in out])
