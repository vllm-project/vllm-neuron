# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared constants and a tiny-checkpoint writer for the DeepSeek-V4-Flash tests.

``write_tiny_checkpoint`` writes a random-weight checkpoint in the storage
format of ``deepseek-ai/DeepSeek-V4-Flash``: the same tensor names, FP8 e4m3
weights with one e8m0 scale for each 128 x 128 block, FP4 e2m1 routed experts
(two values in each int8 byte, one e8m0 scale for each 1 x 32 block), and the
BF16, FP32 and int64 tensors of the original files. The model sizes are small,
so the CPU tests can load it both with this folder's model and with the
HuggingFace ``DeepseekV4ForCausalLM``.
"""

import json
import math
import os

import torch
import torch.nn.functional as F

ARCHITECTURE = "DeepseekV4ForCausalLM"
MODEL_ID = "deepseek-ai/DeepSeek-V4-Flash"
# The revision of MODEL_ID that the tests and the README pin.
REVISION = "60d8d70770c6776ff598c94bb586a859a38244f1"

# The fields of the config.json of MODEL_ID at REVISION.
FLASH_CONFIG = {
    "architectures": ["DeepseekV4ForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 0,
    "eos_token_id": 1,
    "expert_dtype": "fp4",
    "hc_eps": 1e-06,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "head_dim": 512,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "index_head_dim": 128,
    "index_n_heads": 64,
    "index_topk": 512,
    "initializer_range": 0.02,
    "max_position_embeddings": 1048576,
    "model_type": "deepseek_v4",
    "moe_intermediate_size": 2048,
    "n_routed_experts": 256,
    "n_shared_experts": 1,
    "norm_topk_prob": True,
    "num_attention_heads": 64,
    "num_experts_per_tok": 6,
    "num_hidden_layers": 43,
    "num_hash_layers": 3,
    "num_key_value_heads": 1,
    "num_nextn_predict_layers": 1,
    "o_groups": 8,
    "o_lora_rank": 1024,
    "q_lora_rank": 1024,
    "qk_rope_head_dim": 64,
    "quantization_config": {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "scale_fmt": "ue8m0",
        "weight_block_size": [128, 128],
    },
    "rms_norm_eps": 1e-06,
    "rope_scaling": {
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 16,
        "original_max_position_embeddings": 65536,
        "type": "yarn",
    },
    "rope_theta": 10000,
    "routed_scaling_factor": 1.5,
    "scoring_func": "sqrtsoftplus",
    "sliding_window": 128,
    "swiglu_limit": 10.0,
    "tie_word_embeddings": False,
    "topk_method": "noaux_tc",
    "torch_dtype": "bfloat16",
    "transformers_version": "4.57.1",
    "use_cache": True,
    "vocab_size": 129280,
    "compress_rope_theta": 160000,
    "compress_ratios": [0, 0] + [4, 128] * 20 + [4, 0],
}

# A small model with every layer type of DeepSeek-V4-Flash: a sliding layer,
# two CSA layers (ratio 4) and one HCA layer (ratio 128), hash routing in the
# first 2 layers and biased top-k routing in the others. All FP8 weight
# dimensions are multiples of the 128 x 128 scale block. A sequence of up to
# 4 * index_topk = 256 tokens keeps every CSA entry inside the indexer top-k,
# so the HuggingFace model (which runs the indexer) and this folder's model
# (which does not) compute the same function. The sliding window of 32 tokens
# and the HCA ratio of 128 are both reachable inside 256 tokens.
TINY_CONFIG = {
    **FLASH_CONFIG,
    "hidden_size": 256,
    "head_dim": 128,
    "qk_rope_head_dim": 16,
    "num_attention_heads": 4,
    "o_groups": 2,
    "o_lora_rank": 128,
    "q_lora_rank": 128,
    "index_head_dim": 32,
    "index_n_heads": 4,
    "index_topk": 64,
    "moe_intermediate_size": 128,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "num_hidden_layers": 4,
    "num_hash_layers": 2,
    "num_nextn_predict_layers": 0,
    "sliding_window": 32,
    "vocab_size": 512,
    "compress_ratios": [0, 4, 128, 4],
}

FP8_BLOCK = 128
FP4_BLOCK = 32
FP8_MAX = 448.0
FP4_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)  # fmt: skip


def quantize_fp8_block(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the e4m3 weight and the e8m0 scale of each 128 x 128 block of ``w``.

    Example:
        >>> q, s = quantize_fp8_block(torch.randn(256, 128))
        >>> q.dtype, s.shape
        (torch.float8_e4m3fn, torch.Size([2, 1]))
    """
    rows, cols = w.shape
    br, bc = math.ceil(rows / FP8_BLOCK), math.ceil(cols / FP8_BLOCK)
    padded = F.pad(w.float(), (0, bc * FP8_BLOCK - cols, 0, br * FP8_BLOCK - rows))
    blocks = padded.view(br, FP8_BLOCK, bc, FP8_BLOCK)
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    scale = torch.exp2(torch.ceil(torch.log2(amax / FP8_MAX)))
    q = (blocks / scale[:, None, :, None]).view(br * FP8_BLOCK, bc * FP8_BLOCK)
    return q[:rows, :cols].to(torch.float8_e4m3fn), scale.to(torch.float8_e8m0fnu)


def random_fp4(out_dim: int, in_dim: int, gen: torch.Generator, log2_scale=(-8, -6)):
    """Return a random packed FP4 weight ``[out, in / 2]`` int8 and its e8m0 scale.

    The low nibble of each byte is the even column and the high nibble is the
    odd column.

    Example:
        >>> q, s = random_fp4(4, 64, torch.Generator().manual_seed(0))
        >>> q.shape, s.shape
        (torch.Size([4, 32]), torch.Size([4, 2]))
    """
    idx = torch.randint(0, 16, (out_dim, in_dim), generator=gen, dtype=torch.int32)
    packed = (idx[:, 0::2] | (idx[:, 1::2] << 4)).to(torch.uint8).view(torch.int8)
    lo, hi = log2_scale
    exp = torch.randint(lo, hi + 1, (out_dim, in_dim // FP4_BLOCK), generator=gen)
    return packed, torch.exp2(exp.float()).to(torch.float8_e8m0fnu)


def tiny_state(cfg: dict, seed: int = 0) -> dict[str, torch.Tensor]:
    """Return random tensors with the names, dtypes and layouts of the checkpoint."""
    gen = torch.Generator().manual_seed(seed)

    def randn(*shape, std=1.0):
        return torch.randn(*shape, generator=gen) * std

    def norm_w(n):
        return (1.0 + 0.1 * randn(n)).to(torch.bfloat16)

    h, d = cfg["hidden_size"], cfg["head_dim"]
    n_heads, hc = cfg["num_attention_heads"], cfg["hc_mult"]
    q_rank, o_rank, groups = cfg["q_lora_rank"], cfg["o_lora_rank"], cfg["o_groups"]
    inter, n_exp = cfg["moe_intermediate_size"], cfg["n_routed_experts"]
    top_k, vocab = cfg["num_experts_per_tok"], cfg["vocab_size"]
    out: dict[str, torch.Tensor] = {}

    def fp8(name, rows, cols, std):
        q, s = quantize_fp8_block(randn(rows, cols, std=std))
        out[f"{name}.weight"], out[f"{name}.scale"] = q, s

    out["embed.weight"] = randn(vocab, h).to(torch.bfloat16)
    out["head.weight"] = randn(vocab, h, std=0.05).to(torch.bfloat16)
    out["norm.weight"] = norm_w(h)
    out["hc_head_fn"] = randn(hc, hc * h, std=0.02)
    out["hc_head_base"] = randn(hc, std=0.5)
    out["hc_head_scale"] = 1.0 + 0.1 * randn(1)
    for i in range(cfg["num_hidden_layers"]):
        p = f"layers.{i}"
        ratio = cfg["compress_ratios"][i]
        a = f"{p}.attn"
        fp8(f"{a}.wq_a", q_rank, h, 0.05)
        out[f"{a}.q_norm.weight"] = norm_w(q_rank)
        fp8(f"{a}.wq_b", n_heads * d, q_rank, 0.05)
        fp8(f"{a}.wkv", d, h, 0.05)
        out[f"{a}.kv_norm.weight"] = norm_w(d)
        fp8(f"{a}.wo_a", groups * o_rank, n_heads // groups * d, 0.05)
        fp8(f"{a}.wo_b", h, groups * o_rank, 0.05)
        out[f"{a}.attn_sink"] = randn(n_heads)
        if ratio:
            width = 2 * d if ratio == 4 else d
            c = f"{a}.compressor"
            out[f"{c}.ape"] = randn(ratio, width, std=0.1)
            out[f"{c}.norm.weight"] = norm_w(d)
            out[f"{c}.wgate.weight"] = randn(width, h, std=0.05).to(torch.bfloat16)
            out[f"{c}.wkv.weight"] = randn(width, h, std=0.05).to(torch.bfloat16)
        if ratio == 4:
            x = f"{a}.indexer"
            idx_d, idx_h = cfg["index_head_dim"], cfg["index_n_heads"]
            out[f"{x}.compressor.ape"] = randn(4, 2 * idx_d, std=0.1)
            out[f"{x}.compressor.norm.weight"] = norm_w(idx_d)
            out[f"{x}.compressor.wgate.weight"] = randn(2 * idx_d, h, std=0.05).to(
                torch.bfloat16
            )
            out[f"{x}.compressor.wkv.weight"] = randn(2 * idx_d, h, std=0.05).to(
                torch.bfloat16
            )
            out[f"{x}.weights_proj.weight"] = randn(idx_h, h, std=0.05).to(
                torch.bfloat16
            )
            fp8(f"{x}.wq_b", idx_h * idx_d, q_rank, 0.05)
        out[f"{p}.attn_norm.weight"] = norm_w(h)
        out[f"{p}.ffn_norm.weight"] = norm_w(h)
        for site in ("attn", "ffn"):
            out[f"{p}.hc_{site}_fn"] = randn((2 + hc) * hc, hc * h, std=0.02)
            out[f"{p}.hc_{site}_base"] = randn((2 + hc) * hc, std=0.5)
            out[f"{p}.hc_{site}_scale"] = 1.0 + 0.1 * randn(3)
        f_ = f"{p}.ffn"
        out[f"{f_}.gate.weight"] = randn(n_exp, h, std=0.05).to(torch.bfloat16)
        if i < cfg["num_hash_layers"]:
            ids = torch.stack(
                [torch.randperm(n_exp, generator=gen)[:top_k] for _ in range(vocab)]
            )
            out[f"{f_}.gate.tid2eid"] = ids.to(torch.int64)
        else:
            out[f"{f_}.gate.bias"] = randn(n_exp, std=0.1)
        for e in range(n_exp):
            x = f"{f_}.experts.{e}"
            for w, (o, n) in (
                ("w1", (inter, h)),
                ("w3", (inter, h)),
                ("w2", (h, inter)),
            ):
                q, s = random_fp4(o, n, gen)
                out[f"{x}.{w}.weight"], out[f"{x}.{w}.scale"] = q, s
        fp8(f"{f_}.shared_experts.w1", inter, h, 0.05)
        fp8(f"{f_}.shared_experts.w3", inter, h, 0.05)
        fp8(f"{f_}.shared_experts.w2", h, inter, 0.05)
    return out


def write_tiny_checkpoint(path: str, cfg: dict | None = None, seed: int = 0) -> str:
    """Write ``config.json`` and one safetensors file with an index. Return ``path``.

    Example:
        >>> write_tiny_checkpoint("/tmp/tiny_dsv4f")  # doctest: +SKIP
        '/tmp/tiny_dsv4f'
    """
    from safetensors.torch import save_file

    cfg = dict(TINY_CONFIG if cfg is None else cfg)
    os.makedirs(path, exist_ok=True)
    state = tiny_state(cfg, seed)
    name = "model-00001-of-00001.safetensors"
    save_file(state, os.path.join(path, name), metadata={"format": "pt"})
    index = {"metadata": {}, "weight_map": {k: name for k in sorted(state)}}
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(path, "generation_config.json"), "w") as f:
        json.dump({"bos_token_id": 0, "eos_token_id": 1}, f)
    return path


# Parameters that stay in FP32 in the BF16 reference: the entries of
# ``DeepseekV4PreTrainedModel._keep_in_fp32_modules_strict`` that the HF
# modules read in FP32. The norm weights of that list and the projections of
# ``_keep_in_fp32_modules`` stay in the target dtype: the HF modules feed their
# BF16 activations to them, and an FP32 weight there fails with a dtype
# mismatch on the CPU.
HF_FP32_MODULES = (
    "attn_hc",
    "ffn_hc",
    "hc_head",
    "sinks",
    "position_bias",
    "e_score_correction_bias",
)


def hf_reference_model(path: str, dtype: torch.dtype, config=None):
    """Build the HuggingFace ``DeepseekV4ForCausalLM`` from the checkpoint at ``path``.

    The function uses only HuggingFace code for the model and for the weights:
    ``DeepseekV4Config``, the ``deepseek_v4`` key renames and expert merges of
    ``transformers.conversion_mapping``, and ``Fp8Dequantize`` for the FP8 and
    FP4 tensors. It does not use the loaders or the modules of ``src/``.
    ``from_pretrained`` needs ``accelerate`` for an FP8 checkpoint on the CPU,
    so the function fills a meta-device model with the dequantized tensors
    instead. The multi-token prediction weights (``mtp.*``) are not loaded.

    Args:
        path: Directory with ``config.json``, ``model.safetensors.index.json``
            and the safetensors files.
        dtype: Dtype of the model. ``HF_FP32_MODULES`` stay in FP32.
        config: Accepted for the ``model_loader`` signature of the plugin's
            golden helpers. The function reads the config at ``path`` with the
            transformers ``DeepseekV4Config`` class, because vLLM registers a
            config class of its own for ``deepseek_v4``.

    Returns:
        The model in eval mode on the CPU, with eager attention.
    """
    import re
    from collections import defaultdict

    from safetensors import safe_open
    from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    from transformers.core_model_loading import WeightRenaming
    from transformers.integrations.finegrained_fp8 import Fp8Dequantize
    from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf

    cfg = hf.DeepseekV4Config.from_pretrained(path)
    if getattr(cfg, "quantization_config", None) is not None:
        del cfg.quantization_config
    cfg._attn_implementation = "eager"
    renames = [
        t
        for t in get_checkpoint_conversion_mapping("deepseek_v4")
        if isinstance(t, WeightRenaming)
    ]
    keep_fp32 = re.compile("|".join(re.escape(m) for m in HF_FP32_MODULES))
    dequant = Fp8Dequantize(None)._dequantize_one

    def hf_name(key: str) -> str:
        for rename in renames:
            key, _ = rename.rename_source_key(key)
        return key if key == "lm_head.weight" else f"model.{key}"

    def cast(name: str, t: torch.Tensor) -> torch.Tensor:
        if not t.is_floating_point():
            return t.long()
        return t.float() if keep_fp32.search(name) else t.to(dtype)

    with open(os.path.join(path, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    # Read one decoder layer at a time and merge its experts at once, so that
    # the host holds the separate expert tensors of one layer only.
    groups = defaultdict(list)
    for key in weight_map:
        if key.startswith("mtp.") or key.endswith(".scale"):
            continue
        parts = key.split(".")
        groups[int(parts[1]) if parts[0] == "layers" else -1].append(key)
    handles = {}

    def read(key: str) -> torch.Tensor:
        fname = weight_map[key]
        if fname not in handles:
            handles[fname] = safe_open(os.path.join(path, fname), framework="pt")
        return handles[fname].get_tensor(key)

    state = {}
    for layer in sorted(groups):
        experts = defaultdict(dict)
        for key in sorted(groups[layer]):
            t = read(key)
            scale_key = key.removesuffix(".weight") + ".scale"
            if key.endswith(".weight") and scale_key in weight_map:
                t = dequant(t, read(scale_key), torch.float32)
            parts = key.split(".")
            if "experts" in parts and "shared_experts" not in parts:
                e = parts.index("experts")
                base = hf_name(".".join(parts[: e + 1]) + ".").removesuffix(".")
                experts[base][(int(parts[e + 1]), parts[e + 2])] = t
                continue
            name = hf_name(key)
            state[name] = cast(name, t)
        for base, tensors in experts.items():
            n = max(e for e, _ in tensors) + 1
            gate_up = torch.stack(
                [torch.cat([tensors[(e, "w1")], tensors[(e, "w3")]]) for e in range(n)]
            )
            state[f"{base}.gate_up_proj"] = cast(f"{base}.gate_up_proj", gate_up)
            del gate_up
            down = torch.stack([tensors[(e, "w2")] for e in range(n)])
            state[f"{base}.down_proj"] = cast(f"{base}.down_proj", down)
            del down
        del experts

    with torch.device("meta"):
        model = hf.DeepseekV4ForCausalLM(cfg)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(
            f"The reference state does not match the HF model: missing "
            f"{missing[:3]}, unexpected {unexpected[:3]}."
        )
    # The rotary tables are non-persistent buffers, so build them again.
    for name, sub in list(model.named_modules()):
        if isinstance(sub, hf.DeepseekV4RotaryEmbedding):
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, hf.DeepseekV4RotaryEmbedding(cfg))
    meta = [
        n for n, t in (*model.named_parameters(), *model.named_buffers()) if t.is_meta
    ]
    if meta:
        raise RuntimeError(f"Reference tensors are not loaded, for example {meta[:3]}.")
    return model.eval()
