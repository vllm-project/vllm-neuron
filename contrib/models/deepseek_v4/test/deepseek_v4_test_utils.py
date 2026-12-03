# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the DeepSeek-V4 (deepseek-ai/DeepSeek-V4-Flash-0731) tests.

This file travels with the model. The test modules load it by file location
through ``test/_local_src.py`` (``_local_src.helper("deepseek_v4_test_utils")``),
and they reach the implementation under ``src/`` the same way.

The helpers give:

- The pinned checkpoint (``MODEL_ID`` at ``HF_REVISION``). ``CHECKPOINT_ENV``
  points at a local copy of the pinned revision. Without it,
  ``resolve_checkpoint`` downloads the pinned revision (about 167 GB) from the
  Hugging Face Hub, and ``resolve_config_dir`` downloads only its
  ``config.json`` and ``model.safetensors.index.json``.
- An independent HuggingFace reference loader. transformers dequantizes the
  FP8 and FP4 checkpoint weights, and the model runs with eager attention. It
  does not use the code under ``src/``.
- A tiny random checkpoint in the format of the real one (FP8 attention and
  shared-expert weights with [128, 128] block scales, packed FP4 routed
  experts with [1, 32] block scales, BF16 and FP32 tensors), for the CPU tests.
- A token-id tokenizer and a ``generate_fn`` for an ``LLM`` without a
  tokenizer, for the tiny checkpoint.
"""

from __future__ import annotations

import copy
import json
import os
import re

import torch

MODEL_ID = "deepseek-ai/DeepSeek-V4-Flash-0731"
HF_REVISION = "7872f01b1d1fe23eabc4c98b48bffcef5a386062"
CHECKPOINT_ENV = "DEEPSEEK_V4_CHECKPOINT_DIR"
ARCHITECTURE = "DeepseekV4ForCausalLM"
# The golden cache key of the integration test includes the pinned revision
# and the reference loader.
GOLDEN_VARIANT = f"rev-{HF_REVISION[:12]}-fp8-dequant-eager"

# The checkpoint keys of the multi-token-prediction modules. Speculative
# decoding is not supported, so the model does not load these keys.
MTP_PREFIX = "mtp."


# =============================================================================
# Checkpoint and reference
# =============================================================================


def resolve_checkpoint() -> str:
    """Return a local directory with the pinned checkpoint.

    ``DEEPSEEK_V4_CHECKPOINT_DIR`` gives a local copy of the pinned revision.
    Without it, the function downloads the pinned revision into the Hugging
    Face cache (about 167 GB) once, and later calls use that copy.
    """
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        if not os.path.isfile(os.path.join(local, "model.safetensors.index.json")):
            raise RuntimeError(
                f"{CHECKPOINT_ENV}={local} has no model.safetensors.index.json. "
                f"Point it at a local copy of {MODEL_ID} at revision {HF_REVISION}."
            )
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=HF_REVISION, max_workers=16)


def resolve_config_dir() -> str:
    """Return a directory with the pinned ``config.json`` and weight index.

    The function uses ``DEEPSEEK_V4_CHECKPOINT_DIR`` when it is set. Otherwise
    it downloads only the two files of the pinned revision (about 6 MB).
    """
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        return local
    from huggingface_hub import hf_hub_download

    path = None
    for name in ("config.json", "model.safetensors.index.json"):
        path = hf_hub_download(MODEL_ID, name, revision=HF_REVISION)
    return os.path.dirname(path)


# The checkpoint key renames of the transformers DeepSeek-V4 model, in the order
# that transformers applies them when it loads this checkpoint format
# (``get_checkpoint_conversion_mapping("deepseek_v4")`` in transformers 5.17).
# The routed experts are merged separately (see ``_expert_target``).
_HF_RENAMES = [
    (r"\.attn\.", ".self_attn."),
    (r"\.ffn\.", ".mlp."),
    (r"\.indexer\.compressor\.", ".compressor.indexer."),
    (r"^embed\.weight$", "embed_tokens.weight"),
    (r"^head\.weight$", "lm_head.weight"),
    (r"^hc_head_fn$", "hc_head.hc_fn"),
    (r"^hc_head_base$", "hc_head.hc_base"),
    (r"^hc_head_scale$", "hc_head.hc_scale"),
    (r"\.attn_norm\.", ".input_layernorm."),
    (r"\.ffn_norm\.", ".post_attention_layernorm."),
    (r"\.hc_attn_fn$", ".attn_hc.fn"),
    (r"\.hc_attn_base$", ".attn_hc.base"),
    (r"\.hc_attn_scale$", ".attn_hc.scale"),
    (r"\.hc_ffn_fn$", ".ffn_hc.fn"),
    (r"\.hc_ffn_base$", ".ffn_hc.base"),
    (r"\.hc_ffn_scale$", ".ffn_hc.scale"),
    (r"\.attn_sink$", ".sinks"),
    (r"\.indexer\.weights_proj\.", ".compressor.indexer.scorer.weights_proj."),
    (r"\.indexer\.wq_b\.", ".compressor.indexer.q_b_proj."),
    (r"\.norm\.", ".kv_norm."),
    (r"\.ape$", ".position_bias"),
    (r"\.wq_a\.", ".q_a_proj."),
    (r"\.self_attn\.wq_b\.", ".self_attn.q_b_proj."),
    (r"\.wkv\.", ".kv_proj."),
    (r"\.wgate\.", ".gate_proj."),
    (r"\.wo_a\.", ".o_a_proj."),
    (r"\.wo_b\.", ".o_b_proj."),
    (r"\.q_norm\.", ".q_a_norm."),
    (r"\.gate\.bias$", ".gate.e_score_correction_bias"),
    (r"\.shared_experts\.w1\.", ".shared_experts.gate_proj."),
    (r"\.shared_experts\.w2\.", ".shared_experts.down_proj."),
    (r"\.shared_experts\.w3\.", ".shared_experts.up_proj."),
]
_EXPERT_KEY = re.compile(r"^(layers\.\d+)\.ffn\.experts\.(\d+)\.(w[123])\.weight$")

_FP4_E2M1 = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def checkpoint_key_to_hf(key: str) -> str:
    """Return the transformers parameter name of a checkpoint key.

    A routed-expert key maps to the merged ``gate_up_proj`` or ``down_proj``
    parameter of its layer.

    Example:
        >>> checkpoint_key_to_hf("layers.3.attn.wq_a.weight")
        'model.layers.3.self_attn.q_a_proj.weight'
    """
    expert = _EXPERT_KEY.match(key)
    if expert is not None:
        layer, _, w = expert.groups()
        param = "down_proj" if w == "w2" else "gate_up_proj"
        return f"model.{layer}.mlp.experts.{param}"
    for pattern, replacement in _HF_RENAMES:
        key = re.sub(pattern, replacement, key)
    return key if key.startswith("lm_head.") else f"model.{key}"


def decode_e8m0(scale: torch.Tensor) -> torch.Tensor:
    """Decode a one-byte ue8m0 scale (``2 ** (byte - 127)``) to float32.

    A scale with a wider floating-point dtype holds the value directly.
    """
    if scale.element_size() != 1:
        return scale.to(torch.float32)
    raw = scale.contiguous().view(torch.uint8)
    return torch.exp2(raw.to(torch.float32) - 127.0)


def dequantize_reference(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize one checkpoint weight to float32 from its block scale.

    An FP8 weight ``[R, C]`` has one scale per ``[R / Sr, C / Sc]`` block. A
    packed FP4 weight ``[R, C / 2]`` (one-byte elements) holds two e2m1 values
    per byte, the even column in the low nibble, and has one scale per block
    of the unpacked ``[R, C]`` grid.
    """
    if weight.element_size() == 1 and not weight.is_floating_point():
        lut = torch.tensor(_FP4_E2M1, dtype=torch.float32)
        raw = weight.contiguous().view(torch.uint8)
        values = torch.stack([lut[(raw & 0x0F).long()], lut[(raw >> 4).long()]], -1)
        values = values.reshape(weight.shape[0], weight.shape[1] * 2)
    else:
        values = weight.to(torch.float32)
    s = decode_e8m0(scale)
    block_r = values.shape[0] // s.shape[0]
    block_c = -(-values.shape[1] // s.shape[1])
    s = s.repeat_interleave(block_r, dim=0).repeat_interleave(block_c, dim=1)
    return values * s[: values.shape[0], : values.shape[1]]


def transformers_config(path: str):
    """Return the transformers ``DeepseekV4Config`` of a checkpoint directory.

    vLLM registers its own ``DeepseekV4Config`` for the ``deepseek_v4`` model
    type with ``AutoConfig`` when it builds an engine. After that,
    ``AutoConfig.from_pretrained`` gives the vLLM class, which the transformers
    model cannot use. This function always gives the transformers class.
    """
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import (
        DeepseekV4Config,
    )

    return DeepseekV4Config.from_pretrained(path)


def load_hf_reference(model_checkpoint: str, dtype: torch.dtype, config=None):
    """Load the transformers DeepSeek-V4 model as the independent reference.

    The function builds ``DeepseekV4ForCausalLM`` of transformers from the
    config (without its quantization config), in ``dtype`` and with eager
    attention. It reads every checkpoint tensor except the ``mtp.*`` keys,
    dequantizes each FP8 and FP4 weight with its block scale
    (``dequantize_reference``), and copies it into the transformers parameter
    of the same name (``checkpoint_key_to_hf``). The routed experts go into
    the merged ``gate_up_proj`` (``w1`` then ``w3``) and ``down_proj``
    parameters. It does not use the code under ``src/``.

    Every floating parameter is in ``dtype``, so the FP32 reference runs in
    FP32 and the BF16 reference in BF16; the dequantized values are exact in
    both. (A BF16 model with FP32 norm weights, the ``from_pretrained``
    default for this class, stops in its first projection with a dtype
    mismatch on CPU.) The buffers keep the dtype that the model gives them:
    FP32 RoPE frequencies and the integer hash table ``tid2eid``.

    Args:
        model_checkpoint: A local checkpoint directory.
        dtype: The reference dtype (``torch.float32`` or ``torch.bfloat16``).
        config: An optional transformers ``DeepseekV4Config`` override. Any
            other config class is replaced by the transformers config of the
            checkpoint.

    Returns:
        The reference model, in eval mode.

    Example:
        >>> model = load_hf_reference("/path/to/checkpoint", torch.float32)
    """
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM
    from transformers.initialization import no_init_weights

    from transformers.models.deepseek_v4.configuration_deepseek_v4 import (
        DeepseekV4Config,
    )

    if not isinstance(config, DeepseekV4Config):
        # No config, or the vLLM config class (see ``transformers_config``).
        config = transformers_config(model_checkpoint)
    config = copy.deepcopy(config)
    if hasattr(config, "quantization_config"):
        del config.quantization_config
    with no_init_weights():
        model = AutoModelForCausalLM.from_config(
            config, dtype=dtype, attn_implementation="eager"
        )
    for param in model.parameters():
        if param.is_floating_point() and param.dtype != dtype:
            param.data = param.data.to(dtype)
    targets = dict(model.named_parameters())
    targets.update(dict(model.named_buffers()))
    num_layers = config.num_hidden_layers

    with open(os.path.join(model_checkpoint, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    handles: dict = {}

    def read(key: str) -> torch.Tensor:
        name = weight_map[key]
        if name not in handles:
            handles[name] = safe_open(
                os.path.join(model_checkpoint, name), framework="pt"
            )
        return handles[name].get_tensor(key)

    filled: set[str] = set()
    expert_parts: dict[str, set] = {}
    for key in sorted(weight_map):
        if key.startswith(MTP_PREFIX) or key.endswith(".scale"):
            continue
        layer = re.match(r"^layers\.(\d+)\.", key)
        if layer is not None and int(layer.group(1)) >= num_layers:
            continue
        scale_key = (
            key[: -len(".weight")] + ".scale" if key.endswith(".weight") else None
        )
        tensor = read(key)
        if scale_key is not None and scale_key in weight_map:
            tensor = dequantize_reference(tensor, read(scale_key))
        name = checkpoint_key_to_hf(key)
        if name not in targets:
            raise RuntimeError(
                f"Checkpoint key {key} maps to {name}, which the transformers "
                "model does not have. Check checkpoint_key_to_hf."
            )
        target = targets[name]
        expert = _EXPERT_KEY.match(key)
        with torch.no_grad():
            if expert is None:
                if tuple(tensor.shape) != tuple(target.shape):
                    raise RuntimeError(
                        f"{key} has shape {tuple(tensor.shape)}, but {name} has "
                        f"shape {tuple(target.shape)}."
                    )
                target.copy_(tensor.to(target.dtype))
                filled.add(name)
                continue
            e, w = int(expert.group(2)), expert.group(3)
            inter = config.moe_intermediate_size
            if w == "w1":
                target[e, :inter].copy_(tensor.to(target.dtype))
            elif w == "w3":
                target[e, inter:].copy_(tensor.to(target.dtype))
            else:
                target[e].copy_(tensor.to(target.dtype))
            expert_parts.setdefault(name, set()).add((e, w))
    handles.clear()

    for name, parts in expert_parts.items():
        need = 2 if name.endswith("gate_up_proj") else 1
        if len(parts) != need * config.n_routed_experts:
            raise RuntimeError(f"{name} got {len(parts)} expert weights.")
        filled.add(name)
    # The state dict holds the parameters and the persistent buffers (the hash
    # table). The RoPE tables are not persistent: the model computes them.
    missing = sorted(set(model.state_dict()) - filled)
    if missing:
        raise RuntimeError(
            f"The checkpoint gave no value for {len(missing)} reference tensors, "
            f"for example {missing[:5]}."
        )
    dtypes = {p.dtype for p in model.parameters() if p.is_floating_point()}
    if dtypes != {dtype}:
        raise RuntimeError(
            f"Reference parameters have the dtypes {sorted(map(str, dtypes))}."
        )
    model.eval()
    return model


# =============================================================================
# Token-id prompts for a checkpoint without a tokenizer
# =============================================================================


class IdTokenizer:
    """Tokenizer for a prompt that is a space-separated list of token ids.

    The reference helpers need a tokenizer. This class gives the exact token
    ids, so the reference and vLLM see the same input without a text round
    trip.
    """

    pad_token = None
    eos_token = None

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True):
        ids = [[int(t) for t in text.split()] for text in texts]
        return {"input_ids": torch.tensor(ids, dtype=torch.long)}

    def decode(self, ids) -> str:
        if isinstance(ids, int):
            ids = [ids]
        return " ".join(str(int(i)) for i in ids)


def ids_to_prompt(ids: list[int]) -> str:
    """Return the ``IdTokenizer`` prompt for a list of token ids."""
    return " ".join(str(int(i)) for i in ids)


def random_prompt_ids(seed: int, length: int, low: int, high: int) -> list[int]:
    """Return ``length`` seeded random token ids in ``[low, high)``."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(low, high, (length,), generator=gen).tolist()


def full_vocab_generate_fn(llm, output_length: int, vocab_size: int):
    """Return a ``generate_fn`` with exactly ``output_length`` dense logit rows.

    The function decodes greedily with ``ignore_eos``, so each prompt gives
    ``output_length`` tokens, the same count as the HF reference. Every logits
    row has the width ``vocab_size`` (``config.vocab_size``), the width of the
    HF reference logits. It does not need a tokenizer, so it also serves an
    ``LLM`` built with ``skip_tokenizer_init=True``.

    Args:
        llm: The running vLLM ``LLM``, built with ``max_logprobs=-1`` and
            ``logprobs_mode="raw_logits"``.
        output_length: The number of tokens to decode for each prompt.
        vocab_size: The vocabulary size of the model (``config.vocab_size``).

    Returns:
        ``generate_fn(input_ids) -> (logits, sampled_token_ids)``. ``logits``
        has the shape ``[output_length, num_prompts, vocab_size]`` and
        ``sampled_token_ids`` the shape ``[num_prompts, output_length]``.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    def generate_fn(input_ids: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        prompts = [TokensPrompt(prompt_token_ids=list(ids)) for ids in input_ids]
        params = SamplingParams(
            temperature=0,
            max_tokens=output_length,
            logprobs=vocab_size,
            ignore_eos=True,
            detokenize=False,
        )
        outputs = llm.generate(prompts, params)
        batch_logits, batch_tokens = [], []
        for output in outputs:
            completion = output.outputs[0]
            if len(completion.logprobs) != output_length:
                raise RuntimeError(
                    f"vLLM returned {len(completion.logprobs)} logprob steps, "
                    f"expected {output_length}."
                )
            rows = []
            for step, logprob_dict in enumerate(completion.logprobs):
                if len(logprob_dict) < vocab_size:
                    raise RuntimeError(
                        f"Step {step} returned {len(logprob_dict)} logprobs, "
                        f"expected all {vocab_size}. Check max_logprobs=-1."
                    )
                row = torch.full((vocab_size,), -float("inf"))
                ids = torch.tensor(list(logprob_dict.keys()))
                row[ids] = torch.tensor([lp.logprob for lp in logprob_dict.values()])
                rows.append(row)
            batch_logits.append(torch.stack(rows, dim=0))
            batch_tokens.append(
                torch.tensor(completion.token_ids[:output_length], dtype=torch.long)
            )
        return torch.stack(batch_logits, dim=1), torch.stack(batch_tokens, dim=0)

    return generate_fn


# =============================================================================
# Tiny checkpoint in the real checkpoint format
# =============================================================================

# The router input is RMS-normalized and the gate weight has std hidden**-0.5,
# so each gate logit is approximately N(0, 1) and each score is less than 3.
# A bias boost of 8 is larger than each score difference.
ROUTED_BIAS_BOOST = 8.0

# 4 query heads in 2 output groups of 2 heads, 8 routed experts. At TP 4 each
# rank owns one head (a part of its output group) and, with EP 4, two
# complete experts: the per-rank layout that the real model has at TP 64 with
# EP 64. The three layers are a sliding, a CSA (ratio 4) and an HCA (ratio
# 128) layer, and the first layer routes with the hash table.
TINY_RAW_CONFIG = {
    "architectures": ["DeepseekV4ForCausalLM"],
    "model_type": "deepseek_v4",
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 0,
    "eos_token_id": 1,
    "expert_dtype": "fp4",
    "hc_eps": 1e-06,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 256,
    "index_head_dim": 64,
    "index_n_heads": 4,
    "index_topk": 128,
    "initializer_range": 0.02,
    "max_position_embeddings": 1048576,
    "moe_intermediate_size": 128,
    "n_routed_experts": 8,
    "n_shared_experts": 1,
    "norm_topk_prob": True,
    "num_attention_heads": 4,
    "num_experts_per_tok": 2,
    "num_hidden_layers": 3,
    "num_hash_layers": 1,
    "num_key_value_heads": 1,
    "num_nextn_predict_layers": 0,
    "o_groups": 2,
    "o_lora_rank": 64,
    "q_lora_rank": 128,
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
    "sliding_window": 16,
    "swiglu_limit": 10.0,
    "tie_word_embeddings": False,
    "topk_method": "noaux_tc",
    "torch_dtype": "bfloat16",
    "use_cache": True,
    # Larger than 1000, so the top-1000 tier of the tolerance map applies.
    "vocab_size": 2048,
    "compress_rope_theta": 160000,
    # One ratio more than the layer count, as in the real config. The config
    # parsers cut the list to num_hidden_layers.
    "compress_ratios": [0, 4, 128, 0],
}

_FP4_TABLE = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ]
)


def quantize_fp8_blocks(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``w`` to FP8 e4m3 with one power-of-2 scale per [128, 128] block.

    Returns the FP8 weight and the ``uint8`` exponent scale (``2 ** (s - 127)``).
    """
    rows, cols = w.shape
    br, bc = -(-rows // 128), -(-cols // 128)
    padded = torch.zeros(br * 128, bc * 128)
    padded[:rows, :cols] = w.float()
    blocks = padded.view(br, 128, bc, 128)
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    exponent = torch.ceil(torch.log2(amax / 448.0)).clamp(-100, 100)
    scale = torch.exp2(exponent)
    q = (blocks / scale.view(br, 1, bc, 1)).clamp(-448.0, 448.0)
    q = q.view(br * 128, bc * 128)[:rows, :cols].to(torch.float8_e4m3fn)
    return q, (exponent + 127).to(torch.uint8)


def quantize_fp4_blocks(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``w`` to packed FP4 e2m1 with one power-of-2 scale per [1, 32] block.

    Returns the ``int8`` weight (low nibble = even column) and the ``uint8``
    exponent scale.
    """
    rows, cols = w.shape
    blocks = w.float().view(rows, cols // 32, 32)
    amax = blocks.abs().amax(dim=-1).clamp(min=1e-12)
    exponent = torch.ceil(torch.log2(amax / 6.0)).clamp(-100, 100)
    scaled = blocks / torch.exp2(exponent).unsqueeze(-1)
    codes = (scaled.unsqueeze(-1) - _FP4_TABLE).abs().argmin(dim=-1)
    codes = codes.view(rows, cols).to(torch.uint8)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed.view(torch.int8), (exponent + 127).to(torch.uint8)


def build_tiny_state_dict(config: dict, seed: int = 42) -> dict[str, torch.Tensor]:
    """Return a random state dict with the key names, dtypes and formats of the real checkpoint."""
    gen = torch.Generator().manual_seed(seed)

    def randn(*shape, std=1.0):
        return torch.randn(*shape, generator=gen) * std

    hidden = config["hidden_size"]
    heads = config["num_attention_heads"]
    hd = config["head_dim"]
    q_lora = config["q_lora_rank"]
    o_groups = config["o_groups"]
    o_lora = config["o_lora_rank"]
    inter = config["moe_intermediate_size"]
    experts = config["n_routed_experts"]
    top_k = config["num_experts_per_tok"]
    vocab = config["vocab_size"]
    hc = config["hc_mult"]
    mix = (2 + hc) * hc
    ihd = config["index_head_dim"]
    ih = config["index_n_heads"]
    bf16, f32 = torch.bfloat16, torch.float32

    sd: dict[str, torch.Tensor] = {}

    def fp8(name, out_f, in_f):
        w, s = quantize_fp8_blocks(randn(out_f, in_f, std=in_f**-0.5))
        sd[f"{name}.weight"] = w
        sd[f"{name}.scale"] = s

    def fp4(name, out_f, in_f):
        w, s = quantize_fp4_blocks(randn(out_f, in_f, std=in_f**-0.5))
        sd[f"{name}.weight"] = w
        sd[f"{name}.scale"] = s

    def norm(name, n):
        sd[name] = (1.0 + randn(n, std=0.1)).to(f32)

    def compressor(prefix, ratio, width, head):
        sd[f"{prefix}.ape"] = randn(ratio, width, std=0.1).to(f32)
        norm(f"{prefix}.norm.weight", head)
        sd[f"{prefix}.wgate.weight"] = randn(width, hidden, std=hidden**-0.5).to(bf16)
        sd[f"{prefix}.wkv.weight"] = randn(width, hidden, std=hidden**-0.5).to(bf16)

    sd["embed.weight"] = randn(vocab, hidden).to(bf16)
    sd["head.weight"] = randn(vocab, hidden, std=2.0 * hidden**-0.5).to(bf16)
    norm("norm.weight", hidden)
    sd["hc_head_fn"] = randn(hc, hc * hidden, std=(hc * hidden) ** -0.5).to(f32)
    sd["hc_head_base"] = randn(hc, std=0.1).to(f32)
    sd["hc_head_scale"] = torch.ones(1, dtype=f32)

    for i in range(config["num_hidden_layers"]):
        p = f"layers.{i}"
        ratio = config["compress_ratios"][i]
        norm(f"{p}.attn_norm.weight", hidden)
        norm(f"{p}.ffn_norm.weight", hidden)
        for kind in ("attn", "ffn"):
            sd[f"{p}.hc_{kind}_fn"] = randn(
                mix, hc * hidden, std=(hc * hidden) ** -0.5
            ).to(f32)
            sd[f"{p}.hc_{kind}_base"] = randn(mix, std=0.1).to(f32)
            sd[f"{p}.hc_{kind}_scale"] = torch.ones(3, dtype=f32)

        a = f"{p}.attn"
        fp8(f"{a}.wq_a", q_lora, hidden)
        norm(f"{a}.q_norm.weight", q_lora)
        fp8(f"{a}.wq_b", heads * hd, q_lora)
        fp8(f"{a}.wkv", hd, hidden)
        norm(f"{a}.kv_norm.weight", hd)
        fp8(f"{a}.wo_a", o_groups * o_lora, heads * hd // o_groups)
        fp8(f"{a}.wo_b", hidden, o_groups * o_lora)
        sd[f"{a}.attn_sink"] = randn(heads).to(f32)
        if ratio:
            width = (2 if ratio == 4 else 1) * hd
            compressor(f"{a}.compressor", ratio, width, hd)
            if ratio == 4:
                compressor(f"{a}.indexer.compressor", ratio, 2 * ihd, ihd)
                sd[f"{a}.indexer.weights_proj.weight"] = randn(
                    ih, hidden, std=hidden**-0.5
                ).to(bf16)
                fp8(f"{a}.indexer.wq_b", ih * ihd, q_lora)

        f = f"{p}.ffn"
        sd[f"{f}.gate.weight"] = randn(experts, hidden, std=hidden**-0.5).to(bf16)
        if i < config["num_hash_layers"]:
            sd[f"{f}.gate.tid2eid"] = torch.stack(
                [torch.randperm(experts, generator=gen)[:top_k] for _ in range(vocab)]
            ).to(torch.int32)
        else:
            # Give two experts a bias that is larger than the score range. The
            # selection then has no near-tie, so the FP32 and BF16 routings
            # select the same experts. The two experts sit on different EP
            # ranks, and each layer selects a different pair.
            # test_route_tokens_matches_hf_router checks the selection itself.
            bias = randn(experts, std=0.1)
            bias[i % (experts // 2)] += ROUTED_BIAS_BOOST
            bias[experts // 2 + (i + 1) % (experts // 2)] += ROUTED_BIAS_BOOST
            sd[f"{f}.gate.bias"] = bias.to(f32)
        fp8(f"{f}.shared_experts.w1", inter, hidden)
        fp8(f"{f}.shared_experts.w3", inter, hidden)
        fp8(f"{f}.shared_experts.w2", hidden, inter)
        for e in range(experts):
            fp4(f"{f}.experts.{e}.w1", inter, hidden)
            fp4(f"{f}.experts.{e}.w3", inter, hidden)
            fp4(f"{f}.experts.{e}.w2", hidden, inter)
    return sd


def write_tiny_checkpoint(model_dir: str, seed: int = 42) -> str:
    """Write the tiny DeepSeek-V4 checkpoint (config, weights, index) to ``model_dir``."""
    from safetensors.torch import save_file

    os.makedirs(model_dir, exist_ok=True)
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(TINY_RAW_CONFIG, f, indent=2)
    sd = build_tiny_state_dict(TINY_RAW_CONFIG, seed=seed)
    sd = {k: v.contiguous() for k, v in sd.items()}
    save_file(
        sd, os.path.join(model_dir, "model.safetensors"), metadata={"format": "pt"}
    )
    total = sum(v.numel() * v.element_size() for v in sd.values())
    index = {
        "metadata": {"total_size": total},
        "weight_map": {k: "model.safetensors" for k in sorted(sd)},
    }
    with open(os.path.join(model_dir, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f, indent=2)
    return model_dir
