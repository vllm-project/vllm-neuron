# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Kimi-VL (moonshotai/Kimi-VL-A3B-Thinking-2506) tests.

This file travels with the model. It sits at the ``test/`` root because
``test/unit`` and ``test/integration`` both use it. Tests load it with
``_local_src.helper("kimi_vl_test_utils")``, and it reaches the implementation
under ``src/`` through ``_local_src`` as well.

The helpers give:

- The pinned checkpoint (``MODEL_ID`` at ``HF_REVISION``), a copy of its
  ``config.json``, and the layout of its text decoder tensors.
  ``KIMI_VL_CHECKPOINT_PATH`` points at a local copy of the checkpoint.
- The HF reference of the text decoder. The checkpoint's remote code does not
  import with transformers 5.17, so the reference is the
  ``DeepseekV3ForCausalLM`` class of transformers (the ``model_type`` of the
  checkpoint's ``text_config`` is ``deepseek_v3``), with the
  ``language_model.*`` tensors of the checkpoint.
- A tiny random-weight checkpoint in the Kimi-VL layout, and the picklable
  ``MPExecutor`` harness that runs it on CPU ranks. The unit tests use them,
  so they need no download.
"""

import copy
import importlib.util
import json
import os
import pathlib
import re
import sys

import torch
from torch import nn


def _load_local_src():
    name = "contrib_kimi_vl_local_src"
    if name not in sys.modules:
        path = pathlib.Path(__file__).resolve().parent / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _load_local_src()

# =============================================================================
# The pinned checkpoint
# =============================================================================

MODEL_ID = "moonshotai/Kimi-VL-A3B-Thinking-2506"
HF_REVISION = "aa1730989e7558695b44ee493623e03bd325a994"
CHECKPOINT_ENV = "KIMI_VL_CHECKPOINT_PATH"
ARCHITECTURE = "KimiVLForConditionalGeneration"
CHECKPOINT_PREFIX = "language_model."

# The files that the tests read: the config and the weights, and the tokenizer
# (``tokenization_moonshot.py`` and ``tiktoken.model``, which
# ``AutoTokenizer`` loads with ``trust_remote_code=True``).
CHECKPOINT_PATTERNS = ["*.json", "*.safetensors", "*.py", "tiktoken.model"]

# The single-node tensor-parallel degree of the integration test and the
# README. 16 query heads and one latent KV row (MLA): TP 16 gives 1 query head
# per rank, and each rank keeps the full 576-wide latent row. The 64 routed
# experts give 4 experts per rank (EP over the TP group).
TP_SIZE = 16

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": ["KimiVLForConditionalGeneration"],
    "auto_map": {
        "AutoConfig": "configuration_kimi_vl.KimiVLConfig",
        "AutoModel": "modeling_kimi_vl.KimiVLForConditionalGeneration",
        "AutoModelForCausalLM": "modeling_kimi_vl.KimiVLForConditionalGeneration",
    },
    "vision_config": {
        "model_type": "moonvit",
        "patch_size": 14,
        "num_attention_heads": 16,
        "num_hidden_layers": 27,
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "init_pos_emb_height": 64,
        "init_pos_emb_width": 64,
        "merge_kernel_size": [2, 2],
        "torch_dtype": "bfloat16",
    },
    "text_config": {
        "vocab_size": 163840,
        "max_position_embeddings": 131072,
        "hidden_size": 2048,
        "intermediate_size": 11264,
        "moe_intermediate_size": 1408,
        "num_hidden_layers": 27,
        "num_attention_heads": 16,
        "n_shared_experts": 2,
        "n_routed_experts": 64,
        "ep_size": 1,
        "routed_scaling_factor": 2.446,
        "kv_lora_rank": 512,
        "q_lora_rank": None,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "qk_nope_head_dim": 128,
        "topk_method": "noaux_tc",
        "n_group": 1,
        "topk_group": 1,
        "num_experts_per_tok": 6,
        "moe_layer_freq": 1,
        "first_k_dense_replace": 1,
        "norm_topk_prob": True,
        "scoring_func": "sigmoid",
        "aux_loss_alpha": 0.001,
        "seq_aux": True,
        "num_key_value_heads": 16,
        "hidden_act": "silu",
        "initializer_range": 0.02,
        "rms_norm_eps": 1e-05,
        "pretraining_tp": 1,
        "use_cache": True,
        "rope_theta": 800000.0,
        "rope_scaling": None,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 163584,
        "pad_token_id": 163839,
        "eos_token_id": 163585,
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": False,
    },
    "ignore_index": -100,
    "media_placeholder_token_id": 163605,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.50.3",
    "tie_word_embeddings": False,
    "vocab_size": 163840,
    "model_type": "kimi_vl",
}

# The text decoder tensors of MODEL_ID at HF_REVISION, from the safetensors
# headers: name template -> (layers, shape, dtype). ``{L}`` is the layer and
# ``{E}`` the routed expert (0 to 63). The checkpoint also stores one
# ``self_attn.rotary_emb.inv_freq`` per layer, which neither the model nor the
# reference reads, and the vision tower and projector tensors.
_DENSE = range(0, 1)
_MOE = range(1, 27)
_ALL = range(0, 27)
PINNED_TEXT_TENSORS = {
    "model.embed_tokens.weight": (None, (163840, 2048), "BF16"),
    "lm_head.weight": (None, (163840, 2048), "BF16"),
    "model.norm.weight": (None, (2048,), "BF16"),
    "model.layers.{L}.input_layernorm.weight": (_ALL, (2048,), "BF16"),
    "model.layers.{L}.post_attention_layernorm.weight": (_ALL, (2048,), "BF16"),
    "model.layers.{L}.self_attn.q_proj.weight": (_ALL, (3072, 2048), "BF16"),
    "model.layers.{L}.self_attn.kv_a_proj_with_mqa.weight": (
        _ALL,
        (576, 2048),
        "BF16",
    ),
    "model.layers.{L}.self_attn.kv_a_layernorm.weight": (_ALL, (512,), "BF16"),
    "model.layers.{L}.self_attn.kv_b_proj.weight": (_ALL, (4096, 512), "BF16"),
    "model.layers.{L}.self_attn.o_proj.weight": (_ALL, (2048, 2048), "BF16"),
    "model.layers.{L}.mlp.gate_proj.weight": (_DENSE, (11264, 2048), "BF16"),
    "model.layers.{L}.mlp.up_proj.weight": (_DENSE, (11264, 2048), "BF16"),
    "model.layers.{L}.mlp.down_proj.weight": (_DENSE, (2048, 11264), "BF16"),
    "model.layers.{L}.mlp.gate.weight": (_MOE, (64, 2048), "BF16"),
    "model.layers.{L}.mlp.gate.e_score_correction_bias": (_MOE, (64,), "F32"),
    "model.layers.{L}.mlp.experts.{E}.gate_proj.weight": (_MOE, (1408, 2048), "BF16"),
    "model.layers.{L}.mlp.experts.{E}.up_proj.weight": (_MOE, (1408, 2048), "BF16"),
    "model.layers.{L}.mlp.experts.{E}.down_proj.weight": (_MOE, (2048, 1408), "BF16"),
    "model.layers.{L}.mlp.shared_experts.gate_proj.weight": (
        _MOE,
        (2816, 2048),
        "BF16",
    ),
    "model.layers.{L}.mlp.shared_experts.up_proj.weight": (_MOE, (2816, 2048), "BF16"),
    "model.layers.{L}.mlp.shared_experts.down_proj.weight": (
        _MOE,
        (2048, 2816),
        "BF16",
    ),
}
PINNED_NUM_EXPERTS = 64


def pinned_text_tensors() -> dict[str, tuple[tuple[int, ...], str]]:
    """Expand ``PINNED_TEXT_TENSORS`` to {checkpoint key: (shape, dtype)}."""
    out = {}
    for template, (layers, shape, dtype) in PINNED_TEXT_TENSORS.items():
        for layer in layers if layers is not None else [None]:
            experts = range(PINNED_NUM_EXPERTS) if "{E}" in template else [None]
            for expert in experts:
                name = template.replace("{L}", str(layer)).replace("{E}", str(expert))
                out[CHECKPOINT_PREFIX + name] = (shape, dtype)
    return out


def hf_config(config: dict | None = None):
    """Return the Kimi-VL config that vLLM builds for the checkpoint.

    vLLM reads a ``kimi_vl`` checkpoint with its own ``KimiVLConfig`` class
    (the text part is a transformers ``DeepseekV2Config``). The ``auto_map``
    remote code is never imported.
    """
    from vllm.transformers_utils.configs.kimi_vl import KimiVLConfig

    config = copy.deepcopy(PINNED_CONFIG if config is None else config)
    config.pop("auto_map", None)
    return KimiVLConfig(**config)


def resolve_checkpoint() -> str:
    """Return a local directory of the pinned checkpoint.

    ``KIMI_VL_CHECKPOINT_PATH`` wins. Otherwise download the files of
    ``CHECKPOINT_PATTERNS`` at ``HF_REVISION`` (the HF cache keeps them,
    about 33 GB).
    """
    local = os.environ.get(CHECKPOINT_ENV)
    if local:
        if not os.path.isfile(os.path.join(local, "config.json")):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={local} has no config.json. Set the variable to "
                "the directory of the checkpoint."
            )
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=HF_REVISION, allow_patterns=CHECKPOINT_PATTERNS
    )


# =============================================================================
# The HF reference (transformers DeepseekV3ForCausalLM)
# =============================================================================

_EXPERT_KEY = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$"
)


def reference_config(checkpoint: str):
    """Return the transformers ``DeepseekV3Config`` of the checkpoint's text part."""
    from transformers import DeepseekV3Config

    with open(os.path.join(checkpoint, "config.json")) as f:
        text = dict(json.load(f)["text_config"])
    text["torch_dtype"] = torch.bfloat16
    return DeepseekV3Config(**text)


def reference_state_dict(checkpoint: str, dtype: torch.dtype) -> dict:
    """Read the text decoder tensors in the layout of ``DeepseekV3ForCausalLM``.

    The function strips ``language_model.``, skips the rotary ``inv_freq``
    buffers and the vision tensors, and stacks the per-expert projections into
    the fused ``experts.gate_up_proj`` [E, 2I, H] and ``experts.down_proj``
    [E, H, I] tensors. It casts every tensor to ``dtype``, except the router
    correction bias, which stays fp32 as transformers keeps it
    (``_keep_in_fp32_modules_strict``).
    """
    from safetensors import safe_open

    index = os.path.join(checkpoint, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as f:
            files = sorted(set(json.load(f)["weight_map"].values()))
    else:
        files = ["model.safetensors"]

    state, experts = {}, {}
    for file_name in files:
        with safe_open(os.path.join(checkpoint, file_name), framework="pt") as f:
            for key in f.keys():
                if not key.startswith(CHECKPOINT_PREFIX) or key.endswith("inv_freq"):
                    continue
                name = key[len(CHECKPOINT_PREFIX) :]
                tensor = f.get_tensor(key)
                if not name.endswith("e_score_correction_bias"):
                    tensor = tensor.to(dtype)
                match = _EXPERT_KEY.match(name)
                if match:
                    layer, expert, proj = match.groups()
                    experts.setdefault(int(layer), {})[(int(expert), proj)] = tensor
                else:
                    state[name] = tensor

    # Stack one layer at a time and drop its per-expert tensors, so the peak
    # memory stays near one copy of the weights.
    for layer in sorted(experts):
        parts = experts.pop(layer)
        num = 1 + max(e for e, _ in parts)
        prefix = f"model.layers.{layer}.mlp.experts."
        state[prefix + "gate_up_proj"] = torch.stack(
            [
                torch.cat([parts[(e, "gate")], parts[(e, "up")]], dim=0)
                for e in range(num)
            ]
        )
        state[prefix + "down_proj"] = torch.stack(
            [parts[(e, "down")] for e in range(num)]
        )
    return state


def reference_loader(model_checkpoint: str, dtype: torch.dtype, config=None, **_):
    """Load the HF reference model for ``get_cached_reference_goldens``.

    The default loader of ``vllm_neuron.accuracy`` imports the checkpoint's
    remote code, which imports ``is_torch_fx_available`` and the
    ``DynamicCache`` methods that transformers 5.17 removed. This loader builds
    the ``DeepseekV3ForCausalLM`` class of transformers with SDPA attention
    and loads the ``language_model.*`` tensors of the checkpoint
    (``reference_state_dict``).

    Args:
        model_checkpoint: A local checkpoint directory, or ``MODEL_ID`` (then
            the pinned revision is downloaded).
        dtype: The dtype of the reference pass.
        config: A ``DeepseekV3Config`` to use. Any other value builds the
            config from the checkpoint.
    """
    from transformers import DeepseekV3ForCausalLM
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
        DeepseekV3RotaryEmbedding,
    )

    checkpoint = (
        model_checkpoint if os.path.isdir(model_checkpoint) else resolve_checkpoint()
    )
    if config is None or getattr(config, "model_type", "") != "deepseek_v3":
        config = reference_config(checkpoint)
    config = copy.deepcopy(config)
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = DeepseekV3ForCausalLM(config)
    model.load_state_dict(
        reference_state_dict(checkpoint, dtype), strict=True, assign=True
    )
    # The rotary inverse frequencies are buffers that the state dict does not
    # hold. Build them on the CPU.
    model.model.rotary_emb = DeepseekV3RotaryEmbedding(config=config)
    return model.eval()


def hf_logits(checkpoint: str, token_ids: list[int], dtype: torch.dtype):
    """Return the HF reference logits [T, V] of ``token_ids`` in one causal pass."""
    model = reference_loader(checkpoint, dtype)
    with torch.no_grad():
        out = model(torch.tensor([token_ids]), use_cache=False)
    return out.logits[0].float()


# =============================================================================
# A tiny checkpoint in the Kimi-VL layout
# =============================================================================

# The Kimi-VL text structure at a small size: MLA with q_lora_rank None, layer
# 0 dense and layers 1-2 MoE (sigmoid noaux_tc router with a correction bias,
# shared experts). At TP 4 each rank holds 1 query head and 2 of the 8 routed
# experts, as each rank of Kimi-VL holds 1 head and 4 of 64 experts at TP 16.
#
# Every token uses all 8 routed experts (num_experts_per_tok 8), with the
# router weights of the sigmoid scores. With random router weights, two
# experts often get almost the same score, and then a BF16 rounding difference
# changes the top-k choice of a token. That token gets a logit error far
# outside the BF16 error, in the HF BF16 reference and in the model alike, at
# different tokens, so a check of a few decoded tokens fails at random. The
# top-k choice is checked on its own, with the router input that the HF
# references share (``TINY_MOE_OVERRIDES``, test/unit/test_components.py).
TINY_TEXT_CONFIG = {
    "vocab_size": 512,
    "max_position_embeddings": 4096,
    "hidden_size": 128,
    "intermediate_size": 192,
    "moe_intermediate_size": 32,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "n_shared_experts": 2,
    "n_routed_experts": 8,
    "routed_scaling_factor": 2.446,
    "kv_lora_rank": 32,
    "q_lora_rank": None,
    "qk_rope_head_dim": 16,
    "v_head_dim": 32,
    "qk_nope_head_dim": 32,
    "topk_method": "noaux_tc",
    "n_group": 1,
    "topk_group": 1,
    "num_experts_per_tok": 8,
    "moe_layer_freq": 1,
    "first_k_dense_replace": 1,
    "norm_topk_prob": True,
    "scoring_func": "sigmoid",
    "hidden_act": "silu",
    "rms_norm_eps": 1e-05,
    "rope_theta": 800000.0,
    "rope_scaling": None,
    "attention_bias": False,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 0,
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": False,
}
# The router of Kimi-VL: 6 of 64 routed experts for each token. At TP 4 each
# rank holds 16 experts.
TINY_MOE_OVERRIDES = {"n_routed_experts": 64, "num_experts_per_tok": 6}
TINY_VISION_CONFIG = {
    "model_type": "moonvit",
    "patch_size": 14,
    "num_attention_heads": 2,
    "num_hidden_layers": 1,
    "hidden_size": 32,
    "intermediate_size": 64,
    "init_pos_emb_height": 4,
    "init_pos_emb_width": 4,
    "merge_kernel_size": [2, 2],
    "torch_dtype": "bfloat16",
}
TINY_TP = 4
BLOCK_SIZE = 32
# The cache has NUM_BLOCKS blocks. Block 0 is the null block, as in the vLLM
# scheduler, and the sequence uses blocks 1 to SEQ_BLOCKS. The last block is
# never used, so a write to it is a write through a padding slot.
NUM_BLOCKS = 20
SEQ_BLOCKS = 16


def tiny_config(text_overrides: dict | None = None) -> dict:
    """Return the ``config.json`` of a tiny checkpoint in the Kimi-VL layout."""
    text = {**TINY_TEXT_CONFIG, **(text_overrides or {})}
    return {
        "architectures": [ARCHITECTURE],
        "model_type": "kimi_vl",
        "vision_config": dict(TINY_VISION_CONFIG),
        "text_config": text,
        "ignore_index": -100,
        "media_placeholder_token_id": text["vocab_size"] - 1,
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": False,
        "vocab_size": text["vocab_size"],
    }


TINY_CONFIG = tiny_config()


def tiny_tensors(seed: int = 0, text_config: dict | None = None) -> dict:
    """Return random tensors of a tiny text config with the Kimi-VL names.

    The projections have a 1/sqrt(fan_in) scale and the norm weights are near
    1, so the activations keep a unit scale through the layers. The router
    correction bias is fp32, as in the checkpoint. The vision tower and
    projector tensors are there to show that both loaders skip them.
    """
    g = torch.Generator().manual_seed(seed)
    c = TINY_TEXT_CONFIG if text_config is None else text_config
    hidden, nh = c["hidden_size"], c["num_attention_heads"]
    qk = c["qk_nope_head_dim"] + c["qk_rope_head_dim"]
    kv_rank, rope = c["kv_lora_rank"], c["qk_rope_head_dim"]
    nope_v = c["qk_nope_head_dim"] + c["v_head_dim"]
    moe_i, n_exp = c["moe_intermediate_size"], c["n_routed_experts"]
    shared_i = moe_i * c["n_shared_experts"]

    def proj(out_dim, in_dim):
        return torch.randn(out_dim, in_dim, generator=g) / in_dim**0.5

    def norm(dim):
        return 1.0 + 0.1 * torch.randn(dim, generator=g)

    t = {
        "model.embed_tokens.weight": torch.randn(c["vocab_size"], hidden, generator=g),
        "lm_head.weight": proj(c["vocab_size"], hidden),
        "model.norm.weight": norm(hidden),
    }
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}."
        t[p + "input_layernorm.weight"] = norm(hidden)
        t[p + "post_attention_layernorm.weight"] = norm(hidden)
        t[p + "self_attn.q_proj.weight"] = proj(nh * qk, hidden)
        t[p + "self_attn.kv_a_proj_with_mqa.weight"] = proj(kv_rank + rope, hidden)
        t[p + "self_attn.kv_a_layernorm.weight"] = norm(kv_rank)
        t[p + "self_attn.kv_b_proj.weight"] = proj(nh * nope_v, kv_rank)
        t[p + "self_attn.o_proj.weight"] = proj(hidden, nh * c["v_head_dim"])
        t[p + "self_attn.rotary_emb.inv_freq"] = torch.ones(rope)
        if layer < c["first_k_dense_replace"]:
            inter = c["intermediate_size"]
            t[p + "mlp.gate_proj.weight"] = proj(inter, hidden)
            t[p + "mlp.up_proj.weight"] = proj(inter, hidden)
            t[p + "mlp.down_proj.weight"] = proj(hidden, inter)
            continue
        t[p + "mlp.gate.weight"] = proj(n_exp, hidden)
        t[p + "mlp.gate.e_score_correction_bias"] = 0.1 * torch.randn(
            n_exp, generator=g
        )
        for e in range(n_exp):
            t[p + f"mlp.experts.{e}.gate_proj.weight"] = proj(moe_i, hidden)
            t[p + f"mlp.experts.{e}.up_proj.weight"] = proj(moe_i, hidden)
            t[p + f"mlp.experts.{e}.down_proj.weight"] = proj(hidden, moe_i)
        t[p + "mlp.shared_experts.gate_proj.weight"] = proj(shared_i, hidden)
        t[p + "mlp.shared_experts.up_proj.weight"] = proj(shared_i, hidden)
        t[p + "mlp.shared_experts.down_proj.weight"] = proj(hidden, shared_i)

    out = {}
    for name, tensor in t.items():
        dtype = torch.float32 if name.endswith("correction_bias") else torch.bfloat16
        out[CHECKPOINT_PREFIX + name] = tensor.to(dtype).contiguous()
    out["vision_tower.patch_embed.proj.weight"] = torch.randn(
        32, 3, 14, 14, generator=g
    ).to(torch.bfloat16)
    out["multi_modal_projector.linear_1.weight"] = torch.randn(
        128, 128, generator=g
    ).to(torch.bfloat16)
    return out


def write_tiny_checkpoint(
    path: str, seed: int = 0, text_overrides: dict | None = None
) -> str:
    """Save ``tiny_tensors`` as a two-file safetensors checkpoint with an index."""
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    config = tiny_config(text_overrides)
    tensors = tiny_tensors(seed, config["text_config"])
    names = sorted(tensors)
    half = len(names) // 2
    weight_map = {}
    for i, part in enumerate((names[:half], names[half:]), start=1):
        file_name = f"model-0000{i}-of-00002.safetensors"
        save_file({n: tensors[n] for n in part}, os.path.join(path, file_name))
        weight_map.update({n: file_name for n in part})
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f, indent=2)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return path


def checkpoint_hf_config(checkpoint: str):
    """Return the config that vLLM builds for the ``config.json`` of a checkpoint."""
    with open(os.path.join(checkpoint, "config.json")) as f:
        return hf_config(json.load(f))


def sequence_slots(positions: torch.Tensor) -> torch.Tensor:
    """Return the KV cache slot of each position of the test sequence."""
    blocks = 1 + positions // BLOCK_SIZE
    return blocks * BLOCK_SIZE + positions % BLOCK_SIZE


def attention_metadata(
    num_layers: int,
    slot_mapping: torch.Tensor,
    max_query_len: int,
    kv_segment_size: int | None = None,
) -> dict:
    """Return the per-layer attention metadata of one step of the sequence."""
    meta = {
        "max_query_len": max_query_len,
        "decode_token_threshold": 1,
        "slot_mapping": slot_mapping,
        "block_size": BLOCK_SIZE,
        "block_table_tensor": torch.arange(1, SEQ_BLOCKS + 1, dtype=torch.int32)[None],
        "cached_seq_len": None,
        "kv_segment_size": kv_segment_size,
    }
    return {f"layers.{i}.self_attn": dict(meta) for i in range(num_layers)}


def expected_shard(name: str, tensors: dict, rank: int, tp: int) -> torch.Tensor:
    """Return the shard of parameter ``name`` on ``rank``, from the HF tensors.

    The rules follow the HF layout ([out, in] weights) and the sharding that
    ``src/model.py`` documents, written out here by hand: heads and the
    intermediate dim split in contiguous blocks, and rank r holds the routed
    experts [r * E / tp, (r + 1) * E / tp).
    """
    c = TINY_TEXT_CONFIG
    nh = c["num_attention_heads"] // tp
    qk = c["qk_nope_head_dim"] + c["qk_rope_head_dim"]
    nope_v = c["qk_nope_head_dim"] + c["v_head_dim"]
    local = c["n_routed_experts"] // tp

    def get(key):
        return tensors[CHECKPOINT_PREFIX + key]

    def rows(t, n):
        return t[rank * n : (rank + 1) * n]

    def cols(t, n):
        return t[:, rank * n : (rank + 1) * n]

    if name == "model.embed_tokens.weight":
        return rows(get(name), c["vocab_size"] // tp)
    if name == "lm_head.weight":
        return rows(get(name), c["vocab_size"] // tp)
    if name == "model.norm.weight":
        return get(name)
    layer = name.split(".")[2]
    p = f"model.layers.{layer}."
    leaf = name.split(".", 3)[3]
    if leaf in (
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.kv_a_layernorm.weight",
    ):
        return get(p + leaf)
    if leaf == "mlp.gate_weight":
        return get(p + "mlp.gate.weight")
    if leaf == "self_attn.q_proj_weight":
        return rows(get(p + "self_attn.q_proj.weight"), nh * qk).T
    if leaf == "self_attn.kv_a_proj_weight":
        return get(p + "self_attn.kv_a_proj_with_mqa.weight").T
    if leaf == "self_attn.kv_b_proj_weight":
        return rows(get(p + "self_attn.kv_b_proj.weight"), nh * nope_v).T
    if leaf == "self_attn.o_proj_weight":
        return cols(get(p + "self_attn.o_proj.weight"), nh * c["v_head_dim"]).T
    if leaf == "mlp.e_score_correction_bias":
        return get(p + "mlp.gate.e_score_correction_bias")
    experts = range(rank * local, (rank + 1) * local)
    if leaf == "mlp.experts_gate_up_weight":
        return torch.stack(
            [
                torch.stack(
                    [
                        get(p + f"mlp.experts.{e}.gate_proj.weight").T,
                        get(p + f"mlp.experts.{e}.up_proj.weight").T,
                    ],
                    dim=1,
                )
                for e in experts
            ]
        )
    if leaf == "mlp.experts_down_weight":
        return torch.stack(
            [get(p + f"mlp.experts.{e}.down_proj.weight").T for e in experts]
        )
    for block in ("mlp.shared_experts.", "mlp."):
        if leaf.startswith(block) and leaf.endswith("_proj_weight"):
            proj = leaf[len(block) : -len("_proj_weight")]
            w = get(p + f"{block}{proj}_proj.weight")
            if proj == "down":
                return cols(w, w.shape[1] // tp).T
            return rows(w, w.shape[0] // tp).T
    raise KeyError(name)


class TinyModelHarness(nn.Module):
    """Run the Kimi-VL model of ``src/`` on one CPU rank with its own KV cache.

    ``forward("shards")`` compares every parameter of this rank with
    ``expected_shard`` and returns the count. ``forward("step", ...)`` runs one
    model step and returns the logits and the sum of the last cache block.
    """

    def __init__(self, model: nn.Module, checkpoint: str):
        super().__init__()
        self.model = model
        self.checkpoint = checkpoint
        self.caches = {}
        for i, layer in enumerate(model.model.layers):
            attn = layer.self_attn
            shape = (NUM_BLOCKS, 1, BLOCK_SIZE, attn.kv_cache_dim)
            self.caches[f"layers.{i}.self_attn"] = [
                torch.zeros(shape, dtype=attn.dtype)
            ]
        model.bind_kv_cache(self.caches)

    def _check_shards(self) -> torch.Tensor:
        from safetensors.torch import load_file

        tensors = {}
        for f in sorted(pathlib.Path(self.checkpoint).glob("*.safetensors")):
            tensors.update(load_file(str(f)))
        rank, tp = self.model.rank, self.model.world_size
        mismatched = []
        names = sorted(n for n, _ in self.model.named_parameters())
        for name, param in self.model.named_parameters():
            expected = expected_shard(name, tensors, rank, tp)
            if (
                param.shape != expected.shape
                or param.dtype != expected.dtype
                or not torch.equal(param, expected)
            ):
                mismatched.append(name)
        assert not mismatched, f"rank {rank}: shards differ: {mismatched[:6]}"
        return torch.tensor([len(names)])

    def forward(self, mode: str, *args):
        if mode == "shards":
            return self._check_shards()
        input_ids, positions, attn_metadata, sampling_positions = args
        logits = self.model(
            input_ids=input_ids,
            positions=positions,
            attn_metadata=attn_metadata,
            sampling_positions=sampling_positions,
        )
        last_block = sum(
            cache[-1].float().abs().sum() for kv in self.caches.values() for cache in kv
        )
        return logits.float(), last_block.reshape(1)


def tiny_model_load(checkpoint: str, device: str) -> nn.Module:
    """Build the factory's model on meta and load it with ``load_weights``.

    This is the order of the vLLM Neuron model runner: construct on the meta
    device, then ``load_weights`` assigns the shards of this rank.
    """
    factory = _local_src.load().KimiVLForConditionalGeneration
    config = checkpoint_hf_config(checkpoint)
    with torch.device("meta"):
        model = factory.from_configs(config, None)
    model.load_weights(checkpoint, torch.device(device), None)
    on_meta = [n for n, p in model.named_parameters() if p.is_meta]
    assert not on_meta, f"load_weights left parameters on meta: {on_meta[:4]}"
    return TinyModelHarness(model.eval(), checkpoint)


class MappingCheckHarness(nn.Module):
    """Check the checkpoint mappings of the pinned-size model of ``src/``.

    The model is built on the meta device at the rank's TP degree. Every
    parameter must have a mapping, every mapped key must be a text tensor of
    the pinned checkpoint (``pinned_text_tensors``), every text tensor must be
    read exactly once, and each parameter must have the shape that its
    sharding gives from the checkpoint shape. ``forward`` returns the
    parameter count and the number of mapped keys.
    """

    # Parameters that each rank holds in full. The other parameters are split
    # in tp parts, except the routed experts, which split by expert.
    REPLICATED = (
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.kv_a_proj_weight",
        "self_attn.kv_a_layernorm.weight",
        "mlp.gate_weight",
        "mlp.e_score_correction_bias",
        "model.norm.weight",
    )

    def __init__(self, model: nn.Module, tp: int):
        super().__init__()
        checkpoint = pinned_text_tensors()
        params = dict(model.named_parameters())
        mappings = model.get_weight_mappings()
        assert sorted(mappings) == sorted(params), (
            f"parameters without a mapping: {sorted(set(params) - set(mappings))[:6]}, "
            f"mappings without a parameter: {sorted(set(mappings) - set(params))[:6]}"
        )
        keys = []
        for name, value in mappings.items():
            sources = value if isinstance(value, list) else [value]
            keys.extend(sources)
            unknown = [k for k in sources if k not in checkpoint]
            assert not unknown, f"{name}: keys not in the checkpoint: {unknown[:4]}"
            numel = 0
            for key in sources:
                n = 1
                for d in checkpoint[key][0]:
                    n *= d
                numel += n
            param = params[name]
            if name.endswith(self.REPLICATED):
                factor = 1
            else:
                factor = tp
            assert param.numel() * factor == numel, (
                f"{name}: {param.numel()} x {factor} elements, the checkpoint "
                f"has {numel}"
            )
            if name.endswith("e_score_correction_bias"):
                assert param.dtype == torch.float32, f"{name} is {param.dtype}"
            else:
                assert param.dtype == torch.bfloat16, f"{name} is {param.dtype}"
        assert len(keys) == len(set(keys)), "a checkpoint key is mapped twice"
        unread = sorted(set(checkpoint) - set(keys))
        assert not unread, f"checkpoint tensors that no mapping reads: {unread[:6]}"
        self.counts = (len(params), len(keys))

    def forward(self):
        return torch.tensor(self.counts)


def pinned_model_mapping_check(device: str) -> nn.Module:
    """Build the pinned-size model of ``src/`` on meta, and check its mappings."""
    from vllm.distributed.parallel_state import get_tp_group

    factory = _local_src.load().KimiVLForConditionalGeneration
    with torch.device("meta"):
        model = factory.from_configs(hf_config(), None)
    return MappingCheckHarness(model, get_tp_group().world_size)


# =============================================================================
# The MoE block of one layer
# =============================================================================


class MoEHarness(nn.Module):
    """Run the MoE block of one layer of the model of ``src/`` on one CPU rank.

    ``forward("route", x)`` returns the dense routing weights and the top-k ids
    of the router. ``forward("moe", x)`` returns the block output after the TP
    all-reduce.
    """

    def __init__(self, moe: nn.Module):
        super().__init__()
        self.moe = moe

    def forward(self, mode: str, x: torch.Tensor):
        if mode == "route":
            weights, ids = self.moe.route(x)
            return weights, ids
        return self.moe(x).float()


def tiny_moe_load(checkpoint: str, layer: int, device: str) -> nn.Module:
    """Build the model of ``src/`` on meta and load the MoE block of ``layer``.

    The checkpoint keys come from the model's own ``get_weight_mappings``. The
    loader casts each tensor to the dtype of its parameter, as
    ``load_weights`` does.
    """
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

    factory = _local_src.load().KimiVLForConditionalGeneration
    with torch.device("meta"):
        model = factory.from_configs(checkpoint_hf_config(checkpoint), None)
    moe = model.model.layers[layer].mlp
    prefix = f"model.layers.{layer}.mlp."
    mappings = {
        name[len(prefix) :]: keys
        for name, keys in model.get_weight_mappings().items()
        if name.startswith(prefix)
    }
    loaded = SafetensorsCheckpoint(checkpoint, None).load_sharded(
        model.rank, model.world_size, moe, mappings, torch.device(device)
    )
    params = dict(moe.named_parameters())
    state = {k: v.to(params[k].dtype) for k, v in loaded.state_dict.items()}
    moe.load_state_dict(state, strict=True, assign=True)
    return MoEHarness(moe.eval())


def hf_moe(checkpoint: str, layer: int, dtype: torch.dtype) -> nn.Module:
    """Return the ``DeepseekV3MoE`` block of ``layer`` with the checkpoint weights."""
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3MoE

    config = reference_config(checkpoint)
    with torch.device("meta"):
        moe = DeepseekV3MoE(config)
    prefix = f"model.layers.{layer}.mlp."
    state = {
        name[len(prefix) :]: tensor
        for name, tensor in reference_state_dict(checkpoint, dtype).items()
        if name.startswith(prefix)
    }
    moe.load_state_dict(state, strict=True, assign=True)
    return moe.eval()
