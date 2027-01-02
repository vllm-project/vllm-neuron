# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the DeepSeek-V3 (``DeepseekV3ForCausalLM``) tests.

This file travels with the model. It sits at the ``test/`` root because
``test/unit`` and ``test/integration`` both use it. Tests load it with
``_local_src.helper("deepseek_v3_test_utils")``, and it reaches the
implementation under ``src/`` through ``_local_src`` as well.

The helpers give:

- The pinned checkpoint (``MODEL_ID`` at ``HF_REVISION``), a copy of its
  ``config.json``, and the layout of its tensors.
  ``DEEPSEEK_V3_CHECKPOINT_PATH`` points at a local copy of the checkpoint.
- The HF reference. The checkpoint's remote code does not import with
  transformers 5.17, so the reference is the ``DeepseekV3ForCausalLM`` class
  of transformers, with the checkpoint's tensors.
- Tiny random-weight checkpoints in the DeepSeek-V3 layout, and the picklable
  ``MPExecutor`` harnesses that run them on CPU ranks. The unit tests use
  them, so they need no download.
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
    name = "contrib_deepseek_v3_local_src"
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

MODEL_ID = "ByteDance-Seed/academic-ds-9B"
HF_REVISION = "2a205727f616995ad4aba57806f8e2d0d2f28743"
CHECKPOINT_ENV = "DEEPSEEK_V3_CHECKPOINT_PATH"
ARCHITECTURE = "DeepseekV3ForCausalLM"

# The files that the tests read: config.json, tokenizer.json,
# tokenizer_config.json, the weight index and the weights.
CHECKPOINT_PATTERNS = ["*.json", "*.safetensors"]

# The single-node tensor-parallel degree of the integration test and the
# README. 16 query heads and one latent KV row (MLA): TP 16 gives 1 query head
# per rank, and each rank keeps the full 576-wide latent row. The 64 routed
# experts give 4 experts per rank (EP over the TP group).
TP_SIZE = 16

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "_attn_implementation_autoset": True,
    "architectures": ["DeepseekV3ForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "auto_map": {
        "AutoConfig": "configuration_deepseek.DeepseekV3Config",
        "AutoModel": "modeling_deepseek.DeepseekV3Model",
        "AutoModelForCausalLM": "modeling_deepseek.DeepseekV3ForCausalLM",
    },
    "aux_loss_alpha": 0.001,
    "bos_token_id": 0,
    "eos_token_id": 1,
    "ep_size": 1,
    "first_k_dense_replace": 1,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "initializer_range": 0.0125,
    "intermediate_size": 10944,
    "kv_lora_rank": 512,
    "max_position_embeddings": 8192,
    "model_type": "deepseek_v3",
    "moe_intermediate_size": 1408,
    "moe_layer_freq": 1,
    "n_group": 8,
    "n_routed_experts": 64,
    "n_shared_experts": 2,
    "norm_topk_prob": True,
    "num_attention_heads": 16,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 16,
    "num_key_value_heads": 16,
    "num_nextn_predict_layers": 1,
    "pretraining_tp": 1,
    "q_lora_rank": 1024,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "rms_norm_eps": 1e-06,
    "rope_scaling": {
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 40,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 4096,
        "type": "yarn",
    },
    "rope_theta": 10000,
    "routed_scaling_factor": 1.0,
    "scoring_func": "sigmoid",
    "seq_aux": True,
    "tie_word_embeddings": False,
    "topk_group": 4,
    "topk_method": "noaux_tc",
    "torch_dtype": "bfloat16",
    "transformers_version": "4.47.1",
    "use_cache": True,
    "v_head_dim": 128,
    "vocab_size": 129280,
}

# The tensors of MODEL_ID at HF_REVISION, from the safetensors headers: name
# template -> (layers, shape, dtype). ``{L}`` is the layer and ``{E}`` the
# routed expert (0 to 63). The checkpoint has no tensors of the multi-token
# prediction layer that ``num_nextn_predict_layers`` describes.
_DENSE = range(0, 1)
_MOE = range(1, 16)
_ALL = range(0, 16)
PINNED_TENSORS = {
    "model.embed_tokens.weight": (None, (129280, 2048), "BF16"),
    "lm_head.weight": (None, (129280, 2048), "BF16"),
    "model.norm.weight": (None, (2048,), "BF16"),
    "model.layers.{L}.input_layernorm.weight": (_ALL, (2048,), "BF16"),
    "model.layers.{L}.post_attention_layernorm.weight": (_ALL, (2048,), "BF16"),
    "model.layers.{L}.self_attn.q_a_proj.weight": (_ALL, (1024, 2048), "BF16"),
    "model.layers.{L}.self_attn.q_a_layernorm.weight": (_ALL, (1024,), "BF16"),
    "model.layers.{L}.self_attn.q_b_proj.weight": (_ALL, (3072, 1024), "BF16"),
    "model.layers.{L}.self_attn.kv_a_proj_with_mqa.weight": (
        _ALL,
        (576, 2048),
        "BF16",
    ),
    "model.layers.{L}.self_attn.kv_a_layernorm.weight": (_ALL, (512,), "BF16"),
    "model.layers.{L}.self_attn.kv_b_proj.weight": (_ALL, (4096, 512), "BF16"),
    "model.layers.{L}.self_attn.o_proj.weight": (_ALL, (2048, 2048), "BF16"),
    "model.layers.{L}.mlp.gate_proj.weight": (_DENSE, (10944, 2048), "BF16"),
    "model.layers.{L}.mlp.up_proj.weight": (_DENSE, (10944, 2048), "BF16"),
    "model.layers.{L}.mlp.down_proj.weight": (_DENSE, (2048, 10944), "BF16"),
    "model.layers.{L}.mlp.gate.weight": (_MOE, (64, 2048), "BF16"),
    "model.layers.{L}.mlp.gate.e_score_correction_bias": (_MOE, (64,), "BF16"),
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


def pinned_tensors() -> dict[str, tuple[tuple[int, ...], str]]:
    """Expand ``PINNED_TENSORS`` to {checkpoint key: (shape, dtype)}."""
    out = {}
    for template, (layers, shape, dtype) in PINNED_TENSORS.items():
        for layer in layers if layers is not None else [None]:
            experts = range(PINNED_NUM_EXPERTS) if "{E}" in template else [None]
            for expert in experts:
                name = template.replace("{L}", str(layer)).replace("{E}", str(expert))
                out[name] = (shape, dtype)
    return out


def hf_config(config: dict | None = None):
    """Return the config that vLLM builds for the checkpoint.

    The ``deepseek_v3`` model type is in transformers, so vLLM reads the
    checkpoint with the ``DeepseekV3Config`` class of transformers. The
    ``auto_map`` remote code is never imported.
    """
    from transformers import DeepseekV3Config

    config = copy.deepcopy(PINNED_CONFIG if config is None else config)
    config.pop("auto_map", None)
    config.pop("model_type", None)
    return DeepseekV3Config(**config)


def resolve_checkpoint() -> str:
    """Return a local directory of the pinned checkpoint.

    ``DEEPSEEK_V3_CHECKPOINT_PATH`` wins. Otherwise download the files of
    ``CHECKPOINT_PATTERNS`` at ``HF_REVISION`` (the HF cache keeps them,
    about 19 GB).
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
_LAYER_KEY = re.compile(r"^model\.layers\.(\d+)\.")


def reference_config(checkpoint: str):
    """Return the transformers ``DeepseekV3Config`` of the checkpoint."""
    with open(os.path.join(checkpoint, "config.json")) as f:
        config = hf_config(json.load(f))
    config.torch_dtype = torch.bfloat16
    return config


def reference_state_dict(checkpoint: str, dtype: torch.dtype, num_layers: int) -> dict:
    """Read the checkpoint tensors in the layout of ``DeepseekV3ForCausalLM``.

    The function skips the rotary ``inv_freq`` buffers and the tensors of
    layers from ``num_layers`` on (multi-token prediction layers), and stacks
    the per-expert projections into the fused ``experts.gate_up_proj``
    [E, 2I, H] and ``experts.down_proj`` [E, H, I] tensors. It casts every
    tensor to ``dtype``, except the router correction bias, which becomes
    fp32, the dtype in which transformers keeps it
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
            for name in f.keys():
                layer = _LAYER_KEY.match(name)
                if name.endswith("inv_freq") or (
                    layer and int(layer.group(1)) >= num_layers
                ):
                    continue
                tensor = f.get_tensor(name)
                if name.endswith("e_score_correction_bias"):
                    tensor = tensor.to(torch.float32)
                else:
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
    remote code, which imports ``is_torch_fx_available``, which transformers
    5.17 removed. This loader builds the ``DeepseekV3ForCausalLM`` class of
    transformers with SDPA attention and loads the checkpoint tensors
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
        reference_state_dict(checkpoint, dtype, config.num_hidden_layers),
        strict=True,
        assign=True,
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
# Tiny checkpoints in the DeepSeek-V3 layout
# =============================================================================

# The DeepSeek-V3 structure at a small size: MLA with a query LoRA, YaRN RoPE
# with the parameters of the pinned checkpoint, layer 0 dense and layers 1-2
# MoE (sigmoid noaux_tc router with a correction bias over 4 expert groups,
# shared experts). At TP 4 each rank holds 1 query head and 2 of the 8 routed
# experts, as each rank of the pinned checkpoint holds 1 head and 4 of 64
# experts at TP 16.
#
# Every token uses all 8 routed experts (all 4 groups, 8 experts per token),
# with the router weights of the sigmoid scores. With random router weights,
# two experts or groups often get almost the same score, and then a BF16
# rounding difference changes the choice of a token. That token gets a logit
# error far outside the BF16 error, in the HF BF16 reference and in the model
# alike, at different tokens, so a check of a few decoded tokens fails at
# random. The group and top-k choice with the pinned router geometry is
# checked on its own, with the router input that the HF references share
# (``TINY_MOE_OVERRIDES``, test/unit/test_components.py).
TINY_CONFIG = {
    "architectures": [ARCHITECTURE],
    "model_type": "deepseek_v3",
    "vocab_size": 512,
    "max_position_embeddings": 8192,
    "hidden_size": 128,
    "intermediate_size": 192,
    "moe_intermediate_size": 32,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "n_shared_experts": 2,
    "n_routed_experts": 8,
    "routed_scaling_factor": 2.5,
    "q_lora_rank": 64,
    "kv_lora_rank": 32,
    "qk_rope_head_dim": 16,
    "v_head_dim": 32,
    "qk_nope_head_dim": 32,
    "topk_method": "noaux_tc",
    "n_group": 4,
    "topk_group": 4,
    "num_experts_per_tok": 8,
    "moe_layer_freq": 1,
    "first_k_dense_replace": 1,
    "norm_topk_prob": True,
    "scoring_func": "sigmoid",
    "hidden_act": "silu",
    "rms_norm_eps": 1e-06,
    "rope_theta": 10000,
    "rope_scaling": dict(PINNED_CONFIG["rope_scaling"]),
    "attention_bias": False,
    "bos_token_id": 0,
    "eos_token_id": 1,
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": False,
}
# The other attention variant of the architecture: a direct q_proj
# (q_lora_rank None) with default RoPE (theta 50,000) and one expert group.
TINY_DIRECT_Q_OVERRIDES = {
    "q_lora_rank": None,
    "rope_scaling": None,
    "rope_theta": 50000.0,
    "n_group": 1,
    "topk_group": 1,
}
# The checkpoint of test_tiny_e2e.py: the query LoRA and the 4 expert groups
# with default RoPE. In CPU mode the attention runs the plugin's PyTorch path
# of NF.flash_attention, which rounds the scaled scores to BF16 before the
# softmax. With the YaRN softmax scale of the pinned parameters (1.87 times
# 48 ** -0.5 here) and random weights, that rounding gives a larger logit error
# over the 8 compared tokens than the HF BF16 reference has, which computes
# the scores in fp32. test_tiny_model.py runs the YaRN variant on CPU ranks,
# and test_registration.py checks the YaRN tables and the softmax scale
# against transformers.
TINY_E2E_OVERRIDES = {"rope_scaling": None}
# The router of the pinned checkpoint: 8 of 64 routed experts for each token,
# from the 4 best of 8 groups. At TP 4 each rank holds 16 experts.
TINY_MOE_OVERRIDES = {
    "n_routed_experts": 64,
    "num_experts_per_tok": 8,
    "n_group": 8,
    "topk_group": 4,
}
TINY_TP = 4
BLOCK_SIZE = 32
# The cache has NUM_BLOCKS blocks. Block 0 is the null block, as in the vLLM
# scheduler, and the sequence uses blocks 1 to SEQ_BLOCKS. The last block is
# never used, so a write to it is a write through a padding slot.
NUM_BLOCKS = 20
SEQ_BLOCKS = 16


def tiny_config(overrides: dict | None = None) -> dict:
    """Return the ``config.json`` of a tiny checkpoint in the DeepSeek-V3 layout."""
    return {**copy.deepcopy(TINY_CONFIG), **(overrides or {})}


def tiny_tensors(seed: int = 0, config: dict | None = None) -> dict:
    """Return random tensors of a tiny config with the DeepSeek-V3 names.

    The projections have a 1/sqrt(fan_in) scale and the norm weights are near
    1, so the activations keep a unit scale through the layers. The router
    correction bias is BF16, as in the pinned checkpoint. The checkpoint also
    has the tensors of one multi-token prediction layer after the last
    decoder layer, to show that both loaders skip them.
    """
    g = torch.Generator().manual_seed(seed)
    c = TINY_CONFIG if config is None else config
    hidden, nh = c["hidden_size"], c["num_attention_heads"]
    qk = c["qk_nope_head_dim"] + c["qk_rope_head_dim"]
    kv_rank, rope = c["kv_lora_rank"], c["qk_rope_head_dim"]
    nope_v = c["qk_nope_head_dim"] + c["v_head_dim"]
    moe_i, n_exp = c["moe_intermediate_size"], c["n_routed_experts"]
    shared_i = moe_i * c["n_shared_experts"]
    q_rank = c["q_lora_rank"]

    def proj(out_dim, in_dim):
        return torch.randn(out_dim, in_dim, generator=g) / in_dim**0.5

    def norm(dim):
        return 1.0 + 0.1 * torch.randn(dim, generator=g)

    t = {
        "model.embed_tokens.weight": torch.randn(c["vocab_size"], hidden, generator=g),
        "lm_head.weight": proj(c["vocab_size"], hidden),
        "model.norm.weight": norm(hidden),
    }
    num_layers = c["num_hidden_layers"]
    for layer in range(num_layers + 1):
        p = f"model.layers.{layer}."
        t[p + "input_layernorm.weight"] = norm(hidden)
        t[p + "post_attention_layernorm.weight"] = norm(hidden)
        if q_rank is None:
            t[p + "self_attn.q_proj.weight"] = proj(nh * qk, hidden)
        else:
            t[p + "self_attn.q_a_proj.weight"] = proj(q_rank, hidden)
            t[p + "self_attn.q_a_layernorm.weight"] = norm(q_rank)
            t[p + "self_attn.q_b_proj.weight"] = proj(nh * qk, q_rank)
        t[p + "self_attn.kv_a_proj_with_mqa.weight"] = proj(kv_rank + rope, hidden)
        t[p + "self_attn.kv_a_layernorm.weight"] = norm(kv_rank)
        t[p + "self_attn.kv_b_proj.weight"] = proj(nh * nope_v, kv_rank)
        t[p + "self_attn.o_proj.weight"] = proj(hidden, nh * c["v_head_dim"])
        if layer == num_layers:
            # The multi-token prediction layer's own tensors.
            t[p + "eh_proj.weight"] = proj(hidden, 2 * hidden)
            t[p + "enorm.weight"] = norm(hidden)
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
    return {name: tensor.to(torch.bfloat16).contiguous() for name, tensor in t.items()}


def write_tiny_checkpoint(
    path: str, seed: int = 0, overrides: dict | None = None
) -> str:
    """Save ``tiny_tensors`` as a two-file safetensors checkpoint with an index."""
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    config = tiny_config(overrides)
    tensors = tiny_tensors(seed, config)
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


def checkpoint_config(checkpoint: str) -> dict:
    """Return the ``config.json`` of a checkpoint as a dict."""
    with open(os.path.join(checkpoint, "config.json")) as f:
        return json.load(f)


def checkpoint_hf_config(checkpoint: str):
    """Return the config that vLLM builds for the ``config.json`` of a checkpoint."""
    return hf_config(checkpoint_config(checkpoint))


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


def expected_shard(
    name: str, tensors: dict, config: dict, rank: int, tp: int
) -> torch.Tensor:
    """Return the shard of parameter ``name`` on ``rank``, from the HF tensors.

    The rules follow the HF layout ([out, in] weights) and the sharding that
    ``src/model.py`` documents, written out here by hand: heads and the
    intermediate dim split in contiguous blocks, and rank r holds the routed
    experts [r * E / tp, (r + 1) * E / tp). The router correction bias is
    fp32.
    """
    c = config
    nh = c["num_attention_heads"] // tp
    qk = c["qk_nope_head_dim"] + c["qk_rope_head_dim"]
    nope_v = c["qk_nope_head_dim"] + c["v_head_dim"]
    local = c["n_routed_experts"] // tp

    def rows(t, n):
        return t[rank * n : (rank + 1) * n]

    def cols(t, n):
        return t[:, rank * n : (rank + 1) * n]

    if name in ("model.embed_tokens.weight", "lm_head.weight"):
        return rows(tensors[name], c["vocab_size"] // tp)
    if name == "model.norm.weight":
        return tensors[name]
    layer = name.split(".")[2]
    p = f"model.layers.{layer}."
    leaf = name.split(".", 3)[3]
    if leaf in (
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.kv_a_layernorm.weight",
        "self_attn.q_a_layernorm.weight",
    ):
        return tensors[p + leaf]
    if leaf == "mlp.gate_weight":
        return tensors[p + "mlp.gate.weight"]
    if leaf == "self_attn.q_proj_weight":
        return rows(tensors[p + "self_attn.q_proj.weight"], nh * qk).T
    if leaf == "self_attn.q_a_proj_weight":
        return tensors[p + "self_attn.q_a_proj.weight"].T
    if leaf == "self_attn.q_b_proj_weight":
        return rows(tensors[p + "self_attn.q_b_proj.weight"], nh * qk).T
    if leaf == "self_attn.kv_a_proj_weight":
        return tensors[p + "self_attn.kv_a_proj_with_mqa.weight"].T
    if leaf == "self_attn.kv_b_proj_weight":
        return rows(tensors[p + "self_attn.kv_b_proj.weight"], nh * nope_v).T
    if leaf == "self_attn.o_proj_weight":
        return cols(tensors[p + "self_attn.o_proj.weight"], nh * c["v_head_dim"]).T
    if leaf == "mlp.e_score_correction_bias":
        return tensors[p + "mlp.gate.e_score_correction_bias"].to(torch.float32)
    experts = range(rank * local, (rank + 1) * local)
    if leaf == "mlp.experts_gate_up_weight":
        return torch.stack(
            [
                torch.stack(
                    [
                        tensors[p + f"mlp.experts.{e}.gate_proj.weight"].T,
                        tensors[p + f"mlp.experts.{e}.up_proj.weight"].T,
                    ],
                    dim=1,
                )
                for e in experts
            ]
        )
    if leaf == "mlp.experts_down_weight":
        return torch.stack(
            [tensors[p + f"mlp.experts.{e}.down_proj.weight"].T for e in experts]
        )
    for block in ("mlp.shared_experts.", "mlp."):
        if leaf.startswith(block) and leaf.endswith("_proj_weight"):
            proj = leaf[len(block) : -len("_proj_weight")]
            w = tensors[p + f"{block}{proj}_proj.weight"]
            if proj == "down":
                return cols(w, w.shape[1] // tp).T
            return rows(w, w.shape[0] // tp).T
    raise KeyError(name)


class TinyModelHarness(nn.Module):
    """Run the DeepSeek-V3 model of ``src/`` on one CPU rank with its own KV cache.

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
        config = checkpoint_config(self.checkpoint)
        rank, tp = self.model.rank, self.model.world_size
        mismatched = []
        names = sorted(n for n, _ in self.model.named_parameters())
        for name, param in self.model.named_parameters():
            expected = expected_shard(name, tensors, config, rank, tp)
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
    factory = _local_src.load().DeepseekV3ForCausalLM
    config = checkpoint_hf_config(checkpoint)
    with torch.device("meta"):
        model = factory.from_configs(config, None)
    model.load_weights(checkpoint, torch.device(device), None)
    on_meta = [n for n, p in model.named_parameters() if p.is_meta]
    assert not on_meta, f"load_weights left parameters on meta: {on_meta[:4]}"
    on_meta = [n for n, b in model.named_buffers() if b.is_meta]
    assert not on_meta, f"buffers on meta: {on_meta[:4]}"
    return TinyModelHarness(model.eval(), checkpoint)


class MappingCheckHarness(nn.Module):
    """Check the checkpoint mappings of the pinned-size model of ``src/``.

    The model is built on the meta device at the rank's TP degree. Every
    parameter must have a mapping, every mapped key must be a tensor of the
    pinned checkpoint (``pinned_tensors``), every tensor must be read exactly
    once, and each parameter must have the shape that its sharding gives from
    the checkpoint shape. ``forward`` returns the parameter count and the
    number of mapped keys.
    """

    # Parameters that each rank holds in full. The other parameters are split
    # in tp parts, except the routed experts, which split by expert.
    REPLICATED = (
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_a_proj_weight",
        "self_attn.q_a_layernorm.weight",
        "self_attn.kv_a_proj_weight",
        "self_attn.kv_a_layernorm.weight",
        "mlp.gate_weight",
        "mlp.e_score_correction_bias",
        "model.norm.weight",
    )

    def __init__(self, model: nn.Module, tp: int):
        super().__init__()
        checkpoint = pinned_tensors()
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
            factor = 1 if name.endswith(self.REPLICATED) else tp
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

    factory = _local_src.load().DeepseekV3ForCausalLM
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

    factory = _local_src.load().DeepseekV3ForCausalLM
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
        for name, tensor in reference_state_dict(
            checkpoint, dtype, config.num_hidden_layers
        ).items()
        if name.startswith(prefix)
    }
    moe.load_state_dict(state, strict=True, assign=True)
    return moe.eval()
