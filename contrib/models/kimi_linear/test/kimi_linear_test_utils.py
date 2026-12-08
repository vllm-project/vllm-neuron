# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the Kimi-Linear contrib tests.

- The pinned ``config.json`` of ``moonshotai/Kimi-Linear-48B-A3B-Base``, so
  that the config and geometry tests need no download.
- The HF reference: the ``KimiLinearForCausalLM`` that transformers 5.17
  ships. It loads the original checkpoint layout (separate q/k/v convolutions,
  one tensor for each expert) through the transformers weight conversion, and
  its KDA kernels have torch fallbacks that run on CPU. The checkpoint's own
  remote code needs the ``fla`` Triton kernels, so the tests do not use it.
- A random-weight tiny checkpoint in the original layout of the real one. It
  keeps the paths of the real model: a KDA layer with the dense MLP, KDA and
  MLA layers with the sigmoid-routed MoE and the shared expert, the
  float32 ``A_log`` and ``dt_bias`` tensors and a nonzero selection bias.
"""

import copy
import json
import os

import torch

MODEL_ID = "moonshotai/Kimi-Linear-48B-A3B-Base"
HF_REVISION = "3b171c17bfc4ee348599b6781a2ca8715c21c8dc"
CHECKPOINT_ENV = "KIMI_LINEAR_CHECKPOINT"
ARCHITECTURE = "KimiLinearForCausalLM"

# The tensor-parallel degree of the integration test. 32 MLA heads and 32 KDA
# heads give 2 of each on each rank. Expert parallelism inside the TP group
# (EP 16) gives each rank 16 of the 256 experts with the full intermediate dim
# of 1024.
DEVICE_TP = 16

# config.json of MODEL_ID at HF_REVISION, verbatim.
PINNED_CONFIG = {
    "architectures": [ARCHITECTURE],
    "auto_map": {
        "AutoConfig": "configuration_kimi.KimiLinearConfig",
        "AutoModel": "modeling_kimi.KimiLinearModel",
        "AutoModelForCausalLM": "modeling_kimi.KimiLinearForCausalLM",
    },
    "bos_token_id": 163584,
    "dtype": "bfloat16",
    "eos_token_id": 163586,
    "first_k_dense_replace": 1,
    "head_dim": 72,
    "hidden_act": "silu",
    "hidden_size": 2304,
    "initializer_range": 0.02,
    "intermediate_size": 9216,
    "kv_lora_rank": 512,
    "linear_attn_config": {
        "full_attn_layers": [4, 8, 12, 16, 20, 24, 27],
        "head_dim": 128,
        "kda_layers": [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21]
        + [22, 23, 25, 26],
        "num_heads": 32,
        "short_conv_kernel_size": 4,
    },
    "mla_use_nope": True,
    "model_max_length": 1048576,
    "model_type": "kimi_linear",
    "moe_intermediate_size": 1024,
    "moe_layer_freq": 1,
    "moe_renormalize": True,
    "moe_router_activation_func": "sigmoid",
    "num_attention_heads": 32,
    "num_expert_group": 1,
    "num_experts": 256,
    "num_experts_per_token": 8,
    "num_hidden_layers": 27,
    "num_key_value_heads": 32,
    "num_nextn_predict_layers": 0,
    "num_shared_experts": 1,
    "pad_token_id": 163839,
    "q_lora_rank": None,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "rms_norm_eps": 1e-05,
    "rope_scaling": None,
    "rope_theta": 10000.0,
    "routed_scaling_factor": 2.446,
    "tie_word_embeddings": False,
    "topk_group": 1,
    "transformers_version": "4.57.0",
    "use_cache": True,
    "use_grouped_topk": True,
    "v_head_dim": 128,
    "vocab_size": 163840,
}

# The tiny checkpoint. Layers 0, 1 and 3 are KDA layers and layer 2 is the MLA
# layer; layer 0 has the dense MLP. At TP 2: 2 MLA heads (latent 64, nope 32,
# rope 16, v 32) and 2 KDA heads of dim 32 on each rank, and 8 experts with an
# intermediate dim of 128 (64 on each rank without EP, 4 experts with the full
# 128 on each rank with EP 2).
TINY_OVERRIDES = {
    "hidden_size": 256,
    "intermediate_size": 256,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "kv_lora_rank": 64,
    "qk_nope_head_dim": 32,
    "qk_rope_head_dim": 16,
    "v_head_dim": 32,
    "head_dim": 16,
    "linear_attn_config": {
        "full_attn_layers": [3],
        "head_dim": 32,
        "kda_layers": [1, 2, 4],
        "num_heads": 4,
        "short_conv_kernel_size": 4,
    },
    "moe_intermediate_size": 128,
    "num_experts": 8,
    "num_experts_per_token": 2,
    "vocab_size": 512,
    "model_max_length": 4096,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 0,
}
TINY_TP = 2


# =============================================================================
# Configs and checkpoints
# =============================================================================


def resolve_checkpoint() -> str:
    """Return the checkpoint of the integration test.

    ``KIMI_LINEAR_CHECKPOINT`` points at a local directory with the pinned
    revision. Without it, download the JSON, tokenizer, remote-code and
    safetensors files of the pinned revision from the HuggingFace Hub (about
    98 GB).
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
        allow_patterns=["*.json", "*.safetensors", "*.py", "*.model", "*.jinja"],
    )


def tiny_config(**overrides) -> dict:
    """Return the ``config.json`` dict of the tiny checkpoint.

    The tiny config has no ``auto_map``: it has no remote-code files.
    """
    config = copy.deepcopy(PINNED_CONFIG)
    config.pop("auto_map")
    config.update(copy.deepcopy(TINY_OVERRIDES))
    config.update(copy.deepcopy(overrides))
    return config


def write_config(directory: str, config: dict) -> str:
    """Write ``config`` as ``config.json`` into ``directory``."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return directory


def load_reference(model_checkpoint, dtype, config=None):
    """Load a Kimi-Linear checkpoint as the transformers ``KimiLinearForCausalLM``.

    transformers 5.17 ships ``KimiLinearForCausalLM``, which loads the
    original checkpoint layout and runs on CPU. The loader does not use the
    checkpoint's remote code (``trust_remote_code=False``).

    vLLM registers its own ``kimi_linear`` config class with
    ``transformers.AutoConfig``, so the loader reads ``config.json`` with the
    transformers ``KimiLinearConfig`` unless ``config`` is already one.

    This is the ``model_loader`` of ``get_cached_reference_goldens``.
    """
    from transformers import KimiLinearConfig, KimiLinearForCausalLM

    if not isinstance(config, KimiLinearConfig):
        config = KimiLinearConfig.from_pretrained(model_checkpoint)
    model = KimiLinearForCausalLM.from_pretrained(
        model_checkpoint,
        config=config,
        dtype=dtype,
        attn_implementation="sdpa",
        trust_remote_code=False,
    )
    model.eval()
    return model


def _tiny_tensors(config: dict, seed: int) -> dict[str, torch.Tensor]:
    """Return random tensors with the names, shapes and dtypes of the real checkpoint."""
    gen = torch.Generator().manual_seed(seed)
    hidden = config["hidden_size"]
    vocab = config["vocab_size"]
    linear = config["linear_attn_config"]
    kda_heads, kda_dim = linear["num_heads"], linear["head_dim"]
    proj = kda_heads * kda_dim
    conv = linear["short_conv_kernel_size"]
    heads = config["num_attention_heads"]
    nope, rope, vdim = (
        config["qk_nope_head_dim"],
        config["qk_rope_head_dim"],
        config["v_head_dim"],
    )
    latent = config["kv_lora_rank"]
    experts = config["num_experts"]
    moe_i = config["moe_intermediate_size"]
    shared_i = moe_i * config["num_shared_experts"]
    bf16 = torch.bfloat16

    def normal(*shape, std=0.05):
        return (torch.randn(*shape, generator=gen) * std).to(bf16)

    def norm_weight(size):
        return (1.0 + 0.1 * torch.randn(size, generator=gen)).to(bf16)

    tensors = {
        "model.embed_tokens.weight": normal(vocab, hidden, std=1.0),
        "model.norm.weight": norm_weight(hidden),
        "lm_head.weight": normal(vocab, hidden),
    }
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = norm_weight(hidden)
        tensors[f"{p}.post_attention_layernorm.weight"] = norm_weight(hidden)
        a = f"{p}.self_attn"
        if (i + 1) in linear["kda_layers"]:
            for name in ("q_proj", "k_proj", "v_proj"):
                tensors[f"{a}.{name}.weight"] = normal(proj, hidden)
            for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
                tensors[f"{a}.{name}.weight"] = normal(proj, 1, conv, std=0.3)
            tensors[f"{a}.f_a_proj.weight"] = normal(kda_dim, hidden)
            tensors[f"{a}.f_b_proj.weight"] = normal(proj, kda_dim, std=0.2)
            tensors[f"{a}.g_a_proj.weight"] = normal(kda_dim, hidden)
            tensors[f"{a}.g_b_proj.weight"] = normal(proj, kda_dim, std=0.2)
            tensors[f"{a}.b_proj.weight"] = normal(kda_heads, hidden)
            # The checkpoint stores A_log and dt_bias in float32.
            tensors[f"{a}.A_log"] = torch.empty(1, 1, kda_heads, 1).uniform_(
                -1.0, 1.0, generator=gen
            )
            tensors[f"{a}.dt_bias"] = torch.randn(proj, generator=gen) * 0.5
            tensors[f"{a}.o_norm.weight"] = norm_weight(kda_dim)
            tensors[f"{a}.o_proj.weight"] = normal(hidden, proj)
        else:
            tensors[f"{a}.q_proj.weight"] = normal(heads * (nope + rope), hidden)
            tensors[f"{a}.kv_a_proj_with_mqa.weight"] = normal(latent + rope, hidden)
            tensors[f"{a}.kv_a_layernorm.weight"] = norm_weight(latent)
            tensors[f"{a}.kv_b_proj.weight"] = normal(heads * (nope + vdim), latent)
            tensors[f"{a}.o_proj.weight"] = normal(hidden, heads * vdim)
        if i < config["first_k_dense_replace"]:
            m = f"{p}.mlp"
            tensors[f"{m}.gate_proj.weight"] = normal(
                config["intermediate_size"], hidden
            )
            tensors[f"{m}.up_proj.weight"] = normal(config["intermediate_size"], hidden)
            tensors[f"{m}.down_proj.weight"] = normal(
                hidden, config["intermediate_size"]
            )
        else:
            m = f"{p}.block_sparse_moe"
            # Large router logits keep the top-k choice clear of near ties.
            tensors[f"{m}.gate.weight"] = normal(experts, hidden, std=0.5)
            # The checkpoint stores the selection bias in BF16. A nonzero bias
            # checks that the bias selects the experts and does not weight them.
            tensors[f"{m}.gate.e_score_correction_bias"] = normal(experts, std=0.2)
            for e in range(experts):
                tensors[f"{m}.experts.{e}.w1.weight"] = normal(moe_i, hidden)
                tensors[f"{m}.experts.{e}.w3.weight"] = normal(moe_i, hidden)
                tensors[f"{m}.experts.{e}.w2.weight"] = normal(hidden, moe_i)
            tensors[f"{m}.shared_experts.gate_proj.weight"] = normal(shared_i, hidden)
            tensors[f"{m}.shared_experts.up_proj.weight"] = normal(shared_i, hidden)
            tensors[f"{m}.shared_experts.down_proj.weight"] = normal(hidden, shared_i)
    return {name: t.contiguous() for name, t in tensors.items()}


def make_tiny_checkpoint(directory: str, seed: int = 42, **overrides) -> str:
    """Save a random-weight tiny checkpoint into ``directory``.

    The checkpoint has the tensor names, layouts and dtypes of the real
    checkpoint. ``overrides`` change fields of the tiny ``config.json``.
    """
    from safetensors.torch import save_file

    config = tiny_config(**overrides)
    os.makedirs(directory, exist_ok=True)
    save_file(
        _tiny_tensors(config, seed),
        os.path.join(directory, "model.safetensors"),
        metadata={"format": "pt"},
    )
    write_config(directory, config)
    return directory
