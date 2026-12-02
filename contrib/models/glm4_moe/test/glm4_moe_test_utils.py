# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the GLM-4.5 MoE CPU tests.

* ``PUBLISHED_CONFIG``: the ``config.json`` of ``zai-org/GLM-4.5-Air`` at the
  pinned revision, so the config tests run without a download.
  ``GLM_4_7_CONFIG`` is the ``config.json`` of ``zai-org/GLM-4.7``, which uses
  QK-norm and which the factory rejects.
* ``published_checkpoint_keys``: the tensor names of the published checkpoint
  layout (one tensor for each expert, and the MTP layer at index
  ``num_hidden_layers``). ``PUBLISHED_NUM_TENSORS`` and
  ``PUBLISHED_NON_MTP_KEYS_SHA256`` pin the names of
  ``model.safetensors.index.json`` at the pinned revision.
* ``FakeSafeSlice`` and ``load_weights_from_slices``: run the weight loaders of
  a module on in-memory tensors, as ``SafetensorsCheckpoint`` does on the
  safetensors slices of a checkpoint.
* ``TINY``, ``tiny_hf_config``, ``make_tiny_hf_model``, ``hf_checkpoint_state``
  and ``write_tiny_checkpoint``: a seeded random-weight tiny model in the
  published checkpoint layout.
"""

import hashlib
import json
import os

import torch

ARCHITECTURE = "Glm4MoeForCausalLM"
MODEL_ID = "zai-org/GLM-4.5-Air"
REVISION = "a24ceef6ce4f3536971efe9b778bdaa1bab18daa"
#: The TP degree of the integration test and the serve command.
DEVICE_TP = 32

#: config.json of zai-org/GLM-4.5-Air at REVISION.
PUBLISHED_CONFIG = {
    "architectures": [ARCHITECTURE],
    "attention_bias": True,
    "attention_dropout": 0.0,
    "pad_token_id": 151329,
    "eos_token_id": [151329, 151336, 151338],
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "partial_rotary_factor": 0.5,
    "initializer_range": 0.02,
    "intermediate_size": 10944,
    "max_position_embeddings": 131072,
    "model_type": "glm4_moe",
    "moe_intermediate_size": 1408,
    "norm_topk_prob": True,
    "num_attention_heads": 96,
    "n_group": 1,
    "topk_group": 1,
    "n_routed_experts": 128,
    "n_shared_experts": 1,
    "routed_scaling_factor": 1.0,
    "num_experts_per_tok": 8,
    "first_k_dense_replace": 1,
    "num_hidden_layers": 46,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-05,
    "rope_scaling": None,
    "rope_theta": 1000000,
    "num_nextn_predict_layers": 1,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.54.0",
    "use_cache": True,
    "use_qk_norm": False,
    "vocab_size": 151552,
}

#: config.json of zai-org/GLM-4.7 (the same architecture string, with QK-norm).
GLM_4_7_CONFIG = {
    **PUBLISHED_CONFIG,
    "hidden_size": 5120,
    "intermediate_size": 12288,
    "max_position_embeddings": 202752,
    "moe_intermediate_size": 1536,
    "n_routed_experts": 160,
    "routed_scaling_factor": 2.5,
    "first_k_dense_replace": 3,
    "num_hidden_layers": 92,
    "use_qk_norm": True,
}

#: Tensor count of model.safetensors.index.json at REVISION, with the MTP layer.
PUBLISHED_NUM_TENSORS = 18329
#: Tensor count without the MTP layer (index 46), which the model does not load.
PUBLISHED_NUM_NON_MTP_TENSORS = 17925
#: SHA-256 of the newline-joined sorted tensor names of the index at REVISION,
#: without the MTP layer.
PUBLISHED_NON_MTP_KEYS_SHA256 = (
    "39c0e1fe38e04bca8101df30c4f88c9089dd65d8d390428beed455819adc1d38"
)

_MTP_ONLY_KEYS = (
    "eh_proj.weight",
    "embed_tokens.weight",
    "enorm.weight",
    "hnorm.weight",
    "shared_head.head.weight",
    "shared_head.norm.weight",
)


def published_checkpoint_keys(config: dict, include_mtp: bool = False) -> set[str]:
    """Return the tensor names of a checkpoint in the published layout.

    Each decoder layer has the Q, K and V projections with a bias and the O
    projection without one. The first ``first_k_dense_replace`` layers have a
    dense MLP; the others have the router (``gate.weight`` and
    ``gate.e_score_correction_bias``), the shared expert and one tensor for
    each projection of each routed expert. The MTP layers come after the
    decoder layers, with a few extra tensors.
    """
    keys = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
    num_layers = config["num_hidden_layers"]
    num_mtp = config.get("num_nextn_predict_layers", 0) if include_mtp else 0
    for i in range(num_layers + num_mtp):
        p = f"model.layers.{i}"
        keys |= {f"{p}.input_layernorm.weight", f"{p}.post_attention_layernorm.weight"}
        for proj in ("q", "k", "v"):
            keys |= {
                f"{p}.self_attn.{proj}_proj.weight",
                f"{p}.self_attn.{proj}_proj.bias",
            }
        keys.add(f"{p}.self_attn.o_proj.weight")
        if i < config["first_k_dense_replace"]:
            keys |= {f"{p}.mlp.{proj}_proj.weight" for proj in ("gate", "up", "down")}
        else:
            keys |= {f"{p}.mlp.gate.weight", f"{p}.mlp.gate.e_score_correction_bias"}
            for proj in ("gate", "up", "down"):
                keys.add(f"{p}.mlp.shared_experts.{proj}_proj.weight")
                keys |= {
                    f"{p}.mlp.experts.{e}.{proj}_proj.weight"
                    for e in range(config["n_routed_experts"])
                }
        if i >= num_layers:
            keys |= {f"{p}.{name}" for name in _MTP_ONLY_KEYS}
    return keys


def keys_digest(keys) -> str:
    """Return the SHA-256 of the newline-joined sorted names."""
    return hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()


class FakeSafeSlice:
    """A ``PySafeSlice`` stand-in over an in-memory tensor."""

    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor

    def get_shape(self) -> list[int]:
        return list(self._tensor.shape)

    def __getitem__(self, index) -> torch.Tensor:
        return self._tensor[index]


def load_weights_from_slices(
    module: torch.nn.Module, slice_map: dict, mappings: dict, rank: int
) -> dict[str, torch.Tensor]:
    """Run the weight loader of each parameter of ``module`` for one rank.

    Args:
        module: The module. Its parameters can be on the meta device.
        slice_map: Checkpoint key -> ``FakeSafeSlice``.
        mappings: Parameter name -> checkpoint key or list of keys, as
            ``get_weight_mappings`` gives them (with the module prefix removed).
        rank: The TP rank.

    Returns:
        Parameter name -> loaded CPU tensor, cast to the parameter dtype, as
        ``SafetensorsCheckpoint.load_sharded_pipelined`` casts it.
    """
    from vllm_neuron.utils.weight_loader import get_weight_loader, has_weight_loader

    state = {}
    for name, param in module.named_parameters():
        keys = mappings.get(name, name)
        keys = keys if isinstance(keys, list) else [keys]
        slices = [slice_map[k] for k in keys]
        if has_weight_loader(param):
            tensor = get_weight_loader(param).load(slices, rank)
        else:
            tensor = slices[0][:]
        state[name] = tensor.to(param.dtype).contiguous()
    return state


#: Tiny configuration. It keeps the GLM-4.5-Air structure: 12 Q heads for each
#: KV group (padded to 16 slots), partial RoPE with factor 0.5, QKV bias, a
#: dense layer 0 whose intermediate size no TP degree divides into a multiple of
#: 128, a shared expert, and a sigmoid router with a correction bias. At TP 8
#: each rank holds 4 Q slots and 1 KV head, and 4 ranks share each KV head, as
#: GLM-4.5-Air does at TP 32.
TINY = dict(
    vocab_size=512,
    hidden_size=256,
    intermediate_size=344,
    moe_intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=24,
    num_key_value_heads=2,
    head_dim=64,
    partial_rotary_factor=0.5,
    rope_theta=10000.0,
    rms_norm_eps=1e-5,
    attention_bias=True,
    use_qk_norm=False,
    n_routed_experts=16,
    num_experts_per_tok=4,
    n_shared_experts=1,
    first_k_dense_replace=1,
    norm_topk_prob=True,
    routed_scaling_factor=2.5,
    n_group=1,
    topk_group=1,
    max_position_embeddings=1024,
    tie_word_embeddings=False,
    hidden_act="silu",
)


def tiny_hf_config(**overrides):
    """Return the transformers ``Glm4MoeConfig`` of ``TINY`` (eager attention)."""
    from transformers import Glm4MoeConfig as HFGlm4MoeConfig

    fields = {**TINY, **overrides}
    cfg = HFGlm4MoeConfig(
        **fields,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": fields["rope_theta"],
            "partial_rotary_factor": fields["partial_rotary_factor"],
        },
    )
    cfg._attn_implementation = "eager"
    return cfg


def randomize(module: torch.nn.Module, std: float = 0.1) -> None:
    """Give every parameter and the router correction bias a random value.

    The correction bias gets a larger spread (0.5), so that it changes the
    expert selection.
    """
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn_like(p) * std)
        for name, t in list(module.named_buffers()) + list(module.named_parameters()):
            if name.endswith("e_score_correction_bias"):
                t.copy_(torch.randn_like(t) * 0.5)


def make_tiny_hf_model(seed: int = 42, std: float = 0.05):
    """Return a seeded random-weight transformers model of ``TINY`` in FP32."""
    from transformers import Glm4MoeForCausalLM

    torch.manual_seed(seed)
    model = Glm4MoeForCausalLM(tiny_hf_config()).eval()
    randomize(model, std)
    # RMSNorm weights near 1, as in a trained model.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + torch.randn_like(p) * std)
    return model


def hf_moe_checkpoint_state(sd: dict, num_experts: int, hidden: int, inter: int):
    """Convert the MoE entries of a transformers state dict to the checkpoint layout.

    ``sd`` holds the keys of one ``Glm4MoeMoE`` (no prefix). transformers >= 5
    keeps fused expert tensors (``experts.gate_up_proj`` and
    ``experts.down_proj``); the published checkpoint has one tensor for each
    projection of each expert.
    """
    out = {
        "gate.weight": sd["gate.weight"],
        "gate.e_score_correction_bias": sd["gate.e_score_correction_bias"],
    }
    for proj in ("gate", "up", "down"):
        out[f"shared_experts.{proj}_proj.weight"] = sd[
            f"shared_experts.{proj}_proj.weight"
        ]
    if "experts.gate_up_proj" in sd:
        gate_up = sd["experts.gate_up_proj"]
        down = sd["experts.down_proj"]
        if gate_up.shape[1] != 2 * inter:
            gate_up = gate_up.transpose(1, 2)
        if down.shape[1] != hidden:
            down = down.transpose(1, 2)
        assert gate_up.shape == (num_experts, 2 * inter, hidden)
        assert down.shape == (num_experts, hidden, inter)
        for e in range(num_experts):
            out[f"experts.{e}.gate_proj.weight"] = gate_up[e, :inter].contiguous()
            out[f"experts.{e}.up_proj.weight"] = gate_up[e, inter:].contiguous()
            out[f"experts.{e}.down_proj.weight"] = down[e].contiguous()
    else:
        for e in range(num_experts):
            for proj in ("gate", "up", "down"):
                key = f"experts.{e}.{proj}_proj.weight"
                out[key] = sd[key]
    return out


def hf_checkpoint_state(model) -> dict[str, torch.Tensor]:
    """Return the state dict of a transformers model in the published layout."""
    cfg = model.config
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    out = {}
    moe_prefixes = set()
    for key in sd:
        if ".mlp.gate." in key or ".mlp.experts." in key or ".shared_experts." in key:
            moe_prefixes.add(key.split(".mlp.")[0] + ".mlp.")
        else:
            out[key] = sd[key]
    for prefix in sorted(moe_prefixes):
        local = {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)}
        moe = hf_moe_checkpoint_state(
            local, cfg.n_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size
        )
        out.update({prefix + k: v for k, v in moe.items()})
    return out


def tiny_config_dict(model) -> dict:
    """Return a ``config.json`` dict in the published format for a tiny model."""
    cfg = dict(PUBLISHED_CONFIG)
    cfg.update({k: v for k, v in TINY.items()})
    cfg["rope_theta"] = TINY["rope_theta"]
    cfg["num_nextn_predict_layers"] = 0
    cfg["pad_token_id"] = 0
    cfg["eos_token_id"] = [1]
    cfg["torch_dtype"] = "bfloat16"
    return cfg


def write_tiny_checkpoint(directory: str, model) -> str:
    """Write ``model`` as a BF16 checkpoint in the published layout.

    The router correction bias stays in FP32, as in the published checkpoint.
    """
    from safetensors.torch import save_file

    state = hf_checkpoint_state(model)
    state = {
        k: (
            v.float().contiguous()
            if k.endswith("e_score_correction_bias")
            else v.to(torch.bfloat16).contiguous()
        )
        for k, v in state.items()
    }
    os.makedirs(directory, exist_ok=True)
    name = "model.safetensors"
    save_file(state, os.path.join(directory, name), metadata={"format": "pt"})
    with open(os.path.join(directory, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": {k: name for k in sorted(state)}}, f)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(tiny_config_dict(model), f, indent=2)
    return directory
