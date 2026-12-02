# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared constants and helpers of the Glm4MoeLite contrib tests.

Load this module through ``_local_src.helper("glm4_moe_lite_test_utils")``.

The tiny-model helpers build the transformers ``Glm4MoeLiteForCausalLM`` with
random weights, and write it in the key layout of the published checkpoint
(one tensor for each expert). The transformers model is the independent
reference of the CPU tests.
"""

import os

import torch

ARCHITECTURE = "Glm4MoeLiteForCausalLM"

MODEL_ID = "zai-org/GLM-4.7-Flash"
# The pinned HuggingFace revision of the checkpoint.
HF_REVISION = "7dd20894a642a0aa287e9827cb1a1f7f91386b67"
# A local snapshot of HF_REVISION. Without it, the tests download HF_REVISION.
CHECKPOINT_ENV = "GLM4_MOE_LITE_CHECKPOINT_PATH"

# The tensor-parallel degree of the device test. 20 Q heads: TP 4 gives 5
# heads on each rank.
DEVICE_TP = 4

# config.json of zai-org/GLM-4.7-Flash at HF_REVISION.
PINNED_CONFIG = {
    "architectures": ["Glm4MoeLiteForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "pad_token_id": 154820,
    "eos_token_id": [154820, 154827, 154829],
    "hidden_act": "silu",
    "hidden_size": 2048,
    "intermediate_size": 10240,
    "max_position_embeddings": 202752,
    "model_type": "glm4_moe_lite",
    "moe_intermediate_size": 1536,
    "topk_method": "noaux_tc",
    "norm_topk_prob": True,
    "num_attention_heads": 20,
    "n_group": 1,
    "topk_group": 1,
    "n_routed_experts": 64,
    "n_shared_experts": 1,
    "routed_scaling_factor": 1.8,
    "num_experts_per_tok": 4,
    "first_k_dense_replace": 1,
    "num_hidden_layers": 47,
    "num_key_value_heads": 20,
    "num_nextn_predict_layers": 1,
    "partial_rotary_factor": 1.0,
    "rms_norm_eps": 1e-05,
    "rope_scaling": None,
    "rope_theta": 1000000,
    "tie_word_embeddings": False,
    "dtype": "bfloat16",
    "transformers_version": "5.0.0rc0",
    "q_lora_rank": 768,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "v_head_dim": 256,
    "vocab_size": 154880,
}

# Number of tensors in model.safetensors.index.json at HF_REVISION: 9,703.
# 212 of them are the MTP layer (``model.layers.47``), which the model does
# not load. The other 9,491 are 3 for the embedding, the final norm and the LM
# head, 12 for the dense layer 0, and 206 for each of the 46 MoE layers (9
# attention and norm tensors, 2 router tensors, 3 shared-expert tensors and
# 3 tensors for each of the 64 experts).
NUM_CHECKPOINT_KEYS = 9703
NUM_MTP_KEYS = 212
NUM_MODEL_KEYS = 3 + 12 + 46 * (9 + 2 + 3 + 3 * 64)

_ATTENTION_KEYS = (
    "q_a_proj.weight",
    "q_a_layernorm.weight",
    "q_b_proj.weight",
    "kv_a_proj_with_mqa.weight",
    "kv_a_layernorm.weight",
    "kv_b_proj.weight",
    "o_proj.weight",
)
_PROJ = ("gate_proj", "up_proj", "down_proj")


def checkpoint_keys(num_layers: int, num_experts: int, num_dense: int = 1) -> set[str]:
    """Return the tensor names of the published checkpoint layout, without MTP.

    The first ``num_dense`` layers have a dense MLP. Each MoE layer has one
    ``gate_proj``, ``up_proj`` and ``down_proj`` tensor for each expert, a
    shared expert, and the router ``mlp.gate`` with its correction bias.
    """
    keys = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
    for i in range(num_layers):
        p = f"model.layers.{i}"
        keys |= {f"{p}.input_layernorm.weight", f"{p}.post_attention_layernorm.weight"}
        keys |= {f"{p}.self_attn.{k}" for k in _ATTENTION_KEYS}
        if i < num_dense:
            keys |= {f"{p}.mlp.{proj}.weight" for proj in _PROJ}
            continue
        keys |= {f"{p}.mlp.gate.weight", f"{p}.mlp.gate.e_score_correction_bias"}
        keys |= {f"{p}.mlp.shared_experts.{proj}.weight" for proj in _PROJ}
        for e in range(num_experts):
            keys |= {f"{p}.mlp.experts.{e}.{proj}.weight" for proj in _PROJ}
    return keys


def hf_config(**overrides):
    """Return the pinned config as a transformers ``Glm4MoeLiteConfig``."""
    from transformers import Glm4MoeLiteConfig

    cfg = dict(PINNED_CONFIG)
    cfg.update(overrides)
    return Glm4MoeLiteConfig(**cfg)


def resolve_checkpoint() -> str:
    """Return a local directory with the checkpoint at HF_REVISION.

    ``GLM4_MOE_LITE_CHECKPOINT_PATH`` points at a local snapshot. Without it,
    download HF_REVISION from the HuggingFace Hub (about 62 GB).
    """
    path = os.environ.get(CHECKPOINT_ENV)
    if path:
        if not os.path.isdir(path):
            raise FileNotFoundError(
                f"{CHECKPOINT_ENV}={path!r} is not a directory. Set it to a "
                f"local snapshot of {MODEL_ID} at revision {HF_REVISION}."
            )
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=HF_REVISION)


# =============================================================================
# Tiny random-weight model (CPU tests)
# =============================================================================

# The tiny geometry keeps the structure of the released model: MLA with a
# low-rank Q path, qk_head_dim == v_head_dim (192 + 64 = 256, as released),
# one dense layer, then one MoE layer with a shared expert and a correction
# bias. 4 heads give 2 heads for each rank at TP 2. The LoRA ranks of 256
# give H // 128 = 2 tiles, so every projection also fits the qkv_tkg grid.
TINY_CONFIG_KWARGS = dict(
    vocab_size=512,
    hidden_size=512,
    intermediate_size=1024,
    moe_intermediate_size=256,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=4,
    q_lora_rank=256,
    kv_lora_rank=256,
    qk_nope_head_dim=192,
    qk_rope_head_dim=64,
    v_head_dim=256,
    n_routed_experts=8,
    num_experts_per_tok=2,
    n_shared_experts=1,
    routed_scaling_factor=1.8,
    n_group=1,
    topk_group=1,
    norm_topk_prob=True,
    mlp_layer_types=["dense", "sparse"],
    max_position_embeddings=512,
    rms_norm_eps=1e-5,
    rope_theta=1000000.0,
    tie_word_embeddings=False,
    num_nextn_predict_layers=0,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
)


def make_tiny_hf_config(**overrides):
    """Return the tiny transformers Glm4MoeLite config with eager attention."""
    from transformers import Glm4MoeLiteConfig

    kwargs = dict(TINY_CONFIG_KWARGS)
    kwargs.update(overrides)
    config = Glm4MoeLiteConfig(**kwargs)
    config.architectures = [ARCHITECTURE]
    config.torch_dtype = torch.bfloat16
    config._attn_implementation = "eager"
    if hasattr(config, "_experts_implementation"):
        config._experts_implementation = "eager"
    return config


def make_tiny_hf_model(seed: int = 42, **overrides):
    """Build the tiny transformers model in BF16 with random weights.

    The norm weights and the router correction bias get random values, so a
    wrong norm or a missing selection bias is visible. transformers
    initializes the bias to zero. The bias stays in FP32, as in
    ``from_pretrained``.
    """
    from transformers import Glm4MoeLiteForCausalLM

    torch.manual_seed(seed)
    model = Glm4MoeLiteForCausalLM(make_tiny_hf_config(**overrides))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.dim() >= 2:
                param.normal_(0.0, 0.05)
            elif name.endswith("norm.weight"):
                param.uniform_(0.8, 1.2)
        for name, buf in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                buf.copy_(torch.rand_like(buf) * 0.1)
    model = model.to(torch.bfloat16).eval()
    for module in model.modules():
        bias = getattr(module, "e_score_correction_bias", None)
        if isinstance(bias, torch.Tensor):
            bias.data = bias.data.float()
    return model


def hf_state_dict_to_checkpoint(model) -> dict[str, torch.Tensor]:
    """Convert the transformers state dict to the per-expert checkpoint layout.

    transformers keeps the experts fused in memory (``gate_up_proj`` [E, 2I, H]
    and ``down_proj`` [E, H, I]). The published checkpoint keeps one tensor
    for each expert, so the tiny checkpoint uses the same layout.
    """
    out = {}
    for key, tensor in model.state_dict().items():
        tensor = tensor.detach().contiguous()
        if key.endswith("mlp.experts.gate_up_proj"):
            prefix = key[: -len("gate_up_proj")]
            inter = tensor.shape[1] // 2
            for e in range(tensor.shape[0]):
                out[f"{prefix}{e}.gate_proj.weight"] = tensor[e, :inter].clone()
                out[f"{prefix}{e}.up_proj.weight"] = tensor[e, inter:].clone()
        elif key.endswith("mlp.experts.down_proj"):
            prefix = key[: -len("down_proj")]
            for e in range(tensor.shape[0]):
                out[f"{prefix}{e}.down_proj.weight"] = tensor[e].clone()
        else:
            out[key] = tensor.clone()
    return out


def write_tiny_checkpoint(model_dir: str, model) -> str:
    """Write config.json and model.safetensors of the tiny model to model_dir."""
    from safetensors.torch import save_file

    os.makedirs(model_dir, exist_ok=True)
    model.config.save_pretrained(model_dir)
    save_file(
        hf_state_dict_to_checkpoint(model),
        os.path.join(model_dir, "model.safetensors"),
        metadata={"format": "pt"},
    )
    return model_dir


@torch.no_grad()
def hf_full_logits(model, input_ids: torch.Tensor) -> torch.Tensor:
    """Return the transformers logits [T, V] in FP32 for one sequence [T]."""
    out = model(input_ids=input_ids.unsqueeze(0), use_cache=False)
    return out.logits[0].float()


# =============================================================================
# MPExecutor harness (top level, so that the workers can unpickle it)
# =============================================================================


class FullModelHarness(torch.nn.Module):
    """Run the model with a KV cache that the harness owns."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, positions, attn_metadata, sampling_positions):
        return self.model(
            input_ids=input_ids,
            positions=positions,
            attn_metadata=attn_metadata,
            sampling_positions=sampling_positions,
        )


def load_full_model_harness(
    factory_cls, checkpoint_dir: str, num_blocks: int, block_size: int, device: str
):
    """MPExecutor ``model_load``: the full model through the factory and load_weights.

    The model returns raw logits (no on-device sampling), so the test can
    compare them with transformers.
    """
    from transformers import AutoConfig

    from vllm_neuron.model.neuron_config import NeuronConfig

    hf_config = AutoConfig.from_pretrained(checkpoint_dir)
    model = factory_cls.from_configs(
        hf_config, NeuronConfig(on_device_sampling_config=None)
    )
    model.load_weights(checkpoint_dir, device, None)
    model = model.to(device).eval()
    kv_caches = {}
    for spec in model.get_kv_spec().layers:
        shape = (num_blocks, spec.num_kv_heads, block_size, spec.head_size)
        kv_caches[spec.name] = [
            torch.zeros(shape, dtype=spec.dtype, device=device),
            torch.zeros(shape, dtype=spec.dtype, device=device),
        ]
    model.bind_kv_cache(kv_caches)
    return FullModelHarness(model)


def make_attn_metadata(
    num_layers: int,
    max_query_len: int,
    slot_mapping: torch.Tensor,
    block_size: int,
    block_table: torch.Tensor,
) -> dict:
    """Build the per-layer attention metadata that the model reads."""
    meta = {
        "max_query_len": max_query_len,
        "decode_token_threshold": 1,
        "slot_mapping": slot_mapping,
        "block_size": block_size,
        "block_table_tensor": block_table,
        "max_blocks_per_seq": block_table.shape[1],
        "kv_segment_size": None,
    }
    return {f"layers.{i}.self_attn": dict(meta) for i in range(num_layers)}
