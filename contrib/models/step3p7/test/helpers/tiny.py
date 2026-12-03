# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Configs and a seeded tiny checkpoint for the Step-3.7-Flash CPU tests.

``published_config()`` rebuilds the ``config.json`` of the pinned checkpoint
revision (every field that the model, vLLM or the HF reference reads), so the
config tests run without a download. ``tiny_config()`` keeps the structure of
that config at a small size: a top-level multimodal config with a
``vision_config`` and a ``text_config``, one MTP entry at the end of each
per-layer list, full attention at layer ``i % 4 == 0`` with partial RoPE and
llama3 scaling, sliding layers with more query heads, dense layers first and
MoE layers after, and SwiGLU clamps on the last layers.

``write_tiny_checkpoint`` writes seeded random weights in the checkpoint
layout: stacked ``[E, I, H]`` routed expert tensors, a bf16 router weight, an
fp32 router bias, the tensors of the MTP layer, and vision tensors in a
separate ``model-vit`` shard. The decoder reads none of the MTP or vision
tensors.

The checkpoint's config class is remote code, and the serving commands pass
``--trust-remote-code``. The tiny checkpoint gets a config module in the same
place (``REMOTE_CONFIG_CODE``) that builds the config the way the published
one does: named arguments with the raw field names, set before
``PretrainedConfig.__init__``, the other fields passed on to it, the
untrimmed per-layer lists, and a vision config object.
"""

import copy
import json
from pathlib import Path

import torch

ARCHITECTURE = "Step3p7ForConditionalGeneration"
MODEL_ID = "stepfun-ai/Step-3.7-Flash"
REVISION = "5f6244077ac62e04eec3f320501ff8c2b293373a"

REMOTE_CONFIG_CODE = """\
from transformers.configuration_utils import PretrainedConfig


class Step3p7VisionConfig(PretrainedConfig):
    model_type = "perception_encoder"

    def __init__(
        self,
        width=1536,
        layers=47,
        heads=16,
        image_size=728,
        patch_size=14,
        hidden_act="quick_gelu",
        use_cls_token=False,
        ls_init_value=0.1,
        use_ln_post=False,
        **kwargs,
    ):
        self.width = width
        self.layers = layers
        self.heads = heads
        self.image_size = image_size
        self.patch_size = patch_size
        self.hidden_act = hidden_act
        self.use_cls_token = use_cls_token
        self.ls_init_value = ls_init_value
        self.use_ln_post = use_ln_post
        super().__init__(**kwargs)


class Step3p7TextConfig(PretrainedConfig):
    model_type = "step3p5"
    architectures = ["Step3p5ForCausalLM"]

    def __init__(
        self,
        hidden_size=4096,
        intermediate_size=11264,
        num_attention_heads=64,
        num_attention_groups=8,
        num_hidden_layers=45,
        max_seq_len=128000,
        vocab_size=128815,
        rms_norm_eps=1e-5,
        moe_intermediate_size=1280,
        moe_num_experts=288,
        moe_top_k=8,
        rope_theta=10000,
        rope_scaling=None,
        max_position_embeddings=128000,
        share_expert_dim=1280,
        head_dim=128,
        norm_expert_weight=True,
        layer_types=None,
        sliding_window=None,
        pad_token_id=1,
        attention_dropout=0.0,
        use_head_wise_attn_gate=False,
        use_moe_router_bias=False,
        moe_router_activation="softmax",
        moe_router_scaling_factor=1.0,
        need_fp32_gate=False,
        attention_other_setting=None,
        swiglu_limits=None,
        swiglu_limits_shared=None,
        use_rope_layers=None,
        yarn_only_types=None,
        moe_layers_enum=None,
        **kwargs,
    ):
        torch_dtype = kwargs.get("torch_dtype")
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_attention_heads = num_attention_heads
        self.num_attention_groups = num_attention_groups
        self.num_hidden_layers = num_hidden_layers
        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_num_experts = moe_num_experts
        self.moe_top_k = moe_top_k
        self.rope_theta = rope_theta
        self.rope_scaling = dict(rope_scaling) if rope_scaling else rope_scaling
        self.max_position_embeddings = max_position_embeddings
        self.share_expert_dim = share_expert_dim
        self.head_dim = head_dim
        self.norm_expert_weight = norm_expert_weight
        self.moe_layers_enum = moe_layers_enum
        # Strict validation needs one layer type for each decoder layer.
        trimmed = None if layer_types is None else list(layer_types)[:num_hidden_layers]
        self.layer_types = trimmed
        self.sliding_window = sliding_window
        self.pad_token_id = pad_token_id
        self.attention_dropout = attention_dropout
        self.use_head_wise_attn_gate = use_head_wise_attn_gate
        self.use_moe_router_bias = use_moe_router_bias
        self.moe_router_activation = moe_router_activation
        self.moe_router_scaling_factor = moe_router_scaling_factor
        self.need_fp32_gate = need_fp32_gate
        self.attention_other_setting = attention_other_setting
        self.swiglu_limits = swiglu_limits
        self.swiglu_limits_shared = swiglu_limits_shared
        self.use_rope_layers = use_rope_layers
        self.yarn_only_types = yarn_only_types
        super().__init__(**kwargs)
        if torch_dtype is not None:
            self.torch_dtype = torch_dtype
        self.layer_types = layer_types


class Step3p7Config(PretrainedConfig):
    model_type = "step3p7"

    def __init__(
        self,
        vision_config=None,
        text_config=None,
        understand_projector_stride=2,
        projector_bias=False,
        image_token_id=151679,
        **kwargs,
    ):
        if isinstance(vision_config, dict):
            vision_config = Step3p7VisionConfig(**vision_config)
        self.vision_config = vision_config or Step3p7VisionConfig()
        if isinstance(text_config, dict):
            text_config = Step3p7TextConfig(**text_config)
        self.text_config = text_config or Step3p7TextConfig()
        self.understand_projector_stride = understand_projector_stride
        self.projector_bias = projector_bias
        self.hidden_size = self.text_config.hidden_size
        self.max_position_embeddings = self.text_config.max_position_embeddings
        self.image_token_id = image_token_id
        super().__init__(**kwargs)
"""


def _per_layer_lists(num_layers: int, mtp: int, clamp_layers, shared_clamp_layers):
    n = num_layers + mtp
    full = [i % 4 == 0 for i in range(n)]
    return {
        "layer_types": ["full_attention" if f else "sliding_attention" for f in full],
        "rope_theta": [5000000.0 if f else 10000.0 for f in full],
        "partial_rotary_factors": [0.5 if f else 1.0 for f in full],
        "swiglu_limits": [7 if i in clamp_layers else 0.0 for i in range(n)],
        "swiglu_limits_shared": [
            16 if i in shared_clamp_layers else 0.0 for i in range(n)
        ],
    }


def published_text_config() -> dict:
    """Return the ``text_config`` of the published ``config.json``."""
    cfg = {
        "architectures": ["Step3p5ForCausalLM"],
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": 2.0,
            "original_max_position_embeddings": 131072,
            "low_freq_factor": 1.0,
            "high_freq_factor": 32.0,
        },
        "yarn_only_types": ["full_attention"],
        "model_type": "step3p5",
        "hidden_size": 4096,
        "intermediate_size": 11264,
        "num_hidden_layers": 45,
        "max_seq_len": 262144,
        "max_position_embeddings": 262144,
        "vocab_size": 128896,
        "torch_dtype": "bfloat16",
        "moe_layers_enum": ",".join(str(i) for i in range(3, 45)),
        "use_mfa": False,
        "num_attention_heads": 64,
        "num_attention_groups": 8,
        "head_dim": 128,
        "use_moe": True,
        "moe_num_experts": 288,
        "moe_top_k": 8,
        "moe_intermediate_size": 1280,
        "share_expert_dim": 1280,
        "moe_layer_offset": 0,
        "moe_every_n_layer": 1,
        "norm_expert_weight": True,
        "moe_router_activation": "sigmoid",
        "moe_router_scaling_factor": 3.0,
        "att_impl_type": "GQA",
        "num_nextn_predict_layers": 3,
        "use_head_wise_attn_gate": True,
        "sliding_window": 512,
        "use_moe_router_bias": True,
        "need_fp32_gate": True,
        "sink": False,
        "use_rope_layers": [],
        "eos_token_id": [1, 2, 128007],
        "bos_token_id": 0,
        "attention_other_setting": {
            "attention_type": "sliding_attention",
            "num_attention_heads": 96,
            "num_attention_groups": 8,
            "head_dim": 128,
            "true_head_dim": 128,
        },
    }
    cfg.update(_per_layer_lists(45, 3, {43, 44}, {43, 44}))
    return cfg


def published_config() -> dict:
    """Return the fields of the published ``config.json`` (pinned revision)."""
    return {
        "architectures": [ARCHITECTURE],
        "auto_map": {
            "AutoConfig": "configuration_step3p7.Step3p7Config",
            "AutoProcessor": "processing_step3.Step3VLProcessor",
            "AutoModelForCausalLM": "modeling_step3p7.Step3p7ForConditionalGeneration",
        },
        "model_type": "step3p7",
        "im_end_token": "<im_end>",
        "im_patch_token": "<im_patch>",
        "im_start_token": "<im_start>",
        "image_token_len": 169,
        "patch_token_len": 81,
        "image_token_id": 128001,
        "understand_projector_stride": 2,
        "use_im_start_end": "true",
        "vision_select_layer": -1,
        "projector_bias": False,
        "vision_config": {
            "model_type": "perception_encoder",
            "image_size": 728,
            "patch_size": 14,
            "width": 1536,
            "layers": 47,
            "heads": 16,
            "pool_type": "none",
            "output_dim": None,
            "use_cls_token": False,
            "ls_init_value": 0.1,
            "use_ln_post": False,
            "hidden_act": "quick_gelu",
        },
        "text_config": published_text_config(),
    }


def tiny_config() -> dict:
    """Return a small config with the structure of the published one."""
    cfg = published_config()
    cfg["auto_map"] = {"AutoConfig": "configuration_step3p7.Step3p7Config"}
    cfg["image_token_id"] = 500
    cfg["vision_config"].update({"width": 32, "layers": 1, "heads": 2})
    text = cfg["text_config"]
    text.update(
        {
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 2.0,
                # Small enough that the llama3 rule scales some frequencies.
                "original_max_position_embeddings": 64,
                "low_freq_factor": 1.0,
                "high_freq_factor": 32.0,
            },
            "hidden_size": 256,
            "intermediate_size": 192,
            "num_hidden_layers": 5,
            "max_seq_len": 256,
            "max_position_embeddings": 256,
            "vocab_size": 512,
            "moe_layers_enum": "2,3,4",
            "num_attention_heads": 16,
            "num_attention_groups": 8,
            "head_dim": 64,
            "moe_num_experts": 8,
            "moe_top_k": 2,
            "moe_intermediate_size": 64,
            "share_expert_dim": 64,
            "sliding_window": 16,
            "num_nextn_predict_layers": 1,
            "eos_token_id": [1],
            "attention_other_setting": {
                "attention_type": "sliding_attention",
                "num_attention_heads": 24,
                "num_attention_groups": 8,
                "head_dim": 64,
                "true_head_dim": 64,
            },
        }
    )
    text.update(_per_layer_lists(5, 1, {3, 4}, {3, 4}))
    return cfg


# A read-only copy for the sizes. The config classes of vLLM and transformers
# can change a nested dict of the dict they get, so give each one a fresh
# tiny_config() or published_config().
TINY_CONFIG = tiny_config()
TINY_TEXT = TINY_CONFIG["text_config"]


def _heads(text: dict, layer: int) -> int:
    if text["layer_types"][layer] == "sliding_attention":
        return text["attention_other_setting"]["num_attention_heads"]
    return text["num_attention_heads"]


def tiny_state_dict(cfg: dict | None = None, seed: int = 42) -> dict:
    """Return seeded random tensors in the checkpoint layout."""
    cfg = TINY_CONFIG if cfg is None else cfg
    text = cfg["text_config"]
    gen = torch.Generator().manual_seed(seed)
    h, d = text["hidden_size"], text["head_dim"]
    kv = text["num_attention_groups"]
    e, i_moe = text["moe_num_experts"], text["moe_intermediate_size"]
    moe = {int(x) for x in text["moe_layers_enum"].split(",")}

    def rand(*shape, std=0.05, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=gen) * std).to(dtype)

    state = {
        "model.embed_tokens.weight": rand(text["vocab_size"], h, std=1.0),
        "model.norm.weight": rand(h, std=0.1),
        "lm_head.weight": rand(text["vocab_size"], h),
    }
    for layer in range(text["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        nh = _heads(text, layer)
        state[f"{p}.input_layernorm.weight"] = rand(h, std=0.1)
        state[f"{p}.post_attention_layernorm.weight"] = rand(h, std=0.1)
        a = f"{p}.self_attn"
        state[f"{a}.q_proj.weight"] = rand(nh * d, h)
        state[f"{a}.k_proj.weight"] = rand(kv * d, h)
        state[f"{a}.v_proj.weight"] = rand(kv * d, h)
        state[f"{a}.o_proj.weight"] = rand(h, nh * d)
        state[f"{a}.g_proj.weight"] = rand(nh, h, std=0.2)
        state[f"{a}.q_norm.weight"] = rand(d, std=0.1)
        state[f"{a}.k_norm.weight"] = rand(d, std=0.1)
        if layer in moe:
            m = f"{p}.moe"
            state[f"{m}.gate.weight"] = rand(e, h, std=0.1)
            state[f"{m}.router_bias"] = rand(e, std=0.05, dtype=torch.float32)
            state[f"{m}.gate_proj.weight"] = rand(e, i_moe, h)
            state[f"{m}.up_proj.weight"] = rand(e, i_moe, h)
            state[f"{m}.down_proj.weight"] = rand(e, h, i_moe)
            s = f"{p}.share_expert"
            dim = text["share_expert_dim"]
            state[f"{s}.gate_proj.weight"] = rand(dim, h)
            state[f"{s}.up_proj.weight"] = rand(dim, h)
            state[f"{s}.down_proj.weight"] = rand(h, dim)
        else:
            m = f"{p}.mlp"
            dim = text["intermediate_size"]
            state[f"{m}.gate_proj.weight"] = rand(dim, h)
            state[f"{m}.up_proj.weight"] = rand(dim, h)
            state[f"{m}.down_proj.weight"] = rand(h, dim)
    # One MTP layer in the checkpoint layout. The decoder reads none of it.
    mtp = f"model.layers.{text['num_hidden_layers']}"
    state[f"{mtp}.eh_proj.weight"] = rand(h, 2 * h)
    state[f"{mtp}.enorm.weight"] = rand(h, std=0.1)
    state[f"{mtp}.hnorm.weight"] = rand(h, std=0.1)
    return state


def tiny_vision_state_dict(cfg: dict | None = None, seed: int = 7) -> dict:
    """Return a few vision tensors in the checkpoint layout."""
    cfg = TINY_CONFIG if cfg is None else cfg
    gen = torch.Generator().manual_seed(seed)
    width = cfg["vision_config"]["width"]
    hidden = cfg["text_config"]["hidden_size"]
    return {
        "vision_model.conv1.weight": torch.randn(width, 3, 14, 14, generator=gen).to(
            torch.bfloat16
        ),
        "vision_model.ln_pre.weight": torch.ones(width, dtype=torch.bfloat16),
        "vit_large_projector.weight": torch.randn(hidden, 4 * width, generator=gen).to(
            torch.bfloat16
        ),
    }


def write_tiny_checkpoint(path: str, cfg: dict | None = None, seed: int = 42) -> str:
    """Write the tiny checkpoint as three shards with an index. Return ``path``."""
    from safetensors.torch import save_file

    cfg = tiny_config() if cfg is None else copy.deepcopy(cfg)
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    state = tiny_state_dict(cfg, seed)
    keys = sorted(state)
    shards = {
        "model-00001.safetensors": keys[: len(keys) // 2],
        "model-00002.safetensors": keys[len(keys) // 2 :],
    }
    weight_map = {}
    for name, shard_keys in shards.items():
        save_file({k: state[k].contiguous() for k in shard_keys}, str(root / name))
        weight_map.update({k: name for k in shard_keys})
    vision = tiny_vision_state_dict(cfg)
    save_file(vision, str(root / "model-vit-00001.safetensors"))
    weight_map.update({k: "model-vit-00001.safetensors" for k in vision})
    with open(root / "model.safetensors.index.json", "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)
    with open(root / "config.json", "w") as f:
        json.dump(cfg, f)
    (root / "configuration_step3p7.py").write_text(REMOTE_CONFIG_CODE)
    return str(root)
