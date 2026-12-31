# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers for the GLM-5.3-Flash (text model) contrib tests.

- The pinned ``config.json`` of ``zai-org/GLM-5.3-Flash``, so that the config
  and geometry tests need no download.
- The HF reference of the text model: the transformers ``Glm5NextTextModel``
  and an ``lm_head``, filled from the checkpoint by ``load_text_reference``.
  It renames the checkpoint tensors as the transformers ``glm5_next``
  conversion mapping does, dequantizes the FP8 blocks with their scales, and
  does not read the vision tower or the MTP layer. It reuses no code of
  ``src/``.
- A random-weight tiny checkpoint in the layout of the real one: the outer
  ``glm5_next`` config with an FP8 ``quantization_config``, the
  ``model.language_model.`` prefix, one tensor per expert, FP8 E4M3 weights
  with 128 x 128 block scales where the real checkpoint has them, FP32
  tensors where it has them, the indexer weights, and a vision-tower and an
  MTP tensor that the text model must not read.
"""

import copy
import json
import math
import os
import re
from collections import defaultdict
from types import SimpleNamespace

import torch
from torch import nn

MODEL_ID = "zai-org/GLM-5.3-Flash"
REVISION = "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"
CHECKPOINT_ENV = "GLM5_NEXT_CHECKPOINT_PATH"
ARCHITECTURE = "Glm5NextForConditionalGeneration"
TEXT_PREFIX = "model.language_model."

# The tensor-parallel degree of the integration test. The text model has 64
# MLA heads and 64 KDA heads (one of each on each rank at TP 64) and 288
# routed experts (32 expert groups of 9 experts; the two ranks of a group
# split the expert intermediate width of 2048).
DEVICE_TP = 64

LINEAR = "linear_attention"
SPARSE = "deepseek_sparse_attention"
_NUM_LAYERS = 45
_KDA_LAYERS = [i for i in range(_NUM_LAYERS) if i % 4 != 3]
_MLA_LAYERS = [i for i in range(_NUM_LAYERS) if i % 4 == 3]

# text_config of MODEL_ID at REVISION, verbatim.
PINNED_TEXT_CONFIG = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "dtype": "bfloat16",
    "eos_token_id": [154820, 154827, 154829],
    "first_k_dense_replace": 3,
    "hc_eps": 1e-06,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "head_dim": 0,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "index_head_dim": 128,
    "index_kpool": 4,
    "index_kpool_always_select_tail": True,
    "index_kpool_compress": True,
    "index_n_heads": 32,
    "index_share_for_mtp_iteration": True,
    "index_topk": 2048,
    "indexer_rope_interleave": True,
    "indexer_types": ["full"] * _NUM_LAYERS,
    "initializer_range": 0.02,
    "intermediate_size": 12288,
    "kv_lora_rank": 512,
    "layer_types": [SPARSE if i % 4 == 3 else LINEAR for i in range(_NUM_LAYERS)],
    "linear_attn_config": {
        "num_heads": 64,
        "gate_lower_bound": -5.0,
        "head_dim": 128,
        "short_conv_kernel_size": 4,
        "kda_layers": _KDA_LAYERS,
        "full_attn_layers": _MLA_LAYERS,
    },
    "max_position_embeddings": 1048576,
    "mhc": True,
    "mla_use_nope": True,
    "mlp_layer_types": ["dense" if i < 3 else "sparse" for i in range(_NUM_LAYERS)],
    "model_type": "glm5_next_text",
    "moe_intermediate_size": 2048,
    "moe_router_dtype": "float32",
    "n_group": 1,
    "n_routed_experts": 288,
    "n_shared_experts": 1,
    "norm_topk_prob": True,
    "num_attention_heads": 64,
    "num_experts_per_tok": 8,
    "num_hidden_layers": _NUM_LAYERS,
    "num_key_value_heads": 64,
    "num_nextn_predict_layers": 1,
    "output_router_logits": False,
    "pad_token_id": 154820,
    "q_lora_rank": 1536,
    "qk_head_dim": 256,
    "qk_nope_head_dim": 256,
    "qk_rope_head_dim": 0,
    "rms_norm_eps": 1e-05,
    "routed_scaling_factor": 2.5,
    "router_aux_loss_coef": 0.001,
    "scoring_func": "sigmoid",
    "swiglu_limit": 10.0,
    "tie_word_embeddings": False,
    "topk_group": 1,
    "topk_method": "noaux_tc",
    "use_cache": True,
    "v_head_dim": 256,
    "vocab_size": 154880,
}

# config.json of MODEL_ID at REVISION, verbatim, except that the 1,509-entry
# ``modules_to_not_convert`` list of the quantization_config is left out.
PINNED_CONFIG = {
    "architectures": [ARCHITECTURE],
    "text_config": PINNED_TEXT_CONFIG,
    "vision_config": {
        "attention_bias": True,
        "attention_dropout": 0.0,
        "depth": 24,
        "hidden_act": "silu",
        "hidden_size": 1024,
        "image_size": 448,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 4096,
        "model_type": "glm5_next_vision",
        "num_heads": 16,
        "out_hidden_size": 4096,
        "patch_size": 14,
        "projection_intermediate_size": 10240,
        "rms_norm_eps": 1e-05,
        "spatial_merge_size": 2,
        "swiglu_limit": 10.0,
        "temporal_patch_size": 2,
    },
    "image_token_id": 154854,
    "video_token_id": 154855,
    "image_start_token_id": 154830,
    "image_end_token_id": 154831,
    "video_start_token_id": 154832,
    "video_end_token_id": 154833,
    "tie_word_embeddings": False,
    "model_type": "glm5_next",
    "transformers_version": "5.16.0",
    "quantization_config": {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
    },
}

# The tiny checkpoint. At TP 2: 2 KDA heads and 2 MLA heads on each rank, and
# 2 expert groups of 3 experts with the full expert intermediate width. At
# TP 4: 1 KDA head and 1 MLA head on each rank, and 2 expert groups of 3
# experts whose two ranks split the expert intermediate width. Layers 0, 1 and
# 3 are KDA layers, layer 2 is the MLA layer; layer 0 has the dense MLP. The
# FP8 weights have dimensions that are multiples of the 128 x 128 scale block,
# and at TP 4 the dense MLP shards (64 rows) start inside a block, as the
# dense MLP shards of the real model (192 rows) do at TP 64. index_topk is the
# model length of the tests, so the HF indexer selects each causal key.
_TINY_LAYER_TYPES = [LINEAR, LINEAR, SPARSE, LINEAR]
TINY_TEXT_OVERRIDES = {
    "vocab_size": 512,
    "hidden_size": 256,
    "intermediate_size": 256,
    "moe_intermediate_size": 128,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "q_lora_rank": 128,
    "kv_lora_rank": 128,
    "qk_nope_head_dim": 64,
    "qk_head_dim": 64,
    "v_head_dim": 64,
    "n_routed_experts": 6,
    "num_experts_per_tok": 2,
    "first_k_dense_replace": 1,
    "layer_types": _TINY_LAYER_TYPES,
    "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
    "indexer_types": ["full"] * 4,
    "linear_attn_config": {
        "num_heads": 4,
        "gate_lower_bound": -5.0,
        "head_dim": 32,
        "short_conv_kernel_size": 4,
        "kda_layers": [0, 1, 3],
        "full_attn_layers": [2],
    },
    "index_topk": 256,
    "index_n_heads": 4,
    "index_head_dim": 32,
    "max_position_embeddings": 4096,
    "pad_token_id": 0,
    "eos_token_id": [1],
}
TINY_TP = 2
# The model length of the tiny tests (the tiny index_topk).
TINY_MAX_MODEL_LEN = 256

FP8_BLOCK = 128
FP8_MAX = 448.0
SCALE_SUFFIX = "_scale_inv"

# Checkpoint tensors (after the layer prefix) in FP8 with a block scale, and
# in FP32, as in the real checkpoint.
_FP8_MLA = re.compile(
    r"^self_attn\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|o_proj)\.weight$"
)
_FP8_MLP = re.compile(
    r"^mlp\.((shared_experts|experts\.\d+)\.)?(gate|up|down)_proj\.weight$"
)
_FP32 = re.compile(
    r"^(hc_(attn|ffn)_(base|scale)|self_attn\.(A_log|dt_bias)"
    r"|mlp\.gate\.e_score_correction_bias)$"
)
# Tensors of the vision tower and of the MTP layer, which the text model must
# not read. The MTP layer has the index num_hidden_layers.
_SKIPPED_TENSORS = (
    "model.visual.patch_embed.proj.weight",
    "layers.{mtp}.eh_proj.weight",
)

# HF keeps these modules in FP32 (``_keep_in_fp32_modules_strict``).
_HF_FP32 = re.compile(r"(e_score_correction_bias|conv1d|dt_bias|A_log)")


# =============================================================================
# Configs and checkpoints
# =============================================================================


def resolve_checkpoint() -> str:
    """Return the checkpoint directory of the integration test.

    ``GLM5_NEXT_CHECKPOINT_PATH`` points at a local directory with the pinned
    revision. Without it, download the JSON, tokenizer and safetensors files
    of the pinned revision from the HuggingFace Hub (about 330 GB).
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
        revision=REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.jinja"],
    )


def pinned_config(**text_overrides) -> dict:
    """Return a copy of the pinned config with ``text_overrides`` in ``text_config``."""
    config = copy.deepcopy(PINNED_CONFIG)
    config["text_config"].update(copy.deepcopy(text_overrides))
    return config


def write_config(directory: str, text_overrides: dict | None = None) -> str:
    """Write a ``config.json`` in the layout of the pinned one into ``directory``."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(pinned_config(**(text_overrides or {})), f, indent=2)
    return directory


def hf_text_config(text_overrides: dict | None = None):
    """Return the transformers ``Glm5NextTextConfig`` of the pinned text model."""
    from transformers.models.glm5_next.configuration_glm5_next import (
        Glm5NextTextConfig,
    )

    values = copy.deepcopy(PINNED_TEXT_CONFIG)
    values.update(copy.deepcopy(text_overrides or {}))
    values.pop("model_type")
    return Glm5NextTextConfig(**values)


def quantize_fp8_block(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the E4M3 weight and the FP32 inverse scale of each 128 x 128 block.

    Example:
        >>> q, s = quantize_fp8_block(torch.randn(256, 128))
        >>> q.dtype, s.shape
        (torch.float8_e4m3fn, torch.Size([2, 1]))
    """
    rows, cols = w.shape
    nr, nc = math.ceil(rows / FP8_BLOCK), math.ceil(cols / FP8_BLOCK)
    padded = torch.zeros(nr * FP8_BLOCK, nc * FP8_BLOCK)
    padded[:rows, :cols] = w.float()
    blocks = padded.view(nr, FP8_BLOCK, nc, FP8_BLOCK)
    scale = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12) / FP8_MAX
    q = (blocks / scale[:, None, :, None]).view_as(padded)[:rows, :cols]
    return q.to(torch.float8_e4m3fn).contiguous(), scale.float().contiguous()


def dequantize_fp8_block(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Return the FP32 weight of an E4M3 weight with 128 x 128 block scales."""
    rows, cols = q.shape
    full = scale.float().repeat_interleave(FP8_BLOCK, 0)[:rows]
    full = full.repeat_interleave(FP8_BLOCK, 1)[:, :cols]
    return q.float() * full


def _randomize(name: str, t: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Values of order one, so that each path of the model changes the logits."""

    def randn():
        return torch.randn(t.shape, generator=gen)

    if name.endswith("norm.weight") or name.endswith("layernorm.weight"):
        return 1.0 + 0.1 * randn()
    if name.endswith("k_norm.bias"):
        return 0.1 * randn()
    if name.endswith("_hc.base"):
        return 0.5 * randn()
    if name.endswith("_hc.scale"):
        return 1.0 + 0.1 * randn()
    if name.endswith("A_log") or name.endswith("dt_bias"):
        return 0.5 * randn()
    if name.endswith("e_score_correction_bias"):
        return 0.1 * randn()
    if name.endswith("conv1d.weight"):
        return 0.5 * randn()
    if name.endswith("mlp.gate.weight"):
        # Large router logits keep the top-k choice clear of near ties, so
        # that BF16 rounding does not change an expert.
        return 0.5 * randn()
    if name == "embed_tokens.weight":
        return randn()
    if t.dim() >= 2:
        return randn() * t.shape[-1] ** -0.5
    return 0.1 * randn()


def _store(tensors: dict, key: str, value: torch.Tensor, rest: str) -> None:
    """Write one checkpoint tensor in the dtype of the real checkpoint.

    ``rest`` is the key after the layer prefix.
    """
    if _FP8_MLA.match(rest) or _FP8_MLP.match(rest):
        q, scale = quantize_fp8_block(value)
        tensors[key], tensors[key + SCALE_SUFFIX] = q, scale
    elif _FP32.match(rest):
        tensors[key] = value.float().contiguous()
    else:
        tensors[key] = value.to(torch.bfloat16).contiguous()


def make_tiny_checkpoint(directory: str, seed: int = 0, **text_overrides) -> str:
    """Save a random-weight tiny checkpoint in the layout of the real one.

    The HF ``Glm5NextTextModel`` of the tiny config gives the tensor names and
    shapes. Its tensors are renamed to the checkpoint names, which are the
    inverse of the transformers ``glm5_next`` conversion mapping: the forget
    gate tensors and the q, k and v convolutions of the KDA layers, the
    hyper-connection tensors, and one tensor per expert.
    """
    from safetensors.torch import save_file
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextModel

    overrides = {**copy.deepcopy(TINY_TEXT_OVERRIDES), **text_overrides}
    cfg = hf_text_config(overrides)
    with torch.device("meta"):
        model = Glm5NextTextModel(cfg)
    gen = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    for name, meta_tensor in model.state_dict().items():
        value = _randomize(name, torch.empty(meta_tensor.shape), gen)
        m = re.match(r"^layers\.(\d+)\.(.*)$", name)
        if m is None:
            _store(tensors, TEXT_PREFIX + name, value, name)
            continue
        base = f"{TEXT_PREFIX}layers.{m.group(1)}."
        rest = m.group(2)
        rest = re.sub(r"^(attn|ffn)_hc\.(fn|base|scale)$", r"hc_\1_\2", rest)
        rest = re.sub(r"^self_attn\.forget_gate\.", "self_attn.", rest)
        is_mla = cfg.layer_types[int(m.group(1))] == SPARSE
        if rest == "self_attn.conv1d.weight":
            for part, t in zip("qkv", value.chunk(3, dim=0), strict=True):
                _store(tensors, f"{base}self_attn.{part}_conv1d.weight", t, rest)
        elif rest == "mlp.experts.gate_up_proj":
            inter = value.shape[1] // 2
            for e in range(value.shape[0]):
                ex = f"mlp.experts.{e}."
                _store(
                    tensors,
                    base + ex + "gate_proj.weight",
                    value[e, :inter],
                    ex + "gate_proj.weight",
                )
                _store(
                    tensors,
                    base + ex + "up_proj.weight",
                    value[e, inter:],
                    ex + "up_proj.weight",
                )
        elif rest == "mlp.experts.down_proj":
            for e in range(value.shape[0]):
                key = f"mlp.experts.{e}.down_proj.weight"
                _store(tensors, base + key, value[e], key)
        elif _FP8_MLA.match(rest) and not is_mla:
            # The KDA o_proj is BF16 in the real checkpoint.
            tensors[base + rest] = value.to(torch.bfloat16).contiguous()
        else:
            _store(tensors, base + rest, value, rest)
    head = _randomize(
        "lm_head.weight", torch.empty(cfg.vocab_size, cfg.hidden_size), gen
    )
    tensors["lm_head.weight"] = head.to(torch.bfloat16).contiguous()
    for key in _SKIPPED_TENSORS:
        key = key.format(mtp=cfg.num_hidden_layers)
        key = key if key.startswith("model.") else TEXT_PREFIX + key
        tensors[key] = torch.zeros(8, 8, dtype=torch.bfloat16)

    os.makedirs(directory, exist_ok=True)
    save_file(tensors, os.path.join(directory, "model.safetensors"))
    index = {"metadata": {}, "weight_map": dict.fromkeys(tensors, "model.safetensors")}
    with open(os.path.join(directory, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f)
    write_config(directory, overrides)
    return directory


# =============================================================================
# HF reference
# =============================================================================


class Glm5NextTextReference(nn.Module):
    """The HF text model and the LM head, with the outputs that the golden helpers read.

    ``generate_reference_logits`` and ``generate_teacher_forced_logits`` of
    ``vllm_neuron.accuracy`` call the model with ``input_ids``,
    ``past_key_values`` and ``use_cache`` and read ``logits`` and
    ``past_key_values``. The text model makes its own position ids from the
    cache length, so ``cache_position`` is not passed on.
    """

    def __init__(self, model: nn.Module, lm_head: nn.Linear):
        super().__init__()
        self.model = model
        self.lm_head = lm_head
        self.config = model.config

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        use_cache: bool = True,
        **kwargs,
    ):
        out = self.model(
            input_ids=input_ids, past_key_values=past_key_values, use_cache=use_cache
        )
        return SimpleNamespace(
            logits=self.lm_head(out.last_hidden_state),
            past_key_values=out.past_key_values,
        )


def _hf_name(key: str) -> str:
    """Return the HF text-model name of a checkpoint key (without the prefix)."""
    name = key[len(TEXT_PREFIX) :]
    name = re.sub(r"\.hc_(attn|ffn)_(fn|base|scale)$", r".\1_hc.\2", name)
    return re.sub(
        r"\.self_attn\.(f_a_proj|f_b_proj|dt_bias|A_log)",
        r".self_attn.forget_gate.\1",
        name,
    )


def load_text_reference(model_checkpoint: str, dtype: torch.dtype, config=None):
    """Load the text model of a GLM-5.3-Flash checkpoint with the HF modules.

    The function fills a meta-device ``Glm5NextTextModel`` and an ``lm_head``
    with the checkpoint tensors: the FP8 weights dequantized with their block
    scales, the q, k and v convolutions concatenated, and the experts of each
    layer stacked, as the transformers ``glm5_next`` conversion mapping
    does. The modules of ``_keep_in_fp32_modules_strict`` stay in FP32, and
    the other tensors are cast to ``dtype``, as ``from_pretrained`` does. The
    vision tower and the MTP layer are not read. Attention is eager.

    This is the ``model_loader`` of ``get_cached_reference_goldens``.

    Args:
        model_checkpoint: Directory with ``config.json``,
            ``model.safetensors.index.json`` and the safetensors files.
        dtype: Dtype of the model.
        config: Accepted for the ``model_loader`` signature. The function reads
            the config at ``model_checkpoint``.

    Returns:
        A ``Glm5NextTextReference`` in eval mode on the CPU.
    """
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextModel

    cfg = copy.deepcopy(AutoConfig.from_pretrained(model_checkpoint).get_text_config())
    if getattr(cfg, "quantization_config", None) is not None:
        del cfg.quantization_config
    cfg._attn_implementation = "eager"
    num_layers = cfg.num_hidden_layers

    with open(os.path.join(model_checkpoint, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    handles = {}

    def read(key: str) -> torch.Tensor:
        fname = weight_map[key]
        if fname not in handles:
            handles[fname] = safe_open(
                os.path.join(model_checkpoint, fname), framework="pt"
            )
        return handles[fname].get_tensor(key)

    def cast(name: str, t: torch.Tensor) -> torch.Tensor:
        return t.float() if _HF_FP32.search(name) else t.to(dtype)

    # Read one decoder layer at a time and merge its experts at once, so that
    # the host holds the separate expert tensors of one layer only.
    groups = defaultdict(list)
    for key in weight_map:
        if key.endswith(SCALE_SUFFIX):
            continue
        if key == "lm_head.weight":
            groups[-1].append(key)
            continue
        if not key.startswith(TEXT_PREFIX):
            continue  # The vision tower.
        m = re.match(rf"^{re.escape(TEXT_PREFIX)}layers\.(\d+)\.", key)
        layer = int(m.group(1)) if m else -1
        if layer >= num_layers:
            continue  # The MTP layer.
        groups[layer].append(key)

    state = {}
    for layer in sorted(groups):
        experts = defaultdict(dict)
        convs = {}
        for key in sorted(groups[layer]):
            t = read(key)
            if key + SCALE_SUFFIX in weight_map:
                t = dequantize_fp8_block(t, read(key + SCALE_SUFFIX))
            if key == "lm_head.weight":
                state["lm_head.weight"] = t.to(dtype)
                continue
            name = _hf_name(key)
            e = re.match(
                r"^(layers\.\d+\.mlp\.experts)\.(\d+)\.(\w+)_proj\.weight$", name
            )
            c = re.match(r"^(layers\.\d+\.self_attn)\.([qkv])_conv1d\.weight$", name)
            if e:
                experts[e.group(1)][(int(e.group(2)), e.group(3))] = t.float()
            elif c:
                convs.setdefault(c.group(1), {})[c.group(2)] = t
            else:
                state[f"model.{name}"] = cast(name, t)
        for base, parts in convs.items():
            name = f"{base}.conv1d.weight"
            state[f"model.{name}"] = cast(name, torch.cat([parts[p] for p in "qkv"]))
        for base, tensors in experts.items():
            n = max(e for e, _ in tensors) + 1
            gate_up = torch.stack(
                [
                    torch.cat([tensors[(e, "gate")], tensors[(e, "up")]])
                    for e in range(n)
                ]
            )
            state[f"model.{base}.gate_up_proj"] = cast(base, gate_up)
            down = torch.stack([tensors[(e, "down")] for e in range(n)])
            state[f"model.{base}.down_proj"] = cast(base, down)
            del gate_up, down
        del experts

    with torch.device("meta"):
        model = Glm5NextTextReference(
            Glm5NextTextModel(cfg),
            nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False),
        )
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(
            f"The reference state does not match the HF model: missing "
            f"{missing[:3]}, unexpected {unexpected[:3]}."
        )
    meta = [
        n for n, t in (*model.named_parameters(), *model.named_buffers()) if t.is_meta
    ]
    if meta:
        raise RuntimeError(f"Reference tensors are not loaded, for example {meta[:3]}.")
    return model.eval()
