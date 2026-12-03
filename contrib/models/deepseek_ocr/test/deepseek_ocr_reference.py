# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the DeepSeek-OCR tests.

- The pinned checkpoint, its ``config.json`` and its local resolution.
- An independent PyTorch reference of the text decoder, with the
  ``model_loader`` signature of ``get_cached_reference_goldens``.
- A tiny random checkpoint with the DeepSeek-OCR key layout, for CPU tests.
- The per-layer attention metadata that the model runner gives the model.

The reference
-------------
The HF modeling code of the checkpoint is remote code (``model_type``
``deepseek_vl_v2``, which transformers does not ship). Its ``auto_map`` has
no ``AutoModelForCausalLM`` entry, so the default reference loader of
``vllm_neuron.accuracy`` cannot build it, and the transformers
``DeepseekV2ForCausalLM`` implements only the multi-head latent attention
variant. ``DeepseekOCRTextReference`` is a plain PyTorch transcription of the
upstream ``modeling_deepseekv2.py`` forward without MLA (``use_mla`` false).
It reads the checkpoint directly and does not import the model of ``src/``:

- The attention is the upstream eager attention: rotate_half RoPE, a float32
  softmax.
- The RMSNorm computes the variance in float32.
- The gate computes float32 logits, a softmax over all experts, a greedy
  top-k, no normalization and a scale of ``routed_scaling_factor``.
- The MoE weights the expert outputs in float32, then casts back, as the
  upstream ``moe_infer`` does.
"""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_ID = "deepseek-ai/DeepSeek-OCR"
# The HF revision that the tests and the README pin.
REVISION = "9f30c71f441d010e5429c532364a86705536c53a"
# A local snapshot of REVISION. When it is unset, the integration test
# downloads REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "DEEPSEEK_OCR_CHECKPOINT_DIR"

ARCHITECTURE = "DeepseekOCRForCausalLM"
HF_TEXT_PREFIX = "model"
HF_LM_HEAD_KEY = "lm_head.weight"
# Namespaces the golden cache: these goldens come from this reference, not
# from an HF model class.
GOLDEN_VARIANT = "independent_torch_deepseek_v2_text"

# The text decoder of ``config.json`` of the pinned revision
# (``language_config``). A revision does not change, so the CPU tests read
# this copy and need no download.
PINNED_LANGUAGE_CONFIG = {
    "architectures": ["DeepseekV2ForCausalLM"],
    "auto_map": {
        "AutoConfig": "configuration_deepseekv2.DeepseekV2Config",
        "AutoModel": "modeling_deepseek.DeepseekV2Model",
        "AutoModelForCausalLM": "modeling_deepseek.DeepseekV2ForCausalLM",
    },
    "bos_token_id": 0,
    "eos_token_id": 1,
    "first_k_dense_replace": 1,
    "hidden_size": 1280,
    "intermediate_size": 6848,
    "kv_lora_rank": None,
    "lm_head": True,
    "max_position_embeddings": 8192,
    "moe_intermediate_size": 896,
    "n_group": 1,
    "n_routed_experts": 64,
    "n_shared_experts": 2,
    "num_attention_heads": 10,
    "num_experts_per_tok": 6,
    "num_hidden_layers": 12,
    "num_key_value_heads": 10,
    "q_lora_rank": None,
    "qk_nope_head_dim": 0,
    "qk_rope_head_dim": 0,
    "rm_head": False,
    "topk_group": 1,
    "topk_method": "greedy",
    "torch_dtype": "bfloat16",
    "use_mla": False,
    "v_head_dim": 0,
    "vocab_size": 129280,
}

# ``config.json`` of the pinned revision. The file also repeats the language
# fields at the top level.
PINNED_CONFIG = {
    "_name_or_path": "deepseek-ai/DeepSeek-OCR",
    "candidate_resolutions": [[1024, 1024]],
    "global_view_pos": "head",
    "architectures": ["DeepseekOCRForCausalLM"],
    "auto_map": {
        "AutoConfig": "modeling_deepseekocr.DeepseekOCRConfig",
        "AutoModel": "modeling_deepseekocr.DeepseekOCRForCausalLM",
    },
    "language_config": PINNED_LANGUAGE_CONFIG,
    "model_type": "deepseek_vl_v2",
    "projector_config": {
        "input_dim": 2048,
        "model_type": "mlp_projector",
        "n_embed": 1280,
        "projector_type": "linear",
    },
    "tile_tag": "2D",
    "torch_dtype": "bfloat16",
    "transformers_version": "4.46.3",
    "vision_config": {
        "image_size": 1024,
        "mlp_ratio": 3.7362,
        "model_name": "deeplip_b_l",
        "model_type": "vision",
        "width": {
            "clip-l-14-224": {
                "heads": 16,
                "image_size": 224,
                "layers": 24,
                "patch_size": 14,
                "width": 1024,
            },
            "sam_vit_b": {
                "downsample_channels": [512, 1024],
                "global_attn_indexes": [2, 5, 8, 11],
                "heads": 12,
                "layers": 12,
                "width": 768,
            },
        },
    },
    **{
        k: v
        for k, v in PINNED_LANGUAGE_CONFIG.items()
        if k not in ("architectures", "auto_map", "torch_dtype")
    },
}


def pinned_config_dict() -> dict:
    """Return a copy of ``config.json`` of the pinned revision."""
    return copy.deepcopy(PINNED_CONFIG)


def vllm_hf_config(config_dict: dict):
    """Return vLLM's ``DeepseekVLV2Config`` of a ``config.json`` dict.

    This is the config class that vLLM builds for ``model_type``
    ``deepseek_vl_v2`` and gives the model runner.
    """
    from vllm.transformers_utils.configs.deepseek_vl2 import DeepseekVLV2Config

    kwargs = {
        k: v
        for k, v in copy.deepcopy(config_dict).items()
        if k not in ("model_type", "transformers_version", "auto_map")
    }
    return DeepseekVLV2Config(**kwargs)


def local_checkpoint_dir() -> str | None:
    """Return the local snapshot of ``CHECKPOINT_ENV``, or None when it is unset."""
    path = os.environ.get(CHECKPOINT_ENV)
    if not path:
        return None
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise FileNotFoundError(
            f"{CHECKPOINT_ENV}={path} has no config.json. Set it to a local "
            f"snapshot of {MODEL_ID} at revision {REVISION}."
        )
    return path


# The tokenizer files of the checkpoint (a LlamaTokenizerFast).
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
# The key prefixes of the vision tower, the projector and the image separator
# tensors. The text model does not load them.
VISION_PREFIXES = (
    "model.sam_model.",
    "model.vision_model.",
    "model.projector.",
    "model.image_newline",
    "model.view_seperator",
)


def checkpoint_file(name: str) -> str:
    """Return the local path of one small checkpoint file, such as config.json."""
    local = local_checkpoint_dir()
    if local is not None:
        return os.path.join(local, name)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(MODEL_ID, name, revision=REVISION)


def read_pinned_weight_map() -> dict[str, str]:
    """Return the safetensors index weight map of the pinned checkpoint."""
    with open(checkpoint_file("model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


def copy_tokenizer(path: str) -> None:
    """Copy the tokenizer files of the pinned checkpoint into ``path``."""
    for name in TOKENIZER_FILES:
        shutil.copy(checkpoint_file(name), os.path.join(path, name))


def resolve_checkpoint_dir() -> str:
    """Return a local directory with the files of the pinned revision.

    The vLLM Neuron weight loader reads the safetensors file of a Hub id from
    the Hub's default branch, so the tests serve a local snapshot of the
    pinned revision instead of the Hub id.
    """
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=REVISION)


# =============================================================================
# Checkpoint access
# =============================================================================


def read_config(checkpoint_dir: str) -> dict:
    """Return the raw ``config.json`` of a checkpoint as a dict."""
    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        return json.load(f)


def text_config_dict(checkpoint_dir: str) -> dict:
    """Return the ``language_config`` with the upstream DeepseekV2 defaults."""
    raw = read_config(checkpoint_dir)
    cfg = dict(raw.get("language_config") or raw)
    # Defaults of the upstream DeepseekV2Config for the fields the
    # checkpoint leaves out.
    cfg.setdefault("rms_norm_eps", 1e-6)
    cfg.setdefault("rope_theta", 10000.0)
    cfg.setdefault("routed_scaling_factor", 1.0)
    cfg.setdefault("norm_topk_prob", False)
    cfg.setdefault("scoring_func", "softmax")
    cfg.setdefault("moe_layer_freq", 1)
    cfg.setdefault("tie_word_embeddings", False)
    return cfg


def weight_map(checkpoint_dir: str) -> dict[str, str]:
    """Return the key-to-file map of the checkpoint."""
    from safetensors import safe_open

    index = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            return json.load(f)["weight_map"]
    single = os.path.join(checkpoint_dir, "model.safetensors")
    with safe_open(single, framework="pt", device="cpu") as f:
        return {k: "model.safetensors" for k in f.keys()}


def read_tensors(
    checkpoint_dir: str, keys: list[str] | None = None, dtype: torch.dtype | None = None
) -> dict[str, torch.Tensor]:
    """Read the named tensors (all tensors when ``keys`` is None)."""
    from safetensors import safe_open

    wmap = weight_map(checkpoint_dir)
    if keys is None:
        keys = sorted(wmap)
    by_file: dict[str, list[str]] = {}
    for key in keys:
        by_file.setdefault(wmap[key], []).append(key)
    out = {}
    for fname, names in by_file.items():
        with safe_open(
            os.path.join(checkpoint_dir, fname), framework="pt", device="cpu"
        ) as f:
            for name in names:
                t = f.get_tensor(name)
                out[name] = t.to(dtype) if dtype is not None else t
    return out


# =============================================================================
# Text decoder reference (upstream DeepseekV2, no MLA)
# =============================================================================


class RefRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class RefMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class RefMoEGate(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.top_k = cfg["num_experts_per_tok"]
        self.n_routed_experts = cfg["n_routed_experts"]
        self.routed_scaling_factor = cfg["routed_scaling_factor"]
        self.norm_topk_prob = cfg["norm_topk_prob"]
        if (
            cfg["scoring_func"] != "softmax"
            or cfg.get("topk_method", "greedy") != "greedy"
        ):
            raise ValueError(
                "The reference gate implements the softmax score and the greedy "
                "top-k method only."
            )
        self.weight = nn.Parameter(
            torch.empty(self.n_routed_experts, cfg["hidden_size"])
        )

    def forward(self, hidden_states):
        h = hidden_states.shape[-1]
        hidden_states = hidden_states.view(-1, h)
        logits = F.linear(
            hidden_states.type(torch.float32), self.weight.type(torch.float32), None
        )
        scores = logits.softmax(dim=-1, dtype=torch.float32)
        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator * self.routed_scaling_factor
        else:
            topk_weight = topk_weight * self.routed_scaling_factor
        return topk_idx, topk_weight


class RefMoE(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        h = cfg["hidden_size"]
        self.experts = nn.ModuleList(
            [
                RefMLP(h, cfg["moe_intermediate_size"])
                for _ in range(cfg["n_routed_experts"])
            ]
        )
        self.gate = RefMoEGate(cfg)
        self.shared_experts = None
        if cfg.get("n_shared_experts"):
            self.shared_experts = RefMLP(
                h, cfg["moe_intermediate_size"] * cfg["n_shared_experts"]
            )

    def forward(self, hidden_states):
        identity = hidden_states
        orig_shape = hidden_states.shape
        topk_idx, topk_weight = self.gate(hidden_states)
        x = hidden_states.view(-1, hidden_states.shape[-1])
        out = torch.zeros(
            x.shape[0], topk_idx.shape[1], x.shape[1], dtype=x.dtype, device=x.device
        )
        for e, expert in enumerate(self.experts):
            token_idx, slot_idx = torch.nonzero(topk_idx == e, as_tuple=True)
            if token_idx.numel() == 0:
                continue
            out[token_idx, slot_idx] = expert(x[token_idx])
        # The upstream moe_infer: weight in the gate dtype, then cast back.
        y = (
            out.type(topk_weight.dtype)
            .mul_(topk_weight.unsqueeze(dim=-1))
            .sum(dim=1)
            .type(x.dtype)
        ).view(*orig_shape)
        if self.shared_experts is not None:
            y = y + self.shared_experts(identity)
        return y


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class RefAttention(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.hidden_size = cfg["hidden_size"]
        self.num_heads = cfg["num_attention_heads"]
        self.num_kv_heads = cfg["num_key_value_heads"]
        self.head_dim = self.hidden_size // self.num_heads
        self.rope_theta = cfg["rope_theta"]
        bias = bool(cfg.get("attention_bias", False))
        self.q_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=bias
        )
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=bias
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=bias
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=bias
        )

    def _cos_sin(self, positions, dtype):
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.int64).float()
                / self.head_dim
            )
        )
        freqs = positions.float()[:, None] * inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def forward(self, hidden_states, positions, past_kv):
        bsz, q_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(
            bsz, q_len, self.num_kv_heads, self.head_dim
        )
        v = self.v_proj(hidden_states).view(
            bsz, q_len, self.num_kv_heads, self.head_dim
        )
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))

        cos, sin = self._cos_sin(positions, q.dtype)
        cos, sin = cos[None, None], sin[None, None]
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_kv = (k, v)

        groups = self.num_heads // self.num_kv_heads
        k_rep = k.repeat_interleave(groups, dim=1)
        v_rep = v.repeat_interleave(groups, dim=1)
        kv_len = k.shape[2]

        scores = torch.matmul(q, k_rep.transpose(2, 3)) / math.sqrt(self.head_dim)
        # The causal mask in absolute positions: query i sees key j when
        # j <= pos_i.
        key_pos = torch.arange(kv_len, device=q.device)
        allowed = key_pos[None, :] <= positions[:, None]
        mask = torch.zeros(q_len, kv_len, dtype=scores.dtype, device=q.device)
        mask = mask.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        scores = scores + mask[None, None]
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(probs, v_rep)
        out = out.transpose(1, 2).reshape(bsz, q_len, -1)
        return self.o_proj(out), new_kv


class RefDecoderLayer(nn.Module):
    def __init__(self, cfg: dict, layer_idx: int):
        super().__init__()
        self.self_attn = RefAttention(cfg)
        is_moe = (
            cfg.get("n_routed_experts") is not None
            and layer_idx >= cfg["first_k_dense_replace"]
            and layer_idx % cfg["moe_layer_freq"] == 0
        )
        self.mlp = (
            RefMoE(cfg)
            if is_moe
            else RefMLP(cfg["hidden_size"], cfg["intermediate_size"])
        )
        self.input_layernorm = RefRMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.post_attention_layernorm = RefRMSNorm(
            cfg["hidden_size"], cfg["rms_norm_eps"]
        )

    def forward(self, hidden_states, positions, past_kv):
        residual = hidden_states
        hidden_states, new_kv = self.self_attn(
            self.input_layernorm(hidden_states), positions, past_kv
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        return residual + hidden_states, new_kv


class _RefModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.layers = nn.ModuleList(
            [RefDecoderLayer(cfg, i) for i in range(cfg["num_hidden_layers"])]
        )
        self.norm = RefRMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])


class DeepseekOCRTextReference(nn.Module):
    """The upstream DeepseekV2 text decoder with an HF-style causal-LM call.

    ``forward`` takes the arguments that ``vllm_neuron.accuracy`` passes when it
    computes the goldens and returns ``logits`` and ``past_key_values``.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.config = SimpleNamespace(num_hidden_layers=cfg["num_hidden_layers"])
        self.model = _RefModel(cfg)
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)

    @torch.inference_mode()
    def forward(
        self,
        input_ids=None,
        past_key_values=None,
        cache_position=None,
        return_dict=True,
        use_cache=True,
        inputs_embeds=None,
        **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.model.embed_tokens(input_ids)
        q_len = inputs_embeds.shape[1]
        if past_key_values is not None and len(past_key_values) == 0:
            past_key_values = None
        if cache_position is None:
            past = 0 if past_key_values is None else past_key_values[0][0].shape[2]
            cache_position = torch.arange(past, past + q_len)
        positions = cache_position.to(torch.long)
        hidden_states = inputs_embeds
        new_cache = []
        for i, layer in enumerate(self.model.layers):
            past_kv = None if past_key_values is None else past_key_values[i]
            hidden_states, kv = layer(hidden_states, positions, past_kv)
            new_cache.append(kv)
        hidden_states = self.model.norm(hidden_states)
        logits = self.lm_head(hidden_states).float()
        return SimpleNamespace(logits=logits, past_key_values=new_cache)


def load_text_reference(
    checkpoint_dir: str, dtype: torch.dtype, config=None
) -> DeepseekOCRTextReference:
    """Build the text reference in ``dtype`` from the checkpoint.

    The signature is the ``model_loader`` argument of
    ``get_cached_reference_goldens``. ``config`` is not used, because the
    reference reads the raw ``config.json``.

    Example::

        >>> ref = load_text_reference("/path/to/DeepSeek-OCR", torch.float32)
    """
    cfg = text_config_dict(checkpoint_dir)
    with torch.device("meta"):
        model = DeepseekOCRTextReference(cfg)
    wanted = {name for name, _ in model.named_parameters()}
    available = set(weight_map(checkpoint_dir))
    state = read_tensors(checkpoint_dir, sorted(wanted & available), dtype)
    missing = wanted - set(state)
    if missing:
        raise KeyError(
            f"The checkpoint has no tensor for {len(missing)} reference "
            f"parameters, for example {sorted(missing)[:4]}."
        )
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()


# =============================================================================
# Tiny random checkpoint
# =============================================================================

# The attention geometry of DeepSeek-OCR (10 Q heads, 10 KV heads, head_dim
# 128, so hidden 1280), so TP 2 gives each rank 5 Q heads and 5 KV heads, as on
# the device. 3 layers (one dense, two MoE), 8 routed experts with top-3, 2
# shared experts and a 1024-token vocabulary.
TINY_LANGUAGE_CONFIG = dict(
    PINNED_LANGUAGE_CONFIG,
    intermediate_size=512,
    moe_intermediate_size=128,
    n_routed_experts=8,
    num_experts_per_tok=3,
    num_hidden_layers=3,
    max_position_embeddings=2048,
    vocab_size=1024,
)

# A few tensors of the vision tower and the projector. The text model must
# skip them.
TINY_VISION_KEYS = {
    "model.sam_model.patch_embed.proj.weight": (8, 3, 4, 4),
    "model.vision_model.embeddings.class_embedding": (8,),
    "model.projector.layers.weight": (16, 8),
    "model.image_newline": (16,),
    "model.view_seperator": (16,),
}


def tiny_config_dict(**language_overrides) -> dict:
    """Return the ``config.json`` dict of the tiny checkpoint."""
    language = dict(copy.deepcopy(TINY_LANGUAGE_CONFIG), **language_overrides)
    config = pinned_config_dict()
    config["language_config"] = language
    for key in list(config):
        if key in language and key not in ("architectures", "auto_map"):
            config[key] = copy.deepcopy(language[key])
    return config


def text_tensor_shapes(cfg: dict) -> dict[str, tuple[int, ...]]:
    """Return the checkpoint key -> shape of every text tensor of ``cfg``."""
    h = cfg["hidden_size"]
    heads, kv_heads = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    head_dim = h // heads
    shapes = {
        f"{HF_TEXT_PREFIX}.embed_tokens.weight": (cfg["vocab_size"], h),
        f"{HF_TEXT_PREFIX}.norm.weight": (h,),
        HF_LM_HEAD_KEY: (cfg["vocab_size"], h),
    }
    for layer in range(cfg["num_hidden_layers"]):
        p = f"{HF_TEXT_PREFIX}.layers.{layer}"
        shapes[f"{p}.input_layernorm.weight"] = (h,)
        shapes[f"{p}.post_attention_layernorm.weight"] = (h,)
        shapes[f"{p}.self_attn.q_proj.weight"] = (heads * head_dim, h)
        shapes[f"{p}.self_attn.k_proj.weight"] = (kv_heads * head_dim, h)
        shapes[f"{p}.self_attn.v_proj.weight"] = (kv_heads * head_dim, h)
        shapes[f"{p}.self_attn.o_proj.weight"] = (h, heads * head_dim)
        if layer >= cfg["first_k_dense_replace"]:
            i = cfg["moe_intermediate_size"]
            shapes[f"{p}.mlp.gate.weight"] = (cfg["n_routed_experts"], h)
            for e in range(cfg["n_routed_experts"]):
                shapes[f"{p}.mlp.experts.{e}.gate_proj.weight"] = (i, h)
                shapes[f"{p}.mlp.experts.{e}.up_proj.weight"] = (i, h)
                shapes[f"{p}.mlp.experts.{e}.down_proj.weight"] = (h, i)
            si = i * cfg["n_shared_experts"]
            shapes[f"{p}.mlp.shared_experts.gate_proj.weight"] = (si, h)
            shapes[f"{p}.mlp.shared_experts.up_proj.weight"] = (si, h)
            shapes[f"{p}.mlp.shared_experts.down_proj.weight"] = (h, si)
        else:
            i = cfg["intermediate_size"]
            shapes[f"{p}.mlp.gate_proj.weight"] = (i, h)
            shapes[f"{p}.mlp.up_proj.weight"] = (i, h)
            shapes[f"{p}.mlp.down_proj.weight"] = (h, i)
    return shapes


def save_tiny_checkpoint(path: str, seed: int = 42, **language_overrides) -> str:
    """Save a tiny random BF16 checkpoint with the DeepSeek-OCR key layout.

    The checkpoint holds every text tensor (``model.*`` and ``lm_head.weight``)
    plus a few vision tensors, as the pinned checkpoint does. The model must
    load the text tensors and skip the rest. ``language_overrides`` change
    fields of the tiny ``language_config``, for example ``vocab_size``.
    Returns ``path``.
    """
    from safetensors.torch import save_file

    config = tiny_config_dict(**language_overrides)
    gen = torch.Generator().manual_seed(seed)
    tensors = {}
    for name, shape in text_tensor_shapes(config["language_config"]).items():
        if name.endswith("norm.weight"):
            t = 1.0 + 0.1 * torch.randn(shape, generator=gen)
        elif name.endswith("embed_tokens.weight"):
            t = 0.5 * torch.randn(shape, generator=gen)
        else:
            t = 0.05 * torch.randn(shape, generator=gen)
        tensors[name] = t.to(torch.bfloat16).contiguous()
    for name, shape in TINY_VISION_KEYS.items():
        tensors[name] = torch.ones(shape, dtype=torch.bfloat16)

    os.makedirs(path, exist_ok=True)
    save_file(tensors, os.path.join(path, "model.safetensors"))
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=1)
    return path


# =============================================================================
# Attention metadata
# =============================================================================


def attn_metadata(
    num_layers: int,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
    max_query_len: int,
    cached_seq_len: int | None = None,
    kv_segment_size: int | None = None,
) -> dict:
    """Build the per-layer attention metadata that the model runner gives.

    Args:
        num_layers: Number of decoder layers.
        block_table: ``[B, max_blocks_per_seq]`` int32 block table.
        slot_mapping: ``[T]`` flat KV write slots, -1 for a padding token.
        block_size: Tokens per KV block.
        max_query_len: Largest number of new tokens of a sequence. 1 is decode.
        cached_seq_len: Tokens already in the cache (segmented prefill).
        kv_segment_size: KV segment size of a segmented prefill, else None.
    """
    entry = {
        "block_table_tensor": block_table.to(torch.int32),
        "slot_mapping": slot_mapping.to(torch.long),
        "max_query_len": max_query_len,
        "block_size": block_size,
        "max_blocks_per_seq": block_table.shape[1],
        "decode_token_threshold": 1,
    }
    if kv_segment_size:
        entry["cached_seq_len"] = torch.tensor([[cached_seq_len]], dtype=torch.int32)
        entry["kv_segment_size"] = kv_segment_size
    return {f"layers.{i}.self_attn": dict(entry) for i in range(num_layers)}
