# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared helpers of the ERNIE 4.5 VL MoE tests.

- The pinned checkpoint and its local resolution.
- Torch functions with the text math of the checkpoint's remote modeling code
  (``modeling_ernie4_5_vl.py``): RMSNorm, the interleaved 3D RoPE, attention,
  the SwiGLU MLP, the aux-free router and the modality-isolated MoE. They use
  the checkpoint layout and do not import the code of ``src/``.
- ``Ernie4_5_VLTextReference``, the text stack of the remote code as one torch
  module that reads the safetensors shards directly. It is the golden
  reference of the integration test. The installed transformers has no
  ``ernie4_5_moe_vl`` model type (its ``ernie4_5_vl_moe`` class expects a
  converted checkpoint layout), and the remote modeling code needs the 3D
  ``position_ids`` of its multimodal processor, which the golden harness does
  not give. For a text prompt the remote code runs ``Ernie4_5_DecoderLayer``
  with the text router, the text experts and the shared experts, and the tied
  LM head. The reference copies that path.
- A tiny random checkpoint with the checkpoint key layout and a
  ``vision_config``, for the CPU tests.
- The checkpoint's own tokenizer class, taken from
  ``processing_ernie4_5_vl.py`` without the image and video code, to check the
  tokenizer of ``src/tokenizer.py``.
"""

from __future__ import annotations

import ast
import contextlib
import json
import os
from types import ModuleType, SimpleNamespace

import torch
import torch.nn.functional as F

MODEL_ID = "baidu/ERNIE-4.5-VL-28B-A3B-Thinking"
# The HF revision that the tests and the README pin.
REVISION = "e7487b6ff5e726e21bb8bcf9af83b34a82fcdaae"
# A local snapshot of REVISION. When it is unset, the helpers download the
# files of REVISION from the HuggingFace Hub.
CHECKPOINT_ENV = "ERNIE4_5_VL_CHECKPOINT_DIR"

ARCHITECTURE = "Ernie4_5_VLMoeForConditionalGeneration"
REMOTE_CONFIG_FILE = "configuration_ernie4_5_vl.py"
REMOTE_CONFIG_CLASS = "configuration_ernie4_5_vl.Ernie4_5_VLMoEConfig"
PROCESSING_FILE = "processing_ernie4_5_vl.py"

# The files of the checkpoint without the weights: the configs (the config
# class is remote code), the remote code and the tokenizer.
NON_WEIGHT_PATTERNS = [
    "*.json",
    "*.py",
    "tokenizer.model",
]

# Checkpoint key prefixes of the vision encoder and the resampler. The text
# decoder does not load these keys.
VISION_KEY_PREFIXES = ("vision_model.", "model.resampler_model.")


# =============================================================================
# Checkpoint files
# =============================================================================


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


def config_dir() -> str:
    """Return a local directory with the configs, remote code and tokenizer.

    The directory has no weights unless ``CHECKPOINT_ENV`` points at a full
    snapshot.
    """
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=REVISION, allow_patterns=NON_WEIGHT_PATTERNS
    )


def resolve_checkpoint_dir() -> str:
    """Return a local directory with all files of REVISION, weights included."""
    local = local_checkpoint_dir()
    if local is not None:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID,
        revision=REVISION,
        allow_patterns=[*NON_WEIGHT_PATTERNS, "*.safetensors"],
    )


def read_config_json(checkpoint_dir: str | None = None) -> dict:
    """Return the ``config.json`` of the pinned checkpoint as a dict."""
    with open(os.path.join(checkpoint_dir or config_dir(), "config.json")) as f:
        return json.load(f)


def read_weight_map(checkpoint_dir: str | None = None) -> dict[str, str]:
    """Return the safetensors index weight map of a checkpoint directory."""
    path = os.path.join(checkpoint_dir or config_dir(), "model.safetensors.index.json")
    with open(path) as f:
        return json.load(f)["weight_map"]


# =============================================================================
# Text math of the remote modeling code
# =============================================================================


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm as in ``Ernie4_5_RMSNorm``."""
    variance = x.float().pow(2).mean(-1, keepdim=True)
    return (x.float() * torch.rsqrt(variance + eps)).to(x.dtype) * weight


def hf_rope_3d(
    q: torch.Tensor,
    k: torch.Tensor,
    position_ids: torch.Tensor,
    head_dim: int,
    base: float,
    freq_allocation: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``RopeEmbedding.apply_rotary_3d`` of the remote code.

    Args:
        q: [B, S, Nh, Dh]
        k: [B, S, Nkv, Dh]
        position_ids: [B, S, 3] (t, h, w) positions.
    """
    max_pos = int(position_ids.max()) + 1
    inv = 1 / base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    pos = torch.arange(0, max_pos, dtype=torch.float32).unsqueeze(1)
    sinusoid = pos * inv.unsqueeze(0)
    rp = torch.cat([torch.sin(sinusoid), torch.cos(sinusoid)], dim=-1)
    rp = rp.view(1, max_pos, 1, head_dim)

    sin, cos = torch.chunk(rp, 2, dim=-1)
    b = torch.arange(position_ids.shape[0])[..., None]
    sin = sin.tile(position_ids.shape[0], 1, 1, 1)
    cos = cos.tile(position_ids.shape[0], 1, 1, 1)
    hw = head_dim // 2 - freq_allocation

    def _thw(table):
        t = table[b, position_ids[..., 0], :, -freq_allocation:]
        h = table[b, position_ids[..., 1], :, :hw:2]
        w = table[b, position_ids[..., 2], :, 1:hw:2]
        hw_ = torch.stack([h, w], dim=-1).reshape(h.shape[:-1] + (h.shape[-1] * 2,))
        return torch.cat([hw_, t], dim=-1)

    sin_thw, cos_thw = _thw(sin), _thw(cos)
    sin_pos = torch.stack([sin_thw, sin_thw], dim=-1).reshape(
        sin_thw.shape[:3] + (sin_thw.shape[-1] * 2,)
    )
    cos_pos = torch.stack([cos_thw, cos_thw], dim=-1).reshape(
        cos_thw.shape[:3] + (cos_thw.shape[-1] * 2,)
    )

    def _rot(x):
        r = torch.stack([-x[..., 1::2], x[..., 0::2]], dim=-1).reshape(x.shape)
        return x.float() * cos_pos + r.float() * sin_pos

    return _rot(q), _rot(k)


def hf_attention(
    x: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wo: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rope_theta: float,
    freq_allocation: int,
) -> torch.Tensor:
    """Causal GQA self attention of one text sequence in the checkpoint layout.

    Args:
        x: [T, H] normalized hidden states.
        wq, wk, wv, wo: checkpoint weights ([out, in]).
    """
    T = x.shape[0]
    dtype = x.dtype
    q = (x @ wq.t()).view(1, T, num_heads, head_dim)
    k = (x @ wk.t()).view(1, T, num_kv_heads, head_dim)
    v = (x @ wv.t()).view(1, T, num_kv_heads, head_dim)
    pos = torch.arange(T).view(1, T, 1).expand(1, T, 3)
    q, k = hf_rope_3d(q, k, pos, head_dim, rope_theta, freq_allocation)
    q, k = q.to(dtype), k.to(dtype)

    q = q.transpose(1, 2)  # [1, Nh, T, Dh]
    k = k.transpose(1, 2).repeat_interleave(num_heads // num_kv_heads, dim=1)
    v = v.transpose(1, 2).repeat_interleave(num_heads // num_kv_heads, dim=1)
    scores = (q @ k.transpose(-1, -2)) * head_dim**-0.5
    mask = torch.full((T, T), float("-inf")).triu(1)
    probs = torch.softmax(scores.float() + mask, dim=-1).to(dtype)
    out = (probs @ v).transpose(1, 2).reshape(T, num_heads * head_dim)
    return out @ wo.t()


def hf_mlp(
    x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor
) -> torch.Tensor:
    """SwiGLU MLP with checkpoint weights ([out, in])."""
    return (F.silu(x @ w_gate.t()) * (x @ w_up.t())) @ w_down.t()


def hf_router(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    bias: torch.Tensor | None,
    top_k: int,
    norm_min: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k router of ``Ernie4_5_MoeLayer`` (aux-free bias, FP32)."""
    logits = x.float() @ gate_weight.float()
    probs = torch.softmax(logits, dim=-1)
    scores = probs + bias.float() if bias is not None else probs
    _, ids = torch.topk(scores, top_k, dim=-1)
    w = torch.gather(probs, -1, ids)
    w = w / torch.clamp(w.sum(-1, keepdim=True), min=norm_min)
    return ids, w.to(x.dtype)


def hf_moe(
    x: torch.Tensor,
    is_vision: torch.Tensor,
    text_gate: torch.Tensor,
    vision_gate: torch.Tensor,
    bias: torch.Tensor,
    experts,
    num_text_experts: int,
    shared: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    top_k: int,
) -> torch.Tensor:
    """Modality-isolated MoE with shared experts, token by token.

    Args:
        x: [T, H]
        is_vision: [T] bool. True sends a token to the vision experts.
        bias: [2, E] correction bias. Row 0 is text and row 1 is vision.
        experts: (gate, up, down) of each checkpoint expert, indexable by the
            checkpoint expert id. Experts 0..num_text_experts-1 are text, the
            others are vision.
    """
    out = torch.zeros_like(x)
    t_ids, t_w = hf_router(x, text_gate, bias[0], top_k)
    v_ids, v_w = hf_router(x, vision_gate, bias[1], top_k)
    for t in range(x.shape[0]):
        if bool(is_vision[t]):
            ids, w, offset = v_ids[t], v_w[t], num_text_experts
        else:
            ids, w, offset = t_ids[t], t_w[t], 0
        acc = torch.zeros_like(x[t])
        for j in range(top_k):
            g, u, d = experts[offset + int(ids[j])]
            acc = acc + hf_mlp(x[t : t + 1], g, u, d)[0] * w[j]
        out[t] = acc
    if shared is not None:
        out = out + hf_mlp(x, *shared)
    return out


# =============================================================================
# Full text-stack reference
# =============================================================================


def _is_moe_layer(raw: dict, layer_idx: int) -> bool:
    """MoE layer condition of ``Ernie4_5_DecoderLayer``."""
    start = raw["moe_layer_start_index"]
    end = raw["moe_layer_end_index"]
    start = min(start) if isinstance(start, (list, tuple)) else start
    end = max(end) if isinstance(end, (list, tuple)) else end
    return (layer_idx + 1) % raw[
        "moe_layer_interval"
    ] == 0 and start <= layer_idx <= end


def _first(value):
    return value[0] if isinstance(value, (list, tuple)) else value


class Ernie4_5_VLTextReference(torch.nn.Module):
    """Text stack of the remote modeling code, with the checkpoint tensors.

    The call contract is the part of a HF causal LM that
    ``generate_reference_logits`` and ``generate_teacher_forced_logits`` use:
    ``model(input_ids, past_key_values=..., cache_position=..., use_cache=...)``
    returns an object with ``logits`` [B, S, V] and ``past_key_values``.

    Each text weight keeps the checkpoint layout. The router weights and the
    correction bias stay in FP32, as ``_keep_in_fp32_modules`` of the HF model
    does. The LM head is tied to the embedding when ``tie_word_embeddings`` is
    set, as the HF ``post_init`` does.
    """

    def __init__(self, checkpoint: str, dtype: torch.dtype):
        super().__init__()
        from safetensors import safe_open

        with open(os.path.join(checkpoint, "config.json")) as f:
            raw = json.load(f)
        if raw.get("use_bias", False):
            raise NotImplementedError(
                "The checkpoint sets use_bias. The reference supports only "
                "projections without bias."
            )
        self.raw = raw
        self.dtype = dtype
        self.num_layers = raw["num_hidden_layers"]
        self.num_heads = raw["num_attention_heads"]
        self.num_kv_heads = raw["num_key_value_heads"]
        self.head_dim = raw["hidden_size"] // self.num_heads
        self.eps = raw["rms_norm_eps"]
        self.rope_theta = float(raw["rope_theta"])
        # config.json does not set freq_allocation. 20 is the default of
        # Ernie4_5_VLMoEConfig in the remote code.
        self.freq_allocation = raw.get("freq_allocation", 20)
        self.top_k = raw["moe_k"]
        self.num_text_experts = _first(raw["moe_num_experts"])
        self.num_shared = raw.get("moe_num_shared_experts", 0)
        self.im_patch_id = raw["im_patch_id"]
        self.moe_layers = [i for i in range(self.num_layers) if _is_moe_layer(raw, i)]
        self.config = SimpleNamespace(
            num_hidden_layers=self.num_layers, vocab_size=raw["vocab_size"]
        )

        weight_map = read_weight_map(checkpoint)
        missing = sorted(set(self._expected_keys(raw)) - set(weight_map))
        if missing:
            raise RuntimeError(
                f"The checkpoint does not contain {len(missing)} text weights, for "
                f"example {missing[:4]}. Use the original checkpoint of {MODEL_ID}."
            )

        by_shard: dict[str, list[str]] = {}
        for key, shard in weight_map.items():
            if key.startswith(VISION_KEY_PREFIXES):
                continue
            by_shard.setdefault(shard, []).append(key)
        self.weights: dict[str, torch.Tensor] = {}
        for shard, keys in sorted(by_shard.items()):
            with safe_open(
                os.path.join(checkpoint, shard), framework="pt", device="cpu"
            ) as f:
                for key in keys:
                    tensor = f.get_tensor(key)
                    keep_fp32 = ".mlp.gate." in key or key.endswith(
                        "e_score_correction_bias"
                    )
                    self.weights[key] = tensor.to(torch.float32 if keep_fp32 else dtype)

        embed = self.weights["model.embed_tokens.weight"]
        head = self.weights.pop("lm_head.weight", None)
        if raw.get("tie_word_embeddings", False):
            self.lm_head = embed
        else:
            if head is None:
                raise RuntimeError(
                    "tie_word_embeddings is not set, and the checkpoint does not "
                    "contain lm_head.weight."
                )
            self.lm_head = head

    def _expected_keys(self, raw: dict) -> list[str]:
        keys = ["model.embed_tokens.weight", "model.norm.weight"]
        num_experts = sum(raw["moe_num_experts"])
        for i in range(self.num_layers):
            p = f"model.layers.{i}"
            keys += [
                f"{p}.input_layernorm.weight",
                f"{p}.post_attention_layernorm.weight",
            ]
            keys += [f"{p}.self_attn.{n}_proj.weight" for n in "qkvo"]
            if i not in self.moe_layers:
                keys += [f"{p}.mlp.{n}_proj.weight" for n in ("gate", "up", "down")]
                continue
            keys += [
                f"{p}.mlp.gate.weight",
                f"{p}.mlp.gate.weight_1",
                f"{p}.mlp.moe_statics.e_score_correction_bias",
            ]
            for e in range(num_experts):
                keys += [
                    f"{p}.mlp.experts.{e}.{n}_proj.weight"
                    for n in ("gate", "up", "down")
                ]
            if self.num_shared > 0:
                keys += [
                    f"{p}.mlp.shared_experts.{n}_proj.weight"
                    for n in ("gate", "up", "down")
                ]
        return keys

    def _attention(self, x, prefix, pos3, past):
        """``Ernie4_5_Attention`` with the flash-attention branch."""
        W = self.weights
        B, S, _ = x.shape
        q = F.linear(x, W[f"{prefix}.self_attn.q_proj.weight"])
        k = F.linear(x, W[f"{prefix}.self_attn.k_proj.weight"])
        v = F.linear(x, W[f"{prefix}.self_attn.v_proj.weight"])
        q = q.view(B, S, self.num_heads, self.head_dim)
        k = k.view(B, S, self.num_kv_heads, self.head_dim)
        v = v.view(B, S, self.num_kv_heads, self.head_dim)
        q, k = hf_rope_3d(
            q, k, pos3, self.head_dim, self.rope_theta, self.freq_allocation
        )
        q, k = q.to(x.dtype), k.to(x.dtype)
        past_len = 0
        if past is not None:
            past_len = past[0].shape[1]
            k = torch.cat([past[0], k], dim=1)
            v = torch.cat([past[1], v], dim=1)

        qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        kwargs = {"scale": self.head_dim**-0.5, "enable_gqa": True}
        if S == kt.shape[-2]:
            out = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True, **kwargs)
        elif S == 1:
            out = F.scaled_dot_product_attention(qt, kt, vt, **kwargs)
        else:
            # A chunk after a cached prefix. Each query sees the prefix and the
            # earlier tokens of the chunk.
            rows = past_len + torch.arange(S).unsqueeze(1)
            mask = torch.arange(kt.shape[-2]).unsqueeze(0) <= rows
            out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask, **kwargs)
        out = out.transpose(1, 2).reshape(B, S, self.num_heads * self.head_dim)
        return F.linear(out, W[f"{prefix}.self_attn.o_proj.weight"]), (k, v)

    def _moe(self, x, is_vision, prefix):
        """``MOELayer`` without token drop, with shared experts.

        A text token uses the text router and experts 0..E_text-1. An image
        patch token uses the vision router and the vision experts.
        """
        W = self.weights
        bias = W[f"{prefix}.mlp.moe_statics.e_score_correction_bias"]
        t_ids, t_w = hf_router(x, W[f"{prefix}.mlp.gate.weight"], bias[0], self.top_k)
        v_ids, v_w = hf_router(x, W[f"{prefix}.mlp.gate.weight_1"], bias[1], self.top_k)
        vis = is_vision.unsqueeze(-1)
        ids = torch.where(vis, v_ids + self.num_text_experts, t_ids)
        weights = torch.where(vis, v_w, t_w)

        outs = x.new_zeros(x.shape[0], self.top_k, x.shape[-1])
        for e in ids.unique().tolist():
            tok, route = (ids == e).nonzero(as_tuple=True)
            e_prefix = f"{prefix}.mlp.experts.{e}"
            outs[tok, route] = hf_mlp(
                x[tok],
                W[f"{e_prefix}.gate_proj.weight"],
                W[f"{e_prefix}.up_proj.weight"],
                W[f"{e_prefix}.down_proj.weight"],
            )
        # ``combining``: [T, 1, K] @ [T, K, H].
        out = torch.matmul(weights.unsqueeze(1), outs).squeeze(1)
        if self.num_shared > 0:
            s_prefix = f"{prefix}.mlp.shared_experts"
            out = out + hf_mlp(
                x,
                W[f"{s_prefix}.gate_proj.weight"],
                W[f"{s_prefix}.up_proj.weight"],
                W[f"{s_prefix}.down_proj.weight"],
            )
        return out

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        cache_position: torch.Tensor | None = None,
        use_cache: bool = True,
        return_dict: bool = True,
        **kwargs,
    ) -> SimpleNamespace:
        W = self.weights
        B, S = input_ids.shape
        past_len = 0 if past_key_values is None else past_key_values[0][0].shape[1]
        if cache_position is None:
            cache_position = torch.arange(past_len, past_len + S)
        # A text token has equal t, h and w positions.
        pos3 = cache_position.to(torch.long).view(1, S, 1).expand(B, S, 3)
        is_vision = (input_ids == self.im_patch_id).reshape(-1)

        h = F.embedding(input_ids, W["model.embed_tokens.weight"])
        new_cache = []
        for i in range(self.num_layers):
            p = f"model.layers.{i}"
            x = rms_norm(h, W[f"{p}.input_layernorm.weight"], self.eps)
            past = None if past_key_values is None else past_key_values[i]
            attn, kv = self._attention(x, p, pos3, past)
            new_cache.append(kv)
            h = h + attn
            x = rms_norm(h, W[f"{p}.post_attention_layernorm.weight"], self.eps)
            if i in self.moe_layers:
                m = self._moe(x.reshape(B * S, -1), is_vision, p).view(B, S, -1)
            else:
                m = hf_mlp(
                    x,
                    W[f"{p}.mlp.gate_proj.weight"],
                    W[f"{p}.mlp.up_proj.weight"],
                    W[f"{p}.mlp.down_proj.weight"],
                )
            h = h + m
        h = rms_norm(h, W["model.norm.weight"], self.eps)
        logits = F.linear(h, self.lm_head)
        return SimpleNamespace(
            logits=logits, past_key_values=new_cache if use_cache else None
        )


def load_reference_model(checkpoint: str, dtype: torch.dtype, config=None):
    """Load the text-stack reference on CPU in ``dtype``.

    The signature matches the ``model_loader`` contract of
    ``get_cached_reference_goldens``. The ``config`` argument is not used.
    """
    return Ernie4_5_VLTextReference(checkpoint, dtype).eval()


# =============================================================================
# Tiny random checkpoint
# =============================================================================

# The head geometry of ERNIE-4.5-VL-28B-A3B (20 Q heads, 4 KV heads) with a
# small head dim, 3 layers (layer 0 dense, layers 1-2 MoE), 8 text and 8
# vision experts, and a 1024-token vocabulary.
TINY_CONFIG = {
    "hidden_size": 320,
    "intermediate_size": 256,
    "num_hidden_layers": 3,
    "num_attention_heads": 20,
    "num_key_value_heads": 4,
    "vocab_size": 1024,
    "max_position_embeddings": 4096,
    "moe_num_experts": [8, 8],
    "moe_intermediate_size": [64, 32],
    "moe_k": 2,
    "moe_layer_start_index": [1, 1],
    "moe_layer_end_index": [2, 2],
    "moe_num_shared_experts": 2,
    "im_patch_id": 1000,
    "image_start_token_id": 1001,
    "image_end_token_id": 1002,
    "video_start_token_id": 1003,
    "video_end_token_id": 1004,
}

# A small vision tower config, so that the config has a ``vision_config`` as
# the checkpoint does. The text decoder does not read it.
TINY_VISION_CONFIG = {
    "depth": 1,
    "embed_dim": 32,
    "hidden_size": 32,
    "num_heads": 2,
    "patch_size": 14,
    "spatial_merge_size": 2,
    "spatial_patch_size": 14,
}


def tiny_config_json(**overrides) -> dict:
    """Return the ``config.json`` dict of the tiny checkpoint.

    The fields come from the pinned checkpoint's ``config.json``, with the
    sizes of ``TINY_CONFIG`` and ``overrides``.
    """
    config = read_config_json()
    config.update(TINY_CONFIG)
    config["vision_config"] = {**config["vision_config"], **TINY_VISION_CONFIG}
    config["pixel_hidden_size"] = TINY_VISION_CONFIG["hidden_size"]
    config.update(overrides)
    return config


def save_tiny_checkpoint(path: str, seed: int = 42, **overrides) -> str:
    """Save a tiny random BF16 checkpoint with the checkpoint key layout.

    The router weights and the correction bias are FP32, as in the checkpoint.
    The router and the bias are scaled so that the experts of each token are
    well separated, and the top-k choice does not flip between FP32 and BF16.

    Returns:
        ``path``. It holds ``config.json`` (with the ``auto_map`` of the
        remote config class only), ``configuration_ernie4_5_vl.py`` of the
        pinned revision, ``model.safetensors`` and
        ``model.safetensors.index.json``.
    """
    import shutil

    from safetensors.torch import save_file

    config = tiny_config_json(**overrides)
    config["auto_map"] = {"AutoConfig": REMOTE_CONFIG_CLASS}
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    shutil.copy(os.path.join(config_dir(), REMOTE_CONFIG_FILE), path)

    g = torch.Generator().manual_seed(seed)
    H = config["hidden_size"]
    nh, nkv = config["num_attention_heads"], config["num_key_value_heads"]
    hd = H // nh
    n_text, n_vision = config["moe_num_experts"]
    i_text, i_vision = config["moe_intermediate_size"]
    shared_i = i_text * config["moe_num_shared_experts"]

    def rand(*shape, scale=0.05, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=g) * scale).to(dtype)

    def norm_weight():
        return (1.0 + 0.1 * torch.randn(H, generator=g)).to(torch.bfloat16)

    tensors = {
        "model.embed_tokens.weight": rand(config["vocab_size"], H, scale=0.5),
        "model.norm.weight": norm_weight(),
    }
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = norm_weight()
        tensors[f"{p}.post_attention_layernorm.weight"] = norm_weight()
        tensors[f"{p}.self_attn.q_proj.weight"] = rand(nh * hd, H)
        tensors[f"{p}.self_attn.k_proj.weight"] = rand(nkv * hd, H)
        tensors[f"{p}.self_attn.v_proj.weight"] = rand(nkv * hd, H)
        tensors[f"{p}.self_attn.o_proj.weight"] = rand(H, nh * hd)
        if not _is_moe_layer(config, i):
            inter = config["intermediate_size"]
            tensors[f"{p}.mlp.gate_proj.weight"] = rand(inter, H)
            tensors[f"{p}.mlp.up_proj.weight"] = rand(inter, H)
            tensors[f"{p}.mlp.down_proj.weight"] = rand(H, inter)
            continue
        tensors[f"{p}.mlp.gate.weight"] = rand(
            H, n_text, scale=0.5, dtype=torch.float32
        )
        tensors[f"{p}.mlp.gate.weight_1"] = rand(
            H, n_vision, scale=0.5, dtype=torch.float32
        )
        tensors[f"{p}.mlp.moe_statics.e_score_correction_bias"] = rand(
            2, max(n_text, n_vision), scale=0.01, dtype=torch.float32
        )
        for e in range(n_text + n_vision):
            inter = i_text if e < n_text else i_vision
            ep = f"{p}.mlp.experts.{e}"
            tensors[f"{ep}.gate_proj.weight"] = rand(inter, H)
            tensors[f"{ep}.up_proj.weight"] = rand(inter, H)
            tensors[f"{ep}.down_proj.weight"] = rand(H, inter)
        sp = f"{p}.mlp.shared_experts"
        tensors[f"{sp}.gate_proj.weight"] = rand(shared_i, H)
        tensors[f"{sp}.up_proj.weight"] = rand(shared_i, H)
        tensors[f"{sp}.down_proj.weight"] = rand(H, shared_i)
    # A vision tensor, so the tests also check that the loader skips the
    # vision keys.
    tensors["vision_model.patch_embed.proj.weight"] = rand(32, 588)

    save_file(tensors, os.path.join(path, "model.safetensors"))
    index = {
        "metadata": {},
        "weight_map": {key: "model.safetensors" for key in tensors},
    }
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f, indent=2)
    return path


# =============================================================================
# The checkpoint's tokenizer class
# =============================================================================

# The imports that the tokenizer class of the checkpoint file uses.
_TOKENIZER_MODULE_HEADER = """\
import os
from shutil import copyfile
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import sentencepiece as spm
import torch
from transformers.tokenization_utils import PreTrainedTokenizer
from transformers.tokenization_utils_base import PaddingStrategy, TextInput
from transformers.utils import logging

logger = logging.get_logger(__name__)
"""


def checkpoint_tokenizer_class(checkpoint_dir: str | None = None) -> type:
    """Return ``Ernie4_5_VLTokenizer`` of the checkpoint's remote file.

    The class source comes unchanged from ``processing_ernie4_5_vl.py`` of the
    checkpoint, through ``ast``. It runs in a module with the imports that the
    class uses, without the image and video code of the file, which needs
    ``decord``.
    """
    path = os.path.join(checkpoint_dir or config_dir(), PROCESSING_FILE)
    with open(path) as f:
        source = f.read()
    class_source = None
    for node in ast.parse(source).body:
        if isinstance(node, ast.ClassDef) and node.name == "Ernie4_5_VLTokenizer":
            class_source = ast.get_source_segment(source, node)
    if class_source is None:
        raise RuntimeError(f"{path} does not define Ernie4_5_VLTokenizer.")
    module = ModuleType("ernie4_5_vl_checkpoint_tokenizer")
    exec(
        compile(_TOKENIZER_MODULE_HEADER + class_source, path, "exec"), module.__dict__
    )
    return module.Ernie4_5_VLTokenizer


# =============================================================================
# Tensor-parallel emulation in one process
# =============================================================================


@contextlib.contextmanager
def mocked_tp_group(model_module: ModuleType, rank: int, world_size: int):
    """Patch ``get_tp_group`` of ``src/model.py`` for one emulated TP rank.

    Attention has no collective, and each MLP or MoE block returns the partial
    sum of its rank. A test can thus build the module of each rank, run it,
    and add the partial sums: the sum is what the all-reduce of the decoder
    layer returns.
    """
    from unittest.mock import patch

    def _all_reduce(tensor):
        raise AssertionError("The test adds the partial sums. Do not all-reduce.")

    group = SimpleNamespace(
        world_size=world_size,
        rank_in_group=rank,
        device_group=None,
        all_reduce=_all_reduce,
    )
    with patch.object(model_module, "get_tp_group", return_value=group):
        yield group


def run_tp_sum(model_module, build_fn, load_fn, forward_fn, world_size: int):
    """Build, load and run the module of each rank, then add the outputs.

    Args:
        model_module: ``src/model.py``, loaded by ``_local_src``.
        build_fn: ``() -> nn.Module``. Called inside the mocked TP group.
        load_fn: ``(module, rank) -> state_dict``.
        forward_fn: ``(module, rank) -> partial output``.
        world_size: TP degree to emulate.
    """
    total = None
    for rank in range(world_size):
        with mocked_tp_group(model_module, rank, world_size):
            module = build_fn()
            module.load_state_dict(load_fn(module, rank), strict=True, assign=True)
            with torch.no_grad():
                out = forward_fn(module, rank).float()
        total = out if total is None else total + out
    return total
