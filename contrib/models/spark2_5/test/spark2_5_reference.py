# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Independent torch reference of Spark2.5 for the golden logits.

The checkpoint's ``configuration_spark.py`` does not load with transformers
5.17.0 (see ``src/hf_config.py``), so the goldens do not come from the
checkpoint's remote code. This module transcribes ``modeling_spark.py`` of
``XHToken/Spark-X2.5-4B`` in plain torch, operation for operation:

* the embedding output is cast to FP32, and the residual stream stays FP32;
* each RMSNorm computes in FP32, and its output is cast to the model dtype
  before the attention, the MLP and the LM head;
* the fused ``q_k_v_proj``, the head gate ``g_proj``, ``out_proj`` and the
  MLP are linear layers in the model dtype;
* the RoPE of each layer type (``rope_parameters[layer_type]``) is computed
  and applied in FP32 over the first ``int(head_dim * partial_rotary_factor)``
  dimensions of each head;
* the eager attention subtracts the row maximum, takes the softmax in FP32
  and casts it back; a sliding layer keeps key ``j`` for query ``i`` when
  ``i - j < sliding_window``;
* the gate is ``sigmoid`` in FP32, cast to the model dtype;
* the LM head is tied to the embedding.

It reads ``config.json`` and the safetensors shards directly and imports
nothing from ``src/``. :func:`load_spark2_5_reference` has the
``model_loader`` signature of ``get_cached_reference_goldens``.
"""

import json
import math
import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F

SLIDING_ATTENTION = "sliding_attention"
FULL_ATTENTION = "full_attention"


def read_reference_config(checkpoint: str) -> SimpleNamespace:
    """Read the fields of ``config.json`` that the reference uses."""
    with open(os.path.join(checkpoint, "config.json")) as f:
        cfg = json.load(f)
    num_layers = cfg["num_hidden_layers"]
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    rope_parameters = cfg.get("rope_parameters") or {}
    layer_types = cfg.get("layer_types") or [FULL_ATTENTION] * num_layers
    rope = {}
    for layer_type in set(layer_types):
        params = rope_parameters.get(layer_type) or {}
        theta = float(params.get("rope_theta", 10000.0))
        factor = float(params.get("partial_rotary_factor", 1.0))
        rope[layer_type] = (int(head_dim * factor), theta)
    return SimpleNamespace(
        vocab_size=cfg["vocab_size"],
        hidden_size=cfg["hidden_size"],
        num_hidden_layers=num_layers,
        num_attention_heads=cfg["num_attention_heads"],
        num_key_value_heads=cfg.get("num_key_value_heads")
        or cfg["num_attention_heads"],
        head_dim=head_dim,
        rms_norm_eps=cfg.get("rms_norm_eps", 1e-6),
        layer_types=layer_types,
        sliding_window=cfg.get("sliding_window"),
        rope=rope,
    )


def _load_tensors(checkpoint: str, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    index_path = os.path.join(checkpoint, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path) as f:
            files = sorted(set(json.load(f)["weight_map"].values()))
    else:
        files = ["model.safetensors"]
    tensors = {}
    for name in files:
        with safe_open(os.path.join(checkpoint, name), "pt") as f:
            for key in f.keys():
                tensors[key] = f.get_tensor(key).to(dtype)
    return tensors


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    input_dtype = x.dtype
    x = x.to(torch.float32)
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return (weight.float() * x).to(input_dtype)


def _rope_cos_sin(positions: torch.Tensor, rope_dim: int, theta: float):
    exponents = torch.arange(0, rope_dim, 2, dtype=torch.int64).to(torch.float32)
    inv_freq = 1.0 / (theta ** (exponents / rope_dim))
    freqs = torch.outer(positions.to(torch.float32), inv_freq)
    freqs = torch.cat([freqs, freqs], dim=-1)
    return freqs.cos(), freqs.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the first ``cos.shape[-1]`` dims of ``x`` ``[B, H, S, D]`` in FP32."""
    rope_dim = cos.shape[-1]
    x_f32 = x.float()
    c = cos[None, None]
    s = sin[None, None]
    x_rot = x_f32[..., :rope_dim]
    x_rot = x_rot * c + _rotate_half(x_rot) * s
    out = torch.cat([x_rot, x_f32[..., rope_dim:]], dim=-1)
    return out.to(x.dtype)


class Spark2_5Reference:
    """Spark2.5 causal LM with a KV cache, in one dtype.

    ``__call__`` follows the HF causal-LM call that
    ``vllm_neuron.accuracy.goldens.reference_logits`` makes, and returns an
    object with ``logits`` and ``past_key_values``.
    """

    def __init__(self, cfg: SimpleNamespace, weights: dict, dtype: torch.dtype):
        self.cfg = cfg
        self.weights = weights
        self.dtype = dtype
        self.config = SimpleNamespace(num_hidden_layers=cfg.num_hidden_layers)

    def eval(self):
        return self

    def _attention(self, i: int, x: torch.Tensor, positions, layer_cache):
        cfg = self.cfg
        w = self.weights
        prefix = f"model.layers.{i}.self_attn"
        B, S, _ = x.shape
        nh, nkv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        q_dim, kv_dim = nh * d, nkv * d

        qkv = F.linear(x, w[f"{prefix}.q_k_v_proj.weight"])
        q = qkv[..., :q_dim].view(B, S, nh, d).transpose(1, 2)
        k = qkv[..., q_dim : q_dim + kv_dim].view(B, S, nkv, d).transpose(1, 2)
        v = qkv[..., q_dim + kv_dim :].view(B, S, nkv, d).transpose(1, 2)
        gate_score = F.linear(x, w[f"{prefix}.g_proj.weight"])
        gate_score = gate_score.view(B, S, nh, 1).transpose(1, 2)

        layer_type = cfg.layer_types[i]
        rope_dim, theta = cfg.rope[layer_type]
        cos, sin = _rope_cos_sin(positions, rope_dim, theta)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if layer_cache is not None:
            k = torch.cat([layer_cache[0], k], dim=2)
            v = torch.cat([layer_cache[1], v], dim=2)
        new_cache = (k, v)

        groups = nh // nkv
        k_full = k.repeat_interleave(groups, dim=1)
        v_full = v.repeat_interleave(groups, dim=1)
        scores = torch.matmul(q, k_full.transpose(2, 3)) * (1.0 / math.sqrt(d))

        key_pos = torch.arange(k.shape[2])
        query_pos = positions.view(-1, 1).to(torch.int64)
        allowed = key_pos.view(1, -1) <= query_pos
        sliding = layer_type == SLIDING_ATTENTION and cfg.sliding_window is not None
        if sliding:
            allowed = allowed & (query_pos - key_pos.view(1, -1) < cfg.sliding_window)
        mask = torch.zeros(allowed.shape, dtype=scores.dtype)
        mask = mask.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        scores = scores + mask
        scores = scores - scores.max(dim=-1, keepdim=True).values
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(probs, v_full)

        gate = torch.sigmoid(gate_score.float()).to(out.dtype)
        out = (out * gate).transpose(1, 2).contiguous().view(B, S, q_dim)
        return F.linear(out, w[f"{prefix}.out_proj.weight"]), new_cache

    def _mlp(self, i: int, x: torch.Tensor) -> torch.Tensor:
        w = self.weights
        prefix = f"model.layers.{i}.mlp"
        gate = F.gelu(F.linear(x, w[f"{prefix}.gate_proj.weight"]))
        up = F.linear(x, w[f"{prefix}.up_proj.weight"])
        return F.linear(gate * up, w[f"{prefix}.down_proj.weight"])

    @torch.no_grad()
    def __call__(
        self,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor | None = None,
        past_key_values=None,
        return_dict: bool = True,
        use_cache: bool = True,
        **kwargs,
    ):
        cfg = self.cfg
        w = self.weights
        seq = input_ids.shape[1]
        past = 0 if past_key_values is None else past_key_values[0][0].shape[2]
        if cache_position is None:
            cache_position = torch.arange(past, past + seq)
        positions = cache_position.to(torch.int64)

        hidden = F.embedding(input_ids, w["model.embedding.weight"]).float()
        new_cache = []
        for i in range(cfg.num_hidden_layers):
            layer_cache = None if past_key_values is None else past_key_values[i]
            prefix = f"model.layers.{i}"
            residual = hidden
            x = _rms_norm(
                hidden, w[f"{prefix}.input_layernorm.weight"], cfg.rms_norm_eps
            )
            attn, cache = self._attention(i, x.to(self.dtype), positions, layer_cache)
            new_cache.append(cache)
            hidden = residual + attn
            residual = hidden
            x = _rms_norm(
                hidden, w[f"{prefix}.post_attention_layernorm.weight"], cfg.rms_norm_eps
            )
            hidden = residual + self._mlp(i, x.to(self.dtype))
        hidden = _rms_norm(hidden, w["model.norm.weight"], cfg.rms_norm_eps)
        logits = F.linear(hidden.to(self.dtype), w["model.embedding.weight"])
        return SimpleNamespace(logits=logits, past_key_values=new_cache)


def load_spark2_5_reference(model_checkpoint: str, dtype: torch.dtype, config=None):
    """Load the reference in ``dtype``. The ``model_loader`` of the goldens.

    ``config`` is accepted for the ``model_loader`` signature. The reference
    reads ``config.json`` of the checkpoint itself.

    Example:
        >>> ref = load_spark2_5_reference("/path/to/Spark-X2.5-4B", torch.float32)
        >>> out = ref(torch.tensor([[1, 2, 3]]), cache_position=torch.arange(3))
        >>> out.logits.shape
        torch.Size([1, 3, 131072])
    """
    cfg = read_reference_config(model_checkpoint)
    return Spark2_5Reference(cfg, _load_tensors(model_checkpoint, dtype), dtype)
