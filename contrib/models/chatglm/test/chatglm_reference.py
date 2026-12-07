# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Pure-torch reference of the ChatGLM2 / ChatGLM3 forward pass.

The checkpoint's own modeling code (``modeling_chatglm.py``) is remote code
that the tests do not run. This module is an independent transcription of its
math. It reads the checkpoint layout directly (``transformer.*`` keys) and
does not use the code in ``src/``, its weight loaders or its RoPE head
permutation. The transcription keeps the numerics of the original model:

* RMSNorm computes the variance in FP32, multiplies by the weight in FP32 and
  casts the result to the input dtype.
* The fused ``query_key_value`` projection (with bias) splits into all Q
  heads, then all K groups, then all V groups. Q head ``h`` uses KV group
  ``h // (num_heads // num_groups)``.
* Partial RoPE on the first ``kv_channels // 2`` dims of each head, which
  rotates adjacent pairs (2j, 2j + 1). The cos/sin cache is computed in FP32
  and cast to the model dtype (BF16 or FP16) before the rotation.
* Attention is ``scaled_dot_product_attention`` in the model dtype with the
  default scale ``1 / sqrt(kv_channels)``: causal for a prompt, unmasked for
  one decode token over the cache.
* SwiGLU MLP: ``dense_h_to_4h`` holds the gate rows, then the up rows.

``ChatGLMReference`` takes the call arguments that the plugin's golden
generator passes to a HuggingFace causal LM (``input_ids``,
``past_key_values``, ``use_cache``, ``cache_position``, ``return_dict``), and
``load_chatglm_reference`` has the ``model_loader`` signature of
``vllm_neuron.accuracy.get_cached_reference_goldens``.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn


def read_config(checkpoint: str, config=None) -> SimpleNamespace:
    """Read the ChatGLM fields that the reference needs.

    ``config`` is an optional dict or ``PretrainedConfig`` with the ChatGLM
    fields. Without one (or with an object that has no ``to_dict``, such as a
    dtype-only namespace), the function reads ``config.json`` of the
    checkpoint.
    """
    if isinstance(config, dict):
        raw = dict(config)
    elif config is not None and hasattr(config, "to_dict"):
        raw = config.to_dict()
    else:
        with open(os.path.join(checkpoint, "config.json")) as f:
            raw = json.load(f)
    heads = raw["num_attention_heads"]
    groups = raw["multi_query_group_num"] if raw.get("multi_query_attention") else heads
    return SimpleNamespace(
        vocab_size=raw["padded_vocab_size"],
        hidden_size=raw["hidden_size"],
        num_layers=raw["num_layers"],
        num_heads=heads,
        num_groups=groups,
        head_dim=raw["kv_channels"],
        ffn_hidden_size=raw["ffn_hidden_size"],
        eps=raw["layernorm_epsilon"],
        rope_ratio=raw.get("rope_ratio", 1.0),
        num_hidden_layers=raw["num_layers"],
    )


def load_checkpoint_tensors(checkpoint: str, dtype: torch.dtype) -> dict:
    """Load every tensor of the checkpoint's safetensors files, cast to dtype."""
    from safetensors import safe_open

    index = os.path.join(checkpoint, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as f:
            files = sorted(set(json.load(f)["weight_map"].values()))
    else:
        files = ["model.safetensors"]
    out = {}
    for name in files:
        with safe_open(os.path.join(checkpoint, name), framework="pt") as f:
            for key in f.keys():
                out[key] = f.get_tensor(key).to(dtype)
    return out


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The RMSNorm of the original model."""
    input_dtype = x.dtype
    variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return (weight * x).to(input_dtype)


def rope_cache(
    positions: torch.Tensor, head_dim: int, base: float, dtype: torch.dtype
) -> torch.Tensor:
    """Return the RoPE cache ``[T, head_dim // 4, 2]`` (cos, sin) of the positions.

    The original model rotates ``head_dim // 2`` dims, so the cache has
    ``head_dim // 4`` frequencies.
    """
    n_elem = head_dim // 2
    theta = 1.0 / (base ** (torch.arange(0, n_elem, 2, dtype=torch.float) / n_elem))
    idx_theta = torch.outer(positions.to(torch.float), theta).float()
    cache = torch.stack([torch.cos(idx_theta), torch.sin(idx_theta)], dim=-1)
    if dtype in (torch.float16, torch.bfloat16):
        cache = cache.to(dtype)
    return cache


def apply_rope(x: torch.Tensor, cache: torch.Tensor) -> torch.Tensor:
    """The interleaved partial RoPE of the original model. ``x``: [T, heads, Dh]."""
    sq, heads = x.shape[0], x.shape[1]
    rot_dim = cache.shape[-2] * 2
    x, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    xshaped = x.reshape(sq, heads, rot_dim // 2, 2)
    c = cache.view(sq, 1, rot_dim // 2, 2)
    out = torch.stack(
        [
            xshaped[..., 0] * c[..., 0] - xshaped[..., 1] * c[..., 1],
            xshaped[..., 1] * c[..., 0] + xshaped[..., 0] * c[..., 1],
        ],
        -1,
    ).flatten(2)
    return torch.cat((out, x_pass), dim=-1)


class ChatGLMReference(nn.Module):
    """ChatGLM causal LM on CPU in one dtype, for one sequence (batch 1)."""

    def __init__(self, checkpoint: str, dtype: torch.dtype, config=None):
        super().__init__()
        self.config = read_config(checkpoint, config)
        self.dtype = dtype
        self.w = load_checkpoint_tensors(checkpoint, dtype)

    def _layer(self, i: int, name: str) -> torch.Tensor:
        return self.w[f"transformer.encoder.layers.{i}.{name}"]

    def _attention(self, i, x, positions, past):
        c = self.config
        d = c.head_dim
        T = x.shape[0]
        mixed = F.linear(
            x,
            self._layer(i, "self_attention.query_key_value.weight"),
            self.w.get(
                f"transformer.encoder.layers.{i}.self_attention.query_key_value.bias"
            ),
        )
        q, k, v = mixed.split(
            [c.num_heads * d, c.num_groups * d, c.num_groups * d], dim=-1
        )
        q = q.view(T, c.num_heads, d)
        k = k.view(T, c.num_groups, d)
        v = v.view(T, c.num_groups, d)

        cache = rope_cache(positions, d, 10000.0 * c.rope_ratio, x.dtype)
        q = apply_rope(q, cache)
        k = apply_rope(k, cache)
        if past is not None:
            k = torch.cat([past[0], k], dim=0)
            v = torch.cat([past[1], v], dim=0)
        present = (k, v)

        rep = c.num_heads // c.num_groups
        S = k.shape[0]
        k = k.unsqueeze(2).expand(S, c.num_groups, rep, d).reshape(S, c.num_heads, d)
        v = v.unsqueeze(2).expand(S, c.num_groups, rep, d).reshape(S, c.num_heads, d)
        qh, kh, vh = (t.permute(1, 0, 2).unsqueeze(0) for t in (q, k, v))
        if past is None:
            ctx = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
        elif T == 1:
            ctx = F.scaled_dot_product_attention(qh, kh, vh)
        else:
            q_pos = torch.arange(S - T, S)
            mask = torch.arange(S)[None, :] <= q_pos[:, None]
            ctx = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask)
        ctx = ctx.squeeze(0).permute(1, 0, 2).reshape(T, c.num_heads * d)
        return F.linear(ctx, self._layer(i, "self_attention.dense.weight")), present

    def _mlp(self, i, x):
        h = F.linear(x, self._layer(i, "mlp.dense_h_to_4h.weight"))
        gate, up = torch.chunk(h, 2, dim=-1)
        return F.linear(F.silu(gate) * up, self._layer(i, "mlp.dense_4h_to_h.weight"))

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        use_cache: bool = True,
        cache_position: torch.Tensor | None = None,
        return_dict: bool = True,
        **kwargs,
    ):
        """Run one step. ``input_ids``: [1, T]. Return ``logits`` [1, T, vocab].

        ``past_key_values`` is the list of per-layer (K, V) of the earlier
        steps, after RoPE, as this function returns it.
        """
        assert input_ids.shape[0] == 1, "The reference runs one sequence."
        ids = input_ids[0]
        past_len = 0 if past_key_values is None else past_key_values[0][0].shape[0]
        positions = torch.arange(past_len, past_len + ids.shape[0])
        c = self.config

        h = F.embedding(ids, self.w["transformer.embedding.word_embeddings.weight"])
        presents = []
        for i in range(c.num_layers):
            past = None if past_key_values is None else past_key_values[i]
            residual = h
            normed = rms_norm(h, self._layer(i, "input_layernorm.weight"), c.eps)
            attn, present = self._attention(i, normed, positions, past)
            presents.append(present)
            h = residual + attn
            residual = h
            normed = rms_norm(
                h, self._layer(i, "post_attention_layernorm.weight"), c.eps
            )
            h = residual + self._mlp(i, normed)
        h = rms_norm(h, self.w["transformer.encoder.final_layernorm.weight"], c.eps)
        logits = F.linear(h, self.w["transformer.output_layer.weight"])
        return SimpleNamespace(
            logits=logits.unsqueeze(0),
            past_key_values=presents if use_cache else None,
        )


def load_chatglm_reference(
    model_checkpoint: str, dtype: torch.dtype, config=None
) -> ChatGLMReference:
    """``model_loader`` for ``get_cached_reference_goldens``.

    Args:
        model_checkpoint: A local checkpoint directory.
        dtype: The dtype of the weights and the compute.
        config: Optional ChatGLM config (dict or ``PretrainedConfig``). Without
            it, the reference reads ``config.json`` of the checkpoint.
    """
    return ChatGLMReference(model_checkpoint, dtype, config).eval()
