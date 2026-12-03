# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Torch reference for openbmb/MiniCPM-2B-sft-bf16, independent of ``src/``.

The checkpoint's remote modeling code (``modeling_minicpm.py``) does not
import with transformers 5.17: it imports ``is_torch_fx_available`` from
``transformers.utils.import_utils``, which transformers 5 no longer has. This
module writes down the math of the remote code's eager path at the pinned
revision, and it uses no vLLM Neuron code. ``test_components.py`` checks it
against the remote modeling code, run with stand-ins for the removed names.

The math, as in the remote eager path:
  - RMSNorm: fp32 variance, cast to the input dtype, then times the weight.
  - Embedding times ``scale_emb``.
  - RoPE: fp32 cos/sin of cat(freqs, freqs). q and k rotate in fp32 and cast
    back to the compute dtype.
  - Attention: matmul in the compute dtype, divide by sqrt(head_dim), causal
    mask, fp32 softmax, cast back, matmul with V.
  - Each residual branch times ``scale_depth / sqrt(num_hidden_layers)``.
  - Tied LM head on ``hidden / (hidden_size / dim_model_base)``. Logits in fp32.

``MiniCPMReference`` accepts the call of
``vllm_neuron.accuracy.goldens.reference_logits.generate_reference_logits``:
``model(input_ids, cache_position=..., past_key_values=..., return_dict=True,
use_cache=True)`` returns an object with ``.logits`` and ``.past_key_values``.
"""

import json
import math
import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F


def load_reference_config(model_checkpoint: str) -> SimpleNamespace:
    """Read ``config.json`` of the checkpoint into an attribute namespace."""
    with open(os.path.join(model_checkpoint, "config.json")) as f:
        cfg = json.load(f)
    cfg.setdefault("rope_theta", 10000.0)
    return SimpleNamespace(**cfg)


def rms_norm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``rms_layernorm`` of the remote code."""
    old_dtype = x.dtype
    variance = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
    x = (x * torch.rsqrt(variance + eps)).to(old_dtype)
    return x * weight


def rope_cos_sin_ref(
    positions: torch.Tensor, head_dim: int, base: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return fp32 cos and sin, shape [T, head_dim], for absolute positions."""
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim)
    )
    freqs = torch.outer(positions.to(torch.float32), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_ref(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate q and k, shape [B, H, T, D], in fp32. cos/sin are [T, D]."""
    orig_dtype = k.dtype
    cos = cos[None, None]
    sin = sin[None, None]
    q32 = q.to(torch.float32)
    k32 = k.to(torch.float32)
    q_embed = q32 * cos + _rotate_half(q32) * sin
    k_embed = k32 * cos + _rotate_half(k32) * sin
    return q_embed.to(orig_dtype), k_embed.to(orig_dtype)


def attention_ref(
    hidden: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    v_w: torch.Tensor,
    o_w: torch.Tensor,
    positions: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    rope_theta: float,
    past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Causal eager attention of the remote code for one batch of sequences.

    Args:
        hidden: [B, T, H] in the compute dtype.
        q_w, k_w, v_w, o_w: HF ``nn.Linear`` weights, [out, in].
        positions: [T] absolute positions of the new tokens.
        num_heads: Number of query heads.
        num_kv_heads: Number of KV heads.
        rope_theta: RoPE base.
        past_kv: Optional (K, V), each [B, KVH, T_past, D], after RoPE.

    Returns:
        The attention output [B, T, H] and the updated (K, V).
    """
    bsz, q_len, hidden_size = hidden.shape
    head_dim = hidden_size // num_heads
    q = F.linear(hidden, q_w).view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
    k = F.linear(hidden, k_w).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
    v = F.linear(hidden, v_w).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)

    cos, sin = rope_cos_sin_ref(positions, head_dim, rope_theta)
    q, k = apply_rope_ref(q, k, cos, sin)

    if past_kv is not None:
        k = torch.cat([past_kv[0], k], dim=2)
        v = torch.cat([past_kv[1], v], dim=2)
    new_kv = (k, v)

    groups = num_heads // num_kv_heads
    k_rep = k.repeat_interleave(groups, dim=1)
    v_rep = v.repeat_interleave(groups, dim=1)

    kv_len = k_rep.shape[2]
    weights = torch.matmul(q, k_rep.transpose(2, 3)) / math.sqrt(head_dim)
    key_pos = torch.arange(kv_len, device=hidden.device)
    query_pos = positions.to(hidden.device)
    future = key_pos[None, :] > query_pos[:, None]  # [T, kv_len]
    mask = torch.zeros(q_len, kv_len, dtype=weights.dtype, device=hidden.device)
    mask = mask.masked_fill(future, torch.finfo(weights.dtype).min)
    weights = weights + mask[None, None]
    weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(q.dtype)
    out = torch.matmul(weights, v_rep)
    out = out.transpose(1, 2).reshape(bsz, q_len, num_heads * head_dim)
    return F.linear(out, o_w), new_kv


def mlp_ref(
    x: torch.Tensor, gate_w: torch.Tensor, up_w: torch.Tensor, down_w: torch.Tensor
) -> torch.Tensor:
    """The MLP of the remote code: down(silu(gate(x)) * up(x))."""
    return F.linear(F.silu(F.linear(x, gate_w)) * F.linear(x, up_w), down_w)


def load_checkpoint_state(model_checkpoint: str) -> dict[str, torch.Tensor]:
    """Memory-map every ``pytorch_model*.bin`` file and merge the state dicts."""
    files = sorted(
        f
        for f in os.listdir(model_checkpoint)
        if f.startswith("pytorch_model") and f.endswith(".bin")
    )
    if not files:
        raise FileNotFoundError(
            f"No pytorch_model*.bin file is in {model_checkpoint}. Supply the "
            f"MiniCPM checkpoint directory."
        )
    state: dict[str, torch.Tensor] = {}
    for name in files:
        state.update(
            torch.load(
                os.path.join(model_checkpoint, name),
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
        )
    return state


class MiniCPMReference(torch.nn.Module):
    """Full MiniCPM causal LM with a simple KV cache."""

    def __init__(self, config: SimpleNamespace, state: dict, dtype: torch.dtype):
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.weights = {k: v.to(dtype) for k, v in state.items()}
        self.residual_scale = config.scale_depth / math.sqrt(config.num_hidden_layers)
        self.logit_divisor = config.hidden_size / config.dim_model_base

    def _w(self, name: str) -> torch.Tensor:
        return self.weights[name]

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor | None = None,
        past_key_values: list | None = None,
        return_dict: bool = True,
        use_cache: bool = True,
        **kwargs,
    ) -> SimpleNamespace:
        cfg = self.config
        if cache_position is None:
            cache_position = torch.arange(input_ids.shape[1])
        embed = self._w("model.embed_tokens.weight")
        h = F.embedding(input_ids, embed) * cfg.scale_emb

        new_cache = []
        for i in range(cfg.num_hidden_layers):
            p = f"model.layers.{i}"
            residual = h
            x = rms_norm_ref(
                h, self._w(f"{p}.input_layernorm.weight"), cfg.rms_norm_eps
            )
            attn, kv = attention_ref(
                x,
                self._w(f"{p}.self_attn.q_proj.weight"),
                self._w(f"{p}.self_attn.k_proj.weight"),
                self._w(f"{p}.self_attn.v_proj.weight"),
                self._w(f"{p}.self_attn.o_proj.weight"),
                cache_position,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.rope_theta,
                past_kv=None if past_key_values is None else past_key_values[i],
            )
            new_cache.append(kv)
            h = residual + attn * self.residual_scale

            residual = h
            x = rms_norm_ref(
                h, self._w(f"{p}.post_attention_layernorm.weight"), cfg.rms_norm_eps
            )
            x = mlp_ref(
                x,
                self._w(f"{p}.mlp.gate_proj.weight"),
                self._w(f"{p}.mlp.up_proj.weight"),
                self._w(f"{p}.mlp.down_proj.weight"),
            )
            h = residual + x * self.residual_scale

        h = rms_norm_ref(h, self._w("model.norm.weight"), cfg.rms_norm_eps)
        logits = F.linear(h / self.logit_divisor, embed).float()
        return SimpleNamespace(
            logits=logits, past_key_values=new_cache if use_cache else None
        )


def load_minicpm_reference(
    model_checkpoint: str, dtype: torch.dtype, config=None
) -> MiniCPMReference:
    """The ``model_loader`` of the goldens: build the reference in ``dtype``.

    The signature matches the ``model_loader`` argument of
    ``get_cached_reference_goldens``. The ``config`` argument is ignored,
    because the reference reads ``config.json`` itself.
    """
    ref_config = load_reference_config(model_checkpoint)
    reference = MiniCPMReference(
        ref_config, load_checkpoint_state(model_checkpoint), dtype
    )
    print(f"[minicpm] Loaded the torch reference, dtype={dtype}")
    return reference
