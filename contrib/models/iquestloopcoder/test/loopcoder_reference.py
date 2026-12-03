# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Independent PyTorch reference for IQuest Loop Coder.

This module does not import ``src/``. It reads the checkpoint with safetensors
and computes the model with plain tensor operations.

The semantics follow the vLLM model
(``vllm/model_executor/models/iquest_loopcoder.py``):

- Loop 0 is causal GQA attention. It fills the shared K/V of each layer.
- Loop 1 mixes a global attention over the loop-0 K/V of the same layer with a
  local attention over the loop-1 K/V of the keys in ``[t - W + 1, t]``.
  ``out = global * g + local * (1 - g)`` with ``g = sigmoid(q_rot . w_h + b_h)``.
- The final norm runs one time, after loop 1.

The numerics follow the HF remote-code file of the checkpoint: RMSNorm and
softmax in FP32, then a cast to the model dtype; the gate and the mix in the
model dtype.

The HF remote-code file differs in its prefill (a call with more than one new
token): it reshapes the mixed loop-1 output without a head transpose, and its
loop-1 window keeps only the last 64 prompt tokens. A call with one new token
does not reach either difference, so the unit test
``test_reference_matches_remote_code_token_by_token`` checks this reference
against the remote code one token at a time. See ``src/README.md``.

``loopcoder_reference_loader`` is the ``model_loader`` that
``vllm_neuron.accuracy.get_cached_reference_goldens`` calls: it returns a
module with the HuggingFace causal-LM call convention that the golden
generator uses (``input_ids``, ``past_key_values``, ``cache_position``,
``use_cache``, ``return_dict``).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from types import SimpleNamespace

import torch
from safetensors import safe_open
from torch import nn


def load_checkpoint_tensors(
    checkpoint_dir: str, keys=None, dtype: torch.dtype | None = None
) -> dict[str, torch.Tensor]:
    """Read checkpoint tensors through ``model.safetensors.index.json``.

    Args:
        checkpoint_dir: The local checkpoint directory.
        keys: The keys to read. ``None`` reads all keys.
        dtype: The output dtype. ``None`` keeps the stored dtype.
    """
    with open(os.path.join(checkpoint_dir, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    wanted = set(weight_map) if keys is None else set(keys)
    unknown = wanted - set(weight_map)
    if unknown:
        raise KeyError(f"Keys are not in the checkpoint index: {sorted(unknown)[:5]}")
    by_file: dict[str, list[str]] = {}
    for key in wanted:
        by_file.setdefault(weight_map[key], []).append(key)
    out = {}
    for file_name, file_keys in sorted(by_file.items()):
        with safe_open(
            os.path.join(checkpoint_dir, file_name), framework="pt", device="cpu"
        ) as f:
            for key in file_keys:
                t = f.get_tensor(key)
                out[key] = t.to(dtype) if dtype is not None else t
    return out


# -----------------------------------------------------------------------------
# Operations. All operations use one sequence, without a batch dimension.
# -----------------------------------------------------------------------------


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return weight * xf.to(x.dtype)


def rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float, dtype):
    """Return cos and sin with shape ``[T, head_dim]``."""
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim)
    )
    freqs = positions.float()[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


def project_qkv(x, wq, wk, wv, cos, sin, head_dim):
    """Return rotated q ``[Nq, T, D]``, rotated k and v ``[Nkv, T, D]``."""
    t = x.shape[0]
    q = (x @ wq.T).view(t, -1, head_dim).transpose(0, 1)
    k = (x @ wk.T).view(t, -1, head_dim).transpose(0, 1)
    v = (x @ wv.T).view(t, -1, head_dim).transpose(0, 1)
    return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v


def attend(q, k, v, allowed: torch.Tensor, scale: float) -> torch.Tensor:
    """Eager GQA attention. ``allowed`` is a bool ``[Tq, Tk]`` mask.

    Returns ``[Nq, Tq, D]``.
    """
    rep = q.shape[0] // k.shape[0]
    k = k.repeat_interleave(rep, dim=0)
    v = v.repeat_interleave(rep, dim=0)
    scores = torch.matmul(q, k.transpose(1, 2)) * scale
    bias = torch.zeros(allowed.shape, dtype=scores.dtype)
    bias.masked_fill_(~allowed, torch.finfo(scores.dtype).min)
    probs = torch.softmax(scores + bias, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(probs, v)


def loop_gate(q_rot: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor):
    """Return the gate ``[Nq, T, 1]`` in the model dtype."""
    logits = torch.einsum("htd,hd->ht", q_rot, weight) + bias[:, None]
    return torch.sigmoid(logits).unsqueeze(-1)


def mix_heads(attn: torch.Tensor) -> torch.Tensor:
    """``[Nq, T, D]`` -> ``[T, Nq * D]`` with the per-head layout."""
    return attn.transpose(0, 1).reshape(attn.shape[1], -1)


def mlp(x, w_gate, w_up, w_down):
    return (torch.nn.functional.silu(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T


def global_mask(q_pos: torch.Tensor, k_len: int) -> torch.Tensor:
    return torch.arange(k_len)[None, :] <= q_pos[:, None]


def window_mask(q_pos: torch.Tensor, k_len: int, window: int) -> torch.Tensor:
    k_pos = torch.arange(k_len)[None, :]
    return (k_pos <= q_pos[:, None]) & (k_pos > q_pos[:, None] - window)


# -----------------------------------------------------------------------------
# Full model
# -----------------------------------------------------------------------------


@dataclass
class ReferenceConfig:
    """The fields of ``config.json`` that the reference and the goldens read.

    ``get_cached_reference_goldens`` reads ``torch_dtype`` (the target dtype
    of the second golden pass) from its ``model_config`` argument.
    """

    vocab_size: int
    num_hidden_layers: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    loop_window_size: int
    torch_dtype: torch.dtype = torch.bfloat16

    @classmethod
    def from_checkpoint(cls, checkpoint_dir: str) -> ReferenceConfig:
        with open(os.path.join(checkpoint_dir, "config.json")) as f:
            cfg = json.load(f)
        if cfg.get("loop_num", 2) != 2:
            raise ValueError("The reference supports loop_num=2 only.")
        head_dim = (
            cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
        )
        return cls(
            vocab_size=cfg["vocab_size"],
            num_hidden_layers=cfg["num_hidden_layers"],
            head_dim=head_dim,
            rms_norm_eps=cfg["rms_norm_eps"],
            rope_theta=float(cfg.get("rope_theta", 500000.0)),
            loop_window_size=cfg["loop_window_size"],
            torch_dtype=getattr(torch, cfg.get("torch_dtype", "bfloat16")),
        )


@dataclass
class LoopCoderCache:
    """K/V of the tokens seen so far. Each entry is ``[Nkv, T, D]``."""

    shared_k: list = field(default_factory=list)
    shared_v: list = field(default_factory=list)
    local_k: list = field(default_factory=list)
    local_v: list = field(default_factory=list)
    length: int = 0

    @staticmethod
    def _append(cache: list, i: int, value: torch.Tensor) -> torch.Tensor:
        if len(cache) <= i:
            cache.append(value)
        else:
            cache[i] = torch.cat([cache[i], value], dim=1)
        return cache[i]


class LoopCoderReferenceForCausalLM(nn.Module):
    """Full IQuest Loop Coder reference with the HF causal-LM call convention.

    Args:
        config: The reference config.
        weights: The checkpoint tensors with HF key names, in ``dtype``.
        dtype: The compute dtype, for example ``torch.float32``.
    """

    def __init__(self, config: ReferenceConfig, weights: dict, dtype: torch.dtype):
        super().__init__()
        self.config = config
        self.w = weights
        self.dtype = dtype
        self.scale = config.head_dim**-0.5

    @torch.no_grad()
    def step(self, token_ids: list[int], cache: LoopCoderCache) -> torch.Tensor:
        """Run the tokens after the cached ones. Return the hidden states ``[T, H]``."""
        cfg, w = self.config, self.w
        start = cache.length
        n = len(token_ids)
        positions = torch.arange(start, start + n)
        cos, sin = rope_cos_sin(positions, cfg.head_dim, cfg.rope_theta, self.dtype)
        total = start + n
        g_mask = global_mask(positions, total)
        l_mask = window_mask(positions, total, cfg.loop_window_size)

        h = w["model.embed_tokens.weight"][torch.tensor(token_ids)]
        for loop_idx in (0, 1):
            for i in range(cfg.num_hidden_layers):
                p = f"model.layers.{i}"
                residual = h
                x = rms_norm(h, w[f"{p}.input_layernorm.weight"], cfg.rms_norm_eps)
                q, k, v = project_qkv(
                    x,
                    w[f"{p}.self_attn.q_proj.weight"],
                    w[f"{p}.self_attn.k_proj.weight"],
                    w[f"{p}.self_attn.v_proj.weight"],
                    cos,
                    sin,
                    cfg.head_dim,
                )
                if loop_idx == 0:
                    ks = cache._append(cache.shared_k, i, k)
                    vs = cache._append(cache.shared_v, i, v)
                    attn = attend(q, ks, vs, g_mask, self.scale)
                else:
                    kl = cache._append(cache.local_k, i, k)
                    vl = cache._append(cache.local_v, i, v)
                    a_global = attend(
                        q, cache.shared_k[i], cache.shared_v[i], g_mask, self.scale
                    )
                    a_local = attend(q, kl, vl, l_mask, self.scale)
                    g = loop_gate(
                        q,
                        w[f"model.gate_projections.{i}.weight"],
                        w[f"model.gate_projections.{i}.bias"],
                    )
                    attn = a_global * g + a_local * (1 - g)
                h = residual + mix_heads(attn) @ w[f"{p}.self_attn.o_proj.weight"].T
                residual = h
                x = rms_norm(
                    h, w[f"{p}.post_attention_layernorm.weight"], cfg.rms_norm_eps
                )
                h = residual + mlp(
                    x,
                    w[f"{p}.mlp.gate_proj.weight"],
                    w[f"{p}.mlp.up_proj.weight"],
                    w[f"{p}.mlp.down_proj.weight"],
                )
        cache.length = total
        return rms_norm(h, w["model.norm.weight"], cfg.rms_norm_eps)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Return the logits ``[T, V]`` in the compute dtype."""
        return hidden @ self.w["lm_head.weight"].T

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: LoopCoderCache | None = None,
        cache_position: torch.Tensor | None = None,
        use_cache: bool = True,
        return_dict: bool = True,
        all_positions: bool = False,
    ) -> SimpleNamespace:
        """Run the new tokens of one sequence.

        Args:
            input_ids: ``[1, T]`` token ids after the cached ones.
            past_key_values: The cache of an earlier call, or None for a new
                sequence.
            cache_position: The positions of the new tokens. When given, they
                must follow the cached tokens.
            use_cache: Accepted for the HF call convention. The cache is
                always returned.
            return_dict: Accepted for the HF call convention.
            all_positions: Return the logits of every new token. The default
                returns the last one only, which is the row the golden
                generator reads (``logits[:, -1, :]``).

        Returns:
            ``SimpleNamespace(logits=[1, T or 1, V], past_key_values=cache)``.
        """
        if input_ids.dim() != 2 or input_ids.shape[0] != 1:
            raise ValueError(
                f"The reference runs one sequence at a time. input_ids has the "
                f"shape {tuple(input_ids.shape)}; it needs [1, T]."
            )
        cache = past_key_values if past_key_values is not None else LoopCoderCache()
        if cache_position is not None and int(cache_position[0]) != cache.length:
            raise ValueError(
                f"cache_position starts at {int(cache_position[0])}, but the cache "
                f"holds {cache.length} tokens."
            )
        hidden = self.step(input_ids[0].tolist(), cache)
        if not all_positions:
            hidden = hidden[-1:]
        return SimpleNamespace(
            logits=self.logits(hidden).unsqueeze(0), past_key_values=cache
        )


def loopcoder_reference_loader(
    model_checkpoint: str, dtype: torch.dtype, config=None
) -> LoopCoderReferenceForCausalLM:
    """Load the full reference model on CPU in ``dtype``.

    This is the ``model_loader`` for ``get_cached_reference_goldens``. It is
    called once for FP32 and then once for BF16, and the golden generator
    frees the FP32 model before it loads the BF16 one.

    Args:
        model_checkpoint: Local checkpoint directory.
        dtype: The compute dtype of the returned model.
        config: A ``ReferenceConfig``. If None, it is read from the checkpoint.
    """
    if not isinstance(config, ReferenceConfig):
        config = ReferenceConfig.from_checkpoint(model_checkpoint)
    weights = load_checkpoint_tensors(model_checkpoint, dtype=dtype)
    print(f"[iquestloopcoder] Loaded the reference model, dtype={dtype}")
    return LoopCoderReferenceForCausalLM(config, weights, dtype)
