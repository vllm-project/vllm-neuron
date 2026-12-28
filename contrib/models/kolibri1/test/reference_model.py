# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Independent torch reference of Kolibri 1 for the goldens and the CPU tests.

The transformers 5.17 of the vLLM Neuron 0.32.0.1.3.0 image has no Kolibri 1
class, and the checkpoint has no remote code. This file is an independent
transcription of the Hugging Face Kolibri 1 modeling code in plain torch. It
does not import ``src/`` or any vLLM Neuron model code. It reads the
checkpoint with ``safetensors`` and dequantizes each block FP8 weight
(``weight * weight_scale_inv`` for each block, in float32) before it casts the
weight to the dtype of the pass, as transformers does when it dequantizes an
FP8 checkpoint.

Semantics, per layer:

- ``x + post_attn_norm(attn(input_layernorm(x)))``, then
  ``x + post_ffn_norm(moe(post_attention_layernorm(x)))``.
- Attention: Q/K/V projections, per-head Q/K RMSNorm, rotate-half RoPE on the
  sliding-window layers only (the full-attention layers have no positional
  encoding). A query at position ``p`` of a sliding-window layer sees the keys
  at positions ``p - sliding_window + 1`` to ``p``. The scores and the value
  sum run in the pass dtype, the softmax in float32.
- Router: float32 logits. The top-k selection uses ``logits + expert_bias``
  (the bias in float32). The weights are ``sigmoid(logits)`` of the selected
  experts, without a renormalization.
- MoE output: the routed SwiGLU experts plus the shared SwiGLU expert. Each
  expert output is scaled in float32 and added in the pass dtype.
- RMSNorm: normalize in float32, cast to the pass dtype, then multiply by the
  weight.
- Final norm, then the LM head in the ``head_dtype`` of the config (float32).

``load_kolibri1_reference`` has the ``model_loader`` signature of
``vllm_neuron.accuracy.get_cached_reference_goldens``. The model keeps the
routed-expert weights in the checkpoint files and reads only the selected
experts in each call, so the FP32 pass of the published checkpoint holds about
10 GB of dense weights in host memory.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F

_FP8_KEY_SUFFIX = "_scale_inv"


def _dtype(value, default=torch.float32) -> torch.dtype:
    if value is None:
        return default
    if isinstance(value, torch.dtype):
        return value
    return getattr(torch, str(value).replace("torch.", ""))


class _Checkpoint:
    """Lazy tensor access to a safetensors checkpoint directory."""

    def __init__(self, path: str):
        from safetensors import safe_open

        index = os.path.join(path, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index) as f:
                weight_map = json.load(f)["weight_map"]
        else:
            with safe_open(os.path.join(path, "model.safetensors"), "pt") as f:
                weight_map = {k: "model.safetensors" for k in f.keys()}
        self._files = {
            name: safe_open(os.path.join(path, name), "pt")
            for name in sorted(set(weight_map.values()))
        }
        self._weight_map = weight_map

    def __contains__(self, key: str) -> bool:
        return key in self._weight_map

    def get(self, key: str) -> torch.Tensor:
        return self._files[self._weight_map[key]].get_tensor(key)


class KVCache:
    """Key and value history of each layer, for greedy decode."""

    def __init__(self):
        self.k: dict[int, torch.Tensor] = {}
        self.v: dict[int, torch.Tensor] = {}
        self.positions: torch.Tensor | None = None

    def get_seq_length(self) -> int:
        return 0 if self.positions is None else int(self.positions.numel())


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def reference_router(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """The sigmoid router with a selection bias, in float32.

    Returns ``(topk_ids, topk_weights, gap)``: the selected experts of each
    token, their weights, and the smallest gap between the k-th and the
    (k+1)-th selection score of any token.
    """
    logits = x.to(torch.float32) @ weight.to(torch.float32).T
    scores = logits + bias.to(torch.float32)
    ordered = torch.topk(scores, min(top_k + 1, scores.shape[-1]), dim=-1).values
    gap = float("inf")
    if ordered.shape[-1] > top_k:
        gap = (ordered[:, top_k - 1] - ordered[:, top_k]).min().item()
    topk_ids = torch.topk(scores, top_k, dim=-1)[1]
    topk_weights = torch.sigmoid(logits.gather(1, topk_ids))
    if norm_topk_prob:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_ids, topk_weights, gap


class Kolibri1Reference(torch.nn.Module):
    """Kolibri 1 causal LM in plain torch, with every weight in one ``dtype``.

    ``forward`` takes the Hugging Face arguments that the golden generation
    uses (``input_ids`` of batch 1, ``cache_position``, ``past_key_values``)
    and returns an object with ``logits`` (float32, ``[1, T, vocab]``) and
    ``past_key_values``.

    Args:
        checkpoint_dir: A local checkpoint directory.
        dtype: The dtype of the weights and of the activations of the pass.
    """

    def __init__(self, checkpoint_dir: str, dtype: torch.dtype):
        super().__init__()
        with open(os.path.join(checkpoint_dir, "config.json")) as f:
            cfg = json.load(f)
        self.config = SimpleNamespace(**cfg)
        self.dtype = dtype
        self.head_dtype = _dtype(cfg.get("head_dtype"), dtype)
        quant = cfg.get("quantization_config") or {}
        self.block = tuple(quant.get("weight_block_size") or (128, 128))
        self.num_layers = cfg["num_hidden_layers"]
        self.n_q = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]
        self.head_dim = cfg.get("head_dim") or cfg["hidden_size"] // self.n_q
        self.eps = cfg["rms_norm_eps"]
        self.top_k = cfg["num_experts_per_tok"]
        self.norm_topk_prob = cfg.get("norm_topk_prob", False)
        self.window = cfg.get("sliding_window")
        self.layer_types = cfg["layer_types"]
        rope = cfg.get("rope_parameters") or {}
        theta = rope.get("rope_theta", cfg.get("rope_theta", 10000.0))
        self.inv_freq = 1.0 / (
            theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self._ckpt = _Checkpoint(checkpoint_dir)
        self._dense: dict[str, torch.Tensor] = {}
        # The smallest gap between the k-th and the (k+1)-th selection score
        # (``logits + expert_bias``) of any token and layer since the last
        # reset. A small gap means that a rounding difference can change the
        # selected experts.
        self.min_router_gap = float("inf")

    # ── Weights ──────────────────────────────────────────────────────────

    def _read(self, key: str, dtype: torch.dtype) -> torch.Tensor:
        weight = self._ckpt.get(key)
        scale_key = key + _FP8_KEY_SUFFIX
        if scale_key in self._ckpt:
            bn, bk = self.block
            s = self._ckpt.get(scale_key).to(torch.float32)
            s = s.repeat_interleave(bn, dim=0).repeat_interleave(bk, dim=1)
            rows, cols = weight.shape
            weight = weight.to(torch.float32) * s[:rows, :cols]
        return weight.to(torch.float32).to(dtype)

    def dense(self, key: str, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Return one non-expert weight. Keep it for the next call."""
        dtype = dtype or self.dtype
        cache_key = f"{key}:{dtype}"
        if cache_key not in self._dense:
            self._dense[cache_key] = self._read(key, dtype)
        return self._dense[cache_key]

    # ── Blocks ───────────────────────────────────────────────────────────

    def _rms_norm(self, x: torch.Tensor, key: str) -> torch.Tensor:
        xf = x.to(torch.float32)
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.dense(key) * xf.to(x.dtype)

    def _attention(
        self,
        layer: int,
        x: torch.Tensor,
        positions: torch.Tensor,
        cache: KVCache | None,
    ) -> torch.Tensor:
        p = f"model.layers.{layer}.self_attn."
        T, hd = x.shape[0], self.head_dim
        q = (x @ self.dense(p + "q_proj.weight").T).view(T, self.n_q, hd)
        k = (x @ self.dense(p + "k_proj.weight").T).view(T, self.n_kv, hd)
        v = (x @ self.dense(p + "v_proj.weight").T).view(T, self.n_kv, hd)
        q = self._rms_norm(q, p + "q_norm.weight")
        k = self._rms_norm(k, p + "k_norm.weight")
        sliding = self.layer_types[layer] == "sliding_attention"
        if sliding:
            freqs = positions.to(torch.float32)[:, None] * self.inv_freq[None, :]
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos().to(x.dtype)[:, None, :]
            sin = emb.sin().to(x.dtype)[:, None, :]
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin

        k_positions = positions
        if cache is not None:
            if layer in cache.k:
                k = torch.cat((cache.k[layer], k), dim=0)
                v = torch.cat((cache.v[layer], v), dim=0)
                k_positions = torch.cat((cache.positions, positions))
            cache.k[layer] = k
            cache.v[layer] = v

        group = self.n_q // self.n_kv
        k_rep = k.repeat_interleave(group, dim=1)
        v_rep = v.repeat_interleave(group, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q, k_rep) * (hd**-0.5)
        diff = positions[:, None] - k_positions[None, :]
        allowed = diff >= 0
        if sliding:
            allowed &= diff < self.window
        scores = scores.masked_fill(~allowed[None], torch.finfo(scores.dtype).min)
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(x.dtype)
        out = torch.einsum("hqk,khd->qhd", probs, v_rep).reshape(T, self.n_q * hd)
        return out @ self.dense(p + "o_proj.weight").T

    def _swiglu(self, x: torch.Tensor, base: str, cached: bool) -> torch.Tensor:
        get = self.dense if cached else (lambda key: self._read(key, self.dtype))
        gate = get(f"{base}.gate_proj.weight")
        up = get(f"{base}.up_proj.weight")
        down = get(f"{base}.down_proj.weight")
        return (F.silu(x @ gate.T) * (x @ up.T)) @ down.T

    def _moe(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        p = f"model.layers.{layer}."
        topk_ids, topk_weights, gap = reference_router(
            x,
            self.dense(p + "mlp.gate.weight", torch.float32),
            self.dense(p + "moe.router.expert_bias", torch.float32),
            self.top_k,
            self.norm_topk_prob,
        )
        self.min_router_gap = min(self.min_router_gap, gap)
        routed = torch.zeros_like(x)
        for e in torch.unique(topk_ids).tolist():
            tok, slot = (topk_ids == e).nonzero(as_tuple=True)
            y = self._swiglu(x[tok], f"{p}mlp.experts.{e}", cached=False)
            y = y * topk_weights[tok, slot, None]
            routed.index_add_(0, tok, y.to(routed.dtype))
        return routed + self._swiglu(x, f"{p}mlp.shared_experts", cached=True)

    # ── Model ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def logits(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        cache: KVCache | None = None,
    ) -> torch.Tensor:
        """Return the float32 logits ``[T, vocab]`` for the tokens ``input_ids``."""
        x = self.dense("model.embed_tokens.weight")[input_ids]
        for layer in range(self.num_layers):
            p = f"model.layers.{layer}."
            h = self._rms_norm(x, p + "input_layernorm.weight")
            h = self._attention(layer, h, positions, cache)
            x = x + self._rms_norm(h, p + "post_attn_norm.weight")
            h = self._rms_norm(x, p + "post_attention_layernorm.weight")
            h = self._moe(layer, h)
            x = x + self._rms_norm(h, p + "post_ffn_norm.weight")
        if cache is not None:
            cache.positions = (
                positions
                if cache.positions is None
                else torch.cat((cache.positions, positions))
            )
        x = self._rms_norm(x, "model.norm.weight")
        head = self.dense("lm_head.weight", self.head_dtype)
        return (x.to(self.head_dtype) @ head.T).to(torch.float32)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: KVCache | None = None,
        cache_position: torch.Tensor | None = None,
        use_cache: bool = True,
        return_dict: bool = True,
        **kwargs,
    ):
        if input_ids.dim() != 2 or input_ids.shape[0] != 1:
            raise ValueError(
                f"The reference runs batch 1, got input_ids of shape "
                f"{tuple(input_ids.shape)}."
            )
        cache = past_key_values
        if cache is None and use_cache:
            cache = KVCache()
        if cache_position is None:
            start = cache.get_seq_length() if cache is not None else 0
            cache_position = torch.arange(start, start + input_ids.shape[1])
        logits = self.logits(input_ids[0], cache_position.to(torch.long), cache)
        return SimpleNamespace(logits=logits.unsqueeze(0), past_key_values=cache)

    def teacher_forced(self, prompt: list[int], tokens: list[int]) -> torch.Tensor:
        """Return the logits ``[len(tokens), vocab]`` that select each of ``tokens``.

        One forward pass over ``prompt + tokens[:-1]``. Row ``i`` is the
        logits at the position before ``tokens[i]``.
        """
        ids = torch.tensor(prompt + tokens[:-1], dtype=torch.long)
        logits = self.logits(ids, torch.arange(ids.numel()))
        return logits[len(prompt) - 1 :]


def load_kolibri1_reference(
    model_checkpoint: str, dtype: torch.dtype, config=None
) -> Kolibri1Reference:
    """Load the reference, with the ``model_loader`` signature of the goldens.

    ``config`` is not used: the reference reads ``config.json`` of the
    checkpoint itself.
    """
    del config
    return Kolibri1Reference(model_checkpoint, dtype)
