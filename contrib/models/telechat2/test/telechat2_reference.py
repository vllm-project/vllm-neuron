# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Independent TeleChat2 reference for the logit goldens and the CPU tests.

The checkpoint's modeling code (``modeling_telechat2.py``, remote code)
cannot run as a bfloat16 CPU reference:

  - ``RotaryEmbedding.__init__`` calls ``.cuda()``.
  - The attention class asserts that ``flash_attn`` is installed.
  - The cos/sin cache is float16. A bfloat16 query times a float16 cos gives a
    float32 query, and the next bmm with the bfloat16 value fails.

This module implements the same math in plain torch, from the checkpoint
tensors. It does not import the remote code or the code in ``src/``.

Numerics:

  - float32 pass: every operation is in float32. The cos/sin values are
    rounded to float16 first, as in the HF code. This is the HF float32
    forward.
  - bfloat16 pass: the weights and the activations are bfloat16. RoPE runs in
    float32, and the result is cast to bfloat16. The softmax runs in float32.
    The HF bfloat16 forward cannot run (see above), so this pass defines that
    step.

``test/unit/test_reference.py`` compares the float32 pass with the remote
code on a tiny random config.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import torch
from safetensors import safe_open


def read_config(checkpoint: str) -> dict:
    """Read config.json and return the fields that the reference uses."""
    with open(os.path.join(checkpoint, "config.json")) as f:
        raw = json.load(f)
    return normalize_config(raw)


def normalize_config(raw: dict) -> dict:
    """Map the Megatron-style TeleChat2 fields to the reference names."""
    n_head = raw["n_head"]
    hidden = raw["hidden_size"]
    return {
        "hidden_size": hidden,
        "num_layers": raw["n_layer"],
        "num_heads": n_head,
        "num_kv_heads": raw.get("num_key_value_heads") or n_head,
        "head_dim": hidden // n_head,
        "intermediate_size": raw["ffn_hidden_size"],
        "vocab_size": raw["vocab_size"],
        "eps": raw.get("layer_norm_epsilon", 1e-5),
        "rope_base": 10000.0,
        "training_seqlen": raw.get("training_seqlen", 8192),
    }


def checkpoint_key_index(checkpoint: str) -> dict[str, str]:
    """Return a map from each tensor key to its safetensors file.

    The TeleChat2-35B checkpoint has 8 safetensors shards and no safetensors
    index file, so read the header of each shard.
    """
    index = {}
    for name in sorted(os.listdir(checkpoint)):
        if not name.endswith(".safetensors"):
            continue
        path = os.path.join(checkpoint, name)
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                index[key] = path
    return index


# -- Math --------------------------------------------------------------------


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """TeleChat2 RMSNorm: float32 variance, cast, then multiply the gamma."""
    input_dtype = x.dtype
    h = x.to(torch.float32)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return weight * h.to(input_dtype)


def rope_cos_sin(
    positions: torch.Tensor, head_dim: int, base: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return float32 cos/sin ``[T, head_dim]`` with the HF float16 rounding."""
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    freqs = positions.to(torch.float32)[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(torch.float16).to(torch.float32)
    sin = emb.sin().to(torch.float16).to(torch.float32)
    return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    """Apply rotate_half RoPE in float32. ``x`` is ``[heads, T, D]``."""
    xf = x.to(torch.float32)
    return (xf * cos + _rotate_half(xf) * sin).to(out_dtype)


def split_key_value(
    kv: torch.Tensor, num_kv_heads: int, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split the output of ``key_value`` into K and V, as the HF code does.

    ``kv`` is ``[T, num_kv_heads * 2 * head_dim]``. For each head, the first
    ``head_dim`` values are K and the next ``head_dim`` values are V.
    Returns K and V as ``[num_kv_heads, T, head_dim]``.
    """
    t = kv.shape[0]
    kv = kv.view(t, num_kv_heads, 2 * head_dim)
    k = kv[..., :head_dim].transpose(0, 1)
    v = kv[..., head_dim:].transpose(0, 1)
    return k, v


def attention(
    x: torch.Tensor,
    weights: dict,
    cfg: dict,
    positions: torch.Tensor,
    past: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """TeleChat2 self-attention for one sequence.

    Args:
        x: Normalized hidden states ``[T, H]``.
        weights: ``query``, ``key_value``, ``dense``, ``dense_bias`` tensors in
            the HF ``[out, in]`` layout.
        cfg: Output of :func:`normalize_config`.
        positions: Absolute positions ``[T]``.
        past: The rotated K and V of the earlier tokens, ``[kv, P, D]`` each.

    Returns:
        The attention output ``[T, H]`` and the new (K, V) cache.
    """
    dtype = x.dtype
    t = x.shape[0]
    nh, nkv, hd = cfg["num_heads"], cfg["num_kv_heads"], cfg["head_dim"]

    q = (x @ weights["query"].T).view(t, nh, hd).transpose(0, 1)
    k, v = split_key_value(x @ weights["key_value"].T, nkv, hd)

    cos, sin = rope_cos_sin(positions, hd, cfg["rope_base"])
    q = apply_rope(q, cos, sin, dtype)
    k = apply_rope(k, cos, sin, dtype)

    if past is not None:
        k = torch.cat([past[0], k], dim=1)
        v = torch.cat([past[1], v], dim=1)
    new_past = (k, v)

    groups = nh // nkv
    k_full = k.repeat_interleave(groups, dim=0)
    v_full = v.repeat_interleave(groups, dim=0)

    s_total = k_full.shape[1]
    scores = (q @ k_full.transpose(1, 2)).to(torch.float32) * (hd**-0.5)
    # Causal mask with absolute positions: query i sees key j if j <= pos_i.
    key_pos = torch.arange(s_total)
    query_pos = positions.to(torch.long)
    mask = key_pos[None, :] > query_pos[:, None]
    scores = scores.masked_fill(mask[None], float("-inf"))
    probs = torch.softmax(scores, dim=-1).to(dtype)
    out = (probs @ v_full).transpose(0, 1).reshape(t, nh * hd)

    out = out @ weights["dense"].T + weights["dense_bias"]
    return out, new_past


def mlp(x: torch.Tensor, weights: dict) -> torch.Tensor:
    """TeleChat2 MLP: ``down(silu(gate(x)) * up(x)) + down_bias``."""
    gate = x @ weights["gate"].T
    up = x @ weights["up"].T
    return (torch.nn.functional.silu(gate) * up) @ weights["down"].T + weights[
        "down_bias"
    ]


# -- Model -------------------------------------------------------------------


def layer_weight_keys(i: int) -> dict[str, str]:
    """Return the reference weight name -> checkpoint key map of layer ``i``."""
    p = f"transformer.h.{i}"
    return {
        "input_norm": f"{p}.input_layernorm.weight",
        "post_norm": f"{p}.post_attention_layernorm.weight",
        "query": f"{p}.self_attention.query.weight",
        "key_value": f"{p}.self_attention.key_value.weight",
        "dense": f"{p}.self_attention.dense.weight",
        "dense_bias": f"{p}.self_attention.dense.bias",
        "gate": f"{p}.mlp.gate_proj.weight",
        "up": f"{p}.mlp.up_proj.weight",
        "down": f"{p}.mlp.down_proj.weight",
        "down_bias": f"{p}.mlp.down_proj.bias",
    }


GLOBAL_KEYS = {
    "embed": "transformer.word_embeddings.weight",
    "final_norm": "transformer.ln_f.weight",
    "lm_head": "lm_head.weight",
}


class TeleChat2Reference:
    """Plain-torch TeleChat2 causal LM with an HF-like call interface.

    The ``__call__`` signature matches what
    ``vllm_neuron.accuracy.goldens.reference_logits`` uses:
    ``model(input_ids, past_key_values=..., cache_position=..., return_dict=True,
    use_cache=True)``. Only batch size 1 is supported.
    """

    def __init__(self, cfg: dict, tensors: dict, dtype: torch.dtype):
        self.cfg = cfg
        self.dtype = dtype
        self.config = SimpleNamespace(num_hidden_layers=cfg["num_layers"])
        self.globals = {
            name: tensors[key].to(dtype) for name, key in GLOBAL_KEYS.items()
        }
        self.layers = []
        for i in range(cfg["num_layers"]):
            self.layers.append(
                {
                    name: tensors[key].to(dtype)
                    for name, key in layer_weight_keys(i).items()
                }
            )

    @classmethod
    def from_checkpoint(
        cls, checkpoint: str, dtype: torch.dtype
    ) -> "TeleChat2Reference":
        cfg = read_config(checkpoint)
        index = checkpoint_key_index(checkpoint)
        wanted = list(GLOBAL_KEYS.values())
        for i in range(cfg["num_layers"]):
            wanted.extend(layer_weight_keys(i).values())
        missing = [k for k in wanted if k not in index]
        if missing:
            raise KeyError(
                f"The checkpoint does not have {len(missing)} expected keys, "
                f"for example {missing[:3]}."
            )
        by_file: dict[str, list[str]] = {}
        for key in wanted:
            by_file.setdefault(index[key], []).append(key)
        tensors = {}
        for path, keys in by_file.items():
            with safe_open(path, framework="pt") as f:
                for key in keys:
                    # Convert per tensor to keep the peak memory low.
                    tensors[key] = f.get_tensor(key).to(dtype)
        return cls(cfg, tensors, dtype)

    def eval(self) -> "TeleChat2Reference":
        return self

    @torch.inference_mode()
    def __call__(
        self,
        input_ids: torch.Tensor,
        past_key_values: list | None = None,
        cache_position: torch.Tensor | None = None,
        return_dict: bool = True,
        use_cache: bool = True,
        **_unused,
    ) -> SimpleNamespace:
        assert input_ids.shape[0] == 1, "The reference supports batch size 1 only"
        ids = input_ids[0]
        past_len = 0 if past_key_values is None else past_key_values[0][0].shape[1]
        if cache_position is None:
            cache_position = torch.arange(past_len, past_len + ids.shape[0])
        positions = cache_position.to(torch.long)

        cfg = self.cfg
        x = self.globals["embed"][ids]
        presents = []
        for i, w in enumerate(self.layers):
            past = None if past_key_values is None else past_key_values[i]
            h = rms_norm(x, w["input_norm"], cfg["eps"])
            attn_out, present = attention(h, w, cfg, positions, past)
            x = x + attn_out
            h = rms_norm(x, w["post_norm"], cfg["eps"])
            x = x + mlp(h, w)
            presents.append(present)
        x = rms_norm(x, self.globals["final_norm"], cfg["eps"])
        logits = (x @ self.globals["lm_head"].T).to(torch.float32)
        return SimpleNamespace(
            logits=logits.unsqueeze(0),
            past_key_values=presents if use_cache else None,
        )


def load_reference(
    model_checkpoint: str, dtype: torch.dtype, config=None
) -> TeleChat2Reference:
    """``model_loader`` for ``get_goldens_with_cache``. ``config`` is unused."""
    return TeleChat2Reference.from_checkpoint(model_checkpoint, dtype)
