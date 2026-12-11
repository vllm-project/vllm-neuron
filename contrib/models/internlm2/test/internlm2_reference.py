# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Independent pure-torch InternLM2 reference for the golden logits.

The remote ``modeling_internlm2.py`` of the checkpoint does not build on
transformers 5.17: its ``_init_rope`` reads ``config.rope_scaling["type"]``,
and transformers 5 makes ``rope_scaling`` an alias of ``rope_parameters``,
which has no ``"type"`` key. This module is a transcription of the remote
forward pass in plain torch. It does not use the code in ``src/``. It reads
the original InternLM2 tensor names and applies the grouped ``wqkv`` layout
directly, as ``modeling_internlm2.py`` does::

    qkv = rearrange(qkv, "b q (h gs d) -> b q h gs d", gs=2 + groups, d=head_dim)
    q = qkv[..., :groups, :]    # query head = h * groups + g
    k = qkv[..., -2, :]
    v = qkv[..., -1, :]

The forward method has the call interface that
``vllm_neuron.accuracy.goldens.reference_logits`` uses (``cache_position``,
``past_key_values``, ``use_cache``, ``return_dict``), so
:func:`load_internlm2_reference` is a ``model_loader`` for
``get_cached_reference_goldens`` (FP32 greedy pass plus BF16 teacher forcing).

The numerics follow the remote code with eager attention: RMSNorm in FP32 and
cast back before the weight multiply, rotate-half RoPE with cos/sin computed
in FP32 and cast to the activation dtype, scores in the activation dtype with
an FP32 softmax, SwiGLU, and FP32 logits. ``test_reference_matches_remote_code``
compares it with the remote code on random weights.
"""

import json
import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Optional

import torch
import torch.nn.functional as F


@dataclass
class InternLM2RefConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: float
    torch_dtype: torch.dtype = torch.bfloat16

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_dict(cls, d: dict) -> "InternLM2RefConfig":
        dtype = d.get("torch_dtype") or d.get("dtype") or "bfloat16"
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        return cls(
            vocab_size=d["vocab_size"],
            hidden_size=d["hidden_size"],
            intermediate_size=d["intermediate_size"],
            num_hidden_layers=d["num_hidden_layers"],
            num_attention_heads=d["num_attention_heads"],
            num_key_value_heads=d.get("num_key_value_heads")
            or d["num_attention_heads"],
            rms_norm_eps=d.get("rms_norm_eps", 1e-6),
            rope_theta=float(d.get("rope_theta", 10000.0)),
            torch_dtype=dtype,
        )

    @classmethod
    def from_checkpoint(cls, checkpoint_dir: str) -> "InternLM2RefConfig":
        with open(os.path.join(checkpoint_dir, "config.json")) as f:
            return cls.from_dict(json.load(f))


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    xf = x.to(torch.float32)
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return weight * xf.to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class InternLM2Reference(torch.nn.Module):
    """Pure-torch InternLM2 causal LM with a list-of-tuples KV cache."""

    def __init__(self, config: InternLM2RefConfig, state: dict[str, torch.Tensor]):
        super().__init__()
        self.config = config
        self.w = state
        d = config.head_dim
        self.inv_freq = 1.0 / (
            config.rope_theta ** (torch.arange(0, d, 2, dtype=torch.int64).float() / d)
        )

    def _cos_sin(self, positions: torch.Tensor, dtype: torch.dtype):
        freqs = torch.outer(positions.to(torch.float32), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def _split_wqkv(self, qkv: torch.Tensor):
        cfg = self.config
        b, s, _ = qkv.shape
        groups = cfg.num_attention_heads // cfg.num_key_value_heads
        qkv = qkv.view(b, s, cfg.num_key_value_heads, groups + 2, cfg.head_dim)
        q = qkv[..., :groups, :].reshape(b, s, cfg.num_attention_heads, cfg.head_dim)
        k = qkv[..., -2, :]
        v = qkv[..., -1, :]
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    def _layer(self, i: int, h: torch.Tensor, cos, sin, past, start: int):
        cfg = self.config
        w = self.w
        p = f"model.layers.{i}."
        x = _rms_norm(h, w[p + "attention_norm.weight"], cfg.rms_norm_eps)
        q, k, v = self._split_wqkv(F.linear(x, w[p + "attention.wqkv.weight"]))
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        present = (k, v)

        groups = cfg.num_attention_heads // cfg.num_key_value_heads
        kr = k.repeat_interleave(groups, dim=1)
        vr = v.repeat_interleave(groups, dim=1)
        s_q, s_k = q.shape[2], kr.shape[2]
        scores = torch.matmul(q, kr.transpose(2, 3)) / (cfg.head_dim**0.5)
        q_pos = torch.arange(start, start + s_q).unsqueeze(1)
        k_pos = torch.arange(s_k).unsqueeze(0)
        scores = scores.masked_fill(k_pos > q_pos, torch.finfo(scores.dtype).min)
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        attn = torch.matmul(probs, vr).transpose(1, 2).reshape(h.shape)
        h = h + F.linear(attn, w[p + "attention.wo.weight"])

        x = _rms_norm(h, w[p + "ffn_norm.weight"], cfg.rms_norm_eps)
        gate = F.linear(x, w[p + "feed_forward.w1.weight"])
        up = F.linear(x, w[p + "feed_forward.w3.weight"])
        h = h + F.linear(F.silu(gate) * up, w[p + "feed_forward.w2.weight"])
        return h, present

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        cache_position: Optional[torch.Tensor] = None,
        past_key_values: Optional[list] = None,
        use_cache: bool = True,
        return_dict: bool = True,
        **_: Any,
    ) -> SimpleNamespace:
        del use_cache, return_dict
        w = self.w
        # ``past_key_values`` is None or an empty cache object on the first
        # call, and the list that this method returned on later calls.
        past = past_key_values if isinstance(past_key_values, list) else None
        start = 0 if not past else past[0][0].shape[2]
        if cache_position is None:
            cache_position = torch.arange(start, start + input_ids.shape[1])
        h = F.embedding(input_ids, w["model.tok_embeddings.weight"])
        cos, sin = self._cos_sin(cache_position, h.dtype)
        presents = []
        for i in range(self.config.num_hidden_layers):
            h, present = self._layer(i, h, cos, sin, past[i] if past else None, start)
            presents.append(present)
        h = _rms_norm(h, w["model.norm.weight"], self.config.rms_norm_eps)
        logits = F.linear(h, w["output.weight"]).float()
        return SimpleNamespace(logits=logits, past_key_values=presents)


def load_internlm2_state(checkpoint_dir: str, dtype: torch.dtype) -> dict:
    """Read the original InternLM2 tensors (``.bin`` or ``.safetensors``) in ``dtype``."""
    names = sorted(os.listdir(checkpoint_dir))
    state: dict[str, torch.Tensor] = {}
    st_files = [n for n in names if n.endswith(".safetensors")]
    if st_files:
        from safetensors.torch import load_file

        for n in st_files:
            state.update(load_file(os.path.join(checkpoint_dir, n)))
    else:
        for n in names:
            if n.startswith("pytorch_model") and n.endswith(".bin"):
                state.update(
                    torch.load(
                        os.path.join(checkpoint_dir, n),
                        map_location="cpu",
                        mmap=True,
                        weights_only=True,
                    )
                )
    if not state:
        raise FileNotFoundError(f"No InternLM2 weights are in {checkpoint_dir}.")
    return {
        k: v.to(dtype, copy=True)
        for k, v in state.items()
        if not k.endswith("rotary_emb.inv_freq")
    }


def load_internlm2_reference(
    model_checkpoint: str, dtype: torch.dtype, config: Any = None
) -> InternLM2Reference:
    """Golden ``model_loader``: build the reference model in ``dtype``."""
    del config
    cfg = InternLM2RefConfig.from_checkpoint(model_checkpoint)
    model = InternLM2Reference(cfg, load_internlm2_state(model_checkpoint, dtype))
    return model.eval()
