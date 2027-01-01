# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Shared layers of DeepSeek-V4-Flash.

This module has the RMS norms, the interleaved partial rotary embedding, the
manifold-constrained hyper-connection (mHC) and the final hyper head. Every
rank keeps a full copy of these weights.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import DeepseekV4FlashConfig, YarnParams


def _fp32_param(*shape: int) -> nn.Parameter:
    return nn.Parameter(torch.empty(*shape, dtype=torch.float32), requires_grad=False)


def unweighted_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Normalize ``x`` by its root mean square, with no weight.

    The scale factor is computed in fp32 and cast to the dtype of ``x``.

    Example:
        >>> y = unweighted_rms_norm(torch.randn(2, 8), 1e-6)
    """
    rms = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    return x * rms.to(x.dtype)


class RMSNorm(nn.Module):
    """RMS norm with an fp32 weight. The output dtype is ``out_dtype``."""

    def __init__(self, size: int, eps: float, out_dtype: torch.dtype):
        super().__init__()
        self.weight = _fp32_param(size)
        self.eps = eps
        self.out_dtype = out_dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        y = self.weight.float() * xf.to(x.dtype).float()
        return y.to(self.out_dtype)


def default_inv_freq(dim: int, theta: float) -> list[float]:
    """Return the inverse frequencies of the plain rotary embedding.

    Example:
        >>> len(default_inv_freq(64, 10000.0))
        32
    """
    # Use the CPU device. A model built under ``torch.device("meta")`` cannot
    # read the values of a meta tensor.
    exponent = torch.arange(0, dim, 2, dtype=torch.float, device="cpu") / dim
    return (1.0 / (theta**exponent)).tolist()


def yarn_inv_freq(dim: int, p: YarnParams) -> list[float]:
    """Return the YaRN inverse frequencies of the compress rotary embedding.

    The attention factor is 1.0, so cos and sin get no extra scale.

    Example:
        >>> len(yarn_inv_freq(64, YarnParams()))
        32
    """
    pos_freqs = p.theta ** (torch.arange(0, dim, 2, device="cpu").float() / dim)
    extra = 1.0 / pos_freqs
    inter = 1.0 / (p.factor * pos_freqs)

    def corr(rot: float) -> float:
        orig = p.original_max_position_embeddings
        return dim * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(p.theta))

    low = max(math.floor(corr(p.beta_fast)), 0)
    high = min(math.ceil(corr(p.beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    idx = torch.arange(dim // 2, dtype=torch.float32, device="cpu")
    ramp = torch.clamp((idx - low) / (high - low), 0, 1)
    keep = 1 - ramp
    return (inter * (1 - keep) + extra * keep).tolist()


def rope_cos_sin(
    positions: torch.Tensor, inv_freq: list[float], dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cos and sin of shape ``[*positions.shape, 2 * len(inv_freq)]``.

    Each frequency repeats two times, for the interleaved channel pairs.

    Example:
        >>> cos, sin = rope_cos_sin(torch.arange(4), [1.0, 0.5], torch.bfloat16)
    """
    # Build each value with ``torch.full``. ``torch.tensor`` of a Python list
    # fails in a Dynamo trace on the meta device.
    inv = torch.stack(
        [
            torch.full((), v, dtype=torch.float32, device=positions.device)
            for v in inv_freq
        ]
    )
    freqs = positions.float().unsqueeze(-1) * inv
    cos = freqs.cos().to(dtype).repeat_interleave(2, dim=-1)
    sin = freqs.sin().to(dtype).repeat_interleave(2, dim=-1)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the trailing ``cos.shape[-1]`` channels of ``x`` in fp32.

    ``cos`` and ``sin`` must broadcast against the trailing slice of ``x``.

    Example:
        >>> y = apply_rope(torch.randn(4, 512), cos, sin)
    """
    rd = cos.shape[-1]
    nope, rope = x[..., :-rd], x[..., -rd:]
    pairs = rope.unflatten(-1, (rd // 2, 2))
    rotated_half = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
    out = rope.float() * cos.float() + rotated_half.float() * sin.float()
    return torch.cat([nope, out.to(x.dtype)], dim=-1)


class RotaryTables:
    """Hold the ``main`` and ``compress`` inverse frequencies.

    Example:
        >>> tables = RotaryTables(cfg)
        >>> cos, sin = tables.cos_sin("compress", positions, torch.bfloat16)
    """

    def __init__(self, cfg: DeepseekV4FlashConfig):
        dim = cfg.qk_rope_head_dim
        self.inv = {
            "main": default_inv_freq(dim, cfg.rope_theta),
            "compress": yarn_inv_freq(dim, cfg.yarn),
        }

    def cos_sin(
        self, kind: str, positions: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return rope_cos_sin(positions, self.inv[kind], dtype)


class HyperConnection(nn.Module):
    """Manifold-constrained hyper-connection of one sublayer site.

    The input has shape ``[T, hc, D]``. The forward returns ``post`` and
    ``comb`` in fp32 and the collapsed input of the sublayer in the input dtype.
    """

    def __init__(self, cfg: DeepseekV4FlashConfig):
        super().__init__()
        hc = cfg.hc_mult
        self.hc = hc
        self.iters = cfg.hc_sinkhorn_iters
        self.hc_eps = cfg.hc_eps
        self.norm_eps = cfg.rms_norm_eps
        self.fn = _fp32_param((2 + hc) * hc, hc * cfg.hidden_size)
        self.base = _fp32_param((2 + hc) * hc)
        self.scale = _fp32_param(3)

    def forward(
        self, h: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hc, eps = self.hc, self.hc_eps
        flat = unweighted_rms_norm(h.flatten(1).float(), self.norm_eps)
        mixes = F.linear(flat, self.fn.float())
        pre_w, post_w, comb_w = mixes.split([hc, hc, hc * hc], dim=-1)
        pre_b, post_b, comb_b = self.base.float().split([hc, hc, hc * hc])
        scale = self.scale.float()
        pre = torch.sigmoid(pre_w * scale[0] + pre_b) + eps
        post = 2 * torch.sigmoid(post_w * scale[1] + post_b)
        logits = comb_w.unflatten(-1, (hc, hc)) * scale[2] + comb_b.view(hc, hc)
        comb = torch.softmax(logits, dim=-1) + eps
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
        for _ in range(self.iters - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
        collapsed = (pre.unsqueeze(-1) * h).sum(dim=1).to(h.dtype)
        return post, comb, collapsed


def hc_merge(
    h: torch.Tensor, out: torch.Tensor, post: torch.Tensor, comb: torch.Tensor
) -> torch.Tensor:
    """Place the sublayer output into the ``hc`` streams and mix the residual.

    Example:
        >>> h = hc_merge(h, attn_out, post, comb)
    """
    dt = h.dtype
    placed = post.to(dt).unsqueeze(-1) * out.to(dt).unsqueeze(-2)
    return placed + torch.matmul(comb.to(dt).transpose(-1, -2), h)


class HyperHead(nn.Module):
    """Collapse the ``hc`` streams into one stream before the final norm."""

    def __init__(self, cfg: DeepseekV4FlashConfig):
        super().__init__()
        hc = cfg.hc_mult
        self.eps = cfg.hc_eps
        self.norm_eps = cfg.rms_norm_eps
        self.hc_fn = _fp32_param(hc, hc * cfg.hidden_size)
        self.hc_base = _fp32_param(hc)
        self.hc_scale = _fp32_param(1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        flat = unweighted_rms_norm(h.flatten(1).float(), self.norm_eps)
        mixes = F.linear(flat, self.hc_fn.float())
        pre = torch.sigmoid(mixes * self.hc_scale.float() + self.hc_base.float())
        pre = pre + self.eps
        return (pre.unsqueeze(-1) * h).sum(dim=1).to(h.dtype)
