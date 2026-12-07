# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""
Solar-Open Rotary Position Embedding (YaRN)
===========================================

<-- MODEL-SPECIFIC: Solar-Open uses YaRN RoPE with rotate_half layout.

This file implements the HF ``_compute_yarn_parameters`` algorithm. The HF
default truncates the correction range (floor of the low bound, ceil of the
high bound). The HF forward multiplies cos and sin by the attention factor.
"""

import math

import torch
from torch import nn

from .config import SolarOpenConfig


def _correction_dim(num_rot: float, dim: int, base: float, max_pos: int) -> float:
    """Return the dimension index that rotates ``num_rot`` times in ``max_pos``."""
    return (dim * math.log(max_pos / (num_rot * 2 * math.pi))) / (2 * math.log(base))


def _correction_range(
    beta_fast: float,
    beta_slow: float,
    dim: int,
    base: float,
    max_pos: int,
    truncate: bool,
) -> tuple[float, float]:
    """Return the (low, high) bounds of the YaRN ramp, clamped to [0, dim - 1]."""
    low = _correction_dim(beta_fast, dim, base, max_pos)
    high = _correction_dim(beta_slow, dim, base, max_pos)
    if truncate:
        low = math.floor(low)
        high = math.ceil(high)
    return max(low, 0), min(high, dim - 1)


def _linear_ramp(
    low: float, high: float, size: int, device: torch.device | None
) -> torch.Tensor:
    """Return a [size] ramp that goes from 0 at ``low`` to 1 at ``high``."""
    if low == high:
        high += 0.001
    ramp = (torch.arange(size, dtype=torch.float32, device=device) - low) / (high - low)
    return torch.clamp(ramp, 0, 1)


def yarn_attention_factor(rope_scaling: dict) -> float:
    """Return the YaRN attention factor. The function makes no tensor.

    Example::

        scale = yarn_attention_factor({"factor": 2.0})
    """
    attention_factor = rope_scaling.get("attention_factor")
    if attention_factor is None:
        attention_factor = _yarn_mscale(float(rope_scaling["factor"]), rope_scaling)
    return float(attention_factor)


def yarn_inv_freq(
    head_dim: int,
    base: float,
    rope_scaling: dict,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, float]:
    """Return the YaRN inverse frequencies and the attention factor.

    Args:
        head_dim: Rotary dimension.
        base: RoPE theta.
        rope_scaling: The YaRN parameters ("factor",
            "original_max_position_embeddings", and optional keys).
        device: Device of the inverse frequencies.

    Returns:
        (inv_freq [head_dim // 2] float32, attention_factor)

    Example::

        inv_freq, scale = yarn_inv_freq(
            128, 1e6, {"factor": 2.0, "original_max_position_embeddings": 65536}
        )
    """
    factor = float(rope_scaling["factor"])
    orig_max_pos = int(rope_scaling["original_max_position_embeddings"])
    attention_factor = yarn_attention_factor(rope_scaling)

    exponent = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    pos_freqs = base ** (exponent / head_dim)
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (factor * pos_freqs)

    low, high = _correction_range(
        rope_scaling.get("beta_fast") or 32,
        rope_scaling.get("beta_slow") or 1,
        head_dim,
        base,
        orig_max_pos,
        rope_scaling.get("truncate", True),
    )
    extrapolation_factor = 1 - _linear_ramp(low, high, head_dim // 2, device)
    inv_freq = (
        inv_freq_interpolation * (1 - extrapolation_factor)
        + inv_freq_extrapolation * extrapolation_factor
    )
    return inv_freq, attention_factor


def _yarn_mscale(factor: float, rope_scaling: dict) -> float:
    """Return the HF default YaRN attention factor."""

    def get_mscale(scale: float, mscale: float = 1.0) -> float:
        if scale <= 1:
            return 1.0
        return 0.1 * mscale * math.log(scale) + 1.0

    mscale = rope_scaling.get("mscale")
    mscale_all_dim = rope_scaling.get("mscale_all_dim")
    if mscale and mscale_all_dim:
        return get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim)
    return get_mscale(factor)


def default_inv_freq(
    head_dim: int, base: float, device: torch.device | None = None
) -> torch.Tensor:
    """Return the standard RoPE inverse frequencies [head_dim // 2]."""
    exponent = (
        torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim
    )
    return 1.0 / (base**exponent)


class SolarOpenRotaryEmbedding(nn.Module):
    """Compute cos and sin for the rotate_half RoPE layout.

    The cos and sin include the YaRN attention factor, as in HF.

    The runner builds the model on the meta device, and ``model.to()`` cannot
    copy a meta buffer. Thus ``__init__`` keeps only scalar values, and
    ``forward()`` computes the inverse frequencies on the target device.
    """

    def __init__(self, config: SolarOpenConfig):
        super().__init__()
        self.dim = int(config.head_dim * config.partial_rotary_factor)
        self.rope_theta = config.rope_theta
        self.rope_type = config.rope_type
        self.rope_scaling = config.rope_scaling
        self.attention_scaling = (
            yarn_attention_factor(config.rope_scaling)
            if config.rope_type == "yarn"
            else 1.0
        )

    def compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        """Return the inverse frequencies [dim // 2] float32 on ``device``.

        Example::

            inv_freq = rope.compute_inv_freq(torch.device("cpu"))
        """
        if self.rope_type == "yarn":
            inv_freq, _ = yarn_inv_freq(
                self.dim, self.rope_theta, self.rope_scaling, device
            )
            return inv_freq
        return default_inv_freq(self.dim, self.rope_theta, device)

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cos, sin), each with the shape [T, head_dim]."""
        inv_freq = self.compute_inv_freq(device)
        positions = position_ids.reshape(1, -1).to(torch.float32)  # [1, T]
        freqs = (inv_freq[:, None] @ positions).transpose(0, 1)  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        return cos.to(dtype), sin.to(dtype)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotate_half RoPE. q: [Nh, T, Dh], k: [Nkv, T, Dh], cos/sin: [T, Dh]."""
    cos = cos.unsqueeze(0)
    sin = sin.unsqueeze(0)
    return _rotate(q, cos, sin), _rotate(k, cos, sin)


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin
