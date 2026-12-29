# SPDX-License-Identifier: Apache-2.0 AND MIT
# The layer structure follows SNAC (https://github.com/hubertsiuzdak/snac), which has
# the MIT license; see LICENSE-SNAC in the model folder.
"""SNAC decoder (codes to waveform) as a fixed-shape graph for the Neuron compiler.

The math is that of ``snac.SNAC.decode``, with these changes:

- Weight norm is folded into the weights when they load.
- Each codebook and its output projection become one lookup table.
- ``ConvTranspose1d`` becomes a dense convolution with one output channel for each
  phase, and a reshape. It has no zero insertion.
- The noise is an input. ``None`` gives a decode without noise, which is repeatable.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import SnacConfig


def fold_weight_norm(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Replace each weight-norm pair (gain, direction) with the plain weight."""
    gain = ".parametrizations.weight.original0"
    direction = ".parametrizations.weight.original1"
    folded = {}
    for name, value in state.items():
        if name.endswith(gain):
            v = state[name.removesuffix(gain) + direction]
            norm = v.flatten(1).norm(dim=1).reshape(-1, *[1] * (v.dim() - 1))
            folded[name.removesuffix(gain) + ".weight"] = v * (value / norm)
        elif not name.endswith(direction):
            folded[name] = value
    return folded


def repeat_steps(x: Tensor, times: int) -> Tensor:
    """``x.repeat_interleave(times, dim=-1)`` with an expand and a reshape."""
    if times == 1:
        return x
    return x.unsqueeze(-1).expand(*x.shape, times).reshape(*x.shape[:-1], -1)


class Snake(nn.Module):
    """``x + sin(alpha x)^2 / alpha`` with one alpha for each channel."""

    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: Tensor) -> Tensor:
        wave = torch.sin(self.alpha * x)
        return x + wave * wave / (self.alpha + 1e-9)


class UpConv(nn.Module):
    """``ConvTranspose1d(kernel=2s, stride=s, padding=s/2)`` for an even stride ``s``.

    Each output sample depends on two input steps, so the layer is a convolution of
    kernel 2 with ``s`` output phases for each channel.
    """

    def __init__(self, channels_in: int, channels_out: int, stride: int):
        super().__init__()
        if stride % 2:
            raise ValueError(f"UpConv needs an even stride, got {stride}")
        self.stride = stride
        self.weight = nn.Parameter(torch.empty(channels_out * stride, channels_in, 2))
        self.bias = nn.Parameter(torch.empty(channels_out))

    @staticmethod
    def convert_weight(weight: Tensor, stride: int) -> Tensor:
        """Convert a ``ConvTranspose1d`` weight ``[in, out, 2s]``."""
        current, previous = weight[..., :stride], weight[..., stride:]
        phases = torch.stack([previous, current], dim=-1)  # [in, out, s, 2]
        return phases.permute(1, 2, 0, 3).reshape(-1, weight.shape[0], 2).contiguous()

    def forward(self, x: Tensor) -> Tensor:
        batch, _, steps = x.shape
        y = F.conv1d(F.pad(x, (1, 1)), self.weight)  # [B, out * s, T + 1]
        y = y.reshape(batch, -1, self.stride, steps + 1).transpose(2, 3)
        y = y.reshape(batch, -1, (steps + 1) * self.stride)
        half = self.stride // 2
        return y[..., half : half + steps * self.stride] + self.bias[None, :, None]


class ResidualUnit(nn.Module):
    def __init__(self, channels: int, dilation: int, groups: int):
        super().__init__()
        self.snake_in = Snake(channels)
        self.conv = nn.Conv1d(
            channels,
            channels,
            7,
            dilation=dilation,
            padding=3 * dilation,
            groups=groups,
        )
        self.snake_out = Snake(channels)
        self.mix = nn.Conv1d(channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.mix(self.snake_out(self.conv(self.snake_in(x))))


class UpBlock(nn.Module):
    def __init__(
        self, channels_in: int, channels_out: int, stride: int, groups: int, noise: bool
    ):
        super().__init__()
        self.snake = Snake(channels_in)
        self.up = UpConv(channels_in, channels_out, stride)
        self.noise_gain = (
            nn.Conv1d(channels_out, channels_out, 1, bias=False) if noise else None
        )
        self.units = nn.ModuleList(
            [ResidualUnit(channels_out, dilation, groups) for dilation in (1, 3, 9)]
        )

    def forward(self, x: Tensor, noise: Tensor | None) -> Tensor:
        x = self.up(self.snake(x))
        if noise is not None and self.noise_gain is not None:
            x = x + noise * self.noise_gain(x)
        for unit in self.units:
            x = unit(x)
        return x


class SnacDecoder(nn.Module):
    """Three code tensors to a waveform.

    Args:
        config: The settings of a SNAC checkpoint, for example ``hubertsiuzdak/snac_24khz``.

    Example:
        >>> decoder = SnacDecoder.from_checkpoint(config, state)  # doctest: +SKIP
        >>> decoder([c0, c1, c2]).shape  # W frames  # doctest: +SKIP
        torch.Size([1, 1, 2048 * W])
    """

    def __init__(self, config: SnacConfig):
        super().__init__()
        latent = config.latent_dim
        channels = config.decoder_dim
        depthwise = config.depthwise
        self.code_repeats = config.vq_strides
        self.rates = config.decoder_rates
        self.code_tables = nn.ParameterList(
            [
                nn.Parameter(torch.empty(config.codebook_size, latent))
                for _ in self.code_repeats
            ]
        )
        if depthwise:
            self.conv_in = nn.Conv1d(latent, latent, 7, padding=3, groups=latent)
            self.mix_in = nn.Conv1d(latent, channels, 1)
        else:
            self.conv_in = nn.Conv1d(latent, channels, 7, padding=3)
            self.mix_in = nn.Identity()
        self.blocks = nn.ModuleList()
        for rate in self.rates:
            half = channels // 2
            self.blocks.append(
                UpBlock(channels, half, rate, half if depthwise else 1, config.noise)
            )
            channels = half
        self.snake_out = Snake(channels)
        self.conv_out = nn.Conv1d(channels, 1, 7, padding=3)

    @classmethod
    def from_checkpoint(
        cls, config: SnacConfig, state: dict[str, Tensor]
    ) -> SnacDecoder:
        """Build the decoder from a SNAC ``state_dict``. The encoder is not loaded."""
        src = fold_weight_norm(state)
        with torch.device("meta"):
            module = cls(config)
        out: dict[str, Tensor] = {}

        def conv(target: str, source: str) -> None:
            for part in ("weight", "bias"):
                if f"{source}.{part}" in src:
                    out[f"{target}.{part}"] = src[f"{source}.{part}"]

        for level in range(len(module.code_repeats)):
            quantizer = f"quantizer.quantizers.{level}"
            projection = src[f"{quantizer}.out_proj.weight"][..., 0]
            out[f"code_tables.{level}"] = (
                src[f"{quantizer}.codebook.weight"] @ projection.T
                + src[f"{quantizer}.out_proj.bias"]
            )
        conv("conv_in", "decoder.model.0")
        first = 1
        if config.depthwise:
            conv("mix_in", "decoder.model.1")
            first = 2
        for i, rate in enumerate(module.rates):
            source, target = f"decoder.model.{first + i}.block", f"blocks.{i}"
            out[f"{target}.snake.alpha"] = src[f"{source}.0.alpha"]
            out[f"{target}.up.weight"] = UpConv.convert_weight(
                src[f"{source}.1.weight"], rate
            )
            out[f"{target}.up.bias"] = src[f"{source}.1.bias"]
            unit = 2
            if config.noise:
                conv(f"{target}.noise_gain", f"{source}.2.linear")
                unit = 3
            for j in range(3):
                block = f"{source}.{unit + j}.block"
                out[f"{target}.units.{j}.snake_in.alpha"] = src[f"{block}.0.alpha"]
                conv(f"{target}.units.{j}.conv", f"{block}.1")
                out[f"{target}.units.{j}.snake_out.alpha"] = src[f"{block}.2.alpha"]
                conv(f"{target}.units.{j}.mix", f"{block}.3")
        last = first + len(module.rates)
        out["snake_out.alpha"] = src[f"decoder.model.{last}.alpha"]
        conv("conv_out", f"decoder.model.{last + 1}")
        module.load_state_dict(out, strict=True, assign=True)
        return module.eval().requires_grad_(False)

    def latent(self, codes: list[Tensor]) -> Tensor:
        """Sum the code vectors of all levels. Returns ``[B, latent, 4W]``."""
        total = None
        for table, level, repeats in zip(self.code_tables, codes, self.code_repeats):
            part = repeat_steps(F.embedding(level, table).transpose(1, 2), repeats)
            total = part if total is None else total + part
        return total

    def noise_shapes(self, batch: int, latent_steps: int) -> list[tuple[int, int, int]]:
        """Shapes of the noise inputs of :meth:`forward`, one for each block."""
        shapes, steps = [], latent_steps
        for rate in self.rates:
            steps *= rate
            shapes.append((batch, 1, steps))
        return shapes

    def decode_latent(self, z: Tensor, noise: list[Tensor] | None = None) -> Tensor:
        x = self.mix_in(self.conv_in(z))
        for i, block in enumerate(self.blocks):
            x = block(x, None if noise is None else noise[i])
        return torch.tanh(self.conv_out(self.snake_out(x)))

    def forward(self, codes: list[Tensor], noise: list[Tensor] | None = None) -> Tensor:
        return self.decode_latent(self.latent(codes), noise)
