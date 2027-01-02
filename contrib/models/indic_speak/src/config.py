# SPDX-License-Identifier: Apache-2.0
"""Settings of a SNAC checkpoint, limited to what the decoder needs."""

from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class SnacConfig:
    """Decoder settings, with the names of the SNAC ``config.json``."""

    sampling_rate: int
    encoder_dim: int
    encoder_rates: tuple[int, ...]
    decoder_dim: int
    decoder_rates: tuple[int, ...]
    codebook_size: int
    vq_strides: tuple[int, ...]
    noise: bool
    depthwise: bool

    @classmethod
    def from_dict(cls, config: dict) -> SnacConfig:
        """Read a SNAC ``config.json``. Other keys, such as encoder ones, are ignored.

        Raises:
            ValueError: The checkpoint uses local attention, or an odd upsampling rate.
        """
        if config.get("attn_window_size") is not None:
            raise ValueError("SNAC checkpoints with local attention are not supported")
        if any(rate % 2 for rate in config["decoder_rates"]):
            raise ValueError(f"decoder_rates must be even: {config['decoder_rates']}")
        values = {field.name: config[field.name] for field in fields(cls)}
        return cls(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()}
        )

    @property
    def latent_dim(self) -> int:
        return self.encoder_dim * 2 ** len(self.encoder_rates)
