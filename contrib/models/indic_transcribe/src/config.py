# SPDX-License-Identifier: Apache-2.0
"""IndicCanary config.

The top-level ``IndicCanaryConfig`` holds an ``IndicCanaryDecoderConfig`` (the
24-layer pre-LN Transformer decoder) and an ``IndicCanaryEncoderConfig`` (the
32-layer FastConformer). Each sub-config holds its own NeuronConfig.

The HF checkpoint is an encoder-decoder model. vLLM Neuron serves it as a
decoder with an audio prefix: the prompt starts with one placeholder for each
valid encoder row, and the decoder cross-attends to these rows. The number of
rows ``N`` changes with the clip length. See ``model.py`` for the KV-cache
layout and for how the graph learns ``N``.
"""

from dataclasses import dataclass, fields

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

from .encoder import ROWS_PER_BLOCK


def _get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _from_hf(cls, hf_config, **extra):
    names = {f.name for f in fields(cls)}
    values = {n: _get(hf_config, n) for n in names}
    values = {k: v for k, v in values.items() if v is not None}
    values.update(extra)
    return cls(**values)


@dataclass
class IndicCanaryDecoderConfig:
    """NeMo TransformerDecoder config. Defaults are the checkpoint values."""

    vocab_size: int = 7152
    d_model: int = 1024
    decoder_layers: int = 24
    decoder_attention_heads: int = 8
    decoder_ffn_dim: int = 4096
    max_target_positions: int = 1024
    layer_norm_eps: float = 1e-5
    torch_dtype: torch.dtype = torch.bfloat16
    neuron_config: NeuronConfig | None = None

    @property
    def head_dim(self) -> int:
        return self.d_model // self.decoder_attention_heads


@dataclass
class IndicCanaryEncoderConfig:
    """FastConformer config. Defaults are the checkpoint values."""

    d_model: int = 1024
    encoder_layers: int = 32
    encoder_attention_heads: int = 8
    encoder_ffn_dim: int = 4096
    num_mel_bins: int = 128
    subsampling_conv_channels: int = 256
    conv_kernel_size: int = 9
    # The largest clip, in encoder rows. It sizes the rel-pos table and the
    # cross-attention key length of the prefill graph.
    max_encoder_rows: int = 384
    torch_dtype: torch.dtype = torch.bfloat16
    neuron_config: EncoderNeuronConfig | None = None


@dataclass
class IndicCanaryConfig:
    decoder_config: IndicCanaryDecoderConfig
    encoder_config: IndicCanaryEncoderConfig

    @property
    def max_encoder_rows(self) -> int:
        return self.encoder_config.max_encoder_rows

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> "IndicCanaryConfig":
        dec = _from_hf(
            IndicCanaryDecoderConfig, hf_config, neuron_config=text_neuron_config
        )
        enc = _from_hf(
            IndicCanaryEncoderConfig, hf_config, neuron_config=encoder_neuron_config
        )
        dec.torch_dtype = torch.bfloat16
        enc.torch_dtype = torch.bfloat16
        if enc.max_encoder_rows % ROWS_PER_BLOCK != 0:
            raise ValueError(
                f"max_encoder_rows ({enc.max_encoder_rows}) must be a multiple "
                f"of the encoder-cache block size ({ROWS_PER_BLOCK})."
            )
        return cls(decoder_config=dec, encoder_config=enc)
