# SPDX-License-Identifier: Apache-2.0
"""Native HF config class for the IndicCanary checkpoint.

The checkpoint config is remote code (``configuration_indic_canary.py``) and
declares an encoder-decoder model. vLLM Neuron serves the model as a decoder
with an audio prefix, so this class:

* sets ``is_encoder_decoder=False``;
* adds the decoder aliases that vLLM reads (``hidden_size``,
  ``num_attention_heads``, ``num_key_value_heads``, ``num_hidden_layers``,
  ``head_dim``, ``max_position_embeddings``);
* declares M-RoPE (``rope_parameters.mrope_section``). The decoder has no
  rotary embedding. The M-RoPE position channel of the V2 model runner is the
  per-request side channel that gives the graph the number of audio rows ``N``
  of each request (see ``model.py``).

``register_hf_configs`` registers the class with ``transformers.AutoConfig``,
so vLLM loads the config without remote code.
"""

from transformers import AutoConfig, PretrainedConfig

MODEL_TYPE = "indic_canary"


class IndicCanaryHFConfig(PretrainedConfig):
    """IndicCanary config with the decoder-with-prefix view for vLLM.

    Example:
        >>> cfg = IndicCanaryHFConfig(decoder_layers=2)
        >>> cfg.num_hidden_layers, cfg.is_encoder_decoder
        (2, False)
    """

    model_type = MODEL_TYPE

    def __init__(
        self,
        vocab_size: int = 7152,
        d_model: int = 1024,
        encoder_layers: int = 32,
        decoder_layers: int = 24,
        encoder_attention_heads: int = 8,
        decoder_attention_heads: int = 8,
        encoder_ffn_dim: int = 4096,
        decoder_ffn_dim: int = 4096,
        num_mel_bins: int = 128,
        subsampling_conv_channels: int = 256,
        subsampling_factor: int = 8,
        conv_kernel_size: int = 9,
        max_target_positions: int = 1024,
        max_encoder_rows: int = 384,
        max_generation_delta: int = 50,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.encoder_layers = encoder_layers
        self.decoder_layers = decoder_layers
        self.encoder_attention_heads = encoder_attention_heads
        self.decoder_attention_heads = decoder_attention_heads
        self.encoder_ffn_dim = encoder_ffn_dim
        self.decoder_ffn_dim = decoder_ffn_dim
        self.num_mel_bins = num_mel_bins
        self.subsampling_conv_channels = subsampling_conv_channels
        self.subsampling_factor = subsampling_factor
        self.conv_kernel_size = conv_kernel_size
        self.max_target_positions = max_target_positions
        self.max_encoder_rows = max_encoder_rows
        self.max_generation_delta = max_generation_delta
        # Saved values of the aliases below come back as keyword arguments.
        for key in (
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "num_hidden_layers",
            "head_dim",
            "max_position_embeddings",
            "is_encoder_decoder",
            "rope_parameters",
            "rope_scaling",
            "auto_map",
        ):
            kwargs.pop(key, None)
        super().__init__(is_encoder_decoder=False, **kwargs)
        # Decoder aliases that vLLM reads.
        self.hidden_size = d_model
        self.num_attention_heads = decoder_attention_heads
        self.num_key_value_heads = decoder_attention_heads
        self.num_hidden_layers = decoder_layers
        self.head_dim = d_model // decoder_attention_heads
        # A prompt holds N audio rows, then up to max_target_positions text tokens.
        self.max_position_embeddings = max_target_positions + max_encoder_rows
        # M-RoPE side channel. No rotary math uses it.
        self.rope_parameters = {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [1, 1, 0],
        }


def register_hf_configs() -> None:
    """Register ``IndicCanaryHFConfig`` with ``transformers.AutoConfig``."""
    AutoConfig.register(MODEL_TYPE, IndicCanaryHFConfig, exist_ok=True)
