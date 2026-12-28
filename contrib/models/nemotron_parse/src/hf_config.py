# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Native HF config classes for the Nemotron-Parse checkpoint.

The checkpoint config is remote code. The remote top-level config imports the
RADIO config from a second repository, and that import needs ``timm``. vLLM
Neuron reads only plain fields from the encoder config, so this module gives
local config classes with the same fields. ``register_hf_configs`` registers
them with ``transformers.AutoConfig``. Without ``trust_remote_code``, vLLM then
loads the config with these classes.
"""

from transformers import PretrainedConfig


class NemotronParseTextHFConfig(PretrainedConfig):
    """MBart decoder config of the ``decoder`` sub-config.

    The class keeps all of the checkpoint fields. It adds the ``hidden_size``
    and ``num_attention_heads`` aliases that the remote config adds.

    Example:
        >>> cfg = NemotronParseTextHFConfig(d_model=1024, decoder_layers=10)
        >>> cfg.hidden_size
        1024
    """

    model_type = "nemotron_parse_text"

    def __init__(
        self,
        vocab_size: int = 250027,
        d_model: int = 1024,
        encoder_attention_heads: int = 16,
        decoder_attention_heads: int = 16,
        decoder_layers: int = 12,
        decoder_ffn_dim: int = 4096,
        activation_function: str = "gelu",
        scale_embedding: bool = False,
        add_cross_attention: bool = True,
        is_decoder: bool = True,
        max_sequence_length: int = 9000,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.encoder_attention_heads = encoder_attention_heads
        self.decoder_attention_heads = decoder_attention_heads
        self.decoder_layers = decoder_layers
        self.decoder_ffn_dim = decoder_ffn_dim
        self.activation_function = activation_function
        self.scale_embedding = scale_embedding
        self.add_cross_attention = add_cross_attention
        self.is_decoder = is_decoder
        self.max_sequence_length = max_sequence_length
        # The remote config gives these aliases. vLLM reads them from the
        # text config. Remove the saved values, because the base class sets
        # each remaining keyword argument after this point.
        kwargs.pop("hidden_size", None)
        kwargs.pop("num_attention_heads", None)
        self.hidden_size = d_model
        self.num_attention_heads = encoder_attention_heads
        super().__init__(**kwargs)


class NemotronParseHFConfig(PretrainedConfig):
    """Top-level Nemotron-Parse config with an encoder and a decoder sub-config.

    The encoder sub-config is a plain ``PretrainedConfig``. It keeps the
    ``patch_size`` and ``args`` fields that vLLM and vLLM Neuron read.

    Example:
        >>> cfg = NemotronParseHFConfig(
        ...     encoder={"patch_size": 16, "args": {"cpe_max_size": 2048}},
        ...     decoder={"vocab_size": 52352, "d_model": 1024},
        ... )
        >>> cfg.vocab_size, cfg.encoder.patch_size
        (52352, 16)
    """

    model_type = "nemotron_parse"
    is_composition = True

    def __init__(
        self,
        encoder: dict | PretrainedConfig | None = None,
        decoder: dict | PretrainedConfig | None = None,
        image_size: list[int] | None = None,
        max_sequence_length: int = 9000,
        tie_word_embeddings: bool = False,
        decoder_start_token_id: int = 2,
        pad_token_id: int = 1,
        eos_token_id: int = 2,
        bos_token_id: int = 0,
        is_encoder_decoder: bool = False,
        **kwargs,
    ):
        if isinstance(encoder, PretrainedConfig):
            encoder = encoder.to_dict()
        if isinstance(decoder, PretrainedConfig):
            decoder = decoder.to_dict()
        encoder = dict(encoder or {})
        decoder = dict(decoder or {})
        # The encoder auto_map points to remote code. Remove it, so that no
        # caller loads that code from this sub-config.
        encoder.pop("auto_map", None)
        decoder["max_sequence_length"] = max_sequence_length

        self.encoder = PretrainedConfig(**encoder)
        self.decoder = NemotronParseTextHFConfig(**decoder)
        self.image_size = list(image_size) if image_size else [2048, 1648]
        self.max_sequence_length = max_sequence_length
        # The decoder vocabulary is the vocabulary of the LM head. The saved
        # top-level value is smaller, so remove it.
        kwargs.pop("vocab_size", None)
        self.vocab_size = self.decoder.vocab_size
        # vLLM Neuron serves the model as a decoder with an image prefix, not as
        # an encoder-decoder model, so the saved ``is_encoder_decoder: true`` is
        # not used.
        del is_encoder_decoder
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            decoder_start_token_id=decoder_start_token_id,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            bos_token_id=bos_token_id,
            is_encoder_decoder=False,
            **kwargs,
        )


def register_hf_configs() -> None:
    """Register the native config classes with ``transformers.AutoConfig``.

    Call this function in each process that parses the checkpoint config. The
    plugin entry point calls it in each vLLM process. A second call has no
    effect.

    Example:
        >>> register_hf_configs()
        >>> from transformers import AutoConfig
        >>> type(AutoConfig.for_model("nemotron_parse")).__name__
        'NemotronParseHFConfig'
    """
    from transformers import AutoConfig

    for cls in (NemotronParseHFConfig, NemotronParseTextHFConfig):
        AutoConfig.register(cls.model_type, cls, exist_ok=True)
