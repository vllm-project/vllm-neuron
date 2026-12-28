# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Native HF config class for the ``phi4-siglip`` checkpoint.

The checkpoint ``config.json`` has ``model_type`` ``phi4-siglip`` and points
``AutoConfig`` at its remote code (``modeling_phi4_visionr.Phi4VisionR``).
Transformers has no built-in class for this model type. The remote module
applies ``siglip2_ips.filter_out_non_signature_kwargs()`` in a class body,
where ``siglip2_ips`` is ``transformers.models.siglip2.image_processing_siglip2``.
That module of transformers 5.17 has no such attribute, so the remote module
does not import.

``Phi4SiglipHFConfig`` is a ``Phi3Config`` for the text decoder of the
checkpoint. ``register_hf_config`` registers it with ``AutoConfig``. A
registered class that does not come from the transformers package takes
precedence over the remote code, so vLLM, the tokenizer and the tests read the
config without running any checkpoint code.

The module imports only transformers, so the plugin can import it before vLLM
parses the model config.
"""

from __future__ import annotations

from transformers import Phi3Config

MODEL_TYPE = "phi4-siglip"


class Phi4SiglipHFConfig(Phi3Config):
    """HF config of the ``phi4-siglip`` checkpoint, for the text decoder.

    The text fields are the ``Phi3Config`` fields. The other top-level fields of
    ``config.json`` (the projector fields) stay attributes, as for any HF config.
    The class drops ``vision_config``: this folder serves the text decoder, and
    vLLM Neuron configures a vision encoder for every model config that has a
    ``vision_config`` attribute (``NeuronPlatform.check_and_update_config``).

    Example:
        >>> cfg = Phi4SiglipHFConfig.from_pretrained("/path/to/checkpoint")
        >>> cfg.model_type, cfg.num_key_value_heads, hasattr(cfg, "vision_config")
        ('phi4-siglip', 10, False)
    """

    model_type = MODEL_TYPE

    def __post_init__(self, **kwargs):
        kwargs.pop("vision_config", None)
        super().__post_init__(**kwargs)


def register_hf_config() -> None:
    """Register ``Phi4SiglipHFConfig`` for the ``phi4-siglip`` model type.

    Safe to call more than once.

    Example:
        >>> register_hf_config()
        >>> from transformers import AutoConfig
        >>> type(AutoConfig.from_pretrained("/path/to/checkpoint")).__name__
        'Phi4SiglipHFConfig'
    """
    from transformers import AutoConfig

    AutoConfig.register(MODEL_TYPE, Phi4SiglipHFConfig, exist_ok=True)
