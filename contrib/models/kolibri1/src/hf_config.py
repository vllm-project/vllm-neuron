# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Hugging Face config class of ``model_type`` ``kolibri1``.

The transformers version of vLLM Neuron 0.32.0.1.3.0 has no ``kolibri1``
config class, and the checkpoint has no remote code. The plugin registers this
class with ``AutoConfig``, so that vLLM and the tokenizer can read the
checkpoint's ``config.json``. The module imports only transformers, so the
registration stays cheap.
"""

from transformers import PretrainedConfig

MODEL_TYPE = "kolibri1"


def quantization_dict(quant) -> dict:
    """Return a quantization config as a dict. None gives an empty dict."""
    if not quant:
        return {}
    if isinstance(quant, dict):
        return quant
    return quant.to_dict()


class Kolibri1HFConfig(PretrainedConfig):
    """Hugging Face config of ``model_type`` ``kolibri1``.

    The class keeps every key of ``config.json`` as an attribute. It adds
    ``fp8_weight_block_size``: the ``weight_block_size`` of a block FP8
    ``quantization_config``, or None for a BF16 checkpoint. The model reads
    the block size from this attribute, because the serve command clears
    ``quantization_config`` (see the README). A config without a
    quantization method keeps the ``fp8_weight_block_size`` that it gets, so
    a ``to_dict`` / ``from_dict`` round trip keeps the value.
    """

    model_type = MODEL_TYPE
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(self, fp8_weight_block_size=None, **kwargs):
        quant = quantization_dict(kwargs.get("quantization_config"))
        if quant.get("quant_method") == "fp8" and quant.get("weight_block_size"):
            fp8_weight_block_size = list(quant["weight_block_size"])
        self.fp8_weight_block_size = (
            None if fp8_weight_block_size is None else list(fp8_weight_block_size)
        )
        super().__init__(**kwargs)


def register_hf_config() -> None:
    """Register ``Kolibri1HFConfig`` with ``AutoConfig``. Safe to call more than once."""
    from transformers import AutoConfig

    try:
        AutoConfig.register(MODEL_TYPE, Kolibri1HFConfig, exist_ok=True)
    except ValueError:
        # A transformers version with its own kolibri1 config keeps its class.
        pass
