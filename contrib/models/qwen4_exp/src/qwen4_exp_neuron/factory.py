# SPDX-License-Identifier: Apache-2.0
"""Factory for Qwen4-Exp (Qwen3.8-Flash-Next) model selection."""

import logging

import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .layers import GDN_CTE_CHUNK
from .v2 import Qwen4ExpHybridHooks

logger = logging.getLogger(__name__)


class Qwen4ExpForCausalLM(Qwen4ExpHybridHooks, nn.Module):
    """Factory that validates the config and selects the Qwen4-Exp implementation.

    The model reads BF16 and FP8 checkpoints (model_bf16.py). The composite checkpoint
    (``Qwen4ExpForConditionalGeneration``) is served text-only: the vision tower is not loaded, and the MTP layer is
    the separate draft model ``Qwen4ExpMTP``.
    """

    # Prefix caching: state snapshots sit on multiples of lcm(block_size, this), the gated-DeltaNet prefill kernel's
    # chunk, so a prefill resumed from a cache hit runs on the same chunk grid as the cold run.
    state_snapshot_alignment = GDN_CTE_CHUNK

    def __init__(self, hf_config: PretrainedConfig | None = None, neuron_config: NeuronConfig | None = None,
                 *, vllm_config=None, prefix: str = "", **kwargs) -> None:
        # vLLM inspects the registered class in the frontend / engine; the ``vllm_config`` keyword marks it a
        # generative model there. The Neuron runner builds the model through from_configs instead.
        super().__init__()
        if hf_config is None and vllm_config is not None:
            hf_config = vllm_config.model_config.hf_config
        self._model = self.from_configs(hf_config, neuron_config, **kwargs)

    def forward(self, *args, **kwargs):
        """Delegate the forward pass to the selected implementation."""
        return self._model(*args, **kwargs)

    # vLLM's text-generation protocol check (frontend / engine) reads these two methods. The Neuron runner does not
    # call them: the model embeds and samples inside its forward.
    def embed_input_ids(self, input_ids):
        raise NotImplementedError("Qwen4-Exp embeds the token ids inside forward().")

    def compute_logits(self, hidden_states):
        raise NotImplementedError("Qwen4-Exp computes the logits inside forward().")

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: NeuronConfig | None = None,
    ) -> nn.Module:
        """Create the model from the configs. Returns the selected implementation directly.

        The runner passes ``text_neuron_config`` / ``encoder_neuron_config`` for a multimodal architecture; this port
        is text-only, so the encoder config is not used.
        """
        return cls._select_implementation(hf_config, text_neuron_config or neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)
        from .model_bf16 import Qwen4ExpForCausalLM as Model
        from .prefill_ctx import maybe_install

        logger.info("[qwen4_exp] model=model_bf16 (text-only)")
        model = Model.from_configs(hf_config, neuron_config)
        # Host-side prefill context buckets (long context, opt-in; see prefill_ctx.py).
        maybe_install()
        return model

    @classmethod
    def _validate_config(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None) -> None:
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(f"Qwen4-Exp does not support quantization={quantization!r}. Remove the quantization "
                             "setting: the model reads the FP8 checkpoint format itself.")


class Qwen4ExpForConditionalGeneration(Qwen4ExpForCausalLM):
    """Registry entry for the composite checkpoint; served text-only."""
