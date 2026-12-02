# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the SmolVLM text decoder.

The registered class for the checkpoint architecture
``SmolVLMForConditionalGeneration``. It validates the configuration and builds
the BF16 text decoder of ``model.py``. The model serves text prompts only:
the vision encoder is not implemented, so vLLM serves the checkpoint as a
text generation model. The checkpoint stores FP32 weights, and the loader
casts them to BF16.
"""

from typing import Any

import torch
import torch.nn as nn

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import SmolVLMConfig


class SmolVLMForConditionalGeneration(nn.Module):
    """Factory that validates the config and builds the SmolVLM text decoder.

    The class extends nn.Module and has the methods that vLLM's model registry
    checks, so vLLM treats the architecture as a text generation model. The
    Neuron model runner builds the model through ``from_configs``.
    """

    def __init__(
        self,
        hf_config: Any,
        neuron_config: NeuronConfig | None = None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self._model = self._select_implementation(hf_config, neuron_config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *args,
        **kwargs,
    ):
        """Send the forward pass to the built implementation."""
        return self._model(input_ids, positions, *args, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "The Neuron model runner calls the model built by from_configs()."
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "The Neuron model runner calls the model built by from_configs()."
        )

    @classmethod
    def from_configs(
        cls,
        hf_config: Any,
        neuron_config: NeuronConfig | None = None,
        *,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: object | None = None,
    ) -> nn.Module:
        """Validate the configs and return the text decoder.

        The plugin fills in a default ``encoder_neuron_config`` for every
        checkpoint whose config has a ``vision_config``, and the model runner
        then passes it here. The text decoder builds no encoder, so it does
        not use it.
        """
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: Any, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)

        from .model import SmolVLMTextForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: Any, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the configuration is supported.

        Stop at construction with a clear error. Do not let an unsupported
        config continue to a shape mismatch in a kernel.
        """
        # Reject an unknown quantization string. Without this check, a typo
        # builds the BF16 model and gives a wrong baseline.
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for SmolVLM. "
                "Use None or 'bf16'."
            )

        # The text config checks (activation, bias, RoPE type) raise here.
        SmolVLMConfig.from_configs(hf_config, neuron_config)

        cls._validate_vllm_config()

    @classmethod
    def _validate_vllm_config(cls) -> None:
        """Check the served dtype and the prefill chunking of the vLLM config.

        The implementation computes in BF16 only, so the served dtype must be
        BF16. The checkpoint stores FP32, and ``--dtype bfloat16`` selects it.

        A chunked prefill must not run without segmented prefill. Without it, ``SmolVLMTextAttention.forward_prefill``
        runs ``NF.flash_attention`` over the tokens of the step only. A prompt
        that prefills in more than one step would then ignore the tokens of
        its earlier steps, which are already in the KV cache. The model runner
        of the plugin turns segmented prefill on by default when
        ``max_num_batched_tokens`` is below ``max_model_len`` and is a
        supported segment size, and it rejects prefix caching without
        segmented prefill. This check rejects the remaining chunked
        configurations: a token budget below ``max_model_len`` that is not a
        segment size, and an FP8 KV cache without the packed layout.
        """
        from vllm.config import get_current_vllm_config_or_none

        from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None or vllm_config.model_config is None:
            return  # No vLLM config is set, for example in a unit test.
        served_dtype = vllm_config.model_config.dtype
        if served_dtype != torch.bfloat16:
            raise ValueError(
                f"SmolVLM on Neuron supports only the bfloat16 served dtype, "
                f"not {served_dtype}. Set --dtype bfloat16."
            )
        budget = vllm_config.scheduler_config.max_num_batched_tokens
        max_model_len = vllm_config.model_config.max_model_len
        if budget >= max_model_len:
            return  # Every prompt prefills in one step.
        neuron_config_dict = (vllm_config.additional_config or {}).get(
            "neuron_config"
        ) or {}
        cache_dtype = vllm_config.cache_config.cache_dtype
        if segmented_prefill_enabled(
            neuron_config_dict, budget, max_model_len, cache_dtype
        ):
            return
        raise ValueError(
            f"max_num_batched_tokens ({budget}) is below max_model_len "
            f"({max_model_len}), so a long prompt prefills in more than one "
            "step, but segmented prefill is off (cache dtype "
            f"{cache_dtype!r}). SmolVLM on Neuron then attends only to the "
            "tokens of each step. Set max_num_batched_tokens to 512, 1024, "
            "2048, 4096 or 8192, or set kv_segment_size_buckets in "
            "neuron_config (with an FP8 KV cache, also set fp8_packed_kv), or "
            "set max_num_batched_tokens to at least max_model_len."
        )
