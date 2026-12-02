# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the Granite Speech Plus text decoder.

The registered class for the checkpoint architecture
``GraniteSpeechPlusForConditionalGeneration``. It validates the configuration
and builds the BF16 text decoder of ``model.py``. The audio encoder and the
projector are not implemented, so the factory does not implement vLLM's
multimodal interface, and vLLM serves the checkpoint as a text model.
"""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


def check_prefill_fits_one_step(
    max_num_batched_tokens: int,
    max_model_len: int,
    segmented_prefill: bool,
) -> None:
    """Reject a scheduler setup that can split a prompt without segmented prefill.

    The prefill path without segmented prefill attends only to the tokens of
    the current step. When ``max_num_batched_tokens`` is smaller than
    ``max_model_len``, vLLM can prefill one prompt in more than one step, and a
    later step would then ignore the tokens of the earlier steps. Segmented
    prefill reads those tokens from the KV cache, so that setup is valid.

    Args:
        max_num_batched_tokens: The scheduler token budget of one step.
        max_model_len: The maximum model length.
        segmented_prefill: True when the model runner uses segmented prefill.

    Raises:
        ValueError: If a prompt can need more than one prefill step and
            segmented prefill is off.

    Example:
        >>> check_prefill_fits_one_step(2048, 2048, segmented_prefill=False)
        >>> check_prefill_fits_one_step(1024, 2048, segmented_prefill=True)
    """
    if max_num_batched_tokens >= max_model_len or segmented_prefill:
        return
    raise ValueError(
        f"Granite Speech Plus with max_num_batched_tokens={max_num_batched_tokens} "
        f"below max_model_len={max_model_len} needs segmented prefill: a prompt "
        "longer than max_num_batched_tokens prefills in more than one step, "
        "and without segmented prefill a later step does not attend to the "
        "tokens of the earlier steps. Set max_num_batched_tokens to "
        "max_model_len, or set kv_segment_size_buckets in neuron_config."
    )


def _check_engine_config() -> None:
    """Check the engine settings that the model depends on.

    Two settings of the engine being built matter here: the KV cache dtype
    (the model has no KV cache scales, so it rejects an FP8 cache) and the
    prefill steps (``check_prefill_fits_one_step``). The engine builds the
    model inside vLLM's config context. Outside that context (for example a
    unit test that builds the model directly) there is no engine, so there is
    nothing to check.
    """
    from vllm.config import get_current_vllm_config_or_none

    from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None or vllm_config.model_config is None:
        return
    cache_dtype = vllm_config.cache_config.cache_dtype
    if isinstance(cache_dtype, str) and cache_dtype.startswith("fp8"):
        raise ValueError(
            f"Granite Speech Plus does not support kv_cache_dtype={cache_dtype!r}: "
            "the model has no KV cache scales. Use the default kv_cache_dtype."
        )
    max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    max_model_len = vllm_config.model_config.max_model_len
    neuron_config = (vllm_config.additional_config or {}).get("neuron_config") or {}
    check_prefill_fits_one_step(
        max_num_batched_tokens,
        max_model_len,
        segmented_prefill_enabled(
            neuron_config, max_num_batched_tokens, max_model_len, cache_dtype
        ),
    )


class GraniteSpeechPlusForConditionalGeneration(nn.Module):
    """Factory that validates the config and builds the Granite Speech Plus text decoder.

    The class extends nn.Module and has the methods that vLLM's model registry
    checks, so vLLM treats the architecture as a text generation model. The
    Neuron model runner builds the model through ``from_configs``.
    """

    def __init__(
        self,
        hf_config: PretrainedConfig,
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
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        *,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: object | None = None,
    ) -> nn.Module:
        """Validate the configs and return the text decoder.

        The Neuron model runner passes ``text_neuron_config`` and
        ``encoder_neuron_config`` when ``additional_config`` has an
        ``encoder_neuron_config``. This folder has no audio encoder, so it
        rejects that setting.
        """
        if encoder_neuron_config is not None:
            raise ValueError(
                "Granite Speech Plus on Neuron in this folder has no audio "
                "encoder. Remove encoder_neuron_config from additional_config."
            )
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(neuron_config)
        _check_engine_config()

        from .model import GraniteSpeechPlusTextForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(cls, neuron_config: NeuronConfig | None) -> None:
        """Reject a quantization that this model does not implement.

        Without this check, a typo in the quantization string would build the
        BF16 model and give a wrong baseline. The text config checks (RoPE
        type, activation, bias, dtype) run in ``GraniteSpeechPlusTextConfig``,
        and the TP checks run in the model.
        """
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for Granite "
                "Speech Plus. Use None or 'bf16'."
            )
