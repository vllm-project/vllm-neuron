# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the LLaVA-OneVision language model.

The registered class for the checkpoint architecture
``LlavaOnevisionForConditionalGeneration``. It validates the configuration and
builds the BF16 language model of ``model.py``. The model takes text input
only: the class does not implement vLLM's multimodal interface, so vLLM serves
the checkpoint as a text generation model and refuses image and video input.
"""

from typing import Any

import torch
import torch.nn as nn

from vllm_neuron.model.neuron_config import NeuronConfig


def check_prefill_chunking(
    max_num_batched_tokens: int,
    max_model_len: int,
    kv_segment_size_buckets: list[int] | None,
) -> None:
    """Reject a chunked prefill that would not attend to the cached context.

    With segmented prefill on (``kv_segment_size_buckets`` set), a prefill
    chunk attends to the KV cache of the earlier chunks. With it off, the
    prefill attention sees only the tokens of the current step, so a prompt
    must prefill in one step: the token budget of a step must hold
    ``max_model_len`` tokens.

    Raises:
        ValueError: If segmented prefill is off and ``max_num_batched_tokens``
            is smaller than ``max_model_len``.

    Example:
        >>> check_prefill_chunking(512, 2048, [512])  # segmented prefill
        >>> check_prefill_chunking(2048, 2048, None)  # one-step prefill
    """
    if kv_segment_size_buckets:
        return
    if max_num_batched_tokens < max_model_len:
        raise ValueError(
            f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller than "
            f"max_model_len ({max_model_len}), but segmented prefill is off. A "
            "prefill chunk would not attend to the earlier chunks of its prompt. "
            "Set kv_segment_size_buckets in neuron_config to turn segmented "
            "prefill on, or set max_num_batched_tokens to max_model_len or larger."
        )


def check_model_dtype(dtype: torch.dtype) -> None:
    """Reject a vLLM model dtype other than BF16.

    The checkpoint's ``config.json`` says ``float16``, so vLLM picks FP16 when
    ``--dtype`` is not given. The model computes in BF16 and casts the FP16
    weights to BF16, so the engine must run in BF16 too.

    Raises:
        ValueError: If ``dtype`` is not ``torch.bfloat16``.

    Example:
        >>> check_model_dtype(torch.bfloat16)
    """
    if dtype != torch.bfloat16:
        raise ValueError(
            f"The model dtype is {dtype}, but this LLaVA-OneVision model runs in "
            "BF16. Serve with --dtype bfloat16 (LLM(..., dtype='bfloat16'))."
        )


def _check_vllm_config(neuron_config: NeuronConfig | None) -> None:
    """Run the engine-level checks on the vLLM config of this process.

    Outside of a vLLM engine (for example a unit test that builds the model
    directly) no vLLM config is set, and the checks do not apply.
    """
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return
    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return
    check_model_dtype(model_config.dtype)
    check_prefill_chunking(
        scheduler_config.max_num_batched_tokens,
        model_config.max_model_len,
        neuron_config.kv_segment_size_buckets if neuron_config else None,
    )


class LlavaOnevisionForConditionalGeneration(nn.Module):
    """Factory that validates the config and builds the language model.

    The class extends ``nn.Module`` and has the methods that vLLM's model
    registry checks, so vLLM treats the architecture as a text generation
    model. It does not implement vLLM's multimodal interface, so vLLM creates
    no multimodal processor for it. The Neuron model runner builds the model
    through ``from_configs``.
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
        """Validate the configs and return the language model.

        The model runner calls ``from_configs(hf_config, neuron_config)``, or
        ``from_configs(hf_config=..., text_neuron_config=...,
        encoder_neuron_config=...)`` when the engine has an encoder config.
        The plugin fills in an ``encoder_neuron_config`` for every checkpoint
        whose config has a ``vision_config``; this model has no vision tower
        to build, so it does not use it.
        """
        del encoder_neuron_config
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: Any, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(neuron_config)
        _check_vllm_config(neuron_config)

        from .model import LlavaOnevisionForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(cls, neuron_config: NeuronConfig | None) -> None:
        """Reject a quantization that this model does not implement.

        Without this check, a typo in the quantization string would build the
        BF16 model and give a wrong baseline. The text config checks (RoPE
        type, activation, sliding window) run in ``LlavaOnevisionTextConfig``.
        """
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for "
                "LLaVA-OneVision. Use None or 'bf16'."
            )
