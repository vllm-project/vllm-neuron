# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the GLM-OCR text decoder.

The registered class for the checkpoint architecture
``GlmOcrForConditionalGeneration``. It validates the configuration and builds
the BF16 text decoder of ``model.py``. The model serves text generation only:
the vision encoder is not implemented, so vLLM serves the checkpoint as a text
model.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


def check_prefill_chunking(
    max_num_batched_tokens: int,
    max_model_len: int,
    segmented_prefill: bool,
) -> None:
    """Reject a chunked prefill that would not attend to the cached context.

    With segmented prefill on, a prefill chunk attends to the KV cache of the
    earlier chunks. With it off, the prefill attention sees only the tokens of
    the current step, so a prompt must prefill in one step: the token budget of
    a step must hold ``max_model_len`` tokens.

    Raises:
        ValueError: If segmented prefill is off and ``max_num_batched_tokens``
            is smaller than ``max_model_len``.

    Example:
        >>> check_prefill_chunking(2048, 2048, segmented_prefill=False)
        >>> check_prefill_chunking(1024, 4096, segmented_prefill=True)
    """
    if segmented_prefill:
        return
    if max_num_batched_tokens < max_model_len:
        raise ValueError(
            f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller than "
            f"max_model_len ({max_model_len}), but segmented prefill is off. A "
            "prefill chunk would not attend to the earlier chunks of its prompt. "
            "Set max_num_batched_tokens to max_model_len or larger, or turn "
            "segmented prefill on (kv_segment_size_buckets in neuron_config)."
        )


def _check_vllm_prefill_config() -> None:
    """Run ``check_prefill_chunking`` on the vLLM config of this process.

    The segmented-prefill decision is the model runner's
    (``segmented_prefill_enabled`` of ``vllm_neuron.utils.bucket_utils``). The
    Neuron worker builds the model with the vLLM config set. Outside of a vLLM
    engine, for example in a unit test that builds the model directly, no vLLM
    config is set and the check does not apply.
    """
    from vllm.config import get_current_vllm_config_or_none

    from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return
    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return
    additional = vllm_config.additional_config or {}
    max_num_batched_tokens = scheduler_config.max_num_batched_tokens
    max_model_len = model_config.max_model_len
    check_prefill_chunking(
        max_num_batched_tokens,
        max_model_len,
        segmented_prefill_enabled(
            additional.get("neuron_config") or {},
            max_num_batched_tokens,
            max_model_len,
            vllm_config.cache_config.cache_dtype,
        ),
    )


class GlmOcrForConditionalGeneration(nn.Module):
    """Factory that validates the config and builds the GLM-OCR text decoder.

    The class extends nn.Module and has the methods that vLLM's model registry
    checks, so vLLM treats the architecture as a text generation model. It
    does not implement vLLM's multimodal interface, so vLLM creates no
    multimodal config and serves the checkpoint as a text model. The Neuron
    model runner builds the model through ``from_configs``.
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

        The model runner passes ``text_neuron_config`` and
        ``encoder_neuron_config`` when ``additional_config`` has an
        ``encoder_neuron_config``. This model has no vision encoder, so it
        rejects one.
        """
        if encoder_neuron_config is not None:
            raise ValueError(
                "This GLM-OCR model serves the text decoder only and has no "
                "vision encoder. Remove encoder_neuron_config from "
                "additional_config."
            )
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(neuron_config)
        _check_vllm_prefill_config()

        from .model import GlmOcrTextForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(cls, neuron_config: NeuronConfig | None) -> None:
        """Reject a quantization that this model does not implement.

        Without this check, a typo in the quantization string would build the
        BF16 model. The text config checks (attention bias, activation, tied
        embeddings, RoPE) run in ``GlmOcrTextConfig``, and the TP checks in the
        model, which knows the TP group.
        """
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for GLM-OCR. "
                "Use None or 'bf16'."
            )
