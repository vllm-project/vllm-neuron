# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the DeepSeek-OCR text decoder.

The registered class for the checkpoint architecture
``DeepseekOCRForCausalLM``. It validates the configuration and builds the
BF16 text decoder of ``model.py``. The model serves text generation only: the
vision encoder is not implemented, so vLLM serves the checkpoint as a text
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


def check_parallel_config(enable_expert_parallel: bool) -> None:
    """Reject expert parallelism, which this model does not implement.

    The experts are sharded with tensor parallelism on their intermediate
    dimension.

    Raises:
        ValueError: If expert parallelism is on.

    Example:
        >>> check_parallel_config(False)
    """
    if enable_expert_parallel:
        raise ValueError(
            "Expert parallelism is not implemented for this DeepSeek-OCR model. "
            "Remove --enable-expert-parallel: the experts shard on their "
            "intermediate dimension across the tensor parallel group."
        )


def _check_vllm_config() -> None:
    """Run the prefill and expert-parallel checks on the vLLM config of this process.

    The segmented-prefill decision is the model runner's
    (``segmented_prefill_enabled`` of ``vllm_neuron.utils.bucket_utils``). The
    Neuron worker builds the model with the vLLM config set. Outside of a vLLM
    engine, for example in a unit test that builds the model directly, no vLLM
    config is set and the checks do not apply.
    """
    from vllm.config import get_current_vllm_config_or_none

    from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if parallel_config is not None:
        check_parallel_config(
            bool(getattr(parallel_config, "enable_expert_parallel", False))
        )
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


class DeepseekOCRForCausalLM(nn.Module):
    """Factory that validates the config and builds the DeepSeek-OCR text decoder.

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

        The Neuron platform adds an ``encoder_neuron_config`` for every
        checkpoint config that has a ``vision_config``, and the model runner
        then passes it with ``text_neuron_config``. This model has no vision
        encoder, so it does not use ``encoder_neuron_config``.
        """
        del encoder_neuron_config  # No vision encoder.
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(neuron_config)
        _check_vllm_config()

        from .model import DeepseekOCRTextForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(cls, neuron_config: NeuronConfig | None) -> None:
        """Reject a quantization that this model does not implement.

        Without this check, a typo in the quantization string would build the
        BF16 model. The text config checks (MLA, router mode, bias, tied
        embeddings, RoPE) run in ``DeepseekOCRTextConfig``, and the TP checks
        in the model, which knows the TP group.
        """
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for DeepSeek-OCR. "
                "Use None or 'bf16'."
            )
