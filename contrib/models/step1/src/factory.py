# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for Step1 model selection based on platform and configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

SEGMENTED_PREFILL_ERROR = (
    "Step1 on Neuron does not support segmented prefill, because the "
    "segmented attention kernel has no ALiBi bias input. Set "
    "max_num_batched_tokens >= max_model_len, and disable prefix caching."
)


def check_prefill_fits_one_step(
    max_model_len: int, max_num_batched_tokens: int
) -> None:
    """Reject an engine config whose prefill can split into several steps.

    The Step1 prefill attends only to the tokens of the current step (the
    ALiBi bias of one step holds the mask of that step). A prompt that is
    longer than ``max_num_batched_tokens`` prefills in more than one step, and
    a later step would ignore the earlier tokens. Step1 has no segmented
    prefill, so every prompt must prefill in one step: ``max_num_batched_tokens``
    must be at least ``max_model_len``.

    Args:
        max_model_len: The maximum model length of the engine.
        max_num_batched_tokens: The token budget of one scheduler step.

    Raises:
        ValueError: If max_num_batched_tokens is smaller than max_model_len.

    Example:
        >>> check_prefill_fits_one_step(2048, 2048)
    """
    if max_num_batched_tokens >= max_model_len:
        return
    raise ValueError(
        f"Step1 on Neuron needs max_num_batched_tokens ({max_num_batched_tokens}) "
        f">= max_model_len ({max_model_len}). Step1 has no segmented prefill, so "
        "a prompt that prefills in more than one step would attend only to its "
        "last chunk. Set --max-num-batched-tokens to max_model_len or more."
    )


def _validate_engine_config() -> None:
    """Apply ``check_prefill_fits_one_step`` to the current vLLM config.

    The Neuron worker builds the model inside ``set_current_vllm_config``. A
    model built outside that context (for example in a unit test) has no
    engine config, and the check does not apply.
    """
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return
    check_prefill_fits_one_step(
        model_config.max_model_len, scheduler_config.max_num_batched_tokens
    )


class Step1ForCausalLM(nn.Module):
    """Factory that validates the config and selects the Step1 implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry requirements.
    The factory keeps the selected implementation and sends forward() calls to it.
    """

    def __init__(
        self,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None,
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
        """Send the forward pass to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Create the model from the configs. Return the implementation directly."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the config. Then make the implementation."""
        cls._validate_config(hf_config, neuron_config)
        _validate_engine_config()

        from .model import Step1ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that this implementation supports the configuration.

        Stop at construction with a clear error. The model constructor checks
        the tensor-parallel degree, because only the model knows the TP group.
        """
        torch_dtype = getattr(hf_config, "dtype", None)
        if torch_dtype is None:
            torch_dtype = getattr(hf_config, "torch_dtype", None)
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"Step1 on Neuron supports only bfloat16. The config has "
                f"{torch_dtype!r}. Use a bfloat16 checkpoint."
            )

        if getattr(hf_config, "quantization_config", None):
            raise ValueError(
                "Step1 on Neuron supports only unquantized checkpoints. The "
                "config has a quantization_config."
            )

        for name in ("attention_bias", "mlp_bias"):
            if getattr(hf_config, name, False):
                raise ValueError(
                    f"Step1 on Neuron supports only projections without bias. "
                    f"The config sets {name}=True."
                )

        if getattr(hf_config, "tie_word_embeddings", False):
            raise ValueError(
                "Step1 on Neuron supports only an untied lm_head. The config "
                "sets tie_word_embeddings=True."
            )

        num_heads = getattr(hf_config, "num_attention_heads", None)
        num_groups = getattr(hf_config, "num_attention_groups", None)
        hidden_size = getattr(hf_config, "hidden_size", None)
        if num_heads and hidden_size and hidden_size % num_heads != 0:
            raise ValueError(
                f"Step1 hidden_size ({hidden_size}) does not divide by "
                f"num_attention_heads ({num_heads})."
            )
        if num_heads and num_groups and num_heads % num_groups != 0:
            raise ValueError(
                f"Step1 num_attention_heads ({num_heads}) does not divide by "
                f"num_attention_groups ({num_groups})."
            )

        # The ALiBi bias goes into the dense attention_cte path. The segmented
        # prefill kernel has no bias input.
        if (
            neuron_config is not None
            and getattr(neuron_config, "kv_segment_size_buckets", None) is not None
        ):
            raise ValueError(SEGMENTED_PREFILL_ERROR)
