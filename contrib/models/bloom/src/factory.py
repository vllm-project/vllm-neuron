# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for Bloom model selection based on platform and configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

# The ALiBi bias uses 5 extra dims in each attention head. The head dim plus
# these dims must fit in the padded head dim of the attention kernels.
ALIBI_EXTRA_DIMS = 5
PADDED_HEAD_DIM = 128

# The ALiBi position features hold pos // 256 and pos % 256. bfloat16 holds
# each integer up to 256 exactly, so the features are exact for positions
# below 256 * 256.
MAX_EXACT_POSITIONS = 256 * 256


def check_max_model_len(max_model_len: int) -> None:
    """Reject a model length that the ALiBi position features cannot encode.

    Args:
        max_model_len: The maximum model length of the engine.

    Raises:
        ValueError: If max_model_len is larger than MAX_EXACT_POSITIONS.

    Example:
        >>> check_max_model_len(2048)
    """
    if max_model_len > MAX_EXACT_POSITIONS:
        raise ValueError(
            f"Bloom max_model_len ({max_model_len}) is larger than "
            f"{MAX_EXACT_POSITIONS}. The ALiBi position features are exact only "
            f"for positions below {MAX_EXACT_POSITIONS}. Set --max-model-len to "
            f"{MAX_EXACT_POSITIONS} or less."
        )


def check_prefill_fits_one_step(
    max_model_len: int, max_num_batched_tokens: int, segmented_prefill: bool
) -> None:
    """Reject a prefill that can split into steps without segmented prefill.

    Without segmented prefill, the prefill path attends only to the tokens of
    the current step (``NF.flash_attention`` over the K/V it just projected).
    A prompt that is longer than ``max_num_batched_tokens`` prefills in more
    than one step, and the later steps would then ignore the earlier tokens.
    A prompt prefills in one step when ``max_num_batched_tokens`` is at least
    ``max_model_len``.

    Args:
        max_model_len: The maximum model length of the engine.
        max_num_batched_tokens: The token budget of one scheduler step.
        segmented_prefill: True when the engine runs segmented prefill.

    Raises:
        ValueError: If a prompt can prefill in more than one step and
            segmented prefill is off.

    Example:
        >>> check_prefill_fits_one_step(2048, 2048, segmented_prefill=False)
    """
    if segmented_prefill or max_num_batched_tokens >= max_model_len:
        return
    raise ValueError(
        f"Bloom with max_num_batched_tokens ({max_num_batched_tokens}) smaller "
        f"than max_model_len ({max_model_len}) needs segmented prefill, and "
        "segmented prefill is off for this configuration. A prompt longer than "
        "one step would attend only to its last chunk. Set "
        "--max-num-batched-tokens to max_model_len or more, or enable "
        "segmented prefill with neuron_config kv_segment_size_buckets."
    )


def _validate_engine_config() -> None:
    """Apply the engine checks to the current vLLM config.

    The checks are check_max_model_len and check_prefill_fits_one_step.

    The model runner builds the model inside ``set_current_vllm_config``. A
    model built outside that context (for example in a unit test) has no
    engine config, and the check does not apply.
    """
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return

    from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

    max_model_len = model_config.max_model_len
    budget = scheduler_config.max_num_batched_tokens
    check_max_model_len(max_model_len)
    neuron_config_dict = (vllm_config.additional_config or {}).get(
        "neuron_config"
    ) or {}
    segmented = segmented_prefill_enabled(
        neuron_config_dict,
        budget,
        max_model_len,
        vllm_config.cache_config.cache_dtype,
    )
    check_prefill_fits_one_step(max_model_len, budget, segmented)


class BloomForCausalLM(nn.Module):
    """Factory that validates the config and selects the Bloom implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry requirements.
    The factory stores the selected implementation and sends forward() calls
    to it.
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
        """Validate the config. Then make the BF16 implementation."""
        cls._validate_config(hf_config, neuron_config)
        _validate_engine_config()

        from .model import BloomForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Check that this implementation supports the configuration.

        Stop at construction with a clear error. A bad config otherwise causes
        a shape mismatch deep in the kernels.
        """
        from .config import BloomConfig

        config = BloomConfig.from_configs(hf_config, neuron_config)

        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError(
                f"Bloom hidden_size ({config.hidden_size}) does not divide by "
                f"n_head ({config.num_attention_heads}). Use a valid Bloom config."
            )
        if config.head_dim + ALIBI_EXTRA_DIMS > PADDED_HEAD_DIM:
            raise ValueError(
                f"Bloom head_dim ({config.head_dim}) is too large for the ALiBi "
                f"layout. The maximum is {PADDED_HEAD_DIM - ALIBI_EXTRA_DIMS}."
            )
        quantization = getattr(hf_config, "quantization_config", None)
        if quantization:
            raise ValueError(
                "This Bloom implementation supports unquantized checkpoints "
                "only. Remove quantization_config, or use an unquantized "
                "checkpoint."
            )
