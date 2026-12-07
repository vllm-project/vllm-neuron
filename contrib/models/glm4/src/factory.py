# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for GLM-4 model selection based on platform and configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

# The segmented attention kernel needs a query length that is a multiple of
# 128. The model runner sends a prefill step with another padded length to the
# full-prefill path, even when segmented prefill is on.
_SEGMENTED_Q_MULTIPLE = 128


def check_prefill_chunking(
    kv_segment_size_buckets: list[int] | None,
    num_batched_tokens_buckets: list[int] | None,
    max_num_batched_tokens: int,
    max_model_len: int,
) -> None:
    """Reject a configuration in which a prefill chunk can ignore cached tokens.

    The full-prefill path of ``model.py`` (``NF.flash_attention``) attends only
    to the tokens of its own step. That is correct only when no earlier token
    of the same prompt is in the KV cache. A prompt prefills in more than one
    step when ``max_num_batched_tokens`` is below ``max_model_len``. Each step
    after the first must then take the segmented path, which reads the earlier
    tokens from the paged KV cache.

    Args:
        kv_segment_size_buckets: The resolved ``neuron_config`` value. None
            means that segmented prefill is off.
        num_batched_tokens_buckets: The resolved prefill buckets, or None.
        max_num_batched_tokens: The scheduler token budget of one step.
        max_model_len: The maximum model length.

    Raises:
        ValueError: If a prompt can prefill in more than one step and a step
            after the first can reach the full-prefill path.

    Example::

        >>> check_prefill_chunking(None, [9216], 9216, 9216)  # one step
        >>> check_prefill_chunking([1024], [1024], 1024, 9216)  # segmented

    ``check_prefill_chunking(None, [1000], 1000, 9216)`` raises, because
    segmented prefill is off and a 9216-token prompt takes 10 steps.
    """
    if max_num_batched_tokens >= max_model_len:
        return
    if not kv_segment_size_buckets:
        raise ValueError(
            f"GLM-4 on Neuron needs segmented prefill when "
            f"max_num_batched_tokens ({max_num_batched_tokens}) is below "
            f"max_model_len ({max_model_len}), but segmented prefill is off. "
            f"A prompt longer than max_num_batched_tokens prefills in more "
            f"than one step, and the full-prefill path does not attend to the "
            f"tokens of the earlier steps. Set max_num_batched_tokens to 512, "
            f"1024, 2048, 4096 or 8192, or at least max_model_len, or set "
            f"kv_segment_size_buckets in neuron_config."
        )
    bad = [b for b in num_batched_tokens_buckets or [] if b % _SEGMENTED_Q_MULTIPLE]
    if bad:
        raise ValueError(
            f"num_batched_tokens_buckets {bad} are not multiples of "
            f"{_SEGMENTED_Q_MULTIPLE}. A prefill step with such a bucket runs "
            f"the full-prefill path, which does not attend to the tokens of "
            f"the earlier steps of the prompt. Use buckets that are multiples "
            f"of {_SEGMENTED_Q_MULTIPLE}."
        )


class Glm4ForCausalLM(nn.Module):
    """Factory that validates the config and selects the GLM-4 implementation.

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
        """Create the model from configs. Return the selected implementation."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the config, then make the implementation."""
        cls._validate_config(hf_config, neuron_config)
        cls._validate_prefill_chunking(neuron_config)

        from .model import Glm4ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the implementation supports the configuration.

        Stop at construction with a clear error. A wrong configuration can
        otherwise cause a shape mismatch deep in the kernels.
        """
        # Only the BF16 dense variant is implemented.
        torch_dtype = getattr(hf_config, "torch_dtype", None)
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"GLM-4 on Neuron supports only bfloat16. The config has "
                f"{torch_dtype!r}. Use a bfloat16 checkpoint."
            )

        quantization_config = getattr(hf_config, "quantization_config", None)
        if quantization_config:
            raise ValueError(
                "GLM-4 on Neuron does not support a quantized checkpoint. "
                "Use the bfloat16 checkpoint."
            )

        # The attention has no bias path. GLM-4-0414 checkpoints have no QKV bias.
        if getattr(hf_config, "attention_bias", False):
            raise ValueError(
                "GLM-4 on Neuron does not support attention_bias=True. "
                "Use a GLM-4-0414 checkpoint without a QKV bias."
            )

        # The fused RoPE layout permutes the rotary part of each Q/K head.
        # The rotary part must be an even number of dimensions inside the head.
        head_dim = getattr(hf_config, "head_dim", None) or (
            hf_config.hidden_size // hf_config.num_attention_heads
        )
        factor = getattr(hf_config, "partial_rotary_factor", None)
        if factor is None:
            rope_parameters = getattr(hf_config, "rope_parameters", None) or {}
            factor = rope_parameters.get("partial_rotary_factor", 1.0)
        rotary_dim = int(head_dim * factor)
        if rotary_dim <= 0 or rotary_dim > head_dim or rotary_dim % 2 != 0:
            raise ValueError(
                f"Rotary dimension {rotary_dim} is not valid for head_dim "
                f"{head_dim}. Set partial_rotary_factor to give an even value "
                f"from 2 to head_dim."
            )

        # Only the default RoPE is implemented. Glm4Config keeps no scaling
        # settings, so another RoPE type would silently run as the default.
        rope = getattr(hf_config, "rope_parameters", None)
        if not isinstance(rope, dict):
            rope = getattr(hf_config, "rope_scaling", None)
        rope = rope if isinstance(rope, dict) else {}
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        if rope_type != "default":
            raise ValueError(
                f"GLM-4 on Neuron supports only the default RoPE. The config "
                f"has rope_type {rope_type!r}. Use a checkpoint without RoPE "
                f"scaling."
            )

    @classmethod
    def _validate_prefill_chunking(cls, neuron_config: NeuronConfig | None) -> None:
        """Run ``check_prefill_chunking`` with the limits of the running engine.

        The model runner resolves ``kv_segment_size_buckets`` and
        ``num_batched_tokens_buckets`` in ``neuron_config`` before it builds
        the model, and the worker sets the vLLM config context. Without a
        ``neuron_config`` or a vLLM config context there is no engine, so
        there is no prefill schedule to check.
        """
        if neuron_config is None:
            return
        from vllm.config import get_current_vllm_config

        try:
            vllm_config = get_current_vllm_config()
        except AssertionError:
            # vLLM raises AssertionError outside set_current_vllm_config().
            return
        check_prefill_chunking(
            kv_segment_size_buckets=neuron_config.kv_segment_size_buckets,
            num_batched_tokens_buckets=neuron_config.num_batched_tokens_buckets,
            max_num_batched_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
            max_model_len=vllm_config.model_config.max_model_len,
        )
