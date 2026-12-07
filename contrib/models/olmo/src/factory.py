# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for OLMo model selection based on platform and configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

# The checkpoint stores FP32 or BF16 weights. The model computes in BF16.
_SUPPORTED_CHECKPOINT_DTYPES = (torch.float32, torch.bfloat16, "float32", "bfloat16")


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
        f"OLMo with max_num_batched_tokens={max_num_batched_tokens} below "
        f"max_model_len={max_model_len} needs segmented prefill: a prompt "
        "longer than max_num_batched_tokens prefills in more than one step, "
        "and without segmented prefill a later step does not attend to the "
        "tokens of the earlier steps. Set max_num_batched_tokens to "
        "max_model_len, or to a supported segment size (512, 1024, 2048, 4096 "
        "or 8192) below it, which turns segmented prefill on."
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
            f"OLMo does not support kv_cache_dtype={cache_dtype!r}: the model "
            "has no KV cache scales. Use the default kv_cache_dtype."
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


class OlmoForCausalLM(nn.Module):
    """Factory that validates the config and selects the OLMo implementation.

    This class extends nn.Module to satisfy vLLM's ModelRegistry requirements.
    The factory stores the selected implementation and sends forward() calls to it.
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
        """Validate the config. Then make the BF16 implementation."""
        cls._validate_config(hf_config, neuron_config)
        _check_engine_config()

        from .model import OlmoForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that this implementation supports the configuration.

        Stop at construction with a clear error. An unsupported configuration
        otherwise gives incorrect numerics or a kernel shape error.
        """
        torch_dtype = getattr(hf_config, "torch_dtype", None)
        if torch_dtype is not None and torch_dtype not in _SUPPORTED_CHECKPOINT_DTYPES:
            raise ValueError(
                f"OLMo checkpoint dtype {torch_dtype!r} is not supported. "
                "Use a float32 or bfloat16 checkpoint."
            )

        # HF clamps Q/K/V to [-clip_qkv, clip_qkv] when clip_qkv is set. The
        # fused decode kernel has no clamp step, so reject the setting.
        clip_qkv = getattr(hf_config, "clip_qkv", None)
        if clip_qkv is not None:
            raise ValueError(
                f"OLMo clip_qkv={clip_qkv} is not supported. "
                "Use a checkpoint with clip_qkv set to null."
            )

        if getattr(hf_config, "attention_bias", False):
            raise ValueError(
                "OLMo attention_bias=True is not supported. "
                "Use a checkpoint without attention bias."
            )

        # transformers 5 keeps the RoPE type in ``rope_parameters``. Earlier
        # versions keep it in ``rope_scaling``.
        for name in ("rope_scaling", "rope_parameters"):
            rope = getattr(hf_config, name, None)
            if not isinstance(rope, dict):
                continue
            rope_type = rope.get("rope_type") or rope.get("type") or "default"
            if rope_type != "default":
                raise ValueError(
                    f"OLMo {name} {rope!r} is not supported. "
                    "Use a checkpoint with default RoPE."
                )
