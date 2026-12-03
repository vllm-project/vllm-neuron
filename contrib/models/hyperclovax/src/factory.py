# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for HyperCLOVAX model selection based on platform and configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

# The query tile of the segmented attention kernel. A prefill step whose token
# bucket is not a multiple of it runs with full prefill.
_SEGMENTED_Q_TILE = 128

# The checkpoint dtypes that the loader can cast to the bfloat16 compute dtype.
_SUPPORTED_CHECKPOINT_DTYPES = (torch.float32, torch.bfloat16, "float32", "bfloat16")


class HyperCLOVAXForCausalLM(nn.Module):
    """Factory that validates config and selects the HyperCLOVAX implementation.

    This class extends nn.Module to satisfy vLLM's ModelRegistry requirements.
    The factory stores the selected implementation and delegates forward() calls to it.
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
        """Delegate forward pass to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Create model from configs. Returns the selected implementation directly."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Select and instantiate the appropriate implementation based on config."""
        cls._validate_config(hf_config, neuron_config)
        cls._validate_scheduling(neuron_config)

        from .model import HyperCLOVAXForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Validate that the configuration is supported.

        Stop at construction with a clear error. An unsupported configuration
        otherwise causes a shape mismatch deep in the kernels.
        """
        checkpoint_dtype = getattr(hf_config, "dtype", None) or getattr(
            hf_config, "torch_dtype", None
        )
        if (
            checkpoint_dtype is not None
            and checkpoint_dtype not in _SUPPORTED_CHECKPOINT_DTYPES
        ):
            raise ValueError(
                f"HyperCLOVAX on Neuron supports float32 and bfloat16 checkpoints only. "
                f"The checkpoint dtype is {checkpoint_dtype!r}. Use a float32 or a "
                f"bfloat16 checkpoint."
            )

        if getattr(hf_config, "attention_bias", False) or getattr(
            hf_config, "mlp_bias", False
        ):
            raise ValueError(
                "HyperCLOVAX on Neuron does not support attention_bias or mlp_bias. "
                "Use a checkpoint without projection biases."
            )

        rope_parameters = getattr(hf_config, "rope_parameters", None) or {}
        rope_scaling = getattr(hf_config, "rope_scaling", None) or {}
        for rope_cfg in (rope_parameters, rope_scaling):
            rope_type = rope_cfg.get("rope_type", rope_cfg.get("type", "default"))
            if rope_type != "default":
                raise ValueError(
                    f"HyperCLOVAX on Neuron supports the default RoPE only. "
                    f"The config sets rope_type={rope_type!r}."
                )

        hidden_act = getattr(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"HyperCLOVAX on Neuron supports hidden_act='silu' only. "
                f"The config sets {hidden_act!r}."
            )

    @classmethod
    def _validate_scheduling(cls, neuron_config: NeuronConfig | None) -> None:
        """Reject a configuration that can prefill a prompt in more than one step
        without segmented prefill.

        Without segmented prefill (``kv_segment_size_buckets`` unset), the
        prefill path runs flash attention over the tokens of the current step
        only. A second prefill step of the same prompt would then ignore the
        tokens that the first step already wrote to the cache. That happens when
        the token budget of one step is smaller than the model length (the
        scheduler splits a long prompt) and when prefix caching is on (a cache
        hit skips the cached tokens). The vLLM config of the current process
        gives the scheduler settings. Without one (a direct construction in a
        test), there is nothing to check.

        With segmented prefill on, the runner still runs a prefill step with
        full prefill when the step's token bucket is not a multiple of 128 (the
        segmented kernel tiles the query in 128-row blocks). Such a bucket is
        rejected too.

        Raises:
            ValueError: If segmented prefill is off and the token budget is
                smaller than the model length, or prefix caching is on. If
                segmented prefill is on and a prefill token bucket is not a
                multiple of 128.
        """
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None or vllm_config.model_config is None:
            return
        if neuron_config is not None and neuron_config.kv_segment_size_buckets:
            buckets = neuron_config.num_batched_tokens_buckets or []
            uneven = [b for b in buckets if b % _SEGMENTED_Q_TILE]
            if uneven:
                raise ValueError(
                    f"HyperCLOVAX on Neuron with segmented prefill needs prefill "
                    f"token buckets that are multiples of {_SEGMENTED_Q_TILE}. "
                    f"num_batched_tokens_buckets has {uneven}, and a prefill step "
                    f"in such a bucket does not attend to the tokens that earlier "
                    f"steps cached. Remove those buckets."
                )
            return

        max_model_len = vllm_config.model_config.max_model_len
        max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        segmented_hint = (
            "To turn segmented prefill on, set --max-num-batched-tokens to 512, "
            "1024, 2048, 4096 or 8192, smaller than --max-model-len, or set "
            "kv_segment_size_buckets in neuron_config."
        )
        if max_num_batched_tokens is not None and (
            max_num_batched_tokens < max_model_len
        ):
            raise ValueError(
                f"HyperCLOVAX on Neuron needs segmented prefill when "
                f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller than "
                f"max_model_len ({max_model_len}), and segmented prefill is off. "
                f"Without it, a prompt that prefills in more than one step does not "
                f"attend to its earlier tokens. Set --max-num-batched-tokens to at "
                f"least --max-model-len, or turn segmented prefill on. "
                f"{segmented_hint}"
            )
        if getattr(vllm_config.cache_config, "enable_prefix_caching", False):
            raise ValueError(
                "HyperCLOVAX on Neuron needs segmented prefill for prefix caching, "
                "and segmented prefill is off. Without it, a prefill step after a "
                "prefix-cache hit does not attend to the cached tokens. Turn prefix "
                "caching off with --no-enable-prefix-caching, or turn segmented "
                f"prefill on. {segmented_hint}"
            )
