# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for StableLM model selection based on platform and configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import StableLmConfig


class StableLmForCausalLM(nn.Module):
    """Factory that validates the config and selects the StableLM implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry requirements.
    The factory keeps the selected implementation and sends forward() calls to it.

    Example::

        >>> model = StableLmForCausalLM.from_configs(hf_config, neuron_config)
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

        from .model import StableLmForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the implementation supports the configuration.

        Stop at construction with a clear error. Otherwise an unsupported
        option can cause a shape mismatch in the kernels, or wrong output.

        Raises:
            ValueError: The checkpoint is not BF16 or is quantized, the RoPE
                type is not ``default``, or the rotary dimension is not valid.
            NotImplementedError: The checkpoint uses a StableLM option that
                this implementation does not have.
        """
        torch_dtype = getattr(hf_config, "torch_dtype", None)
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"StableLM on Neuron supports bfloat16 only, but the config has "
                f"{torch_dtype!r}. Use a bfloat16 checkpoint."
            )
        if getattr(hf_config, "quantization_config", None):
            raise ValueError(
                "StableLM on Neuron does not support quantized checkpoints. Use "
                "a bfloat16 checkpoint."
            )

        config = StableLmConfig.from_configs(hf_config)
        unsupported = [
            name
            for name in ("use_qkv_bias", "qk_layernorm", "use_parallel_residual")
            if getattr(config, name)
        ]
        if unsupported:
            raise NotImplementedError(
                f"StableLM on Neuron does not support {unsupported}. The "
                f"implementation supports the stablelm-3b-4e1t layout, which sets "
                f"these flags to False."
            )
        if config.tie_word_embeddings:
            raise NotImplementedError(
                "StableLM on Neuron does not support tied embeddings. Use a "
                "checkpoint with a separate lm_head.weight."
            )
        if config.hidden_act != "silu":
            raise NotImplementedError(
                f"StableLM on Neuron supports hidden_act='silu' only, but the "
                f"config has {config.hidden_act!r}."
            )

        # transformers >= 5 keeps the RoPE type in rope_parameters, earlier
        # versions in rope_scaling. The implementation has the default RoPE only.
        for key in ("rope_parameters", "rope_scaling"):
            rope = getattr(hf_config, key, None)
            if isinstance(rope, dict):
                rope_type = rope.get("rope_type", rope.get("type"))
                if rope_type not in (None, "default"):
                    raise ValueError(
                        f"StableLM {key} {rope!r} is not supported on Neuron. "
                        "Use a checkpoint with the default RoPE (no rope_scaling)."
                    )

        rotary_dim = config.rotary_dim
        if rotary_dim <= 0 or rotary_dim % 2 != 0 or rotary_dim > config.head_dim:
            raise ValueError(
                f"Rotary dimension {rotary_dim} is not valid for head_dim "
                f"{config.head_dim}. Set partial_rotary_factor so that the rotary "
                f"dimension is even and not larger than head_dim."
            )

        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is not None and vllm_config.model_config is not None:
            cls._validate_engine_config(vllm_config)

    @classmethod
    def _validate_engine_config(cls, vllm_config) -> None:
        """Validate the engine settings against what the implementation computes.

        The model runner builds the model inside ``set_current_vllm_config``,
        so the factory sees the engine settings there.

        Raises:
            ValueError: The KV cache is FP8, or a prompt can take more than one
                prefill step while segmented prefill is off.
        """
        cache_config = vllm_config.cache_config
        cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
        # The implementation writes and reads the KV cache in the model dtype,
        # with no KV scales.
        if str(cache_dtype).startswith("fp8"):
            raise ValueError(
                f"StableLM kv_cache_dtype {cache_dtype!r} is not supported on "
                "Neuron. The implementation keeps the KV cache in bfloat16. Use "
                "--kv-cache-dtype auto."
            )

        # Without segmented prefill, a prefill step attends to its own tokens
        # only. A prompt that the scheduler splits over two steps then loses
        # the context of the first step, so refuse that configuration.
        scheduler_config = vllm_config.scheduler_config
        if scheduler_config is None:
            return
        max_model_len = vllm_config.model_config.max_model_len
        max_num_batched_tokens = scheduler_config.max_num_batched_tokens
        if max_num_batched_tokens >= max_model_len:
            return
        from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

        additional_config = vllm_config.additional_config or {}
        if not segmented_prefill_enabled(
            additional_config.get("neuron_config") or {},
            max_num_batched_tokens,
            max_model_len,
            cache_dtype,
        ):
            raise ValueError(
                f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller "
                f"than max_model_len ({max_model_len}), so a prompt can take "
                "more than one prefill step, and segmented prefill is off. "
                "StableLM then attends only to the tokens of each step. Set "
                "--max-num-batched-tokens to --max-model-len or more, or turn "
                "segmented prefill on: set --max-num-batched-tokens to a "
                "supported segment size, or set kv_segment_size_buckets in "
                "neuron_config."
            )
