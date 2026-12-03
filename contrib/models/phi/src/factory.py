# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for Phi model selection based on platform and configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

_SUPPORTED_HIDDEN_ACTS = ("gelu_new", "gelu_pytorch_tanh")


class PhiForCausalLM(nn.Module):
    """Factory that validates the config and selects the Phi implementation.

    This class extends nn.Module to satisfy the ModelRegistry requirements of vLLM.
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
        """Validate the config, then make the implementation."""
        cls._validate_config(hf_config, neuron_config)

        from .model import PhiForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that this implementation supports the configuration.

        Stop at construction with a clear error. A configuration that is not
        supported otherwise gives a shape mismatch deep in the kernels.
        """
        from .config import PhiConfig

        if isinstance(hf_config, dict):
            quantization_config = hf_config.get("quantization_config")
        else:
            quantization_config = getattr(hf_config, "quantization_config", None)
        if quantization_config:
            raise ValueError(
                "Phi on Neuron does not support quantized checkpoints. Use the "
                "float16 or bfloat16 checkpoint."
            )

        config = PhiConfig.from_configs(hf_config, None)

        if config.hidden_act not in _SUPPORTED_HIDDEN_ACTS:
            raise ValueError(
                f"Phi hidden_act {config.hidden_act!r} is not supported. "
                f"Use one of {_SUPPORTED_HIDDEN_ACTS}."
            )
        rope_scaling = config.rope_scaling or {}
        rope_type = rope_scaling.get("rope_type", rope_scaling.get("type", "default"))
        if rope_type != "default":
            raise ValueError(
                f"Phi rope_type {rope_type!r} is not supported. The model "
                f"implements the default RoPE only."
            )
        if config.qk_layernorm:
            raise ValueError(
                "Phi with qk_layernorm=True is not supported. "
                "Use a checkpoint with qk_layernorm=False."
            )
        if config.tie_word_embeddings:
            raise ValueError(
                "Phi with tie_word_embeddings=True is not supported. "
                "Use a checkpoint that has a separate lm_head."
            )
        if config.num_key_value_heads != config.num_attention_heads:
            raise ValueError(
                f"Phi with num_key_value_heads ({config.num_key_value_heads}) "
                f"different from num_attention_heads "
                f"({config.num_attention_heads}) is not supported."
            )
        rotary_dim = config.rotary_dim
        if rotary_dim % 2 != 0 or not 0 < rotary_dim <= config.head_dim:
            raise ValueError(
                f"Phi rotary_dim ({rotary_dim}) must be even and in "
                f"(0, head_dim={config.head_dim}]. Check partial_rotary_factor."
            )
        if config.head_dim % 2 != 0:
            raise ValueError(f"Phi head_dim ({config.head_dim}) must be even.")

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
        # The implementation writes and reads the KV cache in bfloat16, with
        # no KV scales.
        if str(cache_dtype).startswith("fp8"):
            raise ValueError(
                f"Phi kv_cache_dtype {cache_dtype!r} is not supported on Neuron. "
                "The implementation keeps the KV cache in bfloat16. Use "
                "--kv-cache-dtype auto."
            )

        # Without segmented prefill, a prefill step attends to its own tokens
        # only (NF.flash_attention). A prompt that the scheduler splits over
        # two steps then loses the context of the first step, so refuse that
        # configuration.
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
                "Phi then attends only to the tokens of each step. Set "
                "--max-num-batched-tokens to --max-model-len or more, or turn "
                "segmented prefill on: set --max-num-batched-tokens to a "
                "supported segment size, or set kv_segment_size_buckets in "
                "neuron_config."
            )
