# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for StarCoder2 model selection based on platform and configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

# Checkpoint dtypes that the loader can cast to the BF16 compute dtype.
_SUPPORTED_CHECKPOINT_DTYPES = (torch.float32, torch.bfloat16, "float32", "bfloat16")

# HF activation names that are GELU with the tanh approximation.
_SUPPORTED_HIDDEN_ACTS = ("gelu_pytorch_tanh", "gelu_new", "gelu_fast")


class Starcoder2ForCausalLM(nn.Module):
    """Factory that validates the config and selects the StarCoder2 implementation.

    This class extends nn.Module to satisfy the ModelRegistry requirements of vLLM.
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
        """Make the model from the configs. Return the selected implementation."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the config, then make the BF16 implementation."""
        cls._validate_config(hf_config, neuron_config)

        from .model import Starcoder2ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Validate that the implementation supports the configuration.

        Stop at construction with a clear error. A bad configuration can
        otherwise show as a shape mismatch deep in a kernel.
        """
        torch_dtype = getattr(hf_config, "torch_dtype", None) or getattr(
            hf_config, "dtype", None
        )
        if torch_dtype is not None and torch_dtype not in _SUPPORTED_CHECKPOINT_DTYPES:
            raise ValueError(
                f"StarCoder2 checkpoint dtype {torch_dtype!r} is not supported. "
                "Use a float32 or bfloat16 checkpoint."
            )

        if neuron_config is not None and neuron_config.quantization not in (
            None,
            "bf16",
        ):
            raise ValueError(
                f"StarCoder2 quantization {neuron_config.quantization!r} is not "
                'supported. Set neuron_config quantization to "bf16".'
            )

        hidden_act = getattr(hf_config, "hidden_act", "gelu_pytorch_tanh")
        if hidden_act not in _SUPPORTED_HIDDEN_ACTS:
            raise ValueError(
                f"StarCoder2 hidden_act {hidden_act!r} is not supported. "
                f"Use one of {_SUPPORTED_HIDDEN_ACTS}."
            )

        if not getattr(hf_config, "use_bias", True):
            raise ValueError(
                "StarCoder2 with use_bias=False is not supported. "
                "Use a checkpoint that has linear biases."
            )

        rope_parameters = getattr(hf_config, "rope_parameters", None) or {}
        rope_type = rope_parameters.get("rope_type", "default")
        if rope_type != "default":
            raise ValueError(
                f"StarCoder2 rope_type {rope_type!r} is not supported. "
                'Use a checkpoint with rope_type "default".'
            )

        num_heads = hf_config.num_attention_heads
        num_kv_heads = hf_config.num_key_value_heads
        if num_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_attention_heads ({num_heads}) is not a multiple of "
                f"num_key_value_heads ({num_kv_heads})."
            )

        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is not None and vllm_config.model_config is not None:
            cls._validate_engine_config(hf_config, vllm_config)

    @classmethod
    def _validate_engine_config(cls, hf_config: PretrainedConfig, vllm_config) -> None:
        """Validate the engine limits against what the implementation computes.

        Raises:
            ValueError: The KV cache is FP8, ``max_model_len`` is larger than
                the sliding window, or a prompt can take more than one prefill
                step while segmented prefill is off.
        """
        max_model_len = vllm_config.model_config.max_model_len
        cache_config = vllm_config.cache_config
        cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"

        # The implementation writes and reads the KV cache in the model dtype,
        # with no KV scales.
        if str(cache_dtype).startswith("fp8"):
            raise ValueError(
                f"StarCoder2 kv_cache_dtype {cache_dtype!r} is not supported. "
                "The implementation keeps the KV cache in BF16. Use "
                "--kv-cache-dtype auto."
            )

        # The implementation does not apply the sliding window. The result is
        # correct only when each sequence fits in the window.
        sliding_window = getattr(hf_config, "sliding_window", None)
        if sliding_window and max_model_len > sliding_window:
            raise ValueError(
                f"max_model_len ({max_model_len}) is larger than the "
                f"StarCoder2 sliding_window ({sliding_window}). The "
                "Neuron implementation does not apply a sliding window. "
                f"Set --max-model-len to {sliding_window} or less."
            )

        # Without segmented prefill, a prefill step attends to its own tokens
        # only. A prompt that the scheduler splits over two steps then loses
        # the context of the first step, so refuse that configuration.
        scheduler_config = vllm_config.scheduler_config
        if scheduler_config is None:
            return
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
                "StarCoder2 then attends only to the tokens of each step. Set "
                "--max-num-batched-tokens to --max-model-len or more, or turn "
                "segmented prefill on: set --max-num-batched-tokens to 512, "
                "1024, 2048, 4096 or 8192, or set kv_segment_size_buckets in "
                "neuron_config."
            )
