# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for MiniCPM3 model selection based on platform and configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


class MiniCPM3ForCausalLM(nn.Module):
    """Factory that validates the config and selects the MiniCPM3 implementation.

    This class extends nn.Module to satisfy vLLM's ModelRegistry requirements.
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
        """Select and instantiate the implementation based on config."""
        cls._validate_config(hf_config, neuron_config)

        from .model import MiniCPM3ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Validate that the configuration is supported.

        Stop at construction with a clear error. A configuration error must not
        show as a shape mismatch in a kernel.
        """
        # Only the BF16 dense variant is implemented.
        torch_dtype = getattr(hf_config, "torch_dtype", None) or getattr(
            hf_config, "dtype", None
        )
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"MiniCPM3 on Neuron supports only bfloat16, got {torch_dtype!r}. "
                f"Set --dtype bfloat16."
            )

        # The fused MLA weights need a low-rank Q projection (q_a_proj and
        # q_b_proj).
        if getattr(hf_config, "q_lora_rank", 768) is None:
            raise ValueError(
                "MiniCPM3 on Neuron needs q_lora_rank. A checkpoint without the "
                "low-rank Q projection is not supported."
            )

        # The checkpoint has no bias on the attention or MLP projections.
        for name in ("attention_bias", "mlp_bias"):
            if getattr(hf_config, name, False):
                raise ValueError(
                    f"MiniCPM3 on Neuron does not support {name}=True. "
                    f"Use a checkpoint without projection bias."
                )

        if neuron_config is not None and neuron_config.quantization not in (
            None,
            "bf16",
        ):
            raise ValueError(
                f"MiniCPM3 quantization {neuron_config.quantization!r} is not "
                'supported. Set neuron_config quantization to "bf16".'
            )

        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is not None and vllm_config.model_config is not None:
            cls._validate_engine_config(vllm_config)

    @classmethod
    def _validate_engine_config(cls, vllm_config) -> None:
        """Validate the engine settings against what the implementation computes.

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
                f"MiniCPM3 kv_cache_dtype {cache_dtype!r} is not supported. "
                "The implementation keeps the KV cache in BF16. Use "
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
                "MiniCPM3 then attends only to the tokens of each step. Set "
                "--max-num-batched-tokens to --max-model-len or more, or turn "
                "segmented prefill on: set --max-num-batched-tokens to 512, "
                "1024, 2048, 4096 or 8192, or set kv_segment_size_buckets in "
                "neuron_config."
            )
