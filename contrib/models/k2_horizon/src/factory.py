# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for K2 Horizon model selection based on platform and configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

# neuron_config fields of data-parallel sharding that the model does not have.
_DP_FIELDS = (
    "attention_dp_size",
    "embedding_dp_size",
    "lm_head_dp_size",
    "mlp_dp_size",
)


class K2HorizonForCausalLM(nn.Module):
    """Factory that validates the config and selects the K2 Horizon implementation.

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
        """Create the model from the configs. Return the selected implementation."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the config, then make the BF16 implementation."""
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import K2HorizonForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the implementation supports the configuration.

        Stop at construction with a clear error. A configuration that is not
        supported otherwise gives wrong outputs or a shape error deep in the
        kernels.

        Raises:
            ValueError: The checkpoint or the neuron_config has a setting that
                this implementation does not implement.
        """
        from .config import SUPPORTED_ROPE_TYPES, K2HorizonConfig

        config = K2HorizonConfig.from_configs(hf_config)

        if config.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"K2 Horizon on Neuron supports only bfloat16. The config has "
                f"{config.torch_dtype!r}. Use a bfloat16 checkpoint."
            )

        if config.hidden_act != "silu":
            raise ValueError(
                f"K2 Horizon on Neuron supports only hidden_act='silu'. The config "
                f"has {config.hidden_act!r}."
            )

        if isinstance(hf_config, dict):
            quantization_config = hf_config.get("quantization_config")
        else:
            quantization_config = getattr(hf_config, "quantization_config", None)
            if quantization_config is None and hasattr(hf_config, "to_dict"):
                quantization_config = hf_config.to_dict().get("quantization_config")
        if quantization_config:
            raise ValueError(
                "K2 Horizon on Neuron does not support quantized checkpoints. The "
                "config has a quantization_config. Use the BF16 checkpoint."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"K2 Horizon on Neuron does not support neuron_config quantization "
                f"{quantization!r}. Leave it unset or set it to 'bf16'."
            )

        # <-- MODEL-SPECIFIC: the dense subset of the K2 Horizon config.
        sparse_layers = config.sparse_layers
        if sparse_layers:
            raise ValueError(
                f"K2 Horizon on Neuron supports only dense layers. The config "
                f"builds {len(sparse_layers)} MoE layers (num_experts="
                f"{config.num_experts}, layers {sparse_layers[:4]}...); MoE and "
                f"MoVA attention layers are not implemented."
            )
        if config.query_key_norm:
            raise ValueError(
                "K2 Horizon on Neuron does not support query_key_norm=True. Use a "
                "checkpoint without Q/K norms."
            )
        if config.attention_gate_func is not None:
            raise ValueError(
                f"K2 Horizon on Neuron does not support an attention output gate "
                f"(attention_gate_func={config.attention_gate_func!r})."
            )
        if config.rope_head_dim != config.head_dim:
            raise ValueError(
                f"K2 Horizon on Neuron supports only a full-width RoPE. The config "
                f"has rope_head_dim={config.rope_head_dim} and head_dim="
                f"{config.head_dim}."
            )
        if config.attention_bias:
            raise ValueError(
                "K2 Horizon on Neuron does not support attention_bias=True. Use a "
                "checkpoint without biases."
            )
        if config.use_sliding_window:
            raise ValueError(
                "K2 Horizon on Neuron does not support sliding-window attention "
                "(use_sliding_window=True)."
            )
        groups = config.layernorm_num_groups
        if groups < 1 or config.hidden_size % groups != 0:
            raise ValueError(
                f"layernorm_num_groups ({groups}) must be a positive divisor of "
                f"hidden_size ({config.hidden_size})."
            )

        if config.tie_word_embeddings:
            raise ValueError(
                "K2 Horizon on Neuron supports only an untied LM head "
                "(tie_word_embeddings=False)."
            )

        if config.rope_type not in SUPPORTED_ROPE_TYPES:
            raise ValueError(
                f"K2 Horizon on Neuron does not support rope_type "
                f"{config.rope_type!r}. Use one of {SUPPORTED_ROPE_TYPES}."
            )

        for name in _DP_FIELDS:
            size = getattr(neuron_config, name, 1) if neuron_config else 1
            if size != 1:
                raise ValueError(
                    f"K2 Horizon on Neuron does not implement neuron_config "
                    f"{name}={size}. Leave it at 1."
                )
        if neuron_config is not None and getattr(neuron_config, "fp8_packed_kv", False):
            raise ValueError(
                "K2 Horizon on Neuron keeps the KV cache in bfloat16. Leave "
                "neuron_config fp8_packed_kv unset."
            )

    @classmethod
    def _validate_engine_config(
        cls,
        neuron_config: NeuronConfig | None,
        vllm_config,
    ) -> None:
        """Check the engine settings that the model code depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a
        unit test that builds the model directly). A CPU test worker has a
        default config without a model config, so the checks that need the
        model length are skipped there.

        Raises:
            ValueError: The KV cache dtype is not the model dtype, decode
                context parallelism is on, or a prefill in more than one step
                would run without segmented prefill.
        """
        cache_config = getattr(vllm_config, "cache_config", None)
        cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
        if cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                f"K2 Horizon on Neuron keeps the KV cache in bfloat16. The engine "
                f"has kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
            )

        parallel_config = getattr(vllm_config, "parallel_config", None)
        dcp_size = getattr(parallel_config, "decode_context_parallel_size", 1) or 1
        if dcp_size != 1:
            raise ValueError(
                f"K2 Horizon on Neuron does not implement decode context "
                f"parallelism (decode_context_parallel_size={dcp_size})."
            )

        model_config = getattr(vllm_config, "model_config", None)
        max_model_len = getattr(model_config, "max_model_len", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if max_model_len is not None and scheduler_config is not None:
            cls._validate_prefill_config(
                neuron_config,
                max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
                max_model_len=max_model_len,
            )

    @staticmethod
    def _validate_prefill_config(
        neuron_config: NeuronConfig | None,
        max_num_batched_tokens: int,
        max_model_len: int,
    ) -> None:
        """Refuse a chunked prefill that would not read the cached context.

        With segmented prefill on (``kv_segment_size_buckets``), each prefill
        step attends to the tokens of earlier steps through the paged KV cache.
        With it off, a prefill step runs flash attention over its own tokens
        only. A prompt longer than ``max_num_batched_tokens`` then prefills in
        more than one step, and each later step would ignore the earlier ones.

        Raises:
            ValueError: Segmented prefill is off and ``max_num_batched_tokens``
                is smaller than ``max_model_len``.

        Example:
            >>> K2HorizonForCausalLM._validate_prefill_config(None, 2048, 2048)
        """
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"K2 Horizon on Neuron needs segmented prefill when a prompt can "
                f"prefill in more than one step (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}). "
                f"Set kv_segment_size_buckets in neuron_config, or set "
                f"max_num_batched_tokens to max_model_len."
            )
