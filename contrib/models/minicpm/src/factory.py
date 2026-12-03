# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for MiniCPM model selection based on configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

# The scale factors change the numerics of every layer. A config without them
# is not a MiniCPM config, so the dataclass defaults must not apply silently.
_REQUIRED_MINICPM_FIELDS = ("scale_emb", "dim_model_base", "scale_depth")

# neuron_config fields of data-parallel sharding that the model does not have.
_DP_FIELDS = (
    "attention_dp_size",
    "embedding_dp_size",
    "lm_head_dp_size",
    "mlp_dp_size",
)


def _config_value(hf_config, name: str, default=None):
    if isinstance(hf_config, dict):
        return hf_config.get(name, default)
    return getattr(hf_config, name, default)


class MiniCPMForCausalLM(nn.Module):
    """Factory that validates the config and selects the MiniCPM implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry. The factory
    stores the selected implementation and sends forward() calls to it.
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
        """Validate the config, then make the BF16 dense implementation."""
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import MiniCPMForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the implementation supports the configuration.

        Stop at construction with a clear error. Do not let a bad config show
        as a shape mismatch in a kernel.

        Raises:
            ValueError: The checkpoint or the neuron_config has a setting that
                this implementation does not implement.
        """
        dtype = _config_value(hf_config, "torch_dtype") or _config_value(
            hf_config, "dtype"
        )
        if dtype is not None and dtype not in (torch.bfloat16, "bfloat16"):
            raise ValueError(
                f"MiniCPM on Neuron supports only bfloat16. The config has "
                f"{dtype!r}. Use a bfloat16 checkpoint."
            )

        missing = [
            f for f in _REQUIRED_MINICPM_FIELDS if _config_value(hf_config, f) is None
        ]
        if missing:
            raise ValueError(
                f"The MiniCPM config has no {missing} fields. Load the config "
                f"with --trust-remote-code so that the MiniCPM config class is used."
            )

        quantization_config = _config_value(hf_config, "quantization_config")
        if quantization_config:
            raise ValueError(
                "MiniCPM on Neuron does not support quantized checkpoints. The "
                "config has a quantization_config. Use a BF16 checkpoint."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"MiniCPM on Neuron does not support neuron_config quantization "
                f"{quantization!r}. Leave it unset or set it to 'bf16'."
            )

        # The MiniCPM-MoE checkpoints have the same architecture string.
        num_experts = _config_value(hf_config, "num_experts")
        if num_experts:
            raise ValueError(
                f"MiniCPM on Neuron implements the dense MLP only. The config "
                f"has num_experts={num_experts!r} (a MiniCPM-MoE checkpoint)."
            )

        hidden_act = _config_value(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"MiniCPM on Neuron supports only hidden_act='silu'. The config "
                f"has {hidden_act!r}."
            )

        if _config_value(hf_config, "attention_bias", False):
            raise ValueError(
                "MiniCPM on Neuron does not support attention_bias=True. Use a "
                "checkpoint without attention biases."
            )

        if not _config_value(hf_config, "tie_word_embeddings", True):
            raise ValueError(
                "MiniCPM on Neuron supports only a tied LM head "
                "(tie_word_embeddings=True)."
            )

        num_heads = _config_value(hf_config, "num_attention_heads")
        hidden_size = _config_value(hf_config, "hidden_size")
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) is not divisible by "
                f"num_attention_heads ({num_heads}). The MiniCPM head_dim is "
                f"hidden_size // num_attention_heads."
            )

        # Only the default RoPE is implemented. The MiniCPM remote code also
        # has linear and dynamic scaling.
        for name in ("rope_scaling", "rope_parameters"):
            scaling = _config_value(hf_config, name)
            if isinstance(scaling, dict):
                rope_type = scaling.get("rope_type", scaling.get("type", "default"))
                if rope_type not in ("default", None):
                    raise ValueError(
                        f"MiniCPM on Neuron supports only the default RoPE. The "
                        f"config has rope_type={rope_type!r}. Remove rope_scaling."
                    )

        for name in _DP_FIELDS:
            size = getattr(neuron_config, name, 1) if neuron_config else 1
            if size != 1:
                raise ValueError(
                    f"MiniCPM on Neuron does not implement neuron_config "
                    f"{name}={size}. Leave it at 1."
                )
        if neuron_config is not None and getattr(neuron_config, "fp8_packed_kv", False):
            raise ValueError(
                "MiniCPM on Neuron keeps the KV cache in bfloat16. Leave "
                "neuron_config fp8_packed_kv unset."
            )

    @classmethod
    def _validate_engine_config(cls, neuron_config: NeuronConfig | None, vllm_config):
        """Check the engine settings that the model code depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a
        unit test that builds the model directly). A CPU test worker can have
        a default config without a model config, so the checks that need the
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
                f"MiniCPM on Neuron keeps the KV cache in bfloat16. The engine "
                f"has kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
            )

        parallel_config = getattr(vllm_config, "parallel_config", None)
        dcp_size = getattr(parallel_config, "decode_context_parallel_size", 1) or 1
        if dcp_size != 1:
            raise ValueError(
                f"MiniCPM on Neuron does not implement decode context "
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
            >>> MiniCPMForCausalLM._validate_prefill_config(None, 2048, 2048)
        """
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"MiniCPM on Neuron needs segmented prefill when a prompt can "
                f"prefill in more than one step (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}). "
                f"Set kv_segment_size_buckets in neuron_config, or set "
                f"max_num_batched_tokens to max_model_len."
            )
