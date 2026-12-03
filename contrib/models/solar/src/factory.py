# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for Solar model selection based on platform and configuration."""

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


class SolarForCausalLM(nn.Module):
    """Factory that validates the config and selects the Solar implementation.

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
        cls._validate_engine_config(
            hf_config, neuron_config, get_current_vllm_config_or_none()
        )

        from .model import SolarForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the implementation supports the configuration.

        Stop at construction with a clear error. A configuration that is not
        supported otherwise gives a shape error deep in a kernel, or wrong
        logits with no error.

        Raises:
            ValueError: The checkpoint or the neuron_config has a setting that
                this implementation does not implement.
        """
        from .config import SUPPORTED_ROPE_TYPES, SolarConfig, config_to_dict

        config_dict = config_to_dict(hf_config)
        config = SolarConfig.from_configs(hf_config)

        if config.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"Solar on Neuron supports only bfloat16. The config has "
                f"{config.torch_dtype!r}. Use the bfloat16 checkpoint."
            )

        if config_dict.get("quantization_config"):
            raise ValueError(
                "Solar on Neuron does not support quantized checkpoints. The "
                "config has a quantization_config. Use the bfloat16 checkpoint."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Solar on Neuron does not support neuron_config quantization "
                f"{quantization!r}. Leave it unset or set it to 'bf16'."
            )

        if config.hidden_act != "silu":
            raise ValueError(
                f"Solar on Neuron supports only hidden_act='silu'. The config has "
                f"{config.hidden_act!r}."
            )

        if config.attention_bias or config.mlp_bias:
            raise ValueError(
                "Solar on Neuron does not support attention_bias or mlp_bias. Use "
                "a checkpoint without projection biases."
            )

        if config.tie_word_embeddings:
            raise ValueError(
                "Solar on Neuron supports only an untied LM head "
                "(tie_word_embeddings=False)."
            )

        if config.rope_type not in SUPPORTED_ROPE_TYPES:
            raise ValueError(
                f"Solar on Neuron supports only the default RoPE. The config has "
                f"rope_type {config.rope_type!r}. Use a config without rope_scaling."
            )

        if config.hidden_size % 128 != 0:
            raise ValueError(
                f"hidden_size {config.hidden_size} is not a multiple of 128. The "
                f"QKV and decode attention kernels need a multiple of 128."
            )
        if config.head_dim * config.num_attention_heads != config.hidden_size:
            raise ValueError(
                f"hidden_size ({config.hidden_size}) is not divisible by "
                f"num_attention_heads ({config.num_attention_heads})."
            )

        # <-- MODEL-SPECIFIC: the block skip connection lists.
        for name in ("bskcn_1", "bskcn_2", "bskcn_3", "bskcn_4"):
            for idx in getattr(config, name):
                if not 0 <= idx < config.num_hidden_layers:
                    raise ValueError(
                        f"{name} contains layer {idx}, but the model has "
                        f"{config.num_hidden_layers} layers. Correct {name} in "
                        f"config.json."
                    )
        # A blend needs a stored state from an earlier layer.
        for store_name, blend_name in (("bskcn_1", "bskcn_3"), ("bskcn_2", "bskcn_4")):
            stores = getattr(config, store_name)
            for idx in getattr(config, blend_name):
                if not any(s < idx for s in stores):
                    raise ValueError(
                        f"{blend_name} blends at layer {idx}, but {store_name} has "
                        f"no earlier layer. Correct the bskcn lists in config.json."
                    )
        if len(config.bskcn_tv) != 2:
            raise ValueError(
                f"bskcn_tv must have 2 values (train, eval), but it has "
                f"{len(config.bskcn_tv)}. Correct bskcn_tv in config.json."
            )

        for name in _DP_FIELDS:
            size = getattr(neuron_config, name, 1) if neuron_config else 1
            if size != 1:
                raise ValueError(
                    f"Solar on Neuron does not implement neuron_config "
                    f"{name}={size}. Leave it at 1."
                )
        if neuron_config is not None and getattr(neuron_config, "fp8_packed_kv", False):
            raise ValueError(
                "Solar on Neuron keeps the KV cache in bfloat16. Leave "
                "neuron_config fp8_packed_kv unset."
            )

    @classmethod
    def _validate_engine_config(
        cls,
        hf_config: PretrainedConfig,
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
                context parallelism is on, the model length is longer than the
                sliding window, or a prefill in more than one step would run
                without segmented prefill.
        """
        cache_config = getattr(vllm_config, "cache_config", None)
        cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
        if cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                f"Solar on Neuron keeps the KV cache in bfloat16. The engine has "
                f"kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
            )

        parallel_config = getattr(vllm_config, "parallel_config", None)
        dcp_size = getattr(parallel_config, "decode_context_parallel_size", 1) or 1
        if dcp_size != 1:
            raise ValueError(
                f"Solar on Neuron does not implement decode context parallelism "
                f"(decode_context_parallel_size={dcp_size})."
            )

        model_config = getattr(vllm_config, "model_config", None)
        max_model_len = getattr(model_config, "max_model_len", None)
        if max_model_len is None:
            return
        cls._validate_max_model_len(hf_config, max_model_len)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if scheduler_config is not None:
            cls._validate_prefill_config(
                neuron_config,
                max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
                max_model_len=max_model_len,
            )

    @staticmethod
    def _validate_max_model_len(hf_config: PretrainedConfig, max_model_len: int):
        """Refuse a model length at which the sliding window would mask a key.

        <-- MODEL-SPECIFIC: The model uses full causal attention. The
        checkpoint's attention masks a key only when its distance to the query
        is ``sliding_window`` or more. The largest distance is
        ``max_model_len - 1``, so full attention is exact only when
        ``max_model_len <= sliding_window``.

        Raises:
            ValueError: ``max_model_len`` is larger than ``sliding_window``.

        Example:
            >>> SolarForCausalLM._validate_max_model_len({"sliding_window": 2047}, 2040)
        """
        from .config import config_to_dict

        sliding_window = config_to_dict(hf_config).get("sliding_window")
        if sliding_window is not None and max_model_len > sliding_window:
            raise ValueError(
                f"max_model_len {max_model_len} is larger than the Solar sliding "
                f"window ({sliding_window}), and the sliding window is not "
                f"implemented. Set --max-model-len to {sliding_window} or less."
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
            >>> SolarForCausalLM._validate_prefill_config(None, 2040, 2040)
        """
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"Solar on Neuron needs segmented prefill when a prompt can "
                f"prefill in more than one step (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}). "
                f"Set kv_segment_size_buckets in neuron_config, or set "
                f"max_num_batched_tokens to max_model_len."
            )
