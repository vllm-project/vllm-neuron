# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for LFM2 model selection based on platform and configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

_SUPPORTED_DTYPES = (None, torch.bfloat16, "bfloat16")


def _get(hf_config, key: str, default=None):
    """Read one field of an HF config object or of a config dict."""
    if isinstance(hf_config, dict):
        return hf_config.get(key, default)
    return getattr(hf_config, key, default)


class Lfm2ForCausalLM(nn.Module):
    """Factory that validates the config and selects the LFM2 implementation.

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
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import Lfm2ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the implementation supports the configuration.

        Stop at construction with a clear error. A configuration that is not
        supported otherwise causes a shape error deep in the kernels, or wrong
        outputs.

        Raises:
            ValueError: The checkpoint is not BF16, is quantized, has a conv
                bias, uses a RoPE type other than the default, or has a layer
                type other than ``conv`` and ``full_attention``.
        """
        from .config import Lfm2Config

        torch_dtype = _get(hf_config, "torch_dtype") or _get(hf_config, "dtype")
        if torch_dtype not in _SUPPORTED_DTYPES:
            raise ValueError(
                f"LFM2 on Neuron supports only bfloat16. The config has "
                f"{torch_dtype!r}. Use a bfloat16 checkpoint."
            )

        if _get(hf_config, "quantization_config"):
            raise ValueError(
                "LFM2 on Neuron does not support quantized checkpoints. The "
                "config has a quantization_config. Use the BF16 checkpoint."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"LFM2 on Neuron does not support neuron_config quantization "
                f"{quantization!r}. Leave it unset or set it to 'bf16'."
            )

        if _get(hf_config, "conv_bias", False):
            raise ValueError(
                "LFM2 on Neuron does not support conv_bias=True. Use a "
                "checkpoint with conv_bias=False."
            )

        # The config parse also checks the layer types.
        config = Lfm2Config.from_configs(hf_config)
        rope_type = (config.rope_scaling or {}).get("rope_type", "default")
        if rope_type != "default":
            raise ValueError(
                f"LFM2 on Neuron supports only the default RoPE. The config has "
                f"rope_type {rope_type!r}."
            )

    @classmethod
    def _validate_engine_config(
        cls, neuron_config: NeuronConfig | None, vllm_config
    ) -> None:
        """Check the engine settings that the model code depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a
        unit test that builds the model directly). A CPU test worker has a
        default config without a model config, so the prefill check is skipped
        there.

        Raises:
            ValueError: The KV cache dtype is not the model dtype, or a prefill
                could attend to only part of its context because segmented
                prefill is off.
        """
        cache_config = getattr(vllm_config, "cache_config", None)
        cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
        if cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                f"LFM2 on Neuron keeps the KV cache and the conv state in "
                f"bfloat16. The engine has kv_cache_dtype={cache_dtype!r}. Leave "
                f"--kv-cache-dtype unset."
            )

        model_config = getattr(vllm_config, "model_config", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if model_config is not None and scheduler_config is not None:
            cls._validate_prefill_config(
                neuron_config,
                max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
                max_model_len=model_config.max_model_len,
                enable_prefix_caching=bool(
                    getattr(cache_config, "enable_prefix_caching", False)
                ),
            )

    @staticmethod
    def _validate_prefill_config(
        neuron_config: NeuronConfig | None,
        max_num_batched_tokens: int,
        max_model_len: int,
        enable_prefix_caching: bool = False,
    ) -> None:
        """Refuse a prefill that would not read the cached context.

        With segmented prefill on (``kv_segment_size_buckets``), each prefill
        step attends to the tokens of earlier steps through the paged KV cache.
        With it off, a prefill step runs flash attention over its own tokens
        only. A prompt longer than ``max_num_batched_tokens`` then prefills in
        more than one step, and each later step would ignore the earlier ones.
        A prefix-cache hit has the same problem: the prefill computes only the
        tokens after the cached prefix.

        Raises:
            ValueError: Segmented prefill is off, and ``max_num_batched_tokens``
                is smaller than ``max_model_len`` or prefix caching is on.

        Example:
            >>> Lfm2ForCausalLM._validate_prefill_config(None, 2048, 2048)
        """
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if segments:
            return
        if max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"LFM2 on Neuron needs segmented prefill when a prompt can "
                f"prefill in more than one step (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}). "
                f"Set kv_segment_size_buckets in neuron_config, or set "
                f"max_num_batched_tokens to max_model_len."
            )
        if enable_prefix_caching:
            raise ValueError(
                "LFM2 on Neuron needs segmented prefill with prefix caching, "
                "because a prefill after a prefix-cache hit attends to the "
                "cached tokens. Set kv_segment_size_buckets in neuron_config, "
                "or pass --no-enable-prefix-caching."
            )
