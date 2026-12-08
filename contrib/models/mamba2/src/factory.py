# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the Mamba-2 model on Neuron."""

from typing import Any

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

# The checkpoint dtypes that the implementation reads. It serves BF16.
_CHECKPOINT_DTYPES = (None, torch.bfloat16, "bfloat16")
# The KV cache dtypes that the state layout supports (src/state_cache.py).
_CACHE_DTYPES = ("auto", "bfloat16")
# The block size of a model built outside an engine, for example in a test.
DEFAULT_BLOCK_SIZE = 32


def _current_vllm_config():
    """Return the vLLM config of the engine that builds the model, or None."""
    from vllm.config import get_current_vllm_config_or_none

    return get_current_vllm_config_or_none()


def _get(hf_config, key: str, default=None):
    """Read one field of an HF config object or of a config dict."""
    if isinstance(hf_config, dict):
        return hf_config.get(key, default)
    return getattr(hf_config, key, default)


class Mamba2ForCausalLM(nn.Module):
    """Factory that validates the config and builds the Mamba-2 implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry
    requirements. It keeps the implementation and sends forward() calls to it.

    The class declares no vLLM recurrent-state interface (``IsAttentionFree``,
    ``HasInnerState`` or ``IsHybrid``): each mixer keeps its state in the first
    block of an ordinary paged cache (see ``state_cache.py``).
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
        """Send the forward pass to the implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    # -- Construction -----------------------------------------------------------

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Create the model from the configs. Return the implementation directly."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)
        # The model runner builds the model inside the engine's config context.
        vllm_config = _current_vllm_config()
        cls._validate_engine_config(vllm_config)
        block_size = DEFAULT_BLOCK_SIZE
        if vllm_config is not None and vllm_config.cache_config.block_size:
            block_size = vllm_config.cache_config.block_size

        from .model import Mamba2ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config, block_size=block_size)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Stop at construction if the implementation does not support the config.

        Raises:
            ValueError: The checkpoint is not BF16, is quantized, uses a bias,
                an activation other than silu, no conv bias, or
                ``num_heads * head_dim`` differs from ``expand * hidden_size``,
                or neuron_config sets a quantization.
        """
        torch_dtype = _get(hf_config, "torch_dtype") or _get(hf_config, "dtype")
        if torch_dtype not in _CHECKPOINT_DTYPES:
            raise ValueError(
                f"Mamba-2 on Neuron reads bfloat16 checkpoints only. The config "
                f"has {torch_dtype!r}. Use a bfloat16 checkpoint."
            )
        if _get(hf_config, "quantization_config"):
            raise ValueError(
                "Mamba-2 on Neuron has no quantized weight path. Use an "
                "unquantized checkpoint."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Mamba-2 on Neuron supports no neuron_config quantization "
                f"({quantization!r}). Remove it or set it to 'bf16'."
            )
        intermediate = _get(hf_config, "expand") * _get(hf_config, "hidden_size")
        heads_width = _get(hf_config, "num_heads") * _get(hf_config, "head_dim")
        if heads_width != intermediate:
            raise ValueError(
                f"num_heads * head_dim ({heads_width}) is not equal to "
                f"expand * hidden_size ({intermediate}). The implementation "
                "needs these values to be equal."
            )
        if _get(hf_config, "hidden_act", "silu") != "silu":
            raise ValueError(
                f"Activation {_get(hf_config, 'hidden_act')!r} is not supported. "
                "The implementation supports silu only."
            )
        if _get(hf_config, "use_bias", False):
            raise ValueError(
                "use_bias=True is not supported. The implementation has no "
                "in_proj or out_proj bias."
            )
        if not _get(hf_config, "use_conv_bias", True):
            raise ValueError(
                "use_conv_bias=False is not supported. The implementation adds "
                "the conv1d bias."
            )

    @classmethod
    def _validate_engine_config(cls, vllm_config: Any) -> None:
        """Stop at construction if the engine asks for a feature that is not supported.

        Raises:
            ValueError: The serving dtype is not BF16, the KV cache dtype is
                not BF16, or prefix caching or speculative decoding is on.
        """
        if vllm_config is None:
            return
        model_config = vllm_config.model_config
        if model_config is not None and model_config.dtype != torch.bfloat16:
            raise ValueError(
                f"Mamba-2 on Neuron serves bfloat16 only, not {model_config.dtype}. "
                "Pass --dtype bfloat16."
            )
        cache_config = vllm_config.cache_config
        if cache_config.cache_dtype not in _CACHE_DTYPES:
            raise ValueError(
                f"Mamba-2 on Neuron keeps its recurrent state in a bfloat16 "
                f"cache. --kv-cache-dtype {cache_config.cache_dtype} is not "
                "supported. Leave it unset."
            )
        if cache_config.enable_prefix_caching:
            raise ValueError(
                "Mamba-2 on Neuron does not support prefix caching: a cache "
                "block holds the recurrent state of one request. Pass "
                "--no-enable-prefix-caching."
            )
        if vllm_config.speculative_config is not None:
            raise ValueError(
                "Mamba-2 on Neuron does not support speculative decoding. "
                "Remove the speculative config."
            )
