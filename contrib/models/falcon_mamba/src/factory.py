# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the FalconMamba model on the native Neuron route."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .state_cache import STATE_BLOCK_SIZE

_SUPPORTED_DTYPE = torch.bfloat16


def _get(hf_config, key: str, default=None):
    """Read one field of an HF config object or of a config dict."""
    if isinstance(hf_config, dict):
        return hf_config.get(key, default)
    return getattr(hf_config, key, default)


def _current_vllm_config():
    """Return the engine config, or None outside an engine.

    The runner builds the model inside ``set_current_vllm_config``.
    """
    from vllm.config import get_current_vllm_config_or_none

    return get_current_vllm_config_or_none()


def _serving_dtype(vllm_config) -> torch.dtype | None:
    """Return the dtype that the engine resolved from ``--dtype``, or None.

    vLLM resolves ``--dtype`` into ``model_config.dtype`` and does not change
    ``hf_config.torch_dtype``.
    """
    model_config = getattr(vllm_config, "model_config", None)
    dtype = getattr(model_config, "dtype", None)
    return dtype if isinstance(dtype, torch.dtype) else None


class FalconMambaForCausalLM(nn.Module):
    """Factory that validates the config and builds the FalconMamba model.

    This class extends nn.Module to satisfy the vLLM ModelRegistry requirements.
    The factory keeps the model and sends forward() calls to it.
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
        """Send the forward pass to the model."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None,
        torch_dtype: torch.dtype | None = None,
    ) -> nn.Module:
        """Create the model. Return the model directly."""
        return cls._select_implementation(hf_config, neuron_config, torch_dtype)

    @classmethod
    def _select_implementation(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None,
        torch_dtype: torch.dtype | None = None,
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)
        vllm_config = _current_vllm_config()
        cls._validate_engine_config(vllm_config)
        if torch_dtype is None:
            torch_dtype = _serving_dtype(vllm_config) or _SUPPORTED_DTYPE
        if torch_dtype != _SUPPORTED_DTYPE:
            raise ValueError(
                f"FalconMamba on Neuron supports the bfloat16 serving dtype only, "
                f"got {torch_dtype}. Pass --dtype bfloat16."
            )

        from .model import FalconMambaForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config, torch_dtype=torch_dtype)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Refuse a checkpoint config that this implementation does not support.

        Raises:
            ValueError: The checkpoint has an in_proj or out_proj bias, an
                activation other than silu, or a quantization config, or the
                neuron_config sets a quantization other than bf16.
        """
        if _get(hf_config, "use_bias", False):
            raise ValueError(
                "use_bias=True is not supported. Use a FalconMamba checkpoint "
                "without in_proj and out_proj bias."
            )
        hidden_act = _get(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"hidden_act {hidden_act!r} is not supported. "
                "This implementation supports silu only."
            )
        if _get(hf_config, "quantization_config") is not None:
            raise ValueError(
                "A quantized FalconMamba checkpoint is not supported. "
                "Use a checkpoint without quantization_config."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"neuron_config quantization {quantization!r} is not supported. "
                "Leave it unset or set it to 'bf16'."
            )

    @classmethod
    def _validate_engine_config(cls, vllm_config) -> None:
        """Check the engine settings that the state cache depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a unit
        test that builds the model directly). A CPU test worker has a default
        config without a model config, so the checks are skipped there.

        Raises:
            ValueError: The block size is not ``STATE_BLOCK_SIZE``, the KV cache
                dtype is not the model dtype, prefix caching is on, or
                speculative decoding is on.
        """
        if getattr(vllm_config, "model_config", None) is None:
            return
        cache_config = getattr(vllm_config, "cache_config", None)
        if cache_config is not None:
            block_size = getattr(cache_config, "block_size", None)
            if block_size is not None and block_size != STATE_BLOCK_SIZE:
                raise ValueError(
                    f"FalconMamba on Neuron keeps each state in one "
                    f"{STATE_BLOCK_SIZE}-token cache block, but the block size is "
                    f"{block_size}. Pass --block-size {STATE_BLOCK_SIZE}."
                )
            cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
            if cache_dtype not in ("auto", "bfloat16"):
                raise ValueError(
                    f"FalconMamba on Neuron keeps its state in a bfloat16 cache, "
                    f"but kv_cache_dtype is {cache_dtype!r}. Leave "
                    "--kv-cache-dtype unset."
                )
            if getattr(cache_config, "enable_prefix_caching", False):
                raise ValueError(
                    "FalconMamba on Neuron does not support prefix caching: the "
                    "state of a request is in its first cache block, and a shared "
                    "prefix block would give another request's state. Pass "
                    "--no-enable-prefix-caching."
                )
        if getattr(vllm_config, "speculative_config", None) is not None:
            raise ValueError(
                "FalconMamba on Neuron does not support speculative decoding. "
                "Remove the speculative config."
            )
