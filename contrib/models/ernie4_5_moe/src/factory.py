# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the ERNIE 4.5 MoE model: validate the config, then build the model."""

from typing import Any

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


def _get(config: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a ``PretrainedConfig``, a namespace or a dict."""
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _rope_type(hf_config: Any) -> str:
    """Return the RoPE type of the config. A config without one uses default RoPE."""
    for key in ("rope_scaling", "rope_parameters"):
        params = _get(hf_config, key)
        if isinstance(params, dict):
            return params.get("rope_type", params.get("type", "default"))
    return "default"


class Ernie4_5_MoeForCausalLM(nn.Module):
    """Factory that validates the config and selects the ERNIE 4.5 MoE implementation.

    This class extends nn.Module to satisfy vLLM's ModelRegistry requirements.
    vLLM Neuron builds the model through ``from_configs``, which returns the
    implementation in ``model.py`` directly.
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
        """Delegate the forward pass to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Create the model from the configs. Returns the implementation directly."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the config, then make the implementation."""
        cls._validate_config(hf_config, neuron_config)
        cls._validate_scheduler_config(neuron_config)

        from .model import Ernie4_5_MoeForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig | dict, neuron_config: NeuronConfig | None
    ) -> None:
        """Validate that the implementation supports the configuration.

        Stop at construction with a clear error. A configuration that is not
        supported otherwise shows as a shape mismatch in a kernel.
        """
        # A config can have "torch_dtype" and "dtype" together. Check each key,
        # because the two values can be different.
        for dtype_key in ("torch_dtype", "dtype"):
            torch_dtype = _get(hf_config, dtype_key)
            if torch_dtype is not None and torch_dtype not in (
                torch.bfloat16,
                "bfloat16",
            ):
                raise ValueError(
                    f"ERNIE 4.5 MoE on Neuron supports bfloat16 only. The config "
                    f"has {dtype_key}={torch_dtype!r}. Use a bfloat16 checkpoint "
                    "and --dtype bfloat16."
                )
        if _get(hf_config, "use_bias", False):
            raise ValueError(
                "ERNIE 4.5 MoE with use_bias=True is not supported. "
                "Use a checkpoint with use_bias=False."
            )
        rope_type = _rope_type(hf_config)
        if rope_type != "default":
            raise ValueError(
                f"RoPE type {rope_type!r} is not supported. "
                "Use a checkpoint with default RoPE."
            )
        hidden_act = _get(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"ERNIE 4.5 MoE activation {hidden_act!r} is not supported. "
                "Only silu is supported."
            )
        if _get(hf_config, "quantization_config"):
            raise ValueError(
                "Quantized ERNIE 4.5 MoE checkpoints are not supported. "
                "Use the BF16 checkpoint."
            )

    @classmethod
    def _validate_scheduler_config(cls, neuron_config: NeuronConfig | None) -> None:
        """Reject a prefill that splits a prompt without segmented prefill.

        Read the token budget and the context length from the current vLLM
        config. Outside an engine (no current config), skip the check.
        """
        from vllm.config.vllm import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None or vllm_config.model_config is None:
            return
        cls._validate_prefill_chunking(
            neuron_config,
            max_num_batched_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
            max_model_len=vllm_config.model_config.max_model_len,
        )

    @staticmethod
    def _validate_prefill_chunking(
        neuron_config: NeuronConfig | None,
        max_num_batched_tokens: int,
        max_model_len: int,
    ) -> None:
        """Stop when a prefill step can miss the earlier tokens of its prompt.

        Without segmented prefill (no ``kv_segment_size_buckets``), the prefill
        attention reads only the tokens of the current step. A prompt longer
        than ``max_num_batched_tokens`` then prefills in more than one step,
        and each later step ignores the tokens before it.

        Raises:
            ValueError: ``max_num_batched_tokens < max_model_len`` and
                segmented prefill is off.
        """
        segmented = bool(neuron_config and neuron_config.kv_segment_size_buckets)
        if not segmented and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"ERNIE 4.5 MoE on Neuron needs max_num_batched_tokens >= "
                f"max_model_len when segmented prefill is off. "
                f"max_num_batched_tokens is {max_num_batched_tokens} and "
                f"max_model_len is {max_model_len}, so a long prompt prefills "
                f"in more than one step, and the prefill attention of a later "
                f"step does not read the earlier tokens. Set "
                f"max_num_batched_tokens to max_model_len."
            )
