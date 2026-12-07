# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the Step-3.5-Flash model on the native route."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


def _hf_value(hf_config, name: str, default=None):
    """Return the field ``name`` from a PretrainedConfig, a dict or another object."""
    if isinstance(hf_config, dict):
        return hf_config.get(name, default)
    return getattr(hf_config, name, default)


class Step3p5ForCausalLM(nn.Module):
    """Validate the config and build the Step-3.5-Flash BF16 model.

    This class extends nn.Module to satisfy the vLLM ModelRegistry. The native
    runner calls from_configs, which returns the implementation.

    Example:
        >>> model = Step3p5ForCausalLM.from_configs(hf_config, neuron_config)  # doctest: +SKIP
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

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kw):
        """Send the forward pass to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kw)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Return the selected implementation."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)
        from .model import Step3p5ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Stop early on a config that has no implementation here.

        Only the BF16 checkpoint with sigmoid routing, the head-wise attention
        gate and no attention sinks has an implementation.
        """
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"quantization={quantization!r} is not supported for "
                "Step-3.5-Flash. Use None or 'bf16'."
            )
        if _hf_value(hf_config, "quantization_config"):
            raise ValueError(
                "Step-3.5-Flash on Neuron supports the BF16 checkpoint only. "
                "Use the original BF16 checkpoint."
            )
        dtype = _hf_value(hf_config, "dtype") or _hf_value(hf_config, "torch_dtype")
        if dtype is not None and dtype not in (torch.bfloat16, "bfloat16"):
            raise ValueError(
                f"Step-3.5-Flash on Neuron supports bfloat16 only, not {dtype!r}. "
                "Set --dtype bfloat16."
            )
        if _hf_value(hf_config, "sink", False):
            raise ValueError(
                "Step-3.5-Flash with attention sinks (sink=True) is not supported. "
                "Use a checkpoint with sink=False."
            )
        if not _hf_value(hf_config, "use_head_wise_attn_gate", True):
            raise ValueError(
                "Step-3.5-Flash without the head-wise attention gate is not "
                "supported. Use a checkpoint with use_head_wise_attn_gate=True."
            )
        activation = _hf_value(hf_config, "moe_router_activation", "sigmoid")
        if activation != "sigmoid":
            raise ValueError(
                f"Step-3.5-Flash router activation {activation!r} is not "
                "supported. Use a checkpoint with sigmoid routing."
            )
        if _hf_value(hf_config, "tie_word_embeddings", False):
            raise ValueError(
                "Step-3.5-Flash with tied embeddings is not supported. Use a "
                "checkpoint that has a separate lm_head.weight."
            )
