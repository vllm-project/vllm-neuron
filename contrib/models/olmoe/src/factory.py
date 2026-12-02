# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for OLMoE model selection based on platform and configuration."""

from typing import Any

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


def _get(hf_config: PretrainedConfig | dict, key: str, default: Any = None) -> Any:
    """Read one field from a transformers config object or a config dict."""
    if isinstance(hf_config, dict):
        return hf_config.get(key, default)
    return getattr(hf_config, key, default)


def _config_dtype(hf_config: PretrainedConfig | dict) -> Any:
    """Return the checkpoint dtype. transformers 5 names the field ``dtype``."""
    dtype = _get(hf_config, "dtype")
    if dtype is None and isinstance(hf_config, dict):
        dtype = hf_config.get("torch_dtype")
    return dtype


def _rope_type(hf_config: PretrainedConfig | dict) -> str:
    """Return the RoPE type of the config. A config without one uses default RoPE."""
    for key in ("rope_parameters", "rope_scaling"):
        params = _get(hf_config, key)
        if isinstance(params, dict):
            return params.get("rope_type", params.get("type", "default"))
    return "default"


class OlmoeForCausalLM(nn.Module):
    """Factory that validates the config and selects the OLMoE implementation.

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
        """Validate the config. Then make an instance of the BF16 implementation."""
        cls._validate_config(hf_config, neuron_config)
        cls._validate_scheduler_config(neuron_config)

        from .model import OlmoeForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig | dict, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the implementation supports the configuration.

        Stop at construction with a clear error. A configuration that the code
        does not support otherwise causes a shape error deep in the kernels.
        """
        # Only the BF16 variant has an implementation.
        torch_dtype = _config_dtype(hf_config)
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"OLMoE on Neuron supports only bfloat16 checkpoints. The config "
                f"has dtype {torch_dtype!r}."
            )

        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"OLMoE on Neuron supports only quantization=None or 'bf16'. "
                f"neuron_config has quantization={quantization!r}."
            )
        if _get(hf_config, "quantization_config") is not None:
            raise ValueError(
                "OLMoE on Neuron does not support quantized checkpoints. The "
                "config has a quantization_config. Use the BF16 checkpoint."
            )

        # The implementation has no QKV clipping.
        clip_qkv = _get(hf_config, "clip_qkv")
        if clip_qkv is not None:
            raise ValueError(
                f"OLMoE on Neuron does not support clip_qkv "
                f"({clip_qkv}). Use a checkpoint with clip_qkv=null."
            )

        # The implementation has no attention bias.
        if _get(hf_config, "attention_bias", False):
            raise ValueError(
                "OLMoE on Neuron does not support attention_bias=True. Use a "
                "checkpoint without attention bias."
            )

        # The router renormalization is not part of the implementation.
        if _get(hf_config, "norm_topk_prob", False):
            raise ValueError(
                "OLMoE on Neuron supports only norm_topk_prob=False. Use a "
                "checkpoint that does not renormalize the top-k probabilities."
            )

        hidden_act = _get(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"OLMoE on Neuron supports only hidden_act='silu'. The config "
                f"has {hidden_act!r}."
            )

        # The model loads a separate lm_head.weight.
        if _get(hf_config, "tie_word_embeddings", False):
            raise ValueError(
                "OLMoE on Neuron does not support tie_word_embeddings=True. The "
                "implementation loads a separate lm_head.weight."
            )

        # The implementation applies default RoPE only.
        rope_type = _rope_type(hf_config)
        if rope_type != "default":
            raise ValueError(
                f"OLMoE on Neuron supports only the default RoPE. The config has "
                f"rope_type={rope_type!r}."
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
                f"OLMoE on Neuron needs max_num_batched_tokens >= max_model_len "
                f"when segmented prefill is off. max_num_batched_tokens is "
                f"{max_num_batched_tokens} and max_model_len is {max_model_len}, "
                f"so a long prompt prefills in more than one step, and the "
                f"prefill attention of a later step does not read the earlier "
                f"tokens. Set max_num_batched_tokens to max_model_len."
            )
