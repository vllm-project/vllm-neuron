# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for Gemma3 (text) model selection based on the configuration."""

from typing import Any

import torch
import torch.nn as nn

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import FULL_ATTENTION, Gemma3Config, resolve_layer_types


class Gemma3ForCausalLM(nn.Module):
    """Factory that validates the config and selects the Gemma3 implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry. The factory
    keeps the selected implementation and sends forward() calls to it.
    """

    def __init__(
        self,
        hf_config: Any,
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
        cls, hf_config: Any, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Create the model from the configs. Return the selected implementation."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: Any, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the config, then make the BF16 implementation."""
        cls._validate_config(hf_config, neuron_config)

        from .model import Gemma3ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: Any, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the configuration is supported.

        Stop at construction with a clear error. Do not let an unsupported
        config continue to a shape mismatch in a kernel.
        """
        config = Gemma3Config.from_configs(hf_config, neuron_config)

        if config.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"Gemma3 on Neuron supports only the bfloat16 served dtype, not "
                f"{config.torch_dtype}. Set --dtype bfloat16."
            )

        # Only the full-attention variant is implemented. A sliding-window
        # layer needs a separate KV spec and a sliding-window mask.
        layer_types = resolve_layer_types(
            {"layer_types": config.layer_types}, config.num_hidden_layers
        )
        other = sorted({t for t in layer_types if t != FULL_ATTENTION})
        if len(layer_types) != config.num_hidden_layers or other:
            raise ValueError(
                f"Gemma3 on Neuron supports only full attention in all "
                f"{config.num_hidden_layers} layers. The config has layer types "
                f"{other}. Use a checkpoint with full attention in all layers."
            )

        if config.attn_logit_softcapping is not None:
            raise ValueError(
                f"attn_logit_softcapping {config.attn_logit_softcapping} is not "
                "supported. The attention kernels have no soft cap. Use a "
                "checkpoint without an attention soft cap."
            )

        if config.hidden_activation not in ("gelu_pytorch_tanh", "gelu_tanh"):
            raise ValueError(
                f"Activation {config.hidden_activation!r} is not supported. "
                "Gemma3 on Neuron supports only gelu_pytorch_tanh."
            )

        if config.attention_bias:
            raise ValueError(
                "attention_bias is not supported. Use a checkpoint without "
                "attention bias."
            )

        cls._validate_prefill_config()

    @classmethod
    def _validate_prefill_config(cls) -> None:
        """Reject a chunked prefill that would run without segmented prefill.

        Without segmented prefill, ``Gemma3Attention.forward_prefill`` runs
        ``NF.flash_attention`` over the tokens of the step only. A prompt that
        prefills in more than one step would then ignore the tokens of its
        earlier steps, which are already in the KV cache. The model runner of
        the plugin turns segmented prefill on by default when
        ``max_num_batched_tokens`` is below ``max_model_len`` and is a
        supported segment size, and it rejects prefix caching without
        segmented prefill. This check rejects the remaining chunked
        configurations: a token budget below ``max_model_len`` that is not a
        segment size, and an FP8 KV cache without the packed layout.
        """
        from vllm.config import get_current_vllm_config_or_none

        from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None or vllm_config.model_config is None:
            return  # No vLLM config is set, for example in a unit test.
        budget = vllm_config.scheduler_config.max_num_batched_tokens
        max_model_len = vllm_config.model_config.max_model_len
        if budget >= max_model_len:
            return  # Every prompt prefills in one step.
        neuron_config_dict = (vllm_config.additional_config or {}).get(
            "neuron_config"
        ) or {}
        cache_dtype = vllm_config.cache_config.cache_dtype
        if segmented_prefill_enabled(
            neuron_config_dict, budget, max_model_len, cache_dtype
        ):
            return
        raise ValueError(
            f"max_num_batched_tokens ({budget}) is below max_model_len "
            f"({max_model_len}), so a long prompt prefills in more than one "
            "step, but segmented prefill is off (cache dtype "
            f"{cache_dtype!r}). Gemma3 on Neuron then attends only to the "
            "tokens of each step. Set max_num_batched_tokens to 512, 1024, "
            "2048, 4096 or 8192, or set kv_segment_size_buckets in "
            "neuron_config (with an FP8 KV cache, also set fp8_packed_kv), or "
            "set max_num_batched_tokens to at least max_model_len."
        )
