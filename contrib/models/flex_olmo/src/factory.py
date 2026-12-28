# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the FlexOlmo model. It validates the config and builds the model."""

from typing import Any

import torch
import torch.nn as nn

from vllm_neuron.model.neuron_config import NeuronConfig

# TP must divide the 32 Q heads, the 32 KV heads (KV heads are not replicated)
# and the 11008 expert intermediate columns.
_SUPPORTED_TP_DEGREES = (1, 2, 4, 8, 16)


def _get(hf_config, name: str, default: Any = None) -> Any:
    """Read one field from a transformers config object or a config dict."""
    if isinstance(hf_config, dict):
        return hf_config.get(name, default)
    return getattr(hf_config, name, default)


def _rope_type(hf_config) -> str:
    """Return the RoPE type of the config. A config without one uses default RoPE."""
    for key in ("rope_parameters", "rope_scaling"):
        params = _get(hf_config, key)
        if isinstance(params, dict):
            return params.get("rope_type", params.get("type", "default"))
    return "default"


class FlexOlmoForCausalLM(nn.Module):
    """Factory that validates the config and selects the FlexOlmo implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry requirements.
    The factory keeps the selected implementation and sends forward() calls to it.
    """

    def __init__(
        self,
        hf_config,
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
    def from_configs(cls, hf_config, neuron_config: NeuronConfig | None) -> nn.Module:
        """Create the model from the configs. Return the implementation directly."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the configs, then make an instance of the BF16 implementation."""
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import FlexOlmoForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(cls, hf_config, neuron_config: NeuronConfig | None) -> None:
        """Make sure that the implementation supports the checkpoint config.

        The checks stop a bad configuration at construction time with a clear
        message. Without them, the failure is a shape mismatch in a kernel.

        Raises:
            ValueError: The config has a feature that the implementation does
                not have.
        """
        if _get(hf_config, "quantization_config"):
            raise ValueError(
                "FlexOlmo on Neuron does not support a quantized checkpoint. "
                "Use the unquantized checkpoint."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"FlexOlmo on Neuron computes in bfloat16. neuron_config has "
                f"quantization={quantization!r}. Leave it unset or set it to 'bf16'."
            )

        num_experts = _get(hf_config, "num_experts", 7)
        top_k = _get(hf_config, "num_experts_per_tok", 7)
        norm_topk_prob = bool(_get(hf_config, "norm_topk_prob", False))
        # The router applies softmax after top-k. This equals the HF order
        # (softmax over all experts, then top-k) only in these two cases.
        if top_k != num_experts and not norm_topk_prob:
            raise ValueError(
                f"FlexOlmo routing with top_k={top_k}, num_experts={num_experts} "
                "and norm_topk_prob=False is not supported. Set top_k to the "
                "expert count, or use a checkpoint with norm_topk_prob=True."
            )

        hidden_act = _get(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"FlexOlmo on Neuron supports only hidden_act='silu'. The config "
                f"has {hidden_act!r}."
            )

        if _get(hf_config, "attention_bias", False):
            raise ValueError(
                "FlexOlmo on Neuron does not support attention_bias=True. Use a "
                "checkpoint without attention bias."
            )

        # The model loads a separate lm_head.weight.
        if _get(hf_config, "tie_word_embeddings", False):
            raise ValueError(
                "FlexOlmo on Neuron does not support tie_word_embeddings=True. "
                "The implementation loads a separate lm_head.weight."
            )

        rope_type = _rope_type(hf_config)
        if rope_type != "default":
            raise ValueError(
                f"FlexOlmo on Neuron supports only the default RoPE. The config "
                f"has rope_type={rope_type!r}."
            )

    @classmethod
    def _validate_engine_config(
        cls, neuron_config: NeuronConfig | None, vllm_config
    ) -> None:
        """Check the engine settings that the model code depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a
        unit test that builds the model directly). A CPU test worker can have
        a config without a model config; the checks that need it are skipped.

        Raises:
            ValueError: The TP size, the model dtype, the KV cache dtype or the
                prefill chunking is not supported.
        """
        if vllm_config is None:
            return

        parallel_config = getattr(vllm_config, "parallel_config", None)
        tp = getattr(parallel_config, "tensor_parallel_size", None)
        if tp is not None and tp not in _SUPPORTED_TP_DEGREES:
            raise ValueError(
                f"FlexOlmo does not support tensor_parallel_size={tp}. "
                f"Use one of {_SUPPORTED_TP_DEGREES}."
            )

        cache_config = getattr(vllm_config, "cache_config", None)
        cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
        if cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                f"FlexOlmo on Neuron keeps the KV cache in bfloat16. The engine "
                f"has kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
            )

        model_config = getattr(vllm_config, "model_config", None)
        if model_config is None:
            return
        dtype = getattr(model_config, "dtype", None)
        if isinstance(dtype, torch.dtype) and dtype != torch.bfloat16:
            raise ValueError(
                f"FlexOlmo on Neuron computes in bfloat16. The engine has "
                f"dtype={dtype}. Pass --dtype bfloat16 (dtype='bfloat16')."
            )

        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if scheduler_config is not None:
            cls._validate_prefill_config(
                neuron_config,
                max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
                max_model_len=model_config.max_model_len,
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
            >>> FlexOlmoForCausalLM._validate_prefill_config(None, 4096, 4096)
        """
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"FlexOlmo on Neuron needs segmented prefill when a prompt can "
                f"prefill in more than one step (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}). "
                f"Set kv_segment_size_buckets in neuron_config, or set "
                f"max_num_batched_tokens to max_model_len."
            )
