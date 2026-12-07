# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for GLM-4.5 MoE model selection based on configuration."""

from typing import Any

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

# Each KV group pads its Q heads to this count. It must be equal to
# model.PADDED_Q_HEADS_PER_KV_GROUP (a unit test checks it). The factory does
# not import model.py before the checks pass, so that a rejected config fails
# fast.
PADDED_Q_HEADS_PER_KV_GROUP = 16


def _get(hf_config, name: str, default: Any = None) -> Any:
    """Read one field from a transformers config object or a config dict."""
    if isinstance(hf_config, dict):
        value = hf_config.get(name, default)
    else:
        value = getattr(hf_config, name, None)
        if value is None and hasattr(hf_config, "to_dict"):
            value = hf_config.to_dict().get(name, default)
    return default if value is None else value


def _rope_type(hf_config) -> str:
    """Return the RoPE type of the config. A config without one uses default RoPE."""
    for key in ("rope_parameters", "rope_scaling"):
        params = _get(hf_config, key)
        if isinstance(params, dict):
            return params.get("rope_type", params.get("type", "default"))
    return "default"


def supported_tensor_parallel_sizes(hf_config) -> list[int]:
    """Return the TP sizes that the model supports for a config.

    A TP size must satisfy these rules:

    * vLLM requires that it divides the checkpoint's query-head count.
    * Each rank holds one KV head, so it must be a multiple of the KV-head
      count, and it must divide the padded query-head count
      (``PADDED_Q_HEADS_PER_KV_GROUP`` for each KV head).
    * The routed experts shard over the TP group, so it must divide the
      expert count and the MoE intermediate size.
    * The LM head shards the vocabulary, so it must divide the vocabulary size.

    Example::

        >>> supported_tensor_parallel_sizes({
        ...     "num_attention_heads": 96, "num_key_value_heads": 8,
        ...     "n_routed_experts": 128, "moe_intermediate_size": 1408,
        ...     "vocab_size": 151552})
        [8, 16, 32]
    """
    num_heads = _get(hf_config, "num_attention_heads")
    num_kv_heads = _get(hf_config, "num_key_value_heads")
    num_experts = _get(hf_config, "n_routed_experts")
    moe_intermediate = _get(hf_config, "moe_intermediate_size")
    vocab_size = _get(hf_config, "vocab_size")
    padded_q_heads = PADDED_Q_HEADS_PER_KV_GROUP * num_kv_heads
    return [
        tp
        for tp in range(num_kv_heads, padded_q_heads + 1, num_kv_heads)
        if padded_q_heads % tp == 0
        and num_heads % tp == 0
        and num_experts % tp == 0
        and moe_intermediate % tp == 0
        and vocab_size % tp == 0
    ]


class Glm4MoeForCausalLM(nn.Module):
    """Factory that validates config and selects the GLM-4.5 MoE implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry requirements.
    The factory keeps the selected implementation and delegates forward() to it.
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
        """Create the model from configs. Return the selected implementation."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the configs, then make an instance of the BF16 implementation."""
        cls._validate_config(hf_config, neuron_config)
        from vllm.distributed.parallel_state import get_tp_group

        cls._validate_tensor_parallel_size(hf_config, get_tp_group().world_size)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import Glm4MoeForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the model supports the checkpoint configuration.

        The model supports the BF16 GLM-4.5 MoE checkpoints with a single router
        group, QKV bias, no QK-norm, default (partial) RoPE and an untied LM
        head. Stop at construction with a clear error for anything else.
        """
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"quantization={quantization!r} is not supported for GLM-4.5 MoE. "
                "Use None or 'bf16'."
            )
        if _get(hf_config, "quantization_config") is not None:
            raise ValueError(
                "The GLM-4.5 MoE checkpoint has a quantization_config. "
                "Only BF16 checkpoints are supported. Use a BF16 checkpoint."
            )
        torch_dtype = _get(hf_config, "torch_dtype", _get(hf_config, "dtype"))
        if torch_dtype is not None and torch_dtype not in (torch.bfloat16, "bfloat16"):
            raise ValueError(
                f"GLM-4.5 MoE on Neuron supports only bfloat16 checkpoints, got "
                f"{torch_dtype!r}. Use a bfloat16 checkpoint."
            )
        if _get(hf_config, "use_qk_norm", False):
            raise ValueError(
                "use_qk_norm=True is not supported for GLM-4.5 MoE. "
                "Use a checkpoint without QK-norm."
            )
        if not _get(hf_config, "attention_bias", False):
            raise ValueError(
                "attention_bias=False is not supported for GLM-4.5 MoE. "
                "Use a checkpoint with the QKV bias."
            )
        if _get(hf_config, "tie_word_embeddings", False):
            raise ValueError(
                "tie_word_embeddings=True is not supported for GLM-4.5 MoE. "
                "Use a checkpoint with a separate lm_head.weight."
            )
        if _get(hf_config, "hidden_act", "silu") != "silu":
            raise ValueError(
                f"hidden_act={_get(hf_config, 'hidden_act')!r} is not supported "
                "for GLM-4.5 MoE. Use a checkpoint with hidden_act='silu'."
            )
        if _get(hf_config, "n_group", 1) != 1 or _get(hf_config, "topk_group", 1) != 1:
            raise ValueError(
                f"n_group={_get(hf_config, 'n_group')} and "
                f"topk_group={_get(hf_config, 'topk_group')} are not supported for "
                "GLM-4.5 MoE. Use a checkpoint with n_group=1 and topk_group=1."
            )
        rope_type = _rope_type(hf_config)
        if rope_type != "default":
            raise ValueError(
                f"RoPE type {rope_type!r} is not supported for GLM-4.5 MoE. "
                "Use a checkpoint with the default RoPE."
            )
        num_heads = _get(hf_config, "num_attention_heads")
        num_kv_heads = _get(hf_config, "num_key_value_heads")
        if (
            num_heads % num_kv_heads != 0
            or num_heads // num_kv_heads > PADDED_Q_HEADS_PER_KV_GROUP
        ):
            raise ValueError(
                f"{num_heads} Q heads and {num_kv_heads} KV heads are not supported "
                f"for GLM-4.5 MoE. Each KV group must hold a whole number of Q heads, "
                f"at most {PADDED_Q_HEADS_PER_KV_GROUP}."
            )

    @classmethod
    def _validate_tensor_parallel_size(cls, hf_config, tp_size: int) -> None:
        """Refuse a TP size that the model cannot shard.

        Example::

            >>> Glm4MoeForCausalLM._validate_tensor_parallel_size(
            ...     {"num_attention_heads": 96, "num_key_value_heads": 8,
            ...      "n_routed_experts": 128, "moe_intermediate_size": 1408,
            ...      "vocab_size": 151552}, 32)
        """
        supported = supported_tensor_parallel_sizes(hf_config)
        if tp_size not in supported:
            raise ValueError(
                f"Tensor-parallel size {tp_size} is not supported for GLM-4.5 MoE "
                f"with this config. Use one of {supported}."
            )

    @classmethod
    def _validate_engine_config(
        cls, neuron_config: NeuronConfig | None, vllm_config
    ) -> None:
        """Check the engine settings that the prefill path depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a unit
        test that builds the model directly). A CPU test worker has a default
        config without a model config, so the check is skipped there.
        """
        model_config = getattr(vllm_config, "model_config", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if model_config is None or scheduler_config is None:
            return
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

        With segmented prefill on (``kv_segment_size_buckets``), a prefill step
        reads the tokens of the earlier steps from the paged KV cache. With it
        off, a prefill step attends only to its own tokens. A prompt longer than
        ``max_num_batched_tokens`` then prefills in more than one step, and each
        later step would ignore the earlier ones.

        Raises:
            ValueError: Segmented prefill is off and ``max_num_batched_tokens``
                is smaller than ``max_model_len``.

        Example::

            >>> Glm4MoeForCausalLM._validate_prefill_config(None, 2048, 2048)
        """
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"GLM-4.5 MoE on Neuron needs segmented prefill when a prompt can "
                f"prefill in more than one step (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}). Set "
                f"kv_segment_size_buckets in neuron_config, or set "
                f"max_num_batched_tokens to max_model_len."
            )
