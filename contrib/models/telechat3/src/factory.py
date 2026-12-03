# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the TeleChat3 model on the Neuron native backend."""

import logging

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

logger = logging.getLogger(__name__)


class TeleChat3ForCausalLM(nn.Module):
    """Factory that validates the config and builds the TeleChat3 implementation.

    vLLM's front end inspects this class to decide that the architecture is a
    text-generation model, so the class has the vLLM model interface
    (``__init__`` with ``vllm_config`` and ``prefix``, ``forward``,
    ``embed_input_ids`` and ``compute_logits``). The Neuron model runner calls
    :meth:`from_configs`, which returns the implementation in ``model.py``.

    This class extends nn.Module to satisfy the vLLM ModelRegistry requirements.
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
        """Validate the config, then make the implementation.

        ``TeleChat3Config.from_configs`` validates the config. It stops at
        construction with a clear error for an option that the implementation
        does not support, instead of a shape mismatch or a wrong result deep
        in the kernels.
        """
        from vllm.config import get_current_vllm_config_or_none

        from .config import TeleChat3Config
        from .model import TeleChat3ForCausalLM as Model

        config = TeleChat3Config.from_configs(hf_config, neuron_config)
        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(
            config, neuron_config, get_current_vllm_config_or_none()
        )
        model = Model(config)
        rope = config.rope_parameters
        logger.info(
            "TeleChat3: built %s.%s (layers=%d, heads=%d, kv_heads=%d, "
            "head_dim=%d, rope_type=%s, rope_theta=%s, factor=%s, "
            "attention_factor=%s)",
            type(model).__module__,
            type(model).__qualname__,
            config.num_hidden_layers,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            rope["rope_type"],
            rope["rope_theta"],
            rope["factor"],
            rope["attention_factor"],
        )
        return model

    @classmethod
    def _validate_engine_config(
        cls, config, neuron_config: NeuronConfig | None, vllm_config
    ) -> None:
        """Check the engine settings that the model code depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a
        unit test that builds the model directly). A CPU test worker has a
        default config without a model config, so the checks are skipped there.
        """
        model_config = getattr(vllm_config, "model_config", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        parallel_config = getattr(vllm_config, "parallel_config", None)
        if model_config is None:
            return
        if parallel_config is not None:
            cls._validate_tensor_parallel_size(
                config.num_attention_heads,
                config.num_key_value_heads,
                parallel_config.tensor_parallel_size,
            )
        if scheduler_config is not None:
            cls._validate_prefill_config(
                neuron_config,
                max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
                max_model_len=model_config.max_model_len,
            )

    @staticmethod
    def _validate_tensor_parallel_size(
        num_heads: int, num_kv_heads: int, tp_size: int
    ) -> None:
        """Refuse a TP degree that does not split the heads evenly.

        Each rank holds ``num_heads / tp_size`` query heads. The KV heads are
        either split (``num_kv_heads / tp_size`` per rank) or replicated (one
        per rank, when ``tp_size`` is a multiple of ``num_kv_heads``).

        Raises:
            ValueError: ``tp_size`` does not divide the query heads, or it
                neither divides nor is a multiple of the KV heads.

        Example:
            >>> TeleChat3ForCausalLM._validate_tensor_parallel_size(48, 8, 8)
        """
        if num_heads % tp_size != 0 or (
            num_kv_heads % tp_size != 0 and tp_size % num_kv_heads != 0
        ):
            raise ValueError(
                f"TeleChat3 on Neuron cannot split {num_heads} query heads and "
                f"{num_kv_heads} KV heads over tensor_parallel_size={tp_size}. "
                f"Use a TP degree that divides {num_heads} and that divides or "
                f"is a multiple of {num_kv_heads}, for example 8."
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
            >>> TeleChat3ForCausalLM._validate_prefill_config(None, 2048, 2048)
        """
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"TeleChat3 on Neuron needs segmented prefill when a prompt can "
                f"prefill in more than one step (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}). "
                f"Set kv_segment_size_buckets in neuron_config, or set "
                f"max_num_batched_tokens to max_model_len."
            )
