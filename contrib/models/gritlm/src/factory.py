# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the GritLM model (text generation) on the Neuron native backend."""

import logging

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

logger = logging.getLogger(__name__)


class GritLMForCausalLM(nn.Module):
    """Factory that validates the config and builds the GritLM implementation.

    vLLM's front end inspects this class to decide that the ``GritLM``
    architecture is a text-generation model, so the class has the vLLM model
    interface (``__init__`` with ``vllm_config`` and ``prefix``, ``forward``,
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

        ``GritLMConfig.from_configs`` validates the checkpoint config, and
        :meth:`_validate_engine_config` the engine settings. Both stop at
        construction with a clear error for an option that the implementation
        does not support, instead of a wrong result deep in the kernels.
        """
        from vllm.config import get_current_vllm_config_or_none

        from .config import GritLMConfig
        from .model import GritLMForCausalLM as Model

        config = GritLMConfig.from_configs(hf_config, neuron_config)
        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(
            config, neuron_config, get_current_vllm_config_or_none()
        )
        model = Model(config)
        logger.info(
            "GritLM: built %s.%s (layers=%d, heads=%d, kv_heads=%d, head_dim=%d, "
            "rope_theta=%s, sliding_window=%s, tie_word_embeddings=%s)",
            type(model).__module__,
            type(model).__qualname__,
            config.num_hidden_layers,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            config.rope_parameters.get("rope_theta"),
            config.sliding_window,
            config.tie_word_embeddings,
        )
        return model

    @classmethod
    def _validate_engine_config(
        cls, config, neuron_config: NeuronConfig | None, vllm_config
    ) -> None:
        """Check the engine settings that the implementation depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a
        unit test that builds the model directly). A CPU test worker has a
        default config without a model config, so the checks that need it are
        skipped there.
        """
        model_config = getattr(vllm_config, "model_config", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        parallel_config = getattr(vllm_config, "parallel_config", None)
        if model_config is not None:
            cls._validate_runner(getattr(model_config, "runner_type", None))
            cls._validate_max_model_len(config, model_config.max_model_len)
            if scheduler_config is not None:
                cls._validate_prefill_config(
                    neuron_config,
                    max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
                    max_model_len=model_config.max_model_len,
                )
        if parallel_config is not None:
            cls._validate_tensor_parallel_size(
                config, parallel_config.tensor_parallel_size
            )

    @staticmethod
    def _validate_runner(runner_type: str | None) -> None:
        """Refuse the pooling runner.

        GritLM embeddings use bidirectional attention and mean pooling over
        an instruction format. This causal decoder does not implement them,
        and the generic pooling conversion of vLLM Neuron would give other
        vectors.

        Raises:
            ValueError: ``runner_type`` is ``"pooling"``.

        Example:
            >>> GritLMForCausalLM._validate_runner("generate")
        """
        if runner_type == "pooling":
            raise ValueError(
                "GritLM on Neuron supports text generation only (--runner "
                "generate). The GritLM embedding mode is not implemented."
            )

    @staticmethod
    def _validate_max_model_len(config, max_model_len: int) -> None:
        """Refuse a context longer than the sliding window.

        The token at position ``q`` attends to the keys at positions
        ``q - sliding_window + 1`` to ``q``. The model runs full causal
        attention, which is the same only while every position is below
        ``sliding_window``, that is for a ``max_model_len`` of at most
        ``sliding_window``.

        Raises:
            ValueError: ``max_model_len`` is larger than ``sliding_window``.

        Example:
            >>> from types import SimpleNamespace
            >>> cfg = SimpleNamespace(sliding_window=4096)
            >>> GritLMForCausalLM._validate_max_model_len(cfg, 4096)
        """
        sliding_window = config.sliding_window
        if sliding_window is not None and max_model_len > sliding_window:
            raise ValueError(
                f"max_model_len {max_model_len} is larger than the GritLM sliding "
                f"window ({sliding_window} tokens). Sliding-window attention is "
                f"not implemented for GritLM on Neuron. Set --max-model-len to "
                f"{sliding_window} or less."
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
            >>> GritLMForCausalLM._validate_prefill_config(None, 2048, 2048)
        """
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"GritLM on Neuron needs segmented prefill when a prompt can "
                f"prefill in more than one step (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}). "
                f"Set kv_segment_size_buckets in neuron_config, or set "
                f"max_num_batched_tokens to max_model_len."
            )

    @staticmethod
    def _validate_tensor_parallel_size(config, tp_size: int) -> None:
        """Refuse a TP size that does not split the attention heads evenly.

        Each rank holds ``num_attention_heads / TP`` query heads. KV heads are
        split when TP divides them and replicated when TP is a multiple of
        them.

        Raises:
            ValueError: TP does not divide the query heads, or is neither a
                divisor nor a multiple of the KV heads.

        Example:
            >>> from types import SimpleNamespace
            >>> cfg = SimpleNamespace(num_attention_heads=32, num_key_value_heads=8)
            >>> GritLMForCausalLM._validate_tensor_parallel_size(cfg, 8)
        """
        num_heads = config.num_attention_heads
        num_kv_heads = config.num_key_value_heads
        if (
            tp_size < 1
            or num_heads % tp_size != 0
            or (num_kv_heads % tp_size != 0 and tp_size % num_kv_heads != 0)
        ):
            raise ValueError(
                f"GritLM on Neuron needs a tensor-parallel size that divides the "
                f"{num_heads} query heads and divides or is a multiple of the "
                f"{num_kv_heads} KV heads. It is {tp_size}."
            )
