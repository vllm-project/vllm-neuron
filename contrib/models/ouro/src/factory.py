# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the Ouro model. It validates the config and selects the implementation."""

from typing import Any

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


class OuroForCausalLM(nn.Module):
    """Factory that validates the config and selects the Ouro implementation.

    This class extends ``nn.Module`` and has the attributes that the vLLM
    ``ModelRegistry`` inspects. The Neuron model runner calls
    ``from_configs``, which returns the implementation directly.

    Example:
        >>> model = OuroForCausalLM.from_configs(hf_config, neuron_config)  # doctest: +SKIP
    """

    is_text_generation_model = True

    def __init__(
        self,
        hf_config: PretrainedConfig | None = None,
        neuron_config: NeuronConfig | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self._model = self._select_implementation(hf_config, neuron_config)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Send the forward call to the selected implementation."""
        return self._model(input_ids, positions, *args, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Not used. The Neuron model runner embeds the tokens inside ``forward``."""
        raise NotImplementedError(
            "OuroForCausalLM.embed_input_ids is not available on Neuron. "
            "Use forward, which embeds the input tokens."
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Not used. The Neuron model runner computes the logits inside ``forward``."""
        raise NotImplementedError(
            "OuroForCausalLM.compute_logits is not available on Neuron. "
            "Use forward, which applies the LM head."
        )

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the config and return the Ouro implementation.

        Example:
            >>> model = OuroForCausalLM.from_configs(hf_config, None)  # doctest: +SKIP
        """
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)
        cls._validate_prefill_chunking(neuron_config)
        from .model import OuroForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @staticmethod
    def _get(hf_config: PretrainedConfig | dict | None, key: str) -> Any:
        if hf_config is None:
            return None
        if isinstance(hf_config, dict):
            return hf_config.get(key)
        value = getattr(hf_config, key, None)
        if value is None and hasattr(hf_config, "to_dict"):
            value = hf_config.to_dict().get(key)
        return value

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the configuration is supported.

        The implementation supports unquantized checkpoints with full
        attention on all layers, the default RoPE, SiLU, an untied LM head and
        at least one recurrent step.
        """
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"quantization={quantization!r} is not supported for Ouro. "
                "Use None or 'bf16'."
            )
        if cls._get(hf_config, "quantization_config") is not None:
            raise ValueError(
                "Quantized Ouro checkpoints are not supported. "
                "Use an unquantized BF16 checkpoint."
            )

        rope_scaling = cls._get(hf_config, "rope_scaling")
        rope_parameters = cls._get(hf_config, "rope_parameters")
        for rope_cfg in (rope_scaling, rope_parameters):
            if isinstance(rope_cfg, dict):
                rope_type = rope_cfg.get("rope_type", rope_cfg.get("type", "default"))
                if rope_type not in (None, "default"):
                    raise ValueError(
                        f"RoPE type {rope_type!r} is not supported for Ouro. "
                        "Use a checkpoint with the default RoPE."
                    )

        layer_types = cls._get(hf_config, "layer_types")
        if layer_types is not None and any(t != "full_attention" for t in layer_types):
            raise ValueError(
                "Ouro sliding-window layers are not supported. "
                "Use a checkpoint where all layer_types are 'full_attention'."
            )
        if cls._get(hf_config, "use_sliding_window"):
            raise ValueError(
                "use_sliding_window=True is not supported for Ouro. "
                "Set use_sliding_window to False."
            )

        hidden_act = cls._get(hf_config, "hidden_act")
        if hidden_act not in (None, "silu"):
            raise ValueError(
                f"hidden_act={hidden_act!r} is not supported for Ouro. Use 'silu'."
            )

        # The LM head loads lm_head.weight. A tied checkpoint has no such
        # tensor, so the head would keep uninitialized memory.
        if cls._get(hf_config, "tie_word_embeddings"):
            raise ValueError(
                "tie_word_embeddings=True is not supported for Ouro. "
                "Use a checkpoint with a separate lm_head.weight."
            )

        total_ut_steps = cls._get(hf_config, "total_ut_steps")
        if total_ut_steps is not None and int(total_ut_steps) < 1:
            raise ValueError(
                f"total_ut_steps={total_ut_steps!r} is not supported for Ouro. "
                "Use 1 or more recurrent steps."
            )

    @classmethod
    def _validate_prefill_chunking(cls, neuron_config: NeuronConfig | None) -> None:
        """Reject a chunked prefill that would ignore the cached context.

        Read the scheduler and model limits of the current vLLM config. Without
        a vLLM config (a test that builds the model directly), do nothing.
        """
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None or vllm_config.model_config is None:
            return
        cls.check_prefill_chunking(
            neuron_config,
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.model_config.max_model_len,
        )

    @staticmethod
    def check_prefill_chunking(
        neuron_config: NeuronConfig | None,
        max_num_batched_tokens: int,
        max_model_len: int,
    ) -> None:
        """Raise if a prefill chunk can run without the segmented kernel.

        A prompt longer than ``max_num_batched_tokens`` prefills in chunks.
        Each chunk after the first one must attend to the KV cache of the
        earlier chunks, and only ``NF.segmented_attention`` reads that cache.
        A chunk without a KV segment size runs ``NF.flash_attention`` over its
        own tokens only. The runner gives no KV segment size when
        ``kv_segment_size_buckets`` is empty, or for a prefill bucket that is
        not a multiple of 128 tokens.

        Example:
            >>> from vllm_neuron.model.neuron_config import NeuronConfig
            >>> cfg = NeuronConfig(kv_segment_size_buckets=[1024])
            >>> OuroForCausalLM.check_prefill_chunking(cfg, 1024, 9216)
        """
        if max_num_batched_tokens >= max_model_len:
            return  # Every prompt prefills in one step.
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments:
            raise ValueError(
                f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller "
                f"than max_model_len ({max_model_len}), so a long prompt prefills "
                "in chunks, but segmented prefill is off. A later chunk would "
                "not attend to the earlier chunks. Set max_num_batched_tokens to "
                "512, 1024, 2048, 4096 or 8192, or set kv_segment_size_buckets "
                "in neuron_config, or set max_num_batched_tokens to at least "
                "max_model_len."
            )
        q_buckets = neuron_config.num_batched_tokens_buckets or []
        unsupported = [b for b in q_buckets if b % 128 != 0]
        if unsupported:
            raise ValueError(
                f"num_batched_tokens_buckets {unsupported} are not multiples of "
                "128. The segmented attention kernel does not take these chunk "
                "sizes, so a chunk in such a bucket would not attend to the "
                "earlier chunks of its prompt. Use multiples of 128."
            )
