# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the Kimi-VL text decoder.

The registry name is ``KimiVLForConditionalGeneration``, the architecture in
the checkpoint ``config.json``. The factory builds the text decoder only. The
MoonViT vision encoder and the multimodal projector are not implemented, and
the class does not declare multimodal support to vLLM, so vLLM serves the
checkpoint as a text model.
"""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import config_dtype, normalize_rope_scaling


def _text_config(hf_config: PretrainedConfig) -> PretrainedConfig:
    return getattr(hf_config, "text_config", None) or hf_config


class KimiVLForConditionalGeneration(nn.Module):
    """Factory that validates the config and builds the Kimi-VL text decoder.

    This class extends nn.Module to satisfy the vLLM ModelRegistry. The runner
    calls ``from_configs``, which returns the implementation directly.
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
        self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kwargs
    ):
        """Send the forward call to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        *,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config=None,
    ) -> nn.Module:
        """Create the model from the configs. Return the implementation.

        The platform adds an encoder config when the HF config has a
        ``vision_config``, and the runner then gives the text config as
        ``text_neuron_config``. This implementation has no encoder, so the
        method ignores ``encoder_neuron_config``.

        Example:
            >>> model = KimiVLForConditionalGeneration.from_configs(  # doctest: +SKIP
            ...     hf_config, neuron_config
            ... )
        """
        if neuron_config is not None and text_neuron_config is not None:
            raise ValueError(
                "Both neuron_config and text_neuron_config are set. Give only "
                "one of the two arguments."
            )
        if text_neuron_config is not None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        from vllm.config import get_current_vllm_config_or_none

        cls.validate_config(hf_config)
        cls.validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import KimiVLForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @staticmethod
    def validate_config(hf_config: PretrainedConfig) -> None:
        """Reject a config that this implementation does not support.

        Example:
            >>> KimiVLForConditionalGeneration.validate_config(  # doctest: +SKIP
            ...     hf_config
            ... )
        """
        text = _text_config(hf_config)

        def get(name, default=None):
            return getattr(text, name, default)

        dtype = config_dtype(text) or config_dtype(hf_config)
        if dtype not in (None, torch.bfloat16, "bfloat16"):
            raise ValueError(
                f"Kimi-VL on Neuron supports bfloat16 weights only, got {dtype!r}. "
                "Use the original bfloat16 checkpoint."
            )
        quant = get("quantization_config") or getattr(
            hf_config, "quantization_config", None
        )
        if quant:
            raise ValueError(
                "Kimi-VL on Neuron does not support a quantized checkpoint. Use "
                "the original bfloat16 checkpoint."
            )
        if get("q_lora_rank") is not None:
            raise ValueError(
                f"q_lora_rank={get('q_lora_rank')} is not supported. This "
                "implementation supports a direct q_proj (q_lora_rank=None) only."
            )
        for rope_field in ("rope_scaling", "rope_parameters"):
            value = get(rope_field)
            if isinstance(value, dict):
                value = normalize_rope_scaling(value)
            if value:
                raise ValueError(
                    f"{rope_field}={value} is not supported. This implementation "
                    "supports default RoPE only."
                )
        if get("n_group", 1) != 1 or get("topk_group", 1) != 1:
            raise ValueError(
                f"n_group={get('n_group')} and topk_group={get('topk_group')} are "
                "not supported. This implementation supports n_group=1 only."
            )
        if get("topk_method", "noaux_tc") != "noaux_tc" or (
            get("scoring_func", "sigmoid") != "sigmoid"
        ):
            raise ValueError(
                f"Router topk_method={get('topk_method')!r} with "
                f"scoring_func={get('scoring_func')!r} is not supported. This "
                "implementation supports noaux_tc with sigmoid only."
            )
        if get("hidden_act", "silu") != "silu":
            raise ValueError(
                f"hidden_act={get('hidden_act')!r} is not supported. This "
                "implementation supports silu only."
            )
        if get("attention_bias", False):
            raise ValueError(
                "attention_bias=True is not supported. This implementation "
                "supports attention without bias only."
            )

    @staticmethod
    def validate_engine_config(neuron_config: NeuronConfig | None, vllm_config) -> None:
        """Check the engine settings that the model code depends on.

        - The latent KV cache is in the model dtype (bfloat16), so the KV
          cache dtype must be ``auto`` or ``bfloat16``.
        - Full prefill attends only to the tokens of the current step. A
          prompt longer than ``max_num_batched_tokens`` prefills in more than
          one step, and each later step must read the earlier tokens from the
          cache. Only segmented prefill (``kv_segment_size_buckets``) does
          that, so a chunked prefill without it is rejected.

        ``vllm_config`` is the engine config, or None outside an engine (a
        unit test that builds the model directly). A config without a model
        or a scheduler config skips the prefill check.

        Raises:
            ValueError: The KV cache dtype is not the model dtype, or a prompt
                can prefill in more than one step without segmented prefill.

        Example:
            >>> KimiVLForConditionalGeneration.validate_engine_config(None, None)
        """
        cache_config = getattr(vllm_config, "cache_config", None)
        cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
        if cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                f"Kimi-VL on Neuron keeps the latent KV cache in bfloat16. The "
                f"engine has kv_cache_dtype={cache_dtype!r}. Leave "
                "--kv-cache-dtype unset."
            )

        model_config = getattr(vllm_config, "model_config", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if model_config is None or scheduler_config is None:
            return
        max_num_batched_tokens = scheduler_config.max_num_batched_tokens
        max_model_len = model_config.max_model_len
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                "Kimi-VL on Neuron needs segmented prefill when a prompt can "
                "prefill in more than one step (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}), but "
                "segmented prefill is off. Set max_num_batched_tokens to "
                "max_model_len, or set kv_segment_size_buckets in neuron_config."
            )
