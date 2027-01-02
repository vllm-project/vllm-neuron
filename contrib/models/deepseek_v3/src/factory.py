# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the DeepSeek-V3 decoder (``DeepseekV3ForCausalLM``).

The registry name is ``DeepseekV3ForCausalLM``, the architecture in the
checkpoint ``config.json``. The factory checks the checkpoint config and the
engine settings that ``model.py`` depends on, then builds that implementation.
"""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import config_dtype, normalize_rope_scaling


class DeepseekV3ForCausalLM(nn.Module):
    """Factory that validates the config and builds the DeepSeek-V3 decoder.

    This class extends nn.Module to satisfy the vLLM ModelRegistry. The model
    runner calls ``from_configs``, which returns the implementation in
    ``model.py`` directly. ``embed_input_ids`` and ``compute_logits`` are
    interface stubs that the model runner never calls.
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
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None = None
    ) -> nn.Module:
        """Validate the configs and return the implementation.

        Example:
            >>> model = DeepseekV3ForCausalLM.from_configs(  # doctest: +SKIP
            ...     hf_config, neuron_config
            ... )
        """
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        from vllm.config import get_current_vllm_config_or_none

        cls.validate_config(hf_config)
        cls.validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import DeepseekV3ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @staticmethod
    def validate_config(hf_config: PretrainedConfig) -> None:
        """Reject a config that this implementation does not support.

        Raises:
            ValueError: The config sets a feature that ``model.py`` does not
                implement.

        Example:
            >>> DeepseekV3ForCausalLM.validate_config(hf_config)  # doctest: +SKIP
        """

        def get(name, default=None):
            if isinstance(hf_config, dict):
                value = hf_config.get(name)
            else:
                value = getattr(hf_config, name, None)
            return default if value is None else value

        dtype = config_dtype(hf_config)
        if dtype not in (None, torch.bfloat16, "bfloat16"):
            raise ValueError(
                f"DeepSeek-V3 on Neuron supports bfloat16 weights only, got "
                f"{dtype!r}. Use a bfloat16 checkpoint."
            )
        if get("quantization_config"):
            raise ValueError(
                "DeepSeek-V3 on Neuron does not support a quantized checkpoint "
                f"(quantization_config={get('quantization_config')}). Use a "
                "checkpoint with bfloat16 weights."
            )
        for rope_field in ("rope_scaling", "rope_parameters"):
            value = get(rope_field)
            if isinstance(value, dict):
                value = normalize_rope_scaling(value)
            if value and value["rope_type"] != "yarn":
                raise ValueError(
                    f"{rope_field}={value} is not supported. This implementation "
                    "supports default RoPE and YaRN only."
                )
        if get("topk_method", "noaux_tc") != "noaux_tc" or (
            get("scoring_func", "sigmoid") != "sigmoid"
        ):
            raise ValueError(
                f"Router topk_method={get('topk_method')!r} with "
                f"scoring_func={get('scoring_func')!r} is not supported. This "
                "implementation supports noaux_tc with sigmoid only."
            )
        n_experts = get("n_routed_experts", 0)
        n_group = get("n_group", 1)
        topk_group = get("topk_group", 1)
        top_k = get("num_experts_per_tok", 1)
        if (
            n_experts % n_group != 0
            or not 1 <= topk_group <= n_group
            or (n_group > 1 and n_experts // n_group < 2)
        ):
            raise ValueError(
                f"n_group={n_group} and topk_group={topk_group} do not fit "
                f"{n_experts} routed experts. n_group must divide the experts "
                "into groups of at least 2 (a group score is the sum of its two "
                "best experts), and topk_group must be between 1 and n_group."
            )
        if top_k > topk_group * (n_experts // n_group):
            raise ValueError(
                f"num_experts_per_tok={top_k} is larger than the {topk_group} "
                f"selected groups of {n_experts // n_group} experts hold."
            )
        if get("moe_layer_freq", 1) != 1:
            raise ValueError(
                f"moe_layer_freq={get('moe_layer_freq')} is not supported. This "
                "implementation uses a mixture of experts in every layer from "
                "first_k_dense_replace on (moe_layer_freq=1)."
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
        if get("tie_word_embeddings", False):
            raise ValueError(
                "tie_word_embeddings=True is not supported. This implementation "
                "loads a separate lm_head.weight."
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
            >>> DeepseekV3ForCausalLM.validate_engine_config(None, None)
        """
        cache_config = getattr(vllm_config, "cache_config", None)
        cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
        if cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                f"DeepSeek-V3 on Neuron keeps the latent KV cache in bfloat16. The "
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
                "DeepSeek-V3 on Neuron needs segmented prefill when a prompt can "
                "prefill in more than one step (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}), but "
                "segmented prefill is off. Set max_num_batched_tokens to "
                "max_model_len, or set kv_segment_size_buckets in neuron_config."
            )
