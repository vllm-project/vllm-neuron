# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the Solar-Open model. It validates the config first."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import SUPPORTED_ROPE_TYPES


class SolarOpenForCausalLM(nn.Module):
    """Validate the config, then build the Solar-Open BF16 implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry. It keeps
    the selected implementation and gives forward() calls to it.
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
        """Give the forward pass to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Create the model from configs. Return the implementation directly."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        validate_config(hf_config)
        validate_neuron_config(neuron_config)
        validate_engine_config()
        from .model import SolarOpenForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)


def _get(hf_config, name: str, default=None):
    if isinstance(hf_config, dict):
        return hf_config.get(name, default)
    return getattr(hf_config, name, default)


def rope_type_of(hf_config: PretrainedConfig | dict) -> str:
    """Return the RoPE type of an HF config or a config.json dict.

    transformers 5 keeps the type in ``rope_parameters["rope_type"]``. The
    checkpoint config.json uses ``rope_scaling["type"]``.

    Example::

        rope_type_of({"rope_scaling": {"type": "yarn", "factor": 2.0}})  # "yarn"
    """
    for name in ("rope_parameters", "rope_scaling"):
        params = _get(hf_config, name)
        if isinstance(params, dict):
            rope_type = params.get("rope_type") or params.get("type")
            if rope_type:
                return rope_type
    return "default"


def validate_config(hf_config: PretrainedConfig | dict) -> None:
    """Raise ValueError for a checkpoint config that this model does not support.

    Example::

        validate_config({"torch_dtype": "bfloat16", "n_group": 1})
    """
    dtype = _get(hf_config, "dtype") or _get(hf_config, "torch_dtype")
    if dtype is not None and dtype not in (torch.bfloat16, "bfloat16"):
        raise ValueError(
            f"Solar-Open on Neuron supports bfloat16 only. The dtype is {dtype!r}. "
            "Use the BF16 checkpoint."
        )
    if _get(hf_config, "quantization_config"):
        raise ValueError(
            "The checkpoint has a quantization_config. Solar-Open on Neuron "
            "supports the unquantized BF16 checkpoint only."
        )
    for name in ("n_group", "topk_group"):
        value = _get(hf_config, name, 1)
        if value not in (None, 1):
            raise ValueError(
                f"Solar-Open on Neuron supports {name} == 1 only. The value is "
                f"{value}. Use a config without group-limited routing."
            )
    first_dense = _get(hf_config, "first_k_dense_replace", 0) or 0
    if first_dense != 0:
        raise ValueError(
            f"first_k_dense_replace is {first_dense}. Solar-Open on Neuron "
            "supports MoE in all layers only. Set the value to 0."
        )
    if _get(hf_config, "tie_word_embeddings", False):
        raise ValueError(
            "tie_word_embeddings is True. Solar-Open on Neuron supports an "
            "untied lm_head only. Set the value to False."
        )
    partial = _get(hf_config, "partial_rotary_factor", 1.0) or 1.0
    if partial != 1.0:
        raise ValueError(
            f"partial_rotary_factor is {partial}. Solar-Open on Neuron supports "
            "1.0 only. Set the value to 1.0."
        )
    if _get(hf_config, "attention_bias", False):
        raise ValueError(
            "attention_bias is True. Solar-Open on Neuron supports attention "
            "projections without a bias only."
        )
    hidden_act = _get(hf_config, "hidden_act", "silu") or "silu"
    if hidden_act != "silu":
        raise ValueError(
            f"hidden_act is {hidden_act!r}. Solar-Open on Neuron supports the "
            "SiLU-gated experts only."
        )
    rope_type = rope_type_of(hf_config)
    if rope_type not in SUPPORTED_ROPE_TYPES:
        raise ValueError(
            f"The RoPE type is {rope_type!r}. Solar-Open on Neuron supports "
            f"{', '.join(SUPPORTED_ROPE_TYPES)} only."
        )


def validate_neuron_config(neuron_config: NeuronConfig | None) -> None:
    """Raise ValueError for a Neuron config that this model does not support."""
    quantization = getattr(neuron_config, "quantization", None)
    if quantization not in (None, "bf16"):
        raise ValueError(
            f"neuron_config.quantization is {quantization!r}. Solar-Open on "
            'Neuron runs BF16 weights only. Remove the key or set "bf16".'
        )


def check_prefill_config(
    max_model_len: int,
    max_num_batched_tokens: int,
    neuron_config_dict: dict,
    cache_dtype: str | None,
) -> None:
    """Raise ValueError for a configuration that splits a prompt without segmented prefill.

    The prefill path without segmented prefill (``NF.flash_attention``)
    attends only to the tokens of its own step. When a prompt is longer than
    one step (``max_num_batched_tokens < max_model_len``), a second prefill
    step would ignore the earlier tokens of the prompt. Segmented prefill
    reads them from the KV cache. The decision comes from
    ``vllm_neuron.utils.bucket_utils.segmented_prefill_enabled``, the function
    that the plugin uses for the same choice.

    The model also stores a BF16 KV cache only, so an FP8 cache dtype fails.

    Example::

        check_prefill_config(9216, 9216, {}, "auto")  # one-step prefill: ok
    """
    from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

    if isinstance(cache_dtype, str) and cache_dtype.startswith("fp8"):
        raise ValueError(
            f"The KV cache dtype is {cache_dtype!r}. Solar-Open on Neuron "
            "supports a BF16 KV cache only. Remove --kv-cache-dtype."
        )
    if max_num_batched_tokens >= max_model_len:
        return
    if segmented_prefill_enabled(
        neuron_config_dict, max_num_batched_tokens, max_model_len, cache_dtype
    ):
        return
    raise ValueError(
        f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller than "
        f"max_model_len ({max_model_len}), and segmented prefill is off, so "
        "a long prompt would prefill in more than one step and the later "
        "steps would not attend to the earlier tokens. Set "
        "max_num_batched_tokens to at least max_model_len, or turn segmented "
        "prefill on (max_num_batched_tokens of 512, 1024, 2048, 4096 or 8192, "
        "or kv_segment_size_buckets in neuron_config)."
    )


def validate_engine_config() -> None:
    """Check the engine settings of the current vLLM config, when one is set.

    The Neuron worker builds the model inside the vLLM config context. A
    standalone build (for example a unit test) has no engine settings, and the
    check does nothing.
    """
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return
    additional = getattr(vllm_config, "additional_config", None) or {}
    check_prefill_config(
        model_config.max_model_len,
        scheduler_config.max_num_batched_tokens,
        additional.get("neuron_config") or {},
        getattr(vllm_config.cache_config, "cache_dtype", None),
    )
