# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory of the GraniteMoeShared model: validates the config, then builds the model."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


def _scaled_rope_type(hf_config: PretrainedConfig) -> str | None:
    """Return the RoPE scaling type of the config, or None for standard RoPE.

    transformers 5 normalizes ``rope_scaling=None`` to a ``rope_parameters``
    dict with ``rope_type="default"``, and ``rope_scaling`` can return the
    same dict. Both forms mean standard RoPE, so this function returns None
    for them.

    Example::

        >>> from types import SimpleNamespace
        >>> _scaled_rope_type(SimpleNamespace(rope_scaling=None)) is None
        True
        >>> cfg = SimpleNamespace(rope_parameters={"rope_type": "default"})
        >>> _scaled_rope_type(cfg) is None
        True
        >>> _scaled_rope_type(SimpleNamespace(rope_scaling={"type": "linear"}))
        'linear'
    """
    for name in ("rope_scaling", "rope_parameters"):
        params = getattr(hf_config, name, None)
        if not params:
            continue
        if not isinstance(params, dict):
            params = dict(params)
        rope_type = params.get("rope_type", params.get("type", "default"))
        if rope_type != "default":
            return str(rope_type)
    return None


class GraniteMoeSharedForCausalLM(nn.Module):
    """Factory that validates the config and builds the GraniteMoeShared model.

    The plugin calls ``from_configs``, which returns the model of ``model.py``.
    The constructor signature, ``forward(input_ids, positions, ...)``,
    ``embed_input_ids`` and ``compute_logits`` are there for the model protocol
    checks of vLLM's ``ModelRegistry``, which treat the registered class as a
    text-generation model only when it has them. The Neuron model runner does
    not call ``embed_input_ids`` or ``compute_logits``: the model returns the
    logits (or the sampled tokens) from ``forward``.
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
        """Send the forward pass to the model."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "GraniteMoeShared on Neuron computes the embeddings inside forward()."
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "GraniteMoeShared on Neuron computes the logits inside forward()."
        )

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Create the model from configs. Return the model directly."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)
        cls._validate_vllm_config()

        from .model import GraniteMoeSharedForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Validate that the configuration is supported.

        Stop at construction with a clear error. A configuration that is not
        supported otherwise fails later as a shape mismatch in a kernel.
        """
        hidden_act = getattr(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"GraniteMoeShared on Neuron supports hidden_act 'silu' only. "
                f"The config has {hidden_act!r}."
            )
        if getattr(hf_config, "attention_bias", False):
            raise ValueError(
                "GraniteMoeShared on Neuron does not support attention_bias=True. "
                "Use a checkpoint without attention bias."
            )
        rope_type = _scaled_rope_type(hf_config)
        if rope_type is not None:
            raise ValueError(
                f"GraniteMoeShared on Neuron does not support rope_scaling "
                f"(rope_type {rope_type!r}). Use a checkpoint with rope_scaling=None."
            )
        shared_size = getattr(hf_config, "shared_intermediate_size", 0)
        if not shared_size:
            raise ValueError(
                "GraniteMoeShared on Neuron needs a shared expert. "
                "Set shared_intermediate_size to a value larger than 0."
            )
        if getattr(hf_config, "quantization_config", None) is not None:
            raise ValueError(
                "GraniteMoeShared on Neuron does not support quantized "
                "checkpoints. The config has a quantization_config. Use a "
                "float32 or bfloat16 checkpoint."
            )

        torch_dtype = getattr(hf_config, "torch_dtype", None)
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            torch.float32,
            "bfloat16",
            "float32",
        ):
            raise ValueError(
                f"GraniteMoeShared on Neuron does not support the checkpoint dtype "
                f"{torch_dtype!r}. Use a bfloat16 or float32 checkpoint."
            )

        if neuron_config is None:
            return

        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"GraniteMoeShared on Neuron supports quantization None or "
                f"'bf16' only. neuron_config has quantization={quantization!r}."
            )
        if getattr(neuron_config, "enable_structured_outputs", False):
            raise ValueError(
                "GraniteMoeShared on Neuron does not support structured outputs: "
                "the model has no logit-mask path. Set "
                "enable_structured_outputs=false."
            )
        if getattr(neuron_config, "attention_dp_size", 1) not in (None, 1):
            raise ValueError(
                "GraniteMoeShared on Neuron does not support attention data "
                "parallelism. Set attention_dp_size=1."
            )
        if getattr(neuron_config, "mlp_dp_size", 1) not in (None, 1):
            raise ValueError(
                "GraniteMoeShared on Neuron does not support MLP data "
                "parallelism. Set mlp_dp_size=1."
            )

    @classmethod
    def _validate_vllm_config(cls) -> None:
        """Validate the engine settings of the current vLLM config.

        Outside an engine (no current vLLM config, as in a unit test), the
        check does nothing.
        """
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None or vllm_config.model_config is None:
            return
        neuron_config_dict = (vllm_config.additional_config or {}).get(
            "neuron_config"
        ) or {}
        cls._validate_engine_settings(
            neuron_config_dict,
            max_num_batched_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
            max_model_len=vllm_config.model_config.max_model_len,
            cache_dtype=vllm_config.cache_config.cache_dtype,
        )

    @staticmethod
    def _validate_engine_settings(
        neuron_config_dict: dict,
        max_num_batched_tokens: int,
        max_model_len: int,
        cache_dtype: str | None,
    ) -> None:
        """Refuse the KV cache dtype and the prefill chunking the model cannot run.

        * The model writes the KV cache in the cache dtype with no scale, so an
          FP8 KV cache is refused.
        * Without segmented prefill, ``GraniteMoeSharedAttention.forward_prefill``
          runs ``NF.flash_attention`` over the tokens of one prefill step only.
          A prompt that prefills in more than one step would then not read the
          tokens of its earlier steps from the KV cache. The model runner of the
          plugin turns segmented prefill on when ``kv_segment_size_buckets`` is
          set, and by default for some token budgets below ``max_model_len``
          (``segmented_prefill_enabled``). This check refuses the other
          configurations with a budget below ``max_model_len``.

        Raises:
            ValueError: The cache dtype is FP8, or a prompt can prefill in more
                than one step without segmented prefill.
        """
        from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

        if isinstance(cache_dtype, str) and cache_dtype.startswith("fp8"):
            raise ValueError(
                f"GraniteMoeShared on Neuron does not support an FP8 KV cache "
                f"(kv_cache_dtype {cache_dtype!r}). Use the default KV cache "
                f"dtype."
            )
        if max_num_batched_tokens >= max_model_len:
            return  # Every prompt prefills in one step.
        if segmented_prefill_enabled(
            neuron_config_dict, max_num_batched_tokens, max_model_len, cache_dtype
        ):
            return
        raise ValueError(
            f"max_num_batched_tokens ({max_num_batched_tokens}) is below "
            f"max_model_len ({max_model_len}), so a long prompt prefills in more "
            f"than one step, but segmented prefill is off. GraniteMoeShared on "
            f"Neuron then attends only to the tokens of each step. Set "
            f"kv_segment_size_buckets in neuron_config, or set "
            f"max_num_batched_tokens to at least max_model_len."
        )
