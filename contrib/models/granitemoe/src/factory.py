# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory of the GraniteMoe model: validates the config, then builds the model."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

# Checkpoint dtypes that the BF16 implementation accepts. The weight load
# casts FP32 weights to bfloat16. This is a dtype cast, not a quantization.
_SUPPORTED_CHECKPOINT_DTYPES = (
    None,
    torch.bfloat16,
    torch.float32,
    "bfloat16",
    "float32",
)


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


class GraniteMoeForCausalLM(nn.Module):
    """Factory that validates the config and builds the GraniteMoe model.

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
            "GraniteMoe on Neuron computes the embeddings inside forward()."
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "GraniteMoe on Neuron computes the logits inside forward()."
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

        from .model import GraniteMoeForCausalLM as Model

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
                f"GraniteMoe on Neuron supports hidden_act 'silu' only. "
                f"The config has {hidden_act!r}."
            )
        if getattr(hf_config, "attention_bias", False):
            raise ValueError(
                "GraniteMoe on Neuron does not support attention_bias=True. "
                "Use a checkpoint without attention bias."
            )
        rope_type = _scaled_rope_type(hf_config)
        if rope_type is not None:
            raise ValueError(
                f"GraniteMoe on Neuron does not support rope_scaling "
                f"(rope_type {rope_type!r}). Use a checkpoint with standard RoPE."
            )
        if getattr(hf_config, "quantization_config", None):
            raise ValueError(
                "GraniteMoe on Neuron does not support quantized checkpoints. "
                "The config has a quantization_config. Use a float32 or "
                "bfloat16 checkpoint."
            )
        torch_dtype = getattr(hf_config, "torch_dtype", None)
        if torch_dtype not in _SUPPORTED_CHECKPOINT_DTYPES:
            raise ValueError(
                f"GraniteMoe on Neuron does not support the checkpoint dtype "
                f"{torch_dtype!r}. Use a bfloat16 or float32 checkpoint."
            )

        if neuron_config is None:
            return

        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"GraniteMoe on Neuron supports quantization None or 'bf16' "
                f"only. neuron_config has quantization={quantization!r}."
            )
        if getattr(neuron_config, "attention_dp_size", 1) not in (None, 1):
            raise ValueError(
                "GraniteMoe on Neuron does not support attention data "
                "parallelism. Set attention_dp_size=1."
            )
        if getattr(neuron_config, "mlp_dp_size", 1) not in (None, 1):
            raise ValueError(
                "GraniteMoe on Neuron supports TP-only experts. Set mlp_dp_size=1."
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
        parallel_config = vllm_config.parallel_config
        neuron_config_dict = (vllm_config.additional_config or {}).get(
            "neuron_config"
        ) or {}
        cls._validate_engine_settings(
            neuron_config_dict,
            max_num_batched_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
            max_model_len=vllm_config.model_config.max_model_len,
            cache_dtype=vllm_config.cache_config.cache_dtype,
            model_dtype=vllm_config.model_config.dtype,
            enable_expert_parallel=parallel_config.enable_expert_parallel,
            data_parallel_size=parallel_config.data_parallel_size,
        )

    @staticmethod
    def _validate_engine_settings(
        neuron_config_dict: dict,
        max_num_batched_tokens: int,
        max_model_len: int,
        cache_dtype: str | None,
        model_dtype: torch.dtype | None = None,
        enable_expert_parallel: bool = False,
        data_parallel_size: int = 1,
    ) -> None:
        """Refuse the engine settings that the model cannot run.

        * The model computes in bfloat16, so another model dtype is refused.
        * The experts are TP-sharded on every rank, so expert parallelism and
          data parallelism are refused.
        * The model writes the KV cache in the cache dtype with no scale, so an
          FP8 KV cache is refused.
        * Without segmented prefill, ``GraniteMoeAttention.forward_prefill``
          runs ``NF.flash_attention`` over the tokens of one prefill step only.
          A prompt that prefills in more than one step would then not read the
          tokens of its earlier steps from the KV cache. The model runner of
          the plugin turns segmented prefill on when ``kv_segment_size_buckets``
          is set, and by default for some token budgets below
          ``max_model_len`` (``segmented_prefill_enabled``). This check
          refuses the other configurations with a budget below
          ``max_model_len``.

        Raises:
            ValueError: One of the settings above is not supported.
        """
        from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

        if isinstance(model_dtype, torch.dtype) and model_dtype != torch.bfloat16:
            raise ValueError(
                f"GraniteMoe on Neuron computes in bfloat16, but the model dtype "
                f"is {model_dtype}. Serve with --dtype bfloat16."
            )
        if enable_expert_parallel:
            raise ValueError(
                "GraniteMoe on Neuron does not support expert parallelism. "
                "Remove --enable-expert-parallel."
            )
        if isinstance(data_parallel_size, int) and data_parallel_size > 1:
            raise ValueError(
                f"GraniteMoe on Neuron does not support data parallelism (got "
                f"data_parallel_size={data_parallel_size}). Set "
                f"--data-parallel-size 1."
            )
        if isinstance(cache_dtype, str) and cache_dtype.startswith("fp8"):
            raise ValueError(
                f"GraniteMoe on Neuron does not support an FP8 KV cache "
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
            f"than one step, but segmented prefill is off. GraniteMoe on Neuron "
            f"then attends only to the tokens of each step. Set "
            f"kv_segment_size_buckets in neuron_config, or set "
            f"max_num_batched_tokens to at least max_model_len."
        )
