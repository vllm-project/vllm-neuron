# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the Laguna model: validates the config and builds the model."""

from typing import Any

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import full_attention_rope_parameters


def _get(hf_config: PretrainedConfig | dict, name: str, default: Any = None) -> Any:
    """Read one field from a transformers config object or a config dict."""
    if isinstance(hf_config, dict):
        value = hf_config.get(name)
    else:
        value = getattr(hf_config, name, None)
    return default if value is None else value


def _current_vllm_config():
    """Return the vLLM config of the engine that builds the model, or None."""
    from vllm.config import get_current_vllm_config_or_none

    return get_current_vllm_config_or_none()


class LagunaForCausalLM(nn.Module):
    """Factory that validates the config and selects the Laguna implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry. The
    registry resolves ``LagunaForCausalLM`` to this class, and
    ``from_configs`` returns the BF16 implementation in ``model.py``.

    Before the engine starts, vLLM's front end checks the registered class
    against its text-generation interface: an ``__init__`` that takes
    ``vllm_config``, a ``forward`` that takes ``input_ids`` and ``positions``,
    and ``embed_input_ids`` and ``compute_logits`` methods. The plugin's model
    runner builds the model through ``from_configs``, so ``embed_input_ids``
    and ``compute_logits`` are interface stubs only.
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
        """Interface stub. The model runner never calls it on this class."""
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Interface stub. The model runner never calls it on this class."""
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the config and build the implementation.

        Example:
            >>> model = LagunaForCausalLM.from_configs(hf_config, neuron_config)  # doctest: +SKIP
        """
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        vllm_config = _current_vllm_config()
        tp_size = 1
        ep_enabled = False
        if vllm_config is not None:
            tp_size = int(vllm_config.parallel_config.tensor_parallel_size)
            ep_enabled = bool(vllm_config.parallel_config.enable_expert_parallel)
        cls._validate_config(hf_config, neuron_config, tp_size, ep_enabled)
        if vllm_config is not None and vllm_config.model_config is not None:
            cls._validate_kv_cache_dtype(vllm_config.cache_config.cache_dtype)
            cls._validate_prefill_chunking(
                (vllm_config.additional_config or {}).get("neuron_config") or {},
                max_num_batched_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
                max_model_len=vllm_config.model_config.max_model_len,
                cache_dtype=vllm_config.cache_config.cache_dtype,
            )

        from .model import LagunaForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls,
        hf_config: PretrainedConfig | dict,
        neuron_config: NeuronConfig | None,
        tp_size: int = 1,
        ep_enabled: bool = False,
    ) -> None:
        """Make sure that the implementation supports the configuration.

        A configuration that is not supported causes an error here. Without
        this check, the error is a shape mismatch deep in the kernels, or a
        model that runs and computes something else. The implementation
        supports BF16 checkpoints with full attention in every layer, one head
        count for all layers, YaRN or default RoPE over the full head dim, no
        attention bias, an untied LM head, and dense or sparse MLP layers.

        Raises:
            ValueError: If the configuration is not supported.

        Example:
            >>> LagunaForCausalLM._validate_config(hf_config, None, 64, True)  # doctest: +SKIP
        """
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"quantization={quantization!r} is not supported for Laguna. "
                "Use None or 'bf16'."
            )
        if _get(hf_config, "quantization_config") is not None:
            raise ValueError(
                "Quantized Laguna checkpoints are not supported. Use a BF16 checkpoint."
            )
        # transformers >= 5 names the checkpoint dtype ``dtype``; a raw
        # config.json names it ``torch_dtype``.
        torch_dtype = _get(hf_config, "dtype") or _get(hf_config, "torch_dtype")
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"Laguna on Neuron supports only bfloat16. The config has "
                f"{torch_dtype!r}. Use a bfloat16 checkpoint."
            )

        num_layers = _get(hf_config, "num_hidden_layers")
        num_heads = _get(hf_config, "num_attention_heads")
        num_kv_heads = _get(hf_config, "num_key_value_heads", num_heads)

        gating = _get(hf_config, "gating", True)
        if gating not in (True, "per-head", "per-element"):
            raise ValueError(
                f"Laguna gating {gating!r} is not supported. Use 'per-head' "
                "or 'per-element'."
            )

        layer_types = _get(hf_config, "layer_types")
        if layer_types is not None:
            unsupported = sorted(set(layer_types) - {"full_attention"})
            if unsupported:
                raise ValueError(
                    f"Laguna layer types {unsupported} are not supported. "
                    "Only full_attention layers are implemented."
                )

        heads_per_layer = _get(hf_config, "num_attention_heads_per_layer")
        if heads_per_layer is not None and any(h != num_heads for h in heads_per_layer):
            raise ValueError(
                "Laguna with a different head count in each layer is not "
                "supported. Set the same value in num_attention_heads_per_layer."
            )

        mlp_layer_types = _get(hf_config, "mlp_layer_types")
        if mlp_layer_types is not None:
            if num_layers is not None and len(mlp_layer_types) != num_layers:
                raise ValueError(
                    f"mlp_layer_types length ({len(mlp_layer_types)}) is not "
                    f"equal to num_hidden_layers ({num_layers})."
                )
            unknown = sorted(set(mlp_layer_types) - {"dense", "sparse"})
            if unknown:
                raise ValueError(
                    f"Laguna mlp_layer_types {unknown} are not supported. "
                    "Use 'dense' or 'sparse'."
                )

        if _get(hf_config, "moe_apply_router_weight_on_input", False):
            raise ValueError(
                "Laguna with moe_apply_router_weight_on_input=True is not "
                "supported. Set it to False."
            )
        if _get(hf_config, "attention_bias", False):
            raise ValueError(
                "Laguna with attention_bias=True is not supported. Use a "
                "checkpoint without attention bias."
            )
        if _get(hf_config, "tie_word_embeddings", False):
            raise ValueError(
                "Laguna on Neuron does not support tie_word_embeddings=True. "
                "The implementation loads a separate lm_head.weight."
            )
        hidden_act = _get(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"Laguna on Neuron supports hidden_act 'silu' only, not {hidden_act!r}."
            )

        config_dict = hf_config if isinstance(hf_config, dict) else hf_config.to_dict()
        rope = full_attention_rope_parameters(config_dict)
        rope_type = rope.get("rope_type", "default")
        if rope_type not in ("default", "yarn"):
            raise ValueError(
                f"Laguna RoPE type {rope_type!r} is not supported. Use "
                "'default' or 'yarn'."
            )
        partial = rope.get("partial_rotary_factor")
        if partial is None:
            partial = _get(hf_config, "partial_rotary_factor", 1.0)
        if partial != 1.0:
            raise ValueError(
                f"Laguna partial_rotary_factor {partial} is not supported. "
                "Use a checkpoint with a full rotary dimension."
            )

        # >>> PARALLELISM: shapes that the TP and EP layout needs <<<
        if num_heads % tp_size != 0:
            raise ValueError(
                f"num_attention_heads ({num_heads}) does not divide by the "
                f"tensor-parallel size ({tp_size}). Use a different "
                "tensor_parallel_size."
            )
        if (tp_size >= num_kv_heads and tp_size % num_kv_heads != 0) or (
            tp_size < num_kv_heads and num_kv_heads % tp_size != 0
        ):
            raise ValueError(
                f"num_key_value_heads ({num_kv_heads}) and the tensor-parallel "
                f"size ({tp_size}) do not divide. Use a different "
                "tensor_parallel_size."
            )
        for name in (
            "vocab_size",
            "intermediate_size",
            "shared_expert_intermediate_size",
        ):
            value = _get(hf_config, name)
            if value is not None and value % tp_size != 0:
                raise ValueError(
                    f"{name} ({value}) does not divide by the tensor-parallel "
                    f"size ({tp_size}). Use a different tensor_parallel_size."
                )
        num_experts = _get(hf_config, "num_experts")
        if ep_enabled and num_experts is not None and num_experts % tp_size != 0:
            raise ValueError(
                f"num_experts ({num_experts}) does not divide by the "
                f"expert-parallel size ({tp_size}). Use a different "
                "tensor_parallel_size."
            )
        moe_intermediate = _get(hf_config, "moe_intermediate_size")
        if not ep_enabled and moe_intermediate is not None and tp_size > 1:
            if moe_intermediate % tp_size != 0:
                raise ValueError(
                    f"moe_intermediate_size ({moe_intermediate}) does not divide "
                    f"by the tensor-parallel size ({tp_size}). Enable "
                    "--enable-expert-parallel."
                )

    @staticmethod
    def _validate_kv_cache_dtype(cache_dtype: str | None) -> None:
        """Stop for a KV cache dtype other than the BF16 model dtype.

        Example:
            >>> LagunaForCausalLM._validate_kv_cache_dtype("auto")
        """
        if cache_dtype not in (None, "auto", "bfloat16"):
            raise ValueError(
                f"kv_cache_dtype={cache_dtype!r} is not supported for Laguna. "
                "Use the default (auto), the BF16 cache."
            )

    @staticmethod
    def _validate_prefill_chunking(
        neuron_config_dict: dict,
        max_num_batched_tokens: int,
        max_model_len: int,
        cache_dtype: str | None,
    ) -> None:
        """Stop when a prefill step can miss the earlier tokens of its prompt.

        Without segmented prefill, the prefill attention reads only the tokens
        of the current step. A prompt longer than ``max_num_batched_tokens``
        then prefills in more than one step, and each later step ignores the
        tokens before it. ``segmented_prefill_enabled`` is the decision of the
        model runner for the same settings.

        Raises:
            ValueError: ``max_num_batched_tokens < max_model_len`` and the
                model runner does not use segmented prefill.

        Example:
            >>> LagunaForCausalLM._validate_prefill_chunking({}, 2048, 2048, "auto")
        """
        from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

        if max_num_batched_tokens >= max_model_len:
            return
        if not segmented_prefill_enabled(
            neuron_config_dict, max_num_batched_tokens, max_model_len, cache_dtype
        ):
            raise ValueError(
                f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller "
                f"than max_model_len ({max_model_len}) and segmented prefill is "
                "off, so a long prompt prefills in more than one step, and the "
                "prefill attention of a later step does not read the earlier "
                "tokens. Set --max-num-batched-tokens to --max-model-len, or "
                "set kv_segment_size_buckets in neuron_config."
            )
