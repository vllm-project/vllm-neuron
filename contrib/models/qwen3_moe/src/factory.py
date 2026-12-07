# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for Qwen3-MoE model selection based on platform and configuration."""

from typing import Any

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


def _get(hf_config: PretrainedConfig | dict, name: str, default: Any = None) -> Any:
    """Read one field from a transformers config object or a config dict."""
    if isinstance(hf_config, dict):
        value = hf_config.get(name)
    else:
        value = getattr(hf_config, name, None)
        if value is None and hasattr(hf_config, "to_dict"):
            value = hf_config.to_dict().get(name)
    return default if value is None else value


def _rope_type(hf_config: PretrainedConfig | dict) -> str:
    """Return the RoPE type of the config. No RoPE settings give "default"."""
    for name in ("rope_scaling", "rope_parameters"):
        settings = _get(hf_config, name)
        if isinstance(settings, dict) and settings:
            rope_type = settings.get("rope_type", settings.get("type"))
            if rope_type not in (None, "default"):
                return rope_type
    return "default"


def _current_vllm_config():
    """Return the vLLM config of the engine that builds the model, or None."""
    from vllm.config import get_current_vllm_config_or_none

    return get_current_vllm_config_or_none()


class Qwen3MoeForCausalLM(nn.Module):
    """Factory that validates the config and selects the Qwen3-MoE implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry. The
    registry resolves ``Qwen3MoeForCausalLM`` to this class, and
    ``from_configs`` returns the BF16 implementation in ``model.py``.

    Before the engine starts, vLLM's front end checks the registered class
    against its text-generation interface: an ``__init__`` that takes
    ``vllm_config``, a ``forward`` that takes ``input_ids`` and ``positions``,
    and ``embed_input_ids`` and ``compute_logits`` methods. A class without
    them is refused with "This model does not support `--runner generate`".
    The plugin's model runner builds the model through ``from_configs``, so
    ``embed_input_ids`` and ``compute_logits`` are interface stubs only.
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

        Args:
            hf_config: HF config of the checkpoint.
            neuron_config: Neuron config from the engine, or None.

        Returns:
            The Qwen3-MoE BF16 implementation module.

        Example:
            >>> model = Qwen3MoeForCausalLM.from_configs(hf_config, neuron_config)  # doctest: +SKIP
        """
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        vllm_config = _current_vllm_config()
        tp_size = 1
        if vllm_config is not None:
            tp_size = int(vllm_config.parallel_config.tensor_parallel_size)
        cls._validate_config(hf_config, neuron_config, tp_size)
        if vllm_config is not None and vllm_config.model_config is not None:
            cls._validate_prefill_chunking(
                (vllm_config.additional_config or {}).get("neuron_config") or {},
                max_num_batched_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
                max_model_len=vllm_config.model_config.max_model_len,
                cache_dtype=vllm_config.cache_config.cache_dtype,
            )

        from .model import Qwen3MoeForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls,
        hf_config: PretrainedConfig | dict,
        neuron_config: NeuronConfig | None,
        tp_size: int = 1,
    ) -> None:
        """Make sure that the Qwen3-MoE config is supported.

        Stop at construction with a clear error. An unsupported config must not
        run as a silently different model. The implementation supports BF16
        checkpoints in which each decoder layer has a sparse MoE block with
        renormalized top-k routing, full attention in every layer, the default
        RoPE, no attention bias and an untied LM head. The model checks the
        expert-parallel layout, because only the model knows the process
        groups.

        Args:
            hf_config: HF config of the checkpoint.
            neuron_config: Neuron config from the engine, or None.
            tp_size: Tensor-parallel size.

        Raises:
            ValueError: If the configuration is not supported.

        Example:
            >>> Qwen3MoeForCausalLM._validate_config(hf_config, None, 16)  # doctest: +SKIP
        """
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"quantization={quantization!r} is not supported for Qwen3-MoE. "
                "Use None or 'bf16'."
            )
        if _get(hf_config, "quantization_config") is not None:
            raise ValueError(
                "Quantized Qwen3-MoE checkpoints are not supported. "
                "Use a BF16 checkpoint."
            )

        # transformers >= 5 names the checkpoint dtype ``dtype``; a raw
        # config.json names it ``torch_dtype``.
        torch_dtype = _get(hf_config, "dtype") or _get(hf_config, "torch_dtype")
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"Qwen3-MoE on Neuron supports bfloat16 only. The config dtype "
                f"is {torch_dtype!r}. Use a bfloat16 checkpoint."
            )

        mlp_only_layers = _get(hf_config, "mlp_only_layers", [])
        sparse_step = _get(hf_config, "decoder_sparse_step", 1)
        if mlp_only_layers or sparse_step != 1:
            raise ValueError(
                f"Dense MLP layers are not supported for Qwen3-MoE "
                f"(mlp_only_layers={mlp_only_layers}, "
                f"decoder_sparse_step={sparse_step}). Use a checkpoint in which "
                "each layer has a sparse MoE block."
            )

        # The prefill router and the decode MoE kernel both renormalize the
        # top-k routing weights.
        if not _get(hf_config, "norm_topk_prob", True):
            raise ValueError(
                "Qwen3-MoE on Neuron supports norm_topk_prob=True only (the "
                "top-k routing weights are renormalized to sum to 1)."
            )

        if _get(hf_config, "use_sliding_window", False):
            raise ValueError(
                "Qwen3-MoE sliding-window attention is not supported. Set "
                "use_sliding_window to false in the model config."
            )
        layer_types = _get(hf_config, "layer_types")
        if layer_types and any(t != "full_attention" for t in layer_types):
            raise ValueError(
                "Qwen3-MoE on Neuron supports full attention in every layer "
                f"only. The config has layer_types {sorted(set(layer_types))}."
            )

        if _get(hf_config, "attention_bias", False):
            raise ValueError(
                "Qwen3-MoE on Neuron has no attention bias. Use a checkpoint "
                "with attention_bias set to false."
            )

        if _get(hf_config, "tie_word_embeddings", False):
            raise ValueError(
                "Qwen3-MoE on Neuron does not support tie_word_embeddings=True. "
                "The implementation loads a separate lm_head.weight."
            )

        hidden_act = _get(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"Qwen3-MoE on Neuron supports hidden_act 'silu' only, not "
                f"{hidden_act!r}."
            )

        rope_type = _rope_type(hf_config)
        if rope_type != "default":
            raise ValueError(
                f"Qwen3-MoE on Neuron supports the default RoPE only, not "
                f"{rope_type!r}. Remove rope_scaling from the model config."
            )

        num_heads = _get(hf_config, "num_attention_heads")
        num_kv_heads = _get(hf_config, "num_key_value_heads", num_heads)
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
        vocab_size = _get(hf_config, "vocab_size")
        if vocab_size % tp_size != 0:
            raise ValueError(
                f"vocab_size ({vocab_size}) does not divide by the tensor-parallel "
                f"size ({tp_size}). Use a different tensor_parallel_size."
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

        Args:
            neuron_config_dict: The ``neuron_config`` dict of ``additional_config``.
            max_num_batched_tokens: Token budget of one scheduler step.
            max_model_len: Maximum model length.
            cache_dtype: ``cache_config.cache_dtype``.

        Raises:
            ValueError: ``max_num_batched_tokens < max_model_len`` and the
                model runner does not use segmented prefill.

        Example:
            >>> Qwen3MoeForCausalLM._validate_prefill_chunking({}, 2048, 2048, "auto")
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
