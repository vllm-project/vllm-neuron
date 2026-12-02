# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for Qwen2-MoE model selection based on platform and configuration."""

from typing import Any

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


def _get(hf_config: PretrainedConfig | dict, name: str, default: Any = None) -> Any:
    """Read one field from a transformers config object or a config dict."""
    if isinstance(hf_config, dict):
        return hf_config.get(name, default)
    return getattr(hf_config, name, default)


def _config_dtype(hf_config: PretrainedConfig | dict) -> Any:
    """Return the checkpoint dtype. transformers 5 names the field ``dtype``."""
    dtype = _get(hf_config, "dtype")
    if dtype is None and isinstance(hf_config, dict):
        dtype = hf_config.get("torch_dtype")
    return dtype


def _rope_type(hf_config: PretrainedConfig | dict) -> str:
    """Return the RoPE type of the config. No RoPE settings give "default"."""
    for name in ("rope_parameters", "rope_scaling"):
        settings = _get(hf_config, name)
        if isinstance(settings, dict) and settings:
            return settings.get("rope_type", settings.get("type", "default"))
    return "default"


def _current_vllm_config():
    """Return the vLLM config of the engine that builds the model, or None."""
    from vllm.config import get_current_vllm_config_or_none

    return get_current_vllm_config_or_none()


class Qwen2MoeForCausalLM(nn.Module):
    """Factory that validates the config and selects the Qwen2-MoE implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry. The
    registry resolves ``Qwen2MoeForCausalLM`` to this class, and
    ``from_configs`` returns the BF16 implementation in ``model.py``.

    vLLM's front end inspects the registered class before it starts the
    engine. It accepts the class as a text generation model only when
    ``__init__`` takes ``vllm_config``, ``forward`` takes ``input_ids`` and
    ``positions``, and the class has ``embed_input_ids`` and
    ``compute_logits``. Without them, vLLM stops with "This model does not
    support `--runner generate`". The Neuron model loader builds the model
    with ``from_configs``, so the two methods below are never called.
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
        """Delegate the forward pass to the selected implementation."""
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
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
            The Qwen2-MoE BF16 implementation module.

        Example:
            >>> model = Qwen2MoeForCausalLM.from_configs(hf_config, neuron_config)  # doctest: +SKIP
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
        cls._validate_config(hf_config, tp_size, neuron_config)
        if vllm_config is not None and vllm_config.model_config is not None:
            cls._validate_prefill_chunking(
                neuron_config,
                max_num_batched_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
                max_model_len=vllm_config.model_config.max_model_len,
            )

        from .model import Qwen2MoeForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls,
        hf_config: PretrainedConfig | dict,
        tp_size: int,
        neuron_config: NeuronConfig | None = None,
    ) -> None:
        """Make sure that the implementation supports the configuration.

        A bad configuration fails here with a clear message. It does not
        become a shape error in a kernel.

        Args:
            hf_config: HF config of the checkpoint.
            tp_size: Tensor-parallel size.
            neuron_config: Neuron config from the engine, or None.

        Raises:
            ValueError: If the configuration is not supported.

        Example:
            >>> Qwen2MoeForCausalLM._validate_config(hf_config, 8)  # doctest: +SKIP
        """
        torch_dtype = _config_dtype(hf_config)
        if torch_dtype is not None and torch_dtype not in (torch.bfloat16, "bfloat16"):
            raise ValueError(
                f"Qwen2-MoE on Neuron supports bfloat16 only, got {torch_dtype!r}. "
                "Use a bfloat16 checkpoint."
            )

        if _get(hf_config, "quantization_config"):
            raise ValueError(
                "Qwen2-MoE on Neuron does not support a quantized checkpoint. "
                "Use the bfloat16 checkpoint."
            )
        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Qwen2-MoE on Neuron supports neuron_config quantization None "
                f"or 'bf16' only, got {quantization!r}."
            )

        if _get(hf_config, "decoder_sparse_step", 1) != 1 or _get(
            hf_config, "mlp_only_layers"
        ):
            raise ValueError(
                "Qwen2-MoE on Neuron needs a MoE block in each layer. Set "
                "decoder_sparse_step=1 and an empty mlp_only_layers."
            )

        if _get(hf_config, "use_sliding_window", False):
            raise ValueError(
                "Qwen2-MoE on Neuron does not support sliding window attention. "
                "Set use_sliding_window=False."
            )

        # The attention loads q_proj, k_proj and v_proj biases.
        if not _get(hf_config, "qkv_bias", True):
            raise ValueError(
                "Qwen2-MoE on Neuron needs Q, K and V projection biases. The "
                "config has qkv_bias=False."
            )

        # The model loads a separate lm_head.weight.
        if _get(hf_config, "tie_word_embeddings", False):
            raise ValueError(
                "Qwen2-MoE on Neuron does not support tie_word_embeddings=True. "
                "The implementation loads a separate lm_head.weight."
            )

        hidden_act = _get(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"Qwen2-MoE on Neuron supports hidden_act='silu' only, got "
                f"{hidden_act!r}."
            )

        # transformers 5 keeps the RoPE settings in rope_parameters, and
        # rope_scaling can be an alias of it. Check the RoPE type, because the
        # default type also gives a dict that is not empty.
        rope_type = _rope_type(hf_config)
        if rope_type != "default":
            raise ValueError(
                f"Qwen2-MoE on Neuron supports the default RoPE only, got "
                f"rope_type {rope_type!r}. Remove rope_scaling from the config."
            )

        num_heads = _get(hf_config, "num_attention_heads")
        num_kv_heads = _get(hf_config, "num_key_value_heads", num_heads)
        if num_heads % tp_size != 0:
            raise ValueError(
                f"num_attention_heads ({num_heads}) does not divide by the "
                f"tensor-parallel size ({tp_size}). Use a different "
                "tensor_parallel_size."
            )
        if (num_heads // tp_size) % 2 != 0:
            raise ValueError(
                f"Each rank gets {num_heads // tp_size} attention heads. The decode "
                "kernel needs an even count. Use a smaller tensor_parallel_size."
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
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
            "vocab_size",
        ):
            value = _get(hf_config, name)
            if value is not None and value % tp_size != 0:
                raise ValueError(
                    f"{name} ({value}) does not divide by the tensor-parallel size "
                    f"({tp_size}). Use a different tensor_parallel_size."
                )

    @staticmethod
    def _validate_prefill_chunking(
        neuron_config: NeuronConfig | None,
        max_num_batched_tokens: int,
        max_model_len: int,
    ) -> None:
        """Stop when a prefill step can miss the earlier tokens of its prompt.

        Without segmented prefill (no ``kv_segment_size_buckets``), the prefill
        attention reads only the tokens of the current step. A prompt longer
        than ``max_num_batched_tokens`` then prefills in more than one step,
        and each later step ignores the tokens before it.

        Args:
            neuron_config: Neuron config from the engine, or None.
            max_num_batched_tokens: Token budget of one scheduler step.
            max_model_len: Maximum model length.

        Raises:
            ValueError: ``max_num_batched_tokens < max_model_len`` and
                segmented prefill is off.

        Example:
            >>> Qwen2MoeForCausalLM._validate_prefill_chunking(None, 8192, 8192)
        """
        segmented = bool(neuron_config and neuron_config.kv_segment_size_buckets)
        if not segmented and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller "
                f"than max_model_len ({max_model_len}) and segmented prefill is "
                "off, so a long prompt prefills in more than one step, and the "
                "prefill attention of a later step does not read the earlier "
                "tokens. Set --max-num-batched-tokens to --max-model-len, or "
                "set kv_segment_size_buckets in neuron_config."
            )
