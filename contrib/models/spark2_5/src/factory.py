# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for Spark2.5 model selection based on platform and configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import LAYER_TYPES


def _get(config, name: str, default=None):
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


class Spark2_5ForCausalLM(nn.Module):
    """Factory that validates the config and selects the Spark2.5 implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry requirements.
    The factory stores the selected implementation and sends forward() calls to it.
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
        """Validate the configs. Then make the BF16 implementation."""
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import Spark2_5ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Stop at construction when the config is not supported.

        A clear error here is better than a shape error in the kernels.

        Raises:
            ValueError: The checkpoint or the config is not supported.
        """
        torch_dtype = _get(hf_config, "torch_dtype") or _get(hf_config, "dtype")
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"Spark2.5 on Neuron supports bfloat16 only. The config dtype is "
                f"{torch_dtype!r}. Use the BF16 checkpoint."
            )

        if _get(hf_config, "quantization_config"):
            raise ValueError(
                "Spark2.5 on Neuron does not support a quantized checkpoint. Use "
                "the BF16 checkpoint."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Spark2.5 on Neuron does not support neuron_config quantization "
                f"{quantization!r}. Leave it unset or set it to 'bf16'."
            )

        hidden_act = _get(hf_config, "hidden_act", "gelu")
        if hidden_act != "gelu":
            raise ValueError(
                f"Spark2.5 supports hidden_act 'gelu' only. The config has "
                f"{hidden_act!r}."
            )

        if not _get(hf_config, "headwise_attn_output_gate", True):
            raise ValueError(
                "Spark2.5 on Neuron needs headwise_attn_output_gate=True. The "
                "checkpoint has a g_proj weight for each layer."
            )
        mode = _get(hf_config, "gate_attn_act_mode", "sigmoid")
        if mode != "sigmoid":
            raise ValueError(
                f"Spark2.5 on Neuron supports gate_attn_act_mode 'sigmoid' only. "
                f"The config has {mode!r}."
            )

        if _get(hf_config, "attention_bias", False) or _get(
            hf_config, "mlp_bias", False
        ):
            raise ValueError(
                "Spark2.5 on Neuron does not support attention_bias or mlp_bias. "
                "Use a config with both values set to False."
            )

        num_hidden_layers = _get(hf_config, "num_hidden_layers")
        layer_types = _get(hf_config, "layer_types")
        if layer_types is not None:
            if num_hidden_layers is not None and len(layer_types) != num_hidden_layers:
                raise ValueError(
                    f"layer_types has {len(layer_types)} entries, but "
                    f"num_hidden_layers is {num_hidden_layers}. Give one entry "
                    "for each layer."
                )
            unknown = sorted(set(layer_types) - set(LAYER_TYPES))
            if unknown:
                raise ValueError(
                    f"layer_types has unsupported values {unknown}. Use only "
                    f"{LAYER_TYPES}."
                )

        rope_parameters = _get(hf_config, "rope_parameters") or {}
        for layer_type, params in rope_parameters.items():
            rope_type = (params or {}).get("rope_type", "default")
            if layer_type in LAYER_TYPES and rope_type != "default":
                raise ValueError(
                    f"Spark2.5 on Neuron supports the default RoPE only, but the "
                    f"{layer_type} layers use {rope_type!r}."
                )

        if _get(hf_config, "tie_word_embeddings", True) is not True:
            raise ValueError(
                "Spark2.5 on Neuron supports tie_word_embeddings=True only. The "
                "checkpoint has no lm_head weight."
            )

    @classmethod
    def _validate_engine_config(
        cls, neuron_config: NeuronConfig | None, vllm_config
    ) -> None:
        """Check the engine settings that the model code depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a
        unit test that builds the model directly). A CPU test worker can have
        a default config without a model config, so the checks are skipped
        there.

        Raises:
            ValueError: A prefill in more than one step would run without
                segmented prefill, or the TP degree does not divide the model.
        """
        model_config = getattr(vllm_config, "model_config", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        parallel_config = getattr(vllm_config, "parallel_config", None)
        if model_config is not None and scheduler_config is not None:
            cls._validate_prefill_config(
                neuron_config,
                max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
                max_model_len=model_config.max_model_len,
            )
        if model_config is not None and parallel_config is not None:
            cls._validate_tensor_parallel(
                model_config.hf_config, parallel_config.tensor_parallel_size
            )

    @staticmethod
    def _validate_prefill_config(
        neuron_config: NeuronConfig | None,
        max_num_batched_tokens: int,
        max_model_len: int,
    ) -> None:
        """Refuse a chunked prefill that would not read the cached context.

        With segmented prefill on (``kv_segment_size_buckets``), each prefill
        step attends to the tokens of earlier steps through the paged KV cache
        (``NF.segmented_attention``). With it off, a prefill step runs flash
        attention over its own tokens only. A prompt longer than
        ``max_num_batched_tokens`` then prefills in more than one step, and
        each later step would ignore the earlier ones.

        Raises:
            ValueError: Segmented prefill is off and ``max_num_batched_tokens``
                is smaller than ``max_model_len``.

        Example:
            >>> Spark2_5ForCausalLM._validate_prefill_config(None, 2048, 2048)
        """
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"Spark2.5 on Neuron needs segmented prefill when a prompt can "
                f"prefill in more than one step (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}). "
                f"Set kv_segment_size_buckets in neuron_config, or set "
                f"max_num_batched_tokens to max_model_len."
            )

    @staticmethod
    def _validate_tensor_parallel(hf_config, tp: int) -> None:
        """Refuse a TP degree that does not split the heads, the MLP and the vocabulary.

        Raises:
            ValueError: ``tp`` does not divide one of the sharded sizes.

        Example:
            >>> cfg = {"num_attention_heads": 16, "num_key_value_heads": 4,
            ...        "intermediate_size": 10240, "vocab_size": 131072}
            >>> Spark2_5ForCausalLM._validate_tensor_parallel(cfg, 2)
        """
        num_heads = _get(hf_config, "num_attention_heads")
        num_kv_heads = _get(hf_config, "num_key_value_heads") or num_heads
        checks = {
            "num_attention_heads": num_heads,
            "intermediate_size": _get(hf_config, "intermediate_size"),
            "vocab_size": _get(hf_config, "vocab_size"),
        }
        for name, value in checks.items():
            if value is not None and value % tp:
                raise ValueError(
                    f"Spark2.5 on Neuron needs a tensor parallel size that "
                    f"divides {name} ({value}). The tensor parallel size is {tp}."
                )
        if num_kv_heads is not None and (
            (tp < num_kv_heads and num_kv_heads % tp)
            or (tp > num_kv_heads and tp % num_kv_heads)
        ):
            raise ValueError(
                f"Spark2.5 on Neuron needs a tensor parallel size that divides "
                f"num_key_value_heads ({num_kv_heads}) or is a multiple of it. "
                f"The tensor parallel size is {tp}."
            )
