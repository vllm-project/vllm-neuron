# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for HY-V3 model selection based on configuration."""

from typing import Any

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


def _get(hf_config: PretrainedConfig | dict, key: str, default: Any = None) -> Any:
    """Read one field from a transformers config object or a config dict."""
    if isinstance(hf_config, dict):
        return hf_config.get(key, default)
    return getattr(hf_config, key, default)


def _config_dtype(hf_config: PretrainedConfig | dict) -> Any:
    """Return the checkpoint dtype. transformers 5 names the field ``dtype``."""
    dtype = _get(hf_config, "dtype")
    if dtype is None:
        dtype = _get(hf_config, "torch_dtype")
    return dtype


def _rope_type(hf_config: PretrainedConfig | dict) -> str:
    """Return the RoPE type of the config. A config without one uses default RoPE."""
    for key in ("rope_parameters", "rope_scaling"):
        params = _get(hf_config, key)
        if isinstance(params, dict):
            return params.get("rope_type", params.get("type", "default"))
    return "default"


class HYV3ForCausalLM(nn.Module):
    """Factory that validates the config and selects the HY-V3 implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry requirements.
    The factory keeps the selected implementation and sends forward() calls to it.

    Example:
        >>> model = HYV3ForCausalLM.from_configs(hf_config, neuron_config)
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
        """Validate the configs and return the selected implementation."""
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Validate the config. Then make an instance of the BF16 implementation."""
        cls._validate_config(hf_config, neuron_config)
        cls._validate_engine_config(hf_config, neuron_config)

        from .model import HYV3ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig | dict, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the implementation supports the configuration.

        Stop at construction with a clear error. A configuration that the code
        does not support otherwise causes a shape error deep in the kernels.
        """
        torch_dtype = _config_dtype(hf_config)
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"HY-V3 on Neuron supports only bfloat16 checkpoints. The config "
                f"has dtype {torch_dtype!r}."
            )

        quantization = neuron_config.quantization if neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"quantization={quantization!r} is not supported for HY-V3. "
                "Use quantization=None or 'bf16'."
            )

        quant_cfg = _get(hf_config, "quantization_config")
        if quant_cfg is None and hasattr(hf_config, "to_dict"):
            quant_cfg = hf_config.to_dict().get("quantization_config")
        # An empty quantization_config (for example from --hf-overrides) has no
        # quantization.
        if quant_cfg:
            raise ValueError(
                "The HY-V3 checkpoint has a quantization_config. HY-V3 on Neuron "
                "supports only the BF16 checkpoint. Use a BF16 checkpoint."
            )

        if _get(hf_config, "moe_router_use_sigmoid", True) is not True:
            raise ValueError(
                "moe_router_use_sigmoid is False. HY-V3 on Neuron supports only "
                "the sigmoid router. Use a checkpoint with "
                "moe_router_use_sigmoid=True."
            )
        if _get(hf_config, "route_norm", True) is not True:
            raise ValueError(
                "route_norm is False. HY-V3 on Neuron supports only normalized "
                "top-k weights. Use a checkpoint with route_norm=True."
            )
        if _get(hf_config, "hidden_act", "silu") != "silu":
            raise ValueError(
                f"hidden_act={_get(hf_config, 'hidden_act')!r} is not supported "
                "for HY-V3. Use a checkpoint with hidden_act='silu'."
            )
        if _get(hf_config, "tie_word_embeddings", False):
            raise ValueError(
                "tie_word_embeddings=True is not supported for HY-V3. The "
                "implementation loads a separate lm_head.weight."
            )
        if _get(hf_config, "attention_bias", False) or _get(
            hf_config, "mlp_bias", False
        ):
            raise ValueError(
                "HY-V3 on Neuron does not support attention_bias=True or "
                "mlp_bias=True. Use a checkpoint without bias terms."
            )
        num_shared = _get(hf_config, "num_shared_experts", 1)
        if num_shared != 1:
            raise ValueError(
                f"num_shared_experts={num_shared} is not supported. HY-V3 on "
                "Neuron supports exactly 1 shared expert."
            )
        rope_type = _rope_type(hf_config)
        if rope_type != "default":
            raise ValueError(
                f"HY-V3 on Neuron supports only the default RoPE. The config has "
                f"rope_type={rope_type!r}."
            )

    @classmethod
    def _validate_engine_config(
        cls, hf_config: PretrainedConfig | dict, neuron_config: NeuronConfig | None
    ) -> None:
        """Check the engine settings against the model.

        Read the token budget, the context length and the parallel sizes from
        the current vLLM config. Outside an engine (no current config), skip
        the check.
        """
        from vllm.config.vllm import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None or vllm_config.model_config is None:
            return
        cls._validate_prefill_chunking(
            neuron_config,
            max_num_batched_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
            max_model_len=vllm_config.model_config.max_model_len,
        )
        cls._validate_tensor_parallel_size(
            hf_config, vllm_config.parallel_config.tensor_parallel_size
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

        Raises:
            ValueError: ``max_num_batched_tokens < max_model_len`` and
                segmented prefill is off.
        """
        segmented = bool(neuron_config and neuron_config.kv_segment_size_buckets)
        if not segmented and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"HY-V3 on Neuron needs max_num_batched_tokens >= max_model_len "
                f"when segmented prefill is off. max_num_batched_tokens is "
                f"{max_num_batched_tokens} and max_model_len is {max_model_len}, "
                f"so a long prompt prefills in more than one step, and the "
                f"prefill attention of a later step does not read the earlier "
                f"tokens. Set max_num_batched_tokens to max_model_len."
            )

    @staticmethod
    def _validate_tensor_parallel_size(
        hf_config: PretrainedConfig | dict, tp_size: int
    ) -> None:
        """Stop when the TP size does not split the attention heads evenly.

        Each rank holds ``num_attention_heads / TP`` Q heads. When TP is at
        least the KV head count, each rank holds one KV head, so TP must be a
        multiple of the KV head count. Otherwise the KV heads divide by TP.

        Raises:
            ValueError: The TP size does not divide the heads this way.
        """
        num_heads = _get(hf_config, "num_attention_heads", 64)
        num_kv_heads = _get(hf_config, "num_key_value_heads", 8)
        if num_heads % tp_size != 0:
            raise ValueError(
                f"HY-V3 has {num_heads} attention heads, which do not divide by "
                f"tensor_parallel_size={tp_size}. Use a TP size that divides "
                f"{num_heads}."
            )
        if tp_size >= num_kv_heads:
            ok = tp_size % num_kv_heads == 0
        else:
            ok = num_kv_heads % tp_size == 0
        if not ok:
            raise ValueError(
                f"HY-V3 has {num_kv_heads} KV heads. tensor_parallel_size="
                f"{tp_size} neither divides them nor is a multiple of them."
            )
