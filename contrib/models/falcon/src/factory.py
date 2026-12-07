# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for Falcon model selection based on platform and configuration."""

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


class FalconForCausalLM(nn.Module):
    """Factory that validates the config and selects the Falcon implementation.

    This class extends nn.Module to satisfy the vLLM ModelRegistry requirements.
    The factory keeps the selected implementation and sends forward() calls to it.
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
        """Validate the configs. Then make the Falcon implementation."""
        from vllm.config import get_current_vllm_config_or_none

        cls._validate_config(hf_config, neuron_config)
        cls._validate_prefill_config(get_current_vllm_config_or_none())

        from .model import FalconForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Make sure that the implementation supports the model configuration.

        Stop at construction with a clear error. Without this check, an
        unsupported Falcon variant gives a shape mismatch in a kernel.
        """
        if getattr(hf_config, "quantization_config", None):
            raise ValueError(
                "Falcon on Neuron supports only unquantized bfloat16 checkpoints. "
                f"The config has quantization_config="
                f"{hf_config.quantization_config!r}."
            )

        # transformers 5 names the field ``dtype``. ``torch_dtype`` is the name
        # in a plain namespace or an older config.
        torch_dtype = getattr(hf_config, "dtype", None)
        if torch_dtype is None:
            torch_dtype = getattr(hf_config, "torch_dtype", None)
        if torch_dtype is not None and torch_dtype not in (
            torch.bfloat16,
            "bfloat16",
        ):
            raise ValueError(
                f"Falcon on Neuron supports only bfloat16. The config has {torch_dtype!r}."
            )

        # The implementation is the new decoder architecture (Falcon-40B). The
        # older Falcon-7B layout has multi-query attention and one LayerNorm.
        required = {
            "new_decoder_architecture": True,
            "parallel_attn": True,
            "alibi": False,
            "bias": False,
        }
        for name, expected in required.items():
            value = getattr(hf_config, name, expected)
            if bool(value) != expected:
                raise ValueError(
                    f"Falcon on Neuron needs {name}={expected}. The config has "
                    f"{name}={value!r}. Use a Falcon-40B style checkpoint."
                )

        num_ln = getattr(hf_config, "num_ln_in_parallel_attn", None)
        if num_ln not in (None, 2):
            raise ValueError(
                f"Falcon on Neuron needs num_ln_in_parallel_attn=2. The config has "
                f"{num_ln!r}."
            )

        activation = getattr(hf_config, "activation", "gelu")
        if activation != "gelu":
            raise ValueError(
                f"Falcon on Neuron supports only the exact 'gelu' activation. The "
                f"config has {activation!r}."
            )

        rope_parameters = getattr(hf_config, "rope_parameters", None) or {}
        rope_type = rope_parameters.get("rope_type", "default")
        rope_scaling = getattr(hf_config, "rope_scaling", None)
        if rope_type != "default" or (
            isinstance(rope_scaling, dict)
            and rope_scaling.get("rope_type", rope_scaling.get("type", "default"))
            != "default"
        ):
            raise ValueError(
                f"Falcon on Neuron supports only default RoPE. The config has "
                f"rope_type={rope_type!r} and rope_scaling={rope_scaling!r}."
            )

    @staticmethod
    def _validate_prefill_config(vllm_config) -> None:
        """Reject chunked prefill when segmented prefill is off.

        Full prefill (``NF.flash_attention``) attends only to the tokens of the
        current step. When ``max_num_batched_tokens`` is less than
        ``max_model_len``, a prompt can take more than one prefill step, and a
        later step must also attend to the tokens that the earlier steps put in
        the KV cache. Only segmented prefill (``NF.segmented_attention``) reads
        them. The plugin turns segmented prefill off for some configurations,
        for example a chunk size that the segmented kernel does not support, or
        an FP8 KV cache without the packed layout. A chunked prefill would then
        give wrong output, so stop at construction.

        Args:
            vllm_config: The vLLM config, or None outside an engine (for
                example in a unit test that builds the model directly).
        """
        if vllm_config is None:
            return
        model_config = getattr(vllm_config, "model_config", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if model_config is None or scheduler_config is None:
            return

        from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

        max_num_batched_tokens = scheduler_config.max_num_batched_tokens
        max_model_len = model_config.max_model_len
        if max_num_batched_tokens >= max_model_len:
            return
        neuron_config_dict = (
            getattr(vllm_config, "additional_config", None) or {}
        ).get("neuron_config") or {}
        cache_dtype = getattr(vllm_config.cache_config, "cache_dtype", None)
        if not segmented_prefill_enabled(
            neuron_config_dict, max_num_batched_tokens, max_model_len, cache_dtype
        ):
            raise ValueError(
                f"max_num_batched_tokens ({max_num_batched_tokens}) is less than "
                f"max_model_len ({max_model_len}), so a prompt can take more than "
                "one prefill step, but segmented prefill is off for this "
                f"configuration (cache_dtype={cache_dtype!r}). Full prefill does "
                "not attend to the tokens of the earlier steps. Set "
                "max_num_batched_tokens to max_model_len or larger."
            )
