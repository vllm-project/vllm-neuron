# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for Kimi-Linear on the Neuron backend.

The factory validates the config and the engine settings, gives vLLM the
hybrid-model interface (``is_hybrid`` and the recurrent state geometry), and
builds the model.

This module has no heavy import at module level. The front-end process
imports it to read the recurrent state geometry before the model loads.
"""

from typing import TYPE_CHECKING, ClassVar, Literal

import torch
import torch.nn as nn
from transformers import PretrainedConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def _get(config, key: str, default=None):
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


class KimiLinearForCausalLM(nn.Module):
    """Factory that validates the config and builds the Kimi-Linear model.

    Extends nn.Module to satisfy the ModelRegistry requirements of vLLM.
    """

    # <-- MODEL-SPECIFIC: The KDA layers keep a recurrent state. vLLM reads
    # these flags to build a hybrid cache config, and vLLM Neuron then serves
    # the model on Model Runner V2.
    is_hybrid: ClassVar[Literal[True]] = True
    has_inner_state: ClassVar[Literal[True]] = True

    # vLLM finds a generative model by the ``vllm_config`` keyword of
    # ``__init__``, ``forward(input_ids, positions)``, ``embed_input_ids`` and
    # ``compute_logits``.
    def __init__(
        self,
        hf_config: PretrainedConfig,
        neuron_config=None,
        *,
        vllm_config: "VllmConfig | None" = None,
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
        return self._model(*args, input_ids=input_ids, positions=positions, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config=None) -> nn.Module:
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(cls, hf_config, neuron_config) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import KimiLinearForCausalLM as NeuronKimiLinearForCausalLM

        return NeuronKimiLinearForCausalLM.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(cls, hf_config, neuron_config) -> None:
        """Accept the BF16 Kimi-Linear architecture only.

        Raises:
            ValueError: The config is not ``kimi_linear``, the checkpoint is
                quantized or not BF16, or a field is not supported (see
                ``KimiLinearConfig.validate``).
        """
        from .config import KimiLinearConfig

        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"quantization={quantization!r} is not supported for Kimi-Linear. "
                "Use None or 'bf16'."
            )
        if _get(hf_config, "quantization_config"):
            raise ValueError(
                "A quantized Kimi-Linear checkpoint is not supported. Use the BF16 "
                "checkpoint."
            )
        config = KimiLinearConfig.from_configs(hf_config)
        if config.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"Kimi-Linear on Neuron supports bfloat16 only. The config has "
                f"{config.torch_dtype}. Serve with --dtype bfloat16."
            )

    @classmethod
    def _validate_engine_config(cls, neuron_config, vllm_config) -> None:
        """Refuse the engine settings that the model does not support.

        ``vllm_config`` is the engine config, or None outside an engine (a
        unit test that builds the model directly).

        Raises:
            ValueError: Speculative decoding, a dtype other than bfloat16,
                prefix caching, an FP8 KV cache, a recurrent state dtype other
                than the model's, segmented prefill, or a prefill that can take
                more than one step.
        """
        if vllm_config is None:
            return
        if vllm_config.speculative_config is not None:
            raise ValueError(
                "Speculative decoding is not supported for Kimi-Linear. Remove the "
                "speculative config."
            )
        model_config = vllm_config.model_config
        if model_config is not None and model_config.dtype != torch.bfloat16:
            raise ValueError(
                f"Kimi-Linear on Neuron supports bfloat16 only, not "
                f"{model_config.dtype}. Serve with --dtype bfloat16."
            )
        cache_config = vllm_config.cache_config
        if cache_config is not None:
            if getattr(cache_config, "mamba_cache_mode", "none") not in (None, "none"):
                raise ValueError(
                    "Prefix caching is not supported for Kimi-Linear: the KDA "
                    "layers do not save intermediate state checkpoints. Pass "
                    "--no-enable-prefix-caching."
                )
            if cache_config.cache_dtype not in ("auto", "bfloat16"):
                raise ValueError(
                    f"KV cache dtype {cache_config.cache_dtype!r} is not supported. "
                    "Use the BF16 KV cache (--kv-cache-dtype auto)."
                )
            allowed_state_dtypes = {
                "mamba_cache_dtype": ("auto", "bfloat16"),
                "mamba_ssm_cache_dtype": ("auto", "float32"),
            }
            for name, allowed in allowed_state_dtypes.items():
                value = getattr(cache_config, name, "auto")
                if value not in allowed:
                    raise ValueError(
                        f"{name}={value!r} is not supported. The model keeps the "
                        "conv state in bfloat16 and the delta-rule state in "
                        "float32. Leave the option at 'auto'."
                    )
        if getattr(neuron_config, "kv_segment_size_buckets", None):
            raise ValueError(
                "Segmented prefill (kv_segment_size_buckets) is not supported for "
                "Kimi-Linear. Remove kv_segment_size_buckets from neuron_config."
            )
        scheduler_config = vllm_config.scheduler_config
        if model_config is not None and scheduler_config is not None:
            if scheduler_config.max_num_batched_tokens < model_config.max_model_len:
                raise ValueError(
                    "Kimi-Linear on Neuron prefills each prompt in one step. "
                    f"max_num_batched_tokens={scheduler_config.max_num_batched_tokens} "
                    f"is smaller than max_model_len={model_config.max_model_len}. "
                    "Set max_num_batched_tokens to max_model_len."
                )

    # -- vLLM hybrid interface ------------------------------------------------

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config: "VllmConfig") -> list:
        """Return the per-rank state geometry of each KDA layer.

        The platform aligns the attention block to the largest state page. The
        model declares the same geometry in ``get_kv_spec``.
        """
        from vllm.v1.kv_cache_interface import MambaSpec

        from .config import KimiLinearConfig, kda_recurrent_layer_spec

        config = KimiLinearConfig.from_configs(vllm_config.model_config.hf_config)
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        specs = []
        for i in config.kda_layer_ids:
            layer = kda_recurrent_layer_spec(f"layers.{i}.self_attn", config, tp_size)
            specs.append(
                MambaSpec(
                    block_size=-1,
                    shapes=layer.state_shapes,
                    dtypes=layer.state_dtypes,
                    mamba_type=layer.state_backend_type,
                    num_prefill_checkpoint_blocks=layer.state_num_prefill_checkpoint_blocks,
                    prefill_checkpoint_alignment=layer.state_prefill_checkpoint_alignment,
                    num_heads=layer.state_num_heads,
                    tokens_per_state=layer.state_tokens_per_state,
                    tp_replicated=layer.state_tp_replicated,
                )
            )
        return specs

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: "VllmConfig"):
        """Return the (conv, delta-rule) state shapes of a KDA layer (vLLM IsHybrid)."""
        return cls.get_mamba_specs_from_config(vllm_config)[0].shapes

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: "VllmConfig"):
        """Return the (conv, delta-rule) state dtypes of a KDA layer (vLLM IsHybrid)."""
        return cls.get_mamba_specs_from_config(vllm_config)[0].dtypes
