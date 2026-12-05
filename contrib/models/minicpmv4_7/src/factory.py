# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for MiniCPM-V 4.7 (text stack) on the Neuron backend.

The factory validates the config, gives vLLM the hybrid-model interface
(``is_hybrid`` and the recurrent state geometry), and builds the text stack.
The vision tower is not implemented. See README.md for the modality coverage.

This module has no heavy import at module level. The front-end process
imports it to read the recurrent state geometry before the model loads.
"""

from typing import TYPE_CHECKING, ClassVar, Literal

import torch
import torch.nn as nn
from transformers import PretrainedConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def _text_config(hf_config):
    """Return the text config of an HF config or of a config dict."""
    if isinstance(hf_config, dict):
        return hf_config.get("text_config", hf_config)
    get_text_config = getattr(hf_config, "get_text_config", None)
    return get_text_config() if get_text_config is not None else hf_config


def _get(config, key: str, default=None):
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


class MiniCPMV4_7ForConditionalGeneration(nn.Module):
    """Factory that validates the config and builds the MiniCPM-V 4.7 text stack.

    Extends nn.Module to satisfy the ModelRegistry requirements of vLLM.
    """

    # <-- MODEL-SPECIFIC: The gated-delta-net layers keep a recurrent state.
    # vLLM reads these flags to build a hybrid cache config, and vLLM Neuron
    # then serves the model on Model Runner V2.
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
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config=None,
        *,
        text_neuron_config=None,
        encoder_neuron_config=None,
    ) -> nn.Module:
        if encoder_neuron_config is not None:
            raise ValueError(
                "This MiniCPM-V 4.7 implementation has no vision encoder. Remove "
                "the encoder neuron config and send text-only requests."
            )
        if neuron_config is None:
            neuron_config = text_neuron_config
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(cls, hf_config, neuron_config) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import MiniCPMV4_7ForCausalLM

        return MiniCPMV4_7ForCausalLM.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(cls, hf_config, neuron_config) -> None:
        """Accept the BF16 MoE text stack only.

        Raises:
            ValueError: The text config is not ``qwen3_5_moe_text``, the
                checkpoint is quantized or not BF16, or a field is not
                supported (see ``MiniCPMV4_7TextConfig``).
        """
        from .config import TEXT_MODEL_TYPE, MiniCPMV4_7TextConfig

        text = _text_config(hf_config)
        text_type = _get(text, "model_type")
        if text_type != TEXT_MODEL_TYPE:
            raise ValueError(
                f"The text config has model_type {text_type!r}. This "
                f"implementation supports the MoE text stack ({TEXT_MODEL_TYPE!r}) "
                "of MiniCPM-V-4.7-35B-A3B only."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"quantization={quantization!r} is not supported for MiniCPM-V "
                "4.7. Use None or 'bf16'."
            )
        if _get(hf_config, "quantization_config") or _get(text, "quantization_config"):
            raise ValueError(
                "A quantized MiniCPM-V 4.7 checkpoint is not supported. Use the "
                "BF16 checkpoint."
            )
        config = MiniCPMV4_7TextConfig.from_configs(hf_config)
        if config.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"MiniCPM-V 4.7 on Neuron supports bfloat16 only. The config has "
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
                than the model's, or a prefill that can take more than one
                step without segmented prefill.
        """
        if vllm_config is None:
            return
        if vllm_config.speculative_config is not None:
            raise ValueError(
                "Speculative decoding is not supported for MiniCPM-V 4.7. "
                "Remove the speculative config."
            )
        model_config = vllm_config.model_config
        if model_config is not None and model_config.dtype != torch.bfloat16:
            raise ValueError(
                f"MiniCPM-V 4.7 on Neuron supports bfloat16 only, not "
                f"{model_config.dtype}. Serve with --dtype bfloat16."
            )
        cache_config = vllm_config.cache_config
        if cache_config is not None:
            if getattr(cache_config, "mamba_cache_mode", "none") not in (None, "none"):
                raise ValueError(
                    "Prefix caching is not supported for MiniCPM-V 4.7: the gated "
                    "delta net does not save recurrent checkpoints. Pass "
                    "--no-enable-prefix-caching."
                )
            if cache_config.cache_dtype not in ("auto", "bfloat16"):
                raise ValueError(
                    f"KV cache dtype {cache_config.cache_dtype!r} is not supported. "
                    "Use the BF16 KV cache (--kv-cache-dtype auto)."
                )
            for name in ("mamba_cache_dtype", "mamba_ssm_cache_dtype"):
                value = getattr(cache_config, name, "auto")
                allowed = (
                    ("auto", "bfloat16")
                    if name == "mamba_cache_dtype"
                    else (
                        "auto",
                        "float32",
                    )
                )
                if value not in allowed:
                    raise ValueError(
                        f"{name}={value!r} is not supported. The model keeps the "
                        "conv state in bfloat16 and the delta-rule state in "
                        "float32. Leave the option at 'auto'."
                    )
        scheduler_config = vllm_config.scheduler_config
        segments = getattr(neuron_config, "kv_segment_size_buckets", None)
        if model_config is not None and scheduler_config is not None and not segments:
            if scheduler_config.max_num_batched_tokens < model_config.max_model_len:
                raise ValueError(
                    "MiniCPM-V 4.7 on Neuron prefills each prompt in one step "
                    "unless segmented prefill is on. max_num_batched_tokens="
                    f"{scheduler_config.max_num_batched_tokens} is smaller than "
                    f"max_model_len={model_config.max_model_len}. Set "
                    "max_num_batched_tokens to max_model_len, or set "
                    "kv_segment_size_buckets in neuron_config."
                )

    # -- vLLM hybrid interface ------------------------------------------------

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config: "VllmConfig") -> list:
        """Return the per-rank state geometry of each GDN layer.

        The platform aligns the attention block to the largest state page. The
        model declares the same geometry in ``get_kv_spec``.
        """
        from vllm.v1.kv_cache_interface import MambaSpec

        from .config import (
            LINEAR_ATTENTION,
            MiniCPMV4_7TextConfig,
            gdn_recurrent_layer_spec,
        )

        config = MiniCPMV4_7TextConfig.from_configs(vllm_config.model_config.hf_config)
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        specs = []
        for i, layer_type in enumerate(config.layer_types):
            if layer_type != LINEAR_ATTENTION:
                continue
            layer = gdn_recurrent_layer_spec(f"layers.{i}.linear_attn", config, tp_size)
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
        """Return the (conv, delta-rule) state shapes of a GDN layer (vLLM IsHybrid)."""
        return cls.get_mamba_specs_from_config(vllm_config)[0].shapes

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: "VllmConfig"):
        """Return the (conv, delta-rule) state dtypes of a GDN layer (vLLM IsHybrid)."""
        return cls.get_mamba_specs_from_config(vllm_config)[0].dtypes
