# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the Llama-3.1-Nemotron-Nano-VL text decoder.

This class plays two roles:

* In the Neuron worker, the model runner calls :meth:`from_configs` with the
  top-level checkpoint config. The factory checks the config and the engine
  settings, then builds the decoder in ``model.py``.
* vLLM's front end and engine core only *inspect* the registered class to
  decide what kind of model it is. The class therefore has the vLLM model
  interface (``__init__(*, vllm_config, prefix)``, ``forward(input_ids,
  positions)``, ``embed_input_ids`` and ``compute_logits``) and no multimodal
  interface, so vLLM serves the checkpoint as a text generation model.
"""

from __future__ import annotations

from typing import ClassVar

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

from .config import SUPPORTED_ROPE_TYPES, NemotronVLConfig, text_config_dict

#: Neuron component data-parallel settings that ``model.py`` does not implement.
_UNSUPPORTED_DP_FIELDS = (
    "attention_dp_size",
    "embedding_dp_size",
    "mlp_dp_size",
    "lm_head_dp_size",
)


class LlamaNemotronNanoVLForCausalLM(nn.Module):
    """Validates the config and builds the text decoder of the checkpoint.

    vLLM's front end inspects this class (it does not build it), and the
    Neuron model runner calls :meth:`from_configs`.
    """

    # vLLM front-end interface tag (inspected, not instantiated there).
    is_text_generation_model: ClassVar[bool] = True

    def __init__(self, *, vllm_config=None, prefix: str = "", **kwargs) -> None:
        raise RuntimeError(
            "LlamaNemotronNanoVLForCausalLM is a factory. The Neuron model runner "
            "builds the model with LlamaNemotronNanoVLForCausalLM.from_configs()."
        )

    # -- vLLM model interface stubs -------------------------------------------
    # vLLM's front end checks that these exist. The runner calls the model
    # that from_configs() returns, never these.
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, **kwargs):
        raise RuntimeError("Factory stub: use the model built by from_configs().")

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("Factory stub: use the model built by from_configs().")

    def compute_logits(self, hidden_states: torch.Tensor):
        raise RuntimeError("Factory stub: use the model built by from_configs().")

    # -- Model runner entry point ---------------------------------------------

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        """Check the configs, then build the text decoder."""
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import NemotronVLForCausalLM

        return NemotronVLForCausalLM.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig | dict, neuron_config: NeuronConfig | None
    ) -> None:
        """Reject a checkpoint config that ``model.py`` does not implement.

        Raises:
            ValueError: The checkpoint is quantized or not BF16, the decoder
                has a bias, an activation other than SiLU, tied embeddings or
                a RoPE type other than ``default`` and ``llama3``, or
                ``neuron_config`` asks for quantization or component data
                parallelism.
        """
        quant_cfg = getattr(hf_config, "quantization_config", None)
        if quant_cfg is None and isinstance(hf_config, dict):
            quant_cfg = hf_config.get("quantization_config")
        text = text_config_dict(hf_config)
        if quant_cfg is not None or text.get("quantization_config") is not None:
            raise ValueError(
                "Quantized checkpoints are not supported. The config has a "
                "quantization_config. Use the BF16 checkpoint."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"neuron_config quantization {quantization!r} is not supported. "
                "Leave it unset or set it to 'bf16'."
            )

        config = NemotronVLConfig.from_configs(text, None)
        if config.torch_dtype != torch.bfloat16:
            raise ValueError(
                f"Only BF16 checkpoints are supported. The text config has the "
                f"dtype {config.torch_dtype}."
            )
        if config.hidden_act != "silu":
            raise ValueError(
                f"Only hidden_act='silu' is supported. The config has "
                f"{config.hidden_act!r}."
            )
        for flag in ("attention_bias", "mlp_bias", "tie_word_embeddings"):
            if getattr(config, flag):
                raise ValueError(f"{flag}=True is not supported.")
        if config.rope_type not in SUPPORTED_ROPE_TYPES:
            raise ValueError(
                f"rope_type {config.rope_type!r} is not supported. Use one of "
                f"{SUPPORTED_ROPE_TYPES}."
            )

        for name in _UNSUPPORTED_DP_FIELDS:
            value = getattr(neuron_config, name, 1) if neuron_config else 1
            if value != 1:
                raise ValueError(
                    f"neuron_config {name}={value} is not supported. Leave it at 1."
                )

    @classmethod
    def _validate_engine_config(
        cls, neuron_config: NeuronConfig | None, vllm_config
    ) -> None:
        """Check the engine settings that the model code depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a
        unit test that builds the model directly). A CPU test worker has a
        default config without a model config, so the prefill check is
        skipped there.

        Raises:
            ValueError: The KV cache dtype is not BF16, LoRA, speculative
                decoding or decode context parallelism is on, or a prefill in
                more than one step would run without segmented prefill.
        """
        cache_config = getattr(vllm_config, "cache_config", None)
        cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
        if cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                f"The KV cache is kept in BF16. The engine has kv_cache_dtype="
                f"{cache_dtype!r}. Leave --kv-cache-dtype unset."
            )
        if getattr(vllm_config, "lora_config", None) is not None:
            raise ValueError("LoRA is not supported. Remove --enable-lora.")
        if getattr(vllm_config, "speculative_config", None) is not None:
            raise ValueError(
                "Speculative decoding is not supported. Remove --speculative-config."
            )
        parallel_config = getattr(vllm_config, "parallel_config", None)
        dcp_size = getattr(parallel_config, "decode_context_parallel_size", 1) or 1
        if dcp_size > 1:
            raise ValueError(
                f"Decode context parallelism (decode_context_parallel_size="
                f"{dcp_size}) is not supported."
            )

        model_config = getattr(vllm_config, "model_config", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if model_config is not None and scheduler_config is not None:
            cls._validate_prefill_config(
                neuron_config,
                max_num_batched_tokens=scheduler_config.max_num_batched_tokens,
                max_model_len=model_config.max_model_len,
            )

    @staticmethod
    def _validate_prefill_config(
        neuron_config: NeuronConfig | None,
        max_num_batched_tokens: int,
        max_model_len: int,
    ) -> None:
        """Refuse a chunked prefill that would not read the cached context.

        With segmented prefill on (``kv_segment_size_buckets``), each prefill
        step attends to the tokens of earlier steps through the paged KV cache.
        With it off, a prefill step runs flash attention over its own tokens
        only. A prompt longer than ``max_num_batched_tokens`` then prefills in
        more than one step, and each later step would ignore the earlier ones.

        Raises:
            ValueError: Segmented prefill is off and ``max_num_batched_tokens``
                is smaller than ``max_model_len``.

        Example:
            >>> LlamaNemotronNanoVLForCausalLM._validate_prefill_config(
            ...     None, 2048, 2048
            ... )
        """
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"A prompt can prefill in more than one step (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}), and "
                "segmented prefill is off. Set kv_segment_size_buckets in "
                "neuron_config, or set max_num_batched_tokens to max_model_len."
            )
