# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for the Phi-4-reasoning-vision text decoder (``Phi4ForCausalLMV``)."""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


class Phi4ForCausalLMV(nn.Module):
    """Factory that validates the config and builds the text decoder.

    vLLM resolves the ``Phi4ForCausalLMV`` architecture to this class. The class
    does not declare vLLM's multimodal interface, so vLLM serves the model as a
    text-only model. The Neuron model runner calls :meth:`from_configs`;
    ``forward`` passes through to the built model.
    """

    def __init__(
        self,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self._model = self.from_configs(hf_config, neuron_config)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kwargs
    ):
        return self._model(input_ids, positions, *args, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        *,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config=None,
    ) -> nn.Module:
        """Validate the configs, then build the text decoder.

        The runner passes ``text_neuron_config`` and ``encoder_neuron_config``
        when the engine has an ``encoder_neuron_config``. This folder has no
        vision encoder, so that form is refused.
        """
        if encoder_neuron_config is not None:
            raise ValueError(
                "This Phi4ForCausalLMV implementation serves text only and has "
                "no vision encoder. Remove encoder_neuron_config from "
                "--additional-config."
            )
        neuron_config = neuron_config or text_neuron_config
        cls._validate_config(hf_config, neuron_config)
        from vllm.config import get_current_vllm_config_or_none

        # The model runner builds the model inside the engine's config context.
        cls._validate_engine_config(neuron_config, get_current_vllm_config_or_none())

        from .model import Phi4ForCausalLMV as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        """Refuse a checkpoint or a setting that the implementation cannot run.

        The checks stop the build with a clear error, where a config that is not
        supported would otherwise fail deep in the kernels.
        """
        torch_dtype = getattr(hf_config, "torch_dtype", None)
        if torch_dtype is not None and torch_dtype not in (torch.bfloat16, "bfloat16"):
            raise ValueError(
                f"Phi4ForCausalLMV on Neuron supports only bfloat16. The config "
                f"has {torch_dtype!r}. Use a bfloat16 checkpoint."
            )
        if getattr(hf_config, "quantization_config", None):
            raise ValueError(
                "Phi4ForCausalLMV on Neuron does not support quantized "
                "checkpoints. The config has a quantization_config."
            )
        quantization = getattr(neuron_config, "quantization", None)
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for "
                "Phi4ForCausalLMV. Leave it unset or set it to 'bf16'."
            )
        hidden_act = getattr(hf_config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"Phi4ForCausalLMV on Neuron supports only hidden_act='silu'. "
                f"The config has {hidden_act!r}."
            )
        if getattr(hf_config, "attention_bias", False):
            raise ValueError(
                "Phi4ForCausalLMV on Neuron does not support attention_bias=True."
            )
        if getattr(hf_config, "tie_word_embeddings", False):
            raise ValueError(
                "Phi4ForCausalLMV on Neuron supports only an untied LM head. The "
                "config has tie_word_embeddings=True."
            )
        if getattr(hf_config, "sliding_window", None):
            raise ValueError(
                "Phi4ForCausalLMV on Neuron supports only full attention. The "
                f"config has sliding_window={hf_config.sliding_window}."
            )

    @classmethod
    def _validate_engine_config(
        cls, neuron_config: NeuronConfig | None, vllm_config
    ) -> None:
        """Check the engine settings that the model code depends on.

        ``vllm_config`` is the engine config, or None outside an engine (a unit
        test that builds the model directly). A CPU test worker has a default
        config without a model config, so the prefill check is skipped there.

        Raises:
            ValueError: The KV cache dtype is not the model dtype, or a prefill
                in more than one step would run without segmented prefill.
        """
        cache_config = getattr(vllm_config, "cache_config", None)
        cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
        if cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                f"Phi4ForCausalLMV on Neuron keeps the KV cache in bfloat16. The "
                f"engine has kv_cache_dtype={cache_dtype!r}. Leave "
                "--kv-cache-dtype unset."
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
            >>> Phi4ForCausalLMV._validate_prefill_config(None, 4096, 4096)
        """
        segments = neuron_config.kv_segment_size_buckets if neuron_config else None
        if not segments and max_num_batched_tokens < max_model_len:
            raise ValueError(
                f"Phi4ForCausalLMV on Neuron needs segmented prefill when a prompt "
                f"can prefill in more than one step (max_num_batched_tokens="
                f"{max_num_batched_tokens} < max_model_len={max_model_len}). Set "
                "kv_segment_size_buckets in neuron_config, or set "
                "max_num_batched_tokens to max_model_len."
            )
