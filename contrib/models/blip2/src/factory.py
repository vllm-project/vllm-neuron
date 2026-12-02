# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for BLIP-2 (``Blip2ForConditionalGeneration``).

The plugin registers this class for the checkpoint architecture. vLLM ships its
own class for the same architecture string, and the registration replaces it
in every process that loads the plugin. This class keeps the vLLM multimodal
processor of that upstream class: the BLIP image preprocessing and the
insertion of ``num_query_tokens`` image tokens at the start of each prompt
that has an image. It declares the vLLM multimodal interface, so that the
front end accepts image inputs.

The Neuron model runner builds the model through ``from_configs``. It passes
``text_neuron_config`` for the OPT decoder and ``encoder_neuron_config`` for
the image encoder (vision tower, Q-Former and language projection).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from vllm.model_executor.models.blip2 import (
    Blip2DummyInputsBuilder,
    Blip2MultiModalProcessor,
    Blip2ProcessingInfo,
)
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

from .config import cfg_get

#: The ``encoder_neuron_config`` of the tested setup, for the error messages.
EXAMPLE_ENCODER_CONFIG = (
    '{"tp_size": 16, "num_encoder_input_buckets": [32], '
    '"encoder_attention_block_size": 32}'
)

#: Neuron component data-parallel fields that this model does not implement.
_COMPONENT_DP_FIELDS = (
    "attention_dp_size",
    "embedding_dp_size",
    "mlp_dp_size",
    "lm_head_dp_size",
)


def check_prefill_in_one_step(
    max_num_batched_tokens: int,
    max_model_len: int,
    segmented_prefill: bool,
    enable_prefix_caching: bool,
) -> None:
    """Reject the settings under which a prefill would miss cached context.

    The prefill attention of this model sees only the tokens of the current
    step. A prompt must then prefill in one step: no chunked prefill, no
    segmented prefill, and no prefix-cache hit that skips the cached prefix.

    Raises:
        ValueError: One of the three conditions does not hold.

    Example:
        >>> check_prefill_in_one_step(2048, 2048, False, False)
    """
    if segmented_prefill:
        raise ValueError(
            "BLIP-2 on Neuron does not support segmented prefill. Remove "
            "kv_segment_size_buckets from the neuron_config, and set "
            "--max-num-batched-tokens to --max-model-len."
        )
    if max_num_batched_tokens < max_model_len:
        raise ValueError(
            f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller than "
            f"max_model_len ({max_model_len}). A prefill chunk would not attend "
            "to the earlier chunks of its prompt. Set --max-num-batched-tokens "
            "to --max-model-len or larger."
        )
    if enable_prefix_caching:
        raise ValueError(
            "BLIP-2 on Neuron does not support prefix caching: a prefill after "
            "a prefix-cache hit would not attend to the cached prefix. Pass "
            "--no-enable-prefix-caching (enable_prefix_caching=False)."
        )


def check_engine_config(vllm_config: Any) -> None:
    """Check the engine settings that the model code depends on.

    ``vllm_config`` is the engine config, or None outside an engine (a unit
    test that builds the model directly). A config without a model config or a
    scheduler config skips the prefill checks.

    Raises:
        ValueError: The KV cache dtype is not BF16, speculative decoding or
            decode context parallelism is set, or a prompt would not prefill
            in one step.
    """
    if vllm_config is None:
        return
    cache_config = getattr(vllm_config, "cache_config", None)
    cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
    if cache_dtype not in ("auto", "bfloat16"):
        raise ValueError(
            f"BLIP-2 on Neuron keeps the KV cache in BF16. The engine has "
            f"kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
        )
    if getattr(vllm_config, "speculative_config", None) is not None:
        raise ValueError("BLIP-2 on Neuron does not support speculative decoding.")
    parallel_config = getattr(vllm_config, "parallel_config", None)
    dcp = getattr(parallel_config, "decode_context_parallel_size", 1) or 1
    if dcp != 1:
        raise ValueError(
            f"BLIP-2 on Neuron does not support decode context parallelism "
            f"(decode_context_parallel_size={dcp})."
        )

    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return
    from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

    neuron_config_dict = (vllm_config.additional_config or {}).get(
        "neuron_config"
    ) or {}
    check_prefill_in_one_step(
        scheduler_config.max_num_batched_tokens,
        model_config.max_model_len,
        segmented_prefill_enabled(
            neuron_config_dict,
            scheduler_config.max_num_batched_tokens,
            model_config.max_model_len,
            cache_dtype,
        ),
        bool(getattr(cache_config, "enable_prefix_caching", False)),
    )


def _current_vllm_config() -> Any:
    """Return the vLLM config of this process, or None outside an engine."""
    from vllm.config import get_current_vllm_config_or_none

    return get_current_vllm_config_or_none()


@MULTIMODAL_REGISTRY.register_processor(
    Blip2MultiModalProcessor,
    info=Blip2ProcessingInfo,
    dummy_inputs=Blip2DummyInputsBuilder,
)
class Blip2ForConditionalGeneration(nn.Module, SupportsMultiModal):
    """Factory that checks the configs and builds the BLIP-2 model.

    The class extends ``nn.Module``, has the methods that vLLM's model registry
    checks, and declares ``SupportsMultiModal``, so vLLM treats the
    architecture as a multimodal text generation model. The Neuron model runner
    builds the model through ``from_configs``.
    """

    def __init__(
        self,
        hf_config: Any = None,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hf_config is None and vllm_config is not None:
            hf_config = vllm_config.model_config.hf_config
        self._model = self._select_implementation(
            hf_config, text_neuron_config, encoder_neuron_config
        )

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kwargs
    ):
        """Send the forward pass to the built model."""
        return self._model(input_ids, positions, *args, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor, *args, **kwargs):
        raise NotImplementedError(
            "The Neuron model runner calls the model that from_configs() builds."
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "The Neuron model runner calls the model that from_configs() builds."
        )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        """Return no placeholder: the processor puts the image tokens first.

        Raises:
            ValueError: For a modality other than image.
        """
        if modality.startswith("image"):
            return None
        raise ValueError("Only image modality is supported")

    @classmethod
    def from_configs(
        cls,
        hf_config: Any,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> nn.Module:
        """Check the configs and return the BLIP-2 model."""
        return cls._select_implementation(
            hf_config, text_neuron_config, encoder_neuron_config
        )

    @classmethod
    def _select_implementation(
        cls,
        hf_config: Any,
        text_neuron_config: NeuronConfig | None,
        encoder_neuron_config: EncoderNeuronConfig | None,
    ) -> nn.Module:
        cls._validate_config(hf_config, text_neuron_config, encoder_neuron_config)
        check_engine_config(_current_vllm_config())
        from .model import Blip2ForConditionalGeneration as Model

        return Model.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )

    @classmethod
    def _validate_config(
        cls,
        hf_config: Any,
        text_neuron_config: NeuronConfig | None,
        encoder_neuron_config: EncoderNeuronConfig | None,
    ) -> None:
        """Reject the settings that this model does not implement.

        Raises:
            ValueError: A quantization, a missing or unsupported encoder
                config, or a Neuron feature that this model does not implement.
            NotImplementedError: A disaggregated encoder.
        """
        quantization = text_neuron_config.quantization if text_neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for BLIP-2. Use "
                "None or 'bf16'."
            )
        if cfg_get(hf_config, "quantization_config", None):
            raise ValueError(
                "BLIP-2 on Neuron does not support quantized checkpoints. The "
                "config has a quantization_config."
            )
        if cfg_get(hf_config, "use_decoder_only_language_model", True) is False:
            raise ValueError(
                "This BLIP-2 checkpoint has an encoder-decoder language model "
                "(Flan-T5). BLIP-2 on Neuron supports the OPT decoder only."
            )
        text_config = cfg_get(hf_config, "text_config", None)
        text_model_type = cfg_get(text_config, "model_type", "opt")
        if text_model_type != "opt":
            raise ValueError(
                f"The BLIP-2 text model is {text_model_type!r}. BLIP-2 on Neuron "
                "supports the OPT decoder only."
            )
        if text_neuron_config is not None:
            for name in _COMPONENT_DP_FIELDS:
                value = getattr(text_neuron_config, name, 1) or 1
                if value != 1:
                    raise ValueError(
                        f"BLIP-2 on Neuron does not support {name}={value}. Set "
                        "it to 1."
                    )
            for name in (
                "fp8_packed_kv",
                "gk_decode",
                "enable_decode_sequence_parallel",
            ):
                if getattr(text_neuron_config, name, False):
                    raise ValueError(
                        f"BLIP-2 on Neuron does not support {name}. Remove it "
                        "from the neuron_config."
                    )
            if getattr(text_neuron_config, "kv_segment_size_buckets", None):
                raise ValueError(
                    "BLIP-2 on Neuron does not support segmented prefill. Remove "
                    "kv_segment_size_buckets from the neuron_config."
                )

        if encoder_neuron_config is None:
            raise ValueError(
                "BLIP-2 needs an encoder config. Set additional_config"
                f"['encoder_neuron_config'], for example {EXAMPLE_ENCODER_CONFIG}."
            )
        if (
            encoder_neuron_config.mm_encoder_only
            or encoder_neuron_config.mm_language_model_only
        ):
            raise NotImplementedError(
                "BLIP-2 on Neuron does not support a disaggregated encoder. Remove "
                "--mm-encoder-only and mm_language_model_only."
            )
        num_query_tokens = cfg_get(hf_config, "num_query_tokens", 32)
        if encoder_neuron_config.encoder_attention_block_size != num_query_tokens:
            raise ValueError(
                f"BLIP-2 encodes one image of {num_query_tokens} tokens in each "
                f"attention block. Set encoder_attention_block_size to "
                f"{num_query_tokens}, for example {EXAMPLE_ENCODER_CONFIG}."
            )
        if encoder_neuron_config.encoder_graph_shapes:
            raise ValueError(
                "BLIP-2 on Neuron does not use encoder_graph_shapes. Set "
                f"num_encoder_input_buckets, for example {EXAMPLE_ENCODER_CONFIG}."
            )
        if getattr(encoder_neuron_config, "encoder_cache_block_size", None) not in (
            None,
            num_query_tokens,
        ):
            raise ValueError(
                "BLIP-2 stores one image in each encoder cache block. Remove "
                "encoder_cache_block_size from the encoder_neuron_config, or set it "
                f"to {num_query_tokens}."
            )
        buckets = encoder_neuron_config.num_encoder_input_buckets or []
        if not buckets or any(b % num_query_tokens for b in buckets):
            raise ValueError(
                f"num_encoder_input_buckets is {buckets}. Give buckets that are "
                f"multiples of {num_query_tokens} (whole images), for example "
                f"{EXAMPLE_ENCODER_CONFIG}."
            )
        if encoder_neuron_config.dp_size != 1:
            raise ValueError(
                f"Encoder dp_size {encoder_neuron_config.dp_size} is not supported "
                "for BLIP-2. Set encoder_neuron_config.dp_size to 1."
            )
