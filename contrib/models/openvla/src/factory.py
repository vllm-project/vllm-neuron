# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for OpenVLA (``OpenVLAForActionPrediction``).

The plugin registers this class for the checkpoint architecture. vLLM ships its
own class for the same architecture string (it needs ``timm``), and the
registration replaces it in every process that loads the plugin. This class
keeps the vLLM multimodal processor of that upstream class: the 6-channel
OpenVLA image preprocessing and the insertion of 256 image tokens after BOS.
It declares the vLLM multimodal interface, so that the front end accepts image
inputs.

The Neuron model runner builds the model through ``from_configs``. It passes
``text_neuron_config`` for the Llama-2 language model and
``encoder_neuron_config`` for the vision backbone.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
import torch.nn as nn
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.openvla import (
    OpenVLADummyInputsBuilder,
    OpenVLAMultiModalProcessor,
    OpenVLAProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

from .config import cfg_get

#: The image tokens of one 224 x 224 image (16 x 16 patches of 14 x 14).
IMAGE_TOKENS = 256

#: The ``encoder_neuron_config`` of the tested setup, for the error messages.
EXAMPLE_ENCODER_CONFIG = (
    '{"tp_size": 16, "num_encoder_input_buckets": [256], '
    '"encoder_attention_block_size": 256}'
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
            "OpenVLA on Neuron does not support segmented prefill. Remove "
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
            "OpenVLA on Neuron does not support prefix caching: a prefill after "
            "a prefix-cache hit would not attend to the cached prefix. Pass "
            "--no-enable-prefix-caching (enable_prefix_caching=False)."
        )


def check_engine_config(vllm_config: Any) -> None:
    """Check the engine settings that the model code depends on.

    ``vllm_config`` is the engine config, or None outside an engine (a unit
    test that builds the model directly). A CPU test worker has a default
    config without a model config, so the prefill checks are skipped there.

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
            f"OpenVLA on Neuron keeps the KV cache in BF16. The engine has "
            f"kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
        )
    if getattr(vllm_config, "speculative_config", None) is not None:
        raise ValueError("OpenVLA on Neuron does not support speculative decoding.")
    parallel_config = getattr(vllm_config, "parallel_config", None)
    dcp = getattr(parallel_config, "decode_context_parallel_size", 1) or 1
    if dcp != 1:
        raise ValueError(
            f"OpenVLA on Neuron does not support decode context parallelism "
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
    OpenVLAMultiModalProcessor,
    info=OpenVLAProcessingInfo,
    dummy_inputs=OpenVLADummyInputsBuilder,
)
class OpenVLAForActionPrediction(nn.Module, SupportsMultiModal):
    """Factory that checks the configs and builds the OpenVLA model.

    The class extends ``nn.Module``, has the methods that vLLM's model registry
    checks, and declares ``SupportsMultiModal``, so vLLM treats the
    architecture as a multimodal text generation model. The Neuron model runner
    builds the model through ``from_configs``.
    """

    # The same value as vLLM's own class: the processor normalizes on the host.
    supports_mm_device_do_normalize: ClassVar[bool] = False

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
        """Return no placeholder: the processor inserts the image tokens after BOS.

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
        """Check the configs and return the OpenVLA model."""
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
        from .model import OpenVLAForActionPrediction as Model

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
        """
        quantization = text_neuron_config.quantization if text_neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for OpenVLA. Use "
                "None or 'bf16'."
            )
        if cfg_get(hf_config, "quantization_config", None):
            raise ValueError(
                "OpenVLA on Neuron does not support quantized checkpoints. The "
                "config has a quantization_config. Use the BF16 checkpoint."
            )
        if text_neuron_config is not None:
            for name in _COMPONENT_DP_FIELDS:
                value = getattr(text_neuron_config, name, 1) or 1
                if value != 1:
                    raise ValueError(
                        f"OpenVLA on Neuron does not support {name}={value}. Set "
                        "it to 1."
                    )
            for name in (
                "fp8_packed_kv",
                "gk_decode",
                "enable_decode_sequence_parallel",
            ):
                if getattr(text_neuron_config, name, False):
                    raise ValueError(
                        f"OpenVLA on Neuron does not support {name}. Remove it "
                        "from the neuron_config."
                    )
            if getattr(text_neuron_config, "kv_segment_size_buckets", None):
                raise ValueError(
                    "OpenVLA on Neuron does not support segmented prefill. Remove "
                    "kv_segment_size_buckets from the neuron_config."
                )

        if encoder_neuron_config is None:
            raise ValueError(
                "OpenVLA needs an encoder config. Set additional_config"
                f"['encoder_neuron_config'], for example {EXAMPLE_ENCODER_CONFIG}."
            )
        if (
            encoder_neuron_config.mm_encoder_only
            or encoder_neuron_config.mm_language_model_only
        ):
            raise NotImplementedError(
                "OpenVLA on Neuron does not support a disaggregated encoder. Remove "
                "--mm-encoder-only and mm_language_model_only."
            )
        if encoder_neuron_config.encoder_attention_block_size != IMAGE_TOKENS:
            raise ValueError(
                "OpenVLA encodes one image of 256 tokens in each attention block. "
                f"Set encoder_attention_block_size to {IMAGE_TOKENS}, for example "
                f"{EXAMPLE_ENCODER_CONFIG}."
            )
        if encoder_neuron_config.encoder_graph_shapes:
            raise ValueError(
                "OpenVLA on Neuron does not use encoder_graph_shapes. Set "
                f"num_encoder_input_buckets, for example {EXAMPLE_ENCODER_CONFIG}."
            )
        buckets = encoder_neuron_config.num_encoder_input_buckets or []
        if not buckets or any(b % IMAGE_TOKENS for b in buckets):
            raise ValueError(
                f"num_encoder_input_buckets is {buckets}. Give buckets that are "
                f"multiples of {IMAGE_TOKENS} (whole images), for example "
                f"{EXAMPLE_ENCODER_CONFIG}."
            )
        if encoder_neuron_config.dp_size != 1:
            raise ValueError(
                f"The encoder data-parallel degree is {encoder_neuron_config.dp_size}. "
                "OpenVLA on Neuron shards the vision backbone over all ranks: set "
                "the encoder tp_size to the tensor-parallel size, for example "
                f"{EXAMPLE_ENCODER_CONFIG}."
            )
