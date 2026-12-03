# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for LLaVA-NeXT (``LlavaNextForConditionalGeneration``).

The plugin registers this class for the checkpoint architecture. vLLM ships its
own class for the same architecture string, and the registration replaces it in
every process that loads the plugin. This class keeps the vLLM multimodal
processor of that upstream class (the anyres image preprocessing and the
expansion of the ``<image>`` placeholder) and declares the vLLM multimodal
interface, so that the front end accepts image inputs.

The Neuron model runner builds the model through ``from_configs``. It passes
``text_neuron_config`` for the Mistral text decoder and
``encoder_neuron_config`` for the CLIP vision tower.

The vision encoder runs one 336 x 336 crop in one attention block of 640 rows,
so the encoder buckets are raw tokens and the crop count of a bucket is
``ceil(bucket / encoder_attention_block_size)``, rounded up to the encoder DP
size.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
import torch.nn as nn
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.llava import LlavaDummyInputsBuilder
from vllm.model_executor.models.llava_next import (
    LlavaNextMultiModalProcessor,
    LlavaNextProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

from .anyres import crops_for_bucket, max_crops_per_image
from .config import crop_block_size

#: The ``encoder_neuron_config`` of the tested setup, for the error messages.
EXAMPLE_ENCODER_CONFIG = (
    '{"num_encoder_input_buckets": [10240], "encoder_attention_block_size": 640}'
)

#: Neuron component data-parallel fields that this model does not implement.
_COMPONENT_DP_FIELDS = (
    "attention_dp_size",
    "embedding_dp_size",
    "mlp_dp_size",
    "lm_head_dp_size",
)


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    """Read a field from an HF config that is a dict or a PretrainedConfig."""
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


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
        >>> check_prefill_in_one_step(4096, 4096, False, False)
    """
    if segmented_prefill:
        raise ValueError(
            "LLaVA-NeXT on Neuron does not support segmented prefill. Remove "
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
            "LLaVA-NeXT on Neuron does not support prefix caching: a prefill "
            "after a prefix-cache hit would not attend to the cached prefix. "
            "Pass --no-enable-prefix-caching (enable_prefix_caching=False)."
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
            f"LLaVA-NeXT on Neuron keeps the KV cache in BF16. The engine has "
            f"kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
        )
    if getattr(vllm_config, "speculative_config", None) is not None:
        raise ValueError("LLaVA-NeXT on Neuron does not support speculative decoding.")
    parallel_config = getattr(vllm_config, "parallel_config", None)
    dcp = getattr(parallel_config, "decode_context_parallel_size", 1) or 1
    if dcp != 1:
        raise ValueError(
            f"LLaVA-NeXT on Neuron does not support decode context parallelism "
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
    LlavaNextMultiModalProcessor,
    info=LlavaNextProcessingInfo,
    dummy_inputs=LlavaDummyInputsBuilder,
)
class LlavaNextForConditionalGeneration(nn.Module, SupportsMultiModal):
    """Factory that checks the configs and builds the LLaVA-NeXT model.

    The class extends ``nn.Module``, has the methods that vLLM's model registry
    checks, and declares ``SupportsMultiModal``, so vLLM treats the
    architecture as a multimodal text generation model. The Neuron model
    runner builds the model through ``from_configs``.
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
        """Return the image placeholder of the chat template, as vLLM's class does.

        Raises:
            ValueError: For a modality other than image.
        """
        if modality.startswith("image"):
            return "<image>"
        raise ValueError("Only image modality is supported")

    @classmethod
    def from_configs(
        cls,
        hf_config: Any,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> nn.Module:
        """Check the configs and return the LLaVA-NeXT model."""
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
        from .model import LlavaNextForConditionalGeneration as Model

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

        The text and vision config checks (activation, sliding window, RoPE
        type, feature layer and strategy, block size) run in ``config.py``.

        Raises:
            ValueError: A quantization, a missing or unsupported encoder
                config, or a Neuron feature that this model does not implement.
        """
        quantization = text_neuron_config.quantization if text_neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Quantization {quantization!r} is not supported for LLaVA-NeXT. "
                "Use None or 'bf16'."
            )
        if _cfg_get(hf_config, "quantization_config", None):
            raise ValueError(
                "LLaVA-NeXT on Neuron does not support quantized checkpoints. The "
                "config has a quantization_config. Use the float16 checkpoint."
            )
        vision_config = _cfg_get(hf_config, "vision_config", None)
        if vision_config is None:
            raise ValueError(
                "The config has no vision_config. LLaVA-NeXT needs the CLIP "
                "vision tower config."
            )
        if text_neuron_config is not None:
            for name in _COMPONENT_DP_FIELDS:
                value = getattr(text_neuron_config, name, 1) or 1
                if value != 1:
                    raise ValueError(
                        f"LLaVA-NeXT on Neuron does not support {name}={value}. "
                        "Set it to 1."
                    )
            for name in (
                "fp8_packed_kv",
                "gk_decode",
                "enable_decode_sequence_parallel",
            ):
                if getattr(text_neuron_config, name, False):
                    raise ValueError(
                        f"LLaVA-NeXT on Neuron does not support {name}. Remove it "
                        "from the neuron_config."
                    )
            if getattr(text_neuron_config, "kv_segment_size_buckets", None):
                raise ValueError(
                    "LLaVA-NeXT on Neuron does not support segmented prefill. "
                    "Remove kv_segment_size_buckets from the neuron_config."
                )

        if encoder_neuron_config is None:
            raise ValueError(
                "LLaVA-NeXT needs an encoder config. Set additional_config"
                f"['encoder_neuron_config'], for example {EXAMPLE_ENCODER_CONFIG}."
            )
        if (
            encoder_neuron_config.mm_encoder_only
            or encoder_neuron_config.mm_language_model_only
        ):
            raise ValueError(
                "LLaVA-NeXT on Neuron runs the vision encoder and the text decoder "
                "in one engine. Remove mm_encoder_only and mm_language_model_only."
            )
        if encoder_neuron_config.encoder_graph_shapes:
            raise ValueError(
                "LLaVA-NeXT on Neuron does not use encoder_graph_shapes. Set "
                f"num_encoder_input_buckets, for example {EXAMPLE_ENCODER_CONFIG}."
            )
        image_size = _cfg_get(vision_config, "image_size", 336)
        patch_size = _cfg_get(vision_config, "patch_size", 14)
        block_size = crop_block_size((image_size // patch_size) ** 2 + 1)
        if encoder_neuron_config.encoder_attention_block_size != block_size:
            raise ValueError(
                f"encoder_attention_block_size is "
                f"{encoder_neuron_config.encoder_attention_block_size}. One "
                f"attention block holds one {image_size} x {image_size} crop: set "
                f"it to {block_size}, for example {EXAMPLE_ENCODER_CONFIG}."
            )
        buckets = encoder_neuron_config.num_encoder_input_buckets or []
        if not buckets:
            raise ValueError(
                "num_encoder_input_buckets is empty. Set the encoder buckets, for "
                f"example {EXAMPLE_ENCODER_CONFIG}."
            )
        pinpoints = _cfg_get(hf_config, "image_grid_pinpoints", None) or []
        if pinpoints:
            needed = max_crops_per_image([list(p) for p in pinpoints], image_size)
            largest = crops_for_bucket(
                max(buckets), block_size, encoder_neuron_config.dp_size
            )
            if largest < needed:
                raise ValueError(
                    f"The largest encoder bucket ({max(buckets)}) holds {largest} "
                    f"crops, but one image can need {needed}. Add a bucket of at "
                    f"least {needed * block_size} tokens."
                )
