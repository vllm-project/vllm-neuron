# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory and vLLM registration surface for Mage-VL (``MageVLForConditionalGeneration``).

vLLM has no class of its own for this architecture. The plugin registers this
class with vLLM's ``ModelRegistry``, and this module registers the multimodal
processor with ``MULTIMODAL_REGISTRY``. The class declares vLLM's multimodal
interface, so that the front end accepts image inputs. The Neuron model
runner builds the model through ``from_configs``. It passes
``text_neuron_config`` for the text decoder and ``encoder_neuron_config`` for
the vision tower.

The checkpoint's image processor is ``Qwen2VLImageProcessor`` (patch 16,
``temporal_patch_size`` 1, 2 x 2 merge) and its tokenizer is a Qwen2
tokenizer. The checkpoint's own processor class adds a video codec path, so
the processor here builds a ``Qwen2VLProcessor`` from the checkpoint files and
reuses vLLM's Qwen2-VL prompt expansion for images. Video is not supported.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any, ClassVar

import torch
import torch.nn as nn
from transformers.models.qwen2_vl import Qwen2VLImageProcessor, Qwen2VLProcessor
from transformers.models.qwen2_vl.video_processing_qwen2_vl import (
    Qwen2VLVideoProcessor,
)
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.qwen2_vl import (
    Qwen2VLDummyInputsBuilder,
    Qwen2VLMultiModalProcessor,
    Qwen2VLProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.processing import PromptReplacement

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

#: The ``encoder_neuron_config`` of the tested setup, for the error messages.
EXAMPLE_ENCODER_CONFIG = (
    '{"tp_size": 16, "num_encoder_input_buckets": [1024], '
    '"encoder_attention_block_size": 1024}'
)

#: Image processor arguments that a request may override.
_IMAGE_PROCESSOR_KWARGS = ("min_pixels", "max_pixels", "size")

VIDEO_UNSUPPORTED = (
    "Mage-VL on Neuron takes image inputs only. Set "
    '--limit-mm-per-prompt \'{"image": 1, "video": 0}\'.'
)


def _get(config: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from an HF config object or a dict."""
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


# ---------------------------------------------------------------------------
# Multimodal processor (image only)
# ---------------------------------------------------------------------------


class MageVLProcessingInfo(Qwen2VLProcessingInfo):
    """Processing info for Mage-VL: the Qwen2-VL image path, no video."""

    def get_hf_config(self):
        return self.ctx.model_config.hf_config

    def get_hf_processor(self, **kwargs: object) -> Qwen2VLProcessor:
        """Return a ``Qwen2VLProcessor`` built from the checkpoint files.

        The image processor arguments of the first call (``min_pixels``,
        ``max_pixels``, ``size``) are kept; vLLM passes the request's
        ``mm_processor_kwargs`` again when it calls the processor.
        """
        processor = getattr(self, "_mage_vl_hf_processor", None)
        if processor is None:
            merged = self.ctx.get_merged_mm_kwargs(kwargs)
            image_kwargs = {
                k: v for k, v in merged.items() if k in _IMAGE_PROCESSOR_KWARGS
            }
            model_config = self.ctx.model_config
            image_processor = Qwen2VLImageProcessor.from_pretrained(
                model_config.model, revision=model_config.revision, **image_kwargs
            )
            processor = Qwen2VLProcessor(
                image_processor=image_processor,
                tokenizer=self.get_tokenizer(),
                video_processor=Qwen2VLVideoProcessor(),
            )
            self._mage_vl_hf_processor = processor
        return processor

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None}

    def get_mm_max_tokens_per_item(
        self, seq_len: int, mm_counts: Mapping[str, int]
    ) -> Mapping[str, int]:
        return {"image": self.get_max_image_tokens()}


class MageVLDummyInputsBuilder(Qwen2VLDummyInputsBuilder):
    """Dummy inputs for Mage-VL: images only."""

    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        image_token: str = self.info.get_hf_processor().image_token
        return image_token * mm_counts.get("image", 0)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ):
        width, height = self.info.get_image_size_with_most_features()
        return {
            "image": self._get_dummy_images(
                width=width,
                height=height,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            ),
        }


class MageVLMultiModalProcessor(Qwen2VLMultiModalProcessor):
    """Expands each ``<|image_pad|>`` to the merged tokens of its image."""

    def _get_prompt_updates(
        self,
        mm_items,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs,
    ) -> Sequence[PromptReplacement]:
        hf_processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        image_token_id = self.info.get_tokenizer().get_vocab()[hf_processor.image_token]
        merge_length = hf_processor.image_processor.merge_size**2

        def get_replacement(item_idx: int, modality: str):
            grid_thw = out_mm_kwargs[modality][item_idx][f"{modality}_grid_thw"].data
            assert isinstance(grid_thw, torch.Tensor)
            return [image_token_id] * (int(grid_thw.prod()) // merge_length)

        return [
            PromptReplacement(
                modality="image",
                target=[image_token_id],
                replacement=partial(get_replacement, modality="image"),
            )
        ]


# ---------------------------------------------------------------------------
# Config and engine checks
# ---------------------------------------------------------------------------


def check_prefill_chunking(
    max_num_batched_tokens: int, max_model_len: int, segmented_prefill: bool
) -> None:
    """Reject a chunked prefill that would not attend to the cached context.

    With segmented prefill on, a prefill chunk attends to the KV cache of the
    earlier chunks (``NF.segmented_attention``). With it off, the prefill
    attention sees only the tokens of the current step, so a prompt must
    prefill in one step.

    Raises:
        ValueError: If segmented prefill is off and ``max_num_batched_tokens``
            is smaller than ``max_model_len``.

    Example:
        >>> check_prefill_chunking(2048, 2048, False)  # one-step prefill
        >>> check_prefill_chunking(1024, 4096, True)  # segmented prefill
    """
    if segmented_prefill:
        return
    if max_num_batched_tokens < max_model_len:
        raise ValueError(
            f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller than "
            f"max_model_len ({max_model_len}), but segmented prefill is off. A "
            "prefill chunk would not attend to the earlier chunks of its prompt. "
            "Set max_num_batched_tokens to max_model_len or larger, or turn on "
            "segmented prefill (kv_segment_size_buckets in neuron_config)."
        )


def check_engine_config(vllm_config: Any) -> None:
    """Check the engine settings that the model code depends on.

    ``vllm_config`` is the engine config, or None outside an engine (a unit
    test that builds the model directly). A CPU test worker has a default
    config without a model config, so the prefill check is skipped there.

    Raises:
        ValueError: The KV cache dtype is not BF16, a prefill in more than one
            step would run without segmented prefill, or the engine accepts
            video inputs.
    """
    if vllm_config is None:
        return
    cache_config = getattr(vllm_config, "cache_config", None)
    cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
    if cache_dtype not in ("auto", "bfloat16"):
        raise ValueError(
            f"Mage-VL on Neuron keeps the KV cache in bfloat16. The engine has "
            f"kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
        )

    model_config = getattr(vllm_config, "model_config", None)
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return
    from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

    neuron_config_dict = (vllm_config.additional_config or {}).get(
        "neuron_config"
    ) or {}
    check_prefill_chunking(
        scheduler_config.max_num_batched_tokens,
        model_config.max_model_len,
        segmented_prefill_enabled(
            neuron_config_dict,
            scheduler_config.max_num_batched_tokens,
            model_config.max_model_len,
            cache_dtype,
        ),
    )

    multimodal_config = getattr(model_config, "multimodal_config", None)
    if multimodal_config is not None:
        if multimodal_config.get_limit_per_prompt("video"):
            raise ValueError(VIDEO_UNSUPPORTED)


def validate_config(
    hf_config: Any,
    text_neuron_config: NeuronConfig | None,
    encoder_neuron_config: EncoderNeuronConfig | None,
    tp_degree: int | None = None,
) -> None:
    """Reject the settings that this model does not implement.

    Args:
        hf_config: The HF config or the ``config.json`` dict.
        text_neuron_config: The NeuronConfig of the text decoder.
        encoder_neuron_config: The EncoderNeuronConfig of the vision tower.
        tp_degree: The text TP degree, to check the head and vocab split.

    Raises:
        ValueError: For an unsupported quantization, a quantized checkpoint, a
            checkpoint dtype other than BF16, a sliding window, an attention
            bias, a hidden activation or a RoPE type other than those of the
            checkpoint, a TP degree that does not divide the heads, the
            intermediate size or the vocabulary, a vision TP degree that does
            not divide the vision heads, or a missing or EPD-split encoder
            config. The vision config rejects the vision layouts it does not
            implement (``MageVLVisionConfig``).
    """
    from .config import MageVLConfig

    quantization = text_neuron_config.quantization if text_neuron_config else None
    if quantization not in (None, "bf16"):
        raise ValueError(
            f"Quantization {quantization!r} is not supported for Mage-VL. Use "
            "None or 'bf16'."
        )
    if _get(hf_config, "quantization_config") or _get(
        _get(hf_config, "text_config"), "quantization_config"
    ):
        raise ValueError(
            "Mage-VL on Neuron does not support quantized checkpoints. The config "
            "has a quantization_config. Use the BF16 checkpoint."
        )

    config = MageVLConfig.from_configs(hf_config)
    text, vision = config.text_config, config.vision_config
    if text.torch_dtype != torch.bfloat16:
        raise ValueError(
            f"The checkpoint dtype is {text.torch_dtype}. Mage-VL on Neuron "
            "serves the BF16 checkpoint."
        )
    if text.use_sliding_window:
        raise ValueError(
            "Mage-VL on Neuron has no sliding-window attention. The text config "
            "sets use_sliding_window. Use a checkpoint with full attention."
        )
    if text.attention_bias:
        raise ValueError(
            "The text config sets attention_bias. Mage-VL on Neuron implements "
            "the text attention without a bias."
        )
    if text.hidden_act != "silu":
        raise ValueError(
            f"The text hidden_act {text.hidden_act!r} is not supported. Mage-VL "
            "on Neuron implements 'silu'."
        )
    if text.rope_type != "default":
        raise ValueError(
            f"The text RoPE type {text.rope_type!r} is not supported. Mage-VL on "
            "Neuron implements the default 1D RoPE."
        )

    if tp_degree:
        for name, value in (
            ("num_attention_heads", text.num_attention_heads),
            ("intermediate_size", text.intermediate_size),
            ("vocab_size", text.vocab_size),
        ):
            if value % tp_degree != 0:
                raise ValueError(
                    f"The text {name} {value} does not divide by the TP degree "
                    f"{tp_degree}. Use a TP degree that divides it."
                )
        kv = text.num_key_value_heads
        if kv % tp_degree != 0 and tp_degree % kv != 0:
            raise ValueError(
                f"The {kv} KV heads and the TP degree {tp_degree} do not divide "
                "each other. Use a TP degree that divides or is a multiple of it."
            )

    if encoder_neuron_config is None:
        raise ValueError(
            "Mage-VL needs encoder_neuron_config in additional_config, for "
            f"example {EXAMPLE_ENCODER_CONFIG}."
        )
    if encoder_neuron_config.mm_encoder_only or (
        encoder_neuron_config.mm_language_model_only
    ):
        raise ValueError(
            "Mage-VL runs the vision tower and the text decoder in one engine. "
            "Remove mm_encoder_only and mm_language_model_only."
        )
    vision_tp = getattr(encoder_neuron_config, "tp_size", None)
    if vision_tp and vision.num_attention_heads % vision_tp != 0:
        raise ValueError(
            f"The {vision.num_attention_heads} vision heads do not divide by the "
            f"vision TP degree {vision_tp}. Set encoder_neuron_config tp_size to "
            "a divisor of the vision heads."
        )
    merge_unit = vision.spatial_merge_size**2
    for block_size in encoder_neuron_config.get_attention_block_sizes():
        if block_size % merge_unit != 0:
            raise ValueError(
                f"encoder_attention_block_size {block_size} does not divide by "
                f"the merge unit {merge_unit}."
            )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


@MULTIMODAL_REGISTRY.register_processor(
    MageVLMultiModalProcessor,
    info=MageVLProcessingInfo,
    dummy_inputs=MageVLDummyInputsBuilder,
)
class MageVLForConditionalGeneration(nn.Module, SupportsMultiModal):
    """Factory that checks the configs and builds the Mage-VL model.

    The class extends ``nn.Module``, has the methods that vLLM's model
    registry checks, and declares ``SupportsMultiModal``, so vLLM treats the
    architecture as a multimodal text generation model. The Neuron model
    runner builds the model through ``from_configs``.
    """

    # The image processor normalizes the pixels on the host.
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

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kw):
        """Send the forward pass to the built model."""
        return self._model(input_ids, positions, *args, **kw)

    def embed_input_ids(self, input_ids: torch.Tensor, *args, **kwargs):
        raise NotImplementedError(
            "The Neuron model runner calls the model built by from_configs()."
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "The Neuron model runner calls the model built by from_configs()."
        )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        """Return the image placeholder of the chat template.

        Raises:
            ValueError: For a modality other than image.
        """
        if modality.startswith("image"):
            return "<|vision_start|><|image_pad|><|vision_end|>"
        raise ValueError(
            f"Mage-VL on Neuron takes image inputs only, not {modality!r}."
        )

    @classmethod
    def from_configs(
        cls,
        hf_config: Any,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> nn.Module:
        """Check the configs and return the Mage-VL model."""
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
        from vllm.config import get_current_vllm_config_or_none
        from vllm.distributed.parallel_state import get_tp_group

        validate_config(
            hf_config,
            text_neuron_config,
            encoder_neuron_config,
            tp_degree=get_tp_group().world_size,
        )
        check_engine_config(get_current_vllm_config_or_none())
        from .model import MageVLForConditionalGeneration as Model

        return Model.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )
