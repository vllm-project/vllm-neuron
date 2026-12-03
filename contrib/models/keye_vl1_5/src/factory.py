# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for Keye-VL-1.5 (``KeyeVL1_5ForConditionalGeneration``).

The plugin registers this class for the checkpoint architecture. vLLM ships its
own class for the same architecture string, and the registration replaces it in
every process that loads the plugin. This class keeps the multimodal processor
of that upstream class (vLLM's Keye-VL-1.5 processor, which runs the image
processor of the checkpoint and expands each ``<|image_pad|>`` placeholder to
the image tokens), and it declares vLLM's multimodal interface, so that the
front end accepts image inputs.

The Neuron model runner builds the model through ``from_configs``. It passes
``text_neuron_config`` for the text decoder and ``encoder_neuron_config`` for
the vision encoder.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
import torch.nn as nn
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.keye_vl1_5 import (
    KeyeVL1_5DummyInputsBuilder,
    KeyeVL1_5MultiModalProcessor,
    KeyeVL1_5ProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

#: The ``encoder_neuron_config`` of the tested setup, for the error messages.
EXAMPLE_ENCODER_CONFIG = (
    '{"tp_size": 8, "num_encoder_input_buckets": [1024], '
    '"encoder_attention_block_size": 1024}'
)


def _get(config: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from an HF config object or a dict."""
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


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
            f"Keye-VL-1.5 on Neuron keeps the KV cache in bfloat16. The engine "
            f"has kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype unset."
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
        video_limit = multimodal_config.get_limit_per_prompt("video")
        if video_limit:
            raise ValueError(
                "Keye-VL-1.5 on Neuron takes image inputs only. Set "
                '--limit-mm-per-prompt \'{"image": 1, "video": 0}\'.'
            )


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
        encoder_neuron_config: The EncoderNeuronConfig of the vision encoder.
        tp_degree: The text TP degree, to check the head and vocab split.

    Raises:
        ValueError: For an unsupported quantization, a quantized checkpoint, a
            checkpoint dtype other than BF16, a sliding window, an attention
            bias, a hidden activation or a RoPE type other than those of the
            checkpoint, a vision tower without the learned position
            embedding, a TP degree that does not divide the heads, the
            intermediate size or the vocabulary, or a missing or EPD-split
            encoder config.
    """
    from .config import KeyeVL1_5Config

    quantization = text_neuron_config.quantization if text_neuron_config else None
    if quantization not in (None, "bf16"):
        raise ValueError(
            f"Quantization {quantization!r} is not supported for Keye-VL-1.5. "
            "Use None or 'bf16'."
        )
    if _get(hf_config, "quantization_config"):
        raise ValueError(
            "Keye-VL-1.5 on Neuron does not support quantized checkpoints. The "
            "config has a quantization_config. Use the BF16 checkpoint."
        )

    config = KeyeVL1_5Config.from_configs(hf_config)
    text, vision = config.text_config, config.vision_config
    if text.torch_dtype != torch.bfloat16:
        raise ValueError(
            f"The checkpoint dtype is {text.torch_dtype}. Keye-VL-1.5 on Neuron "
            "serves the BF16 checkpoint."
        )
    if text.use_sliding_window:
        raise ValueError(
            "Keye-VL-1.5 on Neuron has no sliding-window attention. The config "
            "sets use_sliding_window. Use a checkpoint with full attention."
        )
    if text.attention_bias:
        raise ValueError(
            "The config sets attention_bias. Keye-VL-1.5 on Neuron implements "
            "the text attention without a bias."
        )
    if text.hidden_act != "silu":
        raise ValueError(
            f"The text hidden_act {text.hidden_act!r} is not supported. "
            "Keye-VL-1.5 on Neuron implements 'silu'."
        )
    if sum(text.mrope_section) * 2 != text.head_dim:
        raise ValueError(
            f"mrope_section {text.mrope_section} does not cover head_dim "
            f"{text.head_dim}: 2 * sum(mrope_section) must equal head_dim."
        )
    if vision.hidden_act != "gelu_pytorch_tanh":
        raise ValueError(
            f"The vision hidden_act {vision.hidden_act!r} is not supported. "
            "Keye-VL-1.5 on Neuron implements 'gelu_pytorch_tanh'."
        )
    if not config.has_learnable_position_embedding:
        raise ValueError(
            "The vision_config sets has_learnable_position_embedding to false. "
            "Keye-VL-1.5 on Neuron implements the learned, interpolated "
            "position embedding."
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
            "Keye-VL-1.5 needs encoder_neuron_config in additional_config, for "
            f"example {EXAMPLE_ENCODER_CONFIG}."
        )
    if encoder_neuron_config.mm_encoder_only or (
        encoder_neuron_config.mm_language_model_only
    ):
        raise ValueError(
            "Keye-VL-1.5 runs the vision encoder and the text decoder in one "
            "engine. Remove mm_encoder_only and mm_language_model_only."
        )
    merge_unit = vision.spatial_merge_size**2
    for block_size in encoder_neuron_config.get_attention_block_sizes():
        if block_size % merge_unit != 0:
            raise ValueError(
                f"encoder_attention_block_size {block_size} does not divide by "
                f"the merge unit {merge_unit}."
            )


@MULTIMODAL_REGISTRY.register_processor(
    KeyeVL1_5MultiModalProcessor,
    info=KeyeVL1_5ProcessingInfo,
    dummy_inputs=KeyeVL1_5DummyInputsBuilder,
)
class KeyeVL1_5ForConditionalGeneration(nn.Module, SupportsMultiModal):
    """Factory that checks the configs and builds the Keye-VL-1.5 model.

    The class extends ``nn.Module``, has the methods that vLLM's model
    registry checks, and declares ``SupportsMultiModal``, so vLLM treats the
    architecture as a multimodal text generation model. The Neuron model
    runner builds the model through ``from_configs``.
    """

    # The same value as vLLM's own class for this architecture.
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
            f"Keye-VL-1.5 on Neuron takes image inputs only, not {modality!r}."
        )

    @classmethod
    def from_configs(
        cls,
        hf_config: Any,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> nn.Module:
        """Check the configs and return the Keye-VL-1.5 model."""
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
        from .model import KeyeVL1_5ForConditionalGeneration as Model

        return Model.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )
