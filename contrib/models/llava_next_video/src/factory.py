# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Factory for LLaVA-NeXT-Video (``LlavaNextVideoForConditionalGeneration``).

The plugin registers this class for the checkpoint architecture. vLLM ships its
own class for the same architecture string, and the registration replaces it
in every process that loads the plugin. This class keeps the multimodal
processor of the upstream class (vLLM's LLaVA-NeXT-Video processor, which runs
the video processor of the checkpoint and expands each ``<video>`` token to
144 video tokens per frame), and it declares vLLM's multimodal interface, so
that the front end accepts video inputs.

The Neuron model runner builds the model through ``from_configs``. It passes
``text_neuron_config`` for the text decoder and ``encoder_neuron_config`` for
the vision encoder.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.llava_next_video import (
    LlavaNextVideoDummyInputsBuilder,
    LlavaNextVideoMultiModalProcessor,
    LlavaNextVideoProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

#: The ``encoder_neuron_config`` of the tested setup (TP 16), for the messages.
EXAMPLE_ENCODER_CONFIG = (
    '{"num_encoder_input_buckets": [2304], "encoder_attention_block_size": 576, '
    '"tp_size": 16}'
)


def _get(config: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from an HF config object or a dict."""
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def _checkpoint_dtype(hf_config: Any) -> torch.dtype | None:
    """Return the top-level dtype of the HF config, or None if it has none."""
    value = _get(hf_config, "torch_dtype") or _get(hf_config, "dtype")
    if isinstance(value, str):
        return getattr(torch, value, None)
    return value


def check_prefill_chunking(
    max_num_batched_tokens: int, max_model_len: int, segmented_prefill: bool
) -> None:
    """Reject a prefill that would not fit in one step.

    The text attention of this folder runs the full causal attention over the
    tokens of one prefill step. It does not implement segmented prefill, and a
    later prefill chunk would not attend to the earlier chunks of its prompt.

    Raises:
        ValueError: If segmented prefill is on, or ``max_num_batched_tokens`` is
            smaller than ``max_model_len``.

    Example:
        >>> check_prefill_chunking(4096, 4096, False)
    """
    if segmented_prefill or max_num_batched_tokens < max_model_len:
        raise ValueError(
            f"LLaVA-NeXT-Video on Neuron prefills a prompt in one step. The "
            f"engine has max_num_batched_tokens={max_num_batched_tokens} and "
            f"max_model_len={max_model_len}"
            + (" with segmented prefill on" if segmented_prefill else "")
            + ". Set --max-num-batched-tokens to --max-model-len or larger, and "
            "leave kv_segment_size_buckets unset."
        )


def check_engine_config(vllm_config: Any) -> None:
    """Check the engine settings that the model code depends on.

    ``vllm_config`` is the engine config, or None outside an engine (a unit
    test that builds the model directly). A CPU test worker has a default
    config without a model config, so the prefill check is skipped there.

    Raises:
        ValueError: The KV cache dtype is not BF16, a prompt would prefill in
            more than one step, or speculative decoding is set.
    """
    if vllm_config is None:
        return
    cache_config = getattr(vllm_config, "cache_config", None)
    cache_dtype = getattr(cache_config, "cache_dtype", None) or "auto"
    if cache_dtype not in ("auto", "bfloat16"):
        raise ValueError(
            f"LLaVA-NeXT-Video on Neuron keeps the KV cache in bfloat16. The "
            f"engine has kv_cache_dtype={cache_dtype!r}. Leave --kv-cache-dtype "
            "unset."
        )
    if getattr(vllm_config, "speculative_config", None) is not None:
        raise ValueError(
            "Speculative decoding is not supported for LLaVA-NeXT-Video on Neuron. "
            "Remove the speculative config."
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


def validate_config(
    hf_config: Any,
    text_neuron_config: NeuronConfig | None,
    encoder_neuron_config: EncoderNeuronConfig | None,
    tp_degree: int | None = None,
) -> None:
    """Reject the settings that this model does not implement.

    The text and vision config checks (activation, bias, RoPE type, feature
    path) run in ``config.py``.

    Args:
        hf_config: The HF config or the ``config.json`` dict.
        text_neuron_config: The NeuronConfig of the text decoder.
        encoder_neuron_config: The EncoderNeuronConfig of the vision encoder.
        tp_degree: The text TP degree, to check the head and vocab split.

    Raises:
        ValueError: For a quantization other than BF16, a quantized
            checkpoint, a checkpoint dtype other than BF16, a TP degree that
            does not split the heads, the intermediate size or the vocabulary,
            or a missing, data-parallel or EPD-split encoder config.
    """
    from .config import LlavaNextVideoConfig

    quantization = text_neuron_config.quantization if text_neuron_config else None
    if quantization not in (None, "bf16"):
        raise ValueError(
            f"Quantization {quantization!r} is not supported for LLaVA-NeXT-Video. "
            "Use None or 'bf16'."
        )
    if _get(hf_config, "quantization_config") is not None:
        raise ValueError(
            "The checkpoint has a quantization_config. LLaVA-NeXT-Video on Neuron "
            "serves the BF16 checkpoint only."
        )
    dtype = _checkpoint_dtype(hf_config)
    if dtype is not None and dtype != torch.bfloat16:
        raise ValueError(
            f"The checkpoint dtype is {dtype}. LLaVA-NeXT-Video on Neuron serves "
            "the BF16 checkpoint."
        )

    config = LlavaNextVideoConfig.from_configs(hf_config)
    text, vision = config.text_config, config.vision_config
    if config.tie_word_embeddings:
        raise ValueError(
            "The config sets tie_word_embeddings. The tested checkpoint has a "
            "separate LM head, and the tied head is untested."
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

    if (
        encoder_neuron_config is None
        or not encoder_neuron_config.num_encoder_input_buckets
    ):
        raise ValueError(
            "LLaVA-NeXT-Video needs encoder_neuron_config with "
            "num_encoder_input_buckets in additional_config, for example "
            f"{EXAMPLE_ENCODER_CONFIG}."
        )
    if (
        encoder_neuron_config.mm_encoder_only
        or encoder_neuron_config.mm_language_model_only
    ):
        raise ValueError(
            "LLaVA-NeXT-Video runs the vision encoder and the text decoder in one "
            "engine. Remove --mm-encoder-only and mm_language_model_only."
        )
    if encoder_neuron_config.encoder_graph_shapes is not None:
        raise ValueError(
            "encoder_graph_shapes is not supported for LLaVA-NeXT-Video. Set "
            f"num_encoder_input_buckets, for example {EXAMPLE_ENCODER_CONFIG}."
        )
    if encoder_neuron_config.encoder_attention_block_size != vision.num_patches:
        raise ValueError(
            f"encoder_attention_block_size "
            f"{encoder_neuron_config.encoder_attention_block_size} is not the patch "
            f"count of one frame ({vision.num_patches}). Set it to "
            f"{vision.num_patches}."
        )
    for bucket in encoder_neuron_config.num_encoder_input_buckets:
        if bucket % vision.num_patches != 0:
            raise ValueError(
                f"The encoder bucket {bucket} is not a multiple of the "
                f"{vision.num_patches} patches of one frame."
            )
    if encoder_neuron_config.dp_size != 1:
        raise ValueError(
            f"Encoder data parallelism (dp_size={encoder_neuron_config.dp_size}) is "
            "not supported for LLaVA-NeXT-Video. Set tp_size in "
            "encoder_neuron_config to the text TP degree."
        )


@MULTIMODAL_REGISTRY.register_processor(
    LlavaNextVideoMultiModalProcessor,
    info=LlavaNextVideoProcessingInfo,
    dummy_inputs=LlavaNextVideoDummyInputsBuilder,
)
class LlavaNextVideoForConditionalGeneration(nn.Module, SupportsMultiModal):
    """Factory that checks the configs and builds the LLaVA-NeXT-Video model.

    The class extends ``nn.Module``, has the methods that vLLM's model registry
    checks, and declares ``SupportsMultiModal``, so vLLM treats the
    architecture as a multimodal text generation model. The Neuron model
    runner builds the model through ``from_configs``.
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
        """Return the video placeholder of the chat template, as vLLM's class does.

        Raises:
            ValueError: For a modality other than video.
        """
        if modality.startswith("video"):
            return "<video>"
        raise ValueError(
            f"LLaVA-NeXT-Video on Neuron takes video inputs only, not {modality!r}."
        )

    @classmethod
    def from_configs(
        cls,
        hf_config: Any,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> nn.Module:
        """Check the configs and return the LLaVA-NeXT-Video model."""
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
        from .model import LlavaNextVideoForConditionalGeneration as Model

        return Model.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )
