# SPDX-License-Identifier: Apache-2.0
"""Factory for Ministral 3 (``Mistral3ForConditionalGeneration`` / ``Ministral3ForCausalLM``).

Like ``vllm_neuron/model/llama3/factory.py`` this class plays two roles:

* In the Neuron worker, the model runner calls :meth:`from_configs` to build the Neuron implementation
  (:class:`ministral3_neuron.model.Ministral3TextModel`, or the multimodal subclass when images are enabled).
* The platform and runner size the on-device encoder cache through classmethods on the registered class
  (``SupportsSpatialMerge``, ``SupportsEncoderBudget``), so they are defined here.

The registration is done in ``ministral3_neuron.plugin`` through ``vllm_neuron.model.registry.get_models``, which
the worker reads when it registers the Neuron models with vLLM. The vLLM front end keeps vLLM's own
``Mistral3ForConditionalGeneration`` class for config validation and the multimodal processor.
"""

from __future__ import annotations

import logging
import math
from typing import ClassVar

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.interfaces import (
    SupportsEncoderBudget,
    SupportsEncoderCacheLayout,
    SupportsSpatialMerge,
)
from vllm_neuron.model.neuron_config import NeuronConfig

logger = logging.getLogger(__name__)


def _current_vllm_config():
    try:
        from vllm.config import get_current_vllm_config

        return get_current_vllm_config()
    except Exception:  # noqa: BLE001 - no vLLM context (unit tests)
        return None


def images_enabled() -> bool:
    """Images are on unless ``--language-model-only`` / ``limit_mm_per_prompt`` image=0."""
    vllm_config = _current_vllm_config()
    mm_config = getattr(getattr(vllm_config, "model_config", None), "multimodal_config", None)
    if mm_config is None:
        return False
    if getattr(mm_config, "language_model_only", False):
        return False
    return mm_config.get_limit_per_prompt("image") != 0


class Ministral3ForCausalLM(
    nn.Module, SupportsSpatialMerge, SupportsEncoderBudget, SupportsEncoderCacheLayout
):
    """Validates the Ministral 3 config and builds the text decoder (or text + Pixtral)."""

    supports_multimodal = True
    # vLLM front-end interface tag (the class is inspected there, never instantiated).
    is_text_generation_model: ClassVar[bool] = True

    def __init__(self, *args, **kwargs) -> None:
        raise RuntimeError(
            "Ministral3ForCausalLM (contrib) is a factory; the Neuron model runner builds the model with "
            "Ministral3ForCausalLM.from_configs()."
        )

    # ── vLLM model protocol stubs ──
    # Only for vLLM's class inspection (``--runner generate``); never called. The runner uses the model that
    # from_configs() returns.

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, **kwargs):
        raise RuntimeError("factory stub: use the model built by from_configs()")

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("factory stub: use the model built by from_configs()")

    def compute_logits(self, hidden_states: torch.Tensor):
        raise RuntimeError("factory stub: use the model built by from_configs()")

    # ── Encoder sizing (the registry class is queried by the platform and runner) ──
    # Pixtral images have any rows x cols patch grid, so the merged-token count of an image has no common divisor.
    # The cache block size defaults to 1 (every image fills whole blocks with no padding), as for Qwen3-VL.

    @classmethod
    def get_vision_token_merge_factor(cls, hf_config: PretrainedConfig) -> int:
        return hf_config.spatial_merge_size**2

    @classmethod
    def get_max_encoder_embed_budget(cls, hf_config, encoder_neuron_config) -> int | None:
        # Buckets count raw (pre-merge) patches; merge_factor patches become one embed token.
        buckets = encoder_neuron_config.num_encoder_input_buckets
        if not buckets:
            return None
        return max(buckets) // cls.get_vision_token_merge_factor(hf_config)

    @classmethod
    def get_encoder_cache_block_size(cls, hf_config, encoder_neuron_config) -> int:
        block_size = encoder_neuron_config.encoder_cache_block_size
        if block_size is None:
            return 1
        if block_size < 1:
            raise ValueError(f"encoder_cache_block_size must be >= 1, got {block_size}")
        return block_size

    @classmethod
    def get_encoder_cache_blocks_needed(cls, hf_config, encoder_neuron_config, encoder_cache_size: int) -> int:
        return math.ceil(encoder_cache_size / cls.get_encoder_cache_block_size(hf_config, encoder_neuron_config))

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int):
        if modality.startswith("image"):
            return None
        raise ValueError("Only image modality is supported")

    # ── Construction ──

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig = None,
        neuron_config: NeuronConfig | None = None,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: object | None = None,
        **kwargs,
    ) -> nn.Module:
        """The runner passes text_neuron_config / encoder_neuron_config for a multimodal architecture. With an
        encoder config and images enabled build the model with the Pixtral tower; otherwise the text decoder."""
        nc = neuron_config if neuron_config is not None else text_neuron_config
        cls._validate_config(hf_config, nc)
        if encoder_neuron_config is not None and images_enabled():
            from .multimodal import Ministral3ForConditionalGeneration

            return Ministral3ForConditionalGeneration.from_configs(hf_config, nc, encoder_neuron_config)
        from .model import Ministral3TextModel

        return Ministral3TextModel.from_configs(hf_config, nc)

    @classmethod
    def _validate_config(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None) -> None:
        from vllm_neuron.model.llama3.factory import LlamaForCausalLM

        from .config import llama4_scaling, text_config_dict

        text = text_config_dict(hf_config)
        # Quantization config and LoRA rules of the Llama factory.
        LlamaForCausalLM._validate_config(_TextOnly(text), neuron_config)
        vllm_config = _current_vllm_config()
        model_config = getattr(vllm_config, "model_config", None)
        max_model_len = getattr(model_config, "max_model_len", None)
        beta, orig = llama4_scaling(text)
        if beta and orig and max_model_len and max_model_len > orig:
            logger.info(
                "ministral3: max_model_len=%d > %d, Llama 4 query scaling on (fused decode kernel with q_scale).",
                max_model_len,
                orig,
            )
        _check_chunked_prefill(vllm_config, neuron_config)


class _TextOnly:
    """Minimal hf-config stand-in that exposes the text decoder's ``quantization_config``."""

    def __init__(self, text: dict):
        self.quantization_config = text.get("quantization_config")

    def to_dict(self):
        return {"quantization_config": self.quantization_config}


def _check_chunked_prefill(vllm_config, neuron_config) -> None:
    """Refuse a chunked prefill without segmented prefill.

    With segmented prefill off (for example an unpacked FP8 KV cache, or ``--max-num-batched-tokens`` not one of
    512 ... 8192) and ``max_num_batched_tokens < max_model_len``, vLLM still splits a long prompt into chunks, and
    each chunk's full-prefill attention reads only its own K/V, so the earlier chunks are ignored. The plugin does
    not reject this combination, so the model does.
    """
    if vllm_config is None or neuron_config is None:
        return
    sched = getattr(vllm_config, "scheduler_config", None)
    model_config = getattr(vllm_config, "model_config", None)
    if sched is None or model_config is None:
        return
    if getattr(neuron_config, "kv_segment_size_buckets", None) is not None:
        return
    mnbt = getattr(sched, "max_num_batched_tokens", None)
    mml = getattr(model_config, "max_model_len", None)
    if mnbt and mml and mnbt < mml and getattr(sched, "enable_chunked_prefill", True):
        raise ValueError(
            f"Ministral 3: segmented prefill is off (KV cache dtype {vllm_config.cache_config.cache_dtype}) and "
            f"max_num_batched_tokens={mnbt} < max_model_len={mml}. A chunked prompt would ignore its earlier chunks. "
            "Set --max-num-batched-tokens >= --max-model-len, or use a KV layout with segmented prefill "
            '(BF16 KV, or FP8 KV with "fp8_packed_kv": true).'
        )
