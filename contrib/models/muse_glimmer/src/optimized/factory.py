# SPDX-License-Identifier: Apache-2.0
"""Factory for MuseGlimmer.

The same class is registered in two places:

* the plugin worker registry (``vllm_neuron.model.registry``), where the model
  runner calls ``from_configs`` to build the Neuron implementation;
* the vLLM front-end registry (``NeuronPlatform.pre_register_and_update``),
  where ``ModelConfig`` only inspects the class. For that it must look like a
  vLLM model (``__init__(*, vllm_config, prefix)``, ``forward(input_ids,
  positions)``, ``embed_input_ids``, ``compute_logits``) and carry the
  multimodal processor. Without this, vLLM 0.24 resolves the architecture to
  ``TransformersMultiModalForCausalLM`` and the plugin model is never used.
"""

from __future__ import annotations

import math
import os
from typing import ClassVar, Literal

import torch
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_neuron.model.interfaces import (
    SupportsEncoderBudget,
    SupportsEncoderCacheLayout,
    SupportsMaxPixels,
    SupportsSpatialMerge,
)
from vllm_neuron.model.neuron_config import NeuronConfig, EncoderNeuronConfig

from .processing import (
    IMAGE_TOKEN,
    VIDEO_TOKEN,
    MuseGlimmerDummyInputsBuilder,
    MuseGlimmerMultiModalProcessor,
    MuseGlimmerProcessingInfo,
)

ARCHITECTURE = "MuseGlimmerForConditionalGeneration"

# Merged tokens per on-device encoder-cache block (0 / unset: one attention block).
ENC_CACHE_BLOCK_ENV = "MUSE_GLIMMER_ENC_CACHE_BLOCK"
# 128 merged tokens: a 768-token image takes 6 blocks, a 224x224 image 1 (vs one 1024-token block each).
# The scheduler admits by tokens (encoder_cache_size, 8192 by default), and each item rounds up to whole
# blocks, so the worst case (many items of just over one block) needs about 2x the token budget in blocks.
# Set encoder_cache_num_blocks >= 2 * encoder_cache_size / DEFAULT_ENC_CACHE_BLOCK + 1 (129 by default);
# the runner's own minimum (one budget's worth) is too small at this granularity.
DEFAULT_ENC_CACHE_BLOCK = 128


def resolve_encoder_cache_block_size(attn_block: int, merge_factor: int) -> int:
    """Merged tokens per encoder-cache block.

    ``ENC_CACHE_BLOCK_ENV`` if set (``0`` = one attention block), else ``DEFAULT_ENC_CACHE_BLOCK``
    when it divides the merged attention block, else one attention block. Small blocks make the
    device cache match the scheduler's token-based admission: with one block per attention block,
    concurrent small images exhaust the cache (``Encoder cache full``) long before the token budget.
    """
    if attn_block % merge_factor:
        raise ValueError(
            f"encoder_attention_block_size ({attn_block}) must be divisible by {merge_factor}"
        )
    full = attn_block // merge_factor
    v = os.environ.get(ENC_CACHE_BLOCK_ENV, "").strip()
    if v:
        b = int(v)
    else:
        b = DEFAULT_ENC_CACHE_BLOCK if full % DEFAULT_ENC_CACHE_BLOCK == 0 else 0
    if not b or b == full:
        return full
    if b < 0 or full % b:
        raise ValueError(
            f"{ENC_CACHE_BLOCK_ENV}={b} must divide the merged attention block ({full})"
        )
    return b


def encoder_cache_block_size(encoder_neuron_config, merge_factor: int) -> int:
    """Merged tokens per encoder-cache block for this model.

    An explicit ``encoder_cache_block_size`` in the encoder config wins; otherwise
    ``resolve_encoder_cache_block_size`` (env override, then the 128-token default).
    """
    attn = encoder_neuron_config.encoder_attention_block_size
    explicit = getattr(encoder_neuron_config, "encoder_cache_block_size", None)
    if explicit:
        if attn % merge_factor or (attn // merge_factor) % explicit:
            raise ValueError(
                f"encoder_cache_block_size={explicit} must divide the merged attention "
                f"block ({attn} // {merge_factor})"
            )
        return explicit
    return resolve_encoder_cache_block_size(attn, merge_factor)


@MULTIMODAL_REGISTRY.register_processor(
    MuseGlimmerMultiModalProcessor,
    info=MuseGlimmerProcessingInfo,
    dummy_inputs=MuseGlimmerDummyInputsBuilder,
)
class MuseGlimmerForConditionalGeneration(
    nn.Module,
    SupportsSpatialMerge,
    SupportsMaxPixels,
    SupportsEncoderBudget,
    SupportsEncoderCacheLayout,
):
    """Validates the config and builds the MuseGlimmer Neuron implementation."""

    # vLLM front-end interface tags (inspected, never instantiated there).
    supports_multimodal: ClassVar[Literal[True]] = True
    supports_multimodal_raw_input_only: ClassVar[bool] = False
    supports_encoder_tp_data: ClassVar[bool] = False
    requires_raw_input_tokens: ClassVar[bool] = False
    is_text_generation_model: ClassVar[bool] = True
    # Several whole prompts per prefill step. The model reads the per-token segment
    # bounds when the runner sends them; a vllm-neuron without packed prefill never
    # sends them, and every prefill step holds one prompt.
    supports_packed_prefill: ClassVar[bool] = True

    def __init__(self, *, vllm_config=None, prefix: str = "", **kwargs) -> None:
        raise RuntimeError(
            "MuseGlimmerForConditionalGeneration is a factory; the Neuron model "
            "runner builds it with from_configs()."
        )

    # -- VllmModel protocol stubs (front-end inspection only) -------------
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, **kwargs):
        raise RuntimeError("factory stub")

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("factory stub")

    def compute_logits(self, hidden_states: torch.Tensor):
        raise RuntimeError("factory stub")

    def embed_multimodal(self, **kwargs):
        raise RuntimeError("factory stub")

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return IMAGE_TOKEN
        if modality.startswith("video"):
            return VIDEO_TOKEN
        raise ValueError(f"Unsupported modality {modality!r}")

    # -- plugin entry point -----------------------------------------------
    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> nn.Module:
        cls._validate_config(hf_config, text_neuron_config)
        from . import kv_fp8
        from .model_bf16 import MuseGlimmerForConditionalGeneration as Model

        # MUSE_GLIMMER_KV_PACKED=1 asks the runner for the packed FP8 K cache layout. The
        # runner reads neuron_config.fp8_packed_kv when it allocates the KV cache, after
        # the model is built; the layout only applies with --kv-cache-dtype fp8.
        if kv_fp8.packed_requested() and text_neuron_config is not None:
            text_neuron_config.fp8_packed_kv = True

        return Model.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )

    @classmethod
    def supports_fp8_kv_chunked_prefill(cls, hf_config: PretrainedConfig) -> bool:
        """Chunked prefill reads the unpacked FP8 KV cache in the model (``MUSE_GLIMMER_KV_FP8_CHUNKED``).

        A vllm-neuron runner that does not ask the model this question forces full
        prefill for an unpacked FP8 cache, so ``max_num_batched_tokens`` must then be
        at least ``max_model_len``. With the packed FP8 K layout
        (``MUSE_GLIMMER_KV_PACKED=1``) the runner's own segmented prefill is used.
        """
        from .kv_fp8 import fp8_chunked_enabled

        return fp8_chunked_enabled()

    @classmethod
    def get_vision_token_merge_factor(cls, hf_config: PretrainedConfig) -> int:
        return hf_config.vision_config.merge_size**2

    # -- encoder budget (vllm-neuron 0.29 contract) ------------------------
    # Buckets are raw pre-merge patches; merge_size**2 patches -> one embed.
    @classmethod
    def get_max_encoder_embed_budget(
        cls, hf_config, encoder_neuron_config
    ) -> int | None:
        buckets = encoder_neuron_config.num_encoder_input_buckets
        if not buckets:
            return None
        return max(buckets) // cls.get_vision_token_merge_factor(hf_config)

    @classmethod
    def get_max_encoder_blocks_per_request(
        cls, hf_config, encoder_neuron_config
    ) -> int:
        buckets = encoder_neuron_config.num_encoder_input_buckets
        if not buckets:
            return 0
        mu = cls.get_vision_token_merge_factor(hf_config)
        attn = encoder_neuron_config.encoder_attention_block_size
        cache_block_size = cls.get_encoder_cache_block_size(
            hf_config, encoder_neuron_config
        )
        # Each encoder-graph block (attn raw rows) splits into attn / mu / cache_block_size
        # cache blocks; a request uses at most ceil(max bucket / attn) graph blocks.
        return math.ceil(max(buckets) / attn) * math.ceil(
            (attn // mu) / cache_block_size
        )

    # -- encoder-cache layout (vllm_neuron SupportsEncoderCacheLayout) -------
    # The cache stores merged tokens in blocks of ENC_CACHE_BLOCK_ENV rows (default 128,
    # see DEFAULT_ENC_CACHE_BLOCK). A smaller block lets one item take
    # ceil(tokens / block) blocks instead of one whole attention block, so the device cache
    # matches the scheduler's token-based admission. The VE graph splits each of its
    # blocks into cache blocks at the write; the prefill gather reads per cache block.
    @classmethod
    def get_encoder_cache_block_size(cls, hf_config, encoder_neuron_config) -> int:
        return encoder_cache_block_size(
            encoder_neuron_config, cls.get_vision_token_merge_factor(hf_config)
        )

    @classmethod
    def get_encoder_cache_blocks_needed(
        cls, hf_config, encoder_neuron_config, encoder_cache_size: int
    ) -> int:
        # Each item pads its last block. In the worst case (many items just over one
        # block) that needs about twice the token budget in blocks.
        block = cls.get_encoder_cache_block_size(hf_config, encoder_neuron_config)
        full = (
            encoder_neuron_config.encoder_attention_block_size
            // cls.get_vision_token_merge_factor(hf_config)
        )
        per_budget = math.ceil(encoder_cache_size / block)
        return per_budget if block == full else 2 * per_budget

    @classmethod
    def get_max_pixels_token_count(
        cls, hf_config: PretrainedConfig, max_pixels: int
    ) -> int:
        patch = hf_config.vision_config.patch_size
        return max_pixels // (patch**2)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, text_neuron_config: NeuronConfig | None
    ) -> None:
        archs = list(getattr(hf_config, "architectures", None) or [])
        if archs and archs[0] != ARCHITECTURE:
            raise ValueError(f"Expected architecture {ARCHITECTURE}, got {archs}")
        quantization = text_neuron_config.quantization if text_neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Unknown quantization {quantization!r} for MuseGlimmer. "
                "Expected None or 'bf16'."
            )
