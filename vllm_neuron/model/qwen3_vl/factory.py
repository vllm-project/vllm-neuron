# SPDX-License-Identifier: Apache-2.0
"""Factory for Qwen3-VL model selection based on platform and configuration."""

import math
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.model_executor.models.qwen3_vl import Qwen3VLDummyInputsBuilder
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalKwargsItem

from vllm_neuron.model.interfaces import (
    SupportsDisaggEncoder,
    SupportsEncoderBudget,
    SupportsEncoderCacheLayout,
    SupportsMaxPixels,
    SupportsSpatialMerge,
    SupportsVideoSharding,
)
from vllm_neuron.model.neuron_config import NeuronConfig, EncoderNeuronConfig
from vllm_neuron.model.qwen3_vl.processing import (
    NeuronQwen3VLMultiModalProcessor,
    NeuronQwen3VLProcessingInfo,
)


# The Neuron processor shards long videos. The general-plugin patch
# (vllm_neuron.vllm.patches.qwen3_vl_processor_patch) installs the same
# processor on the upstream class, which the API server and the engine core use.
@MULTIMODAL_REGISTRY.register_processor(
    NeuronQwen3VLMultiModalProcessor,
    info=NeuronQwen3VLProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen3VLForConditionalGeneration(
    nn.Module,
    SupportsSpatialMerge,
    SupportsMaxPixels,
    SupportsDisaggEncoder,
    SupportsEncoderBudget,
    SupportsEncoderCacheLayout,
    SupportsVideoSharding,
):
    """Factory that validates config and selects the appropriate Qwen3-VL implementation.

    The model runner passes `text_neuron_config` and `encoder_neuron_config`
    for multimodal models.
    """

    def __init__(
        self,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> None:
        super().__init__()
        self._model = self._select_implementation(
            hf_config, text_neuron_config, encoder_neuron_config
        )

    def forward(self, *args, **kwargs):
        return self._model(*args, **kwargs)

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> nn.Module:
        return cls._select_implementation(
            hf_config, text_neuron_config, encoder_neuron_config
        )

    @classmethod
    def _select_implementation(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None,
        encoder_neuron_config: EncoderNeuronConfig | None,
    ) -> nn.Module:
        cls._validate_config(hf_config, text_neuron_config)

        quantization = text_neuron_config.quantization if text_neuron_config else None

        if quantization == "mxfp8":
            from .model_mxfp8 import Qwen3VLForConditionalGeneration as Model
        else:
            from .model_bf16 import Qwen3VLForConditionalGeneration as Model

        return Model.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )

    @classmethod
    def get_vision_token_merge_factor(cls, hf_config: PretrainedConfig) -> int:
        return hf_config.vision_config.spatial_merge_size**2

    @classmethod
    def get_max_encoder_embed_budget(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ) -> int | None:
        # Vision buckets are raw pre-merge tokens. merge_factor raw tokens
        # collapse into one embed token, so the budget is max // merge_factor.
        buckets = encoder_neuron_config.num_encoder_input_buckets
        if not buckets:
            return None
        return max(buckets) // cls.get_vision_token_merge_factor(hf_config)

    @classmethod
    def get_encoder_cache_block_size(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ) -> int:
        # Default 1: any image/frame merged-token count divides it, so cache
        # blocks pack with zero padding. NeuronPlatform.validate_request rejects
        # a request with a frame that a larger value does not divide, and
        # embed_multimodal checks it again before it allocates cache blocks.
        block_size = encoder_neuron_config.encoder_cache_block_size
        if block_size is None:
            return 1
        if block_size < 1:
            raise ValueError(f"encoder_cache_block_size must be >= 1, got {block_size}")
        return block_size

    @classmethod
    def get_encoder_cache_blocks_needed(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig,
        encoder_cache_size: int,
    ) -> int:
        # Each image and frame fills whole blocks, so the token budget and the
        # block budget agree.
        block_size = cls.get_encoder_cache_block_size(hf_config, encoder_neuron_config)
        return math.ceil(encoder_cache_size / block_size)

    @classmethod
    def get_video_shard_bucket(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ) -> int | None:
        # A shard fills the largest vision bucket. Vision buckets are raw
        # pre-merge tokens.
        buckets = encoder_neuron_config.num_encoder_input_buckets
        if not buckets:
            return None
        return max(buckets)

    @classmethod
    def get_max_pixels_token_count(
        cls, hf_config: PretrainedConfig, max_pixels: int
    ) -> int:
        patch_size = hf_config.vision_config.patch_size
        return max_pixels // (patch_size**2)

    @classmethod
    def get_epd_kwargs(cls, item: MultiModalKwargsItem) -> MultiModalKwargsItem:
        # M-RoPE on the LM pool needs this item's grid_thw; send it over HTTP.
        for grid_key in ("image_grid_thw", "video_grid_thw"):
            if grid_key in item:
                return MultiModalKwargsItem({grid_key: item[grid_key]})

    @classmethod
    def get_placeholder_is_embed(
        cls,
        hf_config: PretrainedConfig,
        modality: str,
        placeholder_token_ids: list[int],
    ) -> list[bool] | None:
        # Qwen3-VL video placeholder interleaves timestamp text tokens
        # with video_pad per frame, so only the video_token_id positions carry embeddings
        if modality != "video":
            return None
        video_token_id = hf_config.video_token_id
        return [tok == video_token_id for tok in placeholder_token_ids]

    @classmethod
    def _validate_config(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None,
    ) -> None:
        # Reject an unrecognized quantization string at config-load time. Without
        # this, a typo (e.g. "mxfp-8") silently routes to bf16 and produces a
        # baffling baseline measurement instead of failing loudly. None / "bf16"
        # are the default bf16 path; "mxfp8" selects the CPU-dequant model
        # (model_mxfp8).
        quantization = text_neuron_config.quantization if text_neuron_config else None
        if quantization not in (None, "bf16", "mxfp8"):
            raise ValueError(
                f"Unknown quantization {quantization!r} for Qwen3-VL. "
                "Expected one of: None, 'bf16', 'mxfp8'."
            )
