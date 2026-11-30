# SPDX-License-Identifier: Apache-2.0
"""Factory for Qwen3-ASR model selection.

Qwen3-ASR has a single BF16 implementation today. The factory always routes to
``vllm_neuron.model.qwen3_asr.model_bf16.Qwen3ASRForConditionalGeneration``.

The model runner passes ``text_neuron_config`` and ``encoder_neuron_config`` for a
multimodal model. Qwen3-ASR uses ``encoder_neuron_config`` for its audio encoder.

The factory is a plain ``nn.Module``. The audio encoder uses merge factor 1, and
the text decoder uses standard 1D RoPE.
"""

import math

import torch.nn as nn
from transformers import PretrainedConfig
from vllm.model_executor.models.qwen3_asr import (
    Qwen3ASRDummyInputsBuilder,
    Qwen3ASRMultiModalProcessor,
    Qwen3ASRProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_neuron.model.interfaces import (
    SupportsEncoderBudget,
    SupportsEncoderCacheLayout,
)
from vllm_neuron.model.neuron_config import NeuronConfig, EncoderNeuronConfig


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3ASRMultiModalProcessor,
    info=Qwen3ASRProcessingInfo,
    dummy_inputs=Qwen3ASRDummyInputsBuilder,
)
class Qwen3ASRForConditionalGeneration(
    nn.Module, SupportsEncoderBudget, SupportsEncoderCacheLayout
):
    """Factory that validates the config and selects the Qwen3-ASR implementation."""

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
        cls._validate_config(text_neuron_config)

        from .model_bf16 import Qwen3ASRForConditionalGeneration as Model

        return Model.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )

    @classmethod
    def get_max_encoder_embed_budget(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ) -> int | None:
        # Audio buckets are block counts. A block holds slots_per_block chunk
        # slots of num_tokens_per_chunk real post-CNN tokens each (merge factor is 1),
        # so budget = max_blocks * slots_per_block * num_tokens_per_chunk. This is the
        # exact per-block capacity. A single request can pack this many real
        # tokens, so the scheduler cap must not fall below it.
        from vllm_neuron.model.qwen3_asr.utils.audio_preprocessing import (
            get_max_real_tokens_per_block,
        )

        buckets = encoder_neuron_config.num_encoder_input_buckets
        if not buckets:
            return None
        tokens_per_block = get_max_real_tokens_per_block(
            hf_config, encoder_neuron_config.encoder_attention_block_size
        )
        return max(buckets) * tokens_per_block

    @classmethod
    def get_encoder_cache_block_size(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ) -> int:
        # Default 1: any clip token count divides it, so cache blocks pack with
        # zero padding. The encoder writes each chunk slot to its own cache
        # block run, so a larger value must divide the chunk length (13 for
        # n_window=50) and a chunk never shares a block with another chunk.
        # NeuronPlatform.validate_request rejects a request with a clip that a
        # larger value does not divide, and embed_multimodal checks it again
        # before it allocates cache blocks.
        from vllm_neuron.model.qwen3_asr.utils.audio_preprocessing import (
            per_chunk_post_cnn_len,
        )

        audio = getattr(
            getattr(hf_config, "thinker_config", None), "audio_config", None
        )
        if audio is None:
            raise ValueError(
                "hf_config.thinker_config.audio_config is missing. Set it, because "
                "the audio encoder-cache block size needs it."
            )
        num_tokens_per_chunk = per_chunk_post_cnn_len(audio.n_window)
        block_size = encoder_neuron_config.encoder_cache_block_size
        if block_size is None:
            return 1
        if block_size < 1 or num_tokens_per_chunk % block_size != 0:
            raise ValueError(
                f"encoder_cache_block_size={block_size} must divide the audio "
                f"chunk length num_tokens_per_chunk={num_tokens_per_chunk} "
                f"(n_window={audio.n_window}). Use {num_tokens_per_chunk} or 1."
            )
        return block_size

    @classmethod
    def get_encoder_cache_blocks_needed(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig,
        encoder_cache_size: int,
    ) -> int:
        # Each clip fills whole blocks, so the token budget and the block
        # budget agree.
        block_size = cls.get_encoder_cache_block_size(hf_config, encoder_neuron_config)
        return math.ceil(encoder_cache_size / block_size)

    @classmethod
    def _validate_config(cls, text_neuron_config: NeuronConfig | None) -> None:
        # Reject an unknown quantization string at config-load time. Without this
        # check a typo routes to BF16 and produces a wrong baseline instead of a
        # loud failure. None and "bf16" both select the BF16 path.
        quantization = text_neuron_config.quantization if text_neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"Unknown quantization {quantization!r} for Qwen3-ASR. "
                "Expected one of: None, 'bf16'."
            )
