# SPDX-License-Identifier: Apache-2.0
"""vLLM multimodal processor for Inkling 2 images (vLLM 0.32 has no Inkling 2 class to take one from).

No Hugging Face processor runs: the image preprocessing is ``vision_preprocessing`` (Hugging Face's
``Inkling2ImageProcessor``, vendored), and prompts arrive as token ids, so no tokenizer is needed.

Prompt format, as Hugging Face's chat template writes it: ``<|content_image|>`` (200005) followed by ONE image token
``<|unused_200054|>`` (``image_token_id``) per image. The processor replaces the i-th image token by ``rows_i x
cols_i`` copies (``Inkling2Processor.replace_image_token``); only those copies receive image features, the marker
keeps its text embedding.

Fields of one image:

* ``pixel_values``: float32 ``[rows * cols, 40, 40, 3]``, normalized on the host exactly as Hugging Face does,
  ``(x / 255 - 0.5) / 0.5``, padding pixels at ``-1`` before normalization;
* ``image_grid``: int64 ``[rows, cols]`` in language-model tokens. Not named ``image_grid_thw``: vLLM-Neuron's request
  validation reads a field of that name as a grid of raw patches and divides it by the merge factor (4), which would
  count a quarter of this model's tokens. Without it the validation counts the image's embedding positions.
"""

from __future__ import annotations

import io
import math
from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import Any

import torch
from PIL import Image
from transformers.feature_extraction_utils import BatchFeature
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import ImageProcessorItems, MultiModalDataItems, MultiModalDataParser
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    ProcessorInputs,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)

from . import vision_preprocessing as VP

# the largest side the model card recommends (4096 px): 103 x 103 tokens
MAX_IMAGE_SIDE_TOKENS = math.ceil(4096 / VP.CELL)


def image_token_id(hf_config) -> int:
    value = getattr(hf_config, "image_token_id", None)
    return VP.IMAGE_TOKEN_ID if value is None else int(value)


def vision_config(hf_config):
    return getattr(hf_config, "vision_config", None)


def _decode(image) -> Any:
    """A PIL image (alpha kept for the checkerboard composite) or an array, from vLLM's image item."""
    try:
        from vllm.multimodal.media import MediaWithBytes
    except ImportError:  # pragma: no cover
        MediaWithBytes = ()
    if MediaWithBytes and isinstance(image, MediaWithBytes):
        # decode the original bytes: vLLM's decoded media may have been converted to RGB (alpha lost)
        with Image.open(io.BytesIO(bytes(image.original_bytes))) as pil:
            pil.load()
            return pil.copy()
    if isinstance(image, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(image))) as pil:
            pil.load()
            return pil.copy()
    return image


def preprocess(images: Sequence) -> dict[str, torch.Tensor]:
    cells, grids = VP.preprocess_images([_decode(i) for i in images])
    return {"pixel_values": cells, "image_grid": torch.tensor(grids, dtype=torch.int64).reshape(-1, 2)}


class Inkling2DataParser(MultiModalDataParser):
    """Keeps PIL image modes (vLLM's default parser converts to RGB, losing the alpha channel)."""

    def _parse_image_data(self, data):
        if isinstance(data, Image.Image):
            return ImageProcessorItems([data])
        if isinstance(data, Sequence) and data and all(isinstance(i, Image.Image) for i in data):
            return ImageProcessorItems(list(data))
        return super()._parse_image_data(data)


class Inkling2ProcessingInfo(BaseProcessingInfo):
    def get_data_parser(self) -> MultiModalDataParser:
        return Inkling2DataParser(expected_hidden_size=self._get_expected_hidden_size(),
                                  allow_missing_mm_embeddings=self.allow_missing_mm_embeddings)

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        # a checkpoint without a vision tower serves text only
        return {"image": None} if vision_config(self.get_hf_config()) is not None else {}

    def get_supported_mm_processor_kwargs(self) -> dict[str, set[str]]:
        return {}

    def get_mm_max_tokens_per_item(self, seq_len: int, mm_counts: Mapping[str, int]) -> Mapping[str, int] | None:
        # a 40 x (40 * seq_len) px image has seq_len tokens: the encoder cache must hold any image that fits the
        # context (the compiled encoder's limit is enforced per request, see factory.get_max_encoder_embed_budget)
        return {"image": seq_len}

    @cached_property
    def image_token_id(self) -> int:
        return image_token_id(self.get_hf_config())


class Inkling2DummyInputsBuilder(BaseDummyInputsBuilder[Inkling2ProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return ""

    def get_dummy_mm_data(self, seq_len: int, mm_counts: Mapping[str, int], mm_options=None):
        side = VP.CELL * max(1, min(MAX_IMAGE_SIDE_TOKENS, math.isqrt(seq_len)))
        overrides = mm_options.get("image") if mm_options else None
        return {"image": self._get_dummy_images(width=side, height=side, num_images=mm_counts.get("image", 0),
                                                overrides=overrides)}


class Inkling2MultiModalProcessor(BaseMultiModalProcessor[Inkling2ProcessingInfo]):
    # prompts are token ids and the replacement target is one token id
    requires_tokenizer = False

    def get_dummy_inputs(self, seq_len, mm_counts, mm_options) -> ProcessorInputs:
        mm_data = self.dummy_inputs.get_dummy_mm_data(seq_len, mm_counts, mm_options)
        return ProcessorInputs(prompt=[self.info.image_token_id] * mm_counts.get("image", 0),
                               mm_data_items=self.info.parse_mm_data(mm_data, validate=False))

    def _apply_hf_processor_main(self, mm_items: MultiModalDataItems, hf_kwargs) -> BatchFeature:
        hf_data, hf_kwargs, passthrough = self._get_hf_mm_inputs(mm_items, hf_kwargs)
        images = mm_items.get("image") if "image" in mm_items else None
        processed = None
        if isinstance(images, ImageProcessorItems) and images.get_count():
            # the raw items, so MediaWithBytes keeps its original bytes
            n = torch.get_num_threads()
            torch.set_num_threads(1)  # no intra-op pool in the front-end process (a forked engine can deadlock)
            try:
                processed = BatchFeature(preprocess(images.data))
            finally:
                torch.set_num_threads(n)
        return self._finalize_hf_mm_data(hf_data, hf_kwargs, passthrough, processed)

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs) -> Mapping[str, MultiModalFieldConfig]:
        grid = hf_inputs.get("image_grid", torch.empty((0, 2), dtype=torch.int64))
        return dict(pixel_values=MultiModalFieldConfig.flat_from_sizes("image", grid.prod(-1)),
                    image_grid=MultiModalFieldConfig.batched("image", keep_on_cpu=True))

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs,
                            out_mm_kwargs: MultiModalKwargsItems) -> Sequence[PromptUpdate]:
        pad = self.info.image_token_id
        items = out_mm_kwargs.get("image", [])

        def replacement(item_idx: int) -> PromptUpdateDetails:
            grid = items[item_idx]["image_grid"].data
            n = int(torch.as_tensor(grid).prod())
            return PromptUpdateDetails.select_token_id([pad] * n, pad)

        return [PromptReplacement(modality="image", target=[pad], replacement=replacement)]


def register_processor(model_cls) -> None:
    from vllm.multimodal import MULTIMODAL_REGISTRY

    MULTIMODAL_REGISTRY.register_processor(Inkling2MultiModalProcessor, info=Inkling2ProcessingInfo,
                                           dummy_inputs=Inkling2DummyInputsBuilder)(model_cls)


__all__ = ["Inkling2MultiModalProcessor", "Inkling2ProcessingInfo", "Inkling2DummyInputsBuilder", "preprocess",
           "register_processor", "image_token_id"]
