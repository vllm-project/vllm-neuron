# SPDX-License-Identifier: Apache-2.0
"""Ministral 3 image processor for ``--tokenizer-mode mistral`` (vLLM 0.32).

The upstream ``vllm.model_executor.models.mistral3`` processor works with the HF tokenizer. With the mistral-common
tokenizer (``--tokenizer-mode mistral``, the mode the model card recommends) it fails:

* the chat template (mistral-common) already expands every image into its ``[IMG]`` / ``[IMG_BREAK]`` / ``[IMG_END]``
  run and resizes the image to that grid, so the upstream prompt replacement finds no ``[IMG]`` target
  ("Expected there to be 1 prompt placeholders ... but instead found 0");
* the HF Pixtral processor gets the mistral-common tokenizer, which encodes ``"[IMG]"`` as plain text.

With the mistral-common tokenizer, these classes take the pixels from the mistral-common image encoder (so the pixel
grid equals the ``[IMG]`` grid of the prompt) and only locate the runs in the prompt, as upstream Pixtral does. With
the HF tokenizer they defer to upstream. Prompt layout of one image (``nrows`` x ``ncols`` merged patches)::

    ([IMG] * ncols + [IMG_BREAK]) * nrows, with the last [IMG_BREAK] -> [IMG_END]

Only ``[IMG]`` positions receive vision embeddings.
"""

from collections.abc import Mapping, Sequence

from transformers import BatchFeature
from transformers.models.pixtral import PixtralProcessor
from vllm.model_executor.models import mistral3 as _up
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import ImageProcessorItems, ImageSize, MultiModalDataItems
from vllm.multimodal.processing import (
    ProcessorInputs,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)

IMAGE_BREAK_TOKEN = "[IMG_BREAK]"
IMAGE_END_TOKEN = "[IMG_END]"

_FAST_TOKENIZERS: dict = {}


def _fast_tokenizer(path: str):
    """The repository's ``tokenizer.json`` (knows the image special tokens)."""
    if path not in _FAST_TOKENIZERS:
        from transformers import PreTrainedTokenizerFast

        _FAST_TOKENIZERS[path] = PreTrainedTokenizerFast.from_pretrained(path)
    return _FAST_TOKENIZERS[path]


def _is_mistral_common(info) -> bool:
    from vllm.tokenizers.mistral import MistralTokenizer

    return isinstance(info.ctx.tokenizer, MistralTokenizer)


def image_placeholder_ids(info, width: int, height: int) -> list[int]:
    """``[IMG] * ncols + [IMG_BREAK]`` per row, last token ``[IMG_END]``."""
    cfg = info.get_hf_config()
    tok = _fast_tokenizer(info.ctx.model_config.model)
    image_break_id = tok.convert_tokens_to_ids(IMAGE_BREAK_TOKEN)
    image_end_id = tok.convert_tokens_to_ids(IMAGE_END_TOKEN)
    ncols, nrows = info.get_grid(width, height)
    tokens = ([cfg.image_token_index] * ncols + [image_break_id]) * nrows
    tokens[-1] = image_end_id
    return tokens


class Ministral3ProcessingInfo(_up.Mistral3ProcessingInfo):
    def get_hf_processor(self, **kwargs: object):
        if not _is_mistral_common(self):
            return super().get_hf_processor(**kwargs)
        # Give the HF processor the fast tokenizer, which knows the special tokens. The image placeholders come from
        # _get_prompt_updates, not from this tokenizer.
        from vllm.transformers_utils.processor import cached_processor_from_config

        merged = dict(self.ctx.get_merged_mm_kwargs(kwargs))
        merged.pop("tokenizer", None)
        return cached_processor_from_config(
            self.ctx.model_config,
            processor_cls=PixtralProcessor,
            tokenizer=_fast_tokenizer(self.ctx.model_config.model),
            **merged,
        )

    def _mm_encoder(self):
        return self.ctx.tokenizer.instruct.mm_encoder

    def get_grid(self, image_width: int, image_height: int) -> tuple[int, int]:
        """(ncols, nrows) of merged patches."""
        if _is_mistral_common(self):
            # mistral-common rounds the merged grid up and resizes the image to exactly that grid.
            from PIL import Image

            return self._mm_encoder()._image_to_num_tokens(Image.new("RGB", (image_width, image_height)))
        return self.get_vision_encoder_info().get_patch_grid_size(image_width=image_width, image_height=image_height)

    def get_num_image_tokens(self, *, image_width: int, image_height: int) -> int:
        ncols, nrows = self.get_grid(image_width, image_height)
        return ncols * nrows

    def get_image_size_with_most_features(self) -> ImageSize:
        if _is_mistral_common(self):
            edge = int(self._mm_encoder().mm_config.max_image_size)
            return ImageSize(width=edge, height=edge)
        return super().get_image_size_with_most_features()


class Ministral3DummyInputsBuilder(_up.Mistral3DummyInputsBuilder):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        processor = self.info.get_hf_processor()
        return processor.image_token * mm_counts.get("image", 0)


class Ministral3MultiModalProcessor(_up.Mistral3MultiModalProcessor):
    def get_dummy_inputs(self, seq_len, mm_counts, mm_options) -> ProcessorInputs:
        if not _is_mistral_common(self.info):
            return super().get_dummy_inputs(seq_len, mm_counts, mm_options)
        # The mistral-common tokenizer encodes "[IMG]" as plain text: build the prompt from token ids, with each image
        # already expanded, as the chat template does.
        mm_data = self.dummy_inputs.get_dummy_mm_data(seq_len, mm_counts, mm_options)
        items = self.info.parse_mm_data(mm_data, validate=False)
        size = self.info.get_image_size_with_most_features()
        prompt = [1]
        for _ in range(mm_counts.get("image", 0)):
            prompt += image_placeholder_ids(self.info, size.width, size.height)
        return ProcessorInputs(prompt=prompt, mm_data_items=items)

    def _get_hf_mm_text(self, mm_counts: Mapping[str, int]) -> str | None:
        # PixtralProcessor checks the [IMG] count of its text against the images.
        return self.dummy_inputs.get_dummy_text(mm_counts)

    def _apply_hf_processor_main(self, mm_items, hf_kwargs) -> BatchFeature:
        if _is_mistral_common(self.info):
            return self._apply_mistral_common(mm_items)
        # The HF Pixtral image processor runs torch ops. If they start torch's intra-op thread pool in the front-end
        # process, an engine core forked after it can deadlock the first time it runs the same processor.
        import torch

        n = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            return super()._apply_hf_processor_main(mm_items, hf_kwargs)
        finally:
            torch.set_num_threads(n)

    def _apply_mistral_common(self, mm_items) -> BatchFeature:
        """Pixels from the mistral-common image encoder, so the pixel grid equals the prompt's [IMG] grid."""
        import torch
        from mistral_common.protocol.instruct.messages import ImageChunk

        enc = self.info._mm_encoder()
        pixel_values = []
        if mm_items.get_all_counts().get("image", 0):
            images = mm_items.get_items("image", ImageProcessorItems)
            for i in range(images.get_count()):
                pixel_values.append(torch.from_numpy(enc(ImageChunk(image=images.get(i))).image))
        return BatchFeature({"pixel_values": pixel_values})

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs) -> Mapping[str, MultiModalFieldConfig]:
        return dict(pixel_values=MultiModalFieldConfig.batched("image"))

    def _maybe_apply_prompt_updates(self, mm_items, mm_res):
        if not _is_mistral_common(self.info):
            return super()._maybe_apply_prompt_updates(mm_items, mm_res)
        # The chat template already expanded every image: only locate the runs.
        counts = mm_items.get_all_counts()
        self._validate_mm_kwargs(mm_res.kwargs, counts)
        self._validate_mm_updates(mm_res.prompt_updates, counts)
        placeholders = self._find_mm_placeholders(mm_res.prompt_ids, mm_res.prompt_updates)
        self._validate_mm_placeholders(placeholders, counts)
        return mm_res.prompt_ids, placeholders

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        if not _is_mistral_common(self.info):
            return super()._get_prompt_updates(mm_items, hf_processor_mm_kwargs, out_mm_kwargs)
        image_token_id = self.info.get_hf_config().image_token_index

        def get_replacement(item_idx: int):
            size = mm_items.get_items("image", ImageProcessorItems).get_image_size(item_idx)
            tokens = image_placeholder_ids(self.info, size.width, size.height)
            return PromptUpdateDetails.select_token_id(tokens, image_token_id)

        return [PromptReplacement(modality="image", target=[image_token_id], replacement=get_replacement)]


def install_processor(model_cls) -> None:
    """Make ``model_cls`` (vLLM's ``Mistral3ForConditionalGeneration``) use these processor classes."""
    from vllm.multimodal import MULTIMODAL_REGISTRY

    MULTIMODAL_REGISTRY.register_processor(
        Ministral3MultiModalProcessor,
        info=Ministral3ProcessingInfo,
        dummy_inputs=Ministral3DummyInputsBuilder,
    )(model_cls)
