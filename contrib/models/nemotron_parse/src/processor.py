# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Decoder-only multimodal processor for Nemotron-Parse on vLLM Neuron.

The upstream vLLM processor is an encoder-decoder processor. It puts the image
placeholders into the encoder prompt. vLLM Neuron serves the model as a decoder
with an image prefix, so this processor inserts the placeholders at the start
of the decoder prompt. The decoder reads the encoder rows from these positions.
See ``model.py`` for the KV-cache layout.

The placeholder token is ``<s>`` (id 0), the same token as the upstream encoder
prompt. The task prompt already holds ``<s>``, so the placeholders add no new
token to the set of prompt tokens that a repetition penalty sees.
"""

from collections.abc import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import BatchFeature
from vllm.model_executor.models.nemotron_parse import NemotronParseProcessingInfo
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems
from vllm.multimodal.processing import (
    BaseMultiModalProcessor,
    PromptIndexTargets,
    PromptInsertion,
    PromptUpdate,
)

# The token id of each image placeholder (``<s>``).
IMAGE_PLACEHOLDER_TOKEN_ID = 0

# The values of preprocessor_config.json in the checkpoint. The processor reads
# the checkpoint values first and uses these values as defaults.
DEFAULT_FINAL_SIZE = (2048, 1648)
DEFAULT_IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
DEFAULT_IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)
# The pixel value of the padding. The remote processor asks for white padding,
# but the albumentations version of the checkpoint's reference outputs ignores
# the ``value`` argument of ``PadIfNeeded`` and pads with black. The processor
# pads with 0 to match those outputs.
PAD_VALUE = 0


def _to_rgb_array(image: object) -> np.ndarray:
    """Convert one image item to an RGB ``uint8`` array in HWC layout."""
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()
    array = np.asarray(image)
    if array.dtype != np.uint8:
        raise ValueError(
            f"Image dtype {array.dtype} is not supported. "
            "Give a PIL image or a uint8 array."
        )
    if (
        array.ndim == 3
        and array.shape[0] in (1, 3, 4)
        and array.shape[-1]
        not in (
            1,
            3,
            4,
        )
    ):
        array = np.transpose(array, (1, 2, 0))
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    return np.asarray(Image.fromarray(array).convert("RGB"))


def _resize_to_fit(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Make the image smaller to fit ``(height, width)``. Keep the aspect ratio.

    The size rule is the rule of the remote processor (LongestMaxSizeHW). The
    function uses bilinear interpolation, the same as ``cv2.INTER_LINEAR``.
    """
    old_height, old_width = image.shape[:2]
    aspect_ratio = old_width / old_height
    new_height, new_width = old_height, old_width
    if new_height > height:
        new_height = height
        new_width = int(new_height * aspect_ratio)
    if new_width > width:
        new_width = width
        new_height = int(new_width / aspect_ratio)
    if (new_height, new_width) == (old_height, old_width):
        return image
    try:
        import cv2
    except ImportError:
        cv2 = None
    if cv2 is not None:
        return cv2.resize(
            image, (new_width, new_height), interpolation=cv2.INTER_LINEAR
        )
    # cv2 is not installed. Use the torch bilinear interpolation with the same
    # pixel centers. The result can differ from cv2 by 1 in a uint8 value.
    pixels = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
    pixels = F.interpolate(
        pixels[None].float(),
        size=(new_height, new_width),
        mode="bilinear",
        align_corners=False,
        antialias=False,
    )
    pixels = pixels.round().clamp(0, 255).to(torch.uint8)[0]
    return pixels.permute(1, 2, 0).numpy()


def preprocess_image(
    image: object,
    final_size: Sequence[int] = DEFAULT_FINAL_SIZE,
    image_mean: Sequence[float] | None = DEFAULT_IMAGE_MEAN,
    image_std: Sequence[float] | None = DEFAULT_IMAGE_STD,
) -> torch.Tensor:
    """Make the pixel values of one image for the RADIO encoder.

    The steps are the steps of the checkpoint image processor:

    1. Convert the image to RGB.
    2. Make the image smaller if it is larger than ``final_size``.
    3. Pad the image to ``final_size``. Put the image at the center.
    4. Divide by 255. Then apply the mean and the standard deviation.

    Args:
        image: A PIL image, or a ``uint8`` array or tensor in HWC or CHW layout.
        final_size: The ``(height, width)`` of the output.
        image_mean: The mean of each channel. ``None`` disables the
            normalization.
        image_std: The standard deviation of each channel.

    Returns:
        A ``float32`` tensor with the shape ``(3, height, width)``.

    Example:
        >>> from PIL import Image
        >>> pixels = preprocess_image(Image.new("RGB", (600, 400)))
        >>> tuple(pixels.shape)
        (3, 2048, 1648)
    """
    height, width = int(final_size[0]), int(final_size[1])
    array = _resize_to_fit(_to_rgb_array(image), height, width)
    image_height, image_width = array.shape[:2]
    canvas = np.full((height, width, 3), PAD_VALUE, dtype=np.uint8)
    top = (height - image_height) // 2
    left = (width - image_width) // 2
    canvas[top : top + image_height, left : left + image_width] = array
    pixels = torch.from_numpy(canvas).permute(2, 0, 1).float() / 255.0
    if image_mean is not None and image_std is not None:
        mean = torch.tensor(image_mean, dtype=torch.float32).view(-1, 1, 1)
        std = torch.tensor(image_std, dtype=torch.float32).view(-1, 1, 1)
        pixels = (pixels - mean) / std
    return pixels.contiguous()


class NemotronParseNeuronProcessor(
    BaseMultiModalProcessor[NemotronParseProcessingInfo]
):
    """Insert one placeholder for each encoder row at the start of the prompt.

    The processor also makes the pixel values natively. The checkpoint image
    processor is remote code, and it needs albumentations and OpenCV.
    """

    def _call_hf_processor(
        self,
        hf_data: Mapping[str, object],
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        config = self.info.ctx.model_config.hf_image_processor_config or {}
        final_size = config.get("final_size") or DEFAULT_FINAL_SIZE
        if isinstance(final_size, (int, float)):
            final_size = (int(final_size), int(final_size))
        image_mean = image_std = None
        if config.get("do_normalize", True):
            image_mean = config.get("image_mean") or DEFAULT_IMAGE_MEAN
            image_std = config.get("image_std") or DEFAULT_IMAGE_STD
        images = hf_data.get("images") or []
        if not isinstance(images, (list, tuple)):
            images = [images]
        pixel_values = [
            preprocess_image(image, final_size, image_mean, image_std)
            for image in images
        ]
        return BatchFeature({"pixel_values": torch.stack(pixel_values)})

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return dict(pixel_values=MultiModalFieldConfig.batched("image"))

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        num_image_tokens = self.info.get_num_image_tokens()
        return [
            PromptInsertion(
                modality="image",
                target=PromptIndexTargets.start(),
                insertion=[IMAGE_PLACEHOLDER_TOKEN_ID] * num_image_tokens,
            )
        ]
