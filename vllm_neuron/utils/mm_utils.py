# SPDX-License-Identifier: Apache-2.0
"""Multimodal encoder utilities."""

from __future__ import annotations

from typing import TYPE_CHECKING

from transformers import PretrainedConfig

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.multimodal.inputs import MultiModalKwargsItem

    from vllm_neuron.model.neuron_config import EncoderNeuronConfig


def get_vision_token_merge_factor(hf_config: PretrainedConfig) -> int:
    """Return the vision token merge factor for a model.

    Looks up the model class via registry and calls its
    SupportsSpatialMerge.get_vision_token_merge_factor classmethod.
    Returns 1 if the model doesn't implement the protocol.

    Args:
        hf_config: HuggingFace PretrainedConfig for the model.

    Returns:
        Number of raw vision tokens that collapse into one embed token.
        E.g., 4 for Qwen3-VL (spatial_merge_size=2, so 2x2=4).
    """
    from vllm_neuron.model.interfaces import SupportsSpatialMerge
    from vllm_neuron.model.registry import get_models

    arch = hf_config.architectures[0]
    model_cls = dict(get_models()).get(arch)
    if model_cls and issubclass(model_cls, SupportsSpatialMerge):
        return model_cls.get_vision_token_merge_factor(hf_config)
    return 1


def get_encoder_cache_layout_model(hf_config: PretrainedConfig) -> type | None:
    """Return the model class that sets its encoder-cache layout, or None.

    The platform and the model runner both read the cache layout. This is the
    one lookup path for it, so that the two cannot use different models.

    Args:
        hf_config: HuggingFace PretrainedConfig for the model.

    Returns:
        The registered model class, if it implements
        ``SupportsEncoderCacheLayout``. Otherwise None.

    Example:
        >>> # get_encoder_cache_layout_model(qwen3_vl_hf_config)
        >>> # -> Qwen3VLForConditionalGeneration
    """
    from vllm_neuron.model.interfaces import SupportsEncoderCacheLayout
    from vllm_neuron.model.registry import get_models

    model_cls = dict(get_models()).get(hf_config.architectures[0])
    if model_cls and issubclass(model_cls, SupportsEncoderCacheLayout):
        return model_cls
    return None


def get_encoder_cache_block_size(
    hf_config: PretrainedConfig, encoder_neuron_config: "EncoderNeuronConfig"
) -> int:
    """Return the merged tokens that one encoder-cache block holds.

    Looks up the model class via registry and calls its
    SupportsEncoderCacheLayout.get_encoder_cache_block_size classmethod. The
    platform and the model runner both need this number and must agree on it:
    the platform converts a block count into the scheduler's embed budget, and
    the runner converts that budget back into a block count. A mismatch would
    make the scheduler retain a different number of items than the buffer holds.

    A model that does not implement the protocol stores one attention block per
    cache block, so a block holds ``encoder_attention_block_size //
    merge_factor`` merged tokens.

    Args:
        hf_config: HuggingFace PretrainedConfig for the model.
        encoder_neuron_config: The encoder neuron config.

    Returns:
        Merged (post-merger) tokens per encoder-cache block.

    Raises:
        ValueError: If the model rejects the configured block size, or the
            attention block size is not divisible by the merge factor.
    """
    model_cls = get_encoder_cache_layout_model(hf_config)
    if model_cls is not None:
        return model_cls.get_encoder_cache_block_size(hf_config, encoder_neuron_config)

    encoder_attention_block_size = encoder_neuron_config.encoder_attention_block_size
    merge_factor = get_vision_token_merge_factor(hf_config)
    if encoder_attention_block_size % merge_factor != 0:
        raise ValueError(
            f"The encoder attention block size ({encoder_attention_block_size}, "
            f"the block_size of encoder_graph_shapes) must be divisible by "
            f"merge_factor ({merge_factor})"
        )
    return encoder_attention_block_size // merge_factor


def get_encoder_cache_blocks_needed(
    hf_config: PretrainedConfig,
    encoder_neuron_config: "EncoderNeuronConfig",
    encoder_cache_size: int,
) -> int:
    """Return the cache blocks that hold an encoder-cache token budget.

    The scheduler limits the encoder cache in embed tokens. A model whose items
    pad their last block needs more blocks than the token count shows, so the
    model gives the count (``SupportsEncoderCacheLayout``). Without the protocol,
    the count is the token budget divided by the block size.

    Args:
        hf_config: HuggingFace PretrainedConfig for the model.
        encoder_neuron_config: The encoder neuron config.
        encoder_cache_size: The encoder-cache budget, in embed tokens.

    Returns:
        The allocatable blocks, without the scratch block.

    Example:
        >>> # Qwen3-VL at block size 1: one block for each token.
        >>> # get_encoder_cache_blocks_needed(hf_config, cfg, 8192) -> 8192
    """
    model_cls = get_encoder_cache_layout_model(hf_config)
    if model_cls is not None:
        return model_cls.get_encoder_cache_blocks_needed(
            hf_config, encoder_neuron_config, encoder_cache_size
        )
    block_size = get_encoder_cache_block_size(hf_config, encoder_neuron_config)
    return -(-encoder_cache_size // block_size)


def get_encoder_cache_size_for_blocks(
    hf_config: PretrainedConfig,
    encoder_neuron_config: "EncoderNeuronConfig",
    num_blocks: int,
) -> int:
    """Return the largest token budget that ``num_blocks`` allocatable blocks hold.

    This is the inverse of ``get_encoder_cache_blocks_needed``. The platform uses
    it to raise the scheduler budget to a user-set block count, so the runner
    then derives a count that fits in that block count.

    Args:
        hf_config: HuggingFace PretrainedConfig for the model.
        encoder_neuron_config: The encoder neuron config.
        num_blocks: The allocatable blocks, without the scratch block.

    Returns:
        The largest budget in embed tokens whose block count is at most
        ``num_blocks``.

    Example:
        >>> # Qwen3-VL at block size 256: 128 blocks hold 32768 tokens.
        >>> # get_encoder_cache_size_for_blocks(hf_config, cfg, 128) -> 32768
    """
    block_size = get_encoder_cache_block_size(hf_config, encoder_neuron_config)
    low, high = 0, max(num_blocks, 0) * block_size
    while low < high:
        mid = (low + high + 1) // 2
        if (
            get_encoder_cache_blocks_needed(hf_config, encoder_neuron_config, mid)
            <= num_blocks
        ):
            low = mid
        else:
            high = mid - 1
    return low


def get_max_encoder_embed_budget(
    hf_config: PretrainedConfig, encoder_neuron_config: "EncoderNeuronConfig"
) -> int | None:
    """Return the per-step encoder budget in embed tokens for a model, or None.

    Looks up the model class via registry and calls its
    SupportsEncoderBudget.get_max_encoder_embed_budget classmethod. The scheduler
    caps the encoder compute budget at this value, so one prefill step never
    sends more encoder tokens than a compiled bucket holds. Each modality states
    its buckets in a different unit, so the model owns the conversion. Returns
    None when the model does not implement the protocol, so the scheduler does
    not cap the budget.

    Args:
        hf_config: HuggingFace PretrainedConfig for the model.
        encoder_neuron_config: The encoder neuron config with the buckets.

    Returns:
        The embed-token budget, or None if unsupported.
    """
    from vllm_neuron.model.interfaces import SupportsEncoderBudget
    from vllm_neuron.model.registry import get_models

    arch = hf_config.architectures[0]
    model_cls = dict(get_models()).get(arch)
    if model_cls and issubclass(model_cls, SupportsEncoderBudget):
        return model_cls.get_max_encoder_embed_budget(hf_config, encoder_neuron_config)
    return None


def get_video_shard_bucket(
    hf_config: PretrainedConfig, encoder_neuron_config: "EncoderNeuronConfig"
) -> int | None:
    """Return the vision bucket that one video shard fills, or None.

    Looks up the model class via registry and calls its
    SupportsVideoSharding.get_video_shard_bucket classmethod. Returns None
    when the model does not implement the protocol, so its processor does not
    split videos.

    Args:
        hf_config: HuggingFace PretrainedConfig for the model.
        encoder_neuron_config: The encoder neuron config with the buckets.

    Returns:
        The bucket in raw (pre-merge) tokens, or None if unsupported.

    Example:
        >>> get_video_shard_bucket(hf_config, encoder_neuron_config)  # doctest: +SKIP
        30720
    """
    from vllm_neuron.model.interfaces import SupportsVideoSharding
    from vllm_neuron.model.registry import get_models

    model_cls = dict(get_models()).get(hf_config.architectures[0])
    if model_cls and issubclass(model_cls, SupportsVideoSharding):
        return model_cls.get_video_shard_bucket(hf_config, encoder_neuron_config)
    return None


def get_max_pixels_token_count(
    hf_config: PretrainedConfig, max_pixels: int
) -> int | None:
    """Return the raw vision-token count for a max_pixels cap, or None.

    Looks up the model class via registry and calls its
    SupportsMaxPixels.get_max_pixels_token_count classmethod. Returns None
    when the model does not implement the protocol.

    Args:
        hf_config: HuggingFace PretrainedConfig for the model.
        max_pixels: Per-image pixel cap from mm_processor_kwargs.

    Returns:
        Raw (pre-merge) vision token count, or None if unsupported.
    """
    from vllm_neuron.model.interfaces import SupportsMaxPixels
    from vllm_neuron.model.registry import get_models

    arch = hf_config.architectures[0]
    model_cls = dict(get_models()).get(arch)
    if model_cls and issubclass(model_cls, SupportsMaxPixels):
        return model_cls.get_max_pixels_token_count(hf_config, max_pixels)
    return None


def get_epd_kwargs(
    hf_config: PretrainedConfig, item: "MultiModalKwargsItem"
) -> "MultiModalKwargsItem":
    """Return the subset of an item's mm kwargs the EPD LM pool needs.

    Looks up the model class via registry and calls its
    SupportsDisaggEncoder.get_epd_kwargs classmethod, which drops encoder-only
    tensors (e.g. pixel_values) the LM pool pulls out-of-band. Returns the item
    unchanged when the model doesn't implement the protocol.

    Args:
        hf_config: HuggingFace PretrainedConfig for the model.
        item: The full preprocessed mm kwargs for one media item.

    Returns:
        The LM-relevant mm kwargs item.
    """
    from vllm_neuron.model.interfaces import SupportsDisaggEncoder
    from vllm_neuron.model.registry import get_models

    arch = hf_config.architectures[0]
    model_cls = dict(get_models()).get(arch)
    if model_cls and issubclass(model_cls, SupportsDisaggEncoder):
        return model_cls.get_epd_kwargs(item)
    return item


def get_placeholder_is_embed(
    hf_config: PretrainedConfig,
    modality: str,
    placeholder_token_ids: list[int],
) -> list[bool] | None:
    """Re-derive the EPD placeholder is_embed mask via the model's rule.

    The disagg wire drops the renderer's is_embed mask, so the LM pool rebuilds
    it from the placeholder token ids by delegating to the model class's
    SupportsDisaggEncoder.get_placeholder_is_embed. Returns None (dense span)
    when the model doesn't implement the protocol or the modality is dense.

    Args:
        hf_config: HuggingFace PretrainedConfig for the model.
        modality: The item's modality ("image" / "video").
        placeholder_token_ids: The item's placeholder-span prompt token ids.

    Returns:
        A list[bool] mask over the span, or None if dense.
    """
    from vllm_neuron.model.interfaces import SupportsDisaggEncoder
    from vllm_neuron.model.registry import get_models

    arch = hf_config.architectures[0]
    model_cls = dict(get_models()).get(arch)
    if model_cls and issubclass(model_cls, SupportsDisaggEncoder):
        return model_cls.get_placeholder_is_embed(
            hf_config, modality, placeholder_token_ids
        )
    return None


def resolve_pixel_norm(
    model_config: ModelConfig | None,
) -> tuple[list[float], list[float]] | None:
    """Return the per-channel scale and shift of the on-device pixel normalization.

    With ``mm_device_do_normalize`` on, the processor skips rescale and normalize
    and sends raw ``uint8`` pixels. The vision encoder then computes
    ``pixels * scale[c] + shift[c]``, with ``scale = rescale_factor / image_std``
    and ``shift = -image_mean / image_std``. The upstream helper reads these
    values from the processor config, so the device result agrees with the
    host result of upstream vLLM. A processor that has no rescale and no
    normalize gives scale 1 and shift 0: the encoder still casts the raw pixels.

    Args:
        model_config: The vLLM model config, or None.

    Returns:
        ``(scale, shift)``, one value for each image channel. None when
        ``mm_device_do_normalize`` is off: the processor normalizes on the host.

    Example:
        >>> resolve_pixel_norm(None) is None
        True
    """
    mm_config = getattr(model_config, "multimodal_config", None)
    if not getattr(mm_config, "mm_device_do_normalize", False):
        return None
    # A private upstream helper. It is the source that upstream FusedMMInputNorm
    # uses, so the two paths read the same processor fields.
    from vllm.model_executor.layers.fusion.mm_input_norm import _load_norm_params

    import torch

    params = _load_norm_params(model_config)
    # Compute in fp32, as FusedMMInputNorm does, so the values match bit for bit.
    mean = torch.tensor(params.image_mean, dtype=torch.float32, device="cpu")
    std = torch.tensor(params.image_std, dtype=torch.float32, device="cpu")
    scale = (params.rescale_factor / std).tolist()
    shift = (-mean / std).tolist()
    return scale, shift


def set_pixel_norm(
    encoder_neuron_config: EncoderNeuronConfig, model_config: ModelConfig | None
) -> None:
    """Set the on-device pixel normalization fields of an encoder config.

    Call this on each runner after ``set_construction_role``. The vision encoder
    reads ``pixel_norm_scale`` and ``pixel_norm_shift`` when the model builds.

    Args:
        encoder_neuron_config: The encoder config to update.
        model_config: The vLLM model config, or None.

    Example:
        >>> from vllm_neuron.model.neuron_config import EncoderNeuronConfig
        >>> cfg = EncoderNeuronConfig()
        >>> set_pixel_norm(cfg, None)
        >>> cfg.pixel_norm_scale is None
        True
    """
    norm = resolve_pixel_norm(model_config)
    scale, shift = norm if norm is not None else (None, None)
    encoder_neuron_config.pixel_norm_scale = scale
    encoder_neuron_config.pixel_norm_shift = shift
