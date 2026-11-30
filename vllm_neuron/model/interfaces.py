# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import ClassVar, Literal, Protocol, runtime_checkable

import torch
from transformers import PretrainedConfig
from vllm.multimodal.inputs import MultiModalFeatureSpec, MultiModalKwargsItem

from vllm_neuron.model.neuron_config import EncoderNeuronConfig


@runtime_checkable
class SupportsEncoderWarmup(Protocol):
    """Models that support encoder warmup implement this interface."""

    def get_encoder(self) -> torch.nn.Module | None:
        """Return the encoder tower that warmup compiles and calls.

        Each modality names its own tower (``visual``, ``audio_tower``), so this
        gives the shared warmup path one name. None when the pool builds no
        encoder, for example a language-only PD pool.
        """
        ...

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Construct shape-only tensors matching the encoder forward signature."""
        ...


@runtime_checkable
class SupportsSpatialMerge(Protocol):
    """Models that perform spatial token merging in the vision encoder."""

    @classmethod
    def get_vision_token_merge_factor(cls, hf_config: PretrainedConfig) -> int:
        """Return how many raw vision tokens collapse into one embed token."""
        ...


@runtime_checkable
class SupportsEncoderBudget(Protocol):
    """Models that cap the per-step encoder budget to one compiled bucket.

    The encoder is compiled for fixed bucket sizes. Each modality states its
    buckets in a different unit. Vision buckets are raw pre-merge tokens. Audio
    buckets are block counts. The model owns the conversion from a bucket to
    embed (post-merge) tokens. Long-video sharding raises the budget to the
    shards of one step (``VideoShardConfig.prefill_encode_shards``).
    """

    @classmethod
    def get_max_encoder_embed_budget(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ) -> int | None:
        """Return the largest bucket capacity in embed (post-merge) token space.

        The scheduler caps the encoder compute budget at this value. One prefill
        step then never sends more encoder tokens than a compiled bucket holds.

        Args:
            hf_config: HuggingFace PretrainedConfig for the model.
            encoder_neuron_config: The encoder neuron config with the buckets.

        Returns:
            The embed-token budget, or None when no buckets are configured.
        """
        ...


@runtime_checkable
class SupportsEncoderCacheLayout(Protocol):
    """Models that set the block size of the on-device encoder cache.

    The cache block size is a storage granularity in embed (post-merge) tokens.
    It is decoupled from the encoder attention block size, and each modality
    picks the value that packs its items with the least padding.
    """

    @classmethod
    def get_encoder_cache_block_size(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ) -> int:
        """Return the embed tokens that one encoder-cache block holds.

        Args:
            hf_config: HuggingFace PretrainedConfig for the model.
            encoder_neuron_config: The encoder neuron config. An explicit
                ``encoder_cache_block_size`` overrides the model default.

        Returns:
            The embed tokens per cache block.

        Raises:
            ValueError: If the configured value does not fit the model's layout.
        """
        ...

    @classmethod
    def get_encoder_cache_blocks_needed(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig,
        encoder_cache_size: int,
    ) -> int:
        """Return the cache blocks that hold an encoder-cache token budget.

        The scheduler limits the encoder cache in embed tokens. A model whose
        items pad their last block needs more blocks than the token count shows.

        Args:
            hf_config: HuggingFace PretrainedConfig for the model.
            encoder_neuron_config: The encoder neuron config.
            encoder_cache_size: The scheduler's encoder-cache budget, in embed
                tokens.

        Returns:
            The allocatable blocks, without the scratch block.
        """
        ...


@runtime_checkable
class SupportsVideoSharding(Protocol):
    """Models whose processor splits a long video into shards.

    Each shard becomes its own multimodal item. The scheduler encodes a shard
    when prefill reaches it, so a video can be larger than one vision bucket.
    """

    @classmethod
    def get_video_shard_bucket(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ) -> int | None:
        """Return the vision bucket that one shard fills.

        Args:
            hf_config: HuggingFace PretrainedConfig for the model.
            encoder_neuron_config: The encoder neuron config with the buckets.

        Returns:
            The bucket in raw (pre-merge) tokens, or None when no buckets are
            configured.
        """
        ...


@runtime_checkable
class SupportsMaxPixels(Protocol):
    """Models whose image processor supports a max_pixels resize cap.

    Models that honor it own the math that maps the pixel budget to a raw
    (pre-merge) vision-token count, since patch tiling differs across
    architectures.
    """

    @classmethod
    def get_max_pixels_token_count(
        cls, hf_config: PretrainedConfig, max_pixels: int
    ) -> int:
        """Convert a max_pixels cap into a raw vision-token count.

        Args:
            hf_config: HuggingFace PretrainedConfig for the model.
            max_pixels: Per-image pixel cap from mm_processor_kwargs.

        Returns:
            Raw (pre-merge) vision token count for that pixel budget.
        """
        ...


@runtime_checkable
class SupportsDisaggEncoder(Protocol):
    """Models split across an encoder pool and a language-model pool (EPD).

    The LM pool pulls the encoded embedding out-of-band (over NIXL), so it needs
    only the lightweight per-item metadata, not the heavy encoder-side tensors.
    """

    @classmethod
    def get_epd_kwargs(cls, item: MultiModalKwargsItem) -> MultiModalKwargsItem:
        """Return the subset of an item's mm kwargs the LM pool needs.

        Args:
            item: The full preprocessed mm kwargs for one media item.

        Returns:
            The LM-relevant subset (e.g. image_grid_thw for M-RoPE), dropping
            encoder-only tensors like pixel_values that the LM pool pulls over
            NIXL instead.
        """
        ...

    @classmethod
    def get_placeholder_is_embed(
        cls,
        hf_config: PretrainedConfig,
        modality: str,
        placeholder_token_ids: list[int],
    ) -> list[bool] | None:
        """Re-derive the sparse embedding mask for one item's placeholder span.

        EPD's disagg wire carries only (offset, length) and drops the renderer's
        is_embed mask, so the LM pool rebuilds it from the placeholder's token
        ids. Return None when the span is dense -- every position is an embedding,
        e.g. an image's contiguous pad run. Return a per-position bool when the
        layout is sparse, e.g. Qwen3-VL video, whose span interleaves
        timestamp/marker text tokens with the vision tokens.

        Args:
            hf_config: HuggingFace PretrainedConfig for the model.
            modality: The item's modality ("image" / "video").
            placeholder_token_ids: The prompt token ids of this item's
                placeholder span (length == PlaceholderRange.length).

        Returns:
            A list[bool] of len(placeholder_token_ids), or None if dense.
        """
        ...


@runtime_checkable
class SupportsMRoPE(Protocol):
    """Models that provide 3D multimodal rotary position embeddings."""

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        """Compute 3D M-RoPE positions for the given prompt.

        Args:
            input_tokens: Full prompt token IDs.
            mm_features: Multimodal features attached to the request.

        Returns:
            (positions, delta) where positions is [3, seq_len] int64 tensor
            and delta is the offset for computing decode-phase positions.
        """
        ...


@runtime_checkable
class SupportsMTPHiddenStates(Protocol):
    """Target models that return their final hidden states for an MTP draft.

    An MTP draft reads the target's final hidden states, not auxiliary layers.
    The model declares their layout in ``self.config``: ``hidden_size`` is the
    width ``H``, and ``torch_dtype`` is the dtype. The parallel precompile of
    Model Runner V2 compiles the draft graph against placeholders of this
    layout, so both values must match the output of ``forward``.
    """

    def enable_mtp_hidden_states(self) -> None:
        """Also return the final hidden states from ``forward``.

        After this call, ``forward`` returns the ``[T, H]`` final hidden
        states after its first output: ``(logits, hidden)`` without on-device
        sampling, and ``(tokens, hidden, logits)`` with it.
        """
        ...


class SupportsRecurrentStateCheckpoints(Protocol):
    """Hybrid models that keep a recurrent state for each verified token.

    A speculative verify step sets ``RECURRENT_STATE_CHECKPOINT_EACH_TOKEN``
    in the metadata of each recurrent cache group (see
    :mod:`vllm_neuron.model.kv_cache`). The model then writes the state after
    each token of a verify row to the row's write pages, so that the step can
    keep the state of the last accepted token. A hybrid model without this
    support cannot serve speculative decoding.

    Use :func:`supports_recurrent_state_checkpoints` to check a model. This
    protocol is not runtime-checkable on purpose: ``isinstance`` would check
    only that the attribute exists, so a model that sets it to ``False`` would
    pass.
    """

    supports_recurrent_state_checkpoints: ClassVar[Literal[True]]


def supports_recurrent_state_checkpoints(model: object) -> bool:
    """Return whether a model keeps a recurrent state for each verified token.

    Args:
        model: A model instance or class.

    Returns:
        True when the model sets ``supports_recurrent_state_checkpoints``.

    Example:
        >>> class Hybrid:
        ...     supports_recurrent_state_checkpoints = True
        >>> supports_recurrent_state_checkpoints(Hybrid())
        True
        >>> supports_recurrent_state_checkpoints(object())
        False
    """
    return getattr(model, "supports_recurrent_state_checkpoints", False) is True


@runtime_checkable
class MTPDraftModel(Protocol):
    """Neuron multi-token-prediction (MTP) draft models.

    The MTP speculator checks a registered draft class against this protocol
    before the target weights load. The draft reads the target's final hidden
    states (see :class:`SupportsMTPHiddenStates`), and shares the weights that
    the checkpoint keeps only once with the target, such as the embedding and
    the LM head.

    The protocol states no draft-width limit. vLLM checks the requested width
    against the draft configuration's ``n_predict``, and a model that cannot
    serve a width rejects it itself.

    Attributes:
        shared_target_weights: Names of the draft parameters that
            ``alias_target_head`` points at target parameters. The draft load
            skips them.
    """

    shared_target_weights: tuple[str, ...]

    @classmethod
    def from_configs(
        cls,
        config: PretrainedConfig,
        start_layer_idx: int,
        neuron_config: object,
    ) -> MTPDraftModel:
        """Build the draft. Its layer indices start at ``start_layer_idx``."""
        ...

    def load_weights(
        self,
        checkpoint_path: str,
        device: torch.device,
        cache_dir: str | None,
    ) -> None:
        """Load the draft weights, but not the weights shared with the target."""
        ...

    def alias_target_head(self, target_model: torch.nn.Module) -> None:
        """Point the draft weights shared with the target at the target's."""
        ...

    def get_kv_spec(self) -> object:
        """Return the draft's KV-cache layer specification."""
        ...

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        """Bind the draft layers' entries of ``kv_caches`` to the draft."""
        ...
