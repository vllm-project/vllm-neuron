# SPDX-License-Identifier: Apache-2.0
"""Long-video sharding settings and the shard counts of a prefill step.

A model that implements ``SupportsVideoSharding`` has a processor that splits a
video that does not fit one vision bucket into shards. Each shard becomes its
own multimodal item, so the scheduler encodes it when prefill reaches it, and
the encoder cache frees it after prefill passes it. One prefill step encodes
every shard that it reaches, in one encoder run for each bucket.

Sharding is opt-in: set ``video_sharding`` to true in
``encoder_neuron_config``. The other settings come from
``encoder_neuron_config`` (``num_encoder_input_buckets`` and
``encoder_attention_block_size``, or ``encoder_graph_shapes``) and from the
model (the shard bucket and the merge factor). Every process that builds
the multimodal processor reads them through ``configure_video_sharding``: the
API server and the EPD Router (platform config hook), the engine core
(scheduler) and the worker (model runner). All of them must agree, because the
per-item token limit that the processor reports sets the encoder cache size in
each process.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VideoShardConfig:
    """Resolved long-video sharding settings for one engine.

    Args:
        shard_bucket: The vision bucket that one shard fills, in raw tokens.
        attention_block_sizes: The compiled attention block sizes, ascending.
        merge_factor: Raw tokens that merge into one embedding (4 for a 2x2
            spatial merge).
        max_bucket: The largest vision bucket, in raw tokens. None: the shard
            bucket.
        dp_size: Vision DP degree. The compiled graph pads its block count to
            a multiple of it.
        size_shard_buckets: The shard bucket of each attention block size, in
            the order of ``attention_block_sizes`` (``encoder_graph_shapes``):
            the largest graph of that size. Empty: every size uses
            ``shard_bucket``.

    Example:
        >>> cfg = VideoShardConfig(30720, (1024,), 4)
        >>> cfg.shard_embeds
        7680
    """

    shard_bucket: int
    attention_block_sizes: tuple[int, ...]
    merge_factor: int
    max_bucket: int | None = None
    dp_size: int = 1
    size_shard_buckets: tuple[int, ...] = ()

    def shard_bucket_for(self, block_size: int) -> int:
        """Return the bucket that one shard of ``block_size`` blocks fills."""
        if not self.size_shard_buckets:
            return self.shard_bucket
        return self.size_shard_buckets[self.attention_block_sizes.index(block_size)]

    @property
    def shard_embeds(self) -> int:
        """Most embeddings that one shard can produce."""
        return self.shard_bucket // self.merge_factor

    @property
    def max_item_embeds(self) -> int:
        """Most embeddings of one item that the largest bucket can encode.

        A video that the processor does not split can be this large. Request
        validation rejects a larger item.
        """
        return (self.max_bucket or self.shard_bucket) // self.merge_factor

    def prefill_encode_shards(self, max_num_batched_tokens: int) -> int:
        """Shards that the encoder may make in one prefill step.

        A prefill step can include the tokens of a shard only when the encoder
        makes that shard in the same step or earlier. When the encoder budget
        is one shard, every step stops before the next shard, so each later
        step starts where a shard starts. That start is not a multiple of the
        KV segment size, and segmented prefill is then slower. When the encoder
        may make every shard that starts inside a step, the step keeps its full
        size of ``max_num_batched_tokens`` tokens.

        A shard has ``shard_embeds`` vision tokens when its frames fill the
        attention blocks (for example 512x512 frames at block size 1024), so at
        most ceil(max_num_batched_tokens / shard_embeds) shards start inside
        one step. A shard of smaller frames has fewer tokens. Then a step can
        still stop at a shard start, which is correct but slower.

        Without segmented prefill, one step reads the whole prompt. The count
        then covers every shard of a video that fits the prompt.

        Args:
            max_num_batched_tokens: Most prompt tokens of one prefill step.

        Returns:
            The shard count, at least 1.

        Example:
            >>> VideoShardConfig(30720, (1024,), 4).prefill_encode_shards(8192)
            2
        """
        return max(1, math.ceil(max_num_batched_tokens / self.shard_embeds))

    def encoder_cache_shards(
        self, max_num_batched_tokens: int, segmented_prefill: bool = True
    ) -> int:
        """Shards that the encoder cache holds for a prefill engine.

        The scheduler frees a shard only after the step that reads its last
        token has run. Under async scheduling it plans the next step before
        that.

        - With segmented prefill, the cache holds the shard that the previous
          step finished in addition to the shards of the next step: one more
          than ``prefill_encode_shards``.
        - Without segmented prefill, one step reads a whole prompt, and the
          next step can read the prompt of another request. The cache holds the
          shards of both steps: two times ``prefill_encode_shards``. A shard
          that does not fit cuts the prompt, and a prompt that prefills in two
          steps without segmented prefill gives wrong output.

        Args:
            max_num_batched_tokens: Most prompt tokens of one prefill step.
            segmented_prefill: True if the engine runs segmented prefill.

        Returns:
            The shard count, at least 2.

        Example:
            >>> VideoShardConfig(30720, (1024,), 4).encoder_cache_shards(8192)
            3
            >>> VideoShardConfig(30720, (1024,), 4).encoder_cache_shards(16384, False)
            6
        """
        shards = self.prefill_encode_shards(max_num_batched_tokens)
        return shards + 1 if segmented_prefill else 2 * shards


_CONFIG: VideoShardConfig | None = None

# With segmented prefill and long-video sharding, a prefill step of 16,384
# tokens gave output of only newlines, and no error. Steps of 8,192 tokens gave
# correct output.
MAX_SHARDED_PREFILL_STEP = 8192


def resolve_video_shard_config(
    vllm_config: "VllmConfig",
) -> VideoShardConfig | None:
    """Resolve the sharding settings from a vLLM config, without side effects.

    Args:
        vllm_config: The engine configuration.

    Returns:
        The settings, or None when the model does not implement
        ``SupportsVideoSharding``, when ``video_sharding`` is False, when no
        vision bucket is configured, or for a language-only (EPD PD) engine.

    Example:
        >>> resolve_video_shard_config(vllm_config)  # doctest: +SKIP
        VideoShardConfig(shard_bucket=30720, attention_block_sizes=(1024,), merge_factor=4)
    """
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    if not getattr(hf_config, "architectures", None):
        return None

    additional = getattr(vllm_config, "additional_config", None) or {}
    if additional.get("mm_language_model_only"):
        # A PD engine does not preprocess or encode media. Keep the upstream
        # per-item limit, so that it accepts each item that the router sends.
        return None
    encoder_dict = additional.get("encoder_neuron_config")
    if not encoder_dict:
        return None

    from vllm_neuron.model.neuron_config import EncoderNeuronConfig

    encoder_config = EncoderNeuronConfig.from_dict(encoder_dict)
    buckets = encoder_config.num_encoder_input_buckets
    if not encoder_config.video_sharding or not buckets:
        return None

    from vllm_neuron.utils.mm_utils import (
        get_video_shard_bucket,
        get_vision_token_merge_factor,
    )

    shard_bucket = get_video_shard_bucket(hf_config, encoder_config)
    if shard_bucket is None:
        return None
    # The compiled graphs pad their block count to the vision DP degree. The
    # worker resolves the degree from the same world size.
    parallel_config = getattr(vllm_config, "parallel_config", None)
    _, dp_size = encoder_config.resolve_tp_dp(getattr(parallel_config, "world_size", 1))
    block_sizes = tuple(encoder_config.get_attention_block_sizes())
    size_shard_buckets: tuple[int, ...] = ()
    if encoder_config.encoder_graph_shapes is not None:
        by_size = encoder_config.get_buckets_by_block_size()
        size_shard_buckets = tuple(max(by_size[size]) for size in block_sizes)
    return VideoShardConfig(
        shard_bucket=shard_bucket,
        attention_block_sizes=block_sizes,
        merge_factor=get_vision_token_merge_factor(hf_config),
        max_bucket=max(buckets),
        dp_size=dp_size,
        size_shard_buckets=size_shard_buckets,
    )


def configure_video_sharding(vllm_config: "VllmConfig") -> VideoShardConfig | None:
    """Resolve the sharding settings and make them current in this process.

    Call it once per process before the multimodal processor is built. A second
    call with the same config gives the same result.

    Args:
        vllm_config: The engine configuration.

    Returns:
        The settings that are now current, or None if sharding is off.

    Example:
        >>> configure_video_sharding(vllm_config)  # doctest: +SKIP
    """
    global _CONFIG
    config = resolve_video_shard_config(vllm_config)
    if config != _CONFIG:
        logger.info("Long-video sharding: %s", config if config else "off")
    _CONFIG = config
    return config


def get_video_shard_config() -> VideoShardConfig | None:
    """Return the sharding settings of this process, or None if sharding is off.

    Example:
        >>> get_video_shard_config() is None or get_video_shard_config().shard_bucket > 0
        True
    """
    return _CONFIG


def prefill_shard_counts(vllm_config: "VllmConfig") -> tuple[int, int] | None:
    """Return (encode shards per step, encoder cache shards) for a prefill engine.

    One prefill step reads at most ``min(max_num_batched_tokens,
    max_model_len)`` prompt tokens: a part of the prompt with segmented
    prefill, or the whole prompt without it. Call ``configure_video_sharding``
    first in this process.

    Args:
        vllm_config: The engine configuration.

    Returns:
        ``(VideoShardConfig.prefill_encode_shards, VideoShardConfig.encoder_cache_shards)``
        for the tokens of one prefill step, or None when sharding is off or
        when the engine only encodes (an EPD vision pool).

    Example:
        >>> prefill_shard_counts(vllm_config)  # doctest: +SKIP
        (2, 3)
    """
    config = get_video_shard_config()
    if config is None:
        return None
    step = _prefill_step(vllm_config)
    if step is None:
        return None
    step_tokens, segmented = step
    return (
        config.prefill_encode_shards(step_tokens),
        config.encoder_cache_shards(step_tokens, segmented),
    )


def _prefill_step(vllm_config: "VllmConfig") -> tuple[int, bool] | None:
    """Return (prompt tokens of one prefill step, segmented prefill), or None.

    None: the engine only encodes (an EPD vision pool).
    """
    model_config = vllm_config.model_config
    multimodal_config = getattr(model_config, "multimodal_config", None)
    if getattr(multimodal_config, "mm_encoder_only", False):
        return None

    from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled

    max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    additional = vllm_config.additional_config or {}
    segmented = segmented_prefill_enabled(
        additional.get("neuron_config") or {},
        max_num_batched_tokens,
        model_config.max_model_len,
        vllm_config.cache_config.cache_dtype,
    )
    return min(max_num_batched_tokens, model_config.max_model_len), segmented


def check_video_shard_settings(vllm_config: "VllmConfig") -> None:
    """Check the settings of a server with long-video sharding.

    Call ``configure_video_sharding`` first in this process. The checks:

    - Error: with segmented prefill, a prefill step of more than
      ``MAX_SHARDED_PREFILL_STEP`` tokens. Such a step gave wrong output.
    - Warning: with segmented prefill, a largest bucket whose shard holds fewer
      embeds than one prefill step. Such shards made the time to first token
      longer. The frame size is not known at startup, so the check uses the
      largest shard of the bucket (bucket / merge factor).
    - Warning: a vision bucket that is not a multiple of the vision DP degree
      times the smallest attention block. The compiled graph of the bucket
      then has blocks that a shard does not fill.

    EPD gets no step check: a PD pool has no sharding config
    (``mm_language_model_only``), so it does not call this function, and a VE
    pool has no prefill step. Set the PD ``max_num_batched_tokens`` to at most
    ``MAX_SHARDED_PREFILL_STEP`` by hand. The bucket check still runs on a VE
    pool.

    Args:
        vllm_config: The engine configuration.

    Raises:
        ValueError: If a segmented prefill step is too large for sharding.

    Example:
        >>> check_video_shard_settings(vllm_config)  # doctest: +SKIP
    """
    config = get_video_shard_config()
    if config is None:
        return
    step = _prefill_step(vllm_config)
    # A step that holds the whole prompt reads no earlier tokens, also with
    # kv_segment_size_buckets, so the step checks do not apply.
    whole_prompt = (
        vllm_config.scheduler_config.max_num_batched_tokens
        >= vllm_config.model_config.max_model_len
    )
    # step is None for a VE pool: it only encodes, so it has no prefill step.
    if step is not None and step[1] and not whole_prompt:
        step_tokens = step[0]
        if step_tokens > MAX_SHARDED_PREFILL_STEP:
            raise ValueError(
                f"Long-video sharding with segmented prefill supports a prefill "
                f"step of at most {MAX_SHARDED_PREFILL_STEP} tokens, and "
                f"max_num_batched_tokens is {step_tokens}. Larger steps gave "
                f"output of only newlines. Set max_num_batched_tokens to "
                f"{MAX_SHARDED_PREFILL_STEP}."
            )
        # With encoder_graph_shapes, each block size has its own largest graph.
        shard_buckets = (
            zip(config.attention_block_sizes, config.size_shard_buckets)
            if config.size_shard_buckets
            else [(config.attention_block_sizes[0], config.shard_bucket)]
        )
        for block_size, bucket in shard_buckets:
            if bucket // config.merge_factor < step_tokens:
                logger.warning(
                    "A video shard of block size %d holds at most %d embeds, "
                    "fewer than one prefill step (%d tokens). Such shards made "
                    "the time to first token longer. Use a largest bucket of at "
                    "least %d raw tokens for that block size.",
                    block_size,
                    bucket // config.merge_factor,
                    step_tokens,
                    step_tokens * config.merge_factor,
                )
    _warn_padded_buckets(vllm_config, config)


def _warn_padded_buckets(vllm_config: "VllmConfig", config: VideoShardConfig) -> None:
    """Warn for each vision bucket that its compiled graph pads."""
    from vllm_neuron.model.neuron_config import (
        EncoderNeuronConfig,
        compiled_block_count,
    )

    additional = vllm_config.additional_config or {}
    encoder_config = EncoderNeuronConfig.from_dict(additional["encoder_neuron_config"])
    if encoder_config.encoder_graph_shapes:
        # A graph list sets each block count, and the count is a multiple of
        # the vision DP degree, so no graph pads.
        return
    dp_size = config.dp_size
    block_size = config.attention_block_sizes[0]
    for bucket in encoder_config.num_encoder_input_buckets:
        if bucket % (dp_size * block_size):
            padded = compiled_block_count(bucket, block_size, dp_size) * block_size
            logger.warning(
                "Vision bucket %d is not a multiple of %d (vision DP %d x "
                "attention block %d). Its compiled graph has room for %d raw "
                "tokens, and a shard of this bucket fills only %d of them. Use "
                "bucket %d.",
                bucket,
                dp_size * block_size,
                dp_size,
                block_size,
                padded,
                bucket,
                padded,
            )


def set_video_shard_config(config: VideoShardConfig | None) -> None:
    """Set the sharding settings of this process directly (tests only).

    Example:
        >>> set_video_shard_config(None)
    """
    global _CONFIG
    _CONFIG = config
