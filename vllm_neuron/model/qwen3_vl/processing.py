# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL multimodal processor that shards long videos.

The upstream processor maps one video to one multimodal item. The Neuron vision
encoder runs one item in one compiled vision bucket, so a video larger than the
bucket cannot be encoded. This processor splits such a video into shards before
the upstream processing runs. A shard is a run of whole temporal patch groups,
and upstream processes each shard as an ordinary video item, with its own
mm_hash, placeholder range and encoder cache entry.

The result is the same as for the unsplit video:

- The prompt token ids do not change. The expanded prompt already holds a
  timestamp and vision start/end markers for each temporal patch group, and the
  shard boundaries fall between groups.
- The M-RoPE positions do not change, because they depend only on the token ids
  and on the frame size.
- The pixels do not change. Qwen3-VL picks the frame size from the frame count
  of the item, so a short shard can get a larger frame than the whole video.
  When that occurs, the frames are resized to the size of the whole video with
  the processor's own resize, and the processor then keeps that size.

A video is not split, and it keeps the upstream behavior, when the processor
samples the frames itself, when video pruning is on, when
``cap_pixels_per_frame`` is set, or when a shard cannot keep the frame size.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.multimodal.parse import MultiModalDataItems, VideoProcessorItems
from vllm.multimodal.processing.inputs import ProcessorInputs
from vllm.multimodal.processing.processor import iter_token_matches

from vllm_neuron.model.qwen3_vl.utils.vision_block_packing import (
    max_temporal_patch_groups_per_run,
    select_vision_block_size,
)
from vllm_neuron.utils.video_sharding import VideoShardConfig, get_video_shard_config

logger = logging.getLogger(__name__)

_LOGGED_SKIP_REASONS: set[str] = set()


def _warn_resize_fallback(exc: Exception) -> None:
    """Log one time that the frame resize uses torchvision, not transformers."""
    reason = f"resize: {exc}"
    if reason not in _LOGGED_SKIP_REASONS:
        _LOGGED_SKIP_REASONS.add(reason)
        logger.warning(
            "Long-video sharding: the transformers resize call failed (%s). "
            "Resize the frames with torchvision. The shard pixels can differ "
            "slightly from the unsplit video.",
            exc,
        )


def _log_skip_once(reason: str) -> None:
    """Log one reason to keep a video unsplit, one time per process."""
    if reason not in _LOGGED_SKIP_REASONS:
        _LOGGED_SKIP_REASONS.add(reason)
        logger.warning("Long-video sharding: video not split: %s", reason)


def plan_shard_frame_ranges(
    num_frames: int,
    groups_per_shard: int,
    temporal_patch_size: int = 2,
) -> list[tuple[int, int]]:
    """Split a video's frames into shards of whole temporal patch groups.

    Every boundary falls on a multiple of ``temporal_patch_size``, so each
    group stays whole. Only the last shard can have an odd frame count. The
    unsplit video pads that last group with its last frame, so the caller
    must pad the last shard in the same way. A shard of one frame needs this
    padding, because the processor rejects a video of one frame.

    Args:
        num_frames: Frames in the video.
        groups_per_shard: Temporal patch groups in each full shard.
        temporal_patch_size: Frames in one temporal patch group.

    Returns:
        ``[(start, end), ...]`` frame ranges that cover ``[0, num_frames)``. One
        range means that the video is not split.

    Raises:
        ValueError: If ``groups_per_shard`` is not positive.

    Example:
        >>> plan_shard_frame_ranges(10, 2)
        [(0, 4), (4, 8), (8, 10)]
        >>> plan_shard_frame_ranges(9, 2)
        [(0, 4), (4, 8), (8, 9)]
    """
    if groups_per_shard < 1:
        raise ValueError(f"groups_per_shard must be positive, got {groups_per_shard}")
    frames_per_shard = groups_per_shard * temporal_patch_size
    return [
        (start, min(start + frames_per_shard, num_frames))
        for start in range(0, num_frames, frames_per_shard)
    ]


class NeuronQwen3VLProcessingInfo(Qwen3VLProcessingInfo):
    """Qwen3-VL processing info whose item limits are the largest bucket.

    The largest image or video item sets the encoder cache size and the
    encoder compute budget in every process (``MultiModalBudget``). The
    upstream limits grow with the pixel budget (``size`` in
    ``mm_processor_kwargs``), so a long-video engine reserves a very large
    cache. A long-video server must raise ``size`` to keep the
    frame size, and ``size`` applies to images too.

    With sharding, an item larger than the largest bucket cannot occur: a long
    video becomes shards, and request validation rejects a larger image or an
    unsplit video. So both limits are the largest bucket. Without sharding,
    the upstream values apply.
    """

    def get_max_image_tokens(self) -> int:
        """Return the most embeddings that one image item can produce.

        Returns:
            The upstream limit, capped at the largest bucket when sharding is
            on.

        Example:
            >>> info.get_max_image_tokens()  # doctest: +SKIP
            7680
        """
        tokens = super().get_max_image_tokens()
        config = get_video_shard_config()
        if config is None:
            return tokens
        return min(tokens, config.max_item_embeds)

    def get_max_video_tokens(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> int:
        """Return the most embeddings that one video item can produce.

        Args:
            seq_len: The maximum model length.
            mm_counts: The item count limit for each modality.

        Returns:
            The upstream limit, capped at the largest bucket when sharding is
            on.

        Example:
            >>> info.get_max_video_tokens(245760, {"video": 1})  # doctest: +SKIP
            7680
        """
        tokens = super().get_max_video_tokens(seq_len, mm_counts)
        config = get_video_shard_config()
        if config is None:
            return tokens
        return min(tokens, config.max_item_embeds)


@dataclasses.dataclass
class _VideoShardPlan:
    """The shards of one video item."""

    frames: Any  # the (possibly resized) frames, sliced per range
    metadata: dict[str, Any]
    ranges: list[tuple[int, int]]
    temporal: int  # frames in one temporal patch group


class NeuronQwen3VLMultiModalProcessor(Qwen3VLMultiModalProcessor):
    """Qwen3-VL processor that splits each long video into shards before processing."""

    def apply(self, inputs: ProcessorInputs, timing_ctx: Any):
        """Shard the long videos of a request, then run the upstream processing.

        Args:
            inputs: The processor inputs of one request.
            timing_ctx: The upstream timing context.

        Returns:
            The upstream ``MultiModalInput`` for the (possibly) sharded inputs.

        Example:
            >>> processor.apply(inputs, timing_ctx)  # doctest: +SKIP
        """
        config = get_video_shard_config()
        if config is not None:
            sharded = self._shard_videos(inputs, config)
            if sharded is not None:
                inputs = sharded
        return super().apply(inputs, timing_ctx)

    # ── planning ───────────────────────────────────────────────────────

    def _video_target(self, hf_kwargs: Mapping[str, object]) -> list[int]:
        """Token ids of one video placeholder in the prompt before expansion."""
        hf_config = self.info.get_hf_config()
        if self._expands_only_video_token(self.info.get_hf_processor(**hf_kwargs)):
            return [hf_config.video_token_id]
        return [
            hf_config.vision_start_token_id,
            hf_config.video_token_id,
            hf_config.vision_end_token_id,
        ]

    def _frame_size(
        self,
        width: int,
        height: int,
        num_frames: int,
        hf_kwargs: Mapping[str, object],
    ) -> tuple[int, int]:
        """Frame size (height, width) that the processor gives this frame count."""
        size, _ = self.info._get_vision_info(
            image_width=width,
            image_height=height,
            num_frames=num_frames,
            image_processor=self.info.get_video_processor(),
            mm_kwargs=hf_kwargs,
        )
        return size.height, size.width

    def _plan_video(
        self,
        frames: Any,
        metadata: dict[str, Any] | None,
        hf_kwargs: Mapping[str, object],
        config: VideoShardConfig,
    ) -> _VideoShardPlan | None:
        """Plan the shards of one video, or return None to keep it unsplit."""
        if metadata is None or "frames_indices" not in metadata:
            _log_skip_once("the video has no frame metadata")
            return None
        if metadata.get("do_sample_frames"):
            _log_skip_once("the processor samples the frames (do_sample_frames)")
            return None
        if not (
            isinstance(frames, (np.ndarray, torch.Tensor))
            and frames.ndim == 4
            and frames.shape[-1] == 3
        ):
            _log_skip_once("the frames are not a [T, H, W, 3] array")
            return None
        num_frames, height, width = (int(d) for d in frames.shape[:3])
        if len(metadata["frames_indices"]) != num_frames:
            _log_skip_once("frames_indices does not match the frame count")
            return None

        video_processor = self.info.get_video_processor()
        temporal = int(video_processor.temporal_patch_size)
        patch = int(self.info.get_hf_config().vision_config.patch_size)
        target = self._frame_size(width, height, num_frames, hf_kwargs)
        group_tokens = (target[0] // patch) * (target[1] // patch)
        num_groups = math.ceil(num_frames / temporal)
        if group_tokens > max(config.attention_block_sizes):
            # The encoder cannot run such a frame at all. Keep the video
            # unsplit, so that request validation gives the error.
            return None
        # Use the packer limit, not the raw token count: a group that does not
        # tile the attention block leaves unused space in its block. A shard
        # fills the largest graph of the block size that holds one group.
        block_sizes = list(config.attention_block_sizes)
        shard_bucket = config.shard_bucket_for(
            select_vision_block_size([group_tokens], block_sizes)
        )
        groups_per_shard = max_temporal_patch_groups_per_run(
            group_tokens, shard_bucket, block_sizes, dp_size=config.dp_size
        )
        if groups_per_shard < 1:
            _log_skip_once(
                f"one temporal patch group ({group_tokens} raw tokens) does not fit "
                f"the shard bucket ({shard_bucket})"
            )
            return None
        if num_groups <= groups_per_shard:
            return None  # fits one shard: nothing to do
        ranges = plan_shard_frame_ranges(num_frames, groups_per_shard, temporal)
        if len(ranges) < 2:
            return None

        # The processor sees a one-frame shard after _pad_shard pads it.
        lengths = sorted({max(end - start, temporal) for start, end in ranges})
        natural = {n: self._frame_size(width, height, n, hf_kwargs) for n in lengths}
        if any(size != target for size in natural.values()):
            # A shorter shard gets a larger frame. Resize to the whole-video size
            # first, and confirm that the processor then keeps that size.
            for n in lengths:
                if self._frame_size(target[1], target[0], n, hf_kwargs) != target:
                    _log_skip_once(
                        f"a shard of {n} frames cannot keep the frame size {target}"
                    )
                    return None
            frames = _resize_frames_like_processor(frames, target, video_processor)
        return _VideoShardPlan(
            frames=frames, metadata=metadata, ranges=ranges, temporal=temporal
        )

    def _shard_videos(
        self,
        inputs: ProcessorInputs,
        config: VideoShardConfig,
    ) -> ProcessorInputs | None:
        """Return inputs with each long video replaced by its shards, or None."""
        items = inputs.mm_data_items
        if "video" not in items:
            return None
        videos = items["video"]
        if not isinstance(videos, VideoProcessorItems):
            return None
        hf_kwargs = inputs.hf_processor_mm_kwargs
        if self.info.ctx.get_mm_config().get_video_pruning_spec() is not None:
            _log_skip_once("video pruning is on")
            return None
        merged = self.info._merge_and_resolve_mm_processor_kwargs(hf_kwargs)
        # A key that the HF video processor declares moves into videos_kwargs.
        # Another key stays at the top level.
        video_kwargs = {
            key: value
            for key, value in merged.items()
            if key not in ("images_kwargs", "videos_kwargs")
        }
        video_kwargs.update(merged.get("videos_kwargs") or {})
        if video_kwargs.get("do_sample_frames"):
            _log_skip_once("the request asks the processor to sample frames")
            return None
        video_processor = self.info.get_video_processor()
        if video_kwargs.get(
            "cap_pixels_per_frame",
            getattr(video_processor, "cap_pixels_per_frame", None),
        ):
            # The frame size then depends on the frame count in a way that
            # _get_vision_info does not model, so a shard can change it.
            _log_skip_once("cap_pixels_per_frame is set")
            return None

        plans: list[_VideoShardPlan | None] = []
        for idx in range(videos.get_count()):
            if videos.data[idx] is None:
                plans.append(None)  # uuid-only item: nothing to split
                continue
            frames, metadata = videos.get(idx)
            plans.append(self._plan_video(frames, metadata, hf_kwargs, config))
        if not any(plans):
            return None

        target = self._video_target(hf_kwargs)
        matches = list(iter_token_matches(inputs.prompt, target))
        if len(matches) != videos.get_count():
            _log_skip_once(
                f"the prompt has {len(matches)} video placeholders for "
                f"{videos.get_count()} videos"
            )
            return None

        old_uuids = list((inputs.mm_uuid_items or {}).get("video") or [])
        if len(old_uuids) != videos.get_count():
            old_uuids = [None] * videos.get_count()
        parent_hashes = self._parent_hashes(inputs, videos, plans, old_uuids)

        metadata_list = videos.metadata if isinstance(videos.metadata, list) else None
        new_data: list[Any] = []
        new_metadata: list[dict[str, Any] | None] = []
        new_uuids: list[str | None] = []
        counts: list[int] = []
        for idx, plan in enumerate(plans):
            if plan is None:
                new_data.append(videos.data[idx])
                new_metadata.append(metadata_list[idx] if metadata_list else None)
                new_uuids.append(old_uuids[idx])
                counts.append(1)
                continue
            num_frames = int(plan.frames.shape[0])
            indices = list(plan.metadata["frames_indices"])
            for start, end in plan.ranges:
                shard_frames, shard_indices = _pad_shard(
                    plan.frames[start:end], indices[start:end], plan.temporal
                )
                shard_metadata = {
                    **plan.metadata,
                    "frames_indices": shard_indices,
                    "do_sample_frames": False,
                }
                new_data.append((shard_frames, shard_metadata))
                new_metadata.append(shard_metadata)
                new_uuids.append(f"{parent_hashes[idx]}:{start}-{end}/{num_frames}")
            counts.append(len(plan.ranges))
            logger.info(
                "Long-video sharding: %d frames -> %d shards (%d temporal patch "
                "groups per shard, shard bucket %d)",
                num_frames,
                len(plan.ranges),
                math.ceil((plan.ranges[0][1] - plan.ranges[0][0]) / plan.temporal),
                config.shard_bucket,
            )

        prompt: list[int] = []
        cursor = 0
        for match, count in zip(matches, counts, strict=True):
            prompt.extend(inputs.prompt[cursor : match.start_idx])
            prompt.extend(target * count)
            cursor = match.end_idx
        prompt.extend(inputs.prompt[cursor:])

        new_items = MultiModalDataItems(dict(items))
        new_items["video"] = VideoProcessorItems(new_data, metadata=new_metadata)
        new_uuid_items = dict(inputs.mm_uuid_items or {})
        new_uuid_items["video"] = new_uuids
        return dataclasses.replace(
            inputs,
            prompt=prompt,
            mm_data_items=new_items,
            mm_uuid_items=new_uuid_items,
            hf_processor_mm_kwargs=_expand_per_item_kwargs(hf_kwargs, counts, merged),
        )

    def _parent_hashes(
        self,
        inputs: ProcessorInputs,
        videos: VideoProcessorItems,
        plans: Sequence[_VideoShardPlan | None],
        old_uuids: Sequence[str | None],
    ) -> dict[int, str]:
        """Hash each video that is split, with the upstream hash function."""
        split = [idx for idx, plan in enumerate(plans) if plan is not None]
        metadata_list = videos.metadata if isinstance(videos.metadata, list) else None
        parents = ProcessorInputs(
            prompt=[],
            mm_data_items=MultiModalDataItems(
                {
                    "video": VideoProcessorItems(
                        [videos.data[idx] for idx in split],
                        metadata=(
                            [metadata_list[idx] for idx in split]
                            if metadata_list
                            else None
                        ),
                    )
                }
            ),
            mm_uuid_items={"video": [old_uuids[idx] for idx in split]},
            hf_processor_mm_kwargs=inputs.hf_processor_mm_kwargs,
            media_io_kwargs=inputs.media_io_kwargs,
        )
        hashes = parents.get_mm_hashes(
            self.info.model_id,
            self.info.ctx.get_mm_config().mm_hasher_algorithm,
        )["video"]
        return dict(zip(split, hashes, strict=True))


def _pad_shard(
    frames: Any,
    indices: list[int],
    temporal: int,
) -> tuple[Any, list[int]]:
    """Pad a shard of one frame to one whole temporal patch group.

    The processor rejects a video that has fewer frames than one group. The
    unsplit video pads its last group with copies of its last frame, and the
    timestamps with copies of the last frame index. This function makes the
    same copies, so the shard gets the same pixels and the same timestamp.
    Longer shards keep their frames, because the processor pads them itself.
    """
    pad = temporal - len(indices)
    if pad <= 0:
        return frames, indices
    last = frames[-1:]
    if isinstance(frames, np.ndarray):
        frames = np.concatenate([frames] + [last] * pad, axis=0)
    else:
        frames = torch.cat([frames] + [last] * pad, dim=0)
    return frames, indices + [indices[-1]] * pad


def _expand_per_item_kwargs(
    hf_kwargs: Mapping[str, object],
    counts: Sequence[int],
    merged: Mapping[str, object],
) -> Mapping[str, object]:
    """Repeat each per-video value (``fps``, ``num_frames`` lists) once per shard.

    ``merged`` is the result of the merge of the server and the request kwargs.
    A per-video list can come from either side, at the top level or in
    ``videos_kwargs``. The processor reads a list from ``videos_kwargs`` of the
    merged kwargs. A request ``videos_kwargs`` replaces the server one, so the
    request gets the whole merged scope with the expanded lists, and a top-level
    list of the same key is removed. A top-level list that no scope takes is
    expanded in place.

    Args:
        hf_kwargs: The request kwargs.
        counts: The shards of each video, in video order.
        merged: The merged kwargs (``_merge_and_resolve_mm_processor_kwargs``).

    Returns:
        The request kwargs with one list entry for each shard.
    """

    def per_video(value: object) -> bool:
        return isinstance(value, (list, tuple)) and len(value) == len(counts)

    def expand(values: Sequence[object]) -> list[object]:
        return [v for v, count in zip(values, counts) for _ in range(count)]

    out = dict(hf_kwargs)
    raw_scope = merged.get("videos_kwargs")
    scope = dict(raw_scope) if isinstance(raw_scope, Mapping) else {}
    scope_changed = False
    for key in ("fps", "num_frames"):
        if per_video(scope.get(key)):
            scope[key] = expand(scope[key])
            out.pop(key, None)
            scope_changed = True
        elif per_video(out.get(key)):
            out[key] = expand(out[key])
    if scope_changed:
        out["videos_kwargs"] = scope
    return out


def _resize_frames_like_processor(
    frames: Any,
    size: tuple[int, int],
    video_processor: Any,
) -> Any:
    """Resize [T, H, W, C] uint8 frames to (height, width) as the processor does.

    The processor resizes a [B, T, C, H, W] uint8 tensor with its base class
    ``resize`` (BICUBIC with antialias). This function makes the same call, so
    each frame gets the same pixels that the unsplit video would get.

    Args:
        frames: The frames, as a numpy array or a torch tensor.
        size: The target (height, width).
        video_processor: The HF Qwen3-VL video processor.

    Returns:
        The resized frames, in the same type and layout as ``frames``.
    """
    is_numpy = isinstance(frames, np.ndarray)
    video = torch.from_numpy(np.ascontiguousarray(frames)) if is_numpy else frames
    video = video.permute(0, 3, 1, 2).contiguous().unsqueeze(0)  # [1, T, C, H, W]
    try:
        from transformers.image_utils import SizeDict
        from transformers.video_processing_utils import BaseVideoProcessor

        resized = BaseVideoProcessor.resize(
            video_processor,
            image=video,
            size=SizeDict(height=size[0], width=size[1]),
            resample=video_processor.resample,
        )
    except (ImportError, TypeError) as exc:
        # A transformers version without this resize signature.
        _warn_resize_fallback(exc)
        from torchvision.transforms.v2 import InterpolationMode
        from torchvision.transforms.v2 import functional as tvF

        resized = tvF.resize(
            video,
            list(size),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
    resized = resized.squeeze(0).permute(0, 2, 3, 1).contiguous()
    return resized.numpy() if is_numpy else resized


def install_neuron_processor(model_cls: type) -> None:
    """Make ``model_cls`` use the sharding processor and processing info.

    Args:
        model_cls: A Qwen3-VL model class (the upstream class or the Neuron one).

    Example:
        >>> install_neuron_processor(Qwen3VLForConditionalGeneration)  # doctest: +SKIP
    """
    from vllm.model_executor.models.qwen3_vl import Qwen3VLDummyInputsBuilder
    from vllm.multimodal.registry import _ProcessorFactories

    current = model_cls.__dict__.get("_processor_factory")
    if current is not None and current.processor is NeuronQwen3VLMultiModalProcessor:
        return
    model_cls._processor_factory = _ProcessorFactories(
        info=NeuronQwen3VLProcessingInfo,
        dummy_inputs=Qwen3VLDummyInputsBuilder,
        processor=NeuronQwen3VLMultiModalProcessor,
    )
