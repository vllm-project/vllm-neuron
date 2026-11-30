#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Plan and compare Qwen3-VL vision attention block buckets for a video workload.

Use this tool to choose ``encoder_graph_shapes`` for a workload that mixes
image resolutions, and to predict the gain against one static block size.

A deployment must hold its largest frame in one attention block, so one block
size forces the largest block on every request. Several block sizes let each
request use the smallest block that holds its frames. This tool reports the
cost of both.

The tool reuses the production packing primitives (``ffd_pack_images`` and
``compiled_block_count``), so its block counts match the server. Neither
primitive imports torch, so this tool runs without the Neuron runtime.

Cost model
----------
The vision tower cost has two terms for each padded token and each layer:

- Linear (patch embed, QKV, O, MLP): ``4*d^2 + 2*d*I`` MACs. It does not
  depend on the block size.
- Attention (QK^T and PV): ``2*B*d`` MACs, where ``B`` is the block size. It
  grows with the block size, because a block computes every tile of a
  ``B x B`` matrix.

So the attention term alone is linear in the block size, and the linear term
only pays for padding. At ``B`` 1024 attention is about 13% of the tower, and
at ``B`` 8192 it is about 55%. A cost ratio is therefore smaller than the
ratio of the block sizes.

The model counts MACs. It does not model the achieved MFU, which falls with a
small block and with a head dimension of 72 (72 of 128 PE rows). Use it to
rank the candidate ladders, and measure the chosen ladder on the device.

Usage::

    # Your own workload. One request holds one resolution, so a share is a
    # fraction of the requests.
    python -m vllm_neuron.model.qwen3_vl.tools.vision_bucket_planner \\
        --mix 1920x1080:0.25,1280x720:0.25,640x360:0.5 --frames 600 --sweep

    # One resolution, and the cheapest ladder for it.
    python -m vllm_neuron.model.qwen3_vl.tools.vision_bucket_planner --mix 512x512 --frames 600 --sweep

    # The built-in workloads of the block-bucket comparison.
    python -m vllm_neuron.model.qwen3_vl.tools.vision_bucket_planner --workload U10 V3 --dp-size 16 --static-block 8192 --sweep

Set ``--dp-size`` to the vision DP degree of the target server, because it
changes the answer.

The module form needs the installed package, and it then uses the server's own
packing code. On a host with no Neuron runtime, run the file instead and the
tool falls back to its mirrors of that code:

    python vllm_neuron/model/qwen3_vl/tools/vision_bucket_planner.py --mix 512x512 --frames 600
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from dataclasses import dataclass, field
from typing import NamedTuple
from pathlib import Path

# The repository root, when this file runs from a checkout rather than a wheel.
REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_module(relative_path: str, name: str):
    """Import one repository file directly, without the package __init__.

    ``vllm_neuron/__init__.py`` imports the Neuron runtime, and a host that
    only plans a deployment does not have it. This loads one file from its
    path instead, so the fallback still runs production code. Register the
    module in ``sys.modules`` first, because ``dataclass`` reads the module of
    the class it decorates.
    """
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _production():
    """Return the production packing module, or None.

    An installed wheel has the Neuron runtime, so the tool uses the server's
    own ``vision_block_packing`` and cannot disagree with it. A planning host
    may have neither torch nor torchvision, and then this returns None and the
    tool uses the mirrors below. ``test_vision_bucket_planner.py`` asserts that
    each mirror agrees with its production counterpart.
    """
    try:
        from vllm_neuron.model.qwen3_vl.utils import vision_block_packing

        return vision_block_packing
    except Exception:
        return None


PRODUCTION = _production()


def _production_ffd_pack_images():
    """Return the production FFD packer.

    This is the algorithm that decides the block count, so the tool must not
    have its own copy. ``ffd_packing`` imports no model code, so it loads on a
    planning host too.
    """
    try:
        from vllm_neuron.utils.ffd_packing import ffd_pack_images

        return ffd_pack_images
    except Exception:
        return _load_module(
            "vllm_neuron/utils/ffd_packing.py", "_planner_ffd_packing"
        ).ffd_pack_images


ffd_pack_images = _production_ffd_pack_images()


def compiled_block_count(bucket: int, block_size: int, dp_size: int = 1) -> int:
    """Return the attention block count of the encoder graph for one bucket.

    This repeats ``neuron_config.compiled_block_count``, which is the source of
    truth. That module needs Python 3.10, and this tool also runs on an older
    host. ``test_vision_bucket_planner.py`` asserts that the two agree.

    Example:
        >>> compiled_block_count(30720, 8192), compiled_block_count(30720, 8192, 16)
        (4, 16)
    """
    return math.ceil(math.ceil(bucket / block_size) / dp_size) * dp_size


# ---------------------------------------------------------------------------
# Qwen3-VL vision tower geometry (vision_config of the 8B and the 32B)
# ---------------------------------------------------------------------------

DEPTH = 27
HIDDEN = 1152
INTERMEDIATE = 4304
NUM_HEADS = 16
PATCH_SIZE = 16
SPATIAL_MERGE_SIZE = 2
TEMPORAL_PATCH_SIZE = 2
MERGE_FACTOR = SPATIAL_MERGE_SIZE**2
# smart_resize rounds each side to a multiple of patch_size * spatial_merge_size.
RESIZE_FACTOR = PATCH_SIZE * SPATIAL_MERGE_SIZE

# MACs for each padded token and each layer, for the layers that do not depend
# on the block size.
LINEAR_MACS_PER_TOKEN_PER_LAYER = 4 * HIDDEN**2 + 2 * HIDDEN * INTERMEDIATE

# The vision encoder pads the attention sequence to this alignment
# (``_ATTN_SEQ_ALIGN`` in model_common.py), so a block size that is not a
# multiple of it wastes the remainder.
ATTN_SEQ_ALIGN = 128

# One prefill step of embeds, in raw tokens. The long-video recipe sizes a
# shard to hold at least this much (max_num_batched_tokens x merge factor).
PREFILL_STEP_EMBEDS = 8192
PREFILL_STEP_RAW = PREFILL_STEP_EMBEDS * MERGE_FACTOR

# The largest max_model_len that the long-video recipe validates (the 1-hour
# row of docs/model-recipes/qwen3-vl.md). A workload above it needs a lower
# frame rate, or a max_pixels cap that shrinks the largest frames.
MAX_PRACTICAL_CONTEXT = 245_760


def attention_macs_per_token_per_layer(block_size: int) -> int:
    """Return the attention MACs for each padded token and each layer.

    A block computes a full ``block_size x block_size`` score matrix for QK^T
    and for PV, so the cost for each token is ``2 * block_size * hidden``.

    Example:
        >>> attention_macs_per_token_per_layer(1024)
        2359296
    """
    return 2 * block_size * HIDDEN


def smart_resize(height: int, width: int) -> tuple[int, int]:
    """Return the height and width that the processor resizes a frame to.

    Each side rounds to the nearest multiple of ``RESIZE_FACTOR``.

    Example:
        >>> smart_resize(1080, 1920)
        (1088, 1920)
        >>> smart_resize(512, 512)
        (512, 512)
    """
    rounded = tuple(
        max(RESIZE_FACTOR, round(side / RESIZE_FACTOR) * RESIZE_FACTOR)
        for side in (height, width)
    )
    return rounded[0], rounded[1]


def frame_raw_tokens(height: int, width: int) -> int:
    """Return the raw (pre-merge) vision tokens of one temporal patch group.

    A temporal patch group covers ``TEMPORAL_PATCH_SIZE`` frames in time and
    has the spatial tokens of one frame, so this is ``grid_h * grid_w``.

    Example:
        >>> frame_raw_tokens(512, 512)
        1024
        >>> frame_raw_tokens(1080, 1920)
        8160
    """
    resized_h, resized_w = smart_resize(height, width)
    return (resized_h // PATCH_SIZE) * (resized_w // PATCH_SIZE)


def smallest_block_for(raw_tokens: int) -> int:
    """Return the smallest ``ATTN_SEQ_ALIGN`` multiple that holds one group.

    Example:
        >>> smallest_block_for(8160)
        8192
        >>> smallest_block_for(1024)
        1024
    """
    return math.ceil(raw_tokens / ATTN_SEQ_ALIGN) * ATTN_SEQ_ALIGN


def select_block_size(tokens_per_item: list[int], block_sizes: list[int]) -> int:
    """Return the smallest compiled block size that holds the largest item.

    This mirrors ``vision_block_packing.select_vision_block_size``, which is
    the source of truth. That module imports torch, and this tool runs without
    it. ``test_vision_bucket_planner.py`` asserts that the two agree.

    Raises:
        ValueError: If the largest item exceeds the largest block size.

    Example:
        >>> select_block_size([1024, 1024], [1024, 8192])
        1024
    """
    if PRODUCTION is not None:
        return PRODUCTION.select_vision_block_size(tokens_per_item, sorted(block_sizes))
    largest = max(tokens_per_item)
    for block_size in sorted(block_sizes):
        if largest <= block_size:
            return block_size
    # Mirror the wording of select_vision_block_size, so a caller reads the
    # same diagnosis whether or not the production module is importable.
    raise ValueError(
        f"A vision item has {largest} tokens, more than the largest encoder "
        f"attention block size ({max(block_sizes)}). An image or a video frame "
        "must fit in one block so that its attention is complete. Add a graph "
        "with a larger block to encoder_graph_shapes, or reduce max_pixels."
    )


# ---------------------------------------------------------------------------
# Workload definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MediaItem:
    """One media kind of a workload: a frame size, a frame count and a share.

    One entry is **one media item of one request**. ``frames`` 1 is an image,
    because the server packs an image as a single item of ``grid_h * grid_w``
    tokens. A video of F frames is ``ceil(F / 2)`` such items, because
    ``temporal_patch_size`` is 2. So one mix can hold image and video entries
    together, and the cost model does not change.

    ``share`` is a fraction of the **requests**, not of the frames of one
    video: a request draws one entry.
    """

    name: str
    height: int
    width: int
    share: float
    frames: int = 1

    @property
    def raw_tokens(self) -> int:
        """Raw tokens of one temporal patch group at this frame size."""
        return frame_raw_tokens(self.height, self.width)

    @property
    def groups(self) -> int:
        """Temporal patch groups of one request of this kind.

        Example:
            >>> MediaItem("512x512", 512, 512, 1.0, frames=1).groups
            1
            >>> MediaItem("512x512", 512, 512, 1.0, frames=600).groups
            300
        """
        return math.ceil(self.frames / TEMPORAL_PATCH_SIZE)

    @property
    def merged_tokens(self) -> int:
        """Embed tokens of one request of this kind."""
        return self.groups * self.raw_tokens // MERGE_FACTOR

    @property
    def is_image(self) -> bool:
        """True when this entry is one image rather than a video."""
        return self.frames <= 1

    @property
    def label(self) -> str:
        """Short description, for a report.

        Example:
            >>> MediaItem("512x512", 512, 512, 1.0).label
            '512x512 image'
            >>> MediaItem("512x512", 512, 512, 1.0, frames=600).label
            '512x512 x600f'
        """
        return f"{self.name} image" if self.is_image else f"{self.name} x{self.frames}f"


# ``Resolution`` was the old name, when every entry of a workload shared one
# frame count. Keep it as an alias, so a caller that names it still works.
Resolution = MediaItem


@dataclass(frozen=True)
class Workload:
    """One target workload: a mix of media items.

    Each entry carries its own frame count, so a mix can hold image and video
    entries together. A request draws one entry.
    """

    name: str
    label: str
    mix_name: str
    resolutions: tuple[MediaItem, ...]

    @property
    def items(self) -> tuple[MediaItem, ...]:
        """The media items of this workload."""
        return self.resolutions

    @property
    def frames(self) -> int:
        """Frames of the largest video entry, or 1 for images only.

        A report prints one number for a workload, and the largest video is
        the one that sets the context.
        """
        return max(item.frames for item in self.resolutions)

    @property
    def groups(self) -> int:
        """Temporal patch groups of the largest entry.

        Every entry has its own ``groups``. This is the largest, which is the
        one that sizes the context.
        """
        return max(item.groups for item in self.resolutions)

    def merged_tokens(self, resolution: MediaItem) -> int:
        """Embed tokens of one request of this entry."""
        return resolution.merged_tokens

    @property
    def mean_merged_tokens(self) -> float:
        """Share-weighted embed tokens of one request."""
        return sum(r.share * r.merged_tokens for r in self.resolutions)

    @property
    def spread(self) -> float:
        """Ratio of the largest to the smallest frame in the mix."""
        sizes = [r.raw_tokens for r in self.resolutions]
        return max(sizes) / min(sizes)

    @property
    def max_merged_tokens(self) -> int:
        """Embed tokens of the largest request of the mix.

        The scheduler admits a request by ``max_model_len``, so the largest
        entry of the mix sets the context that the server needs. The mean does
        not, because one request draws one entry.
        """
        return max(r.merged_tokens for r in self.resolutions)


def media_mix(frames: int, *entries: tuple[int, int, float]) -> tuple[MediaItem, ...]:
    """Build a mix whose entries share one frame count.

    Args:
        frames: Frames of each entry. 1 gives images.
        entries: ``(height, width, share)`` for each entry.

    Returns:
        The media items.

    Example:
        >>> [i.label for i in media_mix(600, (512, 512, 1.0))]
        ['512x512 x600f']
    """
    return tuple(
        MediaItem(f"{width}x{height}", height, width, share, frames=frames)
        for height, width, share in entries
    )


# The resolution mixes, as ``(height, width, share)``. A share is a fraction
# of the requests. ``media_mix`` stamps the frame count of each workload onto
# them, so the same mix serves the 10-minute and the 1-hour rows.
MIX_A = ((512, 512, 1.0),)
MIX_B = ((512, 512, 0.5), (480, 640, 0.5))
MIX_C = ((720, 1280, 0.1), (384, 384, 0.9))
MIX_D = (
    (1080, 1920, 0.25),
    (720, 1280, 0.25),
    (360, 640, 0.25),
    (256, 256, 0.25),
)

# 10-minute video at 1 fps and 1-hour video at 0.25 fps.
FRAMES_10MIN = 600
FRAMES_1HOUR = 900

WORKLOADS: tuple[Workload, ...] = (
    Workload("U10", "10-min", "A", media_mix(FRAMES_10MIN, *MIX_A)),
    Workload("V1", "10-min", "B", media_mix(FRAMES_10MIN, *MIX_B)),
    Workload("V2", "10-min", "C", media_mix(FRAMES_10MIN, *MIX_C)),
    Workload("V3", "10-min", "D", media_mix(FRAMES_10MIN, *MIX_D)),
    Workload("U60", "1-hour", "A", media_mix(FRAMES_1HOUR, *MIX_A)),
    Workload("V4", "1-hour", "B", media_mix(FRAMES_1HOUR, *MIX_B)),
    Workload("V5", "1-hour", "C", media_mix(FRAMES_1HOUR, *MIX_C)),
    Workload("V6", "1-hour", "D", media_mix(FRAMES_1HOUR, *MIX_D)),
)

WORKLOADS_BY_NAME = {w.name: w for w in WORKLOADS}


def parse_mix(spec: str, default_frames: int = 1) -> tuple[MediaItem, ...]:
    """Parse a mix of media items from the command line.

    Each entry is ``WxH`` or ``FramesxWxH``, with an optional ``:share``.
    Two numbers give a frame size and the entry takes ``default_frames``;
    three give the frames first, so one mix can hold image and video entries
    together. ``Frames`` 1 is an image.

    A share may be left out, and then every entry without one takes an equal
    part of what is left. A share is a fraction of the **requests**, because a
    request draws one entry.

    Args:
        spec: For example ``600x1920x1080:0.25,1x512x512:0.75`` for a mix of
            10-minute 1080p videos and 512x512 images, or ``1920x1080,640x360``
            for two frame sizes at ``default_frames``.
        default_frames: Frames of an entry that gives only ``WxH``.

    Returns:
        The media items, with shares that sum to 1.

    Raises:
        ValueError: If an entry is malformed, or the shares exceed 1.

    Example:
        >>> [(i.label, i.share) for i in parse_mix("512x512", 600)]
        [('512x512 x600f', 1.0)]
        >>> [i.label for i in parse_mix("600x1920x1080:0.25,1x512x512:0.75")]
        ['1920x1080 x600f', '512x512 image']
        >>> [(i.label, i.share) for i in parse_mix("1920x1080,256x256", 1)]
        [('1920x1080 image', 0.5), ('256x256 image', 0.5)]
    """
    entries: list[tuple[int, int, int, float | None]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        geometry, _, share = part.partition(":")
        numbers = geometry.strip().lower().split("x")
        try:
            values = [int(n) for n in numbers]
        except ValueError:
            raise ValueError(
                f"Cannot read the entry {part!r}. Write it as WxH or FramesxWxH, "
                "with an optional :share, for example 600x1920x1080:0.25."
            ) from None
        if len(values) == 2:
            frames, (w, h) = default_frames, values
        elif len(values) == 3:
            frames, w, h = values
        else:
            raise ValueError(
                f"The entry {part!r} has {len(values)} numbers. Write WxH or "
                "FramesxWxH."
            )
        if min(frames, w, h) < 1:
            raise ValueError(f"The entry {part!r} must have positive numbers.")
        entries.append((frames, w, h, float(share) if share else None))
    if not entries:
        raise ValueError("The mix is empty. Give one WxH entry or more.")

    given = sum(e[3] for e in entries if e[3] is not None)
    if given > 1.0 + 1e-9:
        raise ValueError(f"The shares of {spec!r} sum to {given}, more than 1.")
    blanks = [e for e in entries if e[3] is None]
    if blanks:
        each = (1.0 - given) / len(blanks)
        if each <= 0:
            raise ValueError(
                f"The shares of {spec!r} leave nothing for the {len(blanks)} "
                "entry or entries without one."
            )
    elif abs(given - 1.0) > 1e-6:
        raise ValueError(f"The shares of {spec!r} sum to {given}, not 1.")

    return tuple(
        MediaItem(f"{w}x{h}", h, w, share if share is not None else each, frames=frames)
        for frames, w, h, share in entries
    )


def workload_from_args(
    name: str, frames: int, mix: str, label: str = "custom"
) -> Workload:
    """Build one workload from command-line values.

    ``frames`` is the default for an entry of ``mix`` that gives only ``WxH``.
    An entry may give its own frame count as ``FramesxWxH``, so one workload
    can hold image and video entries.

    Example:
        >>> w = workload_from_args("mine", 600, "512x512")
        >>> w.groups, w.mean_merged_tokens
        (300, 76800.0)
        >>> w = workload_from_args("mixed", 600, "600x1920x1080:0.5,1x512x512:0.5")
        >>> [i.label for i in w.items]
        ['1920x1080 x600f', '512x512 image']
    """
    return Workload(
        name=name,
        label=label,
        mix_name=name,
        resolutions=parse_mix(mix, default_frames=frames),
    )


# ---------------------------------------------------------------------------
# Cost of one resolution under one graph list
# ---------------------------------------------------------------------------


class EncoderRun(NamedTuple):
    """One encoder run: a graph and the groups it carries.

    ``block_size`` and ``num_blocks`` are the compiled graph that the run
    uses, so the run costs the whole graph whether or not its groups fill it.
    """

    block_size: int
    num_blocks: int
    groups: int

    @property
    def padded_tokens(self) -> int:
        """Raw token slots that the graph holds."""
        return self.block_size * self.num_blocks

    @property
    def macs(self) -> int:
        """MACs of this run, for every layer of the tower."""
        per_token = LINEAR_MACS_PER_TOKEN_PER_LAYER
        per_token += attention_macs_per_token_per_layer(self.block_size)
        return self.padded_tokens * per_token * DEPTH


@dataclass
class ResolutionCost:
    """The packing result and the cost of one request at one resolution."""

    resolution: Resolution
    groups_per_shard: int
    shards: int
    runs: list[EncoderRun]
    real_tokens: int

    @property
    def block_sizes(self) -> list[int]:
        """The block sizes that the runs of this request use."""
        return sorted({run.block_size for run in self.runs})

    @property
    def block_size(self) -> int:
        """The largest block size that this request runs on.

        A request can use more than one size, because the server batches the
        shards that start in one prefill step into a single run and that run
        can need a larger block. This reports the largest, which is the one
        that sets the attention cost.
        """
        return max(run.block_size for run in self.runs)

    @property
    def padded_tokens(self) -> int:
        """Raw token slots that every run of this request holds."""
        return sum(run.padded_tokens for run in self.runs)

    @property
    def macs(self) -> int:
        """MACs of every run of this request."""
        return sum(run.macs for run in self.runs)

    @property
    def padding_overhead(self) -> float:
        """Padded tokens divided by real tokens."""
        return self.padded_tokens / self.real_tokens

    @property
    def attention_fraction(self) -> float:
        """Share of the MACs that attention uses, at the largest block."""
        attn = attention_macs_per_token_per_layer(self.block_size)
        return attn / (attn + LINEAR_MACS_PER_TOKEN_PER_LAYER)


def buckets_by_block_size(
    graph_shapes: list[tuple[int, int]],
) -> dict[int, list[int]]:
    """Return the compiled buckets of each block size, in raw tokens.

    Mirrors ``EncoderNeuronConfig.get_buckets_by_block_size``: a block size
    may use only the capacity of its own graphs.

    Example:
        >>> buckets_by_block_size([(1024, 8), (1024, 32), (8192, 8)])
        {1024: [8192, 32768], 8192: [65536]}
    """
    by_size: dict[int, list[int]] = {}
    for block_size, num_blocks in graph_shapes:
        by_size.setdefault(block_size, []).append(block_size * num_blocks)
    return {size: sorted(set(v)) for size, v in sorted(by_size.items())}


def select_bucket(
    total_tokens: int,
    buckets: list[int],
    block_size: int,
    dp_size: int,
    min_blocks: int,
) -> int:
    """Return the blocks of the smallest bucket that holds a run.

    Mirrors ``vision_block_packing.select_vision_bucket``: the bucket must
    hold the raw tokens and its compiled graph must have at least the blocks
    that the FFD packing uses.

    Raises:
        ValueError: If no bucket holds the run.

    Example:
        >>> select_bucket(8192, [8192, 32768], 1024, 8, 8)
        8
    """
    for bucket in sorted(buckets):
        if bucket >= total_tokens:
            blocks = compiled_block_count(bucket, block_size, dp_size)
            if blocks >= min_blocks:
                return blocks
    raise ValueError(
        f"No bucket of {sorted(buckets)} holds {total_tokens} raw tokens in "
        f"blocks of {block_size}."
    )


def pack_run(
    tokens_per_item: list[int],
    block_sizes: list[int],
    by_size: dict[int, list[int]],
    dp_size: int,
) -> tuple[int, int]:
    """Return the ``(block_size, num_blocks)`` of one encoder run.

    Mirrors ``vision_block_packing.pack_vision_run``. Start at the smallest
    block size that holds the largest item. If no bucket of that size holds
    the FFD packing, move to the next larger size. **This promotion is why a
    run of small frames can land on a large block.**

    Raises:
        ValueError: If no size holds the run.

    Example:
        >>> by = {1024: [8192, 32768], 3584: [57344]}
        >>> pack_run([880] * 8, [1024, 3584], by, 8)
        (1024, 8)
        >>> # 38 groups of 880 need 38 blocks of 1024, which no 1024 bucket
        >>> # has, so the run moves to the 3584 block.
        >>> pack_run([880] * 38, [1024, 3584], by, 8)
        (3584, 16)
    """
    if PRODUCTION is not None:
        _bucket, assignment = PRODUCTION.pack_vision_run(
            tokens_per_item,
            sorted(block_sizes),
            sorted({b for buckets in by_size.values() for b in buckets}),
            dp_size=dp_size,
            buckets_by_size=by_size,
        )
        return assignment.block_size, assignment.num_blocks
    first = select_block_size(tokens_per_item, block_sizes)
    sizes = [size for size in sorted(block_sizes) if size >= first]
    for size in sizes[:-1]:
        try:
            return size, _pack_at(tokens_per_item, size, by_size[size], dp_size)
        except ValueError:
            continue
    size = sizes[-1]
    return size, _pack_at(tokens_per_item, size, by_size[size], dp_size)


def _pack_at(
    tokens_per_item: list[int], block_size: int, buckets: list[int], dp_size: int
) -> int:
    """Return the blocks of the graph that holds this packing at one size."""
    packed = ffd_pack_images(tokens_per_item, block_size, len(tokens_per_item))
    used = sum(1 for items in packed.bins if items)
    return select_bucket(sum(tokens_per_item), buckets, block_size, dp_size, used)


def split_items(
    frames_per_item: list[list[int]],
    block_sizes: list[int],
    by_size: dict[int, list[int]],
    dp_size: int,
) -> list[list[int]]:
    """Split the items of one encoder step into runs that each fit one bucket.

    Mirrors ``vision_block_packing.split_items_for_bucket``.

    Example:
        >>> by = {1024: [2048]}
        >>> split_items([[600], [600], [600]], [1024], by, 1)
        [[0, 1], [2]]
    """

    if PRODUCTION is not None:
        return PRODUCTION.split_items_for_bucket(
            frames_per_item,
            sorted(block_sizes),
            sorted({b for buckets in by_size.values() for b in buckets}),
            dp_size=dp_size,
            buckets_by_size=by_size,
        )

    def fits(frames: list[int]) -> bool:
        try:
            pack_run(frames, block_sizes, by_size, dp_size)
        except ValueError:
            return False
        return True

    all_frames = [f for item in frames_per_item for f in item]
    if fits(all_frames):
        return [list(range(len(frames_per_item)))]
    runs: list[list[int]] = []
    run: list[int] = []
    run_frames: list[int] = []
    for idx, frames in enumerate(frames_per_item):
        candidate = run_frames + list(frames)
        if run and not fits(candidate):
            runs.append(run)
            run, candidate = [], list(frames)
        run.append(idx)
        run_frames = candidate
    runs.append(run)
    return runs


def groups_per_shard(
    group_tokens: int,
    block_sizes: list[int],
    by_size: dict[int, list[int]],
    dp_size: int,
) -> int:
    """Return the temporal patch groups that one video shard holds.

    Mirrors ``vision_block_packing.max_temporal_patch_groups_per_run``: a
    shard fills the largest bucket of the block size that its groups select.

    Example:
        >>> groups_per_shard(1024, [1024], {1024: [32768]}, 1)
        32
    """
    block_size = select_block_size([group_tokens], block_sizes)
    bucket = max(by_size[block_size])
    if PRODUCTION is not None:
        return max(
            1,
            PRODUCTION.max_temporal_patch_groups_per_run(
                group_tokens, bucket, sorted(block_sizes), dp_size=dp_size
            ),
        )
    blocks = compiled_block_count(bucket, block_size, dp_size)
    return max(1, min(bucket // group_tokens, (block_size // group_tokens) * blocks))


def shards_per_step(
    shard_groups: list[int], group_tokens: int, step_embeds: int = PREFILL_STEP_EMBEDS
) -> list[list[int]]:
    """Group the shards that start inside the same prefill step.

    The scheduler sends every shard that starts inside one prefill step to the
    encoder together, and ``embed_multimodal`` then packs them in one run. So
    two shards of small frames can share a run, and that run can need a larger
    block than either shard alone.

    Args:
        shard_groups: The groups of each shard, in order.
        group_tokens: Raw tokens of one group.
        step_embeds: Embed tokens of one prefill step.

    Returns:
        The shards of each encoder step.

    Example:
        >>> # Two shards of a 76-frame 640x360 video: 7,040 and 1,320 embeds,
        >>> # so both start inside the first 8,192-token step.
        >>> shards_per_step([32, 6], 880)
        [[32, 6]]
        >>> # Shards of a 600-frame 512x512 video each fill one step exactly.
        >>> shards_per_step([32, 32], 1024)
        [[32], [32]]
    """
    steps: list[list[int]] = []
    current: list[int] = []
    current_step = 0
    offset = 0
    for groups in shard_groups:
        step = offset // step_embeds
        if current and step != current_step:
            steps.append(current)
            current = []
        if not current:
            current_step = step
        current.append(groups)
        offset += groups * group_tokens // MERGE_FACTOR
    if current:
        steps.append(current)
    return steps


def cost_for_resolution(
    workload: Workload,
    resolution: Resolution,
    graph_shapes: list[tuple[int, int]],
    dp_size: int,
) -> ResolutionCost:
    """Return the packing result and the MACs of one request at one resolution.

    This follows the server, in three steps:

    1. The processor splits the request into shards. Each shard fills the
       largest bucket of the block size that its groups select.
    2. The scheduler sends every shard that **starts inside one prefill step**
       to the encoder together, so shards can share a run.
    3. ``embed_multimodal`` splits each of those groups into runs that fit one
       bucket, and packs each run. A run moves to a larger block size when no
       bucket of the smaller size holds it.

    Step 2 and the promotion in step 3 matter. Two shards of a 76-frame
    640x360 video start inside the first prefill step, and together they need
    38 blocks of 1,024 tokens, which no 1024 bucket has. So the run moves to
    the 3584 block, and the request costs more than the two shards would cost
    apart.

    Example:
        >>> w = WORKLOADS_BY_NAME["U10"]
        >>> c = cost_for_resolution(w, w.items[0], [(1024, 32)], 8)
        >>> c.block_size, c.shards
        (1024, 10)
    """
    block_sizes = sorted({bs for bs, _ in graph_shapes})
    by_size = buckets_by_block_size(graph_shapes)
    group_tokens = resolution.raw_tokens

    per_shard = groups_per_shard(group_tokens, block_sizes, by_size, dp_size)
    remaining = resolution.groups
    shard_groups: list[int] = []
    while remaining > 0:
        take = min(per_shard, remaining)
        shard_groups.append(take)
        remaining -= take

    runs: list[EncoderRun] = []
    for step_shards in shards_per_step(shard_groups, group_tokens):
        frames_per_item = [[group_tokens] * groups for groups in step_shards]
        for item_indices in split_items(frames_per_item, block_sizes, by_size, dp_size):
            frames = [f for i in item_indices for f in frames_per_item[i]]
            block_size, num_blocks = pack_run(frames, block_sizes, by_size, dp_size)
            runs.append(EncoderRun(block_size, num_blocks, len(frames)))

    return ResolutionCost(
        resolution=resolution,
        groups_per_shard=per_shard,
        shards=len(shard_groups),
        runs=runs,
        real_tokens=resolution.groups * group_tokens,
    )


@dataclass
class WorkloadCost:
    """The cost of one workload under one graph list."""

    workload: Workload
    graph_shapes: list[tuple[int, int]]
    per_resolution: list[ResolutionCost] = field(default_factory=list)

    @property
    def mean_macs(self) -> float:
        """Share-weighted MACs of one request."""
        return sum(c.resolution.share * c.macs for c in self.per_resolution)

    @property
    def mean_padding_overhead(self) -> float:
        """Share-weighted padded tokens divided by real tokens."""
        real = sum(c.resolution.share * c.real_tokens for c in self.per_resolution)
        padded = sum(c.resolution.share * c.padded_tokens for c in self.per_resolution)
        return padded / real


def cost_for_workload(
    workload: Workload, graph_shapes: list[tuple[int, int]], dp_size: int
) -> WorkloadCost:
    """Return the cost of one workload under one graph list.

    Example:
        >>> w = WORKLOADS_BY_NAME["U10"]
        >>> round(cost_for_workload(w, [(1024, 32)], 8).mean_padding_overhead, 4)
        1.0667
    """
    return WorkloadCost(
        workload=workload,
        graph_shapes=graph_shapes,
        per_resolution=[
            cost_for_resolution(workload, r, graph_shapes, dp_size)
            for r in workload.resolutions
        ],
    )


# ---------------------------------------------------------------------------
# Candidate configurations
# ---------------------------------------------------------------------------


def shard_blocks(block_size: int, dp_size: int, target_raw: int) -> int:
    """Return the block count of a shard graph, padded to the DP degree.

    A shard should hold at least ``target_raw`` raw tokens, which is one
    prefill step of embeds. The count must be a multiple of the vision DP
    degree.

    Example:
        >>> shard_blocks(1024, 8, 32768)
        32
        >>> shard_blocks(8192, 8, 32768)
        8
    """
    blocks = math.ceil(target_raw / block_size)
    return max(dp_size, math.ceil(blocks / dp_size) * dp_size)


def count_ladder(block_size: int, dp_size: int, counts_per_size: int = 0) -> list[int]:
    """Return the block counts to compile for one block size.

    A short encoder run, such as the last shard of a video, costs the whole
    graph that it runs on. So a smaller block count beside the shard count
    lets a short run pay less. The counts double from the vision DP degree up
    to the shard count, so every count is a multiple of that degree. This is
    the shape of the long-video recipe, which pairs ``[1024, 8]`` with
    ``[1024, 32]``.

    Args:
        block_size: Attention block size.
        dp_size: Vision DP degree.
        counts_per_size: Most graphs for this block size. The largest counts
            win, so 1 gives only the shard graph. 0 (default) keeps every
            count.

    Returns:
        The sorted block counts.

    Example:
        >>> count_ladder(1024, 8)
        [8, 16, 32]
        >>> count_ladder(1024, 8, 2)
        [16, 32]
        >>> count_ladder(8192, 8)
        [8]
    """
    top = shard_blocks(block_size, dp_size, PREFILL_STEP_RAW)
    counts = []
    count = dp_size
    while count < top:
        counts.append(count)
        count *= 2
    counts.append(top)
    if counts_per_size > 0:
        counts = counts[-counts_per_size:]
    return counts


def static_graph_shapes(
    block_size: int, dp_size: int, counts_per_size: int = 0
) -> list[tuple[int, int]]:
    """Return the one-block-size graph list that serves every target mix.

    Example:
        >>> static_graph_shapes(8192, 8)
        [(8192, 8)]
    """
    return [(block_size, c) for c in count_ladder(block_size, dp_size, counts_per_size)]


def ladder_graph_shapes(
    block_sizes: list[int], dp_size: int, counts_per_size: int = 0
) -> list[tuple[int, int]]:
    """Return a graph list with the count ladder of each block size.

    Example:
        >>> ladder_graph_shapes([1024, 8192], 8)
        [(1024, 8), (1024, 16), (1024, 32), (8192, 8)]
    """
    return [
        (bs, c)
        for bs in sorted(block_sizes)
        for c in count_ladder(bs, dp_size, counts_per_size)
    ]


def candidate_ladders(workloads: list[Workload]) -> list[list[int]]:
    """Return the candidate ladders to compare for a workload set.

    A ladder must hold the largest frame, so every candidate keeps the largest
    needed block size. The other needed sizes are optional: a resolution whose
    own size is absent uses the next larger one. The candidates are every
    such combination, from the one static size to every needed size.

    Example:
        >>> candidate_ladders([WORKLOADS_BY_NAME["U10"]])
        [[1024]]
    """
    needed = required_block_sizes(workloads)
    largest, optional = needed[-1], needed[:-1]
    ladders = []
    for mask in range(1 << len(optional)):
        chosen = [s for i, s in enumerate(optional) if mask >> i & 1]
        ladders.append(chosen + [largest])
    return sorted(ladders, key=lambda ladder: (len(ladder), ladder))


def select_ladder(
    workloads: list[Workload],
    dp_size: int,
    static_block: int | None = None,
    tolerance: float = 0.01,
    counts_per_size: int = 0,
    max_graphs: int | None = None,
) -> list[int]:
    """Return the cheapest ladder that reaches the gain of the best one.

    This is the selection rule that the sweep leaves to the reader, as a
    function, so a caller does not have to copy a ladder out of a table.

    Every candidate holds the largest frame of the workloads. For each one,
    take the **lowest** gain across the workloads, because a ladder that helps
    one workload and hurts another is not usable. Find the best of those, then
    return the candidate with the fewest graphs whose lowest gain is within
    ``tolerance`` of it. Ties go to the smaller block sizes.

    Args:
        workloads: The workloads to serve. Give every one, because a ladder
            that omits a resolution's block can cost more than one large
            block.
        dp_size: Vision DP degree of the target server.
        static_block: Block size of the leg to compare against. None: the
            largest block that the workloads need.
        tolerance: Gain that the chosen ladder may give up against the best,
            as a fraction. 0.01 accepts 1% worse for fewer graphs.
        counts_per_size: Graphs for each block size, as
            ``ladder_graph_shapes``.
        max_graphs: Most graphs that the server can load. **Set this.** The
            cost model counts MACs and does not model device memory, so
            without a budget it can choose a ladder that the server cannot
            load. Four graphs of Qwen3-VL-32B at TP16 already needed the KV
            cache capped. See "What the model does not cover" in the design
            doc.

    Returns:
        The block sizes of the chosen ladder, ascending.

    Raises:
        ValueError: If no workload is given, or no candidate fits
            ``max_graphs``.

    Example:
        >>> w = [WORKLOADS_BY_NAME["U10"]]
        >>> select_ladder(w, dp_size=16, static_block=8192)
        [1024]
    """
    if not workloads:
        raise ValueError("Give one workload or more to select a ladder for.")
    needed = required_block_sizes(workloads)
    before = static_graph_shapes(static_block or needed[-1], dp_size, counts_per_size)
    baseline = {
        w.name: cost_for_workload(w, before, dp_size).mean_macs for w in workloads
    }

    scored: list[tuple[float, int, list[int]]] = []
    for ladder in candidate_ladders(workloads):
        after = ladder_graph_shapes(ladder, dp_size, counts_per_size)
        if max_graphs is not None and len(after) > max_graphs:
            continue
        worst = min(
            baseline[w.name] / cost_for_workload(w, after, dp_size).mean_macs
            for w in workloads
        )
        scored.append((worst, len(after), ladder))

    if not scored:
        raise ValueError(
            f"No candidate ladder fits {max_graphs} graphs. The smallest "
            f"ladder that holds every frame is {needed}, which needs "
            f"{len(ladder_graph_shapes(needed, dp_size, counts_per_size))} "
            "graphs. Raise max_graphs, or reduce max_pixels."
        )
    best = max(worst for worst, _graphs, _ladder in scored)
    reachable = [
        (graphs, ladder)
        for worst, graphs, ladder in scored
        if worst >= best * (1.0 - tolerance)
    ]
    reachable.sort(key=lambda item: (item[0], item[1]))
    return reachable[0][1]


def required_block_sizes(workloads: list[Workload]) -> list[int]:
    """Return the smallest block size for each distinct resolution.

    Example:
        >>> required_block_sizes([WORKLOADS_BY_NAME["U10"]])
        [1024]
    """
    sizes = {smallest_block_for(r.raw_tokens) for w in workloads for r in w.resolutions}
    return sorted(sizes)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def print_resolution_table(workloads: list[Workload]) -> None:
    """Print the token counts of every resolution in the workloads."""
    seen: dict[str, Resolution] = {}
    for w in workloads:
        for r in w.resolutions:
            seen.setdefault(r.name, r)
    print("Frame geometry (one temporal patch group = 2 frames)")
    print(
        f"  {'resolution':12s} {'resized':12s} {'raw':>6s} {'merged':>7s} "
        f"{'min block':>10s}"
    )
    for r in sorted(seen.values(), key=lambda r: r.raw_tokens):
        rh, rw = smart_resize(r.height, r.width)
        print(
            f"  {r.name:12s} {f'{rh}x{rw}':12s} {r.raw_tokens:6d} "
            f"{r.raw_tokens // MERGE_FACTOR:7d} "
            f"{smallest_block_for(r.raw_tokens):10d}"
        )
    print()


def print_workload_table(workloads: list[Workload]) -> None:
    """Print the request size of every workload."""
    print("Workloads")
    print(
        f"  {'id':9s} {'mix':4s} {'items':34s} {'mean embeds':>12s} "
        f"{'max embeds':>11s} {'spread':>8s} {'context':>9s}"
    )
    for w in workloads:
        fits = "ok" if w.max_merged_tokens <= MAX_PRACTICAL_CONTEXT else "TOO LONG"
        items = ", ".join(f"{i.label}@{i.share:g}" for i in w.items)
        print(
            f"  {w.name:9s} {w.mix_name:4s} {items[:34]:34s} "
            f"{w.mean_merged_tokens:12,.0f} {w.max_merged_tokens:11,d} "
            f"{w.spread:7.2f}x {fits:>9s}"
        )
    print(
        f"  A request draws one entry, so 'max embeds' sets the "
        f"max_model_len that the server needs.\n"
        f"  'TOO LONG' marks a workload above {MAX_PRACTICAL_CONTEXT:,} tokens, "
        f"the largest validated long-video context."
    )
    print()


def print_comparison(
    workloads: list[Workload],
    before: list[tuple[int, int]],
    after: list[tuple[int, int]],
    dp_size: int,
) -> None:
    """Print the before and after cost of every workload."""
    print(f"Vision DP degree {dp_size}")
    print(
        f"  before ({len(before)} graphs): encoder_graph_shapes = "
        f"{[list(s) for s in before]}"
    )
    print(
        f"  after  ({len(after)} graphs): encoder_graph_shapes = "
        f"{[list(s) for s in after]}"
    )
    print()
    print("Predicted vision-tower cost (MACs for one request, share-weighted)")
    print(
        f"  {'id':5s} {'before pad':>11s} {'after pad':>10s} "
        f"{'before PMAC':>12s} {'after PMAC':>11s} {'gain':>7s}"
    )
    for w in workloads:
        b = cost_for_workload(w, before, dp_size)
        a = cost_for_workload(w, after, dp_size)
        print(
            f"  {w.name:5s} {b.mean_padding_overhead:10.3f}x "
            f"{a.mean_padding_overhead:9.3f}x "
            f"{b.mean_macs / 1e15:12.3f} {a.mean_macs / 1e15:11.3f} "
            f"{b.mean_macs / a.mean_macs:6.2f}x"
        )
    print()


def print_per_resolution(
    workload: Workload,
    before: list[tuple[int, int]],
    after: list[tuple[int, int]],
    dp_size: int,
) -> None:
    """Print the per-resolution breakdown of one workload."""
    b = cost_for_workload(workload, before, dp_size)
    a = cost_for_workload(workload, after, dp_size)
    print(f"{workload.name} ({workload.label}, mix {workload.mix_name}) breakdown")
    print(
        f"  {'resolution':12s} {'share':>6s} {'blk B':>7s} {'blk A':>7s} "
        f"{'shards B':>9s} {'shards A':>9s} {'pad B':>7s} {'pad A':>7s} "
        f"{'gain':>7s}"
    )
    for cb, ca in zip(b.per_resolution, a.per_resolution):
        print(
            f"  {cb.resolution.name:12s} {cb.resolution.share:6.2f} "
            f"{cb.block_size:7d} {ca.block_size:7d} "
            f"{cb.shards:9d} {ca.shards:9d} "
            f"{cb.padding_overhead:6.3f}x {ca.padding_overhead:6.3f}x "
            f"{cb.macs / ca.macs:6.2f}x"
        )
    print()


def print_sweep(
    workloads: list[Workload],
    before: list[tuple[int, int]],
    candidates: list[list[int]],
    dp_size: int,
    counts_per_size: int,
) -> None:
    """Print the gain of every candidate ladder, for every workload.

    A ladder that omits the block of a resolution sends those frames to the
    next larger block, which can cost more than the static leg. The sweep
    shows that, so the ladder can be checked against the whole workload set.
    """
    print("Ladder sweep (gain against the before leg; higher is better)")
    header = f"  {'ladder':34s} {'graphs':>6s} "
    header += " ".join(f"{w.name:>6s}" for w in workloads)
    print(header)
    for ladder in candidates:
        after = ladder_graph_shapes(ladder, dp_size, counts_per_size)
        gains = []
        for w in workloads:
            b = cost_for_workload(w, before, dp_size)
            a = cost_for_workload(w, after, dp_size)
            gains.append(b.mean_macs / a.mean_macs)
        name = ",".join(str(b) for b in ladder)
        row = f"  {name:34s} {len(after):6d} "
        row += " ".join(f"{g:5.2f}x" for g in gains)
        print(row)
    print()


def main(argv: list[str] | None = None) -> int:
    """Run the planner."""
    parser = argparse.ArgumentParser(
        description="Plan Qwen3-VL vision attention block buckets."
    )
    parser.add_argument(
        "--workload",
        nargs="+",
        default=None,
        choices=[w.name for w in WORKLOADS],
        help="Built-in workloads to report. Default: every built-in workload, "
        "or none when --mix is set.",
    )
    parser.add_argument(
        "--mix",
        default=None,
        help="Your own mix, as WxH:share or FramesxWxH:share entries "
        "separated by commas. Two numbers take --frames; three give the frame "
        "count first, so one mix can hold image and video entries: "
        "'600x1920x1080:0.25,1x512x512:0.75' is 10-minute 1080p videos and "
        "512x512 images. Frames 1 is an image. A share may be left out, and "
        "the entries without one share what is left equally.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=600,
        help="Frames of a --mix entry that gives only WxH. Default 600, "
        "which is a 10-minute video at 1 fps. Use 1 for an image workload.",
    )
    parser.add_argument(
        "--name",
        default="custom",
        help="Name of the --mix workload in the report. Default 'custom'.",
    )
    parser.add_argument(
        "--dp-size", type=int, default=8, help="Vision DP degree. Default 8."
    )
    parser.add_argument(
        "--static-block",
        type=int,
        default=None,
        help="Block size of the before leg. Default: the largest needed.",
    )
    parser.add_argument(
        "--ladder",
        nargs="+",
        type=int,
        default=None,
        help="Block sizes of the after leg. Default: the smallest for each resolution.",
    )
    parser.add_argument(
        "--counts-per-size",
        type=int,
        default=0,
        help="Most graphs for each block size. 1 gives only the shard graph. "
        "0 (default) keeps every count.",
    )
    parser.add_argument(
        "--breakdown",
        action="store_true",
        help="Print the per-resolution breakdown of each workload.",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Compare candidate ladders instead of one after leg.",
    )
    parser.add_argument(
        "--best",
        action="store_true",
        help="Print the recommended encoder_graph_shapes and stop.",
    )
    parser.add_argument(
        "--max-graphs",
        type=int,
        default=None,
        help="Most graphs the server can load, for --best. Set it: the cost "
        "model does not know device memory, and a ladder it likes may not "
        "load.",
    )
    args = parser.parse_args(argv)

    if args.mix:
        try:
            workloads = [workload_from_args(args.name, args.frames, args.mix)]
        except ValueError as error:
            parser.error(str(error))
        workloads += [WORKLOADS_BY_NAME[n] for n in args.workload or []]
    else:
        names = args.workload or [w.name for w in WORKLOADS]
        workloads = [WORKLOADS_BY_NAME[name] for name in names]
    needed = required_block_sizes(workloads)
    static_block = args.static_block or needed[-1]
    ladder = args.ladder or needed

    if static_block < needed[-1]:
        parser.error(
            f"--static-block {static_block} does not hold the largest frame of "
            f"the selected workloads ({needed[-1]} raw tokens)."
        )

    before = static_graph_shapes(static_block, args.dp_size, args.counts_per_size)
    after = ladder_graph_shapes(ladder, args.dp_size, args.counts_per_size)

    if args.best:
        sizes = select_ladder(
            workloads,
            dp_size=args.dp_size,
            static_block=static_block,
            counts_per_size=args.counts_per_size,
            max_graphs=args.max_graphs,
        )
        shapes = ladder_graph_shapes(sizes, args.dp_size, args.counts_per_size)
        print(f"Recommended block sizes: {sizes}")
        print(f"encoder_graph_shapes = {[list(p) for p in shapes]}")
        print(f"  {len(shapes)} graphs at vision DP {args.dp_size}")
        if args.max_graphs is None:
            print(
                "  No --max-graphs was given. The cost model counts MACs and "
                "not device memory, so check that the server loads this many "
                "graphs before you use it."
            )
        return 0

    print_resolution_table(workloads)
    print_workload_table(workloads)
    if args.sweep:
        print(f"Vision DP degree {args.dp_size}")
        print(f"  before: encoder_graph_shapes = {[list(s) for s in before]}")
        print()
        print_sweep(
            workloads,
            before,
            candidate_ladders(workloads),
            args.dp_size,
            args.counts_per_size,
        )
        return 0
    print_comparison(workloads, before, after, args.dp_size)
    if args.breakdown:
        for w in workloads:
            print_per_resolution(w, before, after, args.dp_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
