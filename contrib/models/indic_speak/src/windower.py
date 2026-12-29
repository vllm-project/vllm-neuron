# SPDX-License-Identifier: Apache-2.0
"""Turn a token stream into decode windows of a fixed size.

A convolutional decoder needs neighbour frames on both sides of a frame. For each
new frame, :class:`StreamingWindower` gives a window with ``left`` earlier and
``right`` later frames, so the decoder graph has one shape. The caller keeps only
the samples of the new frame.

The number of tokens before the first audio is ``7 * (1 + first_right)``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import NamedTuple

import numpy as np

from .tokens import CODES_PER_FRAME, AudioTokens, frame_codes


class Window(NamedTuple):
    """One decoder input.

    Attributes:
        frame: The index of the frame to keep.
        codes: int32 ``[left + 1 + right, 7]`` raw codes. Absent frames are zero.
        keep: The position of ``frame`` in ``codes``.
        valid: ``[start, stop)`` positions in ``codes`` that hold real frames.
    """

    frame: int
    codes: np.ndarray
    keep: int
    valid: tuple[int, int]


class FrameAssembler:
    """Collect generated token ids into complete frames.

    Audio stops at the first token that is not an audio token. A frame with an
    audio token in the wrong band is dropped, and counted in ``dropped``.

    Args:
        ids: The token ids.
        speech_open: True if the prompt already ends with start_of_speech.
            False skips tokens until the model writes start_of_speech.
    """

    def __init__(self, ids: AudioTokens, speech_open: bool = True):
        self._ids = ids
        self._started = speech_open
        self._pending: list[int] = []
        self.ended = False
        self.dropped = 0
        self.frames: list[np.ndarray] = []

    def push(self, token_ids: Iterable[int]) -> int:
        """Add new token ids. Return the number of complete frames so far."""
        for token in token_ids:
            if self.ended:
                break
            if not self._started:
                self._started = token == self._ids.start_of_speech
                continue
            if not self._ids.is_audio(token):
                self.ended = True
                break
            self._pending.append(int(token))
            if len(self._pending) == CODES_PER_FRAME:
                codes = frame_codes(self._pending, self._ids.audio_base)
                self._pending = []
                if codes is None:
                    self.dropped += 1
                else:
                    self.frames.append(codes)
        return len(self.frames)


class StreamingWindower:
    """Give one window for each frame, in order, as soon as its context is there.

    Args:
        ids: The token ids.
        left: Earlier frames in each window.
        right: Later frames in each window.
        first_right: Later frames to wait for at frame 0. A value below ``right``
            gives the first audio earlier. The wait then grows by one frame every
            ``grow_every`` frames until it is ``right``. None waits for ``right``.
        grow_every: See ``first_right``.
        speech_open: See :class:`FrameAssembler`.

    Example:
        >>> windower = StreamingWindower(ids, left=1, right=1)  # doctest: +SKIP
        >>> for delta in token_stream:  # doctest: +SKIP
        ...     for window in windower.push(delta):
        ...         decode(window)
        >>> for window in windower.flush():  # doctest: +SKIP
        ...     decode(window)
    """

    def __init__(
        self,
        ids: AudioTokens,
        left: int = 1,
        right: int = 1,
        first_right: int | None = None,
        grow_every: int = 1,
        speech_open: bool = True,
    ):
        first_right = right if first_right is None else first_right
        if left < 0 or not 0 <= first_right <= right or grow_every < 1:
            raise ValueError(
                f"bad window: {left=}, {right=}, {first_right=}, {grow_every=}"
            )
        self.left, self.right = left, right
        self._first_right, self._grow_every = first_right, grow_every
        self.assembler = FrameAssembler(ids, speech_open)
        self.emitted = 0

    def lookahead(self, frame: int) -> int:
        """Later frames that ``frame`` waits for."""
        return min(self.right, self._first_right + frame // self._grow_every)

    def _window(self, frame: int) -> Window:
        frames = self.assembler.frames
        # Use every later frame that is there, up to ``right``.
        start, stop = frame - self.left, frame + self.right + 1
        first, last = max(start, 0), min(stop, len(frames))
        codes = np.zeros((stop - start, CODES_PER_FRAME), dtype=np.int32)
        codes[first - start : last - start] = np.stack(frames[first:last])
        return Window(frame, codes, self.left, (first - start, last - start))

    def push(self, token_ids: Iterable[int]) -> Iterator[Window]:
        """Add new token ids. Yield the windows that are ready."""
        count = self.assembler.push(token_ids)
        while self.emitted + self.lookahead(self.emitted) < count:
            yield self._window(self.emitted)
            self.emitted += 1

    def flush(self) -> Iterator[Window]:
        """Yield the last frames, whose later context does not exist."""
        while self.emitted < len(self.assembler.frames):
            yield self._window(self.emitted)
            self.emitted += 1
