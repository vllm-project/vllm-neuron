# SPDX-License-Identifier: Apache-2.0
"""Stop speech that does not end.

With sampling, the model sometimes never writes its end token. Almost always it then
repeats a few coarse codes, which sounds like a steady noise or silence. Two host-side
checks bound this: a token limit from the text length, and a loop detector.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

from .tokens import CODEBOOK_SIZE, CODES_PER_FRAME


def max_speech_tokens(text: str, limit: int = 4096) -> int:
    """Return a generous token limit for ``text``.

    Speech needs 5 to 9 tokens per character. The limit is 12 per character plus
    20 frames. A digit counts as 8 characters, because it is read as a word.

    Example:
        >>> max_speech_tokens("Hello, how can I help you today?")
        524
    """
    length = sum(8 if char.isdigit() else 1 for char in text)
    return min(limit, 20 * CODES_PER_FRAME + 12 * length)


class LoopDetector:
    """Report a loop when the last ``frames`` frames use at most ``distinct`` coarse codes.

    Example:
        >>> loop = LoopDetector(audio_base=0, frames=3, distinct=1)
        >>> loop.push([5, 4096]), loop.push([5]), loop.push([5])
        (False, False, True)
    """

    def __init__(self, audio_base: int, frames: int = 36, distinct: int = 4):
        self.audio_base = audio_base
        self.distinct = distinct
        self._recent: deque[int] = deque(maxlen=frames)

    def push(self, token_ids: Iterable[int]) -> bool:
        """Add new tokens. Return True when they complete a loop."""
        for token in token_ids:
            if self.audio_base <= token < self.audio_base + CODEBOOK_SIZE:
                self._recent.append(token)
                if (
                    len(self._recent) == self._recent.maxlen
                    and len(set(self._recent)) <= self.distinct
                ):
                    return True
        return False
