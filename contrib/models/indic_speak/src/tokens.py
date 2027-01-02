# SPDX-License-Identifier: Apache-2.0
"""The audio-token contract: which token ids are audio, and how they map to SNAC codes.

The language model writes each audio frame as 7 tokens. Position ``p`` in the
frame uses the id band ``audio_base + p * 4096``:

    frame i = c0[i], c1[2i], c2[4i], c2[4i+1], c1[2i+1], c2[4i+2], c2[4i+3]

SNAC 24 kHz decodes one frame to 2048 samples (85.3 ms).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CODES_PER_FRAME = 7
CODEBOOK_SIZE = 4096
SAMPLES_PER_FRAME = 2048
SAMPLE_RATE = 24_000

# Positions in a frame of the codes of each SNAC codebook, in time order.
LEVEL_POSITIONS = ((0,), (1, 4), (2, 3, 5, 6))

SPECIAL_TOKENS = {
    "start_of_speech": "<|start_of_speech|>",
    "end_of_speech": "<|end_of_speech|>",
    "start_of_human": "<|start_of_human|>",
    "end_of_human": "<|end_of_human|>",
    "start_of_ai": "<|start_of_ai|>",
    "end_of_text": "<|eot_id|>",
    "speaker_open": "<|speaker>",
    "speaker_close": "<speaker|>",
    "style_open": "<|style>",
    "style_close": "<style|>",
}


@dataclass(frozen=True)
class AudioTokens:
    """Token ids of one tokenizer. Build it with :meth:`from_tokenizer`.

    Example:
        >>> ids = AudioTokens.from_tokenizer(tokenizer)  # doctest: +SKIP
        >>> ids.audio_base, ids.end_of_speech  # doctest: +SKIP
        (128266, 128258)
    """

    bos: int
    audio_base: int
    start_of_speech: int
    end_of_speech: int
    start_of_human: int
    end_of_human: int
    start_of_ai: int
    end_of_text: int
    speaker_open: int
    speaker_close: int
    style_open: int
    style_close: int

    @classmethod
    def from_tokenizer(cls, tokenizer) -> AudioTokens:
        """Read the ids by token name, and check the whole audio range.

        Sibling tokenizers share the audio range but give other meanings to the
        ids after it, so no id is a literal here.

        Raises:
            ValueError: A token is missing, or the audio range is not contiguous.
        """
        vocab = tokenizer.get_vocab()
        num_audio = CODES_PER_FRAME * CODEBOOK_SIZE
        audio_names = [f"<|snac_{i}|>" for i in range(num_audio)]
        missing = [
            name
            for name in [*SPECIAL_TOKENS.values(), *audio_names]
            if name not in vocab
        ]
        if missing:
            raise ValueError(
                f"{len(missing)} audio tokens are missing from the tokenizer, "
                f"for example {missing[:3]}"
            )
        base = vocab[audio_names[0]]
        if [vocab[name] for name in audio_names] != list(range(base, base + num_audio)):
            raise ValueError("The ids of the <|snac_N|> tokens are not contiguous")
        return cls(
            bos=tokenizer.bos_token_id,
            audio_base=base,
            **{key: vocab[name] for key, name in SPECIAL_TOKENS.items()},
        )

    @property
    def audio_end(self) -> int:
        """The first id after the audio range."""
        return self.audio_base + CODES_PER_FRAME * CODEBOOK_SIZE

    def is_audio(self, token_id: int) -> bool:
        return self.audio_base <= token_id < self.audio_end


def frame_codes(frame: list[int], audio_base: int) -> np.ndarray | None:
    """Return the 7 raw codes of one frame, or None if a token is in the wrong band."""
    offsets = audio_base + np.arange(CODES_PER_FRAME) * CODEBOOK_SIZE
    codes = np.asarray(frame, dtype=np.int64) - offsets
    if ((codes < 0) | (codes >= CODEBOOK_SIZE)).any():
        return None
    return codes.astype(np.int32)


def split_levels(frames: np.ndarray) -> list[np.ndarray]:
    """Split ``[..., W, 7]`` codes into the three SNAC codebooks.

    Returns int32 arrays of shape ``[..., W]``, ``[..., 2W]`` and ``[..., 4W]``.

    Example:
        >>> [level.tolist() for level in split_levels(np.arange(7)[None])]
        [[0], [1, 4], [2, 3, 5, 6]]
    """
    lead = frames.shape[:-2]
    return [
        frames[..., list(positions)].reshape(*lead, -1).astype(np.int32)
        for positions in LEVEL_POSITIONS
    ]
