# SPDX-License-Identifier: Apache-2.0
"""Prompt, token rules and streaming windows, with a small stand-in tokenizer."""

import numpy as np
import pytest
from indic_speak_neuron import (
    AudioTokens,
    StreamingWindower,
    build_prompt,
    split_levels,
)
from indic_speak_neuron.tokens import SPECIAL_TOKENS

BASE = 1000


class Tokenizer:
    """One id for each character. The audio range starts at BASE."""

    bos_token_id = 999

    def __init__(self, **changes):
        self.vocab = {f"<|snac_{i}|>": BASE + i for i in range(7 * 4096)}
        self.vocab |= {name: 900 + i for i, name in enumerate(SPECIAL_TOKENS.values())}
        self.vocab |= changes

    def get_vocab(self):
        return self.vocab

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return [ord(c) for c in text]


@pytest.fixture(scope="module")
def ids():
    return AudioTokens.from_tokenizer(Tokenizer())


def stream_of(frames):
    return (frames + BASE + np.arange(7) * 4096).reshape(-1).tolist()


def random_frames(count):
    return np.random.default_rng(0).integers(1, 4096, (count, 7))


def test_audio_range_must_be_contiguous():
    with pytest.raises(ValueError, match="contiguous"):
        AudioTokens.from_tokenizer(Tokenizer(**{"<|snac_5|>": 5}))


def test_prompt_layout(ids):
    prompt = build_prompt(Tokenizer(), ids, "hi", speaker="A")
    want = [
        ids.start_of_human,
        ids.bos,
        ids.speaker_open,
        ord("A"),
        ids.speaker_close,
        ord("\n"),
    ]
    want += [
        ord("h"),
        ord("i"),
        ids.end_of_text,
        ids.end_of_human,
        ids.start_of_ai,
        ids.start_of_speech,
    ]
    assert prompt == want
    assert build_prompt(Tokenizer(), ids, "hi", "A", open_speech=False) == want[:-1]


def test_levels_keep_time_order():
    levels = split_levels(np.arange(14).reshape(2, 7))
    assert [x.tolist() for x in levels] == [
        [0, 7],
        [1, 4, 8, 11],
        [2, 3, 5, 6, 9, 10, 12, 13],
    ]


@pytest.mark.parametrize("right, tokens", [(0, 7), (1, 14), (2, 21)])
def test_tokens_before_first_audio(ids, right, tokens):
    windower = StreamingWindower(ids, right=right)
    first = next(
        i
        for i, t in enumerate(stream_of(random_frames(5)), 1)
        if list(windower.push([t]))
    )
    assert first == tokens


@pytest.mark.parametrize("chunk", [1, 5, 100])
def test_each_frame_once_with_its_neighbours(ids, chunk):
    frames = random_frames(9)
    tokens = [*stream_of(frames), ids.end_of_speech]
    windower = StreamingWindower(ids, left=1, right=1)
    windows = [
        w
        for i in range(0, len(tokens), chunk)
        for w in windower.push(tokens[i : i + chunk])
    ]
    windows += windower.flush()
    padded = np.pad(frames, ((1, 1), (0, 0)))
    assert [w.frame for w in windows] == list(range(9))
    for w in windows:
        assert np.array_equal(w.codes, padded[w.frame : w.frame + 3])


def test_bad_frame_is_dropped_and_speech_ends(ids):
    frames = random_frames(3)
    tokens = stream_of(frames)
    tokens[7] = BASE + 6 * 4096  # wrong band, in frame 1
    windower = StreamingWindower(ids, left=0, right=0)
    kept = list(windower.push([*tokens, ids.end_of_speech, *tokens]))
    assert [w.codes[0].tolist() for w in kept] == [
        frames[0].tolist(),
        frames[2].tolist(),
    ]
    assert windower.assembler.dropped == 1 and windower.assembler.ended
