# SPDX-License-Identifier: Apache-2.0
"""The two checks that stop speech that does not end."""

import pytest
from indic_speak_neuron import LoopDetector, max_speech_tokens

BASE = 1000


def frame(code):
    """7 tokens of one frame. Only the first one counts for the detector."""
    return [BASE + code] + [BASE + p * 4096 + 7 for p in range(1, 7)]


def test_limit_grows_with_the_text_and_with_digits():
    assert max_speech_tokens("") == 140
    assert max_speech_tokens("abcd") == 140 + 4 * 12
    assert max_speech_tokens("1234") == 140 + 4 * 8 * 12
    assert max_speech_tokens("a" * 5000, limit=4000) == 4000


@pytest.mark.parametrize("codes", [[5], [5, 9], [5, 9, 6, 2]])
def test_repeated_codes_are_a_loop_after_36_frames(codes):
    loop = LoopDetector(BASE)
    seen = [loop.push(frame(codes[i % len(codes)])) for i in range(36)]
    assert seen == [False] * 35 + [True]


def test_speech_and_short_pauses_are_not_a_loop():
    loop = LoopDetector(BASE)
    codes = list(range(50)) + [5] * 30 + list(range(50))
    assert not any(loop.push(frame(c)) for c in codes)


def test_the_way_tokens_arrive_does_not_matter():
    tokens = [t for _ in range(36) for t in frame(5)]
    assert LoopDetector(BASE).push(tokens)
    one_by_one = LoopDetector(BASE)
    assert any(one_by_one.push([t]) for t in tokens)
