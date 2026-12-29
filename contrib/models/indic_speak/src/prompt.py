# SPDX-License-Identifier: Apache-2.0
"""Build the prompt token ids of the TTS language model."""

from __future__ import annotations

from .tokens import AudioTokens


def build_prompt(
    tokenizer,
    ids: AudioTokens,
    text: str,
    speaker: str = "",
    style: str = "",
    open_speech: bool = True,
) -> list[int]:
    """Return the prompt ids for ``text``.

    Layout: start_of_human, bos, optional speaker and style blocks (each block
    ends with a newline), the text, end_of_text, end_of_human, start_of_ai.

    Args:
        tokenizer: The checkpoint's tokenizer.
        ids: The ids of that tokenizer.
        text: The text to speak.
        speaker: A voice name. Empty gives no speaker block.
        style: A style label. Empty gives no style block.
        open_speech: Append start_of_speech, so the first generated token is
            already audio. False leaves that token to the model, which costs one
            decode step. Give the same value to :class:`FrameAssembler`.

    Raises:
        ValueError: ``text`` is empty or only white space.
    """
    if not text.strip():
        raise ValueError("text is empty")

    def encode(value: str) -> list[int]:
        return tokenizer.encode(value, add_special_tokens=False)

    newline = encode("\n")
    prompt = [ids.start_of_human, ids.bos]
    for value, opening, closing in (
        (speaker.strip(), ids.speaker_open, ids.speaker_close),
        (style.strip(), ids.style_open, ids.style_close),
    ):
        if value:
            prompt += [opening, *encode(value), closing, *newline]
    prompt += [*encode(text), ids.end_of_text, ids.end_of_human, ids.start_of_ai]
    if open_speech:
        prompt.append(ids.start_of_speech)
    return prompt
