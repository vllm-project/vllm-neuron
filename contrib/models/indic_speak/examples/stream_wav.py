# SPDX-License-Identifier: Apache-2.0
"""Speak one text. Audio is decoded in chunks of 85 ms while the model generates.

    python stream_wav.py --text "Hello, how can I help you today?" --speaker Kavya --out hello.wav

The SNAC decoder runs on the host CPU, without its noise input. A token limit from the text
length and a loop detector stop speech that does not end.
"""

import argparse
import asyncio
import time
import wave

import torch
from huggingface_hub import snapshot_download
from indic_speak_neuron import (
    AudioTokens,
    LoopDetector,
    StreamingWindower,
    build_prompt,
    load_snac_decoder,
    max_speech_tokens,
    split_levels,
)
from indic_speak_neuron.tokens import SAMPLE_RATE, SAMPLES_PER_FRAME
from transformers import AutoTokenizer
from vllm import SamplingParams, TokensPrompt
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM

FADE = 120  # 5 ms


class ChunkDecoder:
    """Decode one window at a time, and blend 5 ms at each border.

    A window has less context than a decode of the whole text, so two neighbour chunks
    do not meet exactly. Each window also covers the next frame. Its first 5 ms are
    blended into the next chunk. This adds no delay.
    """

    def __init__(self, decoder):
        self.decoder = decoder
        self.tail = None

    def __call__(self, window):
        start, stop = window.valid
        codes = [
            torch.from_numpy(level).long()[None]
            for level in split_levels(window.codes[start:stop])
        ]
        audio = self.decoder(codes)[0, 0]
        begin = (window.keep - start) * SAMPLES_PER_FRAME
        end = begin + SAMPLES_PER_FRAME
        chunk = audio[begin:end].clone()
        if self.tail is not None:
            ramp = torch.linspace(0, 1, FADE)
            chunk[:FADE] = self.tail * (1 - ramp) + chunk[:FADE] * ramp
        self.tail = audio[end : end + FADE] if end < len(audio) else None
        return chunk


async def speak(engine, prompt, ids, decoder, max_tokens):
    """Yield float audio chunks of one frame. Stop early when the audio codes loop."""
    params = SamplingParams(
        temperature=0.6,
        top_p=0.9,
        top_k=50,
        max_tokens=max_tokens,
        stop_token_ids=[ids.end_of_speech],
        detokenize=False,
        output_kind=RequestOutputKind.DELTA,
    )
    windower, decode = StreamingWindower(ids, left=1, right=1), ChunkDecoder(decoder)
    loop = LoopDetector(ids.audio_base)
    async for output in engine.generate(
        TokensPrompt(prompt_token_ids=prompt), params, "speech"
    ):
        tokens = output.outputs[0].token_ids
        if loop.push(tokens):
            await engine.abort("speech")
            print("stopped: the audio codes repeat")
            return
        for window in windower.push(tokens):
            yield decode(window)
    for window in windower.flush():
        yield decode(window)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="bodhan-ai/indic-speak")
    parser.add_argument("--snac", default="hubertsiuzdak/snac_24khz")
    parser.add_argument("--text", required=True)
    parser.add_argument("--speaker", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=8)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    ids = AudioTokens.from_tokenizer(tokenizer)
    prompt = build_prompt(tokenizer, ids, args.text, args.speaker)
    # The decoder runs on the host CPU. More threads delay the first chunks on large hosts.
    torch.set_num_threads(min(8, torch.get_num_threads()))
    decoder = load_snac_decoder(snapshot_download(args.snac))
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=args.model,
            tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=4096,
            max_num_seqs=args.max_num_seqs,
            max_logprobs=0,
            enable_prefix_caching=False,
            additional_config={"logical_nc_config": 2},
        )
    )
    begin, first, chunks = time.perf_counter(), None, []
    limit = max_speech_tokens(args.text, limit=4096 - len(prompt))
    async for chunk in speak(engine, prompt, ids, decoder, max_tokens=limit):
        first = first or time.perf_counter() - begin
        chunks.append(chunk)
    total = time.perf_counter() - begin
    engine.shutdown()

    audio = torch.cat(chunks)
    with wave.open(args.out, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes((audio.clamp(-1, 1) * 32767).short().numpy().tobytes())
    print(
        f"first audio {first * 1e3:.0f} ms, {len(audio) / SAMPLE_RATE:.1f} s of audio in {total:.1f} s"
    )


if __name__ == "__main__":
    asyncio.run(main())
