# indic-speak: streaming text to speech (Llama and SNAC)

[bodhan-ai/indic-speak](https://huggingface.co/bodhan-ai/indic-speak) is a text-to-speech model for Indian languages and English. A Llama language model writes audio tokens, 7 for each 85 ms of sound. A SNAC decoder turns them into 24 kHz audio.

vLLM serves the language model with the plugin's built-in `LlamaForCausalLM`. This folder adds what is around it.

| Part | File |
|---|---|
| Prompt from text and speaker | `src/prompt.py` |
| Audio token ids, 7 tokens to 3 SNAC codebooks | `src/tokens.py` |
| Fixed-size windows while tokens arrive | `src/windower.py` |
| SNAC decoder without transposed convolutions, with static shapes | `src/model.py`, `src/config.py`, `src/factory.py` |
| Token limit and loop detector, for speech that does not end | `src/guard.py` |
| Text in, WAV out | `examples/stream_wav.py` |

**This folder registers no architecture.** Other contrib models do. The checkpoint's architecture is `LlamaForCausalLM`. Registering it again would replace the built-in class for every Llama model.

> **Note:** This is a community contribution with limited testing. The tables below show what was tested.

## Usage

You need access to the checkpoint, which is gated and has its own licence. No weights, voices or audio are part of this folder.

```bash
pip install -e contrib/models/indic_speak
export NEURON_LOGICAL_NC_CONFIG=2
python contrib/models/indic_speak/examples/stream_wav.py \
    --text "Hello, how can I help you today?" --speaker Kavya --out hello.wav
```

### Serve with the OpenAI-compatible server

The server gives audio tokens, not audio. Send token ids from `build_prompt`, and ask for token ids back:

```bash
NEURON_LOGICAL_NC_CONFIG=2 vllm serve bodhan-ai/indic-speak --host 127.0.0.1 \
    --tensor-parallel-size 8 --max-model-len 4096 --max-num-seqs 16 \
    --no-enable-prefix-caching --additional-config '{"logical_nc_config": 2}'
```

```python
request = {
    "model": "bodhan-ai/indic-speak",
    "prompt": build_prompt(tokenizer, ids, text, speaker),
    "temperature": 0.6,
    "top_p": 0.9,
    "top_k": 50,
    "max_tokens": max_speech_tokens(text),
    "stop_token_ids": [ids.end_of_speech],
    "return_token_ids": True,
}  # POST to /v1/completions; the tokens are in choices[0]["token_ids"]
```

The settings are those of the model card. Also stop the request when `LoopDetector` finds a loop; see Speech that does not end.

If the engine stops with "No EFA device found", also set `NEURON_SKIP_EFA_AFFINITY=1`. The runs below set it.

### Voices

The checkpoint's voice list recommends these voices. Each was used in the tests.

| Language | Female | Male |
|---|---|---|
| Hindi, Hindi-English, English | Kavya | Amit |
| Bengali | Ishita | Sourav |
| Tamil | Anitha | Arun |
| Telugu | Sravani | Vamsi |
| Marathi | Anagha | Chinmay |
| Kannada | Deepika | Adarsh |

English has no voice of its own in that list. The tests used the Hindi voices.

### Streaming

`StreamingWindower(ids, left=1, right=1)` gives the first audio after 14 tokens. `right=2` needs 21 tokens and is closer to a decode of the whole text. The example blends 5 ms at each chunk border, which removes the small steps there.

The example decodes on the host CPU with 8 threads. One window takes 14 ms there; a chunk is 85 ms of audio. With all 96 threads of the host, the first audio came 0.2 to 0.4 s later.

### Speech that does not end

With the model card's settings, the model sometimes stalls in the middle of a sentence. It then repeats a few audio codes and never writes its end token. **This is frequent: 205 of 2,848 sampled utterances (7.2%), from none for many texts to 27 of 32 for one short text with a number.** Transformers in BF16 on the CPU does the same: over 38 texts, 183 of 2,176 utterances did not end on the CPU, and 189 of 2,176 on Neuron. The CPU runs used the `top_p` rule of the on-device sampler. 14 of the 38 texts were chosen because they often failed on Neuron.

The example has two checks on the host:

- `max_speech_tokens(text)` limits the length: 12 tokens for each character, plus 20 frames.
- `LoopDetector` reports when 36 frames (3 s) have at most 4 different coarse codes.

The checks bound the time. **They do not complete the sentence.** In each of the 104 stalled utterances that were transcribed, part of the text was missing. A caller should treat a stop as a failed utterance.

| | Result |
|---|---|
| Utterances that ended, and that the checks stop | 12 of 4,636 (0.3%). Seven of these were correct speech with a long pause; five repeated the sentence or had other errors |
| Stalled utterances that the loop detector finds before the token limit | 336 of 388 |
| Audio before the stop, median | 4 to 7 s |

On the CPU, a repetition penalty of 1.2 removed the problem: 0 of 2,176 utterances. The on-device sampler ignores `repetition_penalty`.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.4.0) | 2.33 and earlier |
|---|---|---|
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 2, 4 and 8, LNC 2; `trn2.48xlarge`) | Not tested |

Tested with vLLM 0.32.0, vllm-neuron 0.32.0.1.4.0 and Python 3.12.

## Example Checkpoints

- Language model: <https://huggingface.co/bodhan-ai/indic-speak> at revision `76e0814f189321efe550011850cd288dae366aad` (gated)
- Audio decoder: <https://huggingface.co/hubertsiuzdak/snac_24khz> at revision `d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec`

## Testing

```bash
# Accuracy on Neuron: logits against FP32 and BF16 on the CPU
pytest contrib/models/indic_speak/test/integration/test_model.py -v -s

# Unit tests on the CPU. The decoder test needs: pip install snac
VLLM_NEURON_CPU_MODE=1 pytest contrib/models/indic_speak/test/unit/
```

## Validation report

One `trn2.48xlarge`, vLLM 0.32.0, vLLM Neuron 0.32.0.1.4.0 on upstream main 517e878, neuronx-cc 2.29.16866.0, LNC 2, BF16.

The set has 26 texts: 3 in each of Hindi, Bengali, Tamil, Telugu, Marathi, Kannada, English and Hindi-English, and 2 long ones. The reference is Hugging Face Transformers in FP32 on the CPU.

**What the tests in this folder cover.** The integration test checks the logits of 3 texts at TP 8, and the unit tests compare the SNAC decoder with the `snac` package. The other results come from separate scripts that are not in this folder:

- the logits of the 26 texts at TP 2, TP 4 and TP 8;
- the token match over 2,000 positions, and the greedy texts;
- the SNR of the SNAC decoder on 14 texts, on a Neuron core and while streaming;
- the speech-to-text round trip;
- the counts in Speech that does not end, and the decoder times in Streaming.

### Language model logits

Three-way validation with the repo's tolerances (0.03 for the top 5, 0.05 for 50, 0.08 for 1,000, 0.09 for all), for 16 steps at the start and 16 near the end of each text, up to position 2,582.

| | TP 2 | TP 4 | TP 8 |
|---|---|---|---|
| Texts that pass, start / end | 26/26, 26/26 | 26/26, 26/26 | 26/26, 26/26 |
| Error against FP32, relative to BF16 on the CPU (1.0 is equal), start / end | 0.99 / 1.04 | 1.01 / 1.01 | 1.00 / 1.00 |
| Same next token as FP32, given FP32's tokens (2,000 positions) | 0.874 | 0.868 | 0.873 |

BF16 on the CPU chooses the same token as FP32 at 0.873 of the positions. So the device is as close to FP32 as BF16 is. The largest logits are near 66, where BF16 values are 0.5 apart, and many steps have near ties.

For the same reason, no greedy text equals the FP32 text to the end (0 of 26). The first difference is after 2 or 3 tokens (median) on the device and on the CPU in BF16. At that step, the two best FP32 logits are at most 0.25 apart.

### SNAC decoder

Against `snac.SNAC.decode` without noise, with the released weights: an SNR of 115 dB or more on 14 texts. Compiled for one Neuron core in FP32, with windows of 3 frames and batches of 1, 4 and 8, the SNR against the CPU is 117 dB or more; in BF16 it is 32 to 36 dB. Streaming with one later frame (14 tokens) gives an SNR of 22 dB against a decode of the whole text; with two later frames, 25 dB.

### Speech-to-text round trip

Audio from Neuron and from the CPU reference (BF16) was transcribed with [indic-transcribe-core](https://huggingface.co/bodhan-ai/indic-transcribe-core). Only utterances that ended are counted: 16 for each of 24 texts in the eight languages. Spaces and punctuation are ignored. For the three Hindi-English texts, the reference has the English words in Devanagari, as the recogniser writes them; against the original mixed script, the Neuron figure is 8.1%.

| | Neuron | CPU |
|---|---|---|
| Character error rate | 0.70% | 0.84% |
| Utterances with at most 10% wrong characters | 382 of 384 | 379 of 384 |

The texts are short and simple, so this shows that the words are there. It does not measure how natural the voice is.

### Tests

| Test | Result |
|---|---|
| Unit tests | 21 passed |
| Integration test, TP 8, batch 1 and 4 | Passed (2 cases, 9 min 7 s) |
| `examples/stream_wav.py` | Passed |
| `vllm serve` with the request above | Passed |

### Known limits

- **Speech that does not end** is frequent for some texts; see above.
- **Numbers in digits are often misread**, on Neuron and on the CPU: one-time codes, ticket numbers and account numbers. Write them as words, for example "four eight two" for 482.
- The on-device sampler ignores `repetition_penalty`, without an error.
- The on-device `top_p` keeps one token fewer than vLLM's CPU and GPU sampler.
- `tokenizer.vocab_size` is 128,000, but the model has 156,960 ids. Use `len(tokenizer)`.
- The largest logits are near 66, where neighbouring BF16 values are 0.5 apart. See Validation report.
- The SNAC decoder runs on the host CPU in the example. It also compiles for a Neuron core and gives the same audio in FP32, but the example does not include that path.
- SNAC adds random noise in each block. The example leaves it out, so the same tokens give the same audio.
- Not tested: Trn3, LNC 1, other SDK versions, prefix caching, style tags, and other languages of the checkpoint.
- Listening was informal: one person, English and Hindi samples. The samples were made with a repetition penalty of 1.2, on a build whose on-device sampler has that option. It is not on main.

## Licence

The code is Apache-2.0. The structure of `src/model.py` follows [SNAC](https://github.com/hubertsiuzdak/snac), which has the MIT licence; see `LICENSE-SNAC`.
