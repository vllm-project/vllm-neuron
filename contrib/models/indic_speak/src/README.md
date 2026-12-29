# indic-speak on vLLM Neuron: implementation notes

## How the model is served

1. `prompt.py` builds the prompt token ids. The layout is `start_of_human`, `bos`, the speaker name between `<|speaker>` and `<speaker|>` and a newline, the text, `eot`, `end_of_human`, `start_of_ai`, `start_of_speech`.
2. vLLM generates audio tokens with the plugin's built-in `LlamaForCausalLM`. **This folder has no language model code, and it registers nothing.**
3. `tokens.py` maps 7 tokens to one frame of three SNAC codebooks (1, 2 and 4 codes). Position `p` in a frame uses the id band `audio_base + p * 4096`. The ids are read from the tokenizer by name.
4. `windower.py` gives one window for each frame, with a fixed number of earlier and later frames.
5. `model.py` decodes a window to 24 kHz audio. The caller keeps the 2,048 samples of one frame.
6. `guard.py` has the token limit and the loop detector for speech that does not end.

`config.py`, `factory.py` and `model.py` are for the SNAC decoder. Other contrib folders use these names for the model that vLLM serves.

## SNAC decoder

The math is that of `snac.SNAC.decode`. The graph is changed so that it has static shapes and no zero insertion:

- weight norm is folded into the weights when they load;
- each codebook and its output projection become one lookup table;
- each `ConvTranspose1d` becomes a dense convolution of kernel 2 with one output channel for each phase, and a reshape;
- the noise is an input. Without it, the same codes always give the same audio.

## Feature status

| Feature | Status |
|---|---|
| Language model at TP 2, 4 and 8, LNC 2, BF16 | Tested |
| Sampling with temperature, top_p and top_k on the device | Tested |
| `repetition_penalty` | Ignored by the on-device sampler |
| Languages hi, bn, ta, te, mr, kn, en, and Hindi-English | Tested |
| Other languages of the checkpoint | Not tested |
| SNAC decoder on the host CPU | Tested |
| SNAC decoder on one Neuron core, FP32, windows of 3 frames, batches of 1, 4 and 8 | Tested; the example does not use it |
| The checkpoint's Vocos decoder | Not included |
| Style tags | Prompt layout only; audio not tested |
