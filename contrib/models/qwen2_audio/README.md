# Qwen2-Audio (Qwen2-Audio-7B-Instruct)

Serve Qwen2-Audio (`Qwen/Qwen2-Audio-7B-Instruct`, architecture
`Qwen2AudioForConditionalGeneration`) in BF16 with vLLM on AWS Trainium
through the `vllm-neuron` plugin. The model is a Whisper-style audio encoder,
a linear projector and a Qwen2-7B text decoder. A request takes one audio
clip and a text instruction, or text only, and returns text. The
implementation is in `src/`, and `src/README.md` describes the architecture,
the audio path and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/qwen2_audio
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Qwen2AudioForConditionalGeneration` in every vLLM process.
`vllm serve` and `LLM(...)` then find the architecture with no other setup.

vLLM has its own class for this architecture, and the registration replaces
it while the package is installed. The factory keeps vLLM's multimodal
processor (the 30-second Whisper features, the expansion of the `<|AUDIO|>`
placeholder and the chat placeholder `Audio N: <|audio_bos|><|AUDIO|><|audio_eos|>`),
so the front end accepts audio as before. The differences from vLLM's class:

- A clip must come as audio samples. Precomputed audio embeddings
  (`audio_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` (below). The audio encoder runs
  as its own compiled graph and writes the audio embeddings into an on-device
  encoder cache.
- Start vLLM with `OMP_NUM_THREADS=1`. The front end runs the Whisper feature
  extractor (`torch.stft`, OpenMP) before vLLM forks the engine core, and the
  engine core runs it again on the dummy audio of its multimodal budget. A
  forked process that starts an OpenMP parallel region after its parent ran
  one can hang. vLLM Neuron 0.32 switches Qwen3-ASR, which runs the same
  extractor, to the `spawn` start method for this reason
  (`NeuronPlatform.check_and_update_config`), and keeps `fork` for this
  architecture.

### Serve with the OpenAI-compatible server

These are the flags of the tested serve setup. `--host 127.0.0.1` keeps the
server local to the host. The first start compiles the model graphs, which
takes longer than the default timeouts of vLLM and of the Neuron compiler, so
the `export` line raises them to the values that the integration test uses.

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
OMP_NUM_THREADS=1 NEURON_LOGICAL_NC_CONFIG=2 vllm serve Qwen/Qwen2-Audio-7B-Instruct \
    --host 127.0.0.1 --port 8000 \
    --revision 0a095220c30b7b31434169c3086508ef3ea5bf0a \
    --dtype bfloat16 --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --generation-config vllm \
    --limit-mm-per-prompt '{"audio": 1}' \
    --additional-config '{"neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"encoder_graph_shapes": [[1536, 1]], "tp_size": 4}}'
```

The model-specific arguments:

- `encoder_neuron_config` compiles the audio encoder as one graph of one
  1536-token attention block at encoder TP 4. One block holds one clip of up
  to 30 seconds (1500 encoder tokens); vLLM's processor truncates a longer
  clip to 30 seconds. A graph with more blocks (for example `[[1536, 2]]`,
  two clips in one encoder run) is untested.
- `--limit-mm-per-prompt '{"audio": 1}'`: one clip per prompt, the tested
  setup.
- `--max-num-batched-tokens` equals `--max-model-len`, so each prompt
  prefills in one step. Without segmented prefill the factory rejects a
  smaller value, because a later chunk would not see the earlier ones.
- `--generation-config vllm`: the checkpoint's `generation_config.json` sets
  sampling defaults (`temperature` 0.7, `top_k` 20, `top_p` 0.5,
  `repetition_penalty` 1.1) that vLLM otherwise applies to every request that
  does not set them. The tested setup compiles greedy on-device sampling
  (`"all_greedy": true`), so the flag keeps vLLM's neutral defaults.
- `NEURON_LOGICAL_NC_CONFIG=2` runs the tested setup at LNC 2: each rank is
  one logical NeuronCore of two physical cores with 24 GiB of HBM, and TP 4
  uses 4 of the 64 logical NeuronCores of a `trn2.48xlarge`. vLLM Neuron 0.32
  defaults to LNC 1 when the variable is unset, which is untested for this
  model. The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config, the tokenizer and the processor. The vLLM
  Neuron weight loader reads the safetensors files of a Hub id from the
  default branch; to serve the weights of the pinned revision, pass a local
  download of it as the model.

Then send a text request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen2-Audio-7B-Instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

An audio request sends the clip through `/v1/chat/completions`, here as a
base64 data URL of a local WAV file:

```bash
AUDIO=$(base64 -w0 clip.wav)
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen2-Audio-7B-Instruct",
        "messages": [{"role": "user", "content": [
            {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,'"$AUDIO"'"}},
            {"type": "text", "text": "Describe this audio."}
        ]}],
        "max_tokens": 256,
        "temperature": 0
    }'
```

### Offline inference with the Python API

Start Python with `OMP_NUM_THREADS=1 NEURON_LOGICAL_NC_CONFIG=2` in the
environment, as for `vllm serve`.

```python
import numpy as np
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen2-Audio-7B-Instruct",
    revision="0a095220c30b7b31434169c3086508ef3ea5bf0a",
    dtype="bfloat16",
    tensor_parallel_size=4,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"audio": 1},
    additional_config={
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
        "encoder_neuron_config": {"encoder_graph_shapes": [[1536, 1]], "tp_size": 4},
    },
)

# The processor's chat template for one clip. vLLM expands the one <|AUDIO|>
# token to the clip's audio tokens.
prompt = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\nAudio 1: <|audio_bos|><|AUDIO|><|audio_eos|>\n"
    "Describe this audio.<|im_end|>\n<|im_start|>assistant\n"
)
# A 16 kHz mono waveform in [-1, 1], at most 30 seconds.
t = np.arange(4 * 16000) / 16000
waveform = (0.25 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
sampling_params = SamplingParams(temperature=0.0, max_tokens=256)
outputs = llm.generate(
    {"prompt": prompt, "multi_modal_data": {"audio": (waveform, 16000)}},
    sampling_params,
)
print(outputs[0].outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 4, LNC 2)           | Not tested       |

The code in this folder has run on 0.32.0.1.3.0 only; everything outside the
tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct/tree/0a095220c30b7b31434169c3086508ef3ea5bf0a>
  — the checkpoint that the tests pin, at revision
  `0a095220c30b7b31434169c3086508ef3ea5bf0a`. The model card's license field
  is `apache-2.0`.

`Qwen/Qwen2-Audio-7B` (the base checkpoint) has the same architecture and was
not run; other checkpoints of the architecture are untested too. The config
and the factory reject the settings the code does not implement (see
`src/README.md`, "Limits").

## Testing

The integration test serves the model through vLLM on Neuron and validates
its logits against the HuggingFace `Qwen2AudioForConditionalGeneration`
reference. It needs 4 logical NeuronCores at LNC 2 on one `trn2.48xlarge`,
set with `NEURON_LOGICAL_NC_CONFIG` as for `vllm serve`:

```bash
NEURON_LOGICAL_NC_CONFIG=2 \
    pytest contrib/models/qwen2_audio/test/integration/test_model.py \
    -v -s --timeout=10800
```

It runs batch 1 and batch 4 at a 2048-token model length, with three prompts
of 16 greedy tokens each: an audio prompt with a 4-second clip made in the
test (100 audio tokens, 131 prompt tokens) and the two text prompts
`The color of the sky is` and
`A short summary of the history of the printing press:`. It asserts
`result.passed` of `multi_prompt_logit_validation` and that vLLM expands the
`<|AUDIO|>` placeholder to the HF processor's token ids.

The integration test does not need the `pip install`: it registers the
factory in its own process, and vLLM's engine core and workers inherit that
registration through the `fork` start method. The test fails early if
`VLLM_WORKER_MULTIPROC_METHOD` is set to anything other than `fork`, and it
sets one OpenMP thread itself before it builds the engine.

All tests load this folder's code by file location through
`test/_local_src.py`, and read the pinned checkpoint from
`QWEN2_AUDIO_CHECKPOINT_DIR` (a local snapshot of the pinned revision) when
it is set, or from the HuggingFace Hub. Every contrib model has a
`test/integration/test_model.py`, so collect one model per pytest invocation,
or pass `--import-mode=importlib`.

### Unit tests

`test/unit/` needs no Neuron device and reads only the `config.json`, the
safetensors index and the tokenizer and processor files of the checkpoint:

- `test_registration.py`: the entry point, `register()`, vLLM's view of the
  factory as a multimodal model, the runner and encoder warmup methods, and
  the pinned revision.
- `test_config.py`: the config parse, the weight mappings against the
  checkpoint's tensor names, the clip and MLP padding arithmetic, the
  rejected configurations and the encoder-cache layout.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the real head
  geometry on 4 CPU ranks: the weight shards against the checkpoint, then the
  audio encoder and projector, an audio prefill and one decode step, and the
  decode MLP against HF in FP32 and BF16.
- `test_tiny_e2e_cpu.py`: an audio request with the tiny checkpoint through
  vLLM in CPU mode at TP 1, from the front end's processor to the decode
  steps.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen2_audio/test/unit -v --timeout=3600
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
audio encoder, the audio merge and the decoder on the CPU paths of the
kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-05)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`NEURON_LOGICAL_NC_CONFIG=2`) | 4 (audio encoder TP 4) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `Qwen/Qwen2-Audio-7B-Instruct` at the pinned revision
`0a095220c30b7b31434169c3086508ef3ea5bf0a`. The tests read a local snapshot
of it; the server's weight loader read the default branch, which is at the
same revision.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native`, on the host CPU of the same container | 28 passed, 0 failed, 0 skipped (81.8 s) |
| `test_model_accuracy[1-2048]` | TP 4, LNC 2, audio encoder TP 4, BF16, batch 1, model length 2,048, 3 prompts × 16 greedy tokens | PASSED (389.6 s), two-way validation 3/3 prompts |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (452.4 s), two-way validation 3/3 prompts |
| `vllm serve` smoke | The serve command under Usage, `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | Passed, 3 of 3 prompts: 4 completion tokens (end of sequence), 32 and 32. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,385-token text prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: one prefill step, 512 completion tokens (1,897 of the 2,048 positions), `finish_reason` `length`, 9.2 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, audio: the 4-second clip and `Describe this audio.` (131 tokens) | PASSED | 0.0145 at token 11 | 0.0206 at token 4 | 0.0245 at token 4 | 0.0221 at token 0 | 0.0000 (one divergence, at token 8) |
| `[1-2048]` | 2/3, `The color of the sky is` | PASSED | 0.0081 at token 14 | 0.0102 at token 0 | 0.0110 at token 4 | 0.0195 at token 5 | 0.0000 (one divergence, at token 10) |
| `[1-2048]` | 3/3, `A short summary of the history of the printing press:` | PASSED | 0.0121 at token 0 | 0.0128 at token 1 | 0.0148 at token 0 | 0.0157 at token 3 | none |
| `[4-2048]` | 1/3, audio (as above) | PASSED | 0.0145 at token 11 | 0.0206 at token 4 | 0.0245 at token 4 | 0.0221 at token 0 | 0.0000 (one divergence in each row, at token 8) |
| `[4-2048]` | 2/3, `The color of the sky is` | PASSED | 0.0081 at token 14 | 0.0102 at token 0 | 0.0110 at token 4 | 0.0195 at token 5 | 0.0000 (one divergence in each row, at token 10) |
| `[4-2048]` | 3/3, `A short summary of the history of the printing press:` | PASSED | 0.0121 at token 0 | 0.0128 at token 1 | 0.0148 at token 0 | 0.0157 at token 3 | none |

Token N is the N-th generated token (0 is the first); the maxima are the same
in all 4 rows of `[4-2048]`. Both cases pass on the per-prompt two-way check
against the CPU BF16 reference (3/3 prompts). The aggregate σ-ratio is 0.7934
(≤ 1.0) in both cases, `agg_bc` is FAIL, and `pp_max_linf_1.5x` and
`pp_max_l2_1.5x` are 3/3 in both. At both divergences Neuron's logits for its
own top token and for the reference token are equal (Δ 0.0000), and the
validation continues on the reference tokens.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; the same in all 4 rows of `[4-2048]`):

| Case | Prompt | CPU BF16 L∞ | Neuron L∞ | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 (audio) | 0.0258 | 0.0137 | 0.53x | 0.0150 | 0.0089 | 0.59x |
| `[1-2048]` | 2/3 | 0.0175 | 0.0120 | 0.69x | 0.0117 | 0.0092 | 0.79x |
| `[1-2048]` | 3/3 | 0.0157 | 0.0100 | 0.64x | 0.0136 | 0.0114 | 0.84x |
| `[4-2048]` | 1/3 (audio) | 0.0258 | 0.0137 | 0.53x | 0.0150 | 0.0089 | 0.59x |
| `[4-2048]` | 2/3 | 0.0175 | 0.0120 | 0.69x | 0.0117 | 0.0092 | 0.79x |
| `[4-2048]` | 3/3 | 0.0157 | 0.0100 | 0.64x | 0.0136 | 0.0114 | 0.84x |

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' __________.'` (the whole output) |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' return n < 2 else fibonacci(n-1) + fibonacci(n-2) def main('` |

The prompts are raw text, without the chat template that the instruction
checkpoint is tuned on. The long-prompt smoke (a synthetic ledger of 44 trade
records) checks the lengths and the finish reason only; its completion starts
`'\n\n\nThe ledger provides a record of trade transactions betwee'`.

### Model configuration

The architecture class is `Qwen2AudioForConditionalGeneration`
(`src/factory.py` checks the config and the engine settings, then builds
`src/model.py`). At TP 4 each rank holds 8 Q heads and 8 KV heads of the text
decoder, a 2,752-column MLP shard (zero-padded to 2,816 for the kernel) and 5
of the 20 audio encoder heads. The BF16 weights (16.8 GB) take 3.98 GiB per
rank on the device, of the 24 GiB of HBM that a rank has at LNC 2 (12 GiB at
LNC 1, the default of vLLM Neuron 0.32).

### Exceptions

- **Audio through `vllm serve` and the offline example were not run as
  written.** Audio runs only in the integration test (`LLM.generate`).
- **One clip of up to 30 seconds per prompt.** Several clips per prompt and
  encoder graphs with more than one block are untested. The encoder cache
  holds one clip per cache block; concurrent requests with more distinct
  clips than the derived cache blocks are untested.
- **Context.** Logits are validated on prompts of up to 131 tokens (147
  positions with the 16 generated tokens). The long-prompt serve smoke reaches
  1,897 positions and checks only the token counts and the finish reason; a
  `--max-model-len` other than 2048 (the config allows 8192) is untested.
- **Parallelism and versions:** TP degrees other than 4, other encoder TP
  degrees, encoder data parallelism, LNC 1 (the vLLM Neuron 0.32 default),
  Trn3, other vLLM Neuron versions.
- **Features:** quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill, LoRA, speculative decoding, disaggregated encoder roles,
  disaggregated prefill and decode.
- **Not run:** non-greedy sampling, a dataset accuracy evaluation, and other
  checkpoints such as `Qwen/Qwen2-Audio-7B`.
