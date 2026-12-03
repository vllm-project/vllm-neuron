# Audio Flamingo 3 (music-flamingo-hf)

Serve Audio Flamingo 3 (`nvidia/music-flamingo-hf`, architecture
`AudioFlamingo3ForConditionalGeneration`) in BF16 with vLLM on AWS Trainium
through the `vllm-neuron` plugin. The model is a Whisper-style audio encoder,
a two-layer GELU projector and a Qwen2 text decoder. A request takes one audio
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
pip install -e contrib/models/audioflamingo3
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `AudioFlamingo3ForConditionalGeneration` in every vLLM process.
`vllm serve` and `LLM(...)` then find the architecture with no other setup.

vLLM has its own class for this architecture, and the registration replaces
it while the package is installed. The factory keeps vLLM's multimodal
processor (the 30-second windows, the log-mel features and the expansion of
the `<sound>` placeholder), so the front end accepts audio as before. The
differences from vLLM's class:

- A clip must come as audio samples. Precomputed audio embeddings
  (`audio_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` (below). The audio encoder runs
  as its own compiled graph and writes the audio embeddings into an on-device
  encoder cache.
- Start vLLM with `OMP_NUM_THREADS=1`. The front end runs the Whisper feature
  extractor (`torch.stft`) with several OpenMP threads before vLLM forks the
  engine core, and the forked engine core then hangs in its own run of the
  extractor, with no error, after the log line `Using custom scheduler class
  vllm_neuron.vllm.core.scheduler.NeuronScheduler`.

### Serve with the OpenAI-compatible server

These are the flags of the tested serve run. `--host 127.0.0.1` keeps the
server local to the host. The first start compiles the model graphs, which
takes longer than the default timeouts of vLLM and of the Neuron compiler, so
the `export` line raises them to the values that the integration test uses.

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
OMP_NUM_THREADS=1 NEURON_LOGICAL_NC_CONFIG=2 vllm serve nvidia/music-flamingo-hf \
    --host 127.0.0.1 --port 8000 \
    --revision e560c33247f20e2f735c87ce9adebb8e53befe69 \
    --dtype bfloat16 --tensor-parallel-size 2 \
    --max-model-len 1024 --max-num-seqs 4 --max-num-batched-tokens 1024 \
    --no-enable-prefix-caching --no-async-scheduling \
    --limit-mm-per-prompt '{"audio": 1}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [1024], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"encoder_graph_shapes": [[1536, 1]], "tp_size": 2}}'
```

The model-specific arguments:

- `encoder_neuron_config` compiles the audio encoder as one graph of one
  1536-token attention block at encoder TP 2. One block holds one 30-second
  window (1500 encoder tokens), so a longer clip raises an error with this
  graph. A graph with more blocks (for example `[[1536, 2]]` for 60 seconds)
  is untested.
- `--limit-mm-per-prompt '{"audio": 1}'`: one clip per prompt, the limit of
  vLLM's processor for this architecture.
- `--max-num-batched-tokens` equals `--max-model-len`, so each prompt
  prefills in one step. Without segmented prefill the factory rejects a
  smaller value, because a later chunk would not see the earlier ones.
- `"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2` set LNC 2. The
  bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config, the tokenizer and the processor. The vLLM
  Neuron weight loader reads the safetensors files of a Hub id from the
  default branch; to serve the weights of the pinned revision, pass a local
  download of it as the model.

Then send a text request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "nvidia/music-flamingo-hf",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

An audio request sends the clip through `/v1/chat/completions`, here as a
base64 data URL of a local WAV file. The checkpoint's chat template puts the
`<sound>` placeholder before the text:

```bash
AUDIO=$(base64 -w0 clip.wav)
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "nvidia/music-flamingo-hf",
        "messages": [{"role": "user", "content": [
            {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,'"$AUDIO"'"}},
            {"type": "text", "text": "Describe this audio."}
        ]}],
        "max_tokens": 256,
        "temperature": 0
    }'
```

### Offline inference with the Python API

Set `OMP_NUM_THREADS=1` in the environment before you start Python, or before
the first torch operation of the script.

```python
import numpy as np
from vllm import LLM, SamplingParams

llm = LLM(
    model="nvidia/music-flamingo-hf",
    revision="e560c33247f20e2f735c87ce9adebb8e53befe69",
    dtype="bfloat16",
    tensor_parallel_size=2,
    max_model_len=1024,
    max_num_seqs=4,
    max_num_batched_tokens=1024,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"audio": 1},
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [1024],
            "num_seqs_buckets": [4],
        },
        "encoder_neuron_config": {"encoder_graph_shapes": [[1536, 1]], "tp_size": 2},
    },
)

# The checkpoint's chat template for one clip. vLLM expands the one <sound>
# token to the clip's audio tokens.
prompt = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n<sound>Describe this audio.<|im_end|>\n"
    "<|im_start|>assistant\n"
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Working (TP 2, LNC 2)                 | Not tested       |

## Example Checkpoints

- <https://huggingface.co/nvidia/music-flamingo-hf/tree/e560c33247f20e2f735c87ce9adebb8e53befe69>
  — the only checkpoint with recorded runs, at revision
  `e560c33247f20e2f735c87ce9adebb8e53befe69`, which the tests pin. The model
  card's license field is `other`, and the repository ships the NVIDIA OneWay
  Noncommercial License, which allows non-commercial use only. Read the model
  card before you use the checkpoint.

`nvidia/audio-flamingo-3-hf` has the same architecture and layer sizes but
was not run. Its `config.json` names `float32`; this implementation serves
BF16 whatever the config names. The config and the factory reject the
settings the code does not implement (see `src/README.md`, "Limits").

## Testing

The integration test serves the model through vLLM on Neuron and validates
its logits against the HuggingFace `AudioFlamingo3ForConditionalGeneration`
reference. It needs 2 logical NeuronCores at LNC 2 on one `trn2.48xlarge`:

```bash
pytest contrib/models/audioflamingo3/test/integration/test_model.py \
    -v -s --timeout=10800
```

It runs batch 1 and batch 4 at a 1024-token model length, with three prompts
of 16 greedy tokens each: an audio prompt with a 4-second clip made in the
test (100 audio tokens, 123 prompt tokens) and two text prompts of 6 and 11
tokens. It asserts `result.passed` of `multi_prompt_logit_validation` and
that vLLM expands the `<sound>` placeholder to the HF processor's token ids.

The integration test does not need the `pip install`: it registers the
factory in its own process, and vLLM's engine core and workers inherit that
registration through the `fork` start method. The test fails early if
`VLLM_WORKER_MULTIPROC_METHOD` is set to anything other than `fork`, and it
sets one OpenMP thread itself before it builds the engine.

All tests load this folder's code by file location through
`test/_local_src.py`, and read the pinned checkpoint from
`MUSIC_FLAMINGO_CHECKPOINT_DIR` (a local snapshot of the pinned revision) when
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
  checkpoint's tensor names, the window and slice arithmetic, the rejected
  configurations and the encoder-cache layout.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the real head
  geometry on 2 CPU ranks: the weight shards against the checkpoint, then the
  audio encoder and projector, an audio prefill and one decode step, and the
  decode MLP against HF in FP32 and BF16.
- `test_tiny_e2e_cpu.py`: an audio request with the tiny checkpoint through
  vLLM in CPU mode at TP 1, from the front end's processor to the decode
  steps.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/audioflamingo3/test/unit -v --timeout=3600
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
audio encoder, the audio merge and the decoder on the CPU paths of the
kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 2 (audio encoder TP 2) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `nvidia/music-flamingo-hf` at the pinned revision. The tests read
a local snapshot through `MUSIC_FLAMINGO_CHECKPOINT_DIR`; the server got the
Hub id with `--revision`, and its weight loader read the default branch,
which is at the same revision. The integration test (`-v -s
--timeout=14400`) and the server ran with `OMP_NUM_THREADS=1`,
`NEURON_LOGICAL_NC_CONFIG=2` and the three timeouts under Usage. The workers
logged 24.00 GiB of HBM per logical NeuronCore and 7.71 GiB of model weights
per rank.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native`, `--timeout=1800` | 28 passed, 0 failed, 0 skipped (55.54 s) |
| `test_model_accuracy[1-1024]` | TP 2, LNC 2, audio encoder TP 2, batch 1, model length 1,024, 3 prompts × 16 greedy tokens | PASSED (339.528 s) |
| `test_model_accuracy[4-1024]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (369.804 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/audioflamingo3` | Passed, 3 of 3 prompts, 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, `/v1/completions`, a 677-token text prompt, `max_tokens` 256, `temperature` 0, `ignore_eos` | Passed: 677 prompt tokens, 256 completion tokens (933 of the 1,024 positions), `finish_reason` `length`, 5.7 s |

Both integration cases took 710.25 s together, including the HuggingFace
reference (computed once, in 65.73 s, then read from the cache) and the graph
compilation of each case.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-1024]` | 1/3, audio: the 4-second clip and `Describe this audio.` (123 tokens) | PASSED | 0.0228 at token 10 | 0.0228 at token 10 | 0.0276 at token 8 | 0.0353 at token 8 | 0.0000 (none) |
| `[1-1024]` | 2/3, `The color of the sky is` | PASSED | 0.0104 at token 14 | 0.0130 at token 0 | 0.0172 at token 5 | 0.0190 at token 11 | 0.0000 (none) |
| `[1-1024]` | 3/3, `A short summary of the history of the printing press:` | PASSED | 0.0120 at token 8 | 0.0120 at token 8 | 0.0120 at token 8 | 0.0191 at token 0 | 0.0000 (none) |
| `[4-1024]` | 1/3, audio (as above) | PASSED | 0.0228 at token 10 | 0.0228 at token 10 | 0.0276 at token 8 | 0.0353 at token 8 | 0.0000 (none) |
| `[4-1024]` | 2/3, `The color of the sky is` | PASSED | 0.0104 at token 14 | 0.0130 at token 0 | 0.0172 at token 5 | 0.0190 at token 11 | 0.0000 (none) |
| `[4-1024]` | 3/3, `A short summary of the history of the printing press:` | PASSED | 0.0120 at token 8 | 0.0120 at token 8 | 0.0120 at token 8 | 0.0191 at token 0 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token N is the N-th generated token (0
is the first). Every generated token passed: 16 per prompt in `[1-1024]`, 64
per prompt (16 in each of 4 rows) in `[4-1024]`, where the per-row maxima are
the same in all 4 rows. On the audio prompt, the Neuron greedy token at token
12 is the argmax of the CPU BF16 reference but not the FP32 greedy token, so
the validator teacher-forces the FP32 tokens 0 to 12 (136 prompt tokens) and
validates tokens 13 to 15 from that request.

Both cases pass `result.passed` on the per-prompt two-way check (3/3
prompts). The aggregate σ-ratio is 1.0198 (> 1.0) and `agg_bc` is FAIL in
both cases: the cross-prompt Bhattacharyya coefficient is below 0.99 at 4 of
the 16 generated tokens, lowest 0.9545 at token 5.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens of batch row 0; the values are the same in `[1-1024]` and
`[4-1024]`):

| Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|
| 1/3 (audio) | 0.0426 | 0.0388 | 0.91x | 0.0822 | 0.0785 | 0.95x |
| 2/3 | 0.0280 | 0.0273 | 0.98x | 0.0583 | 0.0573 | 0.98x |
| 3/3 | 0.0123 | 0.0167 | 1.36x | 0.0261 | 0.0262 | 1.00x |

Informational checks, not asserted, both cases: `pp_max_linf_1.5x` 3/3,
`pp_max_l2_1.5x` 3/3, `pp_tok_linf_1.5x` 2/3, `pp_tok_l2_1.5x` 1/3,
`pp_tok_linf_2.0x` 3/3, `pp_tok_l2_2.0x` 2/3.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt,
sent as plain text without the chat template. First 60 characters of each
output as a Python string literal:

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of France is Paris. The capital of Franc'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' A sequence of numbers in which each number is the sum of th'` |

The long-prompt smoke sends a synthetic ledger of 21 trade records and asks
for a report. It checks the prompt length, the completion length and the
finish reason only; the completion starts
`' The ledger contains 21 records, each detailing a specific d'`.

### Model configuration

The architecture class is `AudioFlamingo3ForConditionalGeneration`
(`src/factory.py` checks the config and the engine settings, then builds
`src/model.py`). Every recorded run used TP 2 at LNC 2 on one
`trn2.48xlarge`, 2 of its 64 logical NeuronCores: each rank holds 14 Q heads
and 2 KV heads of the text decoder and 10 of the 20 audio encoder heads. The
BF16 weights (16.5 GB) take about 8.3 GB per rank, of the 24 GiB of HBM that
a rank has at LNC 2 (12 GiB at LNC 1, the default of vLLM Neuron 0.32).

The tested serving configuration is the command under Usage: a model length
of 1024 with one-step prefill, prefix caching and async scheduling off,
greedy on-device sampling, and one audio encoder graph of one 1536-token
block (clips up to 30 seconds). The integration test uses `max_num_seqs` 1
and 4. The logit test reaches a context of 139 tokens (the 123-token audio
prompt and 16 generated tokens); the long-prompt serve smoke reaches 933
positions with text only and checks only the lengths.

### Exceptions

- **Audio through `vllm serve` and the offline example were not run as
  written.** The serve smokes send text prompts to `/v1/completions` only.
  Audio input ran in the integration test, through `LLM.generate`, with the
  TP, LNC, model length, prefill bucket and encoder config of the offline
  example, plus the logit-validation settings.
- **One clip of up to 30 seconds per prompt.** Longer clips, encoder graphs
  with more than one block and more than one clip in one prompt are untested.
  Every test uses one 4-second clip.
- **Context.** Positions beyond 139 are not logit-validated, and positions
  beyond 933 were not run. A `--max-model-len` above 1024 (the checkpoint's
  `max_position_embeddings` is 32768) is untested.
- **Untested configurations:** TP degrees other than 2, other encoder TP
  degrees, encoder data parallelism, LNC 1, Trn3, vLLM Neuron versions other
  than 0.32.0.1.3.0, quantization, the FP8 KV cache, prefix caching,
  segmented (chunked) prefill, decode context-length buckets, LoRA,
  speculative decoding, non-greedy sampling, the disaggregated encoder roles,
  and a dataset accuracy evaluation.
- **No other checkpoint.** `nvidia/audio-flamingo-3-hf` and other Audio
  Flamingo 3 checkpoints were not run.
