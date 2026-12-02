# Audio Flamingo 3 (music-flamingo-hf)

This folder serves Audio Flamingo 3 with vLLM on AWS Trainium through the
`vllm-neuron` plugin: `nvidia/music-flamingo-hf`, an audio and music
understanding model with the `AudioFlamingo3ForConditionalGeneration`
architecture, in BF16. The model is a Whisper-style audio encoder (32 layers,
20 heads), an average pool and a two-layer GELU projector, and a Qwen2 text
decoder (28 layers, 28 Q heads, 4 KV heads, head_dim 128, bias on Q, K and
V). A request takes one audio clip and a text instruction, or text only, and
gives text out. `src/README.md` describes the architecture, the audio path and
the kernel paths.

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
registers `AudioFlamingo3ForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `AudioFlamingo3ForConditionalGeneration`. This
registration replaces it while the package is installed. The factory keeps
vLLM's multimodal processor of that class (the 30-second windows, the log-mel
features and the expansion of the `<sound>` placeholder) and declares vLLM's
multimodal interface, so the front end accepts audio as before. The
differences from vLLM's class:

- A clip must come as audio samples. Precomputed audio embeddings
  (`audio_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` (below): the audio encoder runs
  as its own compiled graph, one 30-second window in one attention block, and
  writes the audio embeddings into an on-device encoder cache.
- Start vLLM with `OMP_NUM_THREADS=1`. With the default `fork` start method,
  the engine core otherwise stops at startup with no error, after the log
  line `Using custom scheduler class vllm_neuron.vllm.core.scheduler
  .NeuronScheduler`. The front end and the engine core each run the Whisper
  feature extractor (`torch.stft`) on the dummy audio of vLLM's multimodal
  budget, and the engine core is forked after the front end ran it with
  several OpenMP threads; a forked process that then starts an OpenMP
  parallel region does not return from it. With one thread, neither run
  starts a parallel region.

The configuration of the tests and of the commands below is tensor
parallelism 2 at LNC 2 on one `trn2.48xlarge`: 2 logical NeuronCores (4
physical NeuronCores) of the 64 logical NeuronCores that the instance has at
LNC 2. The text decoder's 28 Q heads and 4 KV heads give each rank 14 Q heads
and 2 KV heads; the audio encoder's 20 heads give each rank 10 heads. The BF16
weights (16.5 GB) take about 8.3 GB per rank, of the 24 GiB of HBM that a
rank has at LNC 2 (12 GiB at LNC 1, the default of vLLM Neuron 0.32). The
model length is 1024 tokens (the checkpoint's `max_position_embeddings` is
32768), and each prompt prefills in one step. The integration test reaches a
context of 139 tokens (a 123-token audio prompt and 16 generated tokens);
longer contexts are not logit-validated. The long-prompt serve smoke of the
validation report reaches 933 positions with text only (a 677-token prompt
and 256 generated tokens) and checks only the lengths and the finish reason.
Contexts above 933 positions are untested.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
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

- `OMP_NUM_THREADS=1` is required (see the list above).
- `encoder_neuron_config` compiles the audio encoder for one graph of one
  attention block of 1536 tokens, at encoder TP 2. One block holds one
  30-second window (1500 encoder tokens), so the graph holds a clip of up to
  30 seconds. A longer clip needs a graph with more blocks, for example
  `[[1536, 2]]` for 60 seconds, which is untested; with `[[1536, 1]]` the
  model raises an error for it. The factory rejects an engine without
  `encoder_neuron_config`.
- `--limit-mm-per-prompt '{"audio": 1}'` is the tested setting: one clip per
  prompt, the limit of vLLM's processor for this architecture.
- `--max-num-batched-tokens 1024` equals `--max-model-len`, so each prompt
  prefills in one step and segmented prefill stays off. The factory rejects a
  `--max-num-batched-tokens` smaller than `--max-model-len` when segmented
  prefill is off, because a later chunk would not see the earlier ones.
- `"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2` set LNC 2, the
  tested degree.
- The bucket lists compile one prefill size and one decode batch size.
- `"on_device_sampling_config": {"all_greedy": true}` makes on-device
  sampling greedy, the tested setting. Non-greedy sampling is untested.
- `--no-async-scheduling` and `--dtype bfloat16` are the settings of the
  integration test.
- `--revision` pins the config, the tokenizer and the processor. The vLLM
  Neuron weight loader reads the safetensors files of a Hub id from the Hub's
  default branch (it downloads them without a revision). To serve the weights
  of the pinned revision, download that revision and pass its local directory
  as the model.

Then send a request:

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
base64 data URL of a local WAV file. The chat template of the checkpoint puts
the `<sound>` placeholder before the text:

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

# The prompt that the checkpoint's chat template gives for one clip. vLLM
# expands the one <sound> token to the clip's audio tokens.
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
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Working (TP 2, LNC 2)                 | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/nvidia/music-flamingo-hf/tree/e560c33247f20e2f735c87ce9adebb8e53befe69>
  — the checkpoint that the tests use, at revision
  `e560c33247f20e2f735c87ce9adebb8e53befe69`, which the tests pin. The model
  card's license field is `other`, and the repository ships the NVIDIA OneWay
  Noncommercial License (`static/NVIDIA-OneWay-Noncommercial-License_22Mar2022-academic.docx`),
  which allows non-commercial use only. Read the model card before you use
  the checkpoint.

`nvidia/audio-flamingo-3-hf` has the same architecture and the same layer
sizes, and is untested; its `config.json` names `float32`, and this
implementation serves BF16 whatever the config names. Other checkpoints of
the architecture are untested. The config and the factory reject a text
activation other than SiLU, a sliding window, a RoPE type other than
`default`, an audio or projector activation other than GELU, a projector
without bias, scaled audio embeddings, a quantization other than BF16, a
quantized checkpoint, a missing `encoder_neuron_config`, an encoder block that
cannot hold one window, a TP degree that does not split the heads, and a
chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `MUSIC_FLAMINGO_CHECKPOINT_DIR` (a
local snapshot of the pinned revision) when it is set, and from the
HuggingFace Hub otherwise. The unit tests read only the `config.json`, the
safetensors index and the tokenizer and processor files of the checkpoint.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 2
and LNC 2 and validates its logits against the HF
`AudioFlamingo3ForConditionalGeneration` reference, with three prompts at a
1024-token model length, batch 1 and batch 4: an audio request with a
4-second clip made in the test (four notes, 400 mel frames, 100 audio tokens,
123 prompt tokens), and two short text prompts (6 and 11 tokens). Each prompt
generates 16 greedy tokens. The test asserts `result.passed` of
`multi_prompt_logit_validation`, and it checks that vLLM expands the
`<sound>` placeholder to the HF processor's token ids. It needs 2 logical
NeuronCores at LNC 2 of one `trn2.48xlarge`. The test registers the
architecture in its own process and fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`; it sets one OpenMP thread
before it builds the engine:

```bash
pytest contrib/models/audioflamingo3/test/integration/test_model.py \
    -v -s --timeout=10800
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory (a multimodal text generation model
  with vLLM's Audio Flamingo 3 processor), the runner and encoder warmup
  methods of the model, and the pinned revision in the tests and the READMEs.
- `test_config.py`: the config of the pinned checkpoint from each config form,
  the weight mappings against the tensor names of the pinned checkpoint, the
  window and slice arithmetic, the rejected configurations, the prefill
  chunking and TP checks, the encoder-cache write rows, and the shapes of the
  encoder warmup inputs.
- `test_tiny_model_cpu.py`: a tiny random checkpoint (2 text layers and 2
  audio layers with the head geometry and the intermediate sizes of the real
  checkpoint) on 2 CPU ranks (TP 2, encoder TP 2). The shards of the
  production `load_weights` put back together give the checkpoint;
  `embed_multimodal` writes audio embeddings that match the HF audio tower and
  projector; an audio prefill with the merged embeddings and padding slots,
  then one decode step, give the HF logits; the decode MLP matches HF. The
  comparisons are three-way (FP32 HF, BF16 HF, the model).
- `test_tiny_e2e_cpu.py`: an audio request with the tiny checkpoint through
  vLLM in CPU mode at TP 1, from the front end's processor to the on-device
  encoder cache and the decode steps, against HF in FP32 and BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/audioflamingo3/test/unit -v --timeout=3600
```

On vLLM Neuron 0.32.0.1.3.0, on the host CPU of the `trn2.48xlarge` of the
validation report: 28 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
audio encoder, the audio merge and the decoder on the CPU paths of the
kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 2 and LNC 2: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 2 (audio encoder TP 2) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [nvidia/music-flamingo-hf](https://huggingface.co/nvidia/music-flamingo-hf)
at revision `e560c33247f20e2f735c87ce9adebb8e53befe69`, the revision that the
tests pin. The tests read a local snapshot of that revision through
`MUSIC_FLAMINGO_CHECKPOINT_DIR`. The server got the Hub id with `--revision`,
and its weight loader read the safetensors files of the Hub's default branch,
which is at the same revision.

The integration test and the server ran with `OMP_NUM_THREADS=1`,
`NEURON_LOGICAL_NC_CONFIG=2` and the three timeouts under Usage in their
environment, and with `"logical_nc_config": 2` in their configuration. The
integration test ran with `-v -s --timeout=14400`. The workers logged LNC 2,
24.00 GiB of HBM per logical NeuronCore and 7.71 GiB of model weights per
rank. TP 2 uses 2 of the 64 logical NeuronCores of the instance (4 physical
NeuronCores).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU, the command under Testing with `--timeout=1800` | 28 passed, 0 failed, 0 skipped (55.54 s) |
| `test_model_accuracy[1-1024]` | TP 2, LNC 2, audio encoder TP 2, BF16, batch 1, model length 1,024, one-step prefill, 3 prompts × 16 greedy tokens (the 123-token audio prompt with the 4-second clip, and text prompts of 6 and 11 tokens), on-device greedy sampling | PASSED (339.528 s) on the per-prompt two-way check: 3/3 prompts within every `TOL_MAP` bound, no argmax divergence. Aggregate σ-ratio 1.0198 > 1.0 and `agg_bc` FAIL. `pp_max_linf_1.5x` 3/3 and `pp_max_l2_1.5x` 3/3 (not asserted) |
| `test_model_accuracy[4-1024]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (369.804 s) on the per-prompt two-way check: 3/3 prompts within every `TOL_MAP` bound, no argmax divergence. Aggregate σ-ratio 1.0198 > 1.0 and `agg_bc` FAIL. `pp_max_linf_1.5x` 3/3 and `pp_max_l2_1.5x` 3/3 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/audioflamingo3` (the plugin entry point registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 677-token text prompt (a synthetic ledger of 21 trade records and a request for a report), `max_tokens` 256, `temperature` 0, `ignore_eos` | passed: 677 prompt tokens, 256 completion tokens (933 of the 1,024 positions), `finish_reason` `length`, 5.7 s |

The integration test took 710.25 s for both cases, including the HuggingFace
reference (computed once, in 65.73 s, then read from the cache) and the graph
compilation of each case.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its greedy completion are
`' The ledger contains 21 records, each detailing a specific d'`. The prompt
has 21 records; after a summary, the completion starts to copy the ledger
from record 1. The smoke does not check the content against the ledger.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-1024]` | 1/3, audio: the 4-second clip and `Describe this audio.` (123 tokens) | PASSED | 0.0228 at token 10 | 0.0228 at token 10 | 0.0276 at token 8 | 0.0353 at token 8 | 0.0000 (none) |
| `[1-1024]` | 2/3, `The color of the sky is` | PASSED | 0.0104 at token 14 | 0.0130 at token 0 | 0.0172 at token 5 | 0.0190 at token 11 | 0.0000 (none) |
| `[1-1024]` | 3/3, `A short summary of the history of the printing press:` | PASSED | 0.0120 at token 8 | 0.0120 at token 8 | 0.0120 at token 8 | 0.0191 at token 0 | 0.0000 (none) |
| `[4-1024]` | 1/3, audio (as above) | PASSED | 0.0228 at token 10 | 0.0228 at token 10 | 0.0276 at token 8 | 0.0353 at token 8 | 0.0000 (none) |
| `[4-1024]` | 2/3, `The color of the sky is` | PASSED | 0.0104 at token 14 | 0.0130 at token 0 | 0.0172 at token 5 | 0.0190 at token 11 | 0.0000 (none) |
| `[4-1024]` | 3/3, `A short summary of the history of the printing press:` | PASSED | 0.0120 at token 8 | 0.0120 at token 8 | 0.0120 at token 8 | 0.0191 at token 0 | 0.0000 (none) |

Neuron against the CPU BF16 reference. Token N is the N-th generated token (0
is the first); the log gives the position, not the token text. Every
generated token of every prompt passed: 16 per prompt in `[1-1024]` and 64
per prompt (16 in each of 4 batch rows) in `[4-1024]`. In `[4-1024]` the
per-row maxima are the same in all 4 rows. Before it compares, the validator
removes a constant shift from the logits; the largest shift was 0.172246,
0.286440 and 0.217722 (prompts 1 to 3) in `[1-1024]`, and 0.172246, 0.286440
and 0.217726 in `[4-1024]`.

The audio prompt took two engine requests in each case, the text prompts one
each. The validator follows the FP32 greedy sequence: at generated token 12
of the audio prompt the Neuron greedy token is not the FP32 greedy token, so
the validator sent the prompt again with the FP32 tokens 0 to 12 appended
(136 prompt tokens, from the logged input rate) and validated tokens 13 to
15 from that request. At token 12, as at every other token, the Neuron token
is the argmax of the CPU BF16 reference (divergence 0.0000), so the CPU BF16
reference leaves the FP32 greedy sequence at the same token.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 3/3 prompts). The aggregate criteria do not hold: the σ-ratio is
1.0198 (> 1.0) and `agg_bc` is FAIL in both cases (the cross-prompt
Bhattacharyya coefficient is below 0.99 at 4 of the 16 generated tokens,
lowest 0.9545 at token 5). The test asserts `result.passed` and that vLLM's
prompt ids equal the HF prompt ids. It does not assert `PER_PROMPT_CHECKS`,
because every prompt passes the two-way check.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only; its L-inf and L2 values in `[4-1024]` are the same as in
`[1-1024]`:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-1024]` | 1/3 (audio) | 0.0426 | 0.0388 | 0.91x | 0.0822 | 0.0785 | 0.95x |
| `[1-1024]` | 2/3 | 0.0280 | 0.0273 | 0.98x | 0.0583 | 0.0573 | 0.98x |
| `[1-1024]` | 3/3 | 0.0123 | 0.0167 | 1.36x | 0.0261 | 0.0262 | 1.00x |
| `[4-1024]` | 1/3 (audio) | 0.0426 | 0.0388 | 0.91x | 0.0822 | 0.0785 | 0.95x |
| `[4-1024]` | 2/3 | 0.0280 | 0.0273 | 0.98x | 0.0583 | 0.0573 | 0.98x |
| `[4-1024]` | 3/3 | 0.0123 | 0.0167 | 1.36x | 0.0261 | 0.0262 | 1.00x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. Both
hold for all 3 prompts in both cases (`pp_max_linf_1.5x` 3/3,
`pp_max_l2_1.5x` 3/3).

Token by token, the Neuron error is 1.5 × the CPU BF16 error or more at 4
tokens: prompt 2, token 5 (L2 0.0187 against 0.0086, 2.17x) and token 13
(L2 2.17x), and prompt 3, token 12 (L-inf 0.0074 against 0.0044, 1.70x) and
token 5 (L2 0.0068 against 0.0039, 1.76x). The audio prompt stays below
1.5 × at every token (largest ratio 1.34x, L-inf at token 6). The per-token
checks that the log prints for information are `pp_tok_linf_1.5x` 2/3,
`pp_tok_l2_1.5x` 1/3, `pp_tok_linf_2.0x` 3/3 and `pp_tok_l2_2.0x` 2/3 in both
cases. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of France is Paris. The capital of Franc'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' A sequence of numbers in which each number is the sum of th'` |

The prompts go to the model as plain text, without the chat template. The
first output repeats its sentence until `max_tokens`; the third describes the
Fibonacci sequence in prose.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `AudioFlamingo3ForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Whisper-style audio encoder, projector and Qwen2 text decoder, BF16 |
| Parallelism | TP 2 at LNC 2 on one `trn2.48xlarge` (14 Q heads and 2 KV heads per rank); audio encoder TP 2 (10 heads per rank) |
| Context length | `--max-model-len 1024`; the integration test prompts have 123 tokens (audio) and 6 and 11 tokens (text), plus 16 generated tokens (139 positions at most); the long-prompt serve smoke has a 677-token text prompt and 256 generated tokens (933 positions) and checks only the lengths |
| Prefill | One step per prompt (segmented prefill off) |
| Audio encoder | One 1536-token attention block per 30-second window; one graph of one block (clips up to 30 seconds) |
| Registration | `pip install -e contrib/models/audioflamingo3` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `OMP_NUM_THREADS=1`, `--max-num-batched-tokens 1024`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"audio": 1}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- Only TP 2 at LNC 2 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees, other encoder TP degrees, encoder data parallelism and LNC 1 are
  untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test reaches 139 positions: its longest prompt is the 123-token
  audio prompt, with 16 generated tokens. Longer contexts are untested by the
  logit test: the long-prompt serve smoke checks only the prompt length, the
  completion length and the finish reason of one 677-token text prompt with
  256 generated tokens (933 positions). A sequence that fills all 1,024
  positions, and a `--max-model-len` above 1024 (up to the checkpoint's
  32768), are untested.
- Clips longer than 30 seconds, encoder graphs with more than one block and
  more than one clip in one prompt are untested. The integration test and the
  CPU tests run one 4-second clip.
- The audio request through `/v1/chat/completions` and the offline `LLM(...)`
  example in Usage were not run as written. The serve smokes send text
  prompts to `/v1/completions` only. Audio input ran only in the integration
  test, which builds its engine with the same TP, LNC, model length, prefill
  bucket and encoder config (and `max_num_seqs` equal to its batch size),
  plus the logit-validation arguments and its own registration, and sends the
  clip through `LLM.generate`.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill, decode context-length buckets, LoRA, speculative
  decoding, non-greedy on-device sampling, the disaggregated encoder roles,
  precomputed audio embeddings, and a dataset accuracy evaluation.
- `nvidia/audio-flamingo-3-hf` and other Audio Flamingo 3 checkpoints are
  untested.
