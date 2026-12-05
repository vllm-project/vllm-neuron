# MiniCPM-o 2.6 (text decoder, MiniCPM-o-2_6)

Serve the text path of MiniCPM-o 2.6 (`openbmb/MiniCPM-o-2_6`) with vLLM on
AWS Trainium through the `vllm-neuron` plugin: the Qwen2 text decoder (28
layers, 28 Q heads and 4 KV heads of dimension 128, a QKV bias, 1D RoPE) and
its separate `lm_head`, in BF16. The SigLIP vision tower, the resampler, the
Whisper audio tower and its projector, and the TTS head are not implemented:
the model takes text in and gives text out. `src/README.md` describes the
architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/minicpmo
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `MiniCPMO`, the architecture in the checkpoint's `config.json`, in
every vLLM process. `vllm serve` and `LLM(...)` then find the architecture
with no other setup.

vLLM has its own class for `MiniCPMO` (its multimodal MiniCPM-o model), and
this registration replaces it while the package is installed. The factory
does not implement vLLM's multimodal interface, so vLLM serves the checkpoint
as a text model that takes text prompts only, where vLLM's class also takes
image, video and audio input.

The commands below use the configuration that the tests set up: TP 4 at LNC 1
on one `trn2.48xlarge` (4 of its 128 logical NeuronCores; 7 Q heads and 1 KV
head per rank), a 2048-token model length and one-step prefill. Each rank
holds about 3.9 GB of the BF16 text decoder and `lm_head` weights in its
12 GiB of HBM.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve openbmb/MiniCPM-o-2_6 \
    --host 127.0.0.1 --port 8000 \
    --revision cf0b69a6118cd3b2c90bb37f3f4366e2fba802ab \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--trust-remote-code`: the checkpoint's config class (`MiniCPMOConfig`) and
  tokenizer class (`MiniCPMOTokenizerFast`) are code files of the checkpoint.
  Without the flag, vLLM stops with "The repository ... contains custom code
  which must be executed to correctly load the model". The model code of
  this folder does not use the checkpoint's modeling code.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. Unless segmented prefill is on
  (`kv_segment_size_buckets`), the factory rejects a smaller value, because a
  later chunk would not see the earlier ones.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config, the code files and the tokenizer. The weight
  loader reads the safetensors files of a Hub id from the Hub's default
  branch, so to serve the weights of the pinned revision, download that
  revision and pass its local directory as the model.

Then send a chat request. MiniCPM-o 2.6 is a chat model, and
`/v1/chat/completions` applies the chat template of the checkpoint's
tokenizer. Raw completions of short code prompts can loop: for
`def fibonacci(n):` the HF FP32 reference of the checkpoint continues with
`# # Fibonacci sequence` and then repeats `#`.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "openbmb/MiniCPM-o-2_6",
        "messages": [{"role": "user", "content": "def fibonacci(n):"}],
        "max_tokens": 64,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="openbmb/MiniCPM-o-2_6",
    revision="cf0b69a6118cd3b2c90bb37f3f4366e2fba802ab",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=4,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=64)
messages = [{"role": "user", "content": "def fibonacci(n):"}]
for output in llm.chat(messages, sampling_params):
    print(output.outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2 (`trn2.48xlarge`) | Working (TP 4, LNC 1)           | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only; everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/openbmb/MiniCPM-o-2_6/tree/cf0b69a6118cd3b2c90bb37f3f4366e2fba802ab>
  — the revision that the tests pin. Set `MINICPMO_CHECKPOINT_DIR` to a local
  snapshot of that revision to skip the download. The model card releases the
  weights and the code under the Apache License 2.0.

Other MiniCPM-o and MiniCPM-V checkpoints are untested. The config and the
factory reject tied embeddings (the model loads the separate
`llm.lm_head.weight`), `use_sliding_window=True`, a `hidden_act` other than
`silu`, a RoPE type other than `default`, a quantization other than BF16, a
TP degree that does not divide the Q heads, the KV heads (or a multiple of
them), the MLP intermediate size or the vocabulary, and a prompt that can
take more than one prefill step without segmented prefill.

## Testing

The tests load `src/` by file location through `test/_local_src.py`, so they
need neither the repository root on `sys.path` nor the `pip install`.
`test/minicpmo_reference.py` holds the pinned revision, the HF reference
loader, the tiny random checkpoints and the attention metadata of the CPU
tests. Every contrib model has a `test/integration/test_model.py`, so collect
one model per pytest invocation, or pass `--import-mode=importlib`.

The HF reference of every test is the transformers `Qwen2ForCausalLM` with the
`llm.*` tensors of the checkpoint. The HF `MiniCPMO` class keeps its text
decoder as a `Qwen2ForCausalLM` and runs it on the token embeddings of a
text-only prompt. The checkpoint's own modeling code does not import in the
vLLM Neuron 0.32 image: it imports `soundfile`, which the image does not have,
and `WHISPER_ATTENTION_CLASSES`, which transformers 5 removed.

### Integration test

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 4
and LNC 1 in two cases, `test_model_accuracy[1-2048]` and `[4-2048]` (batch 1
and batch 4, model length 2,048, each prompt prefilled in one step). Each case
validates the raw logits of the two prompts `The color of the sky is` and
`A short summary of the history of the printing press:` (6 and 11 tokens),
16 generated tokens each, against the HF reference (Neuron, CPU BF16 and CPU
FP32) with the template tolerance map, and asserts `result.passed`. The model
scores 151,700 ids and the tokenizer reports a base vocabulary of 151,643, so
the test requests the logits of all 151,700 ids itself. It needs 4
NeuronCores of one `trn2.48xlarge`:

```bash
export MINICPMO_CHECKPOINT_DIR=/path/to/MiniCPM-o-2_6  # optional
pytest contrib/models/minicpmo/test/integration/test_model.py \
    -v -s --timeout=7200
```

Without `MINICPMO_CHECKPOINT_DIR`, the test downloads the configs, the code
files, the tokenizer and the safetensors shards of the pinned revision (about
17 GB). The test registers the architecture in its own process, so it does
not need the `pip install`. vLLM's engine-core and worker processes inherit
that registration through the `fork` start method, and the test fails early
unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware. It reads `config.json`, the config
code files and `model.safetensors.index.json` of the pinned revision from
`MINICPMO_CHECKPOINT_DIR`, or downloads them from the Hub (no weights).

- `test_registration.py`: the entry point, the lazy `register()`, vLLM's own
  `MiniCPMO` class that the registration replaces, and vLLM's view of the
  factory (a text generation model, not a pooling or multimodal model).
- `test_config.py`: the text config of the pinned checkpoint from the HF
  config object (with `trust_remote_code=True`), the `config.json` dict and
  the checkpoint path; the rejected configurations; the TP head layout and
  the MLP chunks; the zero padding of the MLP loaders; and the pinned revision
  in the tests and this README.
- `test_decode_qkv_bias.py`: the decode attention kernel in the NKI CPU
  simulator on the TP 4 layout of one rank, with a K bias of the size of the
  MiniCPM-o 2.6 one (up to 164). With the FP32 bias of `decode_qkv_bias` the
  K that the kernel writes into the cache is the single BF16 rounding of the
  FP32 projection plus bias, and the torch fallback keeps the BF16 bias.
- `test_weight_mapping.py`: the mappings read exactly the 339 `llm.*` tensors
  of the checkpoint index and none of the vision, resampler, audio, audio
  projector or TTS tensors.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the head geometry of
  MiniCPM-o 2.6 on 4 CPU ranks (TP 4) under `MPExecutor`. It checks that the
  shards of `load_weights` put back together give the checkpoint, and
  compares the logits with the HF reference (FP32 and BF16, three-way) for a
  padded prefill whose padding slots (-1) must not reach the last KV block, a
  two-chunk segmented prefill and batch-2 decode steps.
- `test_vllm_engine_cpu.py`: a tiny random checkpoint with the config of the
  pinned revision (and its config code files) through the vLLM `LLM(...)`
  pipeline at TP 1, with `trust_remote_code=True`: the architecture resolves
  to this folder's factory as a text model, the factory ignores the default
  encoder config that the plugin fills in for a config with a `vision_config`,
  and the first greedy token matches the FP32 HF reference. The engine core
  runs in the test process, so this file runs after `test_tiny_model_cpu.py`,
  whose forked ranks need a clean distributed state (pytest runs the files in
  name order).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/minicpmo/test/unit -v
```

In `test_tiny_model_cpu.py` the NKI kernels run their torch fallbacks, and
`test_decode_qkv_bias.py` and `test_vllm_engine_cpu.py` run them in the NKI
CPU simulator. The unit tests thus cover how the model drives the kernels,
not the compiled device graphs.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-05)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint `openbmb/MiniCPM-o-2_6` at revision
`cf0b69a6118cd3b2c90bb37f3f4366e2fba802ab`, the head of its default branch,
for the tests and the server. TP 4 at LNC 1 uses 4 of the 128 logical
NeuronCores of the instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native` | 20 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 4, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (189.3 s) on the per-prompt two-way check, 2/2 prompts within the bounds |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (253.1 s) on the per-prompt two-way check, 2/2 prompts within the bounds |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/minicpmo`; `/v1/completions`, `temperature` 0, `max_tokens` 32, one raw prompt per request | Passed, 3 of 3 prompts, 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, one 1,447-token prompt (a synthetic ledger of 46 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 1,447 prompt tokens, 512 completion tokens, `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0131 at token 0 | 0.0160 at token 7 | 0.0167 at token 9 | 0.0167 at token 9 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0078 at token 1 | 0.0105 at token 0 | 0.0106 at token 8 | 0.0115 at token 1 | none (max 0.0000) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0131 at token 0 | 0.0160 at token 7 | 0.0167 at token 9 | 0.0167 at token 9 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0078 at token 1 | 0.0105 at token 0 | 0.0106 at token 8 | 0.0115 at token 1 | none in any of the 4 rows (max 0.0000) |

Neuron against the CPU BF16 reference (FP32 baseline), 16 generated tokens
per prompt and batch row (token 0 is the first generated token); the maxima
of `[4-2048]` are the same in all 4 rows. Both cases pass on the per-prompt
two-way check: both prompts are within every bound, and the Neuron greedy
token equals the FP32 greedy token and the CPU BF16 argmax at every generated
token, in every row. The aggregate criteria do not pass: the aggregate
σ-ratio is 1.0092 (above 1.0) and `agg_bc` fails in both cases.
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both cases; the test
asserts only `result.passed`.

Largest error against the FP32 reference over the 16 generated tokens of each
prompt (normalized L∞ and L2, from the three-way table of `[1-2048]` and of
row 0 of `[4-2048]`, which have the same maxima). `pp_max_linf_1.5x` and
`pp_max_l2_1.5x` count a prompt when its Neuron maximum is below 1.5x its CPU
BF16 maximum:

| Prompt | CPU BF16 L∞ | Neuron L∞ | Ratio | CPU BF16 L2 | Neuron L2 | Ratio |
|---|---|---|---|---|---|---|
| 1/2, `The color of the sky is` | 0.0708 (token 13) | 0.0650 (token 13) | 0.92 | 0.1170 (token 13) | 0.1067 (token 13) | 0.91 |
| 2/2, `A short summary of the history of the printing press:` | 0.0242 (token 8) | 0.0185 (token 8) | 0.76 | 0.0407 (token 8) | 0.0318 (token 8) | 0.78 |

#### Serve smoke

| Prompt | Start of the completion (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris.  The capital of the United States is Washington, D.C'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' # # Fibonacci sequence # # # # # # # # # # # # # # # # # # '` |

The 32-token output for `def fibonacci(n):` is the same text as the greedy
output of the HF FP32 reference for that raw prompt, which is why the request
under Usage goes to `/v1/chat/completions`. The long-prompt smoke checks only
the token counts and the finish reason, not the text; its completion starts
`' The following is a detailed report that summarizes the ledg'`.

### Model configuration

The architecture class is `MiniCPMO`, the `architectures` field of the
checkpoint (`src/factory.py` validates the config and builds `src/model.py`).
It is a dense model, so there is no expert parallelism. At TP 4 each rank holds
7 Q heads, 1 KV head, 4,736 of the 18,944 MLP columns (padded with zeros to two
chunks of 2,432) and 37,925 vocabulary rows of the embedding and the
`lm_head`.

### Exceptions

- **Text only.** Image, video and audio input and speech output are not
  implemented; the checkpoint's vision, resampler, audio and TTS tensors are
  not loaded.
- **Not tested on device:** TP 1 (it runs only in the CPU unit tests) and
  TP 2 (the model accepts it), LNC 2, more than one node, Trn3, and vLLM
  Neuron versions other than 0.32.0.1.3.0.
- **Context and batch:** logits are validated for 2 short prompts at batch 1
  and 4 (the same prompt in every row), 16 generated tokens each; the
  1,447-token serve request has no logit check. Longer prompts, other batch
  sizes, a sequence that fills all 2,048 positions, and model lengths above
  2048 (the checkpoint has 32768) are untested.
- **Not supported:** quantization, sliding windows, RoPE scaling and tied
  embeddings (the config and the factory refuse them); the FP8 KV cache is
  not implemented.
- **Not tested:** prefix caching, LoRA, speculative decoding, segmented
  (chunked) prefill on a device (it runs only in the CPU unit tests),
  non-greedy on-device sampling and asynchronous scheduling.
- **No dataset evaluation and no performance figures.** The serve smoke
  checks that each completion is non-empty; it does not compare the outputs
  with a reference.
- **Not run on device:** other MiniCPM-o and MiniCPM-V checkpoints, the
  `/v1/chat/completions` request under Usage, and the `LLM(...)` example as
  written (`test_model_accuracy[4-2048]` builds an engine with its settings
  plus the logit options of the test, and calls `generate`, not `chat`).
