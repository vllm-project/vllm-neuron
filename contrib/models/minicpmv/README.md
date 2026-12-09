# MiniCPM-V 4 (text decoder, MiniCPM-V-4)

Serve the text path of MiniCPM-V 4 (`openbmb/MiniCPM-V-4`) with vLLM on AWS
Trainium through the `vllm-neuron` plugin: the Llama text decoder (32 layers,
hidden size 2560, 32 Q heads and 2 KV heads of dimension 128, a SiLU MLP of
10,240 columns, LongRoPE with theta 10,000) and its separate `lm_head` over
73,448 ids, in BF16. The SigLIP vision tower and the resampler are not
implemented: the model takes text in and gives text out. `src/README.md`
describes the architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/minicpmv
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `MiniCPMV`, the architecture in the checkpoint's `config.json`, in
every vLLM process. `vllm serve` and `LLM(...)` then find the architecture
with no other setup.

vLLM has its own class for `MiniCPMV` (its multimodal MiniCPM-V model, which
covers several MiniCPM-V versions), and this registration replaces it while
the package is installed. The factory does not implement vLLM's multimodal
interface, so vLLM serves the checkpoint as a text model that takes text
prompts only, where vLLM's class also takes image and video input. The
factory accepts only MiniCPM-V version 4.0, whose text decoder is Llama.

The commands below use the configuration that the tests set up: TP 4 at LNC 1
on one `trn2.48xlarge` (4 of its 128 logical NeuronCores; 8 Q heads and 1 KV
head per rank, each KV head on 2 ranks), a 2048-token model length and
one-step prefill. Each rank holds about 1.8 GB of the BF16 text decoder and
`lm_head` weights in its 12 GiB of HBM.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve openbmb/MiniCPM-V-4 \
    --host 127.0.0.1 --port 8000 \
    --revision c0d840f2874630f618bb5e6b23c697de4d76f055 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--trust-remote-code`: the checkpoint's config class (`MiniCPMVConfig`)
  and tokenizer class (`MiniCPMVTokenizerFast`) are code files of the
  checkpoint (`auto_map` in `config.json` and `tokenizer_config.json`), and
  transformers has no `minicpmv` config class of its own. The model code of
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

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "openbmb/MiniCPM-V-4",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="openbmb/MiniCPM-V-4",
    revision="c0d840f2874630f618bb5e6b23c697de4d76f055",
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

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
for output in llm.generate(["The capital of France is"], sampling_params):
    print(output.outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2 (`trn2.48xlarge`) | Working (TP 4, LNC 1)                 | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only; everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/openbmb/MiniCPM-V-4/tree/c0d840f2874630f618bb5e6b23c697de4d76f055>
  — the revision that the tests pin (BF16, about 8.1 GB with the vision tower
  and the resampler, of which the text decoder and `lm_head` are about
  7.2 GB). Set `MINICPMV_CHECKPOINT_DIR` to a local snapshot of that revision
  to skip the download. The model card releases the weights and the code
  under the Apache License 2.0.

Other MiniCPM-V checkpoints are untested. The `MiniCPMV` architecture string
also names MiniCPM-V 2.6 (a Qwen2 decoder) and MiniCPM-V 4.5 (a Qwen3
decoder), which have other text decoders; the config refuses every `version`
other than 4.0, and a config without a `version`. The config and the factory
also reject tied embeddings (the model loads the separate
`llm.lm_head.weight`), `attention_bias` or `mlp_bias`, a `hidden_act` other
than `silu`, a RoPE type other than `default` and `longrope`, a non-BF16 or
quantized checkpoint, a KV cache dtype other than BF16, a TP degree that does
not divide the 32 Q heads, the MLP intermediate size or the vocabulary, or
that is neither a divisor nor a multiple of the 2 KV heads, and a prompt that
can take more than one prefill step without segmented prefill.

## Testing

The tests load `src/` by file location through `test/_local_src.py`, so they
need neither the repository root on `sys.path` nor the `pip install`.
`test/minicpmv_reference.py` holds the pinned revision, the HF reference
loader, the tiny random checkpoints and the attention metadata of the CPU
tests. Every contrib model has a `test/integration/test_model.py`, so collect
one model per pytest invocation, or pass `--import-mode=importlib`.

The HF reference of every test is the transformers `LlamaForCausalLM` with the
`llm.*` tensors of the checkpoint and a `LlamaConfig` built from the Llama
fields of `config.json`. The HF `MiniCPMV` class of the checkpoint keeps its
text decoder as a `LlamaForCausalLM` built from its `MiniCPMVConfig` (a
`LlamaConfig` subclass) and runs it on the token embeddings of a text-only
prompt; its full model would also build the vision tower and the resampler.

### Integration test

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 4
and LNC 1 in two cases, `test_model_accuracy[1-2048]` and `[4-2048]` (batch 1
and batch 4, model length 2,048, each prompt prefilled in one step). Each case
validates the raw logits of the two prompts `The human genome contains
approximately three billion base pairs of DNA, encoding the genetic
instructions for building and maintaining a human organism.` and `A short
summary of the history of the printing press:` (25 and 12 tokens with the BOS
token), 16 generated tokens each, against the HF reference (Neuron,
CPU BF16 and CPU FP32) with the template tolerance map, and asserts
`result.passed`. The model scores 73,448 ids and the tokenizer reports a base
vocabulary of 73,440, so the test requests the logits of all 73,448 ids
itself.

The template's `The color of the sky is` is not used: with this checkpoint and
the HF reference of the tests on an AMD EPYC 9R14 CPU, at generated token 2 of
that prompt the FP32 reference's top two logits, `The` (26.1606) and the
newline (26.1375), are 0.0231 apart, less than the BF16 step of 0.125 at that
magnitude, and the BF16 reference gives both 26.2500, so its argmax (the
newline) leaves the FP32 sequence at that token.

The test needs 4 logical NeuronCores of one `trn2.48xlarge` at LNC 1:

```bash
export MINICPMV_CHECKPOINT_DIR=/path/to/MiniCPM-V-4  # optional
pytest contrib/models/minicpmv/test/integration/test_model.py \
    -v -s --timeout=7200
```

Without `MINICPMV_CHECKPOINT_DIR`, the test downloads the configs, the code
files, the tokenizer and the safetensors shards of the pinned revision (about
8.1 GB). The test registers the architecture in its own process, so it does
not need the `pip install`. vLLM's engine-core and worker processes inherit
that registration through the `fork` start method, and the test fails early
unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware and runs no code of the checkpoint. It
reads `config.json` and `model.safetensors.index.json` of the pinned revision
from `MINICPMV_CHECKPOINT_DIR`, or downloads them from the Hub (no weights).

- `test_registration.py`: the entry point, the lazy `register()`, vLLM's own
  `MiniCPMV` class that the registration replaces, and vLLM's view of the
  factory (a text generation model, not a pooling or multimodal model).
- `test_config.py`: the text config of the pinned checkpoint from the
  `config.json` dict, from the transformers `LlamaConfig` object of the same
  dict (the base class of the checkpoint's config) and from the checkpoint
  path; the refused versions and RoPE settings; every factory check; the
  factory call with the encoder config that the plugin fills in; the TP head
  layout and weight shapes at TP 2, 4 and 8; the RoPE tables against the
  transformers Llama rotary embedding with the checkpoint's LongRoPE settings
  at positions 0 to 4,095 and 32,640 to 32,767; and the pinned revision in the
  tests and this README.
- `test_weight_mapping.py`: the mappings read exactly the 291 `llm.*` tensors
  of the checkpoint index and none of the vision tower or resampler tensors.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the head geometry of
  MiniCPM-V 4 and the LongRoPE settings of the pinned config (with long
  factors that differ from the short ones) on 4 CPU ranks (TP 4) under
  `MPExecutor`. It checks that the shards of `load_weights` put back together
  give the checkpoint, and compares the logits with the HF reference (FP32
  and BF16, three-way) for a padded prefill whose padding slots (-1) must not
  reach the last KV block, a two-chunk segmented prefill and batch-2 decode
  steps.
- `test_vllm_engine_cpu.py`: a tiny random checkpoint through the vLLM
  `LLM(...)` pipeline at TP 1. Its `config.json` keeps the `MiniCPMV`
  architecture, the `version` and the `vision_config` of the pinned revision
  with `model_type` `llama`, so vLLM reads it with the transformers
  `LlamaConfig`. It checks that the architecture resolves to this folder's
  factory as a text model, and that the raw logits of 4 greedy steps are
  within 5x the BF16 error of the FP32 HF reference. The engine core runs in
  the test process, so this file runs after `test_tiny_model_cpu.py`, whose
  forked ranks need a clean distributed state (pytest runs the files in name
  order).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/minicpmv/test/unit -v
```

In `test_tiny_model_cpu.py` the NKI kernels run their torch fallbacks, and
`test_vllm_engine_cpu.py` runs them in the NKI CPU simulator. The unit tests
thus cover how the model drives the kernels, not the compiled device graphs.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-04)

Every result in this section comes from one run of the code and tests in this
folder on one `trn2.48xlarge`, at TP 4 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [openbmb/MiniCPM-V-4](https://huggingface.co/openbmb/MiniCPM-V-4)
at revision `c0d840f2874630f618bb5e6b23c697de4d76f055`, the revision that the
tests pin. The integration test read a local snapshot of that revision
through `MINICPMV_CHECKPOINT_DIR`; the server loaded the checkpoint by its Hub
id with `--revision`, and the Hub's default branch is at the same revision.
The unit tests read `config.json` and `model.safetensors.index.json` of that
revision and no checkpoint weights.

The integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1` in
the environment and `"logical_nc_config": 1` in `additional_config`. The
workers log `Neuron HBM: 1.70 GiB used, 10.30 GiB free (trn2, LNC 1)` after the
weights load, and a KV cache budget from 12.00 GiB of HBM per logical
NeuronCore and 1.70 GiB of model weights. Neither log has an
`[lnc1-fallback]` line. TP 4 uses 4 of the 128 logical NeuronCores of the
instance at LNC 1.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU of the instance | 51 passed, 0 failed, 0 skipped (50.52 s) |
| `test_model_accuracy[1-2048]` | TP 4, LNC 1, BF16, batch 1, model length 2,048, one-step prefill, 2 prompts of 25 and 12 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (167.418 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, one argmax divergence (prompt 2, generated token 7) with a gap of 0.0000, within the 1-ULP bound. The aggregate σ-ratio, 1.0204, is above 1.0, and `agg_bc` is FAIL |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (212.377 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, argmax divergences at generated token 7 of prompt 2 in all 4 rows, with gaps of 0.0000, within the 1-ULP bound. The aggregate σ-ratio, 1.0204, is above 1.0, and `agg_bc` is FAIL |
| `vllm serve` smoke | The serve command under Usage, with the timeout variables, after `pip install --no-deps -e contrib/models/minicpmv`, which adds the `minicpmv_neuron` entry point (the folder declares no dependencies) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,453-token prompt (a synthetic ledger of 43 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,453 prompt tokens (one prefill step), 512 completion tokens (1,965 of the 2,048 positions), `finish_reason` `length`, 5.2 s |

The integration test took 380.70 s for both cases. The HuggingFace reference
was computed in the first case and read from the cache in the second. Both
cases and the server warmed up one prefill graph, `bucket_size=2048,
kv_segment_size=0`, and one decode graph: batch 1 and batch 4 in the two
integration cases, batch 4 in the server. Every engine reports a KV cache of
217,024 tokens.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check, and the content of
the completion is not checked. The first 60 characters of the completion are
`' The ledger above provides a detailed record of trade activi'`; the
completion goes on to list depot records in the format of the ledger.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The human genome contains approximately three billion base pairs …` | PASSED | 0.0126 at token 10 | 0.0126 at token 10 | 0.0126 at token 10 | 0.0126 at token 10 | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0124 at token 8 | 0.0124 at token 8 | 0.0124 at token 8 | 0.0124 at token 8 | at token 7, gap 0.0000 |
| `[4-2048]` | 1/2, `The human genome contains approximately three billion base pairs …` | PASSED | 0.0126 at token 10 | 0.0126 at token 10 | 0.0126 at token 10 | 0.0126 at token 10 | none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0124 at token 8 | 0.0124 at token 8 | 0.0124 at token 8 | 0.0124 at token 8 | at token 7 in all 4 rows, gap 0.0000 |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the per-row maxima are the same in all 4 rows.
Before it compares, the validator removes a constant shift from the logits;
the largest shift was 0.095059 (prompt 1) and 0.059007 (prompt 2) in both
cases. The FP32 reference continues the prompts with
`'The human genome is organized into 23 pairs of chromosomes, with one chromosome'`
and `'\nThe printing press was invented in the 15th century by Johannes Gut'`.

The argmax divergence is the gap between the Neuron logits of the Neuron
greedy token and of the CPU BF16 argmax, where the two tokens differ. At
generated token 7 of the printing-press prompt the two Neuron logits tie
(0.0000), within the 1-ULP bound, in both cases and in all 4 rows of
`[4-2048]`; the validator then continues along the reference tokens. The log
does not name the two tokens or print their FP32 and CPU BF16 logits.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). Neither aggregate rule passes them: the aggregate
σ-ratio is 1.0204 in both cases, above 1.0, and `agg_bc` is FAIL in both. The
test asserts only `result.passed`; the per-prompt FP32 checks
`pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which the log prints for
information, are 2/2 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, at the token in parentheses; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0101 (15) | 0.0118 (3) | 1.17x | 0.0122 (10) | 0.0135 (3) | 1.11x |
| `[1-2048]` | 2/2 | 0.0098 (15) | 0.0100 (3, 8) | 1.02x | 0.0130 (15) | 0.0123 (10) | 0.95x |
| `[4-2048]` | 1/2 | 0.0101 (15) | 0.0118 (3) | 1.17x | 0.0122 (10) | 0.0135 (3) | 1.11x |
| `[4-2048]` | 2/2 | 0.0098 (15) | 0.0100 (3, 8) | 1.02x | 0.0130 (15) | 0.0123 (10) | 0.95x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.17x.

Token by token, the largest printed ratios are the same in both cases: 1.38x
for L-inf, at generated token 6 of prompt 2 (CPU BF16 0.0042, Neuron 0.0058),
and 1.32x for L2, at token 14 of prompt 1 (0.0052 and 0.0069) and token 13 of
prompt 2 (0.0033 and 0.0044). The per-token checks that the log prints for
information, `pp_tok_linf_1.5x` and `pp_tok_l2_1.5x`, are 2/2 in both cases,
and so are the static checks `pp_static_0.03` and `pp_static_0.05`. The test
does not assert these checks.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.\n\nThe capital of France is Paris. This is a fact that'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 1:\n        return n\n    else:\n        return fi'` |

### Model configuration

The architecture class is `MiniCPMV`, the `architectures` field of the
checkpoint (`src/factory.py` validates the config and builds `src/model.py`).
It is a dense model, so there is no expert parallelism. At TP 4 each rank holds
8 Q heads, 1 KV head (each of the 2 KV heads on 2 ranks), 2,560 of the 10,240
MLP columns and 18,362 vocabulary rows of the embedding and the `lm_head`.

### Exceptions

Not tested or not supported:

- **Text only.** Image and video input are not implemented; the checkpoint's
  vision tower (`vpm.*`) and resampler (`resampler.*`) tensors are not loaded.
- **Other checkpoints:** only `openbmb/MiniCPM-V-4` at the pinned revision ran
  on device. MiniCPM-V 2.6 and 4.5 are refused, and other MiniCPM-V
  checkpoints are untested.
- **Layouts and versions:** only TP 4 at LNC 1 on one Trn2 node is the tested
  setup. TP 1 (it runs only in the CPU engine test), TP 2 and TP 8 (the model
  accepts them), LNC 2, Trn3, and vLLM Neuron versions other than
  0.32.0.1.3.0 are untested.
- **Context and prefill:** logits are validated for two short prompts (25 and
  12 tokens, 16 generated tokens each), each in one prefill step. The
  long-prompt smoke (1,453 prompt tokens in one prefill step, 1,965 of the
  2,048 positions) checks the lengths, not the logits or the text. Model
  lengths above 2,048 (the checkpoint has 32,768) and segmented (chunked)
  prefill on a device (it runs only in the CPU unit tests) are untested.
- **Batches:** batch sizes other than 1 and 4 in the logit test are untested,
  and the logit test puts the same prompt in every batch row. Different
  prompts in flight together ran only in the 3-prompt serve request, without
  a logit check; each of its outputs is a prefix of the output of the same
  prompt alone.
- **Untested features:** prefix caching, LoRA, speculative decoding,
  non-greedy on-device sampling, asynchronous scheduling,
  `/v1/chat/completions` with the chat template, and the offline `LLM(...)`
  example under Usage as written. The `[4-2048]` case of the integration test
  builds `LLM(...)` with the same parallelism, length, batch, LNC and bucket
  arguments, but from a local snapshot of the pinned revision, with its own
  registration and the logit arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`, greedy on-device sampling).
- **Not implemented:** quantization and the FP8 KV cache.
- **No dataset evaluation and no latency or throughput figures.**
