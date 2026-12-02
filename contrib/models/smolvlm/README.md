# Contrib Model: SmolVLM text decoder (SmolVLM2-2.2B-Instruct)

[SmolVLM2-2.2B-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct)
is a 2.2B-parameter vision-language model (`SmolVLMForConditionalGeneration`,
`model_type` `smolvlm`): a SigLIP vision encoder and a pixel-shuffle connector
in front of a Llama text decoder with 24 layers, hidden size 2048, 32 query
heads and 32 KV heads of size 64, a SiLU MLP of size 8192, the default RoPE
with theta 130000 and a 49280-token vocabulary with a separate LM head. The
checkpoint stores FP32 weights.

This folder serves the **text decoder** of the checkpoint with vLLM on AWS
Trainium2 through the `vllm-neuron` plugin, in BF16 with tensor parallelism,
for **text prompts only**. The vision encoder and the connector are not
implemented, so image inputs are not supported. See
[src/README.md](src/README.md) for the architecture and the per-feature
status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below states
> what the tests cover, and the validation report records their results.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/smolvlm
```

The install makes `src/` importable as the `smolvlm_neuron` package and adds a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`SmolVLMForConditionalGeneration` in every vLLM process (the API server, the
engine core and each tensor-parallel worker), so `vllm serve` and `LLM(...)`
find it with no other setup. vLLM ships its own
`SmolVLMForConditionalGeneration`, which accepts image inputs; this
registration replaces it with the Neuron text decoder while the package is
installed. The Neuron class declares no multimodal support, so vLLM serves
the checkpoint as a text generation model, and the vision weights of the
checkpoint are not loaded. `pip uninstall vllm-neuron-contrib-smolvlm`
removes the registration.

Three settings are specific to this model:

- **Serve in BF16.** Pass `--dtype bfloat16`. The checkpoint stores FP32
  weights; the implementation supports only the BF16 served dtype (the
  factory rejects others) and casts each weight when it loads it.
- **Use a TP degree that divides the 32 heads, the intermediate size of 8192
  and the 49280-token vocabulary.** The device test uses TP 16 (2 query heads
  and 2 KV heads on each rank).
- **Prefill every prompt in one step, as the tested setup does.** The
  commands below set `--max-num-batched-tokens` equal to `--max-model-len`.
  A smaller token budget splits a long prompt into several prefill steps,
  which needs the plugin's segmented prefill (a budget of 512, 1024, 2048,
  4096 or 8192, or `kv_segment_size_buckets`); that path is not tested, and
  the factory rejects the other chunked configurations (see
  [src/README.md](src/README.md#prefill-attention)).

### Serve with the OpenAI-compatible server

```bash
vllm serve HuggingFaceTB/SmolVLM2-2.2B-Instruct \
    --revision be92141c8d0ceb98596a923c308ac2bbb4a7c466 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

`--host 127.0.0.1` keeps the server local to the host; it listens on port
8000. This is the configuration of the batch-4 case of the integration test:
a 2048-token model length, one prefill step of up to 2048 tokens per prompt,
and up to 4 sequences in a decode step.

- **LNC.** `"logical_nc_config": 1` selects LNC 1, the default of vLLM Neuron
  0.32.0.1.3.0. It is set explicitly so that a `NEURON_LOGICAL_NC_CONFIG`
  from the environment does not change it (on Kubernetes the Neuron device
  plugin sets 2). At LNC 1, TP 16 uses 16 of the 128 logical NeuronCores of a
  `trn2.48xlarge` (16 physical cores), with 12 GiB of HBM per rank; in the
  validation run each worker logged 0.21 GiB of BF16 model weights.
- **Prefill.** `--max-num-batched-tokens 2048` equals the model length, so
  every prompt prefills in one step, without segmented prefill.
- **Buckets.** The two bucket lists compile one prefill graph and one decode
  graph instead of a ladder of each.
- **Context.** The logit test validates two one-sentence prompts (6 and 11
  tokens) and their first 16 generated tokens at this 2048-token model
  length. A serve smoke ran one 1,450-token prompt with 512 generated tokens
  and checked only that the server returned every token. Accuracy on
  longer prompts is untested, and so are model lengths above 2048, up to the
  checkpoint's 8192 positions.
- **Sampling.** `all_greedy` makes every request greedy; remove it (and
  `--no-async-scheduling`) to serve sampled requests, a path that was not run
  for this model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
        "prompt": "The color of the sky is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With `pip install -e contrib/models/smolvlm` the architecture is registered
# in every vLLM process; no registration call is needed here.
llm = LLM(
    model="HuggingFaceTB/SmolVLM2-2.2B-Instruct",
    revision="be92141c8d0ceb98596a923c308ac2bbb4a7c466",
    tensor_parallel_size=16,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The color of the sky is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, register the factory from your script before you build
`LLM(...)` (option 1 in [contrib/README.md](../../README.md)), with `src/`
copied into your application:
`ModelRegistry.register_model("SmolVLMForConditionalGeneration", SmolVLMForConditionalGeneration)`.
The engine core and the TP workers inherit that registration only under the
default `fork` start method, so leave `VLLM_WORKER_MULTIPROC_METHOD` unset.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True`; `test/unit/test_smolvlm_tiny_e2e.py` shows a complete
CPU-mode configuration.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 16, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

| Feature | Status |
|---|---|
| Text prompts, FP32 checkpoint, BF16 serving | Supported (other served dtypes are rejected by the factory) |
| Image input | Not supported (the vision encoder and the connector are not implemented) |
| Tensor parallelism | TP 16 at LNC 1 (integration test). The decode branch of TP 16 (2 KV heads per rank) is CPU-tested with a tiny model at TP 2. No test in this folder runs a TP other than 16 on device |
| Context length | 2048-token model length. The integration test validates the logits of the first 16 generated tokens after each of two one-sentence prompts (6 and 11 tokens). The long-prompt serve smoke runs one 1,450-token prompt and 512 generated tokens (1,962 tokens in all) and checks only that every token is returned. Accuracy past the short prompts, and model lengths above 2048 (the checkpoint has 8192 positions), are untested |
| Batch size | 1 and 4 (integration test) |
| Prefill | Full prefill, one step per prompt (integration test; the 1,450-token prompt of the long-prompt serve smoke fits the 2,048-token budget, so it also prefills in one step). Segmented prefill (a token budget below the model length) is untested. Chunked prefill without segmented prefill is rejected by the factory |
| Prefix caching | Not validated (every test disables prefix caching) |
| Speculative decoding, quantized checkpoints, FP8 KV cache, data parallelism | Not tested |

## Example Checkpoints

- <https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct> (Apache 2.0) —
  the tests pin revision `be92141c8d0ceb98596a923c308ac2bbb4a7c466`.

Other `SmolVLMForConditionalGeneration` checkpoints are untested. The factory
and the config reject, when the model is built:

- a served dtype other than BF16, and a quantization other than `bf16`;
- a text decoder with a RoPE type other than the default (for example
  `llama3` RoPE scaling);
- attention or MLP bias;
- an activation other than `silu`;
- a TP degree that does not divide the heads, the intermediate size or the
  vocabulary;
- `--max-num-batched-tokens` below `--max-model-len` without segmented
  prefill.

## Testing

The integration test serves the model through vLLM at TP 16 and LNC 1 on one
`trn2.48xlarge` and validates its logits against a HuggingFace reference:
batch 1 and batch 4, a 2048-token model length, the two one-sentence prompts
defined in the test file (text only), 16 generated tokens per prompt and the
template's tolerance map. The reference is the built-in transformers
`SmolVLMForConditionalGeneration` on text input. The test asserts only
`result.passed`, which is true when every prompt passes the two-way check
against the CPU BF16 reference, or the aggregate σ-ratio is at most 1.0, or
the aggregate Bhattacharyya check passes. The test needs 16 logical
NeuronCores, and the HF reference runs the model on the host CPU in FP32 and
BF16:

```bash
SMOLVLM_CHECKPOINT_PATH=/path/to/SmolVLM2-2.2B-Instruct \
VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/smolvlm/test/integration/test_model.py -v -s --timeout=7200
```

Without `SMOLVLM_CHECKPOINT_PATH` the test downloads the pinned revision.

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, and the test fails early when `VLLM_WORKER_MULTIPROC_METHOD`
selects another start method.

Every contrib folder has a `test/integration/test_model.py`, so run the tests
of one model folder per pytest invocation, or pass `--import-mode=importlib`.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_smolvlm_src`, so no test needs the repository root on `sys.path`.
`test/conftest.py` puts the `test/` directory on `sys.path`, and shuts down
the plugin's `MPExecutor` worker pool at the end of the session; without that
pytest prints its summary and then does not exit.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint download are needed. The tests read the
pinned `config.json` from `test/smolvlm_test_utils.py` and build a tiny
random-weight SmolVLM checkpoint with the SmolVLM2 text layout in a temporary
directory:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/smolvlm/test/unit/ -v -s --timeout=1800
```

| File | Covers |
|---|---|
| `test_smolvlm_config.py` | Plugin entry point and vLLM model protocol (text generation, no multimodal support), the pinned revision in the tests and READMEs, config parse (transformers 5 `rope_parameters`, raw `config.json`, plain dict), factory guards (quantization, RoPE type, bias, activation, served dtype, chunked prefill without segmented prefill), RoPE against the HF Llama RoPE, weight-map coverage against the HF model and a saved checkpoint (the vision keys are not read), TP 16 head split and the weight-loader shards on each TP 16 rank |
| `test_smolvlm_tiny_e2e.py` | The full vLLM pipeline at TP 2 (2 KV heads per rank, the decode branch of TP 16): registration, FP32-to-BF16 load that skips the vision weights, prefill with padding slots, 8 decode steps across a KV block boundary, on-device greedy sampling, full-vocabulary raw logits against HF teacher forcing |

The tiny end-to-end test starts vLLM worker processes, whose message queues
reserve a few hundred MiB of `/dev/shm`. It skips itself when less than
512 MiB is free; run it on a host or in a container with a larger `/dev/shm`
(for example `docker run --shm-size=1g`).

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 16 and LNC 1: the CPU unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint:
[HuggingFaceTB/SmolVLM2-2.2B-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct)
at revision `be92141c8d0ceb98596a923c308ac2bbb4a7c466`, the revision that the
tests pin. The integration test read a local snapshot of that revision
through `SMOLVLM_CHECKPOINT_PATH`. The server read the Hub id with
`--revision be92141c8d0ceb98596a923c308ac2bbb4a7c466`, as in Usage.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance, and
the container environment set `NEURON_LOGICAL_NC_CONFIG=2`. The test and the
server set `"logical_nc_config": 1`, which takes precedence; in both, the
plugin logs "NEURON_LOGICAL_NC_CONFIG is 2, but
additional_config.logical_nc_config is 1. The LNC degree is 1. Set only one
of the two, or set both to the same value." and "The LNC degree of this
process is 1, from additional_config.logical_nc_config." Every worker logs `trn2, LNC 1`, 12.00 GiB of HBM per logical NeuronCore and
0.21 GiB of model weights per rank. TP 16 uses 16 of the 128 logical
NeuronCores of the instance. vLLM logs a KV cache of 289,376 tokens. The
integration test and the server ran with `VLLM_NEURON_BACKEND=neuron_native`,
and pytest with `--timeout=14400`. The first case computed the HuggingFace
references on the host CPU, and the second case read them back from the
golden cache.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, default `neuron_native` backend | 16 passed, 0 failed, 0 skipped (13.12 s) |
| `test_model_accuracy[1-2048]` | TP 16, LNC 1, BF16, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (105.974 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. The aggregate σ-ratio 0.8399 ≤ 1.0 also passes; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (116.603 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence in any of the 4 rows. The aggregate σ-ratio 0.8399 ≤ 1.0 also passes; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, with `VLLM_NEURON_BACKEND=neuron_native`, after `pip install --no-deps -e contrib/models/smolvlm` (the entry point `smolvlm_neuron.plugin:register` registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,450-token prompt (a synthetic ledger of 44 trade records and a question), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,450 prompt tokens, 512 completion tokens, `finish_reason` `length`, 2.5 s |

The long-prompt smoke checks only that the prompt has at least 1,280 tokens
and that all 512 completion tokens come back; the logit test is the accuracy
check. The first 60
characters of its completion are
`'\nAssistant: Depot 1: On day 126, the depot in Quito weighed '`. The
completion goes on to restate records 1 to 4 of the ledger word for word,
with "Depot" in place of "Record"; it is not compared with a reference.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0122 at token 9 | 0.0124 at token 12 | 0.0128 at token 8 | 0.0210 at token 8 | none (0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0127 at token 9 | 0.0183 at token 14 | 0.0366 at token 0 | 0.0260 at token 9 | none (0.0000) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0122 at token 9 | 0.0124 at token 12 | 0.0128 at token 8 | 0.0210 at token 8 | none (0.0000) in all 4 rows |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0127 at token 9 | 0.0183 at token 14 | 0.0366 at token 0 | 0.0260 at token 9 | none (0.0000) in all 4 rows |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the per-row maxima are the same in all 4 rows and
equal the `[1-2048]` maxima. Before it compares, the validator removes a
constant shift from the logits; the largest shift was 0.055984 (prompt 1) and
0.041029 (prompt 2) in `[1-2048]`, and 0.055983 and 0.041029 in `[4-2048]`.
The FP32 reference continues the prompts with
`' blue.\nThe sky is blue.\nThe sky is blue.\nThe'` and
`' The printing press was invented by Johannes Gutenberg in the 15th century.'`.

No token diverges. The maximum divergence prints as 0.0000 for every prompt,
and the three-way tables mark no generated token as divergent (Neuron argmax
different from the CPU BF16 argmax). The validator follows the FP32 greedy
sequence and prompts again after the first token where the Neuron greedy
token differs from the FP32 token. The log shows one generate call per prompt
in both cases, so the Neuron greedy tokens equal the FP32 greedy tokens at all
16 positions, in every batch row.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio is 0.8399 in both cases, also
≤ 1.0, so the σ-ratio rule passes both cases as well. `agg_bc` is FAIL in
both: the cross-prompt Bhattacharyya coefficient is below 0.99 at 6 of the 16
generated tokens (5, 7, 9, 12, 13 and 14; lowest 0.9659, token 7) in both
cases. `agg_linf_1.2x` is FAIL (largest cross-prompt L-inf ratio 1.47x, token
2), while `agg_linf_1.5x`, `agg_l2_1.2x` and `agg_l2_1.5x` pass. The test
asserts only `result.passed`; the per-prompt FP32 checks `pp_max_linf_1.5x`
and `pp_max_l2_1.5x`, which the log prints for information, are 2/2 in both
cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0129 | 0.0190 | 1.47x | 0.0185 | 0.0195 | 1.05x |
| `[1-2048]` | 2/2 | 0.0213 | 0.0208 | 0.98x | 0.0219 | 0.0171 | 0.78x |
| `[4-2048]` | 1/2 | 0.0129 | 0.0190 | 1.47x | 0.0185 | 0.0195 | 1.05x |
| `[4-2048]` | 2/2 | 0.0213 | 0.0208 | 0.98x | 0.0219 | 0.0171 | 0.78x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.47x
(prompt 1, L-inf).

Token by token, the largest L-inf ratio is 1.65x (prompt 1, token 7) and the
largest L2 ratio is 1.34x (prompt 1, token 2), in both cases. Of the per-token
checks that the log prints for information, `pp_tok_linf_1.5x` is 1/2 (prompt
1 fails it at token 7), and `pp_tok_linf_2.0x`, `pp_tok_l2_1.5x` and
`pp_tok_l2_2.0x` are 2/2, in both cases. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The smoke
checks that each request returns a non-empty completion (each returned 32
tokens); it does not compare the text with a reference.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. It is a city with a rich history and culture. Paris '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return []\n    elif n == 1:\n        r'` |

### Exceptions

- **Text only.** The vision encoder and the connector are not implemented,
  and no test sends an image. vLLM's own class for this architecture accepts
  images; the class this folder registers does not.
- Tensor-parallel degrees other than 16, LNC 2, and more than one node. The
  CPU unit tests check the TP 16 head split and the weight-loader shards of
  each TP 16 rank, and run the TP 16 decode branch (2 KV heads per rank) at
  TP 2 with a tiny model, but no device run covers another TP degree.
- Trn3, and every vLLM Neuron version other than 0.32.0.1.3.0.
- Segmented (chunked) prefill: no test sets `--max-num-batched-tokens` below
  `--max-model-len`.
- Prefix caching: off in every tested configuration (see Usage).
- Accuracy of prompts longer than the two one-sentence prompts of the
  integration test: positions past those prompts and their 16 decoded tokens
  are untested, up to the 2,048-token model length. The long-prompt serve
  smoke (one 1,450-token prompt, 512 generated tokens) checks only that the
  server returns every token, not the logits.
- Model lengths above 2048 (the checkpoint has 8192 positions).
- The offline `LLM(...)` example under Usage was not run as written. The
  `[4-2048]` case of the integration test builds `LLM(...)` with the same
  parallelism, length, bucket, LNC and sampling arguments, but from a local
  snapshot of the pinned revision, with its own registration and the logit
  arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- Sampled (non-greedy) on-device sampling.
- Quantized checkpoints (the factory rejects a quantization other than
  `bf16`) and the FP8 KV cache.
- LoRA, speculative decoding, data parallelism and prompt embeddings.
- Checkpoints other than `HuggingFaceTB/SmolVLM2-2.2B-Instruct` at the
  pinned revision.
- Dataset evaluation (for example GSM8K), latency and throughput.
