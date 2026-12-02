# Contrib Model: GraniteMoeShared (moe-7b-1b-active-shared-experts)

[moe-7b-1b-active-shared-experts](https://huggingface.co/ibm-research/moe-7b-1b-active-shared-experts)
is a mixture-of-experts decoder with the GraniteMoeShared architecture
(`GraniteMoeSharedForCausalLM`, `model_type` `granitemoeshared`): 40 layers,
hidden size 1536, grouped-query attention with 12 query heads and 4 KV heads of
size 128, standard RoPE, and in every layer 62 routed experts (top-6,
intermediate size 512) plus one shared expert (intermediate size 1024). It
scales the embeddings, the attention scores, the residual branches and the
logits with fixed multipliers, and has a 50257-entry vocabulary with tied
embeddings. The checkpoint stores FP32 weights (about 25.5 GB).

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. See [src/README.md](src/README.md)
for the architecture, the kernel paths and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below states
> what the tests cover, and the validation report records their results.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/granitemoeshared
```

The install makes `src/` importable as the `granitemoeshared_neuron` package
and adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`GraniteMoeSharedForCausalLM` in every vLLM process (the API server, the
engine core and each tensor-parallel worker), so `vllm serve` and `LLM(...)`
find it with no other setup. vLLM ships its own `GraniteMoeSharedForCausalLM`;
this registration replaces it with the Neuron implementation while the
package is installed. Unlike vLLM's own class, this implementation serves only
BF16, does not support structured outputs, prompt embeddings or speculative
decoding, and rejects the configurations listed under
[Example Checkpoints](#example-checkpoints) when it builds the model.
`pip uninstall vllm-neuron-contrib-granitemoeshared` removes the registration.

Four settings are specific to this model:

- **Serve in BF16.** Pass `--dtype bfloat16`. The checkpoint stores FP32
  weights and its `config.json` has no `torch_dtype`; the weight load casts
  each tensor to BF16.
- **Use LNC 2.** vLLM Neuron 0.32.0.1.3.0 defaults to LNC 1, where the BF16
  MoE kernels (`moe_cte` in prefill and `moe_block_tkg` in decode) take their
  PyTorch fallbacks, because they need 2 physical cores for each logical
  core. Set `NEURON_LOGICAL_NC_CONFIG=2` and `"logical_nc_config": 2`.
- **Use a TP degree that divides the 12 query heads and that divides, or is a
  multiple of, the 4 KV heads.** The device test uses TP 4 (3 query heads and
  one KV head on each rank).
- **Prefill every prompt in one step, as the tested setup does.** The
  commands below set `--max-num-batched-tokens` equal to `--max-model-len`.
  A smaller token budget splits a long prompt into several prefill steps,
  which needs the plugin's segmented prefill; that path is not tested, and
  the factory rejects the chunked configurations without it (see
  [src/README.md](src/README.md#prefill-attention)).

### Serve with the OpenAI-compatible server

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
vllm serve ibm-research/moe-7b-1b-active-shared-experts \
    --revision 6194d7218c3e792b939b535f5640f9c32be9b442 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

`--host 127.0.0.1` keeps the server local to the host; it listens on port
8000. This is the configuration of the batch-4 case of the integration test:
a 2048-token model length, one prefill step of up to 2048 tokens per prompt,
and up to 4 sequences in a decode step.

- **LNC.** `"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2` select
  LNC 2. At LNC 2, TP 4 uses 4 of the 64 logical NeuronCores of a
  `trn2.48xlarge` (8 physical cores), with 24 GiB of HBM per rank; in the
  validation run the workers log 3.01 GiB of BF16 model weights per rank.
- **Timeouts.** The first start compiles the graphs of the 40 MoE layers.
  `VLLM_ENGINE_READY_TIMEOUT_S` and `NEURON_LIBTORCH_COMPILATION_TIMEOUT`
  raise vLLM's engine start timeout and the graph compile timeout above
  their 600-second defaults, as a margin. In the validation run the engine
  logged 100 to 118 seconds of compilation for each start.
- **Prefill.** `--max-num-batched-tokens 2048` equals the model length, so
  every prompt prefills in one step, without segmented prefill.
- **Buckets.** The two bucket lists compile one prefill graph and one decode
  graph instead of a ladder of each.
- **Context.** The logit test validates two one-sentence prompts (6 and 11
  tokens) at this 2048-token model length. The long-prompt serve smoke of the
  validation report ran one 1,448-token prompt with 512 generated tokens and
  checks only the lengths and the finish reason. Logit accuracy at longer
  prompts, and longer model lengths up to the checkpoint's 4096 positions,
  are untested.
- **Sampling.** `all_greedy` makes every request greedy; remove it (and
  `--no-async-scheduling`) to serve sampled requests, a path that was not run
  for this model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "ibm-research/moe-7b-1b-active-shared-experts",
        "prompt": "The color of the sky is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
import os

# Set the LNC degree before vLLM Neuron is imported.
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

from vllm import LLM, SamplingParams

# With `pip install -e contrib/models/granitemoeshared` the architecture is
# registered in every vLLM process; no registration call is needed here.
llm = LLM(
    model="ibm-research/moe-7b-1b-active-shared-experts",
    revision="6194d7218c3e792b939b535f5640f9c32be9b442",
    tensor_parallel_size=4,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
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
`ModelRegistry.register_model("GraniteMoeSharedForCausalLM", GraniteMoeSharedForCausalLM)`.
The engine core and the TP workers inherit that registration only under the
default `fork` start method, so leave `VLLM_WORKER_MULTIPROC_METHOD` unset.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True`; `test/unit/test_tiny_e2e.py` shows a complete CPU-mode
configuration.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 4, LNC 2) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

| Feature | Status |
|---|---|
| FP32 checkpoint, BF16 serving | Supported (the weight load casts to BF16; a float16 checkpoint dtype is rejected by the factory). The integration test and the serve smokes ran it |
| Tensor parallelism | TP 4 at LNC 2 (integration test and serve smokes). TP 1, 2 and 4 run in the CPU tiny end-to-end test. No test in this folder runs a TP other than 4 on device |
| Context length | 2048-token model length with two one-sentence prompts (6 and 11 tokens); the integration test validates the logits of the first 16 generated tokens of each. The long-prompt serve smoke ran one 1,448-token prompt with 512 generated tokens (1,960 of the 2,048 positions) and checks only the lengths and the finish reason. Logit accuracy at longer prompts, and model lengths above 2048 (the checkpoint has 4096 positions), are untested |
| Batch size | 1 and 4 (integration test). The serve smoke sends at most 3 prompts in one request, with `--max-num-seqs 4` |
| Prefill | Full prefill, one step per prompt (integration test and serve smokes). Segmented prefill (a token budget below the model length) is implemented but not tested. Chunked prefill without segmented prefill is rejected by the factory |
| Prefix caching | Not validated (every test disables prefix caching) |
| Structured outputs, prompt embeddings, speculative decoding | Not supported |
| Quantized checkpoints, FP8 KV cache, data parallelism | Not supported (rejected by the factory) |

## Example Checkpoints

- <https://huggingface.co/ibm-research/moe-7b-1b-active-shared-experts>
  (Apache 2.0) — the tests pin revision
  `6194d7218c3e792b939b535f5640f9c32be9b442`.

Other `GraniteMoeSharedForCausalLM` checkpoints are untested. The factory
rejects, when it builds the model:

- an activation other than `silu`;
- attention bias;
- RoPE scaling (any `rope_type` other than `default`);
- a model without a shared expert (`shared_intermediate_size` 0);
- a quantized checkpoint (`quantization_config`), a `neuron_config`
  quantization other than `bf16`, or a checkpoint dtype other than BF16 or
  FP32;
- structured outputs, `attention_dp_size` or `mlp_dp_size` above 1;
- an FP8 KV cache;
- `--max-num-batched-tokens` below `--max-model-len` without segmented
  prefill.

The model also rejects a TP degree that does not divide the 12 query heads,
the routed and shared intermediate sizes, or that neither divides nor is a
multiple of the 4 KV heads.

## Testing

The integration test serves the model through vLLM at TP 4 and LNC 2 on one
`trn2.48xlarge` and validates its logits against a HuggingFace reference:
batch 1 and batch 4, a 2048-token model length, the two one-sentence prompts
defined in the test file, 16 generated tokens per prompt and the template's
tolerance map. The test asserts only `result.passed`, which is true when
every prompt passes the two-way check against the CPU BF16 reference, or the
aggregate σ-ratio is at most 1.0, or the aggregate Bhattacharyya check
passes. The tokenizer has 49152 tokens and the model scores 50257 ids, so the
test reads the vLLM logits of all 50257 ids at each step
(`_full_vocab_generate_fn`) to match the width of the HF reference. The test
needs 4 logical NeuronCores at LNC 2, and the HF reference runs the 7B model
on the host CPU in FP32 and BF16:

```bash
GRANITEMOESHARED_CHECKPOINT_DIR=/path/to/moe-7b-1b-active-shared-experts \
NEURON_LOGICAL_NC_CONFIG=2 \
VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/granitemoeshared/test/integration/test_model.py -v -s --timeout=14400
```

Without `GRANITEMOESHARED_CHECKPOINT_DIR` the test downloads the pinned
revision.

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, and the test fails early when `VLLM_WORKER_MULTIPROC_METHOD`
selects another start method.

Every contrib folder has a `test/integration/test_model.py`, so run the tests
of one model folder per pytest invocation, or pass `--import-mode=importlib`.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_granitemoeshared_src`, so no test needs the repository root on
`sys.path`. `test/conftest.py` puts the `test/` directory on `sys.path`, and
shuts down the plugin's `MPExecutor` worker pool at the end of the session;
without that pytest prints its summary and then does not exit.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint download are needed. The tests read the
pinned `config.json` and tensor names from
`test/granitemoeshared_test_utils.py` and build a tiny random-weight
checkpoint (2 layers, 8 routed experts, top-2, the attention geometry of the
real checkpoint) in a temporary directory:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/granitemoeshared/test/unit/ -v -s --timeout=1800
```

| File | Covers |
|---|---|
| `test_loading.py` | Plugin entry point and vLLM model protocol, config parse (HF config, raw `config.json`, transformers 5 `rope_parameters`, dtype resolution), factory guards (including the FP8 KV cache and chunked prefill without segmented prefill), the TP 1 / 2 / 4 head and expert split and the refused TP degrees, and the weight-map coverage against the pinned tensor names and against an HF `save_pretrained` checkpoint (tied and untied) |
| `test_components.py` | The router against HF and the router kernel constraints, the routed and shared expert loaders at TP 1, 2 and 4, the MoE block (routed + shared experts) in prefill and decode three-way against HF, the attention of one layer (a prefill with `-1` padding slots, then 2 decode steps on the paged cache) with a 4D cache (4 KV heads per rank) and a 3D cache (1 KV head per rank) three-way against HF, and the padded LM head of the 50257-entry vocabulary |
| `test_tiny_e2e.py` | The full vLLM pipeline at TP 4 (one KV head per rank, the decode branch of the integration test), TP 2 and TP 1: registration, BF16 load, prefill and decode of 4 generated tokens, on-device greedy sampling, full-vocabulary raw logits against HF teacher forcing |

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 4 and LNC 2: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [ibm-research/moe-7b-1b-active-shared-experts](https://huggingface.co/ibm-research/moe-7b-1b-active-shared-experts)
at revision `6194d7218c3e792b939b535f5640f9c32be9b442`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`GRANITEMOESHARED_CHECKPOINT_DIR`; the server loaded the same revision by its
Hub id with `--revision`.

The test and the server both ran at LNC 2: the workers log `Compiling at
logical NC config 2`, 24.00 GiB of HBM per logical NeuronCore and 3.01 GiB of
model weights per rank. TP 4 uses 4 of the 64 logical NeuronCores of the
instance (8 physical NeuronCores). No log of the run has an `[lnc1-fallback]`
warning, and the prefill trace logs the `moe_cte` kernel with its
`shard_on_block` implementation.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU (`VLLM_NEURON_BACKEND` unset, so the default native route) | 66 passed, 0 failed, 0 skipped (19.10 s) |
| `test_model_accuracy[1-2048]` | TP 4, LNC 2, BF16, batch 1, model length 2,048, single-step prefill (`max_num_batched_tokens` 2,048), 2 prompts (6 and 11 tokens) × 16 greedy tokens, logits of all 50,257 vocabulary ids, on-device greedy sampling | PASSED (176.528 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Aggregate σ-ratio 0.9618 ≤ 1.0 (also a pass on its own); `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (191.051 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Aggregate σ-ratio 0.9622 ≤ 1.0 (also a pass on its own); `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/granitemoeshared` (the plugin entry point registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,448-token prompt (a synthetic ledger of 39 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,448 prompt tokens, 512 completion tokens (1,960 of the 2,048 positions), `finish_reason` `length`, 8.1 s |

The integration test took 368.51 s for both cases, including the HuggingFace
reference (computed once, in 14.98 s, then read from the cache) and the graph
compilation and warmup of each case (117.6 s and 100.2 s in the engine logs).
It ran before the `pip install`, with the registration that the test does
itself. The server logged 101.2 s of compilation.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its greedy completion are
`'\n\nThe ledger provided is a record of trade activities betwee'`. Its first
two record sentences restate records 1 and 2 of the prompt (Quito, 955 units
of tea on day 126; Lisbon, 136 units of copper wire). Its last 200 characters
describe a Tallinn record of 421 units of pepper on day 262, which mixes the
fields of two records of the prompt. The output is not compared with a
reference.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0180 at token 3 | 0.0185 at token 9 | 0.0328 at token 1 | 0.0376 at token 3 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0117 at token 12 | 0.0172 at token 4 | 0.0193 at token 1 | 0.0249 at token 1 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0177 at token 3 | 0.0216 at token 3 | 0.0307 at token 1 | 0.0383 at token 10 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0144 at token 9 | 0.0175 at token 4 | 0.0192 at token 1 | 0.0248 at token 1 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed: 16 per prompt in
`[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in `[4-2048]`. In
`[4-2048]` the per-row maxima above are the same in all 4 rows. Before it
compares, the validator removes a constant shift from the logits; the largest
shift was 0.189842 and 0.119512 (prompts 1 and 2) in `[1-2048]`, and 0.311907
and 0.158091 in `[4-2048]`.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio, 0.9618 in `[1-2048]` and
0.9622 in `[4-2048]`, is at most 1.0, so that criterion holds as well;
`agg_bc` is FAIL in both. The test asserts `result.passed` only; the
per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both
cases but are not asserted.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0452 | 0.0369 | 0.82x | 0.0762 | 0.0705 | 0.93x |
| `[1-2048]` | 2/2 | 0.0278 | 0.0260 | 0.94x | 0.0713 | 0.0732 | 1.03x |
| `[4-2048]` | 1/2 | 0.0452 | 0.0374 | 0.83x | 0.0762 | 0.0698 | 0.92x |
| `[4-2048]` | 2/2 | 0.0278 | 0.0227 | 0.82x | 0.0713 | 0.0492 | 0.69x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.03x.

Token by token, the Neuron error is 1.5 × the CPU BF16 error or more at some
generated tokens where the CPU BF16 error is small. The largest printed ratios
are 2.94x (L-inf, prompt 1, token 1: CPU BF16 0.0110, Neuron 0.0323) and 1.88x
(L2, prompt 2, token 4: CPU BF16 0.0069, Neuron 0.0130) in `[1-2048]`, and
2.74x (L-inf, prompt 1, token 1: CPU BF16 0.0110, Neuron 0.0302) and 1.81x
(L2, prompt 2, token 4: CPU BF16 0.0069, Neuron 0.0125) in `[4-2048]`. The
per-token checks that the log prints for information are `pp_tok_linf_1.5x`
0/2 in both cases, and `pp_tok_l2_1.5x` 1/2 in `[1-2048]` and 0/2 in
`[4-2048]`. The other aggregate checks that the log prints are `agg_l2_1.2x`,
`agg_l2_1.5x` and `agg_linf_1.2x` FAIL in both cases, and `agg_linf_1.5x`
PASS in `[1-2048]` and FAIL in `[4-2048]`. The test asserts none of them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.\n\nThe capital of France is Paris.\n\nThe capital of Fra'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return "Input should be a positive i'` |

### Exceptions

Not tested or not supported:

- **Other parallel layouts:** TP degrees other than 4 on Neuron (TP 1 and
  TP 2 run only in the CPU tests with a tiny model), LNC 1 and more than one
  node are untested. At LNC 1 the BF16 MoE kernels take their PyTorch
  fallbacks. The model has no expert-parallel or pipeline-parallel layout
  (every rank holds all 62 experts), and the factory rejects attention or
  MLP data parallelism.
- **Trn3 and other plugin versions:** untested. The code in this folder has
  run on vLLM Neuron 0.32.0.1.3.0 only.
- **Quantization and the FP8 KV cache:** not supported; the factory rejects
  quantized checkpoints, a `neuron_config` quantization other than `bf16`
  and an FP8 KV cache.
- **Prefix caching, chunked and segmented prefill:** untested. Every run sets
  `--max-num-batched-tokens` equal to `--max-model-len`, so each prompt
  prefills in one step. The factory rejects a smaller token budget when
  segmented prefill is off.
- **Context:** the runs use a 2048-token model length. The logits are
  validated for the first 16 generated tokens after two one-sentence prompts
  (6 and 11 tokens) only. Logit accuracy at longer prompts, up to 2,048
  tokens, is untested. The long-prompt serve smoke reaches 1,960 of the 2,048
  positions (1,448 prompt tokens and 512 generated tokens) and checks only the
  lengths and the finish reason; its output is not compared with a reference.
  Model lengths above 2048, up to the checkpoint's 4096 positions, are
  untested.
- **Batch sizes:** the logit test runs batch 1 and batch 4 only. The serve
  smoke sends at most 3 prompts in one request, with `--max-num-seqs 4`.
- **LoRA, sampled (non-greedy) on-device sampling and asynchronous
  scheduling:** untested. Speculative decoding, structured outputs and prompt
  embeddings are not supported.
- **The offline `LLM(...)` example under Usage** was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, but from a local snapshot of the pinned revision,
  with its own registration, the logit arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`) and one decode batch bucket for each case.
- **Other checkpoints** of the `GraniteMoeSharedForCausalLM` architecture: not
  run.
- **No dataset evaluation and no performance figures.**
