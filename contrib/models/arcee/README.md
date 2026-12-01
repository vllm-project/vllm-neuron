# Contrib Model: Arcee AFM-4.5B (Text)

[AFM-4.5B](https://huggingface.co/arcee-ai/AFM-4.5B) (`ArceeForCausalLM`) is a
dense decoder-only model with about 4.6B parameters: 36 layers, hidden size 2560,
grouped-query attention with 20 query and 4 KV heads of size 128, an MLP of
size 18432 without a gate projection and with a squared-ReLU activation
(`down(relu(up(x)) ** 2)`), RMSNorm, YaRN RoPE (theta 10000, factor 20 over
4096 original positions, 65536 positions) and a 128005-entry vocabulary with
an untied LM head.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. `src/README.md` describes the
implementation, the kernels it uses and the status of each feature.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install vLLM Neuron 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/arcee
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `ArceeForCausalLM` in every vLLM process (the front end, the engine
core and each Neuron worker), so `vllm serve` and `LLM(...)` find it with no
other setup. vLLM registers `ArceeForCausalLM` itself, as its Transformers
backend class (`TransformersForCausalLM`). While this folder is installed, its
Neuron implementation replaces that entry for every checkpoint with this
architecture. `pip uninstall vllm-neuron-contrib-arcee` removes it.

The Neuron implementation accepts less than vLLM's Transformers backend
class: BF16 checkpoints only, no quantization, a BF16 KV cache, and TP sizes
that divide the 20 query heads, the 4 KV heads and the 18432 MLP columns (TP
1, 2 and 4). The factory and the model raise a `ValueError` for any other of
these settings (see Example Checkpoints). The implementation has no code for
LoRA or pipeline parallelism.

### Serve with the OpenAI-compatible server

This configuration serves prompts of up to 8192 tokens with up to 1024
generated tokens. It has the model length, the prefill chunk, the prefill
bucket, the KV segment size and the LNC of the integration test:

```bash
vllm serve arcee-ai/AFM-4.5B \
    --revision e84d19711eca5817c1608cb344d931bf05c966dd \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 9216 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4 \
    --enable-chunked-prefill \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [4096], "kv_segment_size_buckets": [4096]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--tensor-parallel-size 4` with `"logical_nc_config": 1`: each rank holds 5
  of the 20 query heads and 1 of the 4 KV heads. At LNC 1 a `trn2.48xlarge`
  has 128 logical NeuronCores, and TP 4 uses 4 of them (4 physical
  NeuronCores, 12 GiB of HBM per rank). AFM-4.5B has about 2.3 GB of BF16
  weights per rank at TP 4. LNC 1 is the default of vLLM Neuron
  0.32.0.1.3.0; the key sets it explicitly, because a Kubernetes Neuron device
  plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-model-len 9216` holds an 8192-token prompt and 1024 generated
  tokens. It is below the 65536 positions of the config, so
  `VLLM_ALLOW_LONG_MAX_MODEL_LEN` is not needed. Model lengths other than 9216
  are untested.
- `--max-num-batched-tokens 4096` with `--enable-chunked-prefill`: a prompt
  longer than 4096 tokens prefills in chunks of 4096 tokens, one chunk per
  step.
- `kv_segment_size_buckets: [4096]` turns on segmented prefill: each chunk
  attends to the earlier chunks of its prompt through the paged KV cache. The
  factory refuses a model length above `--max-num-batched-tokens` without
  segmented prefill, because a chunk would then not read the earlier chunks.
  `num_batched_tokens_buckets: [4096]` compiles one prefill graph, so a short
  prompt is padded to 4096 tokens. The decode graphs use the default batch
  buckets of `--max-num-seqs 4`.
- `--no-enable-prefix-caching`: prefix caching is on by default in vLLM, and
  no test of this folder covers prefix-cache hits.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`:
  synchronous scheduling and greedy sampling on the device, as in the
  integration test. With `all_greedy` the server samples greedily for every
  request.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "arcee-ai/AFM-4.5B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/arcee), the plugin
# entry point registers ArceeForCausalLM in every vLLM process.
llm = LLM(
    model="arcee-ai/AFM-4.5B",
    revision="e84d19711eca5817c1608cb344d931bf05c966dd",
    tensor_parallel_size=4,
    dtype="bfloat16",
    max_model_len=9216,
    max_num_batched_tokens=4096,
    max_num_seqs=4,
    enable_chunked_prefill=True,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [4096],
            "kv_segment_size_buckets": [4096],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and
register the factory before you construct `LLM(...)`:
`ModelRegistry.register_model("ArceeForCausalLM", ArceeForCausalLM)` (option 1
in [contrib/README.md](../../README.md), "How do I register a custom model
with vLLM?"). That registration reaches vLLM's engine-core and worker
processes only through the default `fork` start method. With
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 4, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only, on one
`trn2.48xlarge` (see the validation report). Everything outside the tested
cell is untested, not known to be broken.

## Example Checkpoints

- <https://huggingface.co/arcee-ai/AFM-4.5B> at revision
  `e84d19711eca5817c1608cb344d931bf05c966dd`, the revision that the tests and
  the commands above pin (BF16, two safetensors files, about 9.3 GB, Apache
  2.0 license).

Other `ArceeForCausalLM` checkpoints are untested. For example,
`arcee-ai/AFM-4.5B-Base` has the same layer geometry and RoPE settings, with a
128004-entry vocabulary and a different EOS token id.

The factory (`src/factory.py`) refuses, with a `ValueError`:

- a checkpoint dtype other than BF16, a `quantization_config`, or a
  `neuron_config` quantization other than `bf16`;
- a `hidden_act` other than `relu2`;
- attention or MLP biases;
- a RoPE type other than `default` and `yarn`;
- a KV cache dtype other than BF16 (`--kv-cache-dtype`);
- a `max_num_batched_tokens` below `max_model_len` without
  `kv_segment_size_buckets`.

The model refuses a TP size that does not divide the 20 query heads, the 4 KV
heads (or a multiple of them) and the 18432 MLP columns.

## Testing

The integration test serves the model through vLLM on Neuron at TP 4 and LNC
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from `AFM_4_5B_CHECKPOINT` (a
local directory). Without it, it downloads the pinned revision from the
HuggingFace hub (about 9.3 GB).

```bash
AFM_4_5B_CHECKPOINT=/path/to/AFM-4.5B VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/arcee/test/integration/test_model.py \
    -v -s --timeout=14400
```

The test has two cases, `test_model_accuracy[1-9216]` and
`test_model_accuracy[4-9216]`: batch 1 and batch 4 (each prompt in 4
sequences) at a 9216-token model length. It has two prompts of 8000 to 8192
tokens, built in the test file from fixed text and cut with the checkpoint's
tokenizer: a warehouse log with a question about its first lines, and a report
with a request for a summary. The test checks the token count of each prompt.
The prompts reach positions past the 4096 original positions of the YaRN
scaling.

Each prompt prefills in two chunks of up to 4096 tokens through segmented
prefill (`max_num_batched_tokens` 4096, `kv_segment_size_buckets` [4096]), so
the second chunk reads the first from the KV cache. The test then validates
the raw logits of 16 decoded tokens per prompt against the HuggingFace
reference (`multi_prompt_logit_validation`, three-way: FP32 HF, BF16 HF and
Neuron) with the template's BF16 tolerance map: top-K bounds 0.03 (K=5), 0.05
(K=50), 0.08 (K=1000) and 0.09 (all), each with an atol of 1e-5. It asserts
`result.passed`, and on every prompt it asserts that the largest L-inf and L2
errors against FP32 are smaller than 1.5x those of the BF16 HF reference
(`pp_max_linf_1.5x` and `pp_max_l2_1.5x`, n/n prompts).

The HF reference runs on the host CPU in FP32 and in BF16 over both 8k-token
prompts, and each case compiles a 4096-token prefill graph and a 9216-token
decode graph, so the timeout is long.

The test does not need the `pip install`: it registers the factory itself,
from the test process, before it builds the engine. vLLM's engine-core and
worker processes inherit that registration through the default `fork` start
method, so the test stops early when `VLLM_WORKER_MULTIPROC_METHOD` names
another method.

Every contrib folder has a `test_model.py`, so collect one model folder per
pytest invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/arcee/test/unit/ -v --timeout=1800
```

The folder has 54 unit tests: 35 in `test_loading.py`, 17 in
`test_components.py` and 2 in `test_tiny_e2e.py`. In CPU mode, on the host
CPU of a `trn2.48xlarge` in the 0.32.0.1.3.0 Deep Learning Container, they ran
as 54 passed, 0 failed, 0 skipped in 62.06 s (see the validation report).

- `test_loading.py`: the plugin entry point and vLLM's model protocol checks,
  the config parse of the pinned `config.json` (YaRN fields included, and a
  transformers 5 `rope_parameters` layout), the factory checks (dtype,
  quantization, activation, biases, RoPE type, KV cache dtype, and chunked
  prefill without segmented prefill), the TP size checks, the MLP chunk sizes,
  checkpoint mapping coverage against the HF tensor names, the MLP chunk
  loaders, and a TP 2 and a TP 4 load of a tiny random-weight checkpoint
  through `load_weights`.
- `test_components.py`: YaRN RoPE against HF with the real config (positions
  to 65535); the gated-ReLU MLP call of `src/mlp.py`; the MLP kernel in the
  NKI simulator at the AFM-4.5B chunk shapes of TP 4 and TP 2 (a 4-token
  decode and a 256-token prefill); the MLP (prefill and decode) and attention
  (a 1024-token single-step prefill and 4 decode steps on the same paged KV
  cache) against HF layer 0 at TP 4 and TP 2 (three-way), on the tiny
  checkpoint; a segmented-prefill case of 1224 tokens in chunks of 512 (the
  last chunk padded, padding written to the null block as the model runner
  does), each chunk reading the earlier chunks from the KV cache, then 2
  decode steps, at TP 4 and TP 2, once through the NKI kernels in the
  simulator (`NKI_SIMULATOR=1`) and once through the torch fallbacks; and a
  prefill step whose slot mapping ends in padding slots (-1), which must write
  the null block and leave the blocks of the sequence past its tokens
  unchanged.
- `test_tiny_e2e.py`: the full vLLM offline pipeline at TP 2 on the tiny
  checkpoint (a 37-token prompt, single-step prefill), with the raw logits of
  every vocabulary id checked against HF. It runs once through the NKI
  kernels in the simulator (`NKI_SIMULATOR=1`) and once through the torch
  fallbacks.

The tiny checkpoint has 2 layers, hidden size 1024, 8 query and 4 KV heads of
size 128 and a 509-entry vocabulary, and keeps the YaRN scaling and the
untied LM head. At TP 4 it has 1 KV head per rank, as AFM-4.5B has at TP 4,
and one MLP chunk of 3072 columns per rank. At TP 2 it has 2 KV heads per
rank and 2 MLP chunks of 3072 columns per rank, as AFM-4.5B has at TP 2.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_arcee_src`, so no test needs the repository root on `sys.path` or the
folder installed. `test/arcee_test_utils.py` holds the shared helpers (the
pinned config, checkpoint resolution, the tiny checkpoint, the HF references
and the component runners). `test/conftest.py` puts the `test/` directory on
`sys.path`, provides the `dist_cleanup` fixture, and shuts down the plugin's
`MPExecutor` worker pool when the session ends.

### Optional: module tests

This folder has no `test/module/` directory. The per-component comparisons
against HF run in CPU mode in `test/unit/test_components.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-01)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 4 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [arcee-ai/AFM-4.5B](https://huggingface.co/arcee-ai/AFM-4.5B) at
revision `e84d19711eca5817c1608cb344d931bf05c966dd`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`AFM_4_5B_CHECKPOINT`; the server loaded the same revision by its Hub id with
`--revision`.

The environment of the run had `NEURON_LOGICAL_NC_CONFIG=2`. The test and the
server both logged `NEURON_LOGICAL_NC_CONFIG is 2, but
additional_config.logical_nc_config is 1. The LNC degree is 1.` and ran at LNC
1, from the `logical_nc_config` key. The workers log 12.00 GiB of HBM per
logical NeuronCore and 2.15 GiB of model weights per rank. TP 4 uses 4 of the
128 logical NeuronCores of the instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU (the default native route) | 54 passed, 0 failed, 0 skipped (62.06 s) |
| `test_model_accuracy[1-9216]` | TP 4, LNC 1, BF16, batch 1, model length 9,216, chunked prefill with segmented prefill (4,096-token chunk, prefill bucket and KV segment), 2 prompts of 8,000 to 8,192 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (228.026 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Asserted `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2. Aggregate σ-ratio 1.0615 > 1.0 |
| `test_model_accuracy[4-9216]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (236.575 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Asserted `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2. Aggregate σ-ratio 0.9960 ≤ 1.0 |
| `vllm serve` smoke | The serve command under Usage, with `VLLM_NEURON_BACKEND=neuron_native`, after `pip install --no-deps -e contrib/models/arcee` (the plugin entry point registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with an 8,114-token prompt (a synthetic ledger of 308 trade records and a request for a report), `max_tokens` 1024, `temperature` 0, `ignore_eos` | passed: 8,114 prompt tokens, 1,024 completion tokens (9,138 of the 9,216 positions), `finish_reason` `length`, 15.9 s |

The integration test took 465.51 s for both cases, including the HuggingFace
reference (computed once, in 69.27 s, then read from the cache) and the graph
compilation of each case.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. Its first 60
characters are `' The ledger provides a detailed record of trade activities a'`.
The first 400 characters of its greedy completion end in repeats of the line
`- Day 126: Sold 770 units of wool.`, and the last 200 characters are that
line only.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-9216]` | 1/2, warehouse log | PASSED | 0.0175 at token 10 | 0.0181 at token 2 | 0.0181 at token 2 | 0.0181 at token 2 | 0.0000 (none) |
| `[1-9216]` | 2/2, technology report | PASSED | 0.0211 at token 12 | 0.0211 at token 12 | 0.0211 at token 12 | 0.0211 at token 12 | 0.0000 (none) |
| `[4-9216]` | 1/2, warehouse log | PASSED | 0.0143 at token 1 | 0.0169 at token 9 | 0.0169 at token 9 | 0.0181 at token 0 | 0.0000 (none) |
| `[4-9216]` | 2/2, technology report | PASSED | 0.0161 at token 12 | 0.0161 at token 12 | 0.0161 at token 12 | 0.0161 at token 12 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed: 16 per prompt in
`[1-9216]` and 64 per prompt (16 in each of 4 batch rows) in `[4-9216]`. In
`[4-9216]` the per-row maxima above are the same in all 4 rows. Before it
compares, the validator removes a constant shift from the logits; the largest
shift was 0.049270 and 0.057658 (prompts 1 and 2) in `[1-9216]`, and 0.031000
and 0.041321 in `[4-9216]`.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts), and the asserted per-prompt FP32 checks
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both. The aggregate
σ-ratio is 1.0615 (> 1.0) in `[1-9216]` and 0.9960 (≤ 1.0) in `[4-9216]`, and
`agg_bc` is FAIL in both. So `[1-9216]` passed on the per-prompt check alone,
and in `[4-9216]` the σ-ratio criterion holds as well.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-9216]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-9216]` | 1/2 | 0.0131 | 0.0159 | 1.21x | 0.0191 | 0.0188 | 0.98x |
| `[1-9216]` | 2/2 | 0.0172 | 0.0182 | 1.06x | 0.0112 | 0.0120 | 1.07x |
| `[4-9216]` | 1/2 | 0.0131 | 0.0159 | 1.21x | 0.0191 | 0.0172 | 0.90x |
| `[4-9216]` | 2/2 | 0.0172 | 0.0182 | 1.06x | 0.0112 | 0.0092 | 0.82x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.21x.

Token by token, the Neuron error is 1.5 × the CPU BF16 error or more at a few
generated tokens: the largest L-inf ratio is 1.80x (`[4-9216]`, prompt 2,
token 8) and the largest L2 ratio is 1.56x (prompt 1, token 7, in both
cases). The per-token checks that the log prints for information are
`pp_tok_linf_1.5x` 0/2, `pp_tok_l2_1.5x` 1/2, and `pp_tok_linf_2.0x` and
`pp_tok_l2_2.0x` 2/2, in both cases. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris." is a true statement.\nTrue\n\nThe Eiffel Tower is loca'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `'"Write a function that calculates the nth Fibonacci number u'` |

### Exceptions

Not tested or not supported:

- TP sizes other than 4 on Neuron (TP 2 runs only in the CPU unit tests, and
  TP 1 is only built there), LNC 2, Trn3, and vLLM Neuron versions other than
  0.32.0.1.3.0.
- Model lengths other than 9216, and batch sizes other than 1 and 4 in the
  logit test. The checkpoint allows 65536 positions; the CPU RoPE test checks
  the tables to position 65535, but no Neuron run goes past 9216 positions
  (the longest sequence is the 8,114 + 1,024 tokens of the long-prompt smoke).
- Single-step prefill (segmented prefill off) on Neuron.
- Quantization (refused), the FP8 KV cache (refused), prefix caching, LoRA,
  speculative decoding and pipeline parallelism.
- Non-greedy on-device sampling and asynchronous scheduling. The integration
  test validates 16 generated tokens per prompt against the HF reference. The
  1,024-token completion of the long-prompt smoke is not checked against a
  reference.
- The offline `LLM(...)` example under Usage was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, but from a local copy of the pinned revision,
  with its own registration, the logit arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`) and one decode batch bucket per case.
- Dataset evaluation (for example GSM8K or MMLU).
- Other checkpoints of the architecture, including `arcee-ai/AFM-4.5B-Base`.
