# GritLM (GritLM-7B, Text)

[GritLM-7B](https://huggingface.co/GritLM/GritLM-7B) is a Mistral-7B decoder
fine-tuned for both text generation and text embedding. This folder serves
the [`parasail-ai/GritLM-7B-vllm`](https://huggingface.co/parasail-ai/GritLM-7B-vllm)
checkpoint (architecture string `GritLM`, `model_type: mistral`) for **text
generation** with vLLM on AWS Trainium2 through the `vllm-neuron` plugin, in
BF16 with tensor parallelism: 32 layers, hidden size 4096, grouped-query
attention with 32 query heads and 8 KV heads of size 128 and no biases, the
default RoPE (theta 10000), RMSNorm, a SwiGLU MLP of size 14336, and a
32000-token vocabulary with an untied LM head. Every layer has a 4096-token
sliding window. In text generation GritLM-7B has the Llama decoder layout and
the Llama weight names, so the implementation in `src/` is adapted from the
BF16 path of the plugin's Llama3 model with the classes renamed;
[src/README.md](src/README.md) describes it and the per-feature status.

The implementation runs full causal attention, which is the same as the
4096-token sliding window while the context is at most 4096 tokens. The
factory therefore refuses a `--max-model-len` above 4096. The GritLM embedding
mode (bidirectional attention with mean pooling) is not implemented: the
factory refuses `--runner pooling`. The checkpoint is licensed Apache-2.0.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder as a vLLM plugin (Option 3 in
[contrib/README.md](../../README.md)):

```bash
pip install -e contrib/models/gritlm
```

The install adds a `vllm.general_plugins` entry point (`gritlm_neuron`) that
registers the `GritLM` architecture in every vLLM process (the API server,
the engine core and each tensor-parallel worker), so `vllm serve` and
`LLM(...)` with tensor parallelism find it with no other setup. vLLM 0.32.0
ships no `GritLM` class: its model registry lists the architecture as
supported only up to vLLM 0.28.0 and refuses it, so the install replaces no
vLLM class. vLLM loads the general plugins before it validates the model
config, and the registered class is a text-generation model, so
`--runner auto` resolves to `generate`.
`pip uninstall vllm-neuron-contrib-gritlm` removes the registration.

The checkpoint's `auto_map` points at remote modeling code; vLLM builds the
Neuron class from `src/` and does not import it, so `--trust-remote-code` is
not needed.

### Serve with the OpenAI-compatible server

The configuration below is the batch-4 configuration of the integration
test: one trn2.48xlarge node, TP 8 at LNC 1, a 4096-token model length (the
largest that the factory accepts) with 4096-token prefill steps, and up to 4
sequences:

```bash
export VLLM_NEURON_BACKEND=neuron_native

vllm serve parasail-ai/GritLM-7B-vllm \
    --host 127.0.0.1 \
    --revision d6ec7afefec5032020b47db967a86e556312c957 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [4096], "num_seqs_buckets": [4]}}'
```

`--host 127.0.0.1` keeps the server local to the host; it listens on port
8000. The setup runs TP 8 at LNC 1 (`"logical_nc_config": 1`, the vLLM Neuron
0.32.0.1.3.0 default, set explicitly): a rank has 12 GiB of HBM, and the BF16
weights are about 14.5 GB, about 1.8 GB per rank at TP 8. TP 8 uses 8 of the
128 logical NeuronCores of a trn2.48xlarge at LNC 1 (8 physical
NeuronCores). `--max-num-batched-tokens` equals `--max-model-len`, so every
prompt prefills in one step. `"all_greedy": true` makes on-device sampling
greedy for every request; the two bucket lists compile one prefill graph and
one decode graph.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "parasail-ai/GritLM-7B-vllm",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

The checkpoint's tokenizer has a chat template (`<|user|>` and
`<|assistant|>` turns) that `/v1/chat/completions` would use; the tests send
completions requests only.

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="parasail-ai/GritLM-7B-vllm",
    revision="d6ec7afefec5032020b47db967a86e556312c957",
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=4096,
    max_num_batched_tokens=4096,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [4096],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, register the factory from your own script before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)), as
`test/integration/test_model.py` does:

```python
from vllm import ModelRegistry

# Your copy of contrib/models/gritlm/src/, under whatever name you gave it.
from your_package.factory import GritLMForCausalLM

ModelRegistry.register_model("GritLM", GritLMForCausalLM)
```

That registration reaches vLLM's engine-core and worker processes only
because the offline path starts them with the `fork` start method, the default
for a Python script. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a child
re-imports from scratch and does not see the registration; use the package
install in that case. The `vllm` command line sets
`VLLM_WORKER_MULTIPROC_METHOD=spawn` when it is not already set, so
`vllm serve` needs the package install.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`; `test/unit/test_tiny_gritlm_e2e.py` shows a complete
CPU-mode configuration.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2 (trn2.48xlarge)   | Working (TP 8, LNC 1)           | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only.
Everything outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/parasail-ai/GritLM-7B-vllm>, the checkpoint the
  tests run. They pin revision `d6ec7afefec5032020b47db967a86e556312c957`.

Other `GritLM` checkpoints are untested. The config check in `src/config.py`
rejects a checkpoint with an option the implementation does not have:
attention or MLP biases, a RoPE type other than `default`, an activation
other than SiLU, a quantized checkpoint and a dtype other than bfloat16. The
factory also rejects a `max_model_len` above the checkpoint's
`sliding_window`, `--runner pooling`, a TP size that does not split the
attention heads, and `max_num_batched_tokens` below `max_model_len` unless
segmented prefill is on (`kv_segment_size_buckets`).

## Testing

### Integration test

The integration test serves the model through vLLM on Neuron at TP 8 and
LNC 1 on one node, with the offline `LLM(...)` API, in the configuration of
the serve example above (with `max_num_seqs` equal to the batch size): a
4096-token model length, one 4096-token prefill step per prompt, BF16 and
on-device greedy sampling. It validates the two short prompts defined in the
test file, `"The color of the sky is"` and `"A short summary of the history
of the printing press:"`. The 4096-token sliding window has no effect at the
lengths the factory accepts, so the model has no position-dependent feature
for a longer prompt to reach, and the test has no long-prompt case. The test
validates the raw logits of 16 generated tokens per prompt against the
HuggingFace reference (FP32 baseline and BF16 teacher-forced pass), at batch
1 and batch 4 (four copies of each prompt), cases `[1-4096]` and `[4-4096]`.
The tolerance map is the bf16 dense-golden map of the template (argmax bound
1e-5; top-5 0.03, top-50 0.05, top-1000 0.08, all 0.09). The test asserts
`result.passed`: every prompt passes the two-way check against the tolerance
map, or the aggregate sigma ratio is at most 1.0, or the aggregate
Bhattacharyya check passes. Then it asserts the per-prompt FP32 checks
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` (`PER_PROMPT_CHECKS`) for every
prompt: the largest Neuron error against the FP32 reference is below 1.5 times
the largest CPU BF16 error, in L-inf and in L2. On vLLM Neuron 0.32.0.1.3.0
both cases pass on the aggregate sigma ratio, not on the two-way check (see
the validation report).

```bash
GRITLM_CHECKPOINT_PATH=/path/to/GritLM-7B-vllm \
    VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/gritlm/test/integration/test_model.py \
    -v -s --timeout=7200
```

`GRITLM_CHECKPOINT_PATH` points at a local copy of the pinned revision;
without it the test downloads the pinned revision (about 15 GB of
safetensors) from the HuggingFace hub. The checkpoint's remote modeling code
targets transformers 4.37, so the reference is the built-in transformers
`MistralForCausalLM` on the same weights (`model_loader` and
`golden_variant` of `get_cached_reference_goldens`). A first run computes the
references on the host CPU: the FP32 model (about 29 GB of host memory) and
then the BF16 model, one at a time, with SDPA attention. The run then
compiles the TP 8 graphs for each case. The test sets
`VLLM_ENGINE_READY_TIMEOUT_S=3600`, `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`
and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800` unless they are already set, and
it sets `logical_nc_config` 1 in `additional_config`.

The test registers the factory itself, from the test process, before it
builds the engine, so it does not need the `pip install`. Leave
`VLLM_WORKER_MULTIPROC_METHOD` unset or set to `fork`; the test fails early
with another start method.

Every contrib folder has a `test_model.py`, so run one model folder per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint download are needed. The tests read the
pinned `config.json` from `test/gritlm_test_utils.py` and build tiny
random-weight checkpoints with the GritLM layout in a temporary directory:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/gritlm/test/unit/ -v -s --timeout=3600
```

The folder has 35 unit tests. On vLLM Neuron 0.32.0.1.3.0 in CPU mode:
35 passed, 0 failed, 0 skipped.

- `test_gritlm_config.py` (25 tests): the registration contract (vLLM 0.32.0
  has no `GritLM` class, vLLM's model protocol, the plugin entry point, and
  vLLM's resolution of the pinned config to the factory as a text-generation
  model with `--runner auto`), the config parse from the transformers
  `MistralConfig`, `AutoConfig`, a dictionary and the `config.json` path, the
  rejected options, the factory's engine checks (a `max_model_len` above the
  sliding window, `--runner pooling`, chunked prefill without segmented
  prefill, TP sizes), and the pinned revision in the tests and this README.
- `test_gritlm_weights.py` (5 tests): the weight mapping of the 32-layer model
  against every tensor name of the transformers `MistralForCausalLM`, the
  TP 8 parameter shapes and KV spec, and the TP 8 fused QKV, O, gate, up,
  down, embedding and LM head shards of ranks 0, 3 and 7 against independent
  slices of random tensors of the checkpoint shapes.
- `test_gritlm_kv_write.py` (1 test): the prefill KV write with pad slots
  (-1) in the slot mapping sends them to the null block and leaves the last
  block of the cache untouched.
- `test_tiny_gritlm_e2e.py` (4 tests): the whole vLLM pipeline (registration,
  load, prefill, decode, greedy sampling, full-vocabulary raw logits) on a
  random-weight 2-layer GritLM checkpoint against the HF
  `MistralForCausalLM`, at TP 2 (4 query heads and 1 KV head per rank, as the
  real model has at TP 8) and TP 1. It runs single-step prefill, and
  segmented (chunked) prefill of a 600-token prompt in two chunks of at most
  512 tokens. The TP 2 engine needs at least 256 MiB free in `/dev/shm`
  (vLLM's worker queues); in a container started with the docker default of
  64 MiB the TP 2 cases skip, so start the container with `--shm-size` or
  `--ipc=host`.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_gritlm_src`, so the folder keeps working when it is copied into an
application. `test/gritlm_test_utils.py` holds the shared checkpoint,
reference and stub helpers, and `test/conftest.py` puts the `test/` directory
on `sys.path` and shuts down the plugin's `MPExecutor` worker pool at the end
of the session.

### Optional: module tests

This folder has no `test/module/` tests. The component checks against
HuggingFace run in CPU mode in `test/unit/`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code in this folder on
one `trn2.48xlarge`, at TP 8 and LNC 1: the unit tests, the integration test,
then the serve command under Usage with the requests described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint: [parasail-ai/GritLM-7B-vllm](https://huggingface.co/parasail-ai/GritLM-7B-vllm)
at revision `d6ec7afefec5032020b47db967a86e556312c957`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`GRITLM_CHECKPOINT_PATH`; the server loaded the same revision by its Hub id
with `--revision`.

The integration test and the server ran with
`VLLM_NEURON_BACKEND=neuron_native` and `NEURON_LOGICAL_NC_CONFIG=1` in the
environment, in addition to `"logical_nc_config": 1`. Every worker of each
integration case and of the server logged
`Neuron HBM: 1.69 GiB used, 10.31 GiB free (trn2, LNC 1)`: 1.69 GiB of model
weights in the 12.00 GiB of HBM of its logical core. Each engine had a KV
cache of 217,024 tokens. TP 8 uses 8 of the 128 logical NeuronCores of the
instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU (the default native route), no Neuron device | 35 passed, 0 failed, 0 skipped (42.46 s) |
| `test_model_accuracy[1-4096]` | TP 8, LNC 1, BF16, batch 1, model length 4,096, single-step prefill (`max_num_batched_tokens` 4,096), 2 prompts (7 and 12 tokens with the BOS token) × 16 greedy tokens, on-device greedy sampling | PASSED (95.083 s): `result.passed` on the aggregate σ-ratio 0.8566 ≤ 1.0, then the asserted `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2. Two-way validation 1/2 prompts: prompt 2 is over K5 and K50 at generated token 1 (below). No argmax divergence |
| `test_model_accuracy[4-4096]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (113.774 s): `result.passed` on the aggregate σ-ratio 0.8566 ≤ 1.0, then the asserted `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2. Two-way validation 1/2 prompts, the same prompt over K5 and K50 at the same token in all 4 rows. No argmax divergence |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/gritlm` (the plugin entry point registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 2,993-token prompt (a synthetic ledger of 85 trade records and a request for a report), `max_tokens` 1024, `temperature` 0, `ignore_eos` | passed: 2,993 prompt tokens, 1,024 completion tokens (4,017 of the 4,096 positions), `finish_reason` `length`, 16.6 s |

The integration test took 209.74 s for both cases, including the graph
extraction, compilation and warmup of each case (59.89 s and 50.42 s). Both
cases read the HuggingFace reference logits from the golden cache
(`VLLM_NEURON_GOLDEN_CACHE_DIR`), whose entry is keyed on the model, the
dtype, the golden variant (the reference loader and the pinned revision), the
prompts and the output length, so the run computed no reference on the host
CPU.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. Its first 60
characters are `'\n\nQuito:\n\n* On day 126, the depot weighed 955 units of tea. '`:
the greedy completion lists records under depot headings (`Quito:`,
`Lisbon:`, ...). It is not checked against the ledger.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2, `The color of the sky is` | PASSED | 0.0052 at token 14 | 0.0053 at token 14 | 0.0054 at token 6 | 0.0090 at token 6 | 0.0000 |
| `[1-4096]` | 2/2, `A short summary of the history of the printing press:` | FAILED | 0.0599 (> 0.03) at token 1 | 0.0599 (> 0.05) at token 1 | 0.0599 at token 1 | 0.0408 at token 1 | 0.0000 |
| `[4-4096]` | 1/2 | PASSED | 0.0052 at token 14 | 0.0053 at token 14 | 0.0054 at token 6 | 0.0090 at token 6 | 0.0000 |
| `[4-4096]` | 2/2 | FAILED | 0.0599 (> 0.03) at token 1 | 0.0599 (> 0.05) at token 1 | 0.0599 at token 1 | 0.0408 at token 1 | 0.0000 |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). In `[4-4096]` every token result is the same in all 4 batch rows.
Before it compares, the validator removes a constant shift from the logits;
the largest shift was 0.010492 (prompt 1) and 0.061566 (prompt 2) in both
cases. Neuron's argmax is the reference's at every generated token of both
prompts, so there is no argmax divergence to examine.

Prompt 2 fails the two-way check at generated token 1 only, the second of two
newlines that open the FP32 greedy continuation
(`'\n\nThe printing press was invented in the 15th century by Johannes'`). At
that token both BF16 runs are far from the FP32 reference, and the CPU BF16
reference is the farther one: L-inf 0.1336 for CPU BF16 against 0.0874 for
Neuron, and L2 0.2645 against 0.2202. The K5 and K50 error of 0.0599 is the
gap between Neuron and the CPU BF16 reference at that token. Every other token
of prompt 2 is within the bounds.

Both cases passed `result.passed` on the aggregate σ-ratio (0.8566 in both,
≤ 1.0), not on the per-prompt two-way check (1/2 prompts) and not on `agg_bc`
(FAIL in both). The per-prompt FP32 checks `pp_max_linf_1.5x` and
`pp_max_l2_1.5x`, which the test asserts after `result.passed`, are 2/2 in
both cases, so both assertions of the shipped test held.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-4096]` rows are
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2 | 0.0217 (token 3) | 0.0179 (token 6) | 0.82x | 0.0058 (token 14) | 0.0069 (token 6) | 1.19x |
| `[1-4096]` | 2/2 | 0.1336 (token 1) | 0.0874 (token 1) | 0.65x | 0.2645 (token 1) | 0.2202 (token 1) | 0.83x |
| `[4-4096]` | 1/2 | 0.0217 (token 3) | 0.0179 (token 6) | 0.82x | 0.0058 (token 14) | 0.0069 (token 6) | 1.19x |
| `[4-4096]` | 2/2 | 0.1336 (token 1) | 0.0874 (token 1) | 0.65x | 0.2645 (token 1) | 0.2202 (token 1) | 0.83x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.19x
(L2, prompt 1).

Token by token, the largest Neuron / CPU BF16 ratio is 1.96x for L-inf and
1.27x for L2, both at prompt 1, token 6, in both cases. The per-prompt and
aggregate checks that the log prints for information, and that the test does
not assert, are `pp_max_linf_2.0x`, `pp_max_l2_2.0x`, `pp_tok_linf_2.0x`,
`pp_tok_l2_1.5x` and `pp_tok_l2_2.0x` 2/2, `pp_static_0.03` and
`pp_static_0.05` 1/2, `pp_tok_linf_1.5x` 0/2, `agg_l2_1.5x` PASS, and
`agg_l2_1.2x`, `agg_linf_1.2x` and `agg_linf_1.5x` FAIL, in both cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' a city that is known for its rich history, beautiful archit'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 1:\n        return n\n    else:\n        return fi'` |

### Exceptions

Not tested or not supported:

- **Other tensor-parallel sizes.** TP 8 is the only device setup. TP 1 and
  TP 2 run in the CPU tests only (tiny models); TP 4, 16 and 32 are untested.
- **LNC 2, more than one node, Trn3, and vLLM Neuron versions other than
  0.32.0.1.3.0** are untested.
- **An environment that presets `NEURON_LOGICAL_NC_CONFIG` to 2.** The run set
  it to 1 as well as `"logical_nc_config": 1`, so it did not exercise that
  case.
- **Contexts longer than the tested prompts.** The logit test validates the
  two short prompts (7 and 12 tokens) with 16 generated tokens under a
  4,096-token `max_model_len`. Logit accuracy for longer sequences, up to the
  4,096 positions, is untested. The long-prompt serve smoke reaches 4,017
  positions but checks only the prompt and completion lengths and the finish
  reason, not the output.
- **Contexts beyond 4,096 tokens** (the checkpoint has 32768 positions) need
  the sliding window, which is not implemented; the factory refuses them.
- **Embedding mode.** GritLM embeddings (`--runner pooling`) are not
  implemented.
- **Chunked and segmented prefill.** Every device run sets
  `max_num_batched_tokens` to `max_model_len`, so each prompt prefills in one
  step. The segmented prefill path runs in the CPU tests only. Without
  segmented prefill, the factory rejects `max_num_batched_tokens` below
  `max_model_len`.
- **Batch sizes** other than 1 and 4 are untested in the logit test.
- **Logits** are validated for the first 16 generated tokens of each prompt
  only.
- **Checkpoints** other than `parasail-ai/GritLM-7B-vllm` at the pinned
  revision.
- **Chat completions** (the checkpoint's chat template) are untested.
- **The serve outputs** and the 1,024-token completion of the long-prompt
  smoke are not checked against a reference.
- **The offline `LLM(...)` example under Usage** was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, but from a local copy of the pinned revision,
  with its own registration, the logit arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`) and one decode batch bucket per case.
- **Quantization, the FP8 KV cache, prefix caching, data and context
  parallelism, speculative decoding, non-greedy on-device sampling and
  dataset evaluation** are untested. LoRA is not implemented.
- **Performance figures:** none are stated.
