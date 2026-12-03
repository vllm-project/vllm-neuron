# Contrib Model: Arcee AFM-4.5B (Text)

Serve [AFM-4.5B](https://huggingface.co/arcee-ai/AFM-4.5B) (`ArceeForCausalLM`)
with vLLM on AWS Trainium2 through the `vllm-neuron` plugin, in BF16 with
tensor parallelism. AFM-4.5B is a dense decoder of about 4.6B parameters
with a Llama-style layout, an MLP without a gate projection and with a
squared-ReLU activation (`down(relu(up(x)) ** 2)`), and YaRN RoPE (factor 20
over 4096 original positions, 65536 positions). `src/README.md` describes the
architecture, the implementation, the kernels it uses and the status of each
feature.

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
registers `ArceeForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM maps `ArceeForCausalLM` to its
Transformers backend class; while this folder is installed, the Neuron
implementation replaces that entry for every checkpoint with this
architecture. `pip uninstall vllm-neuron-contrib-arcee` removes it.

### Serve with the OpenAI-compatible server

This is the command of the tested serve run. It serves prompts of up to 8192
tokens with up to 1024 generated tokens, with the model length, prefill
chunk, KV segment size and LNC of the integration test:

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

- `--host 127.0.0.1` keeps the server on the local machine (port 8000).
- TP 4 at `"logical_nc_config": 1` puts 5 of the 20 query heads and 1 of the
  4 KV heads on each rank, on 4 of the 128 logical NeuronCores of a
  `trn2.48xlarge`. LNC 1 is the 0.32.0.1.3.0 default; the key sets it
  explicitly because a Kubernetes Neuron device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- With `--max-num-batched-tokens 4096`, `--enable-chunked-prefill` and
  `kv_segment_size_buckets: [4096]`, a longer prompt prefills in 4096-token
  chunks, each attending to the earlier chunks through the paged KV cache
  (segmented prefill). The factory refuses a model length above
  `--max-num-batched-tokens` without segmented prefill.
  `num_batched_tokens_buckets: [4096]` compiles one prefill graph, so a short
  prompt is padded to 4096 tokens.
- `all_greedy` makes the server sample greedily for every request.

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

With the folder installed, `LLM(...)` finds the architecture without a
`register_model` call:

```python
from vllm import LLM, SamplingParams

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

Without the install, copy `src/` into your application and call
`ModelRegistry.register_model("ArceeForCausalLM", ArceeForCausalLM)` before
you construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)).
That registration reaches the engine-core and worker processes only through
the default `fork` start method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`,
install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 4, LNC 1) | Not tested |

## Example Checkpoints

- <https://huggingface.co/arcee-ai/AFM-4.5B> at revision
  `e84d19711eca5817c1608cb344d931bf05c966dd`, which the tests and the
  commands above pin (BF16, two safetensors files, about 9.3 GB, Apache 2.0
  license).

Other `ArceeForCausalLM` checkpoints are untested; `arcee-ai/AFM-4.5B-Base`,
for example, has the same layer geometry and RoPE settings with a
128004-entry vocabulary and a different EOS token id.

The factory (`src/factory.py`) raises a `ValueError` for a checkpoint dtype
other than BF16, a `quantization_config` or a `neuron_config` quantization
other than `bf16`, a `hidden_act` other than `relu2`, attention or MLP
biases, a RoPE type other than `default` and `yarn`, a KV cache dtype other
than BF16, and a `max_num_batched_tokens` below `max_model_len` without
`kv_segment_size_buckets`. The model raises one for a TP size that does not
divide the 20 query heads, the 4 KV heads (or a multiple of them) and the
18432 MLP columns, so TP 1, 2 and 4 build.

## Testing

The integration test serves the model at TP 4 and LNC 1 on one
`trn2.48xlarge` and validates its per-token logits against a HuggingFace
reference. It reads the checkpoint from `AFM_4_5B_CHECKPOINT` (a local
directory), or downloads the pinned revision (about 9.3 GB):

```bash
AFM_4_5B_CHECKPOINT=/path/to/AFM-4.5B VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/arcee/test/integration/test_model.py \
    -v -s --timeout=14400
```

The two cases, `[1-9216]` and `[4-9216]`, run batch 1 and batch 4 (each
prompt in 4 sequences) at a 9216-token model length. The two prompts, a
warehouse log with a question about its first lines and a report with a
request for a summary, are built in the test file from fixed text and cut to
8000 to 8192 tokens with the checkpoint's tokenizer, past the 4096 original
YaRN positions. Each prompt prefills in two 4096-token chunks, so the second
chunk reads the first from the KV cache.

The test validates the raw logits of 16 decoded tokens per prompt
(three-way: FP32 HF, BF16 HF and Neuron) with the default BF16 tolerance map:
top-K bounds 0.03 (K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09 (all), each with
an atol of 1e-5. `result.passed` also accepts a run on an aggregate score
alone, so the test additionally asserts on every prompt that the largest
L-inf and L2 errors against FP32 are smaller than 1.5x those of the BF16 HF
reference (`pp_max_linf_1.5x`, `pp_max_l2_1.5x`).

The test does not need the `pip install`: it registers the factory itself,
and vLLM's engine-core and worker processes inherit that registration through
the default `fork` start method. It stops early when
`VLLM_WORKER_MULTIPROC_METHOD` names another method. Every contrib folder has
a `test_model.py`, so collect one model folder per pytest invocation, or pass
`--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/arcee/test/unit/ -v --timeout=1800
```

- `test_loading.py` (35 tests): the plugin entry point and vLLM's model
  protocol checks, the config parse, the factory and TP size checks, the MLP
  chunk sizes, checkpoint mapping coverage, the MLP chunk loaders, and a TP 2
  and TP 4 load of a tiny random-weight checkpoint.
- `test_components.py` (17 tests): YaRN RoPE against HF to position 65535,
  the MLP kernel in the NKI simulator at the AFM-4.5B chunk shapes, and the
  MLP, attention and segmented prefill against HF layer 0 at TP 4 and TP 2 on
  the tiny checkpoint (three-way), plus a prefill with padding slots (-1).
- `test_tiny_e2e.py` (2 tests): the full vLLM offline pipeline at TP 2 on the
  tiny checkpoint, raw logits of every vocabulary id against HF.

The segmented-prefill and end-to-end cases run once through the NKI kernels
in the simulator (`NKI_SIMULATOR=1`) and once through the torch fallbacks.
The tiny checkpoint (2 layers, hidden size 1024, 8 query and 4 KV heads of
size 128, 509-entry vocabulary, YaRN, untied LM head) has as many KV heads
per rank as AFM-4.5B at TP 4 (1) and TP 2 (2). There is no `test/module/`;
the per-component comparisons run in `test/unit/test_components.py`.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location as `contrib_arcee_src`, so no test needs the
repository root on `sys.path` or the folder installed.
`test/arcee_test_utils.py` holds the shared helpers. `test/conftest.py` puts
`test/` on `sys.path`, provides the `dist_cleanup` fixture, and shuts down the
plugin's `MPExecutor` worker pool when the session ends.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-01)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `arcee-ai/AFM-4.5B` at revision
`e84d19711eca5817c1608cb344d931bf05c966dd`, from a local snapshot
(`AFM_4_5B_CHECKPOINT`) for the integration test and by Hub id with
`--revision` for the server. The environment had `NEURON_LOGICAL_NC_CONFIG=2`;
the `logical_nc_config` key took precedence and both ran at LNC 1. The
workers log 12.00 GiB of HBM per logical NeuronCore and 2.15 GiB of model
weights per rank.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU | 54 passed, 0 failed, 0 skipped (62.06 s) |
| `test_model_accuracy[1-9216]` | TP 4, LNC 1, BF16, batch 1, model length 9,216, 2 prompts of 8,000 to 8,192 tokens × 16 greedy tokens, 4,096-token chunks with segmented prefill | PASSED (228.026 s) |
| `test_model_accuracy[4-9216]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (236.575 s) |
| `vllm serve` smoke | The serve command under Usage, `VLLM_NEURON_BACKEND=neuron_native`, after `pip install --no-deps -e contrib/models/arcee` | Passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server; an 8,114-token prompt (a synthetic ledger of 308 trade records and a request for a report), `max_tokens` 1024, `temperature` 0, `ignore_eos` | Passed: 8,114 prompt tokens, 1,024 completion tokens (9,138 of the 9,216 positions), `finish_reason` `length`, 15.9 s |

The integration test took 465.51 s for both cases, including the HuggingFace
reference (computed once, in 69.27 s) and the graph compilation of each case.
The long-prompt smoke checks lengths and the finish reason only. Its
completion starts `' The ledger provides a detailed record of trade activities a'`;
the first 400 characters end in repeats of the line
`- Day 126: Sold 770 units of wool.`, and the last 200 characters are that
line only.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-9216]` | 1/2, warehouse log | PASSED | 0.0175 at token 10 | 0.0181 at token 2 | 0.0181 at token 2 | 0.0181 at token 2 | 0.0000 (none) |
| `[1-9216]` | 2/2, technology report | PASSED | 0.0211 at token 12 | 0.0211 at token 12 | 0.0211 at token 12 | 0.0211 at token 12 | 0.0000 (none) |
| `[4-9216]` | 1/2, warehouse log | PASSED | 0.0143 at token 1 | 0.0169 at token 9 | 0.0169 at token 9 | 0.0181 at token 0 | 0.0000 (none) |
| `[4-9216]` | 2/2, technology report | PASSED | 0.0161 at token 12 | 0.0161 at token 12 | 0.0161 at token 12 | 0.0161 at token 12 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token is the generated token (0 is
the first). Every generated token passed, with the same maxima in all 4 rows
of `[4-9216]`. Both cases pass the per-prompt two-way check (2/2 prompts);
`[1-9216]` passes on it alone (aggregate σ-ratio 1.0615 > 1.0), while
`[4-9216]` also meets the σ-ratio criterion (0.9960 ≤ 1.0). `agg_bc` is FAIL
in both.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; the log prints batch row 0 only):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-9216]` | 1/2 | 0.0131 | 0.0159 | 1.21x | 0.0191 | 0.0188 | 0.98x |
| `[1-9216]` | 2/2 | 0.0172 | 0.0182 | 1.06x | 0.0112 | 0.0120 | 1.07x |
| `[4-9216]` | 1/2 | 0.0131 | 0.0159 | 1.21x | 0.0191 | 0.0172 | 0.90x |
| `[4-9216]` | 2/2 | 0.0172 | 0.0182 | 1.06x | 0.0112 | 0.0092 | 0.82x |

The asserted `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both cases.
Informational per-token checks, not asserted, in both cases:
`pp_tok_linf_1.5x` 0/2, `pp_tok_l2_1.5x` 1/2, `pp_tok_linf_2.0x` and
`pp_tok_l2_2.0x` 2/2 (largest per-token ratios 1.80x for L-inf at
`[4-9216]` prompt 2 token 8, and 1.56x for L2 at prompt 1 token 7 in both
cases).

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. One request
with all 3 prompts at `max_tokens` 16 returned a prefix of each output.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris." is a true statement.\nTrue\n\nThe Eiffel Tower is loca'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `'"Write a function that calculates the nth Fibonacci number u'` |

### Exceptions

- **Untested on Neuron:** TP sizes other than 4 (TP 2 runs only in the CPU
  unit tests, TP 1 is only built there), LNC 2, Trn3, vLLM Neuron versions
  other than 0.32.0.1.3.0, model lengths other than 9216 (no Neuron run goes
  past 9216 of the 65536 positions), batch sizes other than 1 and 4, and
  single-step prefill (segmented prefill off).
- **Not supported or untested:** quantization and the FP8 KV cache (both
  refused), prefix caching, LoRA, speculative decoding, pipeline parallelism,
  non-greedy sampling and asynchronous scheduling.
- **Accuracy scope:** the logit test checks 16 generated tokens per prompt;
  the 1,024-token completion of the long-prompt smoke is not checked against
  a reference, and there is no dataset evaluation (for example GSM8K or
  MMLU).
- **The offline `LLM(...)` example was not run as written.** The integration
  test builds `LLM(...)` with the same parallelism, length, prefill and LNC
  arguments, but from a local copy of the pinned revision, with its own
  registration, the logit arguments and one decode batch bucket per case.
- **Other checkpoints**, including `arcee-ai/AFM-4.5B-Base`, are untested.
