# Contrib Model: StarCoder2 (Text, Code)

Serve [StarCoder2-3B](https://huggingface.co/bigcode/starcoder2-3b), a
3B-parameter dense decoder-only code model, with vLLM on AWS Trainium2 through
the `vllm-neuron` plugin, in BF16 with tensor parallelism. StarCoder2 differs
from a Llama-style decoder in its LayerNorm with a bias, its non-gated GELU
tanh MLP and a bias on every linear projection, and it has a 4,096-token
sliding window. The implementation is in `src/`, built on the plugin's shared
operators and NKI kernels, and `src/README.md` describes the architecture and
the status of each feature.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/starcoder2
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Starcoder2ForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM maps `Starcoder2ForCausalLM` to
its own Transformers backend; while this package is installed, the entry point
replaces that mapping with the Neuron class in `src/`. `pip uninstall
vllm-neuron-contrib-starcoder2` removes the registration.

### Serve with the OpenAI-compatible server

These are the flags of the tested serve run. `--host 127.0.0.1` keeps the
server local to the host.

```bash
vllm serve bigcode/starcoder2-3b \
    --revision 733247c55e3f73af49ce8e9c7949bf14af205928 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [4096], "num_seqs_buckets": [1, 4]}}'
```

The prefill bucket (4,096 tokens) and the two decode batch buckets (1 and 4)
are the shapes of the two integration test cases; each bucket compiles its
own graph.

StarCoder2-3B is a base code model, not a chat model, so use the completions
endpoint:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "bigcode/starcoder2-3b",
        "prompt": "def fibonacci(n):",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder pip-installed, the plugin entry point has already
# registered Starcoder2ForCausalLM.
llm = LLM(
    model="bigcode/starcoder2-3b",
    revision="733247c55e3f73af49ce8e9c7949bf14af205928",
    tensor_parallel_size=4,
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
            "num_seqs_buckets": [1, 4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["def fibonacci(n):"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application and call
`ModelRegistry.register_model("Starcoder2ForCausalLM", <the factory class>)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)), as the integration test does. The
registration reaches the engine core and the workers only because the offline
path forks them, so do not set `VLLM_WORKER_MULTIPROC_METHOD=spawn`.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1`. See the
top-level `README.md` for the `VLLM_NEURON_*` environment variables.

### Configuration notes

- **Dtype.** The checkpoint stores FP32 weights; the implementation casts each
  weight to BF16 at load and computes in BF16. Pass `--dtype bfloat16`.
- **Context length.** Every StarCoder2 checkpoint (3B, 7B and 15B) has a
  4,096-token sliding window. The implementation does not apply the window, so
  the factory refuses a `--max-model-len` above 4,096. Up to 4,096 tokens,
  full causal attention gives the same result as the windowed attention.
- **Prefill steps.** Without segmented prefill, a prefill step attends only to
  its own tokens, so the factory refuses a `--max-num-batched-tokens` below
  `--max-model-len` unless segmented prefill is on (a step budget of 512,
  1,024 or 2,048 tokens, or `kv_segment_size_buckets` in `neuron_config`).
- **Parallelism.** The tensor-parallel size must divide 24 (query heads), and
  be a multiple of 2 or divide 2 (KV heads). Prefill is sequence-parallel, so a
  prefill bucket must be a multiple of the tensor-parallel size and larger
  than it.
- **LNC.** The commands set `"logical_nc_config": 1`, the default of vLLM
  Neuron 0.32.0.1.3.0, explicitly; TP 4 then uses 4 of the 128 logical
  NeuronCores of a trn2.48xlarge (4 physical NeuronCores). On Kubernetes, read
  "LNC on Kubernetes" in `docs/guides/features-guide.md` first.
- **Startup time.** The first start compiles the Neuron graphs. Raise
  `VLLM_ENGINE_READY_TIMEOUT_S` (engine-core start) and
  `NEURON_LIBTORCH_COMPILATION_TIMEOUT` (one graph compile), both 600 seconds
  by default, if a cold compile takes longer; the integration test command
  below sets 7200 and 2400.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 4, LNC 1), see [Validation report](#validation-report) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only.

## Example Checkpoints

- <https://huggingface.co/bigcode/starcoder2-3b> at revision
  `733247c55e3f73af49ce8e9c7949bf14af205928`, which the tests pin. The
  checkpoint is under the BigCode OpenRAIL-M v1 license
  (`bigcode-openrail-m`), which restricts some uses; read it before you use the
  model.

The other StarCoder2 checkpoints (`bigcode/starcoder2-7b` with 36 query and 4
KV heads, `bigcode/starcoder2-15b` with 48 query and 4 KV heads) share the
architecture and the 4,096-token sliding window, but they are untested.
`src/README.md` lists the configurations that the factory refuses.

## Testing

The tests load `src/` by file location through `test/_local_src.py`, so they
need neither this package installed nor the repository root on `sys.path`.
`test/starcoder2_test_utils.py` holds the shared constants and checkpoint
helpers, and `test/conftest.py` the cleanup fixtures. Every contrib folder has
a `test_model.py`, so run one model's tests per pytest invocation, or pass
`--import-mode=importlib`.

The checkpoint is about 12 GB (FP32). Tests that need the weights read them
from `STARCODER2_CHECKPOINT_PATH`, a local copy of the pinned revision:

```bash
hf download bigcode/starcoder2-3b \
    --revision 733247c55e3f73af49ce8e9c7949bf14af205928 \
    --local-dir /data/starcoder2-3b
export STARCODER2_CHECKPOINT_PATH=/data/starcoder2-3b
```

### Integration test

`test/integration/test_model.py` serves the model through the offline
`LLM(...)` API at TP 4 and LNC 1 and runs two cases, `[1-4096]` and `[4-4096]`
(batch 1 and 4, model length 4,096). Each validates the raw logits of two
prompts, 16 decode tokens each, against HuggingFace CPU BF16 and FP32
references. The prompts are fixed text (a maintenance log and a Python source
file) cut to 4,064 tokens, so each sequence is 4,080 tokens long, inside the
sliding window. The tolerance map is the template's (`1e-5` argmax bound; K5
0.03, K50 0.05, K1000 0.08, all 0.09). Besides `result.passed`, the test
asserts `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every prompt. It needs 4
NeuronCores.

```bash
NEURON_LOGICAL_NC_CONFIG=1 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
pytest contrib/models/starcoder2/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware:

- `test_loading.py`: registration and the plugin entry point, config parse,
  factory and TP-size checks, MLP chunks at TP 1, 2, 4 and 8, checkpoint
  mapping coverage, per-rank shapes at TP 4 and TP 2 (from the safetensors
  header), weight-loader transforms, the torch MLP and chunked kernel calls
  against the HF MLP, the prefill KV write with a padding slot, and a full
  4-rank CPU load of the checkpoint.
- `test_tiny_e2e.py`: the full vLLM pipeline at TP 4 on a random-weight tiny
  StarCoder2, against the HF reference by the three-way rule: a 37-token
  prompt in one prefill step, and a 700-token prompt in two 512-token steps
  with segmented prefill.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/starcoder2/test/unit/ -v --timeout=1800
```

With `STARCODER2_CHECKPOINT_PATH` set, all 22 tests run. Without it,
`test_full_checkpoint_load[4]` skips.

### Optional: module tests

This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-01)

One run on one `trn2.48xlarge` at TP 4 and LNC 1: the tests in this folder,
then the serve command under Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1` and `NEURON_LOGICAL_NC_CONFIG=1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [bigcode/starcoder2-3b](https://huggingface.co/bigcode/starcoder2-3b)
at revision `733247c55e3f73af49ce8e9c7949bf14af205928`. The workers log LNC 1,
12.00 GiB of HBM per logical NeuronCore and 1.50 GiB of model weights per rank.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU, `STARCODER2_CHECKPOINT_PATH` set | 22 passed, 0 failed, 0 skipped (29.92 s) |
| `test_model_accuracy[1-4096]` | TP 4, LNC 1, BF16, batch 1, model length 4,096, one 4,096-token prefill bucket, 2 prompts of 4,064 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (176.155 s) |
| `test_model_accuracy[4-4096]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (180.283 s) |
| `vllm serve` smoke | The serve command under Usage, with the environment variables of the integration test command, after `pip install --no-deps -e contrib/models/starcoder2` | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 3,771-token prompt (a synthetic ledger of 103 trade records and a question), `max_tokens` 256, `temperature` 0, `ignore_eos` | passed: 3,771 prompt tokens, 256 completion tokens, `finish_reason` `length`, 3.7 s |

The long-prompt smoke checks only the lengths and the finish reason. Its greedy
completion repeats one question line and starts
`'\n\nQuestion: Write a detailed report that summarizes the ledg'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2, maintenance log | PASSED | 0.0079 at token 5 | 0.0103 at token 5 | 0.0136 at token 13 | 0.0169 at token 10 | 0.0000 (none) |
| `[1-4096]` | 2/2, Python source | PASSED | 0.0069 at token 12 | 0.0124 at token 13 | 0.0155 at token 13 | 0.0155 at token 13 | 0.0000 (none) |
| `[4-4096]` | 1/2, maintenance log | PASSED | 0.0073 at token 9 | 0.0096 at token 12 | 0.0098 at token 10 | 0.0157 at token 10 | 0.0000 (none) |
| `[4-4096]` | 2/2, Python source | PASSED | 0.0084 at token 3 | 0.0084 at token 3 | 0.0084 at token 3 | 0.0119 at token 13 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed (in `[4-4096]` the maxima
are the same in all 4 batch rows). Both cases pass `result.passed` on this
per-prompt two-way check (2/2 prompts), not on an aggregate score: the
aggregate σ-ratio is 0.9812 (≤ 1.0) in `[1-4096]` and 1.0565 (> 1.0) in
`[4-4096]`, and `agg_bc` is FAIL in both.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; batch row 0, the only row the log prints):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2 | 0.0200 | 0.0137 | 0.69x | 0.0444 | 0.0439 | 0.99x |
| `[1-4096]` | 2/2 | 0.0233 | 0.0147 | 0.63x | 0.1010 | 0.1005 | 1.00x |
| `[4-4096]` | 1/2 | 0.0200 | 0.0146 | 0.73x | 0.0444 | 0.0460 | 1.04x |
| `[4-4096]` | 2/2 | 0.0233 | 0.0183 | 0.79x | 0.1010 | 0.1038 | 1.03x |

The asserted checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` hold for a prompt
when the Neuron maximum is below 1.5 × the CPU BF16 maximum, both taken over
every batch row and generated token. Both are 2/2 in both cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `` ' Paris.\n\n```\n\nI want to get the value of the attribute `valu' `` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

### Exceptions

- **Tensor-parallel sizes.** Only TP 4 (at LNC 1) runs on device. TP 1, 2 and
  8 are checked on CPU only (head split, MLP chunks, per-rank weight shapes at
  TP 2).
- **Context.** Model lengths above 4,096 tokens are refused, because the
  sliding window is not applied. On device, the longest sequences are the
  4,080 tokens of the logit test and the 3,771 + 256 tokens of the
  long-prompt smoke.
- **Prefill.** Chunked prefill with segmented prefill runs only in the CPU
  tiny end-to-end test.
- **Offline example.** The `LLM(...)` example under Usage was not run as
  written. The integration test uses the same parallelism, length and
  prefill-bucket arguments, plus its own registration, the logit arguments and
  one decode batch bucket per case.
- **Untested or not supported.** Trn3; other plugin and SDK versions;
  quantized checkpoints and the FP8 KV cache (the factory refuses both);
  prefix caching; LoRA (not implemented); speculative decoding (present in the
  code, not run); non-greedy on-device sampling; data parallelism; multi-node
  serving; dataset evaluation; the 7B and 15B checkpoints.
