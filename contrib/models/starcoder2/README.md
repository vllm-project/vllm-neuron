# Contrib Model: StarCoder2 (Text, Code)

[StarCoder2-3B](https://huggingface.co/bigcode/starcoder2-3b) is a 3B-parameter
dense decoder-only code model: 30 layers, hidden size 3072, grouped-query
attention with 24 query heads and 2 KV heads (head size 128), default RoPE
with theta 999999.44, a 4,096-token sliding window, and a 49152-token
vocabulary with tied input and output embeddings. It differs from a
Llama-style decoder in three places:

- LayerNorm with a bias (`norm_epsilon` 1e-5) in place of RMSNorm.
- A non-gated MLP, `c_proj(gelu_tanh(c_fc(x)))`, with intermediate size 12288.
- A bias on every linear projection: Q, K, V, O, `c_fc` and `c_proj`.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. The implementation under `src/` uses
the plugin's shared operators and NKI kernels: fused QKV projection with bias,
flash attention for prefill, the fused decode attention kernel (QKV, RoPE, KV
cache write and O projection with biases), and the fused MLP kernel with the
GELU tanh activation. `src/README.md` describes the implementation and the
status of each feature.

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
registers `Starcoder2ForCausalLM` in every vLLM process: the API server, the
engine core and each tensor-parallel worker. So `vllm serve` and `LLM(...)`
find it with no other setup. vLLM maps `Starcoder2ForCausalLM` to its own
Transformers backend; while this package is installed, the entry point
replaces that mapping with the Neuron class in `src/`. `pip uninstall
vllm-neuron-contrib-starcoder2` removes the registration.

The Neuron class differs from vLLM's Transformers-backend class: it does not
apply the sliding window, so its factory refuses a model length above the
4,096-token window (see the configuration notes below), and the factory
refuses the other configurations listed under
[Example Checkpoints](#example-checkpoints).

### Serve with the OpenAI-compatible server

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

Then send a request:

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

StarCoder2-3B is a base code model, not a chat model, so use the completions
endpoint.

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
[contrib/README.md](../../README.md)). That registration reaches the engine
core and the workers only because the offline path forks them; under
`VLLM_WORKER_MULTIPROC_METHOD=spawn` they resolve vLLM's Transformers backend
class instead. `test/integration/test_model.py` uses this option.

Configuration notes:

- **Dtype.** The checkpoint stores FP32 weights. The implementation computes in
  BF16 and casts each weight to BF16 when it loads it. `--dtype bfloat16`
  keeps vLLM's model dtype the same.
- **Context length.** Every StarCoder2 checkpoint (3B, 7B and 15B) has a
  4,096-token sliding window. The implementation does not apply the window, so
  the factory refuses a `--max-model-len` above 4,096. Up to 4,096 tokens,
  every earlier position of a sequence is inside the window, so full causal
  attention gives the same result as the windowed attention.
- **Prefill steps.** Without segmented prefill, a prefill step attends only to
  its own tokens. The factory therefore refuses a `--max-num-batched-tokens`
  below `--max-model-len` unless segmented prefill is on (a step budget of
  512, 1,024 or 2,048 tokens, or `kv_segment_size_buckets` in
  `neuron_config`). The commands above prefill every prompt in one step.
- **Sequence-parallel prefill.** A prefill bucket must be a multiple of the
  tensor-parallel size and larger than it.
- **Tensor parallelism.** 24 query heads and 2 KV heads: the tensor-parallel
  size must divide 24, and be a multiple of 2 or divide 2. Only TP 4 runs on
  device in the tests.
- **LNC and cores.** The commands set `"logical_nc_config": 1`, the default of
  vLLM Neuron 0.32.0.1.3.0, explicitly. At LNC 1 a trn2.48xlarge has 128
  logical NeuronCores; TP 4 uses 4 of them (4 physical NeuronCores), with
  12 GiB of HBM per rank. In the validation run each rank reports 1.50 GiB
  of model weights. On Kubernetes, read "LNC on Kubernetes" in
  `docs/guides/features-guide.md` before you set the degree.
- **Startup time.** The first start compiles the Neuron graphs. vLLM waits
  `VLLM_ENGINE_READY_TIMEOUT_S` seconds (600 by default) for the engine core
  to start, and the Neuron backend gives one graph compile
  `NEURON_LIBTORCH_COMPILATION_TIMEOUT` seconds (600 by default). Raise them
  if a cold compile takes longer; the validation runs set 7200 and 2400.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1`; the tiny
end-to-end unit tests do exactly that. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

### How the MLP runs

The MLP is non-gated with biases. On Neuron, `NF.mlp` runs the fused NKI MLP
kernel with `skip_gate=True` and `act_fn=ActFnType.GELU_Tanh_Approx`. With a
bias, the prefill kernel accepts an intermediate size of at most 4,096 per
call (`src/mlp_limits.py`). The MLP splits the intermediate part of a rank
into the fewest equal chunks of that size or less, and calls the kernel once
for each chunk; only the first call adds the `c_proj` bias. At TP 4 a rank has
an intermediate part of 3,072, so it is one call. When NKI kernels cannot run
(CPU mode), `Starcoder2MLP._torch_mlp` computes the same arithmetic as the
kernel: the `c_fc` bias and the GELU in FP32, the intermediate rounded to
BF16, and the `c_proj` sum in FP32.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 4, LNC 1), see [Validation report](#validation-report) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/bigcode/starcoder2-3b> at revision
  `733247c55e3f73af49ce8e9c7949bf14af205928`, which the tests pin. The
  checkpoint is under the BigCode OpenRAIL-M v1 license
  (`bigcode-openrail-m`), which restricts some uses; read it before you use the
  model.

The other StarCoder2 checkpoints (`bigcode/starcoder2-7b` with 36 query and 4
KV heads, `bigcode/starcoder2-15b` with 48 query and 4 KV heads) share the
architecture and the 4,096-token sliding window, but they are untested.

The factory refuses: a quantization other than BF16, a checkpoint dtype other
than FP32 or BF16, a `hidden_act` other than a GELU tanh approximation,
`use_bias=False`, a RoPE type other than `default`, an FP8 KV cache, a
`--max-model-len` above the sliding window, and a prompt that can take more
than one prefill step without segmented prefill.

## Testing

The tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_starcoder2_src`.
Nothing in the tests needs the repository root on `sys.path` or this package
installed. `test/starcoder2_test_utils.py` holds the shared constants and the
checkpoint helpers, and `test/conftest.py` puts `test/` on `sys.path` and
provides the `dist_cleanup` and worker-pool cleanup fixtures. Every contrib
folder has a `test_model.py`, so run the tests of one model per pytest
invocation, or pass `--import-mode=importlib`.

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
`LLM(...)` API on one node at TP 4 and LNC 1, and runs two cases,
`test_model_accuracy[1-4096]` and `test_model_accuracy[4-4096]` (batch 1 and
batch 4, model length 4,096). Each case validates the raw logits of two
prompts, 16 decode tokens each, against a HuggingFace golden reference
(three-way: Neuron, CPU BF16 and CPU FP32). The two prompts are built in the
test from fixed text (a maintenance log and a Python source file) and cut to
4,064 tokens, so with the 16 generated tokens each sequence is 4,080 tokens
long, inside the 4,096-token window. The tolerance map has the strict `1e-5`
argmax bound and top-K logit bounds of 0.03 (K=5), 0.05 (K=50), 0.08 (K=1000)
and 0.09 (all). The test asserts `result.passed`, and then that both
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` hold for every prompt. It needs 4
NeuronCores. Without `STARCODER2_CHECKPOINT_PATH` it downloads the pinned
revision. The HF references of the two prompts run on the host CPU first.

```bash
NEURON_LOGICAL_NC_CONFIG=1 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
pytest contrib/models/starcoder2/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware:

- `test_loading.py`: the registration contract and the plugin entry point,
  the config parse, the factory checks (including the FP8 KV cache, the
  sliding-window limit and the prefill-step check), the TP size checks and the
  MLP chunks at TP 1, 2, 4 and 8, the checkpoint mapping coverage and the
  per-rank shapes at TP 4 and TP 2 (from the safetensors header of the pinned
  revision, which the Hub serves without the weights), the weight-loader
  transforms, the MLP kernel bound, the torch MLP and the chunked kernel calls
  against the HF MLP, the prefill KV write with a padding slot, and a full
  4-rank CPU load of the checkpoint (skips without
  `STARCODER2_CHECKPOINT_PATH`).
- `test_tiny_e2e.py`: the full vLLM pipeline at TP 4 on a random-weight tiny
  StarCoder2 (2 layers, 1 KV head per rank as in the real model), compared
  with the HF reference by the three-way rule. One case prefills a 37-token
  prompt in one step. The other prefills a 700-token prompt in two steps of a
  512-token budget, with segmented prefill.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/starcoder2/test/unit/ -v --timeout=1800
```

With `STARCODER2_CHECKPOINT_PATH` set, all 22 tests run (22 passed in the
validation report). Without it, `test_full_checkpoint_load[4]` skips.

### Optional: module tests

This folder has no module tests. The unit tests compare the MLP and the KV
cache write in isolation on CPU, and the integration test validates the
assembled model on device.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-01)

Every result in this section comes from one run at this revision on one
`trn2.48xlarge`, at TP 4 and LNC 1: the tests in this folder, then the serve
command under Usage with the requests described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1` and `NEURON_LOGICAL_NC_CONFIG=1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [bigcode/starcoder2-3b](https://huggingface.co/bigcode/starcoder2-3b)
at revision `733247c55e3f73af49ce8e9c7949bf14af205928`, the revision that the
tests pin. The workers log LNC 1, 12.00 GiB of HBM per logical NeuronCore and
1.50 GiB of model weights per rank. TP 4 uses 4 of the 128 logical
NeuronCores of the instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU, `STARCODER2_CHECKPOINT_PATH` set (so `test_full_checkpoint_load[4]` ran) | 22 passed, 0 failed, 0 skipped (29.92 s) |
| `test_model_accuracy[1-4096]` | TP 4, LNC 1, BF16, batch 1, model length 4,096, one 4,096-token prefill bucket, 2 prompts of 4,064 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (176.155 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Asserted `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2. Aggregate σ-ratio 0.9812 ≤ 1.0 |
| `test_model_accuracy[4-4096]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (180.283 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Asserted `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2. Aggregate σ-ratio 1.0565 > 1.0 |
| `vllm serve` smoke | The serve command under Usage, with the environment variables of the integration test command, after `pip install --no-deps -e contrib/models/starcoder2` (the plugin entry point registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 3,771-token prompt (a synthetic ledger of 103 trade records and a question), `max_tokens` 256, `temperature` 0, `ignore_eos` | passed: 3,771 prompt tokens, 256 completion tokens, `finish_reason` `length`, 3.7 s |

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. Its greedy
completion repeats one question line, and its first 60 characters are
`'\n\nQuestion: Write a detailed report that summarizes the ledg'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2, maintenance log | PASSED | 0.0079 at token 5 | 0.0103 at token 5 | 0.0136 at token 13 | 0.0169 at token 10 | 0.0000 (none) |
| `[1-4096]` | 2/2, Python source | PASSED | 0.0069 at token 12 | 0.0124 at token 13 | 0.0155 at token 13 | 0.0155 at token 13 | 0.0000 (none) |
| `[4-4096]` | 1/2, maintenance log | PASSED | 0.0073 at token 9 | 0.0096 at token 12 | 0.0098 at token 10 | 0.0157 at token 10 | 0.0000 (none) |
| `[4-4096]` | 2/2, Python source | PASSED | 0.0084 at token 3 | 0.0084 at token 3 | 0.0084 at token 3 | 0.0119 at token 13 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed: 16 per prompt in
`[1-4096]` and 64 per prompt (16 in each of 4 batch rows) in `[4-4096]`. In
`[4-4096]` the per-row maxima above are the same in all 4 rows.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts), and the asserted per-prompt FP32 checks
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both. The aggregate
σ-ratio is 0.9812 (≤ 1.0) in `[1-4096]` and 1.0565 (> 1.0) in `[4-4096]`, and
`agg_bc` is FAIL in both, so neither aggregate criterion is needed for the
pass.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-4096]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2 | 0.0200 | 0.0137 | 0.69x | 0.0444 | 0.0439 | 0.99x |
| `[1-4096]` | 2/2 | 0.0233 | 0.0147 | 0.63x | 0.1010 | 0.1005 | 1.00x |
| `[4-4096]` | 1/2 | 0.0200 | 0.0146 | 0.73x | 0.0444 | 0.0460 | 1.04x |
| `[4-4096]` | 2/2 | 0.0233 | 0.0183 | 0.79x | 0.1010 | 0.1038 | 1.03x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.04x.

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
  8 are built and checked on CPU (head split, MLP chunks, per-rank weight
  shapes at TP 2), but no device run covers them.
- **Context.** Model lengths above 4,096 tokens are refused, because the
  sliding window is not applied. On device, the longest sequences are the
  4,080 tokens of the logit test and the 3,771 + 256 tokens of the
  long-prompt smoke.
- **Prefill.** Chunked prefill with segmented prefill runs only in the CPU
  tiny end-to-end test. No device run covers it.
- **Offline example.** The offline `LLM(...)` example under Usage was not run
  as written. The integration test builds `LLM(...)` with the same
  parallelism, length and prefill-bucket arguments, but from a local copy of
  the pinned revision, with its own registration, the logit arguments
  (`max_logprobs=-1`, `logprobs_mode="raw_logits"`) and one decode batch
  bucket per case.
- **Untested or not supported.** Trn3; other plugin and SDK versions;
  quantized checkpoints and the FP8 KV cache (the factory refuses both);
  prefix caching; LoRA (not implemented); speculative decoding
  (present in the code, not run); non-greedy on-device sampling; data
  parallelism; multi-node serving; dataset evaluation; the 7B and 15B
  checkpoints.
