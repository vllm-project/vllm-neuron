# Contrib Model: Phi (Text)

[Phi-2](https://huggingface.co/microsoft/phi-2) is a 2.7B-parameter dense
decoder-only base model: 32 layers, hidden size 2560, multi-head attention
with 32 query and 32 KV heads of size 80, an MLP of size 10240 and a
51200-entry vocabulary with an untied LM head. It differs from a Llama-style
decoder in these places:

- One LayerNorm with a weight and a bias (`layer_norm_eps` 1e-5) in each
  layer, and a parallel residual: `h = x + attn(ln(x)) + mlp(ln(x))`.
- Partial RoPE: only the first 40% of each head (32 of 80 channels,
  `partial_rotary_factor` 0.4, theta 10000) is rotated.
- The MLP is not gated: `fc2(gelu_tanh(fc1(x)))`.
- Every projection has a bias: q/k/v, dense, fc1, fc2 and the LM head.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. The implementation under `src/` uses
the plugin's shared operators and NKI kernels: the QKV projection, flash
attention for prefill, the O projection, the fused decode attention kernel
(QKV, partial RoPE, attention, O projection and the KV cache update) and the
fused MLP kernel. `src/README.md` describes the implementation, the
partial-RoPE layout and the status of each feature.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/phi
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `PhiForCausalLM` in every vLLM process: the API server, the engine
core and each tensor-parallel worker. So `vllm serve` and `LLM(...)` find it
with no other setup. vLLM ships its own `PhiForCausalLM`; while this package is
installed, the entry point replaces that registry entry with the Neuron class
in `src/`. `pip uninstall vllm-neuron-contrib-phi` removes the registration.

The Neuron class differs from vLLM's class in what it accepts: its factory
refuses the configurations listed under
[Example Checkpoints](#example-checkpoints), and it always computes in BF16.

### Serve with the OpenAI-compatible server

```bash
vllm serve microsoft/phi-2 \
    --revision 810d367871c1d460086d9f82db8696f2e0a0fcd0 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

`--host 127.0.0.1` keeps the server on the local machine. The prefill bucket
(2,048 tokens) and the two decode batch buckets (1 and 4) are the shapes of
the two integration test cases; each bucket compiles its own graph.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "microsoft/phi-2",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Phi-2 is a base model, not a chat model, so use the completions endpoint.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder pip-installed, the plugin entry point has already
# registered PhiForCausalLM.
llm = LLM(
    model="microsoft/phi-2",
    revision="810d367871c1d460086d9f82db8696f2e0a0fcd0",
    tensor_parallel_size=8,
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
            "num_seqs_buckets": [1, 4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application and call
`ModelRegistry.register_model("PhiForCausalLM", <the factory class>)` before
you construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)).
That registration reaches the engine core and the workers only because the
offline path forks them; under `VLLM_WORKER_MULTIPROC_METHOD=spawn` they
resolve vLLM's own class instead. `test/integration/test_model.py` uses this
option.

Configuration notes:

- **Dtype.** The checkpoint stores float16 weights. The implementation
  computes in BF16, and the loader casts each weight from float16 to BF16 (a
  dtype cast, not a quantization). Pass `--dtype bfloat16`.
- **Context length.** `max_position_embeddings` is 2,048, and the commands
  above and the integration test configure that model length. The logit
  validation runs prompts of 6 and 11 tokens, and the validation run adds one
  `vllm serve` request with a 1,470-token prompt and 512 completion tokens
  (1,982 positions), which checks the lengths and the finish reason only.
  Longer prompts are untested (see [Exceptions](#exceptions)). A
  `--max-model-len` above 2,048 needs `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`, and
  is untested.
- **Prefill steps.** Without segmented prefill, a prefill step attends only to
  its own tokens. The factory therefore refuses a `--max-num-batched-tokens`
  below `--max-model-len` unless segmented prefill is on (a supported step
  budget, or `kv_segment_size_buckets` in `neuron_config`). The commands above
  prefill every prompt in one step.
- **Tensor parallelism.** 32 query heads, 32 KV heads and 10,240 MLP
  channels: the tensor-parallel size must divide 32 and 10,240. Prefill is
  sequence-parallel, so a prefill bucket must be a multiple of the
  tensor-parallel size and larger than it. Only TP 8 runs on device in the
  tests (4 query heads and 4 KV heads on each rank).
- **LNC and cores.** The commands set `"logical_nc_config": 1`, the default of
  vLLM Neuron 0.32.0.1.3.0, explicitly. At LNC 1 a trn2.48xlarge has 128
  logical NeuronCores; TP 8 uses 8 of them (8 physical NeuronCores), each with
  12 GiB of HBM. In the validation run each worker logged 0.65 GiB of model
  weights (BF16), about 5.2 GiB over the 8 ranks. On Kubernetes, read "LNC
  on Kubernetes" in `docs/guides/features-guide.md` before you set the
  degree.
- **Startup time.** The first start compiles the Neuron graphs. vLLM waits
  `VLLM_ENGINE_READY_TIMEOUT_S` seconds (600 by default) for the engine core
  to start, and the Neuron backend gives one graph compile
  `NEURON_LIBTORCH_COMPILATION_TIMEOUT` seconds (600 by default). Raise them
  if a cold compile takes longer; the test command below sets 7200 and 2400.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1`; the tiny
end-to-end unit test does exactly that. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 8, LNC 1) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/microsoft/phi-2> at revision
  `810d367871c1d460086d9f82db8696f2e0a0fcd0`, which the tests pin. The
  checkpoint is under the MIT license.

Other checkpoints with the `PhiForCausalLM` architecture, for example
`microsoft/phi-1_5`, are untested.

The factory refuses: a quantized checkpoint, `qk_layernorm`, tied
embeddings, a `hidden_act` other than `gelu_new` or `gelu_pytorch_tanh`, a
KV head count that differs from the query head count, a RoPE type other than
`default`, a rotary dimension that is not a positive even number up to the
head size, an FP8 KV cache, and a prompt that can take more than one prefill
step without segmented prefill.

## Testing

The tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_phi_src`.
Nothing in the tests needs the repository root on `sys.path` or this package
installed. `test/phi_test_utils.py` holds the shared constants, the checkpoint
helpers and the tiny random-weight checkpoints, and `test/conftest.py` puts
`test/` on `sys.path` and provides the `dist_cleanup` and worker-pool cleanup
fixtures. Every contrib folder has a `test_model.py`, so run the tests of one
model per pytest invocation, or pass `--import-mode=importlib`.

The checkpoint is about 5.6 GB (float16). The integration test reads it from
`PHI_CHECKPOINT_PATH`, a local copy of the pinned revision:

```bash
hf download microsoft/phi-2 \
    --revision 810d367871c1d460086d9f82db8696f2e0a0fcd0 \
    --local-dir /data/phi-2
export PHI_CHECKPOINT_PATH=/data/phi-2
```

### Integration test

`test/integration/test_model.py` serves the model through the offline
`LLM(...)` API on one node at TP 8 and LNC 1, and runs two cases,
`test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]` (batch 1 and
batch 4, model length 2,048). Each case validates the raw logits of two
prompts (`The color of the sky is` and `A short summary of the history of the
printing press:`), 16 decode tokens each, against a HuggingFace golden
reference (three-way: Neuron, CPU BF16 and CPU FP32). The tolerance map has
the strict `1e-5` argmax bound and top-K logit bounds of 0.03 (K=5), 0.05
(K=50), 0.08 (K=1000) and 0.09 (all). The test asserts `result.passed`,
which passes when every prompt is within these bounds, or on the aggregate
`agg_sigma_ratio` (at most 1.0) or `agg_bc`. It also asserts
`PER_PROMPT_CHECKS`: `pp_max_linf_1.5x` and `pp_max_l2_1.5x` must be 2/2,
so for each prompt the largest Neuron error against FP32 (L-inf and L2) is
below 1.5 times the largest error of the CPU BF16 reference. The
model scores 51,200 ids and the tokenizer has 50,295 tokens (`vocab_size`
50,257 without the added tokens), so the test requests the logits of all
51,200 ids itself. It needs 8 NeuronCores.
Without `PHI_CHECKPOINT_PATH` it downloads the pinned revision. The HF
references of the two prompts run on the host CPU first.

```bash
NEURON_LOGICAL_NC_CONFIG=1 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
pytest contrib/models/phi/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware and no checkpoint download:

- `test_config.py` (18 tests): the registration contract and the plugin
  entry point, the config parse of the pinned `config.json` and of the
  transformers 5 `rope_parameters` form, the factory checks (checkpoint and
  engine settings), and the checkpoint mapping coverage against the HF
  tensor names.
- `test_components.py` (22 tests): the head-channel permutation and
  the partial RoPE against HF, the decode RoPE table width, the QKV and bias
  loaders (also under a `meta` default device), the LM head bias load, a
  padding slot (`-1`) in the KV cache write, LayerNorm, the MLP at TP 2
  against torch, the order of the bias and residual adds of the decoder
  layer in BF16 (prefill and decode), and the decode kernel call (its
  inputs, with the kernel reported as available).
- `test_tiny_e2e.py` (1 test): the full vLLM offline pipeline at TP 2 on a
  random-weight float16 checkpoint with head_dim 80 and rotary_dim 32, two
  prompts decoded together, with the raw logits of every vocabulary id
  checked against the FP32 HF model.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/phi/test/unit/ -v --timeout=1800
```

Result in the validation run (the host CPU of the `trn2.48xlarge`, in the
image of the [Validation report](#validation-report)): 41 passed, 0 failed,
0 skipped.

### Optional: module tests

This folder has no module tests. The unit tests check the components in
isolation on CPU, and the integration test validates the assembled model on
device.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code and tests in this
folder on one `trn2.48xlarge`, at TP 8 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982.

Checkpoint: [microsoft/phi-2](https://huggingface.co/microsoft/phi-2) at
revision `810d367871c1d460086d9f82db8696f2e0a0fcd0`, the revision that the
tests pin. The integration test read a local snapshot of that revision
through `PHI_CHECKPOINT_PATH`. The server read the config and the tokenizer
of that revision through `--revision`, and the weights from the default
branch, which is at the same revision.

The integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1`,
`VLLM_ENGINE_READY_TIMEOUT_S=7200` and
`NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400` in the environment, with
`"logical_nc_config": 1`, and without `VLLM_NEURON_BACKEND` (the default
`neuron_native` route). Each worker logged
`Neuron HBM: 0.65 GiB used, 11.35 GiB free (trn2, LNC 1)`, and the KV cache
budget line gives 12.00 GiB of HBM per logical NeuronCore and 0.65 GiB of
model weights per rank. TP 8 uses 8 of the 128 logical NeuronCores of the
instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (no `VLLM_NEURON_BACKEND`, so the default `neuron_native` route) | 41 passed, 0 failed, 0 skipped (25.59 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, `max_num_batched_tokens` 2,048 (each prompt prefills in one step), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (196.905 s) on `agg_bc`: the cross-prompt Bhattacharyya coefficient of every generated token is at least 0.99 (the lowest is 0.9958, at generated token 8). The per-prompt two-way check is 0/2 prompts, and the aggregate σ-ratio is 1.0389, above 1.0. The asserted `PER_PROMPT_CHECKS` hold: `pp_max_linf_1.5x` 2/2, `pp_max_l2_1.5x` 2/2 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (272.165 s) on `agg_bc` (the lowest coefficient is 0.9948, at generated token 8). Two-way 0/2 prompts, aggregate σ-ratio 1.0393, above 1.0. `pp_max_linf_1.5x` 2/2, `pp_max_l2_1.5x` 2/2 |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/phi`, which adds the `phi_neuron.plugin:register` entry point to `vllm.general_plugins` | passed (3/3 prompts), with 4, 32 and 32 completion tokens. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,470-token prompt (a synthetic ledger of 57 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,470 prompt tokens, under the 2,048-token step budget, so one prefill step; 512 completion tokens (1,982 of the 2,048 positions), `finish_reason` `length`, 3.2 s |

The integration test took 469.96 s for both cases, including the CPU
reference (computed once, in 12.03 s, then read from the cache) and the
engine start of each case, mostly graph compilation (126.28 s and
121.33 s). The server's graph compilation and warmup took 130.69 s.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`' The ledger contains records from five depots located in dif'`. The
first 400 characters of the completion restate records 1 and 2 of the
prompt, and the last 200 characters end with record 19 and the start of
record 20, each with the day, the depot, the action, the quantity and the
item that the prompt gives, and a remark on the note of the record. The
opening sentence is wrong about the count: the 57 records name 12 depots,
not five.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | FAILED (tokens 1, 6, 7 and 8) | 0.0295 at token 11 | 0.0553 at token 1, over | 0.0561 at token 5 | 0.1198 at token 8, over | 0.0000 (one divergence, at token 8) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | FAILED (tokens 11 and 12) | 0.0311 at token 12, over | 0.0548 at token 11, over | 0.0704 at token 11 | 0.0847 at token 9 | 0.1250 (one divergence, at token 3) |
| `[4-2048]` | 1/2, `The color of the sky is` | FAILED (tokens 6, 7 and 8 of each row) | 0.0298 at token 11 | 0.0386 at token 6 | 0.0542 at token 5 | 0.1163 at token 8, over | 0.0000 (one divergence in each row, at token 8) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | FAILED (tokens 9 and 11 of each row) | 0.0304 at token 9, over | 0.0564 at token 11, over | 0.0616 at token 11 | 0.0821 at token 11 | 0.0000 (one divergence in each row, at token 3) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). "Overall Status" is the per-prompt two-way check of the log, and the
tokens in brackets are the generated tokens that fail it. In `[1-2048]`, 12
of the 16 generated tokens of prompt 1 pass and 14 of prompt 2; in each batch
row of `[4-2048]`, 13 and 14. In `[4-2048]` the four rows of a prompt give
the same maxima (the log's per-batch maxima are equal), so the table gives
them once. `[1-2048]` and `[4-2048]` compile their own graphs, so their
values differ. Before it compares, the validator removes a constant shift
from the logits; the largest shift was 0.109557 (prompt 1) and 0.127686
(prompt 2) in `[1-2048]`, and 0.094819 and 0.116687 in `[4-2048]`.

At each divergence the token that Neuron picked greedily is not the argmax
of the CPU BF16 reference. The validator measures the gap between Neuron's
logits for the two tokens and passes a gap of up to 1 BF16 ULP at the
magnitude of those logits. At generated token 8 of prompt 1, where the FP32
reference continues with `' is'` (id 318), the gap is 0.0000 in both cases:
the two tokens tie in Neuron's BF16 logits. At generated token 3 of prompt 2,
where the FP32 reference continues with `' The'` (id 383), the gap is 0.1250
in `[1-2048]` and 0.0000 in `[4-2048]`; both are within the bound. The
validator then continues along the FP32 reference tokens (teacher forcing).
The log prints the gap but not the token that Neuron picked or the FP32 and
CPU BF16 logits of the two tokens.

Both cases passed `result.passed` on `agg_bc` only. The per-prompt two-way
check is 0/2 prompts in both cases (the bounds that each prompt exceeds are
in the table), and the aggregate σ-ratio is 1.0389 (`[1-2048]`) and 1.0393
(`[4-2048]`), above 1.0. `agg_bc` is PASS in both cases: at each of the 16
generated tokens, the Bhattacharyya coefficient between the distribution of
the Neuron errors and that of the CPU BF16 errors against FP32, pooled over
the two prompts (batch row 0), is at least 0.99. The lowest is 0.9958 and
0.9948, both at generated token 8. The test then asserts
`PER_PROMPT_CHECKS`: `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both
cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0991 | 0.1130 | 1.14x | 0.1302 | 0.1381 | 1.06x |
| `[1-2048]` | 2/2 | 0.0847 | 0.0905 | 1.07x | 0.1594 | 0.1858 | 1.17x |
| `[4-2048]` | 1/2 | 0.0991 | 0.1162 | 1.17x | 0.1302 | 0.1371 | 1.05x |
| `[4-2048]` | 2/2 | 0.0847 | 0.0905 | 1.07x | 0.1594 | 0.1858 | 1.17x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.17x.

Token by token, the largest L-inf ratio is 1.85x in `[1-2048]` and 1.71x in
`[4-2048]`, both at prompt 1, generated token 5, where the CPU BF16 L-inf is
the lowest of that prompt (0.0328). So the per-token check
`pp_tok_linf_1.5x` is 1/2 in both cases, and `pp_tok_l2_1.5x` is 2/2 (the
largest L2 ratio is 1.25x and 1.27x, both at prompt 2, token 12). The
cross-prompt check `agg_linf_1.2x` is FAIL in both cases: the larger Neuron
L-inf of the two prompts is at least 1.2 × the larger CPU BF16 L-inf at
generated tokens 4, 6, 7, 8 and 13 of `[1-2048]` (up to 1.41x) and 4, 6, 8
and 13 of `[4-2048]` (up to 1.35x). `agg_l2_1.2x` is PASS. The static
per-prompt checks `pp_static_0.03` and `pp_static_0.05` are 0/2; the CPU
BF16 reference would fail them too, with a largest L-inf of 0.0991 and
0.0847. `result.passed` does not use these checks, and the test does not
assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.\n'` (the whole output, 4 tokens) |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10]\n    """\n    def is_prime(n: int) -> bool:\n '` |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

Phi-2 is a base model: the second output closes the list and continues as
Python code, and the third continues the function and is cut off by the
32-token limit. The request with all three prompts at
`max_tokens` 16 returned `' Paris.\n'`,
`' 6, 7, 8, 9, 10]\n    """\n    def'` and
`'\n    if n == 0:\n        return 0\n    elif n'`.

### Exceptions

Not tested or not supported:

- TP sizes other than 8 on Neuron (TP 2 runs only in the CPU unit tests, on a
  tiny random checkpoint), LNC 2, Trn3, and vLLM Neuron versions other than
  0.32.0.1.3.0.
- Logit accuracy beyond the first 16 generated tokens of the two short
  prompts (sequences of at most 27 tokens), and batch sizes other than 1 and
  4 in the logit test. The 1,470-token prompt ran only in the long-prompt
  smoke, whose 512-token completion is not checked against a reference.
- Model lengths other than 2,048, the `max_position_embeddings` of the
  checkpoint; no Neuron run goes past 1,982 positions. A `--max-model-len`
  above 2,048 needs `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`.
- Checkpoints other than `microsoft/phi-2`, for example `microsoft/phi-1_5`.
- Quantized checkpoints and the FP8 KV cache (the factory refuses both).
- Prefix caching, and chunked prefill with segmented prefill
  (`NF.segmented_attention` is in `src/model.py`, but no test runs it).
- The fused decode kernel on CPU: in CPU mode the decode attention runs in
  torch (`PhiAttention._forward_decode_torch`), and the kernel runs only on
  device.
- LoRA (not implemented), speculative decoding (the rejection-sampler
  branch is not exercised), data parallelism, multi-node serving,
  asynchronous scheduling and non-greedy sampling.
- The offline `LLM(...)` example and the `curl` request under Usage were not
  run as written. The integration test builds `LLM(...)` with the same
  parallelism, length, prefill and LNC arguments, but from a local snapshot
  of the pinned revision, with its own registration, the logit arguments
  (`max_logprobs=-1`, `logprobs_mode="raw_logits"`), and `max_num_seqs` and
  `num_seqs_buckets` equal to the batch size. The serve smoke sent the three
  prompts above with `temperature` 0.
- Dataset evaluations and performance figures: none are stated.
