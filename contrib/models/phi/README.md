# Phi (Text)

Serve [Phi-2](https://huggingface.co/microsoft/phi-2) with vLLM on AWS
Trainium through the `vllm-neuron` plugin, in BF16 with tensor parallelism.
Phi-2 is a 2.7B-parameter dense decoder-only base model (32 layers, hidden
size 2560, 32 query and 32 KV heads of size 80, an MLP of size 10240, a
51200-entry vocabulary and an untied LM head). Unlike a Llama-style decoder,
it has one LayerNorm with a bias per layer and a parallel residual
(`h = x + attn(ln(x)) + mlp(ln(x))`), partial RoPE on the first 32 of the 80
channels of each head, a non-gated GELU MLP, and a bias on every projection.
The implementation is in `src/`, and `src/README.md` describes the
architecture, the partial-RoPE layout and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/phi
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `PhiForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM ships its own `PhiForCausalLM`;
while this package is installed, the entry point replaces that registry entry
with the Neuron class. `pip uninstall vllm-neuron-contrib-phi` removes the
registration.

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
(2,048 tokens) and the decode batch buckets (1 and 4) are the shapes of the
two integration test cases; each bucket compiles its own graph.

Phi-2 is a base model, not a chat model, so use the completions endpoint:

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
This reaches the engine core and the workers only when they are forked, not
under `VLLM_WORKER_MULTIPROC_METHOD=spawn`.

Configuration notes:

- **Dtype.** The checkpoint stores float16 weights. The implementation
  computes in BF16 and the loader casts each weight (a dtype cast, not a
  quantization). Pass `--dtype bfloat16`.
- **Context length.** `max_position_embeddings` is 2,048. A
  `--max-model-len` above that needs `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` and is
  untested.
- **Prefill steps.** Without segmented prefill, a prefill step attends only to
  its own tokens, so the factory refuses a `--max-num-batched-tokens` below
  `--max-model-len` unless segmented prefill is on. The commands above
  prefill every prompt in one step.
- **Tensor parallelism.** The tensor-parallel size must divide 32 (the head
  count) and 10,240 (the MLP size). Prefill is sequence-parallel, so a prefill
  bucket must be a multiple of the tensor-parallel size and larger than it.
- **LNC.** The commands set `"logical_nc_config": 1`, the default of vLLM
  Neuron 0.32.0.1.3.0, explicitly. TP 8 then uses 8 of the 128 logical
  NeuronCores of a `trn2.48xlarge`, each with 12 GiB of HBM. On Kubernetes,
  read "LNC on Kubernetes" in `docs/guides/features-guide.md` first.
- **Startup time.** The first start compiles the Neuron graphs. vLLM waits
  `VLLM_ENGINE_READY_TIMEOUT_S` seconds (600 by default) for the engine core,
  and one graph compile may take `NEURON_LIBTORCH_COMPILATION_TIMEOUT`
  seconds (600 by default). The test command below sets 7200 and 2400.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1`. See the
top-level `README.md` for the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 8, LNC 1) | Not tested |

## Example Checkpoints

- <https://huggingface.co/microsoft/phi-2> at revision
  `810d367871c1d460086d9f82db8696f2e0a0fcd0`, which the tests pin (MIT
  license).

Other `PhiForCausalLM` checkpoints, for example `microsoft/phi-1_5`, are
untested. The factory refuses a quantized checkpoint, `qk_layernorm`, tied
embeddings, a `hidden_act` other than `gelu_new` or `gelu_pytorch_tanh`, a KV
head count that differs from the query head count, a RoPE type other than
`default`, a rotary dimension that is not a positive even number up to the
head size, an FP8 KV cache, and a prompt that can take more than one prefill
step without segmented prefill.

## Testing

The tests load `src/` by file location through `test/_local_src.py`, under
the module name `contrib_phi_src`, so they need neither the repository root on
`sys.path` nor the `pip install`. `test/phi_test_utils.py` holds the shared
constants, the checkpoint helpers and the tiny random-weight checkpoints;
`test/conftest.py` puts `test/` on `sys.path` and provides the
`dist_cleanup` and worker-pool cleanup fixtures. Every contrib folder has a
`test_model.py`, so run one model's tests per pytest invocation, or pass
`--import-mode=importlib`.

### Integration test

`test/integration/test_model.py` serves the model through the offline
`LLM(...)` API at TP 8 and LNC 1 in two cases, `test_model_accuracy[1-2048]`
and `[4-2048]` (batch 1 and 4, model length 2,048). Each case validates the
raw logits of two prompts, 16 generated tokens each, against a HuggingFace
reference (Neuron, CPU BF16 and CPU FP32) with the template tolerance map. It
asserts `result.passed` and the per-prompt checks `pp_max_linf_1.5x` and
`pp_max_l2_1.5x`: for each prompt, the largest Neuron error against FP32 must
be below 1.5 times that of the CPU BF16 reference. The model scores 51,200 ids
and the tokenizer has 50,295 tokens, so the test requests the logits of all
51,200 ids itself. It needs 8 NeuronCores.

The test reads the checkpoint (about 5.6 GB) from `PHI_CHECKPOINT_PATH`, or
downloads the pinned revision without it:

```bash
hf download microsoft/phi-2 \
    --revision 810d367871c1d460086d9f82db8696f2e0a0fcd0 \
    --local-dir /data/phi-2
export PHI_CHECKPOINT_PATH=/data/phi-2

NEURON_LOGICAL_NC_CONFIG=1 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
pytest contrib/models/phi/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no checkpoint download.
`test_config.py` (18 tests) covers the registration contract, the plugin
entry point, the config parse, the factory checks and the checkpoint mapping.
`test_components.py` (22 tests) covers the head-channel permutation and
partial RoPE against HF, the weight and bias loaders, a padding slot in the KV
cache write, LayerNorm, the MLP at TP 2, the bias and residual add order of
the decoder layer in BF16, and the inputs of the decode kernel call.
`test_tiny_e2e.py` (1 test) runs the full vLLM offline pipeline at TP 2 on a
random-weight float16 checkpoint with head_dim 80 and rotary_dim 32, and
checks the raw logits of every vocabulary id against the FP32 HF model.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/phi/test/unit/ -v --timeout=1800
```

### Optional: module tests

This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982. Checkpoint:
`microsoft/phi-2` at revision `810d367871c1d460086d9f82db8696f2e0a0fcd0`; the
integration test read a local snapshot of it through `PHI_CHECKPOINT_PATH`,
and the server ran the command under Usage. Both ran with
`NEURON_LOGICAL_NC_CONFIG=1`, `VLLM_ENGINE_READY_TIMEOUT_S=7200` and
`NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`, and without
`VLLM_NEURON_BACKEND` (the default `neuron_native` route). Each worker logged
`Neuron HBM: 0.65 GiB used, 11.35 GiB free (trn2, LNC 1)`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, on the host CPU of the instance | 41 passed, 0 failed, 0 skipped (25.59 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, batch 1, model length 2,048, 2 prompts of 6 and 11 tokens × 16 greedy tokens | PASSED (196.905 s), on `agg_bc`; `pp_max_linf_1.5x` 2/2, `pp_max_l2_1.5x` 2/2 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (272.165 s), on `agg_bc`; `pp_max_linf_1.5x` 2/2, `pp_max_l2_1.5x` 2/2 |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/phi` | Passed, 3 of 3 prompts (4, 32 and 32 completion tokens) |
| `vllm serve` long-prompt smoke | The same server, a 1,470-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: one prefill step, 512 completion tokens (1,982 of the 2,048 positions), `finish_reason` `length`, 3.2 s |

Graph compilation took 126.28 s and 121.33 s for the two integration cases
and 130.69 s for the server.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | FAILED (tokens 1, 6, 7 and 8) | 0.0295 at token 11 | 0.0553 at token 1, over | 0.0561 at token 5 | 0.1198 at token 8, over | 0.0000 (one divergence, at token 8) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | FAILED (tokens 11 and 12) | 0.0311 at token 12, over | 0.0548 at token 11, over | 0.0704 at token 11 | 0.0847 at token 9 | 0.1250 (one divergence, at token 3) |
| `[4-2048]` | 1/2, `The color of the sky is` | FAILED (tokens 6, 7 and 8 of each row) | 0.0298 at token 11 | 0.0386 at token 6 | 0.0542 at token 5 | 0.1163 at token 8, over | 0.0000 (one divergence in each row, at token 8) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | FAILED (tokens 9 and 11 of each row) | 0.0304 at token 9, over | 0.0564 at token 11, over | 0.0616 at token 11 | 0.0821 at token 11 | 0.0000 (one divergence in each row, at token 3) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first), and the bracketed tokens fail the per-prompt two-way check. The four
rows of a `[4-2048]` prompt give the same maxima. At each divergence the
Neuron greedy token is not the CPU BF16 argmax, and the gap between the two
in Neuron's logits is within 1 BF16 ULP (0.0000 is a tie); the validator then
continues along the FP32 tokens.

Both cases pass `result.passed` on `agg_bc` alone: the cross-prompt
Bhattacharyya coefficient is at least 0.99 at every generated token (lowest
0.9958 and 0.9948, both at token 8), while the two-way check is 0/2 prompts
and the aggregate σ-ratio is 1.0389 and 1.0393, above 1.0. The asserted
per-prompt checks use the error against FP32 (max over the 16 generated
tokens; the log prints batch row 0 only):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0991 | 0.1130 | 1.14x | 0.1302 | 0.1381 | 1.06x |
| `[1-2048]` | 2/2 | 0.0847 | 0.0905 | 1.07x | 0.1594 | 0.1858 | 1.17x |
| `[4-2048]` | 1/2 | 0.0991 | 0.1162 | 1.17x | 0.1302 | 0.1371 | 1.05x |
| `[4-2048]` | 2/2 | 0.0847 | 0.0905 | 1.07x | 0.1594 | 0.1858 | 1.17x |

Informational checks that the test does not assert, both cases:
`pp_tok_linf_1.5x` 1/2 (the largest per-token L-inf ratio is 1.85x and 1.71x,
at prompt 1, token 5, where the CPU BF16 L-inf is 0.0328), `pp_tok_l2_1.5x`
2/2, `agg_linf_1.2x` FAIL, `agg_l2_1.2x` PASS, `pp_static_0.03` and
`pp_static_0.05` 0/2 (the CPU BF16 reference would fail them too).

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. One request
with all three prompts at `max_tokens` 16 returned a prefix of each output.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.\n'` (the whole output, 4 tokens) |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10]\n    """\n    def is_prime(n: int) -> bool:\n '` |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

The long-prompt completion starts with
`' The ledger contains records from five depots located in dif'`; the
long-prompt smoke checks the lengths and the finish reason only.

### Exceptions

- **Untested configurations.** TP sizes other than 8 on device (TP 2 runs
  only in the CPU unit tests, on a tiny random checkpoint), LNC 2, Trn3,
  model lengths other than 2,048, checkpoints other than `microsoft/phi-2`,
  and vLLM Neuron versions other than 0.32.0.1.3.0.
- **Logit coverage.** Logits are checked for the first 16 generated tokens
  of two short prompts (at most 27 tokens per sequence) at batch 1 and 4
  only. The 1,470-token prompt ran only in the long-prompt smoke, without a
  reference comparison, and no Neuron run goes past 1,982 positions.
- **Not run:** prefix caching, chunked prefill with segmented prefill
  (`NF.segmented_attention`), speculative decoding, data parallelism,
  multi-node serving, asynchronous scheduling and non-greedy sampling. LoRA
  is not implemented.
- **Fused decode kernel on device only.** In CPU mode, decode attention runs
  in torch (`PhiAttention._forward_decode_torch`).
- **Usage examples.** The offline `LLM(...)` example and the `curl` request
  were not run as written. The integration test builds `LLM(...)` with the
  same parallelism, length, prefill and LNC arguments, plus its own
  registration, the logit arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`), and `max_num_seqs` and `num_seqs_buckets`
  equal to the batch size.
- **No dataset evaluation and no performance figures.**
