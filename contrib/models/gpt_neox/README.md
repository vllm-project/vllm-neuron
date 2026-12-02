# GPT-NeoX (EleutherAI/gpt-neox-20b, Text)

Serve [EleutherAI/gpt-neox-20b](https://huggingface.co/EleutherAI/gpt-neox-20b)
(architecture `GPTNeoXForCausalLM`) with vLLM on AWS Trainium through the
`vllm-neuron` plugin. gpt-neox-20b is a 20B-parameter dense decoder-only base
model: 44 layers, hidden size 6144, multi-head attention with 64 heads (head
size 96), a non-gated GELU MLP of size 24576 and a 50,432-id vocabulary with an
untied LM head. It differs from a Llama-style decoder in these places:

- LayerNorm with a bias in place of RMSNorm (`layer_norm_eps` 1e-5).
- A bias on the fused QKV projection, the output projection and both MLP
  projections.
- Partial RoPE: RoPE (base 10000) rotates only the first quarter of each head
  (`rotary_pct` 0.25, rotary dimension 24).
- A parallel residual: `x + attn(ln1(x)) + mlp(ln2(x))`.
- A non-gated MLP with the tanh approximation of GELU (`hidden_act:
  gelu_fast`): `dense_4h_to_h(gelu(dense_h_to_4h(x)))`.

The checkpoint stores float16 weights; the implementation computes in BF16.
The implementation is in `src/`, and [src/README.md](src/README.md) describes
the architecture, the implementation and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder as a vLLM plugin (Option 3 in
[contrib/README.md](../../README.md)):

```bash
pip install -e contrib/models/gpt_neox
```

The install adds a `vllm.general_plugins` entry point (`gpt_neox_neuron`).
vLLM calls it in every process it starts (the API server, the engine core and
each tensor-parallel worker), so `vllm serve` and `LLM(...)` with
`tensor_parallel_size` 8 find the model with no other setup.
`pip uninstall vllm-neuron-contrib-gpt-neox` removes the registration.

vLLM 0.32.0 maps `GPTNeoXForCausalLM` to its Transformers modeling backend
(`TransformersForCausalLM`). The install replaces that entry with this Neuron
implementation, which differs from the Transformers backend in these ways:

- It accepts a float16 or bfloat16 checkpoint with the parallel residual, the
  attention bias, untied embeddings, default RoPE and a tanh GELU (`gelu_fast`,
  `gelu_new` or `gelu_pytorch_tanh`), and rejects other variants. It rejects
  an FP8 KV cache.
- It rejects `max_num_batched_tokens` below `max_model_len` unless segmented
  prefill is on (see "Exceptions").
- It does not accept `inputs_embeds`, and it does not implement vLLM's LoRA
  interface.

### Serve with the OpenAI-compatible server

```bash
VLLM_ENGINE_READY_TIMEOUT_S=7200 \
vllm serve EleutherAI/gpt-neox-20b \
    --revision c292233c833e336628618a88a648727eb3dff0a7 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --block-size 32 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

The setup runs TP 8 at LNC 1 (`"logical_nc_config": 1`, the default of
vLLM Neuron 0.32.0.1.3.0). It uses 8 of the 128 logical NeuronCores of a
trn2.48xlarge (one Trainium2 chip). Each rank holds 5.30 GiB of BF16 weights
(with the head padding from 96 to 128 dims) in the 12.00 GiB of HBM of its
logical core, as the workers log in the validation run below. The flag keeps
LNC 1 where the environment sets `NEURON_LOGICAL_NC_CONFIG=2`, for example
under the Kubernetes Neuron device plugin: the configured degree takes
precedence over the variable (`vllm_neuron/utils/lnc.py`).
`--max-num-batched-tokens` equals `--max-model-len`, so every prompt prefills
in one step. The prefill bucket (2,048 tokens) and the two
decode batch buckets (1 and 4) are the shapes of the two integration test
cases; each bucket compiles its own graph. `"all_greedy": true` makes
on-device sampling greedy for every request. The engine compiles its graphs
before it reports ready, so the command raises vLLM's start-up limit
(`VLLM_ENGINE_READY_TIMEOUT_S`, 600 seconds by default).

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "EleutherAI/gpt-neox-20b",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

gpt-neox-20b is a base model, not a chat model, so use the completions
endpoint.

### Offline inference with the Python API

With the package installed, `LLM(...)` resolves the architecture by itself:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="EleutherAI/gpt-neox-20b",
    revision="c292233c833e336628618a88a648727eb3dff0a7",
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    block_size=32,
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

Without the install, register the factory from your script before you build
the engine (Option 1 in `contrib/README.md`): copy `src/` into your
application and call
`ModelRegistry.register_model("GPTNeoXForCausalLM", GPTNeoXForCausalLM)` with
the factory from `src/factory.py`. The engine-core and worker processes
inherit that registration only under the default `fork` start method, so do
not set `VLLM_WORKER_MULTIPROC_METHOD=spawn` on that path. The integration
test uses this option.

The Hub repository holds the weights twice, as 46 safetensors files and as
`pytorch_model*.bin` files (about 41 GB each). The model reads only the
safetensors files. To download only what it reads:

```bash
hf download EleutherAI/gpt-neox-20b \
    --revision c292233c833e336628618a88a648727eb3dff0a7 \
    --include "*.json" "*.txt" "*.safetensors" \
    --local-dir ./gpt-neox-20b
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the other
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/EleutherAI/gpt-neox-20b> at revision
  `c292233c833e336628618a88a648727eb3dff0a7`, which the tests pin. The
  checkpoint is licensed Apache 2.0 and stores float16 weights (about 41 GB
  of safetensors files).

Other `GPTNeoXForCausalLM` checkpoints have the same architecture, but none
was run. The implementation rejects a
checkpoint dtype other than float16 or bfloat16, `use_parallel_residual:
false`, an activation other than the tanh GELU, `attention_bias: false`, tied
embeddings, a RoPE type other than the default, a head size that is odd, that
does not divide the hidden size or that is larger than 128, and a TP size that
does not divide the heads, the intermediate size and the vocabulary (the 64
heads of `EleutherAI/gpt-neox-20b` allow TP 1, 2, 4, 8, 16, 32 and 64).

## Testing

Run each command from the repository root. Every contrib folder has a
`test_model.py`, so collect one model folder per pytest invocation (or pass
`--import-mode=importlib`).

The integration test serves the model through vLLM on Neuron and validates its
raw logits against a HuggingFace reference: two short prompts (6 and 11
tokens), 16 generated tokens each, at batch 1 and batch 4, with a 2,048-token
model length (`max_model_len`). The longest validated sequence is 27 tokens;
logit accuracy at longer contexts is untested. It runs TP 8 at LNC 1 on one
trn2.48xlarge. Set `GPT_NEOX_20B_CHECKPOINT` to a local copy of the pinned
revision, or let the test download it (about 41 GB):

```bash
pytest contrib/models/gpt_neox/test/integration/test_model.py \
    -v -s --timeout=10800
```

The test asserts `result.passed`: every prompt passes the two-way check
against `TOL_MAP` (the template's BF16 map, atol 1e-5), or the aggregate
σ-ratio is at most 1.0, or the aggregate Bhattacharyya check passes. Because
`result.passed` can pass on the aggregate alone, the test then asserts the
per-prompt FP32 checks `PER_PROMPT_CHECKS` (`pp_max_linf_1.5x` and
`pp_max_l2_1.5x`) for every prompt: the largest Neuron error against the FP32
reference is below 1.5 × the largest CPU BF16 error against FP32, in L-inf
and in L2.

### Unit tests (CPU mode)

The unit tests run in CPU mode with no Neuron hardware (15 s on the
trn2.48xlarge host of the validation report). They are 34 tests:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/gpt_neox/test/unit/ -v --timeout=1800
```

- `test_loading.py` (22 tests): vLLM's model protocol, the plugin entry point,
  the config parse of the raw and the transformers config, the factory checks
  (including the prefill-step, KV cache dtype and TP-size checks), the prefill
  KV write of a padding slot, the checkpoint key coverage, the TP 8
  weight-loader shapes on the first and the last rank, the pinned revision of
  this README, and the token counts of the two prompts of the integration
  test.
- `test_components.py` (10 tests): the partial-RoPE QKV layout against HF at
  TP 1 and TP 2, one decoder layer (prefill and 8 decode steps) against HF,
  the FP32 decode reduction, and the arguments that the decode attention and
  the MLP give the plugin's fused kernels.
- `test_tiny_e2e.py` (2 tests): a random-weight tiny GPT-NeoX (head size 96,
  rotary fraction 0.25, 4 KV heads per rank) served through `LLM(...)` at
  TP 2, through the NKI kernels in the simulator and through the torch
  fallback, compared with HF `GPTNeoXForCausalLM`.

The unit tests never download the weights. They fetch the config and tokenizer
files of the pinned revision and read the checkpoint's safetensors headers;
set `GPT_NEOX_20B_CHECKPOINT` to run them offline.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_gpt_neox_src`,
so the folder keeps working when it is copied into an application.
`test/conftest.py` puts `test/` on `sys.path` (for `_local_src` and
`gpt_neox_test_utils`), registers the `integration` marker, and shuts down the
plugin's worker pool at the end of the session.

### Optional: module tests

This folder has no `test/module/` tests. `test_components.py` compares the
QKV layout and a decoder layer with HF on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run on one `trn2.48xlarge`, at
TP 8 and LNC 1, of the tests in this folder as they ship: the unit tests, the
integration test (with its `result.passed` and `PER_PROMPT_CHECKS`
assertions), then the serve command under Usage with the requests described
below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint: [EleutherAI/gpt-neox-20b](https://huggingface.co/EleutherAI/gpt-neox-20b)
at revision `c292233c833e336628618a88a648727eb3dff0a7`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`GPT_NEOX_20B_CHECKPOINT`; the server loaded the same revision by its Hub id
with `--revision`.

The integration test and the server ran with `VLLM_NEURON_BACKEND=neuron_native`,
`NEURON_LOGICAL_NC_CONFIG=1`, `VLLM_ENGINE_READY_TIMEOUT_S=7200` and
`NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400` in the environment, in addition to
`"logical_nc_config": 1`. In each integration case and in the server, every
HBM line that the workers logged reads
`Neuron HBM: 5.31 GiB used, 6.69 GiB free (trn2, LNC 1)`, with 5.30 GiB of
model weights in the 12.00 GiB of HBM of its logical core, and the engine
logged a KV cache of 19,712 tokens. TP 8 uses 8 of the 128 logical
NeuronCores of the instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU (the backend defaults to `neuron_native`), no Neuron device | 34 passed, 0 failed, 0 skipped (14.80 s): 22 in `test_loading.py`, 10 in `test_components.py`, 2 in `test_tiny_e2e.py` |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, single-step prefill (`max_num_batched_tokens` 2,048), 2 prompts (6 and 11 tokens) × 16 greedy tokens, on-device greedy sampling | PASSED (160.720 s). `result.passed` on the aggregate σ-ratio 0.7227 ≤ 1.0; two-way validation 1/2 prompts: prompt 1 is over K5 (0.0457 > 0.03) and All (0.0906 > 0.09) at generated token 3 (below). The asserted `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, 64 validated tokens per prompt) | PASSED (146.122 s). `result.passed` on the aggregate σ-ratio 0.7227 ≤ 1.0; two-way validation 1/2 prompts: the same prompt over K5 and All at generated token 3, in each of the 4 rows. The asserted `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/gpt_neox` (the plugin entry point registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,465-token prompt (a synthetic ledger of 54 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,465 prompt tokens, 512 completion tokens (1,977 of the 2,048 positions), `finish_reason` `length`, 11.9 s |

The integration test took 307.76 s for both cases, including the HuggingFace
reference (computed once, in 46.17 s, then read from the cache) and the graph
compilation of each case.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its output are
`'\n\nRecord 1: On day 126, the depot in Quito weighed 955 units'`. The greedy
completion repeats the records of the prompt: its first 400 and last 200
characters, the parts that the run keeps, are records 1 to 5 and 18 to 20 of
the prompt word for word, and its 512 tokens end at the start of record 20.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | FAILED | 0.0457 (> 0.03) at token 3 | 0.0457 at token 3 | 0.0592 at token 3 | 0.0906 (> 0.09) at token 3 | 0.0000 (no divergence) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0164 at token 7 | 0.0228 at token 7 | 0.0304 at token 12 | 0.0311 at token 15 | 0.5000 at token 3 (within 1 ULP) |
| `[4-2048]` | 1/2 | FAILED | 0.0457 (> 0.03) at token 3 | 0.0457 at token 3 | 0.0592 at token 3 | 0.0906 (> 0.09) at token 3 | 0.0000 (no divergence) |
| `[4-2048]` | 2/2 | PASSED | 0.0164 at token 7 | 0.0228 at token 7 | 0.0304 at token 12 | 0.0311 at token 15 | 0.5000 at token 3 (within 1 ULP) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). The argmax divergence is the gap between the Neuron logits of the two
competing tokens, against 1 BF16 ULP at their magnitude. In `[4-2048]` every
token result is the same in all 4 batch rows. Before it compares, the
validator removes a constant shift from the logits; the largest shift was
1.200798 (prompt 1) and 0.779977 (prompt 2), in both cases.

Neuron's argmax differs from the CPU BF16 reference's at generated tokens 3
and 15 of prompt 2, in both cases, and the validator then continues along the
reference tokens. The gaps between the Neuron logits of the two competing
tokens are 0.5000 and 0.0000, both within 1 ULP. Prompt 1 has no divergence.

Prompt 1 is over K5 and All only at generated token 3. At that token the CPU
BF16 reference is far from the FP32 reference: its L-inf error against FP32
is 0.1058 and its L2 error 0.0636, where Neuron's are 0.0382 and 0.0250
(0.36x and 0.39x), and the Bhattacharyya coefficient of the two error
distributions is 0.1522.

Both cases passed `result.passed` on the aggregate σ-ratio (0.7227 ≤ 1.0 in
both), not on the per-prompt two-way check (1/2 prompts) and not on `agg_bc`
(FAIL in both). The per-prompt FP32 checks `pp_max_linf_1.5x` and
`pp_max_l2_1.5x`, which the test asserts after `result.passed`, are 2/2 in
both cases, so those assertions held as well.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.1058 (token 3) | 0.0457 (token 13) | 0.43x | 0.0636 (token 3) | 0.0300 (token 13) | 0.47x |
| `[1-2048]` | 2/2 | 0.0355 (token 10) | 0.0310 (token 10) | 0.87x | 0.0196 (token 10) | 0.0155 (token 7) | 0.79x |
| `[4-2048]` | 1/2 | 0.1058 (token 3) | 0.0457 (token 13) | 0.43x | 0.0636 (token 3) | 0.0300 (token 13) | 0.47x |
| `[4-2048]` | 2/2 | 0.0355 (token 10) | 0.0310 (token 10) | 0.87x | 0.0196 (token 10) | 0.0155 (token 7) | 0.79x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 0.87x.

Token by token, the largest Neuron / CPU BF16 ratio is 1.45x for L-inf
(prompt 1, token 10) and 3.12x for L2 (prompt 2, token 7, where the
Bhattacharyya coefficient is 0.4358), the same in both cases. The per-prompt
and aggregate checks that the log prints for information, and that the test
does not assert, are `pp_max_linf_2.0x` and `pp_max_l2_2.0x` 2/2,
`pp_tok_linf_1.5x` and `pp_tok_linf_2.0x` 2/2, `pp_tok_l2_1.5x` and
`pp_tok_l2_2.0x` 0/2, `pp_static_0.03` 0/2, `pp_static_0.05` 2/2,
`agg_linf_1.5x` PASS, and `agg_linf_1.2x`, `agg_l2_1.2x` and `agg_l2_1.5x`
FAIL, in both cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.\n\nThe capital of France is Paris.\n\nThe capital of Fra'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

gpt-neox-20b is a base model: the greedy completion of the first prompt
repeats the sentence `The capital of France is Paris.`

### Exceptions

Not tested or not supported:

- **Other tensor-parallel sizes.** TP 8 is the only device setup. TP 2 runs
  in the CPU tests only; the other TP sizes are untested. At TP 4 and below,
  a rank holds more than 4,096 MLP intermediate columns, which the prefill MLP
  kernel does not accept with a bias, so the prefill MLP would run on the
  plugin's PyTorch fallback.
- **LNC 2, Trn3, and other plugin versions** are untested.
- **An environment that presets `NEURON_LOGICAL_NC_CONFIG=2`.** The run set
  `NEURON_LOGICAL_NC_CONFIG=1` as well as `"logical_nc_config": 1`, so it did
  not exercise that case.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 6 and 11 tokens with 16 generated tokens (27 positions at most)
  under a 2,048-token `max_model_len`. Logit accuracy for longer sequences, up
  to the 2,048 positions, is untested. The long-prompt serve smoke reaches
  1,977 positions, but it checks only the prompt length, the completion
  length and the finish reason, not the output.
- **Context beyond 2,048 tokens.** `max_position_embeddings` is 2,048. A
  larger `--max-model-len` needs `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`, and it is
  untested.
- **Batch sizes other than 1 and 4** in the logit test.
- **Checkpoints other than `EleutherAI/gpt-neox-20b`.**
- **Chunked and segmented prefill.** Every test sets `max_num_batched_tokens`
  to `max_model_len`, so each prompt prefills in one step. The segmented
  prefill path is in the code but untested. Without segmented prefill, the
  factory rejects `max_num_batched_tokens` below `max_model_len`.
- **Prefix caching** is untested; every test turns it off.
- **Quantization.** BF16 compute from the float16 checkpoint only. The
  factory rejects an FP8 KV cache.
- **Sampling.** The tests use greedy on-device sampling (`"all_greedy":
  true`); non-greedy on-device sampling is untested.
- **LoRA and speculative decoding** are untested (the rejection-sampler
  branch is not exercised).
- **The logits at the argmax divergences.** The log does not record the
  logits of the two competing tokens at the prompt-2 divergences (generated
  tokens 3 and 15), so this report gives no FP32, CPU BF16 and Neuron logits
  for them. It gives the gap between the Neuron logits, which is within
  1 BF16 ULP at both tokens, and the errors against FP32 above.
- **The serve outputs** and the 512-token completion of the long-prompt smoke
  are not checked against a reference.
- **The offline `LLM(...)` example under Usage** was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill, block-size and LNC arguments, but from a local copy of the pinned
  revision, with its own registration, `skip_tokenizer_init=True`, the logit
  arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`) and one decode
  batch bucket per case.
- **Dataset evaluations and performance figures:** none are stated.
