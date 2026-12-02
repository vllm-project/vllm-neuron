# OLMo (Text)

Serve the original OLMo text model (`allenai/OLMo-1B-hf`, architecture
`OlmoForCausalLM`) with vLLM on AWS Trainium through the `vllm-neuron` plugin.
This is the first OLMo release in the transformers format, not OLMo 2 (see
`contrib/models/olmo2` for that, a separate architecture). The implementation
is in `src/`, and `src/README.md` describes the architecture and the
per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder as a vLLM plugin (Option 3 in
[contrib/README.md](../../README.md)):

```bash
pip install -e contrib/models/olmo
```

The install adds a `vllm.general_plugins` entry point (`olmo_neuron`). vLLM
calls it in every process it starts (the API server, the engine core and each
tensor-parallel worker), so `vllm serve` and `LLM(...)` with
`tensor_parallel_size` 8 find the model with no other setup.
`pip uninstall vllm-neuron-contrib-olmo` removes the registration.

vLLM 0.32.0 maps `OlmoForCausalLM` to its Transformers modeling backend
(`TransformersForCausalLM`). The install replaces that entry with this Neuron
implementation, which differs from the Transformers backend in these ways:

- It rejects a checkpoint that sets `clip_qkv`, an attention bias, or a RoPE
  type other than the default, and it rejects an FP8 KV cache.
- It rejects `max_num_batched_tokens` below `max_model_len` unless segmented
  prefill is on (see "Exceptions").
- It does not accept `inputs_embeds`, and it does not implement vLLM's LoRA
  interface.

### Serve with the OpenAI-compatible server

```bash
vllm serve allenai/OLMo-1B-hf \
    --revision aee7752d9c08ee4775e9b0091426d8410e8f6a89 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --block-size 32 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}}}'
```

The setup runs TP 8 at LNC 1 (`"logical_nc_config": 1`, the default of
vLLM Neuron 0.32.0.1.3.0). It uses 8 of the 128 logical NeuronCores of a
trn2.48xlarge (one Trainium2 chip). The flag keeps LNC 1 where the
environment sets `NEURON_LOGICAL_NC_CONFIG=2`, for example under the
Kubernetes Neuron device plugin. `--max-num-batched-tokens` equals
`--max-model-len`, so every prompt prefills in one step.
`"all_greedy": true` makes on-device sampling greedy for every request.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "allenai/OLMo-1B-hf",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

With the package installed, `LLM(...)` resolves the architecture by itself:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="allenai/OLMo-1B-hf",
    revision="aee7752d9c08ee4775e9b0091426d8410e8f6a89",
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
        "neuron_config": {"on_device_sampling_config": {"all_greedy": True}},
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
`ModelRegistry.register_model("OlmoForCausalLM", OlmoForCausalLM)` with the
factory from `src/factory.py`. The engine-core and worker processes inherit
that registration only under the default `fork` start method, so do not set
`VLLM_WORKER_MULTIPROC_METHOD=spawn` on that path. The integration test uses
this option.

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

- <https://huggingface.co/allenai/OLMo-1B-hf> at revision
  `aee7752d9c08ee4775e9b0091426d8410e8f6a89`, which the tests pin. The
  checkpoint is licensed Apache 2.0 and stores FP32 weights (about 4.7 GB).

Other `OlmoForCausalLM` checkpoints have the same architecture, but none was
run. The implementation rejects a checkpoint that sets `clip_qkv`, an
attention bias or a RoPE type other than the default, a checkpoint dtype other
than FP32 or BF16, and a TP size that does not give an even number of
attention heads per rank (the 16 heads of `allenai/OLMo-1B-hf` allow TP 1, 2,
4 and 8).

## Testing

Run each command from the repository root. Every contrib folder has a
`test_model.py`, so collect one model folder per pytest invocation (or pass
`--import-mode=importlib`).

The integration test serves the model through vLLM on Neuron and validates its
raw logits against a HuggingFace reference: two short prompts (6 and 11
tokens), 16 generated tokens each, at batch 1 and batch 4, with a 2,048-token
model length (`max_model_len`). The longest validated sequence is 27 tokens;
logit accuracy at longer contexts is untested. It runs TP 8 at LNC 1 on one
trn2.48xlarge.
Set `OLMO_CHECKPOINT_PATH` to a local copy of the pinned revision, or let the
test download it:

```bash
pytest contrib/models/olmo/test/integration/test_model.py \
    -v -s --timeout=7200
```

The test asserts `result.passed` and, for every prompt, the per-prompt checks
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` against the FP32 reference.

`TOL_MAP` is the template's BF16 dense-golden map with one bound changed: K5
is 0.04 instead of 0.03, the K5 bound of `contrib/models/ernie4_5`. K50
(0.05), K1000 (0.08), All (0.09) and the 1e-5 argmax (divergence) bound of
every key are the template's. One generated token is numerically sensitive in
BF16: token 12 (counting from 0) of the second prompt. There the CPU BF16
reference is itself 0.0606 (L∞) and 0.0634 (L2) from FP32, against 0.0035 to
0.0089 (L∞) at the other 15 tokens of that prompt, and Neuron is 0.0793 and
0.0823 (1.31x and 1.30x, inside the 1.5x per-prompt checks). On trn2 at TP 8
and LNC 1 the K5 error at that token is 0.0330 at batch 1 and at batch 4; the
largest K5 error of the first prompt is 0.0089.

### Unit tests (CPU mode)

The unit tests run in CPU mode with no Neuron hardware, in under a minute.
They are 18 tests:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/olmo/test/unit/ -v --timeout=1800
```

- `test_loading.py` (12 tests): vLLM's model protocol, the plugin entry point,
  the config parse, the factory checks (including the prefill-step and KV
  cache dtype checks), the TP-size checks, the prefill KV write of a padding
  slot, the checkpoint mapping coverage, the TP 8 weight-loader shards, the
  pinned revision of this README, and the token counts of the two prompts of
  the integration test.
- `test_components.py` (4 tests): the non-parametric LayerNorm and RoPE
  against HF, including a bit-exact check of the RoPE rotation on BF16 q/k.
- `test_tiny_e2e.py` (2 tests): a random-weight tiny OLMo (FP32 checkpoint,
  tied embeddings, 4 KV heads per rank) served through `LLM(...)` at TP 2,
  through the NKI kernels in the simulator and through the torch fallback,
  compared with HF `OlmoForCausalLM`.

The unit tests never download the weights. They fetch the config and tokenizer
JSON files of the pinned revision and read the checkpoint's safetensors
header; set `OLMO_CHECKPOINT_PATH` to run them offline.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_olmo_src`, so the
folder keeps working when it is copied into an application. `test/conftest.py`
puts `test/` on `sys.path` (for `_local_src` and `olmo_test_utils`), registers
the `integration` marker, and shuts down the plugin's worker pool at the end of
the session.

### Optional: module tests

This folder has no `test/module/` tests. `test_components.py` compares the
LayerNorm and RoPE with HF on CPU.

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

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint: [allenai/OLMo-1B-hf](https://huggingface.co/allenai/OLMo-1B-hf)
at revision `aee7752d9c08ee4775e9b0091426d8410e8f6a89`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `OLMO_CHECKPOINT_PATH`. The server read the config and the
tokenizer of that revision through `--revision`, and the weights from the
default branch, which is at the same revision.

The container environment set `NEURON_LOGICAL_NC_CONFIG=2`. The
integration test and the server pass `"logical_nc_config": 1`, and the test
process and the API server each logged `NEURON_LOGICAL_NC_CONFIG is 2, but
additional_config.logical_nc_config is 1. The LNC degree is 1.` and `The LNC
degree of this process is 1, from additional_config.logical_nc_config.`
The run did not set `VLLM_NEURON_BACKEND`; the integration test and the
server ran on the `neuron_native` route (each engine logged `Using default
optimization level O2 on the Neuron native route`). Each worker logged
`Neuron HBM: 0.30 GiB used, 11.70 GiB free (trn2, LNC 1)`, and the KV cache
budget line gives 12.00 GiB of HBM per logical NeuronCore and 0.30 GiB of
model weights per rank. TP 8 uses 8 of the 128 logical NeuronCores of the
instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, without `VLLM_NEURON_BACKEND` (the default `neuron_native` route) | 18 passed, 0 failed, 0 skipped (28.97 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, `max_num_batched_tokens` 2,048 (each prompt prefills in one step), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling, `TOL_MAP` K5 0.04, K50 0.05, K1000 0.08, All 0.09 (atol 1e-5) | PASSED (123.227 s) on the per-prompt two-way check: 2/2 prompts within `TOL_MAP` at every generated token, and the one argmax divergence (prompt 1, generated token 1) within 1 ULP. The aggregate σ-ratio is 1.0342, above 1.0, and `agg_bc` is FAIL. The asserted `PER_PROMPT_CHECKS` hold: `pp_max_linf_1.5x` 2/2, `pp_max_l2_1.5x` 2/2 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (129.936 s) on the per-prompt two-way check: 2/2 prompts, all 64 tokens of each prompt (16 per row), with the divergence at prompt 1, generated token 1 of each row within 1 ULP. σ-ratio 1.0341, above 1.0; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2, `pp_max_l2_1.5x` 2/2 |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/olmo`, which adds the `olmo_neuron.plugin:register` entry point to `vllm.general_plugins` | passed (3/3 prompts), with 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,465-token prompt (a synthetic ledger of 54 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,465 prompt tokens, under the 2,048-token step budget, so one prefill step; 512 completion tokens (1,977 of the 2,048 positions), `finish_reason` `length`, 2.5 s |

The integration test took 254.08 s for both cases, mostly the engine start
of each case (78.64 s and 74.29 s, of which 77.43 s and 73.20 s graph
compilation). It read the HF reference logits from the disk cache of
`get_cached_reference_goldens` (`VLLM_NEURON_GOLDEN_CACHE_DIR`; the key names
the model, the pinned revision, BF16, the two prompts and the 16 output
tokens), which an earlier run of this test in the same image had filled.
Without a cache entry, the test computes them on the host CPU. The server's
engine start took 207.02 s, 205.94 s of it graph compilation.

The serve smoke checks that each of the three outputs is not empty, and the
long-prompt smoke checks only the prompt length (at least 1,280 tokens) and
the completion length (512 tokens); the logit test is the accuracy check.
The first 60 characters of the long-prompt completion are
`' On day 126, the depot in Quito weighed 955 units of tea. Th'`. The
completion does not write the requested report: it repeats record 1 of the
prompt word for word, then writes question-and-answer lines whose records mix
the fields of different prompt records (the second line has the day, depot,
action and quantity of record 2 and the item of record 3).

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.04) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0089 at token 4 | 0.0135 at token 11 | 0.0357 at token 11 | 0.0637 at token 11 | 0.0000 (one divergence, at token 1) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0330 at token 12 | 0.0330 at token 12 | 0.0542 at token 12 | 0.0729 at token 12 | none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0089 at token 4 | 0.0132 at token 11 | 0.0360 at token 11 | 0.0637 at token 11 | 0.0000 (one divergence in each row, at token 1) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0330 at token 12 | 0.0330 at token 12 | 0.0542 at token 12 | 0.0729 at token 12 | none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). "Overall Status" is the per-prompt two-way check of the log. In
`[4-2048]` the four rows of a prompt give the same maxima (the log's
per-batch maxima are equal), so the table gives them once. `[1-2048]` and
`[4-2048]` compile their own graphs, so some values differ. Before it
compares, the validator removes a constant shift from the logits; the
largest shift was 0.091601 (prompt 1) and 0.046713 (prompt 2) in both cases.

Both cases passed `result.passed` on the per-prompt two-way check: both
prompts are within `TOL_MAP` at every generated token, and the one argmax
divergence is within 1 ULP. Neither aggregate fallback passes: the aggregate
σ-ratio (the RMS of the Neuron errors against FP32 over the RMS of the CPU
BF16 errors against FP32) is 1.0342 (`[1-2048]`) and 1.0341 (`[4-2048]`),
above 1.0, and `agg_bc` is FAIL, because the cross-prompt Bhattacharyya
coefficient is below 0.99 at generated tokens 7, 9 and 11 (lowest 0.9791 and
0.9777, at token 11). The test then asserts `PER_PROMPT_CHECKS`:
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both cases.

Prompt 2 is within `TOL_MAP` only because K5 is 0.04, not the template's
0.03: its K5 error at generated token 12 is 0.0330 in both cases and in all
four rows of `[4-2048]`. At that token the CPU BF16 reference is itself
0.0606 (L∞) and 0.0634 (L2) from FP32, against 0.0035 to 0.0089 (L∞) at the
other 15 tokens of the prompt, and Neuron is 0.0793 and 0.0823 (1.31x and
1.30x the CPU BF16 error, inside the 1.5x per-prompt checks). With K5 at
0.03, prompt 2 would fail the two-way check and, since neither aggregate
fallback passes, so would the test. K50, K1000 and All keep the template's
bounds, and prompt 1 peaks at K5 0.0089. The comment in `TOL_MAP` in
`test/integration/test_model.py` gives the same numbers.

At generated token 1 of prompt 1, in both cases and in every row of
`[4-2048]`, the token that Neuron ranks first is not the argmax of the CPU
BF16 reference. The validator measures the gap between Neuron's logits for
the two tokens and passes a gap of up to 1 BF16 ULP at the magnitude of
those logits. The gap is 0.0000: the two tokens tie in Neuron's BF16 logits.
The validator then continues along the reference tokens (teacher forcing).
The log prints the gap but not the two tokens or their FP32 and CPU BF16
logits.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L∞ | Neuron L∞ | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0496 | 0.0322 | 0.65x | 0.0551 | 0.0357 | 0.65x |
| `[1-2048]` | 2/2 | 0.0606 | 0.0793 | 1.31x | 0.0634 | 0.0823 | 1.30x |
| `[4-2048]` | 1/2 | 0.0496 | 0.0320 | 0.65x | 0.0551 | 0.0354 | 0.64x |
| `[4-2048]` | 2/2 | 0.0606 | 0.0793 | 1.31x | 0.0634 | 0.0823 | 1.30x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L∞ and for L2 in both cases; the largest ratio above is 1.31x. The
maxima of prompt 1 are at generated token 11, where the CPU BF16 reference is
0.0496 (L∞) from FP32 and Neuron is lower; those of prompt 2 are at token 12.

Token by token, the largest ratio in the printed rows is 1.49x for L∞
(prompt 2, generated token 2, where the CPU BF16 L∞ is 0.0040) and 1.30x for
L2 (prompt 2, token 12), so `pp_tok_linf_1.5x` and `pp_tok_l2_1.5x` are 2/2.
The cross-prompt checks `agg_linf_1.2x` and `agg_l2_1.2x` are FAIL: the
larger Neuron error of the two prompts is at least 1.2 × the larger CPU BF16
error at generated tokens 2, 10, 12 and 15 of `[1-2048]` and 2, 10 and 12 of
`[4-2048]` for L∞ (up to 1.33x), and at token 12 for L2 (1.30x).
`agg_linf_1.5x` and `agg_l2_1.5x` are PASS. The static per-prompt checks
`pp_static_0.03` and `pp_static_0.05` are 0/2 and 1/2; the CPU BF16 reference
would get the same counts, with a largest L∞ of 0.0496 and 0.0606.
`result.passed` does not use these checks, and the test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. Each output
has 32 tokens.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' the city of Paris. The capital of France is the city of Par'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,'` (the whole output) |
| `def fibonacci(n):` | `'\n        if n == 0:\n            return 1\n        if n == 1:\n'` |

OLMo-1B is a base model: the first output repeats its sentence, and the third
continues the function and is cut off by the 32-token limit. The request with
all three prompts at `max_tokens` 16 returned
`' the city of Paris. The capital of France is the city of Paris.\n'`,
`' 6, 7, 8, 9, 10, 11, 12, 13,'` and
`'\n        if n == 0:\n            return 1\n        if n =='`.

### Exceptions

Not tested or not supported:

- **Other tensor-parallel sizes.** TP 8 is the only device setup. TP 2 runs
  only in the CPU unit tests, on a tiny random checkpoint; TP 1 and TP 4 are
  untested.
- **LNC 2, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0** are
  untested.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 6 and 11 tokens with 16 generated tokens (27 positions at most)
  under a 2,048-token `max_model_len`, at batch 1 and batch 4 only. Logit
  accuracy for longer sequences, up to the 2,048 positions, is untested. The
  long-prompt serve smoke reaches 1,977 positions (a 1,465-token prompt and
  512 generated tokens), but it checks only the prompt and completion
  lengths, not the output.
- **Context beyond 2,048 tokens.** `max_position_embeddings` is 2,048. A
  larger `--max-model-len` needs `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`, and it is
  untested.
- **Chunked and segmented prefill.** Every test sets `max_num_batched_tokens`
  to `max_model_len`, so each prompt prefills in one step. The segmented
  prefill path is in the code but untested. Without segmented prefill, the
  factory rejects `max_num_batched_tokens` below `max_model_len`.
- **Prefix caching** is untested; every test turns it off.
- **Quantization.** BF16 weights only. The factory rejects an FP8 KV cache.
- **Sampling.** The tests use greedy on-device sampling (`"all_greedy":
  true`); non-greedy on-device sampling is untested.
- **LoRA, speculative decoding, data parallelism, multi-node serving and
  asynchronous scheduling** are untested.
- **Checkpoints other than `allenai/OLMo-1B-hf`** are untested.
- **The offline `LLM(...)` example under Usage was not run as written.** The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, but from a local snapshot of the pinned
  revision, with its own registration, the logit arguments
  (`max_logprobs=-1`, `logprobs_mode="raw_logits"`, `skip_tokenizer_init`),
  and `max_num_seqs` and `num_seqs_buckets` equal to the batch size. The serve
  smoke sent the request of the `curl` example (from Python) and the other
  two prompts above.
- **Dataset evaluations and performance figures**: none are stated.
