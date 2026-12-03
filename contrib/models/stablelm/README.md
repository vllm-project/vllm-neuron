# StableLM (Text)

Serve StableLM-3B-4E1T (`stabilityai/stablelm-3b-4e1t`), a 2.8B-parameter
dense decoder, with vLLM on AWS Trainium through the `vllm-neuron` plugin, in
BF16. It differs from a Llama-style decoder in two places: LayerNorm with a
weight and a bias in place of RMSNorm, and partial RoPE on the first 20 of the
80 channels of each head. The implementation is in `src/`, and
`src/README.md` describes the architecture, the partial-RoPE layout and the
per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/stablelm
```

The install makes `src/` importable as the `stablelm_neuron` package and adds
a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`StableLmForCausalLM` in every vLLM process, so `vllm serve` and `LLM(...)`
need no other setup. While the package is installed, the entry point replaces
vLLM's own `StableLmForCausalLM` (`pip uninstall vllm-neuron-contrib-stablelm`
removes it). The Neuron factory refuses some configurations that vLLM's class
accepts, such as `use_qkv_bias` (see
[Example Checkpoints](#example-checkpoints)).

### Serve with the OpenAI-compatible server

This is the command of the tested serve run. `--host 127.0.0.1` keeps the
server on the local machine.

```bash
vllm serve stabilityai/stablelm-3b-4e1t \
    --revision fa4a6a92fca83c3b4223a3c9bf792887090ebfba \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 1 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

The prefill bucket (2,048 tokens) and the decode batch buckets (1 and 4) are
the shapes of the two integration test cases; each compiles its own graph.

Then send a request. StableLM-3B-4E1T is a base model, not a chat model, so
use the completions endpoint:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "stabilityai/stablelm-3b-4e1t",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder pip-installed, the plugin entry point has already
# registered StableLmForCausalLM.
llm = LLM(
    model="stabilityai/stablelm-3b-4e1t",
    revision="fa4a6a92fca83c3b4223a3c9bf792887090ebfba",
    tensor_parallel_size=1,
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
`ModelRegistry.register_model("StableLmForCausalLM", <the factory class>)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)), as the integration test does. The
engine core and the workers inherit that registration only when they are
forked; under `VLLM_WORKER_MULTIPROC_METHOD=spawn` they resolve vLLM's class.

Configuration notes:

- **Dtype.** The checkpoint stores BF16 weights and the implementation
  computes in BF16; the factory refuses any other checkpoint dtype.
- **Prefill steps.** Without segmented prefill, a prefill step attends only to
  its own tokens, so the factory refuses a `--max-num-batched-tokens` below
  `--max-model-len` unless segmented prefill is on (a supported step budget,
  or `kv_segment_size_buckets` in `neuron_config`).
- **Tensor parallelism.** The tensor-parallel size must divide 32 (the query
  and KV heads) and 6,912 (the MLP size).
- **LNC.** The commands set `"logical_nc_config": 1`, the default of vLLM
  Neuron 0.32.0.1.3.0, explicitly. TP 1 then uses 1 of the 128 logical
  NeuronCores of a trn2.48xlarge (1 physical NeuronCore, 12 GiB of HBM); the
  BF16 weights take about 5.2 GiB. On Kubernetes, read "LNC on Kubernetes" in
  `docs/guides/features-guide.md` before you set the degree.
- **Startup time.** The first start compiles the Neuron graphs. Raise
  `VLLM_ENGINE_READY_TIMEOUT_S` (engine-core start) and
  `NEURON_LIBTORCH_COMPILATION_TIMEOUT` (one graph compile), both 600 s by
  default, if a cold compile takes longer; the test command below sets 7200
  and 2400.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`, as the unit tests do. See the top-level `README.md`
for the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 1, LNC 1) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only.

## Example Checkpoints

- <https://huggingface.co/stabilityai/stablelm-3b-4e1t> — the only checkpoint
  with recorded runs. The tests pin revision
  `fa4a6a92fca83c3b4223a3c9bf792887090ebfba`. The checkpoint is under the
  CC BY-SA 4.0 license.

`stabilityai/stablelm-zephyr-3b` has the same architecture fields
(`partial_rotary_factor` 0.25, no QKV bias, no QK LayerNorm, sequential
residual, BF16) but was not run; it has its own license. The StableLM 2
checkpoints are not supported: the 1.6B models set `use_qkv_bias` and store
FP16 weights, and the 12B model sets `qk_layernorm` and
`use_parallel_residual`. The factory also refuses quantized checkpoints, tied
embeddings, a `hidden_act` other than `silu` and a non-default RoPE type
(full list in `src/README.md`).

## Testing

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It runs at TP 1 and LNC 1 on one
node and needs 1 NeuronCore. It reads the checkpoint (about 5.6 GB, BF16) from
`STABLELM_CHECKPOINT_PATH`, a local copy of the pinned revision, and downloads
that revision when the variable is not set:

```bash
hf download stabilityai/stablelm-3b-4e1t \
    --revision fa4a6a92fca83c3b4223a3c9bf792887090ebfba \
    --local-dir /data/stablelm-3b-4e1t
export STABLELM_CHECKPOINT_PATH=/data/stablelm-3b-4e1t

NEURON_LOGICAL_NC_CONFIG=1 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
pytest contrib/models/stablelm/test/integration/test_model.py \
    -v -s --timeout=7200
```

It runs two cases, `test_model_accuracy[1-2048]` and `[4-2048]` (batch 1
and batch 4, model length 2,048). Each validates the raw logits of two prompts,
16 decode tokens each, against the HF CPU BF16 and FP32 references (computed
on the host CPU first), with the strict `1e-5` argmax bound and top-K bounds
of 0.03 (K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09 (all), and then asserts
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every prompt. The model scores
50,304 ids and the tokenizer has 50,277 tokens, so the test requests the
logits of all 50,304 ids itself and maps the ids without a token string to
`""`.

The integration test does not need the `pip install`: it registers the factory
itself, and vLLM's engine-core and worker processes inherit that registration
through the default `fork` start method. The test fails early if
`VLLM_WORKER_MULTIPROC_METHOD` selects another one.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware and no checkpoint download:

- `test_loading.py` (10 tests): registration and the plugin entry point, the
  config parse, the factory and engine checks, checkpoint mapping coverage,
  the QKV loader's rotary channel permutation, the prefill kernel chunks,
  padding slots (`-1`) in the KV writes, and a TP 2 load of a tiny
  random-weight checkpoint.
- `test_components.py` (10 tests): partial RoPE and LayerNorm, then attention
  prefill, attention prefill to decode and the MLP against HF (three-way), at
  the widths of the real model at TP 1 and on a small checkpoint at TP 2.
- `test_tiny_e2e.py` (3 tests): the full vLLM offline pipeline on
  random-weight checkpoints, with the raw logits of every vocabulary id checked
  against HF, at TP 1, at TP 2, and with a 700-token prompt prefilled in two
  512-token steps (segmented prefill).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/stablelm/test/unit/ -v --timeout=1800
```

On a host CPU in the vLLM Neuron 0.32.0.1.3.0 image this gives 23 passed,
0 failed, 0 skipped, both with `NEURON_LOGICAL_NC_CONFIG=1` (the default when
the variable is unset) and with `NEURON_LOGICAL_NC_CONFIG=2`. This folder has
no module tests; the unit tests cover the attention and the MLP in isolation.

All tests reach `src/` through `test/_local_src.py`, which loads it by file
location under the module name `contrib_stablelm_src`, so nothing needs the
repository root on `sys.path`. `test/stablelm_test_utils.py` holds the shared
constants, checkpoint helpers, tiny checkpoints and HF references, and
`test/conftest.py` puts `test/` on `sys.path` and provides the cleanup
fixtures. Every contrib folder has a `test_model.py`, so run one model's tests
per pytest invocation, or pass `--import-mode=importlib`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

One run on one `trn2.48xlarge`: the CPU unit tests, the integration test at
TP 1 and LNC 1, then the serve command under Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1` and `NEURON_LOGICAL_NC_CONFIG=1`) | 1 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `stabilityai/stablelm-3b-4e1t` at the pinned revision
`fa4a6a92fca83c3b4223a3c9bf792887090ebfba` (a local snapshot through
`STABLELM_CHECKPOINT_PATH` for the integration test, the Hub id with
`--revision` for the server). The integration test and the server ran with
`NEURON_LOGICAL_NC_CONFIG=1 VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`,
and pytest with `--timeout=14400`. `neuron-ls` reports a logical NeuronCore
config of 2 for the instance; every worker logs `trn2, LNC 1`, 12.00 GiB of
HBM per logical NeuronCore and 5.21 GiB of model weights, and vLLM logs a KV
cache of 10,848 tokens.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, default `neuron_native` backend, `NEURON_LOGICAL_NC_CONFIG` not set by the run | 23 passed, 0 failed, 0 skipped (47.28 s) |
| `test_model_accuracy[1-2048]` | TP 1, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (192.221 s): 2/2 prompts within every `TOL_MAP` bound, no argmax divergence; `pp_max_linf_1.5x` and `pp_max_l2_1.5x` (asserted) 2/2; aggregate σ-ratio 0.5839 ≤ 1.0, `agg_bc` FAIL |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (242.712 s): 2/2 prompts within every `TOL_MAP` bound in all 4 rows (64 of 64 tokens per prompt), no argmax divergence; `pp_max_linf_1.5x` and `pp_max_l2_1.5x` (asserted) 2/2; aggregate σ-ratio 0.5839 ≤ 1.0, `agg_bc` FAIL |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/stablelm` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, `/v1/completions` with a 1,726-token prompt (a synthetic ledger of 64 trade records and a question), `max_tokens` 256, `temperature` 0, `ignore_eos` | Passed: 1,726 prompt tokens, 256 completion tokens, `finish_reason` `length`, 6.0 s |

The long-prompt smoke checks the token counts only (at least 1,536 prompt
tokens and all 256 completion tokens). The completion repeats the ledger of
the prompt from its first record; its first 60 characters are
`'\n\nRecord 1: On day 126, the depot in Quito weighed 955 units'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0082 at token 1 | 0.0087 at token 8 | 0.0184 at token 8 | 0.0327 at token 8 | 0.0000, none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0079 at token 0 | 0.0079 at token 0 | 0.0079 at token 0 | 0.0093 at token 9 | 0.0000, none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0082 at token 1 | 0.0087 at token 8 | 0.0184 at token 8 | 0.0327 at token 8 | 0.0000, none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0079 at token 0 | 0.0079 at token 0 | 0.0079 at token 0 | 0.0093 at token 9 | 0.0000, none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). In `[4-2048]` all 4 rows have the `[1-2048]` maxima. The largest
constant logit shift that the validator removed was 0.042016 (prompt 1) and
0.024637 (prompt 2). The Neuron greedy tokens equal the FP32 greedy tokens at
all 16 positions of both prompts, in every batch row. `agg_bc` (not asserted)
fails because the cross-prompt Bhattacharyya coefficient is below 0.99 at 15
of the 16 generated tokens (lowest 0.9054, token 8).

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; the `[4-2048]` rows are batch row 0, the only row the log prints):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0402 | 0.0100 | 0.25x | 0.0365 | 0.0147 | 0.40x |
| `[1-2048]` | 2/2 | 0.0088 | 0.0071 | 0.81x | 0.0166 | 0.0123 | 0.74x |
| `[4-2048]` | 1/2 | 0.0402 | 0.0100 | 0.25x | 0.0365 | 0.0147 | 0.40x |
| `[4-2048]` | 2/2 | 0.0088 | 0.0071 | 0.81x | 0.0166 | 0.0123 | 0.74x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, over every batch row and generated token. Token by token,
the largest ratio is 1.00x (L-inf at prompt 1, token 4; L2 at prompt 2,
token 0); the per-token checks `pp_tok_linf_1.5x` and `pp_tok_l2_1.5x` (not
asserted) are 2/2 in both cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
the smoke checks that each output is not empty. One request with all three
prompts at `max_tokens` 16 returned a prefix of each output.

| Prompt | First 60 characters of the completion (Python string literal) |
|---|---|
| `The capital of France is` | `' a city of contrasts. The city is a mix of old and new, of t'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

### Exceptions

- **TP and LNC.** Only TP 1 at LNC 1 runs on device; TP 2 runs only in the
  CPU unit tests. Other sizes, LNC 2 on device and multiple nodes are
  untested.
- **Context.** The logit validation covers prompts of 6 and 11 tokens plus 16
  decode tokens at a 2,048-token model length; the 1,726-token serve smoke
  checks token counts, not logits. Accuracy past those prompts and model
  lengths above 2,048 tokens (up to `max_position_embeddings` 4,096) are
  untested.
- **Segmented prefill** runs only in the CPU tiny end-to-end test.
- **Offline example.** The `LLM(...)` example under Usage was not run as
  written; the integration test builds `LLM(...)` with the same TP, model
  length, LNC and prefill bucket, from a local snapshot, with its own
  registration, decode bucket and logit arguments.
- **Untested or not supported.** Trn3; other plugin and SDK versions;
  quantized checkpoints and the FP8 KV cache (the factory refuses both);
  prefix caching; LoRA (not implemented); speculative decoding (present in
  the code, not run); non-greedy on-device sampling; data parallelism;
  dataset evaluation, latency and throughput;
  `stabilityai/stablelm-zephyr-3b`.
