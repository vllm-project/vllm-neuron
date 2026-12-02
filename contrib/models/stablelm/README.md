# Contrib Model: StableLM (Text)

[StableLM-3B-4E1T](https://huggingface.co/stabilityai/stablelm-3b-4e1t) is a
2.8B-parameter dense decoder-only base model: 32 layers, hidden size 2560,
multi-head attention with 32 query and 32 KV heads of size 80, a SwiGLU MLP of
size 6912 and a 50304-entry vocabulary with an untied LM head. It differs from
a Llama-style decoder in two places:

- LayerNorm with a weight and a bias (`layer_norm_eps` 1e-5) in place of
  RMSNorm.
- Partial RoPE: only the first 25% of each head (20 of 80 channels,
  `partial_rotary_factor` 0.25, theta 10000) is rotated.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. The implementation under `src/` uses
the plugin's shared operators and NKI kernels: the QKV projection, flash
attention for prefill, the O projection, the fused decode attention kernel
(QKV, partial RoPE, attention and O projection) and the fused MLP kernel.
`src/README.md` describes the implementation, the partial-RoPE layout and the
status of each feature.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/stablelm
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `StableLmForCausalLM` in every vLLM process: the API server, the
engine core and each tensor-parallel worker. So `vllm serve` and `LLM(...)`
find it with no other setup. vLLM ships its own `StableLmForCausalLM`; while
this package is installed, the entry point replaces that registry entry with
the Neuron class in `src/`. `pip uninstall vllm-neuron-contrib-stablelm`
removes the registration.

The Neuron class differs from vLLM's class in what it accepts: its factory
refuses `use_qkv_bias`, which vLLM's class reads, and the other configurations
listed under [Example Checkpoints](#example-checkpoints).

### Serve with the OpenAI-compatible server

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

`--host 127.0.0.1` keeps the server on the local machine. The prefill bucket
(2,048 tokens) and the two decode batch buckets (1 and 4) are the shapes of
the two integration test cases; each bucket compiles its own graph.

Then send a request:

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

StableLM-3B-4E1T is a base model, not a chat model, so use the completions
endpoint.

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
[contrib/README.md](../../README.md)). That registration reaches the engine
core and the workers only because the offline path forks them; under
`VLLM_WORKER_MULTIPROC_METHOD=spawn` they resolve vLLM's own class instead.
`test/integration/test_model.py` uses this option.

Configuration notes:

- **Dtype.** The checkpoint stores BF16 weights, and the implementation
  computes in BF16. The factory refuses a checkpoint dtype other than BF16.
- **Context length.** `max_position_embeddings` is 4,096. The commands above
  and the integration test configure a 2,048-token model length. The logit
  validation runs prompts of 6 and 11 tokens with 16 generated tokens each,
  and the validation run adds one `vllm serve` request with a 1,726-token
  prompt and 256 completion tokens, which checks the lengths and the finish
  reason only. Model lengths above 2,048 tokens are untested (see
  [Exceptions](#exceptions)).
- **Prefill steps.** Without segmented prefill, a prefill step attends only to
  its own tokens. The factory therefore refuses a `--max-num-batched-tokens`
  below `--max-model-len` unless segmented prefill is on (a supported step
  budget, or `kv_segment_size_buckets` in `neuron_config`). The commands above
  prefill every prompt in one step.
- **Tensor parallelism.** 32 query heads, 32 KV heads and 6,912 MLP columns:
  the tensor-parallel size must divide 32 and 6,912. Only TP 1 runs on device
  in the tests.
- **LNC and cores.** The commands set `"logical_nc_config": 1`, the default of
  vLLM Neuron 0.32.0.1.3.0, explicitly. At LNC 1 a trn2.48xlarge has 128
  logical NeuronCores; TP 1 uses 1 of them (1 physical NeuronCore), with
  12 GiB of HBM. The BF16 weights take about 5.2 GiB. On Kubernetes, read
  "LNC on Kubernetes" in `docs/guides/features-guide.md` before you set the
  degree.
- **Startup time.** The first start compiles the Neuron graphs. vLLM waits
  `VLLM_ENGINE_READY_TIMEOUT_S` seconds (600 by default) for the engine core
  to start, and the Neuron backend gives one graph compile
  `NEURON_LIBTORCH_COMPILATION_TIMEOUT` seconds (600 by default). Raise them
  if a cold compile takes longer; the test command below sets 7200 and 2400.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1`; the tiny
end-to-end unit tests do exactly that. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 1, LNC 1), see [Validation report](#validation-report) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/stabilityai/stablelm-3b-4e1t> at revision
  `fa4a6a92fca83c3b4223a3c9bf792887090ebfba`, which the tests pin. The
  checkpoint is under the CC BY-SA 4.0 license.

`stabilityai/stablelm-zephyr-3b` has the same architecture fields
(`partial_rotary_factor` 0.25, no QKV bias, no QK LayerNorm, sequential
residual, BF16), but it is untested. It has its own license; read its model
card. The StableLM 2 checkpoints are not supported: the 1.6B models set
`use_qkv_bias` and store FP16 weights, and the 12B model sets `qk_layernorm`
and `use_parallel_residual`.

The factory refuses: a checkpoint dtype other than BF16, a quantized
checkpoint, `use_qkv_bias`, `qk_layernorm`, `use_parallel_residual`, tied
embeddings, a `hidden_act` other than `silu`, a RoPE type other than
`default`, a rotary dimension that is not a positive even number up to the
head size, an FP8 KV cache, and a prompt that can take more than one prefill
step without segmented prefill.

## Testing

The tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_stablelm_src`.
Nothing in the tests needs the repository root on `sys.path` or this package
installed. `test/stablelm_test_utils.py` holds the shared constants, the
checkpoint helpers, the tiny random-weight checkpoints and the HF references,
and `test/conftest.py` puts `test/` on `sys.path` and provides the
`dist_cleanup` and worker-pool cleanup fixtures. Every contrib folder has a
`test_model.py`, so run the tests of one model per pytest invocation, or pass
`--import-mode=importlib`.

The checkpoint is about 5.6 GB (BF16). The integration test reads it from
`STABLELM_CHECKPOINT_PATH`, a local copy of the pinned revision:

```bash
hf download stabilityai/stablelm-3b-4e1t \
    --revision fa4a6a92fca83c3b4223a3c9bf792887090ebfba \
    --local-dir /data/stablelm-3b-4e1t
export STABLELM_CHECKPOINT_PATH=/data/stablelm-3b-4e1t
```

### Integration test

`test/integration/test_model.py` serves the model through the offline
`LLM(...)` API on one node at TP 1 and LNC 1, and runs two cases,
`test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]` (batch 1 and
batch 4, model length 2,048). Each case validates the raw logits of two
prompts (`The color of the sky is` and `A short summary of the history of the
printing press:`), 16 decode tokens each, against a HuggingFace golden reference
(three-way: Neuron, CPU BF16 and CPU FP32). The tolerance map has the strict
`1e-5` argmax bound and top-K logit bounds of 0.03 (K=5), 0.05 (K=50), 0.08
(K=1000) and 0.09 (all). The test asserts `result.passed`, and then that both
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` hold for every prompt. The model
scores 50,304 ids and the tokenizer has 50,277 tokens, so the test requests
the logits of all 50,304 ids itself and maps the ids without a token string to
`""`. It needs 1 NeuronCore. Without `STABLELM_CHECKPOINT_PATH` it downloads
the pinned revision. The HF references of the two prompts run on the host CPU
first.

```bash
NEURON_LOGICAL_NC_CONFIG=1 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
pytest contrib/models/stablelm/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware and no checkpoint download:

- `test_loading.py` (10 tests): the registration contract and the plugin
  entry point, the config parse of the pinned `config.json`, the factory
  checks, the engine checks (FP8 KV cache, prefill steps without segmented
  prefill), the checkpoint mapping coverage against the HF tensor names, the
  QKV loader with the rotary channel permutation, the prefill kernel chunks at
  TP 1 and TP 2, padding slots (`-1`) in the prefill and decode KV writes, and
  a TP 2 load of a tiny random-weight checkpoint through `load_weights`.
- `test_components.py` (10 tests): partial RoPE and LayerNorm against HF,
  then attention prefill, attention prefill to decode and the MLP (prefill and
  decode) against HF (three-way), on a checkpoint with the widths of the real
  model at TP 1 and on a small checkpoint at TP 2.
- `test_tiny_e2e.py` (3 tests): the full vLLM offline pipeline on
  random-weight checkpoints, with the raw logits of every vocabulary id checked
  against HF: the widths of the real model at TP 1, a small checkpoint at
  TP 2, and a 700-token prompt prefilled in two 512-token steps with segmented
  prefill.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/stablelm/test/unit/ -v --timeout=1800
```

Result of this command on a host CPU in the vLLM Neuron 0.32.0.1.3.0 image:
23 passed, 0 failed, 0 skipped, both with `NEURON_LOGICAL_NC_CONFIG=1` (the
default when the variable is unset) and with `NEURON_LOGICAL_NC_CONFIG=2`.

The decode attention mask (`NF.gen_attention_decode_mask`) needs a decode
context of a multiple of LNC × 128 tokens: at LNC 2 it follows the layout of
a decode kernel that splits the context over the two physical cores. The
decode tests therefore pad the block table to a context of a multiple of
256 tokens, which suits LNC 1 and LNC 2 (512 tokens for the 257-token
sequence of `test_attention_prefill_to_decode`).

### Optional: module tests

This folder has no module tests. The unit tests compare the attention and the
MLP in isolation on CPU, and the integration test validates the assembled
model on device.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of this folder on one
`trn2.48xlarge`: the CPU unit tests, the integration test at TP 1 and LNC 1,
then the serve command under Usage with the requests described below. Since
that run only the decode context of the CPU unit tests has changed (see
[Unit tests](#unit-tests-cpu-mode)); the model code, the integration test and
the serve command are the ones that ran. The rerun of the unit tests on the
instance is pending.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1` and `NEURON_LOGICAL_NC_CONFIG=1`) | 1 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [stabilityai/stablelm-3b-4e1t](https://huggingface.co/stabilityai/stablelm-3b-4e1t)
at revision `fa4a6a92fca83c3b4223a3c9bf792887090ebfba`, the revision that the
tests pin. The integration test read a local snapshot of that revision
through `STABLELM_CHECKPOINT_PATH`, and the server read the Hub id with
`--revision fa4a6a92fca83c3b4223a3c9bf792887090ebfba`.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance. The
integration test and the server set LNC 1, and every worker logs `trn2, LNC 1`,
12.00 GiB of HBM per logical NeuronCore and 5.21 GiB of model weights. TP 1
uses 1 of the 128 logical NeuronCores of the instance. vLLM logs a KV cache of
10,848 tokens. The integration test and the server ran with
`NEURON_LOGICAL_NC_CONFIG=1 VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`,
and pytest with `--timeout=14400`. The first case computed the HuggingFace
references on the host CPU, and the second case read them back from the
golden cache.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, default `neuron_native` backend, `NEURON_LOGICAL_NC_CONFIG` not set by the run (see below) | 21 passed, 2 failed, 0 skipped (27.72 s), with the 384-token decode context of that run (see below). `test_attention_prefill_to_decode[wide]` and `[tiny]` failed with `IndexError: index 3979 is out of bounds for dimension 0 with size 384` in `NF.gen_attention_decode_mask`. Rerun with the 512-token context pending |
| `test_model_accuracy[1-2048]` | TP 1, LNC 1, BF16, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (200.200 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. The asserted per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2. The aggregate σ-ratio 0.5839 ≤ 1.0 also passes; `agg_bc` FAIL |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (238.761 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound in all 4 rows (64 of 64 tokens per prompt), no argmax divergence. `pp_max_linf_1.5x` and `pp_max_l2_1.5x` (asserted) are 2/2. The aggregate σ-ratio 0.5839 ≤ 1.0 also passes; `agg_bc` FAIL |
| `vllm serve` smoke | The serve command under Usage, with the environment variables above, after `pip install --no-deps -e contrib/models/stablelm` (the entry point `stablelm_neuron.plugin:register` registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,726-token prompt (a synthetic ledger of 64 trade records and a question), `max_tokens` 256, `temperature` 0, `ignore_eos` | passed: 1,726 prompt tokens, 256 completion tokens, `finish_reason` `length`, 6.1 s |

The unit tests ran before the integration test, with only
`VLLM_NEURON_CPU_MODE=1` set, so they kept the `NEURON_LOGICAL_NC_CONFIG` of
the container environment. In that run the two decode tests padded their
block table to a context of a multiple of 128 tokens only, 384 tokens for the
257-token sequence. At LNC 2 the torch path of `NF.gen_attention_decode_mask`
keeps the 32-token block for a context that is not a multiple of 256, so its
index of the last position (3979) is past the 384 rows of the mask; on a host
CPU in the same image, that version gives the same two failures at
`NEURON_LOGICAL_NC_CONFIG=2` and 23 passed at LNC 1. The tests now pad the
context to a multiple of 256 tokens (512 tokens), and on a host CPU in the
same image all 23 pass at LNC 1 and at LNC 2. The integration test and the
server ran at LNC 1.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The completion
repeats the ledger from its first record instead of summarizing it: its first
400 and last 200 characters are text of the prompt (records 1 to 5 and 8 to
10). Its first 60 characters are
`'\n\nRecord 1: On day 126, the depot in Quito weighed 955 units'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0082 at token 1 | 0.0087 at token 8 | 0.0184 at token 8 | 0.0327 at token 8 | 0.0000, none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0079 at token 0 | 0.0079 at token 0 | 0.0079 at token 0 | 0.0093 at token 9 | 0.0000, none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0082 at token 1 | 0.0087 at token 8 | 0.0184 at token 8 | 0.0327 at token 8 | 0.0000, none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0079 at token 0 | 0.0079 at token 0 | 0.0079 at token 0 | 0.0093 at token 9 | 0.0000, none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the per-row maxima are the same in all 4 rows and
equal to the `[1-2048]` values. Before it compares, the validator removes a
constant shift from the logits; the largest shift was 0.042016 (prompt 1) and
0.024637 (prompt 2) in both cases. The FP32 reference continues the prompts
with `' a very important part of the landscape. It can be used to create a mood'`
and `'\nThe first printing press was invented in 1440 by Johannes Gutenberg.'`.

The validator follows the FP32 greedy sequence and prompts again after the
first token where the Neuron greedy token differs from it. The log shows one
generate call per prompt in both cases, so the Neuron greedy tokens equal the
FP32 greedy tokens at all 16 positions of both prompts, in every batch row.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio is 0.5839 in both cases, also
≤ 1.0. `agg_bc` is FAIL in both: the cross-prompt Bhattacharyya coefficient
is below 0.99 at 15 of the 16 generated tokens (lowest 0.9054, token 8). After
`result.passed`, the test asserts `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for
every prompt; both are 2/2 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0402 | 0.0100 | 0.25x | 0.0365 | 0.0147 | 0.40x |
| `[1-2048]` | 2/2 | 0.0088 | 0.0071 | 0.81x | 0.0166 | 0.0123 | 0.74x |
| `[4-2048]` | 1/2 | 0.0402 | 0.0100 | 0.25x | 0.0365 | 0.0147 | 0.40x |
| `[4-2048]` | 2/2 | 0.0088 | 0.0071 | 0.81x | 0.0166 | 0.0123 | 0.74x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases; the largest ratio above is 0.81x. For
prompt 1 both maxima are at generated token 8, where the CPU BF16 reference
has its largest error (L-inf 0.0402, L2 0.0365). Token by token, the largest
printed ratio is 1.00x (L-inf at prompt 1, token 4; L2 at prompt 2, token 0)
in both cases. The per-token checks that the log prints for information,
`pp_tok_linf_1.5x` and `pp_tok_l2_1.5x`, are 2/2 in both cases. The test does
not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The smoke
checks that each request returns its 32 tokens; it does not compare the text
with a reference.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' a city of contrasts. The city is a mix of old and new, of t'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

### Exceptions

- **CPU unit tests in the validation run.** In the validation run,
  `test_attention_prefill_to_decode[wide]` and `[tiny]` failed at the LNC of
  the environment with a 384-token decode context (see [Results](#results)).
  With the 512-token context of [Unit tests](#unit-tests-cpu-mode), all 23
  unit tests pass on a host CPU at LNC 1 and at LNC 2; their rerun on the
  instance is pending.
- **Tensor-parallel sizes and LNC.** Only TP 1 at LNC 1 runs on device. TP 2
  runs only in the CPU unit tests. Other sizes, LNC 2 and more than one node
  are untested.
- **Context.** The logit validation covers prompts of 6 and 11 tokens plus 16
  decode tokens at a 2,048-token model length. The `vllm serve` long-prompt
  smoke (a 1,726-token prompt and 256 completion tokens) checks the lengths
  and the finish reason, not the logits. Accuracy at positions past those
  prompts is untested, and model lengths above 2,048 tokens (up to
  `max_position_embeddings` 4,096) are untested.
- **Prefill.** Chunked prefill with segmented prefill runs only in the CPU
  tiny end-to-end test. No device run covers it.
- **Offline example.** The offline `LLM(...)` example under Usage was not run
  as written. The integration test builds `LLM(...)` with the same TP, model
  length, LNC and prefill bucket, but from a local snapshot of the pinned
  revision, with one decode bucket per case, its own registration and the
  logit arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- **Untested or not supported.** Trn3; other plugin and SDK versions;
  quantized checkpoints and the FP8 KV cache (the factory refuses both);
  prefix caching; LoRA (not implemented); speculative decoding (present in
  the code, not run); non-greedy on-device sampling; data parallelism;
  multi-node serving; dataset evaluation, latency and throughput;
  `stabilityai/stablelm-zephyr-3b`.
