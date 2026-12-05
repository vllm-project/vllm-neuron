# Mamba-2 (Mamba-Codestral-7B)

Serve [Mamba-Codestral-7B-v0.1](https://huggingface.co/mistralai/Mamba-Codestral-7B-v0.1)
(`Mamba2ForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. Mamba-2 is a state space model with
no attention: each of its 64 layers is a gated Mamba-2 (SSD) mixer with a
causal depthwise convolution, a selective scan over 8 SSM groups and a gated
group RMSNorm. The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the state layout,
the kernels and the feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/mamba2
```

The install adds a `vllm.general_plugins` entry point that registers
`Mamba2ForCausalLM` in every vLLM process, so `vllm serve` and `LLM(...)` find
it with no other setup. vLLM ships its own `Mamba2ForCausalLM`; while this
folder is installed, the entry point replaces vLLM's class for that
architecture, and `pip uninstall vllm-neuron-contrib-mamba2` removes the
replacement. The two differ in these ways:

- vLLM's class declares the model attention-free and keeps its state in
  vLLM's Mamba state cache. On vLLM Neuron 0.32, Model Runner V2 needs at
  least one attention cache group and Model Runner V1 has no recurrent state
  cache, so this implementation keeps the state of each request in the first
  block of an ordinary paged cache instead (see [src/README.md](src/README.md)).
  It cannot use prefix caching.
- Both normalize the gated mixer output over each of the 8 SSM groups, as the
  Mamba-2 reference implementation does. The transformers 5.17
  `MambaRMSNormGated` normalizes the full 8,192-wide intermediate; the test
  reference is therefore the transformers model with the group norm (see
  Testing).

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 8 at LNC 1 on one `trn2.48xlarge` (8 of
its 128 logical NeuronCores), a 2,048-token model length, up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=10800 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
vllm serve mistralai/Mamba-Codestral-7B-v0.1 \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 4f086c08c1e0f07bdc50ca25125dbbf7475d21da \
    --config-format hf \
    --tokenizer-mode hf \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --block-size 2048 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the config and the tokenizer. The checkpoint loader
  downloads the safetensors shards of a Hub id from its default branch; to pin
  the weights as well, pass the directory that
  `huggingface_hub.snapshot_download("mistralai/Mamba-Codestral-7B-v0.1", revision="4f086c08c1e0f07bdc50ca25125dbbf7475d21da", allow_patterns=["*.json", "model-*.safetensors"])`
  returns as the model.
- `--config-format hf --tokenizer-mode hf` are required. The repository also
  holds `params.json` and `consolidated.safetensors` (the weights in the
  Mistral format), and with `auto` vLLM reads `params.json` and the Mistral
  tokenizer. The factory reads the HF `config.json` fields and stops with a
  `ValueError` on the config that vLLM builds from `params.json`. The checkpoint
  loader reads only the three shards that `model.safetensors.index.json`
  names, not `consolidated.safetensors`.
- `--dtype bfloat16`: the factory refuses a serving dtype other than BF16.
- `"logical_nc_config": 1` sets LNC 1 explicitly, because a Kubernetes Neuron
  device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`. At TP 8 a rank holds
  about 1.8 GB of BF16 weights, within the 12 GiB of HBM of a rank at LNC 1.
- `--block-size 2048` equals the model length, so each request takes one
  cache block, which holds its state (64 MiB on each rank: one 1 MiB block in
  each of the 64 layers).
- `--no-enable-prefix-caching` is required: the factory refuses prefix
  caching.
- `--max-num-batched-tokens` equals the model length, so every prompt is
  prefilled in one step, as in the tests.
- The two bucket lists compile one prefill graph (2,048 tokens; shorter
  prompts are padded to it) and one decode graph (batch 4).
- `all_greedy` selects greedy on-device sampling, which the tests use.
- The first start compiles the Neuron graphs. The two environment variables
  raise vLLM's engine startup timeout and the per-graph compile timeout for a
  cold compile.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "mistralai/Mamba-Codestral-7B-v0.1",
        "prompt": "def fibonacci(n):",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/mamba2), the
# plugin entry point registers Mamba2ForCausalLM in every vLLM process.
llm = LLM(
    model="mistralai/Mamba-Codestral-7B-v0.1",
    revision="4f086c08c1e0f07bdc50ca25125dbbf7475d21da",
    config_format="hf",
    tokenizer_mode="hf",
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    block_size=2048,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["def fibonacci(n):"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("Mamba2ForCausalLM", Mamba2ForCausalLM)` before
you construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)).
That registration reaches vLLM's engine-core and worker processes only
through the default `fork` start method; with
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` (see
`test/unit/test_tiny_e2e.py`). `vllm_neuron/envs.py` lists the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 8, LNC 1) | Not tested |

The code in this folder has run on 0.32.0.1.3.0 only, in the Neuron Deep
Learning Container named under Usage: vLLM 0.32.0, transformers 5.17.0, torch
2.13.0, Python 3.14. Everything outside the tested cell is untested, not
known-broken.

## Example Checkpoints

- <https://huggingface.co/mistralai/Mamba-Codestral-7B-v0.1> at revision
  `4f086c08c1e0f07bdc50ca25125dbbf7475d21da`, the revision the tests pin.
  The checkpoint stores BF16 weights (about 14.6 GB in three shards).

No other `Mamba2ForCausalLM` checkpoint was run. The factory refuses a
checkpoint dtype other than BF16, `use_bias=True`, `use_conv_bias=False`, a
`hidden_act` other than `silu`, `num_heads * head_dim` other than
`expand * hidden_size`, a `quantization_config`, a `neuron_config`
quantization other than `bf16`, a serving dtype other than BF16, a KV cache
dtype other than BF16, prefix caching and speculative decoding. The model
refuses a tensor-parallel degree that does not divide the 8 SSM groups (TP 1,
2, 4 and 8 build).

## Testing

### Integration test

The integration test reads the checkpoint from `MAMBA2_CODESTRAL_CHECKPOINT`
(a local directory with the pinned revision), or downloads the JSON files and
the three HF shards of the pinned revision from the HuggingFace Hub (about
14.6 GB). It serves the model through vLLM on Neuron at TP 8 and LNC 1 on one
`trn2.48xlarge`, batch 1 and batch 4 at a 2,048-token model length, and
validates the raw logits of 16 decoded tokens for each of two short prompts
(7 and 12 tokens) against a HuggingFace reference
(`multi_prompt_logit_validation`, FP32 and BF16 HF against Neuron) with the
template's BF16 tolerance map. The reference is the transformers 5.17
`Mamba2ForCausalLM` with the gated RMSNorm of each mixer replaced by the group
norm of the Mamba-2 reference implementation (`golden_model_loader` in
`test/mamba2_test_utils.py`). Batch 4 runs four
copies of each prompt. Each prompt is prefilled in one step. The test asserts
`result.passed`: every prompt passes the two-way check, or the aggregate
three-way score passes. Longer prompts, up to the 2,048-token model length,
are untested for accuracy.

```bash
MAMBA2_CODESTRAL_CHECKPOINT=/data/Mamba-Codestral-7B-v0.1 \
VLLM_ENGINE_READY_TIMEOUT_S=10800 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    pytest contrib/models/mamba2/test/integration/test_model.py \
    -v -s --timeout=10800
```

The test registers the factory itself (it does not need the `pip install`).
The registration reaches the engine processes through the `fork` start
method, so the test fails if `VLLM_WORKER_MULTIPROC_METHOD` selects another
one.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/mamba2/test/unit -v
```

51 tests: 35 in `test_loading.py`, 12 in `test_components.py` and 4 in
`test_tiny_e2e.py`.

- `test_loading.py`: the entry point and the `ModelRegistry` contract; the
  config parse of the pinned `config.json`; the factory refusals of the
  checkpoint config and of the engine settings, and the engine block size that
  reaches the model; the model built on the meta device at TP 1, 2, 4 and 8
  with the shard shapes of every layer, and refused at TP 3 and 16; the state
  cache declaration and binding; the checkpoint mappings; the `in_proj` and
  conv loaders at TP 1, 2 and 8; the index filter of the checkpoint loader;
  and a TP 2 CPU `load_weights` of a tiny random-weight checkpoint.
- `test_components.py`: the selective scan torch path against a float64
  recurrence; the nkilib selective scan and depthwise conv kernels in the NKI
  simulator against the torch paths; the state layout (FP32 round trip
  through the BF16 K and V blocks, padding rows, whole-block writes); the
  real-token mask with -1 slots; and one mixer at TP 1 against the HF mixer
  (a padded prefill, then decode next to a padding row).
- `test_tiny_e2e.py`: a tiny random-weight Mamba-2 checkpoint through
  `LLM(...)` at TP 2: one prompt and two prompts in one decode batch on Model
  Runner V2 (compiled), the two prompts on Model Runner V1 through the NKI
  kernels in the simulator, and a 100-token prompt prefilled in two 64-token
  steps on Model Runner V1. The raw logits of every vocabulary id are checked
  against FP32 and BF16 references.

This folder has no module tests.

### Test layout

Every test reaches the implementation through `test/_local_src.py`, which
loads `src/` by file location under the module name `contrib_mamba2_src`, so
no test needs the repository root on `sys.path` or the folder installed.
`test/mamba2_test_utils.py` holds the shared helpers. `test/conftest.py` puts
`test/` on `sys.path`, registers the `integration` marker, and shuts down the
plugin's `MPExecutor` worker pool when the session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default `prepend` import mode gives
those files the same module name.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-05)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [mistralai/Mamba-Codestral-7B-v0.1](https://huggingface.co/mistralai/Mamba-Codestral-7B-v0.1)
at revision `4f086c08c1e0f07bdc50ca25125dbbf7475d21da`, the revision that the
tests pin. The integration test read a local snapshot of that revision
through `MAMBA2_CODESTRAL_CHECKPOINT`; the server loaded the checkpoint by its
Hub id with `--revision`, and the Hub's default branch is at the same
revision. The unit tests read the pinned `config.json` in
`test/mamba2_test_utils.py` and tiny random-weight checkpoints, and no
checkpoint weights.

The integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1` in
the environment and `"logical_nc_config": 1` in `additional_config`. The
workers log `Neuron HBM: 1.70 GiB used, 10.30 GiB free (trn2, LNC 1)` after the
weights load, and every engine ran on the V2 Neuron model runner. Neither log
has an `[lnc1-fallback]` line. TP 8 uses 8 of the 128 logical NeuronCores of
the instance at LNC 1. The CPU unit tests ran in the same image with
`VLLM_NEURON_CPU_MODE=1` and `VLLM_NEURON_BACKEND` unset, which selects
`neuron_native`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, no checkpoint | 51 passed, 0 failed, 0 skipped (35 `test_loading.py`, 12 `test_components.py`, 4 `test_tiny_e2e.py`) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts of 7 and 12 tokens × 16 greedy tokens | PASSED in 766.9 s, on the per-prompt two-way check (2/2 prompts within the bounds, no argmax divergence) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED in 3,972.7 s, on the per-prompt two-way check (2/2 prompts within the bounds in all 4 rows, no argmax divergence) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/mamba2`, `/v1/completions`, `temperature` 0, `max_tokens` 32 | Passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server: one 1,462-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 1,462 prompt tokens in one prefill step, 512 completion tokens (1,974 of the 2,048 positions), `finish_reason` `length`, 366.2 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0063 at token 0 | 0.0063 at token 0 | 0.0065 at token 7 | 0.0069 at token 8 | None (0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0064 at token 4 | 0.0064 at token 4 | 0.0072 at token 13 | 0.0075 at token 1 | None (0.0000) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0070 at token 12 | 0.0087 at token 7 | 0.0087 at token 7 | 0.0087 at token 7 | None in any row (0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0068 at token 4 | 0.0068 at token 4 | 0.0081 at token 8 | 0.0081 at token 8 | None in any row (0.0000) |

Neuron against the CPU BF16 reference over the 16 generated tokens of each
prompt (token 0 is the first). For `[4-2048]` the token of each maximum is
the one in row 0, and rows 1 to 3 have the same maxima. Both cases pass on
the per-prompt two-way check: 2/2 prompts within every bound, and Neuron's
argmax equals the reference's at every generated token of every row. The
aggregate σ-ratio is also within 1.0, at 0.8863 (`[1-2048]`) and 0.9116
(`[4-2048]`); `agg_bc` is FAIL in both, and `pp_max_linf_1.5x` and
`pp_max_l2_1.5x` are 2/2 in both.

Error against the FP32 reference, max over the 16 generated tokens (the
`[4-2048]` rows are batch row 0):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0085 | 0.0054 | 0.64x | 0.0081 | 0.0075 | 0.93x |
| `[1-2048]` | 2/2 | 0.0062 | 0.0052 | 0.84x | 0.0113 | 0.0109 | 0.96x |
| `[4-2048]` | 1/2 | 0.0085 | 0.0063 | 0.74x | 0.0081 | 0.0077 | 0.95x |
| `[4-2048]` | 2/2 | 0.0062 | 0.0048 | 0.77x | 0.0113 | 0.0109 | 0.96x |

#### Serve smoke

| Prompt | `/v1/completions`, `temperature` 0, `max_tokens` 32: first 60 characters |
|---|---|
| `The capital of France is` | `' a city that is full of history and culture. It is also a ci'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

A batched request of the three prompts (`max_tokens` 16) returned a prefix of
the same three texts. The long-prompt smoke checks the token counts and the
finish reason only; its greedy completion starts
`'\n\nDepot: Quito\n- Day 126: Weighed 955 units of tea. The road'`.

### Exceptions

- **Device:** TP 8, LNC 1, one `trn2.48xlarge` only. Other TP degrees (built
  on the meta device at TP 1, 2, 4 and 8, and run at TP 1 and 2 in the CPU unit
  tests), LNC 2, more than one node, Trn3 and vLLM Neuron versions other than
  0.32.0.1.3.0 are untested.
- **Context:** logits are checked on two short prompts (7 and 12 tokens) × 16
  generated tokens at model length 2,048, batch 1 and batch 4. Longer prompts
  are untested for accuracy (the long-prompt smoke checks no logits), and so
  are other model lengths and batch sizes.
- **Not supported:** prefix caching, speculative decoding, quantization, the
  FP8 KV cache, prompt embeddings (all refused), LoRA and data parallelism.
- **Untested on Neuron:** chunked prefill (CPU unit tests on Model Runner V1
  only; Model Runner V2 runs a chunked prefill only with segmented prefill),
  block sizes other than 2,048, non-greedy on-device sampling and async
  scheduling (off in every run).
- **Also untested:** checkpoints other than
  `mistralai/Mamba-Codestral-7B-v0.1` at the pinned revision, and the offline
  `LLM(...)` example as written.
- **No dataset evaluation (accuracy-benchmark score) and no performance figures.**
