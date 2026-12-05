# PLaMo-2 (Text)

Serve [PLaMo-2 1B](https://huggingface.co/pfnet/plamo-2-1b)
(`Plamo2ForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. PLaMo-2 is a hybrid decoder: 8 of
its 16 layers have a Mamba-2 mixer and 8 have an attention mixer with one KV
head. The implementation is in `src/`, and [src/README.md](src/README.md)
describes the architecture, the recurrent state, the kernels and the feature
status.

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
pip install -e contrib/models/plamo2
```

The install adds a `vllm.general_plugins` entry point that registers
`Plamo2ForCausalLM` in every vLLM process, so `vllm serve` and `LLM(...)` find
it with no other setup. vLLM 0.32 has no `Plamo2ForCausalLM` of its own.

PLaMo-2 is a hybrid model, so vLLM Neuron serves it on Model Runner V2, which
keeps a recurrent state page for each request in each Mamba layer.

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 8 at LNC 1 on one `trn2.48xlarge` (8 of
its 128 logical NeuronCores), a 2048-token model length, up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
vllm serve pfnet/plamo-2-1b \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 92c75fd6eea9018bcb9c33ee8921589febe071fa \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --block-size 512 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the config, the tokenizer and their remote code. The
  plugin's checkpoint loader downloads the safetensors files of a Hub id from
  its default branch; to pin the weights as well, pass the directory that
  `huggingface_hub.snapshot_download("pfnet/plamo-2-1b", revision="92c75fd6eea9018bcb9c33ee8921589febe071fa")`
  returns as the model.
- `--trust-remote-code` is required: the config class and the tokenizer of the
  checkpoint are remote code. The tokenizer imports `numba`.
- `--dtype bfloat16` serves the float32 checkpoint in BF16.
- `"logical_nc_config": 1` sets LNC 1 explicitly, because a Kubernetes Neuron
  device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-model-len 2048` is the attention window of PLaMo-2. The attention
  layers apply no window mask, so the factory refuses a longer model length.
- `--max-num-batched-tokens` equals the model length, so every prompt is
  prefilled in one step. The factory refuses a smaller value, segmented
  prefill and prefix caching, so `--no-enable-prefix-caching` is required
  (vLLM turns prefix caching on for a hybrid model by default).
- `--block-size 512`: at TP 8 a Mamba state page is 137,216 bytes and one
  attention token is 512 bytes, so a 512-token attention block holds one
  state page. vLLM raises a smaller block to the smallest one that holds a
  state page.
- The two bucket lists compile one prefill graph (2048 tokens; shorter
  prompts are padded to it) and one decode graph (batch 4). Prefill is
  sequence-parallel, so the prefill bucket must be a multiple of the TP degree.
- `all_greedy` selects greedy on-device sampling, which the tests use.
- The first start compiles the Neuron graphs. The two environment variables
  raise vLLM's engine startup timeout and the per-graph compile timeout (600 s
  each by default) for a cold compile.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "pfnet/plamo-2-1b",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/plamo2), the
# plugin entry point registers Plamo2ForCausalLM in every vLLM process.
llm = LLM(
    model="pfnet/plamo-2-1b",
    revision="92c75fd6eea9018bcb9c33ee8921589febe071fa",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    block_size=512,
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
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("Plamo2ForCausalLM", Plamo2ForCausalLM)` before
you construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)).
That registration reaches vLLM's engine-core and worker processes only through
the default `fork` start method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`,
install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` (see
`test/unit/test_tiny_e2e.py`). Model Runner V2 compiles the model on CPU as
well, so do not pass `enforce_eager=True`: a hybrid model with it fails at
startup. `vllm_neuron/envs.py` lists the `VLLM_NEURON_*` environment
variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 8, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only (vLLM
0.32.0, transformers 5.17.0, torch 2.13.0, Python 3.14). Everything outside
the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/pfnet/plamo-2-1b> at revision
  `92c75fd6eea9018bcb9c33ee8921589febe071fa`, the revision the tests pin. The
  checkpoint is published under Apache 2.0.

No other `Plamo2ForCausalLM` checkpoint was run. The factory refuses a
checkpoint dtype other than float32 and bfloat16, `mamba_enabled=False`, a
non-empty `full_attention_idx`, quantized evaluation (`eval_attention_n_bit`,
`eval_mlp_n_bit`), an `image_feature_size`, a `quantization_config`, a
`neuron_config` quantization other than `bf16`, a KV cache dtype other than
BF16, a model length above `attention_window_size`, prefix caching, segmented
prefill and a prefill in more than one step. The model refuses a
tensor-parallel degree that does not divide the 16 query heads, the 32 Mamba
heads, the 8,192 MLP columns and the vocabulary, that is neither a multiple
nor a divisor of the KV head count, or that leaves an odd query head count on
a rank.

## Testing

### Integration test

The integration test reads the checkpoint from `PLAMO2_1B_CHECKPOINT` (a local
directory with the pinned revision), or downloads the JSON, safetensors and
remote code files and `tokenizer.jsonl` of the pinned revision from the
HuggingFace Hub (about 5.2 GB). It serves the model through vLLM on Neuron at
TP 8 and LNC 1 on one `trn2.48xlarge`, batch 1 and batch 4 at a 2048-token
model length, and validates the raw logits of 16 decoded tokens for each of
two short prompts (6 and 8 tokens) against a CPU reference
(`multi_prompt_logit_validation`,
FP32 and BF16 reference against Neuron) with the template's BF16 tolerance
map. The HF remote code needs the `mamba_ssm` and `causal_conv1d` packages, so
the reference is `test/plamo2_reference.py`, a plain torch transcription of
the HF math that reads the checkpoint. Batch 4 runs four copies of each
prompt. Each prompt is prefilled in one step. The test asserts only
`result.passed`: every prompt passes the two-way check, or one of the
aggregate three-way checks (σ-ratio ≤ 1.0, `agg_bc`) passes. Longer prompts,
up to the 2048-token model length, are untested for accuracy.

```bash
PLAMO2_1B_CHECKPOINT=/data/plamo-2-1b \
VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    pytest contrib/models/plamo2/test/integration/test_model.py \
    -v -s --timeout=7200
```

The test registers the factory itself (it does not need the `pip install`).
The registration reaches the engine processes through the `fork` start
method, so the test fails if `VLLM_WORKER_MULTIPROC_METHOD` selects another
one.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/plamo2/test/unit -v
```

- `test_loading.py`: the entry point and the hybrid model interface; the
  config parse of the pinned `config.json`; the factory refusals; the model
  built on the meta device at TP 1, 2, 4 and 8 with the shard shapes of every
  layer, and refused at TP 3 and 16; the KV cache and recurrent state
  declaration and the state page size at TP 8, with `bind_kv_cache` on state
  views carved as the runner carves them; the checkpoint mappings; and a TP 2
  CPU `load_weights` of a tiny random-weight checkpoint.
- `test_components.py`: the Mamba-2 operations against a step-by-step
  recurrence and `F.conv1d`; the Mamba mixer on recurrent state pages (an
  11-token prefill padded to 16 tokens and 3 decode steps, with a pad row)
  against the reference; and the attention prefill with pad slots (-1).
- `test_tiny_e2e.py`: a tiny random-weight PLaMo-2 checkpoint through
  `LLM(...)` at TP 2 and LNC 1 on Model Runner V2: one 37-token prompt, and a
  37-token and a 20-token prompt at once, each through the NKI kernels in the
  simulator and through the torch fallbacks. The raw logits of every vocabulary id are
  checked against the FP32 and BF16 reference.

This folder has no module tests.

### Test layout

Every test reaches the implementation through `test/_local_src.py`, which
loads `src/` by file location under the module name `contrib_plamo2_src`, so
no test needs the repository root on `sys.path` or the folder installed.
`test/plamo2_test_utils.py` holds the shared helpers and the tiny checkpoint,
`test/configuration_plamo2.py` is the config class of the tiny checkpoint, and
`test/plamo2_reference.py` is the reference model. `test/conftest.py` puts
`test/` on `sys.path`, registers the `integration` marker, and shuts down the
plugin's `MPExecutor` worker pool when the session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default `prepend` import mode gives
those files the same module name.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-05)

Every result in this section comes from one run of the code and tests in this
folder on one `trn2.48xlarge`, at TP 8 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [pfnet/plamo-2-1b](https://huggingface.co/pfnet/plamo-2-1b) at
revision `92c75fd6eea9018bcb9c33ee8921589febe071fa`, the revision that the
tests pin. The integration test read a local snapshot of that revision
through `PLAMO2_1B_CHECKPOINT`; the server loaded the checkpoint by its Hub id
with `--revision`, and the Hub's default branch is at the same revision. The
unit tests read the pinned `config.json` in `test/plamo2_test_utils.py` and
tiny random-weight checkpoints, and no checkpoint weights.

The integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1` in
the environment and `"logical_nc_config": 1` in `additional_config`. The
workers log `Neuron HBM: 0.36 GiB used, 11.64 GiB free (trn2, LNC 1)` after the
weights load, and a KV cache budget from 12.00 GiB of HBM per logical
NeuronCore and 0.36 GiB of model weights. Neither log has an
`[lnc1-fallback]` line. TP 8 uses 8 of the 128 logical NeuronCores of the
instance at LNC 1.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, native route (the default `VLLM_NEURON_BACKEND`) | 35 passed, 0 failed, 0 skipped (59.73 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, one-step prefill, 2 prompts of 6 and 8 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (168.8 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. The aggregate σ-ratio, 0.9712, is also ≤ 1.0; `agg_bc` is FAIL |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (189.2 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound in all 4 rows, no argmax divergence. The aggregate σ-ratio, 0.8948, is also ≤ 1.0; `agg_bc` is FAIL |
| `vllm serve` smoke | The serve command under Usage, with the two timeout variables, after `pip install --no-deps -e contrib/models/plamo2`, which adds the `plamo2_neuron` entry point (the folder declares no dependencies). `/v1/completions`, `temperature` 0, `max_tokens` 32 | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,472-token prompt (a synthetic ledger of 55 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,472 prompt tokens (one prefill step), 512 completion tokens (1,984 of the 2,048 positions), `finish_reason` `length`, 3.6 s |

The integration test took 358.91 s for both cases. The reference was
computed in the first case (7.06 s on the host CPU) and read from the cache in
the second. Both cases and the server warmed up one prefill graph,
`bucket_size=2048, kv_segment_size=0`, and one decode graph: batch 1 and
batch 4 in the two integration cases, batch 4 in the server. Every engine
reports a KV cache of 346,931 tokens.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check, and the content of
the completion is not checked. The first 60 characters of the completion are
`' \n1. Depot in Quito weighed 955 units of tea on day 126.\n2. '`; the
completion goes on to list one numbered line per depot record and ends by
repeating two of the lines.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0094 at token 15 | 0.0123 at token 14 | 0.0347 at token 5 | 0.0272 at token 11 | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0097 at token 11 | 0.0157 at token 0 | 0.0162 at token 8 | 0.0307 at token 6 | none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0100 at token 5 | 0.0111 at token 7 | 0.0407 at token 12 | 0.0314 at token 10 | none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0116 at token 9 | 0.0157 at token 0 | 0.0170 at token 6 | 0.0356 at token 6 | none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the per-row maxima are the same in all 4 rows.
Before it compares, the validator removes a constant shift from the logits;
the largest shift was 0.046137 (prompt 1) and 0.031449 (prompt 2) in
`[1-2048]`, and 0.044186 and 0.037841 in `[4-2048]`. The FP32 reference
continues the prompts with
`' changing\n\nThe color of the sky is changing\n\nThe color of the sky is changing\n\n'`
and `' The printing press was invented by Johannes Gutenberg in 1440 and'`.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio, 0.9712 in `[1-2048]` and
0.8948 in `[4-2048]`, is also ≤ 1.0; `agg_bc` is FAIL in both. The test
asserts only `result.passed`; the per-prompt FP32 checks `pp_max_linf_1.5x`
and `pp_max_l2_1.5x`, which the log prints for information, are 2/2 in both
cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, at the token in parentheses; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0422 (11) | 0.0442 (12) | 1.05x | 0.0053 (12) | 0.0072 (8) | 1.36x |
| `[1-2048]` | 2/2 | 0.0340 (3) | 0.0339 (12) | 1.00x | 0.0073 (7, 8) | 0.0067 (8, 13) | 0.92x |
| `[4-2048]` | 1/2 | 0.0422 (11) | 0.0252 (4) | 0.60x | 0.0053 (12) | 0.0063 (8) | 1.19x |
| `[4-2048]` | 2/2 | 0.0340 (3) | 0.0220 (12) | 0.65x | 0.0073 (7, 8) | 0.0074 (13) | 1.01x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.36x.

Token by token, the largest printed ratios are 2.29x for L-inf in
`[1-2048]`, at generated token 12 of prompt 2 (CPU BF16 0.0148, Neuron
0.0339), and 1.51x for L2, at token 8 of prompt 1 (0.0048 and 0.0072); in
`[4-2048]` they are 1.59x for L-inf, at token 4 of prompt 1 (0.0159 and
0.0252), and 1.31x for L2, at token 8 of prompt 1 (0.0048 and 0.0063). The
per-token checks that the log prints for information are
`pp_tok_linf_1.5x` 0/2 and `pp_tok_l2_1.5x` 1/2 in `[1-2048]`, and 1/2 and
2/2 in `[4-2048]`; the static check `pp_static_0.03` is 0/2 and 2/2, and
`pp_static_0.05` is 2/2 in both. The test does not assert these checks.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris, a city of 12 million people, with 10 million tourist'` |
| `1, 2, 3, 4, 5,` | `' ...\n\n\n1, 2, 3, 4, 5, ...\n\n\n1, 2, 3, 4, 5, ...\n\n\n1, 2, 3, 4,'` |
| `def fibonacci(n):` | `'\n    """Generate Fibonacci sequence up to n terms."""\n    fi'` |

### Exceptions

Not tested or not supported:

- **Layouts and versions:** only TP 8 at LNC 1 on one Trn2 node is the tested
  setup. Other TP degrees run only in the CPU unit tests (TP 1, 2 and 4 on the
  meta device, TP 2 in the CPU load and the tiny end-to-end test). LNC 2,
  multi-node, Trn3 and vLLM Neuron versions other than 0.32.0.1.3.0 are
  untested.
- **Context and prefill:** logits are validated for two short prompts (6 and
  8 tokens, 16 generated tokens each), each in one prefill step. The
  long-prompt smoke (1,472 prompt tokens in one prefill step, 1,984 of the
  2,048 positions) checks the lengths, not the logits or the text. Model
  lengths above the 2,048-token attention window are refused (the config
  allows 10,485,760 positions).
- **Batches:** batch sizes other than 1 and 4 in the logit test are untested,
  and the logit test puts the same prompt in every batch row. Different
  prompts in flight together ran only in the 3-prompt serve request, without
  a logit check; each of its outputs is a prefix of the output of the same
  prompt alone.
- **Not supported:** quantization and the FP8 KV cache, multi-step (chunked)
  and segmented prefill, prefix caching, speculative decoding and prompt
  embeddings (all refused), LoRA and data parallelism.
- **Untested:** non-greedy on-device sampling, asynchronous scheduling,
  checkpoints other than `pfnet/plamo-2-1b` at the pinned revision, and the
  offline `LLM(...)` example under Usage as written. The `[4-2048]` case of
  the integration test builds `LLM(...)` with the same parallelism, length,
  batch, LNC and bucket arguments, but from a local snapshot of the pinned
  revision, with its own registration and the logit arguments
  (`max_logprobs=-1`, `logprobs_mode="raw_logits"`, `skip_tokenizer_init=True`).
- **No dataset evaluation and no latency or throughput figures.**
