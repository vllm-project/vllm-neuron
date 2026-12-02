# Contrib Model: Limite 1B Violetto (Text)

[limite-1b-violetto](https://huggingface.co/paradigma-inc/limite-1b-violetto)
(`LimiteForCausalLM`) is a dense decoder-only model with about 1B parameters:
48 layers, hidden size 1280, grouped-query attention with 10 query and 2 KV
heads of size 128, a SwiGLU MLP of size 3328, and a 151680-entry vocabulary
with a tied LM head. Its attention has these additions: local layers with a
1024-token sliding window and interleaved partial RoPE, global layers without
position encoding (every fourth layer), value embeddings, exclusive self
attention, a per-head output gate, learned residual scales, MUDD dense
connections at layers 24 and 47, and a sigmoid soft cap on the logits.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. `src/README.md` describes the
implementation, the kernels it uses and the status of each feature.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install vLLM Neuron 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/limite
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `LimiteForCausalLM` in every vLLM process (the front end, the engine
core and each Neuron worker), so `vllm serve` and `LLM(...)` find it with no
other setup. vLLM 0.32 has no class of its own for this architecture.
`pip uninstall vllm-neuron-contrib-limite` removes the registration.

transformers has no Limite model: the checkpoint ships its own configuration
and modeling code, so vLLM needs `--trust-remote-code` to load its config.
vLLM Neuron runs the implementation in `src/`, not the modeling code of the
checkpoint.

The implementation accepts BF16 checkpoints only, no quantization, a BF16 KV
cache, and TP sizes that divide the 2 KV heads (TP 1 and 2). The factory and
the model raise a `ValueError` for any other of these settings (see Example
Checkpoints). The implementation has no code for LoRA, pipeline parallelism
or `inputs_embeds`.

### Serve with the OpenAI-compatible server

This configuration has the model length, the prefill step, the TP and the
LNC of the integration test. The test validates two short prompts and one
prompt of 1408 to 1472 tokens; see Exceptions for what is untested:

```bash
vllm serve paradigma-inc/limite-1b-violetto \
    --revision 190ee8d9c6777b7c5f8e7592cc00caf495a90ca7 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine
  (`127.0.0.1:8000`).
- `--revision` pins the config, the tokenizer and the checkpoint code that
  vLLM reads. The plugin's checkpoint loader
  (`vllm_neuron/utils/checkpoints.py`) downloads the safetensors files of a
  Hub id from its default branch. For an exact pin of the weights as well,
  download the revision first and pass its directory as the model, for
  example the directory that
  `huggingface_hub.snapshot_download("paradigma-inc/limite-1b-violetto", revision="190ee8d9c6777b7c5f8e7592cc00caf495a90ca7")`
  returns.
- `--trust-remote-code` loads the config class of the checkpoint.
- `--tensor-parallel-size 2` with `"logical_nc_config": 1`: each rank holds 5
  of the 10 query heads and 1 of the 2 KV heads. At LNC 1 a `trn2.48xlarge`
  has 128 logical NeuronCores, and TP 2 uses 2 of them (2 physical
  NeuronCores, 12 GiB of HBM per rank); the workers of the tested run log
  1.15 GiB of model weights per rank. LNC 1 is the default of vLLM Neuron
  0.32.0.1.3.0; the key sets it explicitly, because a Kubernetes Neuron device
  plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-model-len 2048` is the model length of the integration test. It is
  below the 131072 positions of the config, so `VLLM_ALLOW_LONG_MAX_MODEL_LEN`
  is not needed. Model lengths other than 2048 are untested.
- `--max-num-batched-tokens 2048` equals the model length, so a prompt
  prefills in one step, and segmented prefill stays off. The factory refuses
  a `--max-num-batched-tokens` below `--max-model-len` without
  `kv_segment_size_buckets`, because a later prefill step would then not read
  the earlier ones. `num_batched_tokens_buckets: [2048]` compiles one prefill
  graph, so a short prompt is padded to 2048 tokens. `num_seqs_buckets` gives
  decode graphs for 1 and 4 sequences.
- `--no-enable-prefix-caching`: prefix caching is on by default in vLLM, and
  no test of this folder covers prefix-cache hits.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`:
  synchronous scheduling and greedy sampling on the device, as in the
  integration test. With `all_greedy` the server samples greedily for every
  request.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "paradigma-inc/limite-1b-violetto",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/limite), the plugin
# entry point registers LimiteForCausalLM in every vLLM process.
llm = LLM(
    model="paradigma-inc/limite-1b-violetto",
    revision="190ee8d9c6777b7c5f8e7592cc00caf495a90ca7",
    trust_remote_code=True,
    tensor_parallel_size=2,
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

Without the install, copy `src/` into your application as a package and
register the factory before you construct `LLM(...)`:
`ModelRegistry.register_model("LimiteForCausalLM", LimiteForCausalLM)` (option
1 in [contrib/README.md](../../README.md), "How do I register a custom model
with vLLM?"). That registration reaches vLLM's engine-core and worker
processes only through the default `fork` start method. With
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 2, LNC 1, one `trn2.48xlarge`) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known to be broken.

## Example Checkpoints

- <https://huggingface.co/paradigma-inc/limite-1b-violetto> at revision
  `190ee8d9c6777b7c5f8e7592cc00caf495a90ca7`, the revision that the tests and
  the commands above pin (BF16, one safetensors file, about 2.1 GB, Apache
  2.0 license). The repository also holds the configuration and modeling code
  of the checkpoint (`configuration_limite.py`, `modeling_limite.py`,
  `registration.py`, `contract.py`), which the tests use as the HF reference.

Other `LimiteForCausalLM` checkpoints are untested.

The factory (`src/factory.py`) refuses, with a `ValueError`:

- a checkpoint dtype other than BF16, a `quantization_config`, or a
  `neuron_config` quantization other than `bf16`;
- a soft cap other than the sigmoid soft cap with `a`, `b` and `c`, and an
  `lm_head_precision_mode` other than `oracle_exact`;
- a `ve_dim` larger than `head_dim`, and gate channels larger than
  `hidden_size`;
- `mudd_mlp` false, or a `mudd_tap_idx` entry that reads a later layer, has
  more than `mudd_taps` taps or names a layer outside the model;
- a KV cache dtype other than BF16 (`--kv-cache-dtype`);
- a `max_num_batched_tokens` below `max_model_len` without
  `kv_segment_size_buckets`.

The model refuses a TP size that does not divide the 2 KV heads, the 3328
MLP columns and the 151680-entry vocabulary, and `inputs_embeds`.

## Testing

The integration test serves the model through vLLM on Neuron at TP 2 and LNC
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from `LIMITE_CHECKPOINT_PATH`
(a local directory). Without it, it downloads the pinned revision from the
HuggingFace hub (about 2.1 GB).

```bash
LIMITE_CHECKPOINT_PATH=/path/to/limite-1b-violetto \
    pytest contrib/models/limite/test/integration/test_model.py \
    -v -s --timeout=7200
```

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]`: batch 1 and batch 4 (each prompt in 4
sequences) at a 2048-token model length. It has three prompts, defined in
the test file: the two short prompts of the template (one sentence each) and
one long prompt of 1408 to 1472 tokens, built from fixed text (a weather
station log with a question about its first lines) and cut with the
checkpoint's tokenizer. The test checks the token count of the long prompt.
The long prompt crosses the 1025-key window of the local layers, so the
window removes keys in prefill and in every decode step; the short prompts
do not reach it. Each prompt prefills in one step (`max_num_batched_tokens`
2048).

The HF reference is the modeling code of the checkpoint, loaded by
`test/limite_test_utils.py` (`load_hf_reference`) with a strict load of the
checkpoint weights. In BF16 it keeps the small parameters of the checkpoint
(scales, gates, residual scales, MUDD weights) in float32, as the checkpoint
code creates them and as `src/model.py` loads them. The test validates the
raw logits of 16 decoded tokens per prompt over all 151680 model ids against
that reference (`multi_prompt_logit_validation`, three-way: FP32 HF, BF16 HF
and Neuron) with the template's BF16 tolerance map: top-K bounds 0.03 (K=5),
0.05 (K=50), 0.08 (K=1000) and 0.09 (all), each with an atol of 1e-5. It
asserts `result.passed`, which is true when every prompt passes the two-way
check against the BF16 reference (no argmax divergence and every top-K error
within the map), or when the aggregate sigma-ratio is at most 1.0, or when
the aggregate Bhattacharyya check passes.

The HF reference runs on the host CPU in FP32 and in BF16 before the engine
starts, and each case compiles a 2048-token prefill graph and a decode graph.

The test does not need the `pip install`: it registers the factory itself,
from the test process, before it builds the engine. vLLM's engine-core and
worker processes inherit that registration through the default `fork` start
method, so the test stops early when `VLLM_WORKER_MULTIPROC_METHOD` names
another method.

Every contrib folder has a `test_model.py`, so collect one model folder per
pytest invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no weight download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/limite/test/unit/ -v --timeout=1800
```

In CPU mode on vLLM Neuron 0.32.0.1.3.0 the unit tests give 49 passed, 0
failed, 0 skipped: 34 in `test_loading.py`, 11 in `test_components.py` and
4 in `test_tiny_e2e.py`.

Some tests download the config and the four code files of the pinned
revision (about 70 kB), or the safetensors header (no weights), from the
HuggingFace hub. With `LIMITE_CHECKPOINT_PATH` set, they read the config and
the code from that directory.

- `test_loading.py`: the plugin entry point and vLLM's model protocol checks;
  the config parse of the pinned `config.json` and of the HF config object of
  the checkpoint code; the factory checks (dtype, quantization, soft cap, LM
  head mode, VE and gate sizes, MUDD taps, KV cache dtype, and chunked prefill
  without segmented prefill); TP 1 and TP 2 build the full-size model and
  other TP sizes are refused; every tensor of the pinned checkpoint (743, from
  the safetensors header) is mapped with its shape and dtype; a TP 2 load of
  a tiny random-weight checkpoint through `load_weights` folds the scales and
  shards every tensor exactly; a slot mapping with padding slots (-1) writes
  the null block and leaves the other blocks unchanged.
- `test_components.py`: the RMS norm and the RoPE tables (positions to
  131071) against the checkpoint code; the decode attention core of
  `src/paged_decode_kernel.py` against an independent float32 reference at
  the TP 2 and TP 1 head geometry, with and without the 1025-key window, once
  through the `attention_tkg` kernel in the NKI simulator and once through
  the torch fallback.
- `test_tiny_e2e.py`: the full vLLM offline pipeline at TP 2 on the tiny
  checkpoint, with the raw logits of every vocabulary id checked against the
  checkpoint code: a 150-token prompt in one prefill step, and a 700-token
  prompt in two 512-token chunks with segmented prefill. Each runs once
  through the NKI kernels in the simulator (`NKI_SIMULATOR=1`) and once
  through the torch fallbacks.

The tiny checkpoint has 4 layers (a global layer, VE on 2 layers, 2 MUDD
layers), hidden size 512, 4 query and 2 KV heads of size 128, a 64-token
sliding window and a 512-entry vocabulary. At TP 2 it has 1 KV head per rank,
as the integration test has.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_limite_src`, so no test needs the repository root on `sys.path` or
the folder installed. `test/limite_test_utils.py` holds the shared helpers
(the pinned config, checkpoint resolution, the HF reference loader and the
tiny checkpoint). `test/conftest.py` puts the `test/` directory on
`sys.path`, provides the `dist_cleanup` fixture, and shuts down the plugin's
`MPExecutor` worker pool when the session ends.

### Optional: module tests

This folder has no `test/module/` directory. The per-component comparisons
run in CPU mode in `test/unit/test_components.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 2 and LNC 1: the CPU unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 2 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint:
[paradigma-inc/limite-1b-violetto](https://huggingface.co/paradigma-inc/limite-1b-violetto)
at revision `190ee8d9c6777b7c5f8e7592cc00caf495a90ca7`, the revision that
the tests pin. The integration test read a local snapshot of that revision
through `LIMITE_CHECKPOINT_PATH`. The server read the Hub id with
`--revision`; its weights come from the default branch of the Hub repository
(see Usage), which points at the pinned revision.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance, and
the environment had `NEURON_LOGICAL_NC_CONFIG=2`. The test and the server set
`"logical_nc_config": 1`; the plugin logs "NEURON_LOGICAL_NC_CONFIG is 2, but
additional_config.logical_nc_config is 1. The LNC degree is 1.", and every
worker logs `trn2, LNC 1`, 12.00 GiB of HBM per logical NeuronCore and
1.15 GiB of model weights per rank. TP 2 uses 2 of the 128 logical
NeuronCores of the instance. vLLM logs a KV cache of 144,672 tokens in both
test cases and in the server. The integration test and the server ran with
`VLLM_NEURON_BACKEND=neuron_native`, and pytest with `--timeout=14400`. The
first case computed the HuggingFace references on the host CPU (29.15 s),
and the second case read them back from the golden cache.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, default `neuron_native` backend | 49 passed, 0 failed, 0 skipped (25.96 s): 34 in `test_loading.py`, 11 in `test_components.py`, 4 in `test_tiny_e2e.py` |
| `test_model_accuracy[1-2048]` | TP 2, LNC 1, BF16, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket, one decode bucket of 1), 3 prompts of 6, 11 and 1,442 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (226.510 s) on the per-prompt two-way check: 3/3 prompts within every `TOL_MAP` bound. Prompt 1 has two argmax divergences (generated tokens 13 and 15, Neuron logit gaps 0.0039 and 0.0771), each within the 1-ULP bound; prompts 2 and 3 have none. The aggregate σ-ratio 0.8934 ≤ 1.0 also passes; `agg_bc` FAIL. `pp_max_linf_1.5x` 3/3 and `pp_max_l2_1.5x` 3/3 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (331.954 s) on the per-prompt two-way check: 3/3 prompts within every `TOL_MAP` bound, no argmax divergence in any of the 4 rows. The aggregate σ-ratio 0.8686 ≤ 1.0 also passes; `agg_bc` FAIL. `pp_max_linf_1.5x` 3/3 and `pp_max_l2_1.5x` 3/3 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, with `VLLM_NEURON_BACKEND=neuron_native`, after `pip install --no-deps -e contrib/models/limite` (the entry point `limite_neuron.plugin:register` registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,447-token prompt (a synthetic ledger of 46 trade records and a question), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens, `finish_reason` `length`, 20.1 s |

The long prompt of the integration test has 1,442 tokens, so it crosses the
1,025-key window of the local layers in prefill and in each of its 16 decode
steps. The long-prompt smoke checks the prompt length, the completion length
and the finish reason only; the logit test is the accuracy check. Its
completion starts with `' Provide a table with columns: Day, Day, Day, Day, Day, Day,'`
(first 60 characters), and the first 400 and the last 200 characters of the
completion, which the smoke records, repeat `' Day,'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` (6 tokens) | PASSED | 0.0144 at token 15 | 0.0272 at token 15 | 0.0290 at token 15 | 0.0293 at token 15 | at token 13, gap 0.0039, and at token 15, gap 0.0771 |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` (11 tokens) | PASSED | 0.0204 at token 13 | 0.0204 at token 13 | 0.0251 at token 13 | 0.0264 at token 13 | none |
| `[1-2048]` | 3/3, the weather station log (1,442 tokens) | PASSED | 0.0269 at token 0 | 0.0285 at token 0 | 0.0285 at token 0 | 0.0285 at token 0 | none |
| `[4-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0132 at token 1 | 0.0229 at token 9 | 0.0284 at token 13 | 0.0289 at token 13 | none |
| `[4-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0147 at token 13 | 0.0165 at token 15 | 0.0228 at token 13 | 0.0228 at token 13 | none |
| `[4-2048]` | 3/3, the weather station log | PASSED | 0.0269 at token 0 | 0.0285 at token 0 | 0.0285 at token 0 | 0.0285 at token 0 | none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the per-row maxima are the same in all 4 rows.
Before it compares, the validator removes a constant shift from the logits;
the largest shift was 0.046019, 0.054611 and 0.026268 (prompts 1 to 3) in
`[1-2048]`, and 0.047442, 0.038478 and 0.026268 in `[4-2048]`. The FP32
reference continues the prompts with
`" the same as the color of the sky's shadow. The sky is a "`,
`' The press was initially at the top, the press was initially at the right,'`
and `' hazy and the wind was calm. At reading 5 the sky was cloudy'`.

The argmax divergence is the gap between the Neuron logits of the Neuron
greedy token and of the CPU BF16 argmax, at a token where the two differ. A
gap of up to 1 BF16 ULP of those logits passes ("Acceptable divergence").
The validator follows the FP32 greedy sequence: after the first token where
the Neuron greedy token differs from the FP32 token, it prompts again along
the FP32 sequence. The log shows one generate call for every prompt of both
cases, except prompt 1 of `[1-2048]`, which has two. So in every other
prompt and case (in all 4 rows for `[4-2048]`), the Neuron greedy tokens
equal the FP32 greedy tokens at all 16 positions. For prompt 3 those tokens
give the sky and the wind of reading 2 and the sky of reading 5 as the log in
the prompt lists them, more than 1,025 tokens before the answer, outside the
window of the local layers.

In `[4-2048]` prompt 1 also has no divergence from the CPU BF16 argmax, so
the CPU BF16 argmax equals the FP32 token at all 16 positions of that prompt;
both cases use the same references. At tokens 13 and 15 of prompt 1 in
`[1-2048]`, the batch-1 run therefore picked a token other than the one both
references pick (`' is'`, id 374, and `' '`, id 220, in the FP32 sequence),
with Neuron logit gaps of 0.0039 and 0.0771. The log does not print the
tokens that the batch-1 run picked, or the FP32 and CPU BF16 logits of the
two candidates.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 3/3 prompts). The aggregate σ-ratio is 0.8934 in `[1-2048]` and
0.8686 in `[4-2048]`, also ≤ 1.0, so the σ-ratio rule passes both cases as
well. `agg_bc` is FAIL in both: the cross-prompt Bhattacharyya coefficient is
below 0.99 at 13 of the 16 generated tokens in `[1-2048]` (lowest 0.8705,
token 4) and at 15 in `[4-2048]` (lowest 0.9052, token 13). The test asserts
only `result.passed`; the per-prompt FP32 checks `pp_max_linf_1.5x` and
`pp_max_l2_1.5x`, which the log prints for information, are 3/3 in both
cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.0296 | 0.0324 | 1.09x | 0.0575 | 0.0478 | 0.83x |
| `[1-2048]` | 2/3 | 0.0225 | 0.0204 | 0.91x | 0.0378 | 0.0279 | 0.74x |
| `[1-2048]` | 3/3 | 0.0214 | 0.0179 | 0.84x | 0.0661 | 0.0253 | 0.38x |
| `[4-2048]` | 1/3 | 0.0296 | 0.0217 | 0.73x | 0.0575 | 0.0400 | 0.70x |
| `[4-2048]` | 2/3 | 0.0225 | 0.0166 | 0.74x | 0.0378 | 0.0196 | 0.52x |
| `[4-2048]` | 3/3 | 0.0214 | 0.0172 | 0.80x | 0.0661 | 0.0694 | 1.05x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
3/3 for L-inf and for L2 in both cases. The largest ratio above is 1.09x.

Token by token, the largest L-inf ratio is 1.84x (prompt 1, token 15) in
`[1-2048]` and 2.02x (prompt 1, token 5) in `[4-2048]`; the largest L2 ratio
is 2.62x (prompt 1, token 15) and 3.71x (prompt 1, token 6). The checks that
the log prints for information are `pp_tok_linf_1.5x` 1/3 in both cases,
`pp_tok_l2_1.5x` 0/3 in both, `pp_tok_linf_2.0x` 3/3 and 2/3,
`pp_tok_l2_2.0x` 1/3 and 0/3, `pp_static_0.03` 2/3 (prompt 1 of `[1-2048]`
has a Neuron L-inf of 0.0324) and 3/3, and `pp_static_0.05` 3/3 in both. The
test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The smoke
checks that each request returns its 32 tokens; it does not compare the text
with a reference.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' the capital of France, which is the capital of France, whic'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' n(n+1)/2 <= N. For N=1000, solve n^2+n-2000 <=0. Roots:'` (the whole output) |

### Exceptions

Not tested or not supported:

- TP 1 on Neuron (it runs only in the CPU unit tests), LNC 2, more than one
  node, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- Accuracy past position 1,458 (the 1,442-token long prompt of the run and
  its 16 decoded tokens), prompts longer than 1472 tokens,
  model lengths other than 2048 (every context above 2048 is untested), and
  batch sizes other than 1 and 4. The long-prompt serve smoke (one 1,447-token
  prompt, 512 generated tokens) checks only that the server returns every
  token, not the logits. The checkpoint allows 131072 positions; the CPU RoPE
  test checks the tables to position 131071, but no Neuron run goes past
  2048.
- Segmented (chunked) prefill on Neuron. It runs only in the CPU unit tests.
- Quantization (refused), the FP8 KV cache (refused), prefix caching, LoRA,
  speculative decoding and pipeline parallelism.
- Non-greedy on-device sampling and asynchronous scheduling. The integration
  test validates 16 generated tokens per prompt against the HF reference, not
  longer generations.
- The offline `LLM(...)` example under Usage was not run as written. The
  integration test builds `LLM(...)` with the same TP, LNC, model length and
  prefill bucket, but from a local snapshot of the pinned revision, with its
  own registration, one decode bucket per case and the logit arguments
  (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- Dataset evaluation (for example GSM8K or MMLU), latency and throughput.
- Other checkpoints of the architecture.
