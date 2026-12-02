# Glm4Moe (GLM-4.5-Air, Text)

[GLM-4.5-Air](https://huggingface.co/zai-org/GLM-4.5-Air)
(`Glm4MoeForCausalLM`) is a mixture-of-experts decoder-only model with about
106B parameters, about 12B of them active for each token. It has 46 layers (a
dense first layer, then 45 MoE layers with 128 routed experts, top-8 sigmoid
routing and one shared expert), hidden size 4096, grouped-query attention
with 96 query and 8 KV heads of size 128 with a QKV bias, a partial RoPE over
half of each head (theta 1,000,000, 131,072 positions in the config),
RMSNorm and a 151,552-entry vocabulary with an untied LM head.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism on one `trn2.48xlarge`.
`src/README.md` describes the implementation and the status of each feature.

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
pip install -e contrib/models/glm4_moe
```

The install makes `src/` importable as the `glm4_moe_neuron` package and adds
a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`Glm4MoeForCausalLM` in every vLLM process (the front end, the engine core
and each Neuron worker). `vllm serve` and `LLM(...)` then find the
architecture with no other setup. `pip uninstall vllm-neuron-contrib-glm4-moe`
removes it.

vLLM 0.32.0 ships its own `Glm4MoeForCausalLM` class. The install replaces
that entry of vLLM's model registry with the Neuron class in this folder for
every checkpoint with this architecture string. The Neuron class differs from
vLLM's class in these ways:

- It runs BF16 checkpoints without QK-norm only. The factory rejects a
  quantized or non-BF16 checkpoint and a config with `use_qk_norm: true`,
  which GLM-4.5, GLM-4.6 and GLM-4.7 set (see Example Checkpoints).
- It supports tensor parallelism only, at TP 8, 16 or 32 for GLM-4.5-Air: no
  expert parallelism outside the TP group, no pipeline or data parallelism,
  and no LoRA.
- It does not load the multi-token prediction (MTP) layer of the checkpoint,
  so speculative decoding with vLLM's `Glm4MoeMTPModel` draft is not
  supported.
- It needs `--max-num-batched-tokens` of at least `--max-model-len`, so that
  each prompt prefills in one step, unless segmented prefill is on
  (`kv_segment_size_buckets`), which is untested on Neuron.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. It listens on port 8000, the default. The first start
compiles the Neuron graphs of 46 layers, which can take longer than the vLLM
defaults for the engine start and for one model execution, so the tested
setup raises the time limits. It also sets the LNC degree in the environment,
with the same value as `logical_nc_config`, and the `neuron_native` backend
(the default):

```bash
export VLLM_NEURON_BACKEND=neuron_native
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
vllm serve zai-org/GLM-4.5-Air \
    --host 127.0.0.1 \
    --revision a24ceef6ce4f3536971efe9b778bdaa1bab18daa \
    --tensor-parallel-size 32 \
    --dtype bfloat16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "zai-org/GLM-4.5-Air",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--tensor-parallel-size 32` at LNC 2 uses 32 of the 64 logical NeuronCores
  of a `trn2.48xlarge` (64 physical NeuronCores, 24 GiB of HBM per rank). The
  model pads the 12 Q heads of each KV group to 16 slots (128 slots for the 96
  heads), so each rank holds 4 Q slots and 1 KV head, and each KV head is on
  4 ranks. Each rank holds 4 of the 128 routed experts, 1/32 of the shared
  expert, and 7.03 GB (6.55 GiB) of BF16 weights: a CPU unit test computes
  this on the meta device, and every worker of the validation run logs 6.55
  GiB of model weights and 6.56 GiB of HBM in use.
- The model builds only at TP 8, 16 and 32 for GLM-4.5-Air: a TP size must be
  a multiple of the 8 KV heads, divide the 128 padded slots, the 96 heads (vLLM
  checks this before it builds the model, so TP 64 and TP 128 fail there),
  the 128 experts, the expert intermediate size 1,408 and the vocabulary.
- `"logical_nc_config": 2` runs the server at LNC 2. At the 0.32.0.1.3.0
  default, LNC 1, a rank has 12 GiB of HBM; LNC 1 is untested.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. The logits are validated for two short prompts (see
  Testing). Accuracy at longer prompts, up to the 2,048-token model length,
  is untested; the long-prompt serve smoke of the validation report sends one
  1,455-token prompt and checks only the token counts and the finish reason.
  The checkpoint's `max_position_embeddings` is 131,072; model lengths above
  2,048 are untested.
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[4]` limit
  the compile to one prefill graph and one decode graph. A shorter prompt
  pads to the 2,048-token prefill graph, and a single request runs in the
  batch-4 decode graph.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`
  are the tested settings. `all_greedy` makes every request greedy, whatever
  its `temperature`. Sampled decoding (without `all_greedy`) is untested.
- `--no-enable-prefix-caching`: vLLM Neuron 0.32.0.1.3.0 refuses prefix
  caching without segmented prefill ("Automatic Prefix Caching (APC) requires
  segmented prefill to be enabled"), and the serve command does not turn
  segmented prefill on.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="zai-org/GLM-4.5-Air",
    revision="a24ceef6ce4f3536971efe9b778bdaa1bab18daa",
    tensor_parallel_size=32,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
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

Set `NEURON_LOGICAL_NC_CONFIG=2` and the time limits of the serve command in
the environment as well. To iterate without Neuron hardware, run in CPU mode
by setting `VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 32, LNC 2) | Not tested |

The Trn2 cell is the configuration of the integration test and the serve
command, which passed on vLLM Neuron 0.32.0.1.3.0 on one `trn2.48xlarge` (see
the validation report). The code in this folder has run on 0.32.0.1.3.0 only.
Everything outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/zai-org/GLM-4.5-Air>, revision
  `a24ceef6ce4f3536971efe9b778bdaa1bab18daa`. The integration test pins this
  revision (set `GLM4_MOE_CHECKPOINT_DIR` to a local snapshot of it to skip
  the download). The checkpoint license is MIT.

Other checkpoints with the `Glm4MoeForCausalLM` architecture were not run.
`zai-org/GLM-4.5`, `zai-org/GLM-4.6` and `zai-org/GLM-4.7` (92 layers, 160
experts) set `use_qk_norm: true`, which the factory rejects. The factory also
rejects a quantized checkpoint (a `quantization_config`, or a `quantization`
other than `bf16` in `neuron_config`), a checkpoint that is not BF16, and a
config with `attention_bias: false`, `tie_word_embeddings: true`, a
`hidden_act` other than `silu`, `n_group` or `topk_group` other than 1, a RoPE
type other than `default`, or more than 16 Q heads per KV head. It rejects a
tensor-parallel size that does not meet the rules under Usage, and a
`--max-num-batched-tokens` below `--max-model-len` without segmented prefill.

## Testing

Collect one contrib model for each pytest run: every contrib folder has a
`test/integration/test_model.py`, so a run over several folders needs
`--import-mode=importlib`.

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 32 at LNC 2). The HuggingFace reference (the transformers
`Glm4MoeForCausalLM`) runs on the host CPU in FP32 and in BF16; the FP32 model
needs about 430 GB of host memory. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep
the reference logits between runs, and `GLM4_MOE_CHECKPOINT_DIR` to a local
snapshot of the pinned revision. The test sets `logical_nc_config` 2 itself;
set `NEURON_LOGICAL_NC_CONFIG=2` and the time limits of the serve command as
well:

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 \
    pytest contrib/models/glm4_moe/test/integration/test_model.py \
    -v -s --timeout=21600
```

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, so the test fails early with an explanation when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1 and batch 4, 2,048-token model
length). Each case validates 16 decoded tokens for two short prompts,
`"The color of the sky is"` and
`"A short summary of the history of the printing press:"`, with the template
tolerance map (K5 0.03, K50 0.05, K1000 0.08, All 0.09, atol 1e-5). The
model scores 151,552 ids, more than the tokenizer reports, so the test
requests the logprobs of every id and packs them into rows of the model's
width. The test asserts `result.passed`: every prompt passes its two-way check
against the tolerance map, or the aggregate sigma ratio is at most 1.0, or the
aggregate Bhattacharyya check passes. The model has no sliding window,
chunked attention or position-dependent bias, so the test has no long-prompt
case. Logit accuracy at prompts longer than the two short prompts is
untested.

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no GLM-4.5-Air weights:

- `test_loading.py` (36 tests): the entry point and the registration
  contract, the config mapping (from a dict, a file and a transformers
  config), the factory rejections (GLM-4.7, quantized and non-BF16
  checkpoints, unsupported configs, TP sizes and prefill settings), and the
  46-layer model of one rank at TP 32 on the meta device (shapes, KV spec,
  weights per rank, and weight mappings that cover the 17,925 tensor names of
  the published checkpoint at the pinned revision without the MTP layer).
- `test_components.py` (29 tests): the padded head layout at TP 8,
  16 and 32, the partial-RoPE permutation and tables, the FP32 TP sums, and
  the attention (also on a paged cache with NaN in the unwritten slots and
  padding slots of -1), the dense MLP, the router and the MoE block against
  the transformers modules on a tiny configuration, summed over 2 to 32 TP
  ranks; and the load-time weight check.
- `test_tiny_e2e.py` (1 test): a random-weight tiny checkpoint in the
  published layout (two layers, 12 Q heads per KV head, 16 experts) served
  through vLLM in CPU mode at TP 8 at batch 2, with the logits of every
  vocabulary id checked against transformers in FP32 and BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/glm4_moe/test/unit/ -v
```

On the host CPU of the `trn2.48xlarge` of the validation report, in the vLLM
Neuron 0.32.0.1.3.0 image (Python 3.14.6, vLLM 0.32.0, transformers 5.17.0),
the unit tests give 66 passed, 0 failed, 0 skipped.

### Optional: module tests

This folder has no module tests. The unit tests check the components on CPU,
and the integration test checks the assembled model on device.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code in this folder
on one `trn2.48xlarge`, at TP 32 and LNC 2: the CPU unit tests, the
integration test, then the serve command under Usage with the requests
described below. The folder at this revision differs from that run only in
this README and in the feature-status card in `src/README.md`.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 32 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint: [zai-org/GLM-4.5-Air](https://huggingface.co/zai-org/GLM-4.5-Air)
at revision `a24ceef6ce4f3536971efe9b778bdaa1bab18daa`, the revision that the
tests pin. The integration test read a local snapshot of that revision
through `GLM4_MOE_CHECKPOINT_DIR`. The server read the Hub id with
`--revision a24ceef6ce4f3536971efe9b778bdaa1bab18daa`.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance. The
integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=2` in the
environment and set `"logical_nc_config": 2`. Every worker logs that it
compiles at logical NC config 2, logs
`Neuron HBM: 6.56 GiB used, 17.44 GiB free (trn2, LNC 2)`, and sizes the KV
cache from 24.00 GiB of HBM per logical NeuronCore and 6.55 GiB of model
weights per rank. The logs have no `[lnc1-fallback]` warning. TP 32 uses 32
of the 64 logical NeuronCores of the instance (64 physical NeuronCores). vLLM
logs a KV cache of 301,984 tokens in both integration cases and in the
server. The integration test and the server ran with
`VLLM_NEURON_BACKEND=neuron_native` (the default route) and the three time
limits under Usage, and pytest with `--timeout=21600`. The first case
computed the HuggingFace FP32 and BF16 references on the host CPU (in 121.06
s), and the second case read them back from the golden cache.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (no `VLLM_NEURON_BACKEND`, so the default `neuron_native` route) | 66 passed, 0 failed, 0 skipped (13.64 s): 36 in `test_loading.py`, 29 in `test_components.py`, 1 in `test_tiny_e2e.py` |
| `test_model_accuracy[1-2048]` | TP 32, LNC 2, BF16, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (546.625 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no K over its bound, no argmax divergence. The aggregate σ-ratio is 0.8925 ≤ 1.0, so the σ-ratio rule passes the case as well; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (591.486 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound in all 4 rows, no K over its bound, no argmax divergence in any row. Aggregate σ-ratio 0.9000 ≤ 1.0, so the σ-ratio rule passes as well; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage (with `--port 8000`, the default), with `NEURON_LOGICAL_NC_CONFIG=2`, `VLLM_NEURON_BACKEND=neuron_native` and the three time limits, after `pip install --no-deps -e contrib/models/glm4_moe` (the entry point `glm4_moe_neuron.plugin:register` registers the model, and the server traces the model from the installed `glm4_moe_neuron` package) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of the outputs of prompts 2 and 3 and another continuation of prompt 1 (see Serve smoke) |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,455-token prompt (a synthetic ledger of 52 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,455 prompt tokens, within the 2,048-token prefill bucket, so one prefill step; 512 completion tokens (1,967 of the 2,048 positions), `finish_reason` `length`, 17.0 s |

The integration test took 1,138.99 s for both cases. The engine start of each
case took 319.79 s and 400.24 s, mostly graph compilation (318.48 s and
398.98 s). The server warmed up one prefill bucket (2,048 tokens, no KV
segments) and one decode bucket (batch 4), the two graphs of the `[4-2048]`
case, and the run used one local compile cache for all its steps; the engine
start of the server took 49.02 s (compilation 47.77 s).

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`' \nHmm, the user wants me to summarize a trade ledger by depo'`. The
completion says that the ledger has 52 records, names the 12 depots of the
prompt, and then lists the records depot by depot until the 512-token limit
(the request sets `ignore_eos`). The records that it quotes at its end, for
example `**Day 8:** Stored 522 units of tin (Two crates were damp).` under
Hanoi, are records of the prompt; the smoke itself does not check the
content.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0101 at token 12 | 0.0230 at token 12 | 0.0230 at token 12 | 0.0299 at token 1 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0235 at token 12 | 0.0237 at token 14 | 0.0265 at token 14 | 0.0298 at token 14 | none (max 0.0000) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0158 at row 2, token 12 | 0.0202 at row 3, token 9 | 0.0232 at row 2, token 9 | 0.0391 at row 3, token 9 | none in any row (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0226 at row 0, token 10 | 0.0226 at row 0, token 10 | 0.0295 at row 0, token 14 | 0.0301 at row 3, token 8 | none in any row (max 0.0000) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first), row = batch row of `[4-2048]`. Every generated token of every prompt
matched, with no top-K error over its bound and no argmax divergence: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 rows) in
`[4-2048]`. Before it compares, the validator removes a constant shift from
the Neuron logits (the intercept of a least-squares fit on the CPU BF16
logits); the largest shift was 0.031529 (prompt 1) and 0.029833 (prompt 2)
in `[1-2048]`, and 0.039364 and 0.026980 in `[4-2048]`.

The validator scores every token along the FP32 reference sequence, and it
prompts the engine again, with the FP32 tokens appended, after the first
token where the Neuron greedy token of any row differs from the FP32 token.
vLLM's progress bar shows one call for each prompt in both cases, and the
prompt tokens of each call (input tokens/s × time: 0.40 × 15.07 s and 0.78 ×
14.19 s in `[1-2048]`, that is 6 and 11 tokens; 0.43 × 55.22 s and 0.80 ×
54.86 s for 4 rows in `[4-2048]`, that is 24 and 44). So in every row the
Neuron greedy tokens equal the FP32 tokens from token 0 to token 14 (a
difference at the last token, 15, would not start another call), and the
Neuron argmax equals the CPU BF16 argmax at all 16 tokens. The FP32
reference continues the prompts with
`' blue because of a phenomenon called Rayleigh scattering. When sunlight, which is composed'`
and `' The printing press was invented by Johannes Gutenberg in the 1440s. It'`.

The 4 rows of a prompt in `[4-2048]` hold the same prompt and the same tokens
up to token 14, but they do not give the same logits: their maxima differ.

| `[4-2048]` prompt | Row | Max K5 | Max K50 | Max K1000 | Max All |
|---|---|---|---|---|---|
| 1/2 | 0 | 0.0075 | 0.0176 | 0.0230 | 0.0314 |
| 1/2 | 1 | 0.0096 | 0.0126 | 0.0165 | 0.0297 |
| 1/2 | 2 | 0.0158 | 0.0201 | 0.0232 | 0.0326 |
| 1/2 | 3 | 0.0101 | 0.0202 | 0.0217 | 0.0391 |
| 2/2 | 0 | 0.0226 | 0.0226 | 0.0295 | 0.0295 |
| 2/2 | 1 | 0.0168 | 0.0197 | 0.0252 | 0.0267 |
| 2/2 | 2 | 0.0125 | 0.0164 | 0.0274 | 0.0274 |
| 2/2 | 3 | 0.0110 | 0.0161 | 0.0257 | 0.0301 |

Generated token 0, which the prefill step scores, has the same error against
FP32 in row 0 of both cases (L-inf 0.0061 for prompt 1 and 0.0154 for
prompt 2); the tokens that a decode step scores do not, so the batch-4
decode graph does not give the logits of the batch-1 decode graph either.
Every row passes every bound.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio, the RMS of the Neuron error
against FP32 over the RMS of the CPU BF16 error, taken over every prompt, row
and generated token, is 0.8925 in `[1-2048]` and 0.9000 in `[4-2048]`. It is
at most 1.0, so the σ-ratio rule passes both cases as well. `agg_bc` is FAIL
in both: the cross-prompt Bhattacharyya coefficient (row 0 in `[4-2048]`) is
below 0.99 at 7 of the 16 generated tokens in `[1-2048]` (lowest 0.9050, at
token 12) and at 4 in `[4-2048]` (lowest 0.9506, at token 1). The test
asserts only `result.passed`; the per-prompt FP32 checks `pp_max_linf_1.5x`
and `pp_max_l2_1.5x`, which the log prints for information, are 2/2 in both
cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are row
0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0311 (token 1) | 0.0219 (token 12) | 0.70x | 0.0390 (token 7) | 0.0313 (token 9) | 0.80x |
| `[1-2048]` | 2/2 | 0.0279 (token 1) | 0.0257 (token 9) | 0.92x | 0.0360 (token 1) | 0.0321 (token 9) | 0.89x |
| `[4-2048]` | 1/2 | 0.0311 (token 1) | 0.0295 (token 9) | 0.95x | 0.0390 (token 7) | 0.0357 (token 9) | 0.92x |
| `[4-2048]` | 2/2 | 0.0279 (token 1) | 0.0239 (token 14) | 0.86x | 0.0360 (token 1) | 0.0274 (token 1) | 0.76x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It
holds for both prompts, in L-inf and in L2, in both cases. In `[4-2048]`,
`pp_static_0.03` is 0/2 and `pp_static_0.05` is 2/2, so the largest Neuron
L-inf error over the 4 rows is at least 0.03 and below 0.05 for each prompt,
above the row-0 values of the table; with `pp_max_linf_1.5x` 2/2 it is also
below 1.5 × the CPU BF16 maximum (0.0467 for prompt 1 and 0.0419 for prompt
2).

Token by token, the Neuron error against FP32 is 1.5 × the CPU BF16 error or
more at some tokens of each prompt, so `pp_tok_linf_1.5x` and
`pp_tok_l2_1.5x` are 0/2 in both cases. The largest ratios in `[1-2048]` are
3.14x in L-inf and 3.01x in L2, both at token 12 of prompt 1 (0.0219 against
0.0070, and 0.0261 against 0.0087); in row 0 of `[4-2048]` they are 1.74x in
L-inf and 1.87x in L2, both at token 0 of prompt 2 (0.0154 against 0.0088,
and 0.0181 against 0.0097). The other checks that the log prints for
information are `pp_max_linf_2.0x` and `pp_max_l2_2.0x` 2/2,
`pp_static_0.05` 2/2, `pp_static_0.03` 2/2 in `[1-2048]` and 0/2 in
`[4-2048]`, `pp_tok_linf_2.0x` and `pp_tok_l2_2.0x` 1/2, and, across
prompts, `agg_linf_1.2x` and `agg_l2_1.2x` FAIL in both cases, and
`agg_linf_1.5x` and `agg_l2_1.5x` FAIL in `[1-2048]` and PASS in
`[4-2048]`. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal, as the server
returned it. The smoke checks that each request returns a non-empty output;
it does not compare the text with a reference. Each request returned 32
completion tokens.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. It is one of the most famous cities in the world. Pa'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 1: \n        return n \n    else: \n        retur'` |

One more request sent all 3 prompts at `max_tokens` 16. For prompts 2 and 3
it returned a prefix of the outputs above, `' 6, 7, 8, 9, 10, '` and
`' \n    if n <= 1: \n        return n \n    else:'`. For prompt 1 it returned
`' Paris. The capital of France is Paris. The capital of France is Paris.'`,
which leaves the single-request output after `' Paris.'`: with greedy
sampling, the batch that the request ran in changed its tokens. No CPU
reference of the serve outputs was run.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `Glm4MoeForCausalLM` (the `architectures` field of the checkpoint) |
| Implementation | BF16, torch attention, router and MoE block; the module layout follows the plugin's Qwen3 model |
| Parallelism | TP 32 at LNC 2 on one `trn2.48xlarge`: 4 Q slots (96 heads padded to 128) and 1 KV head, 4 of the 128 routed experts and 7.03 GB (6.55 GiB) of weights per rank; the workers log 6.56 GiB of the 24 GiB of HBM of a rank in use |
| Context length | `--max-model-len 2048`; the integration test prompts have 6 and 11 tokens, plus 16 generated tokens; the long-prompt serve smoke has 1,455 prompt tokens and 512 generated tokens, with no accuracy check; the accuracy of longer contexts is untested |
| Prefill | One step per prompt (segmented prefill off), sequence parallel |
| Sampling | Greedy on-device sampling (`all_greedy`) |
| Registration | `pip install -e contrib/models/glm4_moe` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--tensor-parallel-size 32`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 32 at LNC 2 on one `trn2.48xlarge` is the tested setup. TP 8 and
  TP 16 on Neuron, LNC 1, expert parallelism outside the TP group, pipeline
  and data parallelism, and more than one node are untested. TP 8 runs end to
  end only in the CPU unit tests, on a tiny random-weight model.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Accuracy of prompts longer than the two short prompts of the integration
  test (6 and 11 tokens, each with 16 generated tokens) is untested. The
  long-prompt serve smoke (one 1,455-token prompt, 512 generated tokens)
  checks only the token counts and the finish reason, not the logits or the
  text. Model lengths other than 2,048, up to the 131,072 positions of the
  config, are untested.
- Batch sizes other than 1 and 4 in the logit test, and batches that hold
  different prompts, are untested on Neuron: the logit test puts the same
  prompt in every batch row, and the 3-prompt serve request is not compared
  with a reference. The rows of one decode batch do not give the same logits
  for the same input (see Logit validation), and the 3-prompt request
  changed the greedy output of one prompt (see Serve smoke).
- Chunked prefill with segmented prefill runs only in the CPU unit tests, at
  the attention-module level, not on Neuron.
- The offline `LLM(...)` example under Usage was not run as written. The
  `[4-2048]` case of the integration test builds `LLM(...)` with the same
  parallelism, length, batch and LNC arguments and the same buckets, but from
  a local snapshot of the pinned revision, with its own registration and the
  logit arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- Chat-template prompts and the chat endpoint are not exercised by any test.
- Not tested or not supported: quantization (refused), the FP8 KV cache,
  prefix caching, LoRA, the MTP layer and speculative decoding, non-greedy
  on-device sampling, asynchronous scheduling, and a dataset accuracy
  evaluation.
- Other `Glm4MoeForCausalLM` checkpoints are untested.
