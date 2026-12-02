# Glm4MoeLite (GLM-4.7-Flash)

Serve the GLM-4.7-Flash text model (`zai-org/GLM-4.7-Flash`, architecture
`Glm4MoeLiteForCausalLM`) with vLLM on AWS Trainium through the
`vllm-neuron` plugin. The implementation is in `src/`, and `src/README.md`
describes the architecture and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/glm4_moe_lite
```

The install makes `src/` importable as the `glm4_moe_lite_neuron` package and
adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`Glm4MoeLiteForCausalLM` in every vLLM process. `vllm serve` and `LLM(...)`
then find the architecture with no other setup.

vLLM ships its own `Glm4MoeLiteForCausalLM` class. The install replaces that
entry of vLLM's model registry with the Neuron class in this folder. The
Neuron class differs from vLLM's class in these ways:

- It keeps an expanded K/V cache (one K and one V head of 256 for each of the
  20 query heads), where vLLM's class keeps the compressed MLA latent. So it
  needs `VLLM_MLA_DISABLE=1`, which makes vLLM size the KV cache from the
  K/V heads. The factory stops an engine that sizes the cache for the latent.
- It runs the BF16 checkpoint only, with the default RoPE, and rejects
  quantized checkpoints.
- It supports tensor parallelism only: no pipeline parallelism, no expert
  parallelism and no LoRA.
- It does not load the multi-token prediction (MTP) layer of the checkpoint,
  so speculative decoding with vLLM's `Glm4MoeLiteMTPModel` draft is not
  supported.
- It needs `--max-num-batched-tokens` of at least `--max-model-len`, so that
  each prompt prefills in one step, and it does not support segmented
  prefill or prefix caching.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. It listens on port 8000, the default. The first start
compiles the Neuron graphs of 47 layers, which can take longer than the vLLM
defaults of 600 s for the engine start and 300 s for one model execution, so
the tested setup raises the time limits. It also sets `VLLM_MLA_DISABLE=1`
and the LNC degree in the environment, with the same value as
`logical_nc_config`, and the `neuron_native` backend (the default):

```bash
export VLLM_NEURON_BACKEND=neuron_native
export VLLM_MLA_DISABLE=1
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
vllm serve zai-org/GLM-4.7-Flash \
    --host 127.0.0.1 \
    --revision 7dd20894a642a0aa287e9827cb1a1f7f91386b67 \
    --tensor-parallel-size 4 \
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
        "model": "zai-org/GLM-4.7-Flash",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--tensor-parallel-size 4` at LNC 2 uses 4 of the 64 logical NeuronCores
  of a `trn2.48xlarge` (8 physical NeuronCores, 24 GiB of HBM per rank). The
  20 heads give 5 heads on each rank, and the 64 experts are on every rank
  with the expert intermediate size of 1,536 split into 384 per rank. The
  workers log 14.14 GiB of model weights per rank. The model builds only at
  TP 1, 2 and 4, the degrees that divide the 20 heads and the 1,536-wide
  experts.
- `"logical_nc_config": 2` runs the server at LNC 2. At the 0.32.0.1.3.0
  default, LNC 1, a rank has 12 GiB of HBM, less than the weights of a rank
  at TP 4. LNC 1 is untested.
- `VLLM_MLA_DISABLE=1` is required (see above).
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. The logits are validated for two short prompts (see
  Testing). Accuracy at longer prompts, up to the 2,048-token model length,
  is untested. The checkpoint's `max_position_embeddings` is 202,752; model
  lengths above 2,048 are untested.
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[4]` limit
  the compile to one prefill graph and one decode graph. A shorter prompt
  pads to the 2,048-token prefill graph, and a single request runs in the
  batch-4 decode graph.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`
  are the tested settings. `all_greedy` makes every request greedy, whatever
  its `temperature`. Sampled decoding (without `all_greedy`) is untested.
- `--no-enable-prefix-caching`: vLLM Neuron 0.32.0.1.3.0 refuses prefix
  caching without segmented prefill, which this model does not support.

### Offline inference with the Python API

```python
import os

# Size the KV cache from the K/V heads, not from the MLA latent.
os.environ["VLLM_MLA_DISABLE"] = "1"

from vllm import LLM, SamplingParams

llm = LLM(
    model="zai-org/GLM-4.7-Flash",
    revision="7dd20894a642a0aa287e9827cb1a1f7f91386b67",
    tensor_parallel_size=4,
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

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 4, LNC 2) | Not tested |

The Trn2 cell is the configuration of the integration test and the serve
command, which passed on vLLM Neuron 0.32.0.1.3.0 (see the validation
report). The code in this folder has run on 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/zai-org/GLM-4.7-Flash>, revision
  `7dd20894a642a0aa287e9827cb1a1f7f91386b67`. The integration test pins this
  revision (set `GLM4_MOE_LITE_CHECKPOINT_PATH` to a local snapshot of it to
  skip the download). The checkpoint license is MIT.

Other checkpoints with the `Glm4MoeLiteForCausalLM` architecture were not
run. The factory rejects a checkpoint that is not BF16, a quantized
checkpoint, and a config with `q_lora_rank` unset, `attention_bias=True`, a
RoPE type other than `default`, `n_group` different from `topk_group`, a
`topk_method` other than `noaux_tc`, or a `hidden_act` other than `silu`. The
config rejects an `mlp_layer_types` list that is not dense layers followed by
sparse layers. The model rejects a tensor-parallel degree that does not
divide the heads, the vocabulary or the MLP and expert intermediate sizes, and
a Q/K head dimension that differs from the V head dimension.

## Testing

Collect one contrib model for each pytest run: every contrib folder has a
`test/integration/test_model.py`, so a run over several folders needs
`--import-mode=importlib`.

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 4 at LNC 2). The HuggingFace reference (the transformers
`Glm4MoeLiteForCausalLM`) runs on the host CPU in FP32 and in BF16. Set
`VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits between runs, and
`GLM4_MOE_LITE_CHECKPOINT_PATH` to a local snapshot of the pinned revision.
The test sets `VLLM_MLA_DISABLE=1` and `logical_nc_config` 2 itself; set
`NEURON_LOGICAL_NC_CONFIG=2` and the time limits of the serve command as well:

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 \
    pytest contrib/models/glm4_moe_lite/test/integration/test_model.py \
    -v -s --timeout=14400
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
tolerance map (K5 0.03, K50 0.05, K1000 0.08, All 0.09, atol 1e-5). The test
asserts `result.passed`: every prompt passes its two-way check against the
tolerance map, or the aggregate sigma ratio is at most 1.0, or the aggregate
Bhattacharyya check passes. The model has no sliding window, chunked
attention or position-dependent bias, so the test has no long-prompt case.
Logit accuracy at prompts longer than the two short prompts is untested.

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no GLM-4.7-Flash weights:

- `test_loading.py` (34 tests): the entry point and the registration
  contract, the config mapping (from a dict, a file and a transformers
  config), the factory and engine-setting rejections, the 47-layer model at
  TP 4 on the meta device (shapes, KV spec, and weight mappings against the
  tensor names of the published checkpoint layout, 9,491 tensors without the
  MTP layer), the attention, expert
  and router weight loaders, and the RoPE row permutation and RoPE tables
  against transformers.
- `test_components.py` (22 tests): the MLA attention (prefill, then decode
  steps on the paged KV cache), the MoE block in prefill and decode, the
  dense MLP and the `noaux_tc` routing against the transformers modules; the
  KV write with a padding slot (-1); the kernel gates; and the decode
  attention, router logits and d-tiled `attention_cte` kernels on the NKI CPU
  simulator at the LNC 1 and LNC 2 launch grids, against their PyTorch paths.
- `test_tiny_e2e.py` (6 tests): a random-weight tiny checkpoint (two layers,
  256-dim MLA heads, 8 experts that every token selects) loaded through the
  factory and
  `load_weights` at TP 2 with `MPExecutor` (prefill and decode logits against
  transformers); served through vLLM in CPU mode at TP 2 and LNC 2 at batch 1
  and batch 2, once with the PyTorch paths and once with the NKI kernels on
  the simulator, with the logits checked against transformers in FP32 and
  BF16; and the factory stopping an engine that would split a prompt.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/glm4_moe_lite/test/unit/ -v --timeout=1800
```

The NKI CPU simulator checks that the kernel calls of the model run and give
the values of their PyTorch paths on CPU. It does not measure device
numerics or performance.

### Optional: module tests

This folder has no module tests. The unit tests check the components on CPU,
and the integration test checks the assembled model on device.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code in this folder
on one `trn2.48xlarge`, at TP 4 and LNC 2: the CPU unit tests, the
integration test, then the serve command under Usage with the requests
described below. The folder at this revision differs from that run only in
this report, the feature-status card in `src/README.md` and one code comment
in `src/model.py`.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint: [zai-org/GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash)
at revision `7dd20894a642a0aa287e9827cb1a1f7f91386b67`, the revision that the
tests pin. The integration test read a local snapshot of that revision
through `GLM4_MOE_LITE_CHECKPOINT_PATH`. The server read the Hub id with
`--revision 7dd20894a642a0aa287e9827cb1a1f7f91386b67`.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance. The
integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=2` in the
environment and set `"logical_nc_config": 2`. Every worker logs that it
compiles at logical NC config 2, logs
`Neuron HBM: 14.15 GiB used, 9.85 GiB free (trn2, LNC 2)`, and sizes the KV
cache from 24.00 GiB of HBM per logical NeuronCore and 14.14 GiB of model
weights per rank. TP 4 uses 4 of the 64 logical NeuronCores of the
instance (8 physical NeuronCores). vLLM logs a KV cache of 29,536 tokens in
both integration cases and in the server. The integration test and the
server ran with `VLLM_NEURON_BACKEND=neuron_native` (the default route),
`VLLM_MLA_DISABLE=1` and the three time limits under Usage, and pytest with
`--timeout=21600`. The first case computed the HuggingFace FP32 and BF16
references on the host CPU (in 43.28 s), and the second case read them back
from the golden cache.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (no `VLLM_NEURON_BACKEND`, so the default `neuron_native` route) | 62 passed, 0 failed, 0 skipped (28.38 s): 34 in `test_loading.py`, 22 in `test_components.py`, 6 in `test_tiny_e2e.py` |
| `test_model_accuracy[1-2048]` | TP 4, LNC 2, BF16, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (383.559 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no K over its bound. Two argmax divergences (prompt 1, generated tokens 1 and 8), each with a Neuron logit gap of 0.0000, within the 1-ULP bound. The aggregate σ-ratio is 1.5501 > 1.0, so the σ-ratio rule does not pass the case; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 1/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (691.778 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no K over its bound. Argmax divergences at generated tokens 1, 8 and 11 of prompt 1 and at token 15 of prompt 2, in each of the 4 rows, every gap 0.0000, within the 1-ULP bound. Aggregate σ-ratio 1.5010 > 1.0; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 1/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage (with `--port 8000`, the default), with `NEURON_LOGICAL_NC_CONFIG=2`, `VLLM_NEURON_BACKEND=neuron_native`, `VLLM_MLA_DISABLE=1` and the three time limits, after `pip install --no-deps -e contrib/models/glm4_moe_lite` (the entry point `glm4_moe_lite_neuron.plugin:register` registers the model, and the server traces the model from the installed `glm4_moe_lite_neuron` package) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,455-token prompt (a synthetic ledger of 52 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,455 prompt tokens, within the 2,048-token prefill bucket, so one prefill step; 512 completion tokens (1,967 of the 2,048 positions), `finish_reason` `length`, 17.1 s |

The integration test took 1,076.23 s for both cases. The engine start of each
case took 227.31 s and 288.94 s, mostly graph compilation (225.43 s and
287.13 s). The server warmed up one prefill bucket (2,048 tokens, no KV
segments) and one decode bucket (batch 4), and its engine start took 188.18
s (compilation 186.38 s).

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`' Here is a detailed report summarizing the ledger records by'`. The
completion then lists records depot by depot under headings such as
`**Depot in Quito**` until the 512-token limit (the request sets
`ignore_eos`); the smoke does not check the content against the prompt.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0092 at token 4 | 0.0092 at token 4 | 0.0134 at token 3 | 0.0146 at token 4 | 0.0000 (two divergences, at tokens 1 and 8) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0260 at token 14 | 0.0405 at token 14 | 0.0453 at token 14 | 0.0501 at token 14 | none (max 0.0000) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0080 at token 2 | 0.0108 at token 3 | 0.0133 at token 6 | 0.0133 at token 6 | 0.0000 (three divergences in each of the 4 rows, at tokens 1, 8 and 11) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0200 at token 14 | 0.0344 at token 14 | 0.0441 at token 14 | 0.0441 at token 14 | 0.0000 (one divergence in each of the 4 rows, at token 15) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed, the divergent ones as
acceptable divergences: 16 per prompt in `[1-2048]` and 64 per prompt (16 in
each of 4 batch rows) in `[4-2048]`. In `[4-2048]` the 4 rows of each prompt
have the same maxima, and the table gives row 0. Before it compares, the
validator removes a constant shift from the Neuron logits (the intercept of
a least-squares fit on the CPU BF16 logits); the largest shift was 1.537963
(prompt 1) and 5.187990 (prompt 2) in `[1-2048]`, and 1.384531 and 4.565489
in `[4-2048]`. The FP32 reference continues the prompts with
`' blue because of Rayleigh scattering. The sun emits light of all wavelengths, but'`
and `' The printing press was invented by Johannes Gutenberg in the mid-15th century.'`.

At each divergence, the token that Neuron picked greedily is not the argmax
of the CPU BF16 reference. The validator measures the gap between Neuron's
logits for the two tokens, and a gap passes when it is at most 1 BF16 ULP of
the larger of the two logits. Every gap is 0.0000, so at every divergence the
two tokens tie in Neuron's BF16 logits. The validator scores every token
along the FP32 reference sequence and prompts the engine again, with the
FP32 tokens appended, after the first token where the Neuron greedy token of
any row differs from the FP32 token. vLLM's progress bar gives the prompt
tokens of each call (input tokens/s × time). For prompt 1, `[1-2048]` made 4
calls with 6, 8, 15 and 16 prompt tokens (0.39 tokens/s over 15.25 s, 0.56
over 14.38 s, 1.01 over 14.88 s and 1.11 over 14.43 s), and `[4-2048]` made 5
calls with 24, 32, 60, 64 and 72 prompt tokens for 4 rows, that is 6, 8, 15,
16 and 18 per row (0.42 over 57.06 s, 0.53 over 59.98 s, 1.04 over 57.69 s,
1.06 over 60.54 s and 1.16 over 62.28 s). So the Neuron greedy tokens differ
from the FP32 tokens at generated tokens 1, 8 and 9 in `[1-2048]`, and at
tokens 1, 8, 9 and 11 (in at least one row) in `[4-2048]`, where the FP32
reference picks `' because'` (id 1576), `' sun'` (7015), `' emits'` (72220)
and `' of'` (315). At token 9 the validator reports no divergence, so Neuron
picked the CPU BF16 argmax there, and both differ from the FP32 token. At
tokens 1 and 8, and at token 11 of `[4-2048]`, Neuron picked neither the
FP32 token nor the CPU BF16 argmax. For prompt 2 both cases made one call
(11 prompt tokens per row: 0.74 tokens/s over 14.79 s, and 0.76 over 57.94 s
for 4 rows), so the Neuron greedy tokens equal the FP32 tokens from token 0 to token 14 in every row (a
difference at the last token, 15, would not start another call). In
`[4-2048]` Neuron's token 15 of prompt 2 is not the CPU BF16 argmax; the FP32
reference picks `'.'` (id 13) there. The log prints the gap but not the
token ids that Neuron and the CPU BF16 reference picked, or the FP32 and CPU
BF16 logits of the competing tokens, so it does not show the BF16 ULP at
these points.

`[4-2048]` has more divergences than `[1-2048]` (3 and 1 per row, against 2
and 0), so its counts are not 4 × those of `[1-2048]`. The generated tokens
that a prefill step scores (the first token of each call: tokens 0, 2, 9 and
10 of prompt 1, and token 0 of prompt 2) have the same error against FP32 in
both cases; the tokens that a decode step scores do not, so the batch-4
decode graph does not give the logits of the batch-1 decode graph.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio, the RMS of the Neuron error
against FP32 over the RMS of the CPU BF16 error, is 1.5501 in `[1-2048]` and
1.5010 in `[4-2048]`. It is above 1.0, so the σ-ratio rule does not pass
either case. `agg_bc` is FAIL in both: the cross-prompt Bhattacharyya
coefficient (row 0 in `[4-2048]`) is below 0.99 at all 16 generated tokens
(highest 0.9658 and 0.9509, both at token 9). The test asserts only
`result.passed`; the per-prompt FP32 checks `pp_max_linf_1.5x` and
`pp_max_l2_1.5x`, which the log prints for information, are 2/2 and 1/2 in
both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are row
0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0181 (token 15) | 0.0180 (token 2) | 0.99x | 0.0142 (token 15) | 0.0185 (token 15) | 1.30x |
| `[1-2048]` | 2/2 | 0.0493 (token 14) | 0.0566 (token 14) | 1.15x | 0.0374 (token 14) | 0.0695 (token 14) | 1.86x |
| `[4-2048]` | 1/2 | 0.0181 (token 15) | 0.0180 (token 2) | 0.99x | 0.0142 (token 15) | 0.0175 (token 2) | 1.23x |
| `[4-2048]` | 2/2 | 0.0493 (token 14) | 0.0547 (token 14) | 1.11x | 0.0374 (token 14) | 0.0659 (token 14) | 1.76x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It
holds for both prompts in L-inf in both cases, and in L2 for prompt 1 only:
the largest Neuron L2 error of prompt 2 is 1.86x the largest CPU BF16 one in
`[1-2048]` and 1.76x in row 0 of `[4-2048]`. The test does not assert
`PER_PROMPT_CHECKS`, because both cases pass on the per-prompt two-way check.

Token by token, the Neuron error against FP32 is 1.5 × the CPU BF16 error or
more at some tokens of each prompt, in L-inf and in L2, so `pp_tok_linf_1.5x`
and `pp_tok_l2_1.5x` are 0/2 in both cases. The largest ratios are 2.23x in
L-inf and 3.38x in L2, both at token 6 of prompt 2 in `[1-2048]` (0.0163
against 0.0073, and 0.0126 against 0.0037); in row 0 of `[4-2048]` they are
1.78x and 2.86x, both at token 11 of prompt 2. The other checks that the log
prints for information are `pp_max_linf_2.0x` and `pp_max_l2_2.0x` 2/2,
`pp_static_0.03` and `pp_static_0.05` 1/2 (prompt 2 reaches 0.0566 in
`[1-2048]` and 0.0547 in `[4-2048]`), `pp_tok_linf_2.0x` 1/2 in `[1-2048]`
and 2/2 in `[4-2048]`, `pp_tok_l2_2.0x` 0/2, and, across prompts,
`agg_linf_1.2x`, `agg_linf_1.5x`, `agg_l2_1.2x` and `agg_l2_1.5x` FAIL. The
test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal, as the server
returned it. The smoke checks that each request returns a non-empty output;
it does not compare the text with a reference. Each request returned 32
completion tokens.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. It is located in the north-central part of the count'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `` " \n    if n <= `\n\nI'll complete the code and explain the Fibo" `` |

The third output leaves the code after `if n <=`, writes a backtick and goes
on in prose; no CPU reference of this output was run. One more request sent
all 3 prompts at `max_tokens` 16. It returned a prefix of each output above:
`' Paris. It is located in the north-central part of the country. Paris is'`,
`' 6, 7, 8, 9, 10, '` and
`` " \n    if n <= `\n\nI'll complete the code and explain the Fibonacci" ``.

### Model configuration

The architecture class is `Glm4MoeLiteForCausalLM` (`src/factory.py`
validates the config and the engine settings and selects `src/model.py`).
The attention shards the 20 heads over the 4 ranks, 5 each, with an expanded
K/V cache of 5 heads of 256 on each rank. The MoE layers keep all 64 experts
on every rank and split the expert intermediate size. The router computes its
logits in FP32. The prefill attention runs the nkilib `attention_cte` kernel
with a 256-dim head, and the decode attention runs the
`block_kv_decode_attention` kernel in `src/kernels/`.

### Exceptions

Not tested or not supported:

- TP degrees other than 4 on Neuron (the model builds only at TP 1, 2 and 4;
  TP 1 and TP 2 run only in the CPU unit tests), LNC 1, expert parallelism,
  pipeline and data parallelism, more than one node, Trn3, and vLLM Neuron
  versions other than 0.32.0.1.3.0.
- Accuracy of prompts longer than the two short prompts of the integration
  test (6 and 11 tokens, each with 16 generated tokens). The long-prompt
  serve smoke (one 1,455-token prompt, 512 generated tokens) checks only the
  token counts and the finish reason, not the logits or the text. Model
  lengths other than 2,048, up to the 202,752-token `max_position_embeddings`
  of the checkpoint, are untested.
- Batch sizes other than 1 and 4 in the logit test, and batches that hold
  different prompts: the logit test puts the same prompt in every batch row,
  and the 3-prompt serve request is not compared with a reference.
- Quantization (refused) and the FP8 KV cache (untested; the decode attention
  kernel takes a BF16 cache only).
- Prefix caching, chunked and segmented prefill (not supported: the factory
  refuses `kv_segment_size_buckets` and a `--max-num-batched-tokens` below
  `--max-model-len`).
- The MLA latent KV cache (serving needs `VLLM_MLA_DISABLE=1`), the MTP layer
  and speculative decoding, LoRA and prompt embeddings (not supported).
- Non-greedy on-device sampling and asynchronous scheduling.
- The offline `LLM(...)` example under Usage was not run as written. The
  `[4-2048]` case of the integration test builds `LLM(...)` with the same
  parallelism, length, batch and LNC arguments and the same buckets, but
  from a local snapshot of the pinned revision, with its own registration and
  the logit arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- Chat-template prompts. The tests and the serve smoke send plain-text
  prompts.
- Dataset evaluation (for example GSM8K or MMLU), latency and throughput.
- Other checkpoints of the architecture.
