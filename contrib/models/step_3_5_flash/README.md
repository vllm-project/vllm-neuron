# Step-3.5-Flash (stepfun-ai/Step-3.5-Flash)

Serve the Step-3.5-Flash text model (`stepfun-ai/Step-3.5-Flash`, architecture
`Step3p5ForCausalLM`) with vLLM on AWS Trainium through the `vllm-neuron`
plugin. The implementation is in `src/`, and `src/README.md` describes the
architecture, the parallel layout, the kernels and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/step_3_5_flash
```

The install makes `src/` importable as the `step_3_5_flash_neuron` package and
adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`Step3p5ForCausalLM` in every vLLM process. `vllm serve` and `LLM(...)` then
find the architecture with no other setup.
`pip uninstall vllm-neuron-contrib-step-3-5-flash` removes the registration.

vLLM 0.32.0 ships its own `Step3p5ForCausalLM`. The install replaces that
registry entry with the Neuron class in this folder, which differs from
vLLM's class in these ways:

- It runs the BF16 checkpoint in BF16 only and rejects quantized checkpoints.
- It runs tensor parallelism with expert parallelism on one node and needs
  `--enable-expert-parallel` with an explicit `ep_degree` (see below).
- It does not use the multi-token prediction (MTP) layers of the checkpoint,
  and it has no speculative decoding, no LoRA and no `inputs_embeds` input.
- The sliding-window layers keep a full-length KV cache; the attention applies
  the 512-token window in its masks.
- The prefill token bucket must be a multiple of the TP degree and larger
  than it (2,048 at TP 64), and the decode context length (the block-table
  width times the KV block size) must be a multiple of 128.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host; it listens on port 8000. The first start loads about
400 GB of BF16 weights and compiles the Neuron graphs, which takes longer than
the vLLM default of 600 s, so the tested setup raises the time limits and sets
the LNC degree in the environment as well:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=14400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve stepfun-ai/Step-3.5-Flash \
    --host 127.0.0.1 \
    --revision ab446a3de5e171ea341227e24bb1f090e1b771f7 \
    --tensor-parallel-size 64 \
    --enable-expert-parallel \
    --dtype bfloat16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"ep_degree": 16, "on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "stepfun-ai/Step-3.5-Flash",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--tensor-parallel-size 64` at LNC 2 uses all 64 logical NeuronCores of a
  `trn2.48xlarge`. The checkpoint has 64 Q heads in its 12 full-attention
  layers, 96 Q heads in its 33 sliding-window layers and 8 KV heads;
  `num_attention_heads` (64) divides by 64, so vLLM accepts the TP degree.
- `--enable-expert-parallel` with `"ep_degree": 16` splits the 64 ranks into
  16 EP rows of 4 ranks. Each row holds a copy of the attention, the dense MLP
  and the shared expert, sharded over its 4 ranks (16 or 24 Q heads and 2 KV
  heads per rank), and 18 of the 288 routed experts, with the expert
  intermediate size split over the 4 ranks. Without `ep_degree` the plugin
  sets it to the TP degree, and the model rejects 288 experts over 64 rows.
- `"logical_nc_config": 2` gives each rank 24 GiB of HBM; the workers log
  8.36 GiB of model weights per rank. At LNC 1, the default of vLLM Neuron
  0.32.0.1.3.0, the plugin runs the prefill MoE kernel in its torch fallback;
  LNC 1 is untested.
- `--dtype bfloat16`: the model computes in BF16, with the norms, the
  attention-gate sigmoid and the router in FP32. The router precision follows
  the checkpoint config (`need_fp32_gate`) and its own modeling code.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. Logits are validated up to a 718-token prompt (see
  Testing); longer prompts and model lengths above 2,048 (the checkpoint
  config allows 262,144) are untested.
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[1, 4]` limit
  the compile to one prefill graph and two decode graphs.
- `all_greedy` makes every request greedy, whatever its `temperature`.
  Sampled decoding, asynchronous scheduling and prefix caching are untested.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="stepfun-ai/Step-3.5-Flash",
    revision="ab446a3de5e171ea341227e24bb1f090e1b771f7",
    tensor_parallel_size=64,
    enable_expert_parallel=True,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "ep_degree": 16,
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

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 64, EP 16, LNC 2) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/stepfun-ai/Step-3.5-Flash>, revision
  `ab446a3de5e171ea341227e24bb1f090e1b771f7`, which the tests pin (set
  `STEP3P5_CHECKPOINT_DIR` to a local snapshot of it to skip the download).
  BF16 weights, about 400 GB with the MTP layers. The Hub lists its license
  as Apache-2.0.

Other `Step3p5ForCausalLM` checkpoints were not run. The factory rejects a
`quantization_config`, a `quantization` other than `"bf16"` in
`neuron_config`, a model dtype other than BF16, attention sinks
(`sink: true`), a config without the head-wise attention gate, a router
activation other than sigmoid, and tied embeddings. The model rejects a
layout whose `tp_sub` does not divide the Q and KV head counts, an
`ep_degree` that does not divide the expert count or is not a power of 2,
speculative decoding and `inputs_embeds`.

## Testing

Run each command from the repository root. Every contrib folder has a
`test/integration/test_model.py`, so collect one model folder for each pytest
run (or pass `--import-mode=importlib`).

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge` and
sets TP 64, `ep_degree` 16 and `logical_nc_config` 2 itself:

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=14400 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
    pytest contrib/models/step_3_5_flash/test/integration/test_model.py \
    -v -s --timeout=28800
```

transformers has the text model of this checkpoint (`Step3p7TextModel`) but
no causal LM class for it, so `test/helpers/reference.py` builds the text
model with eager attention, loads the checkpoint into it and adds the untied
`lm_head`; the remote code of the checkpoint is not used. The router weight
and bias stay in FP32 in both reference passes, as `need_fp32_gate` specifies.
The reference runs on the host CPU: the FP32 pass needs about 790 GB of host
memory, and the BF16 pass runs after it frees that memory. Set
`VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits between runs.

The test does not need the `pip install`: it registers the factory from the
test process, and vLLM's engine-core and worker processes inherit that
registration through the default `fork` start method. It fails early when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1 and batch 4, 2,048-token model length).
Each case validates 16 decoded tokens for three prompts:
`"The color of the sky is"`,
`"A short summary of the history of the printing press:"`, and a 718-token
prose prompt (`LONG_PROMPT`; the test checks that it has 650 to 800 tokens).
33 of the 45 layers use a 512-token sliding window, which only the long
prompt crosses, in the prefill and in every decode step. The test uses the
template tolerance map (K5 0.03, K50 0.05, K1000 0.08, All 0.09, atol 1e-5)
and asserts `result.passed`: every prompt passes its two-way check against
the tolerance map, or the aggregate sigma ratio is at most 1.0, or the
aggregate Bhattacharyya check passes. The cases pass on the aggregate sigma
ratio, so the test also asserts `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for
every prompt: the largest Neuron error of each prompt against FP32 is at most
1.5x that of the CPU BF16 reference.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware and no Step-3.5-Flash weights. The tests
rebuild the published `config.json` (`test/helpers/tiny.py`) and write a
seeded 5-layer checkpoint in the layout of the published one: two
full-attention layers with partial RoPE and llama3 scaling, three
sliding-window layers with a 16-token window and 12 Q heads, two dense layers,
three MoE layers with stacked expert tensors, a BF16 router weight and an FP32
router bias, SwiGLU clamps, and one MTP layer. The 23 tests give 23 passed,
0 failed, 0 skipped on vLLM Neuron 0.32.0.1.3.0:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/step_3_5_flash/test/unit/ -v
```

- `test_registration.py` (4 tests): the entry point, the lazy `register()`,
  the factory guards, and the imports of `src/` (shared plugin modules only).
- `test_config.py` (5 tests): the published config in its raw, vLLM and
  transformers forms, layer by layer against the transformers modules, and
  the TP 64 / EP 16 split of heads, KV heads, experts and vocabulary.
- `test_components.py` (11 tests): the zero-centered RMSNorm, the permuted
  full-head RoPE against the transformers partial RoPE, the router, the
  SwiGLU clamps in the transformers form and in the gate-before-silu form of
  the MoE kernels, the clamped shared expert, the weight loaders for ranks of
  the TP 64 / EP 16 layout, and the checkpoint key mappings.
- `test_reference.py` (2 tests): the HF reference loader of the integration
  test on the tiny checkpoint, and the plugin's three-way golden generation
  with it, whose KV-cache decode past the sliding window matches a full
  forward.
- `test_tiny_engine.py` (1 test): the tiny checkpoint through vLLM's
  `LLM(...)` at TP 4 with `ep_degree` 2 (2 KV heads per rank, as at TP 64):
  registration, `load_weights`, sequence-parallel prefill, batched decode past
  the window, greedy on-device sampling and raw logits, against the
  transformers model in FP32 and BF16 for two prompts of 40 and 29 tokens.

CPU mode runs the PyTorch fallbacks of the NF ops, so the unit tests check the
model code, the checkpoint layout and the TP and EP collectives, not the NKI
kernels.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name
`contrib_step_3_5_flash_src` (and `test/helpers/` under
`contrib_step_3_5_flash_test`), so the folder keeps working when it is copied
into an application. `test/conftest.py` shuts down the plugin's worker pool at
the end of the session.

### Optional: module tests

This folder has no `test/module/` tests; `test_components.py` checks the
components against the transformers modules on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

All results come from one run on one `trn2.48xlarge`: the unit tests, the
integration test, then the serve command under Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2`) | 64, with EP 16 (`enable_expert_parallel`, `ep_degree` 16) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has NKI 0.8.0+44686950052.g5b291982 and libtorch-neuronx-lite
2.13.0.1.0.4452+284c23a0. The checkpoint is `stepfun-ai/Step-3.5-Flash` at
revision `ab446a3de5e171ea341227e24bb1f090e1b771f7`: the integration test read
a local snapshot of it through `STEP3P5_CHECKPOINT_DIR`, and the server loaded
it by its Hub id with `--revision`. The integration test loaded the FP32 and
CPU BF16 reference logits from `VLLM_NEURON_GOLDEN_CACHE_DIR`, so the case
times do not include the CPU reference passes. The workers log 24.00 GiB of
HBM per logical NeuronCore and 8.36 GiB of model weights per rank.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` | 23 passed, 0 failed, 0 skipped (103.93 s) |
| `test_model_accuracy[1-2048]` | TP 64 with EP 16, LNC 2, BF16, batch 1, model length 2,048, single-step prefill, 3 prompts (7, 12 and 718 tokens) × 16 greedy tokens | PASSED (699.816 s) on the aggregate σ-ratio, 0.8733 ≤ 1.0, with `pp_max_linf_1.5x` and `pp_max_l2_1.5x` 3/3. Prompts 1 and 2 pass the two-way check; prompt 3 is over K5 and K50 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (846.853 s) on the aggregate σ-ratio, 0.8953 ≤ 1.0, with `pp_max_linf_1.5x` and `pp_max_l2_1.5x` 3/3. Prompts 1 and 2 pass the two-way check; prompt 3 is over K5 |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/step_3_5_flash` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, one 1,452-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 512 completion tokens (1,964 of the 2,048 positions), `finish_reason` `length`, 23.4 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0231 at token 12 | 0.0264 at token 12 | 0.0376 at token 1 | 0.0536 at token 13 | 0.0000 (none) |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0104 at token 0 | 0.0209 at token 0 | 0.0286 at token 0 | 0.0345 at token 0 | 0.0000 (token 6) |
| `[1-2048]` | 3/3, `LONG_PROMPT` (718 tokens) | FAILED | 0.0324 at token 1 (> 0.03) | 0.0509 at token 7 (> 0.05) | 0.0573 at token 7 | 0.0604 at token 0 | 0.0000 (none) |
| `[4-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0235 at token 12 | 0.0332 at token 12 | 0.0372 at token 1 | 0.0467 at token 4 | 0.0000 (none) |
| `[4-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0126 at token 14 | 0.0209 at token 0 | 0.0286 at token 0 | 0.0345 at token 0 | 0.0000 (token 6) |
| `[4-2048]` | 3/3, `LONG_PROMPT` (718 tokens) | FAILED | 0.0322 at token 1 (> 0.03) | 0.0420 at token 0 | 0.0526 at token 0 | 0.0604 at token 0 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token is the generated token (0 is the
first). The 4 rows of `[4-2048]` give the same maxima. At generated token 6 of
prompt 2, in both cases and in every row, the Neuron greedy token differs from
the reference token, and Neuron gives the two tokens the same logit (Δ 0.0000,
within the 1-ULP bound); the validation continues with the reference token.

Error against the FP32 reference, max over the 16 generated tokens (the log
prints batch row 0):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.0512 (token 13) | 0.0619 (token 13) | 1.21x | 0.0450 (token 7) | 0.0533 (token 12) | 1.18x |
| `[1-2048]` | 2/3 | 0.0359 (token 0) | 0.0273 (token 0) | 0.76x | 0.0278 (token 6) | 0.0211 (token 6) | 0.76x |
| `[1-2048]` | 3/3 | 0.0728 (token 0) | 0.0524 (token 0) | 0.72x | 0.0725 (token 0) | 0.0505 (token 0) | 0.70x |
| `[4-2048]` | 1/3 | 0.0512 (token 13) | 0.0577 (token 13) | 1.13x | 0.0450 (token 7) | 0.0497 (token 12) | 1.10x |
| `[4-2048]` | 2/3 | 0.0359 (token 0) | 0.0291 (token 1) | 0.81x | 0.0278 (token 6) | 0.0263 (token 12) | 0.95x |
| `[4-2048]` | 3/3 | 0.0728 (token 0) | 0.0524 (token 0) | 0.72x | 0.0725 (token 0) | 0.0505 (token 0) | 0.70x |

Both cases pass `result.passed` on the aggregate σ-ratio, 0.8733
(`[1-2048]`) and 0.8953 (`[4-2048]`), ≤ 1.0: prompt 3 fails its two-way check
against `TOL_MAP`, and `agg_bc` fails. The asserted per-prompt checks
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` pass for 3 of 3 prompts in both
cases, and for prompt 3 the largest Neuron error is below that of the CPU
BF16 reference (0.72x L-inf, 0.70x L2).
Other informational checks, both cases: `pp_max_linf_2.0x` and
`pp_max_l2_2.0x` 3/3; `pp_static_0.03` and `pp_static_0.05` 1/3;
`agg_linf_1.5x` and `agg_l2_1.5x` pass; `agg_linf_1.2x` and `agg_l2_1.2x`
fail.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt.
First 60 characters of each output, as a Python string literal:

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of Germany is Berlin. The capital of Ita'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `'\r\n    if n <= 0:\r\n        return 0\r\n    elif n == 1:\r\n      '` |

One request with all 3 prompts at `max_tokens` 16 returned a prefix of the
first two outputs. For `def fibonacci(n):` it returned
`'\r\n    if n <= 0:\r\n        return "Invalid input'`, which departs from the
single-prompt output after `return`.

The long-prompt smoke checks only the prompt length, the completion length and
the finish reason; its output is not compared with a reference.

### Exceptions

- **Parallel layouts:** only TP 64 with EP 16 at LNC 2 on one node ran on
  device. TP 4 with `ep_degree` 2 runs only in the CPU unit tests, on a tiny
  checkpoint. Other TP degrees and `ep_degree` values, LNC 1 and more than one
  node are untested.
- **Context:** every run used a 2,048-token model length; the checkpoint
  config allows 262,144. Logits are validated for two short prompts and one
  718-token prompt. Logit accuracy at longer prompts and model lengths above
  2,048 is untested; the 1,452-token serve smoke checks lengths only.
- **Prefix caching, chunked and segmented prefill:** untested. Every run sets
  `--max-num-batched-tokens` equal to `--max-model-len`, so each prompt
  prefills in one step.
- **Batch sizes:** the logit test runs batch 1 and batch 4 only.
- **Quantization:** BF16 checkpoint only; the factory rejects quantized
  checkpoints. The FP8 KV cache is untested.
- **Sampling and scheduling:** sampled (non-greedy) on-device sampling and
  asynchronous scheduling are untested.
- **Not supported:** the MTP layers and speculative decoding (rejected), LoRA
  and `inputs_embeds`.
- **Offline example:** the `LLM(...)` example under Usage was not run as
  written. The integration test uses the same parallelism, length, prefill and
  LNC arguments, with its own registration, decode buckets and logit-capture
  settings.
- **Other checkpoints, Trn3, other SDK and plugin versions:** untested.
- **No dataset evaluation and no performance figures.**
