# MiniMax-M2 (MiniMax-M2.5)

Serve the MiniMax-M2.5 text model (`MiniMaxAI/MiniMax-M2.5`, architecture
`MiniMaxM2ForCausalLM`) with vLLM on AWS Trainium through the `vllm-neuron`
plugin. The implementation is in `src/`, and `src/README.md` describes the
architecture, the parallel layout and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/minimax_m2
```

The install makes `src/` importable as the `minimax_m2_neuron` package and
adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`MiniMaxM2ForCausalLM` in every vLLM process (the API server, the engine core
and each tensor-parallel worker). `vllm serve` and `LLM(...)` then find the
architecture with no other setup. `pip uninstall vllm-neuron-contrib-minimax-m2`
removes the registration.

vLLM 0.32.0 ships its own `MiniMaxM2ForCausalLM`. The install replaces that
entry of vLLM's model registry with the Neuron class in this folder, which
differs from vLLM's class in these ways:

- It converts the FP8 checkpoint weights to BF16 at load time and computes in
  BF16 (`--dtype bfloat16`). It does not set up vLLM FP8 quantization, so the
  serve command clears `quantization_config` with `--hf-overrides`.
- It implements tensor parallelism with padded Q heads, and the experts split
  over the same ranks. TP 64 needs the padded head count in `--hf-overrides`
  (see below). There is no LoRA, no speculative decoding, no decode context
  parallelism, and the multi-token prediction modules of the checkpoint are not
  used.
- It rejects an FP8 KV cache and a config that it cannot run (see Example
  Checkpoints).
- With segmented prefill off, it needs `--max-num-batched-tokens` of at least
  `--max-model-len`, so that each prompt prefills in one step.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. It listens on port 8000, the default. The first start
compiles the Neuron graphs, which takes longer than the vLLM default of 600 s
for the engine start, so the tested setup raises the time limits. It also sets
the LNC degree in the environment, with the same value as `logical_nc_config`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200
vllm serve MiniMaxAI/MiniMax-M2.5 \
    --host 127.0.0.1 \
    --revision 36f171c15db66576b4b40a4011eb77fe9ac770c2 \
    --tensor-parallel-size 64 \
    --dtype bfloat16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --hf-overrides '{"quantization_config": {}, "num_attention_heads": 64, "unpadded_num_attention_heads": 48}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "MiniMaxAI/MiniMax-M2.5",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--tensor-parallel-size 64` at LNC 2 uses all 64 logical NeuronCores of a
  `trn2.48xlarge` (128 physical NeuronCores). MiniMax-M2.5 has 48 Q heads and
  8 KV heads. The model pads the 6 Q heads of each KV group to 8 slots (64
  slots), so each rank has 1 Q slot (a real head or a zero head) and 1 KV head,
  and each KV head is on 8 ranks. Each rank holds 4 of the 256 experts.
- `"logical_nc_config": 2` runs the server at LNC 2, so that each rank has
  24 GiB of HBM. The BF16 weights take about 457 GB. In the tested run each
  rank held 7.26 GiB of model weights (see the validation report). LNC 1, the
  default of vLLM Neuron 0.32.0.1.3.0, is untested.
- `--hf-overrides`:
  - `"num_attention_heads": 64, "unpadded_num_attention_heads": 48`: vLLM
    requires that the head count divides by the TP size, and without the
    override vLLM 0.32.0 stops with `Total number of attention heads (48) must
    be divisible by tensor parallel size (64).` The override gives vLLM the
    padded slot count, and the model reads the real head count from
    `unpadded_num_attention_heads` (see `src/README.md`).
  - `"quantization_config": {}`: the checkpoint stores FP8 weights with
    128 x 128 block scales. The model converts them to BF16 at load time and
    does not use vLLM FP8 quantization.
- `--dtype bfloat16`: the model computes in BF16. The router weight and its
  correction bias stay in FP32.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. The logits are validated for two short prompts only
  (see Testing). Logit accuracy at longer prompts, up to the 2,048-token model
  length, is untested, and so is any model length above 2,048 (the checkpoint
  config allows 196,608).
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[1, 4]` limit
  the compile to one prefill graph and two decode graphs. A shorter prompt pads
  to the 2,048-token prefill graph.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`
  are the tested settings. `all_greedy` makes every request greedy, whatever
  its `temperature`. Sampled decoding (without `all_greedy`) is untested.
- `--no-enable-prefix-caching`: prefix caching is untested.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="MiniMaxAI/MiniMax-M2.5",
    revision="36f171c15db66576b4b40a4011eb77fe9ac770c2",
    tensor_parallel_size=64,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    hf_overrides={
        "quantization_config": {},
        "num_attention_heads": 64,
        "unpadded_num_attention_heads": 48,
    },
    additional_config={
        "logical_nc_config": 2,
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

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 64, LNC 2) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/MiniMaxAI/MiniMax-M2.5>, revision
  `36f171c15db66576b4b40a4011eb77fe9ac770c2`. The tests pin this revision (set
  `MINIMAX_M2_CHECKPOINT_DIR` to a local snapshot of it to skip the download).
  The checkpoint stores FP8 e4m3 weights with 128 x 128 block scales, about
  230 GB. Its license is not a standard open-source license (the Hub lists it
  as `other`); read the license file of the checkpoint before you use it.

Other checkpoints with the `MiniMaxM2ForCausalLM` architecture were not run.
The factory rejects a `quantization_config` that the serve override does not
clear, a `quantization` other than `"bf16"` in `neuron_config`, and a config
with tied embeddings, a `hidden_act` other than `silu`, a router other than
sigmoid or without the correction bias, a shared expert, a QK norm other than
the full-width one, attention bias, a sliding window, a layer that is not full
attention, a RoPE type other than `default`, or a `head_dim` that is not a
multiple of 128. It also rejects a model dtype other than BF16, an FP8 KV
cache, decode context parallelism, speculative decoding and a
tensor-parallel degree other than 8, 16, 32 or 64. The loaders need the FP8
block layout of the published checkpoint (`weight` and `weight_scale_inv` for
each linear weight).

## Testing

Run each command from the repository root. Every contrib folder has a
`test/integration/test_model.py`, so collect one model folder for each pytest
run (or pass `--import-mode=importlib`).

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 64 at LNC 2). The HuggingFace reference (the transformers
`MiniMaxM2ForCausalLM`) runs on the host CPU: it loads the checkpoint one time
in FP32, which needs about 920 GB of host memory, and casts that copy to BF16
for the second pass. The transformers FP8 loader needs `accelerate`, which the
vLLM Neuron image does not install, so the test loads the checkpoint without
its `quantization_config` and applies each `weight_scale_inv` with the
transformers `Fp8Dequantize` operation (`load_hf_fp8_reference` in
`test/minimax_m2_test_utils.py`), which gives the same weights. Set
`VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits between runs, and
`MINIMAX_M2_CHECKPOINT_DIR` to a local snapshot of the pinned revision. The
test sets `logical_nc_config` to 2 and passes the `--hf-overrides` values of
the serve command itself; the tested run also sets `NEURON_LOGICAL_NC_CONFIG=2`
and the time limits of the serve command.

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 \
    pytest contrib/models/minimax_m2/test/integration/test_model.py \
    -v -s --timeout=21600
```

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, so the test skips with an explanation when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1 and batch 4, 2,048-token model length).
Each case validates 16 decoded tokens for the two short prompts
`"The color of the sky is"` and
`"A short summary of the history of the printing press:"`, with the template
tolerance map (K5 0.03, K50 0.05, K1000 0.08, All 0.09, atol 1e-5). The test
asserts `result.passed`: every prompt passes its two-way check against the
tolerance map, or the aggregate sigma ratio is at most 1.0, or the aggregate
Bhattacharyya check passes. Because `result.passed` can hold on an aggregate
alone, the test then asserts the per-prompt FP32 checks `PER_PROMPT_CHECKS`
(`pp_max_linf_1.5x` and `pp_max_l2_1.5x`) for every prompt: the largest
Neuron error against the FP32 reference is below 1.5 × the largest CPU BF16
error against the FP32 reference, in L-inf and in L2. In the reported run
both cases passed `result.passed` on the aggregate sigma ratio, and the
`PER_PROMPT_CHECKS` assertion held in both, at 2/2 on each check (see the
validation report).
MiniMax-M2.5 has full causal attention with RoPE in every layer and no
sliding window, ALiBi or chunked attention, so the test has no long-prompt
case. Logit accuracy at longer prompts is untested.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware and no MiniMax-M2.5 weights. The tests
write a seeded tiny FP8 checkpoint in the layout of the published one. There
are 42 tests; on vLLM Neuron 0.32.0.1.3.0 the run gives 42 passed, 0 failed,
0 skipped:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/minimax_m2/test/unit/ -v --timeout=1800
```

- `test_loading.py` (31 tests): the plugin entry point and the
  registration contract, the replacement of vLLM's own registry entry, the
  pins of the integration test and both READMEs, the config mapping of the
  published `config.json` (including the `rotary_dim` and
  `partial_rotary_factor` forms and the padded head count override), the
  TP 64 head, KV head and expert layout, the factory and engine rejections,
  the weight mappings of all 64 ranks, the FP8 block dequant against the
  transformers `Fp8Dequantize` (bit for bit), the FP8 reference loader of the
  integration test against the dequantized copy in FP32 and BF16 (bit for
  bit), and the per-rank QKV, O, Q norm and expert shards at TP 2 and TP 4.
- `test_components.py` (9 tests): the router, the sharded Q
  norm, the partial RoPE, the attention (prefill path and paged-cache path)
  and the MoE block at TP 4 on thread ranks, each compared with the module of
  the transformers `MiniMaxM2ForCausalLM`; the KV write of a padding slot
  (-1); and the kernel predicates.
- `test_tiny_e2e.py` (2 tests): the tiny FP8 checkpoint through
  vLLM's `LLM(...)` at TP 4 with the padded head count override (model build,
  `load_weights`, prefill, decode, greedy on-device sampling, raw logits),
  checked against the transformers model in FP32 and BF16; and the same engine
  without the head count override, which vLLM refuses.

CPU mode runs the PyTorch fallbacks of the kernels, so the unit tests check
the model code, the checkpoint layout and the TP collectives, not the NKI
kernels (the router kernel of `src/kernels/` runs only on a device).

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_minimax_m2_src`,
so the folder keeps working when it is copied into an application.
`test/conftest.py` puts `test/` on `sys.path` (for `_local_src` and
`minimax_m2_test_utils`), registers the `integration` marker, and shuts down
the plugin's worker pool at the end of the session.

### Optional: module tests

This folder has no `test/module/` tests. `test_components.py` checks the
attention and MoE blocks against the transformers modules on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code in this folder,
as it is, on one `trn2.48xlarge`, at TP 64 and LNC 2, from 2026-12-02 23:53
to 2026-12-03 01:49 UTC: the unit tests, the integration test (which asserts
`result.passed` and then `PER_PROMPT_CHECKS`), then the serve command under
Usage with the requests described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 64 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint: [MiniMaxAI/MiniMax-M2.5](https://huggingface.co/MiniMaxAI/MiniMax-M2.5)
at revision `36f171c15db66576b4b40a4011eb77fe9ac770c2`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`MINIMAX_M2_CHECKPOINT_DIR`; the server loaded the same revision by its Hub id
with `--revision`.

The integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=2`,
`VLLM_ENGINE_READY_TIMEOUT_S=7200`, `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`
and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200` in the environment, in addition
to `"logical_nc_config": 2`. The integration test ran with the command under
Testing. Every worker of each integration case and of the server logged
`Neuron HBM: 7.27 GiB used, 16.73 GiB free (trn2, LNC 2)`, which the plugin's
KV cache budget counts as 7.26 GiB of model weights in the 24.00 GiB of HBM of
the logical core. The engine sized the KV cache at 224,032 tokens in each case
and in the server. TP 64 uses all 64 logical NeuronCores of the instance at
LNC 2 (128 physical NeuronCores).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (the default `neuron_native` route), no Neuron device used | 42 passed, 0 failed, 0 skipped (14.62 s): 31 in `test_loading.py`, 9 in `test_components.py`, 2 in `test_tiny_e2e.py` |
| `test_model_accuracy[1-2048]` | TP 64, LNC 2, BF16, batch 1, model length 2,048, single-step prefill (`max_num_batched_tokens` 2,048), 2 prompts (6 and 11 tokens) × 16 greedy tokens, on-device greedy sampling | PASSED (2154.222 s). `result.passed` holds on the aggregate σ-ratio 0.8854 ≤ 1.0. Two-way validation 0/2 prompts: prompt 1 is over the K5 and K50 bounds and has an argmax divergence of 0.1250, over 1 ULP, at generated token 11; prompt 2 is over the K5, K50, K1000 and All bounds (below). `agg_bc` FAIL. The `PER_PROMPT_CHECKS` assertion holds: `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, 64 validated tokens per prompt = 4 × 16) | PASSED (2202.497 s). `result.passed` holds on the aggregate σ-ratio 0.8963 ≤ 1.0. Two-way validation 0/2 prompts: prompt 1 is over the K5 and K50 bounds and has an argmax divergence of 0.1875, over 1 ULP, at generated token 11 in all 4 rows; prompt 2 is over the K5, K50, K1000 and All bounds. `agg_bc` FAIL. The `PER_PROMPT_CHECKS` assertion holds: `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 |
| `vllm serve` smoke | The serve command under Usage (port 8000, the default), after `pip install --no-deps -e contrib/models/minimax_m2` (the plugin entry point registers the model; the package has no dependencies) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 is described under Serve smoke |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,455-token prompt (a synthetic ledger of 55 depot records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,455 prompt tokens, 512 completion tokens (1,967 of the 2,048 positions), `finish_reason` `length`, 35.7 s |

The integration test took 4357.62 s for both cases. In `[1-2048]` the
HuggingFace reference took 241.90 s (the FP32 load 121 s, the in-place cast
for the BF16 pass 53 s, and the two reference passes); `[4-2048]` read it from
the disk cache. The engine's init step (profiling, KV cache setup and warmup,
graph compilation included) took 1690.16 s in `[1-2048]` and 1766.69 s in
`[4-2048]`; before it, each worker loaded its weights in 53.70 s to 65.37 s.
The server's init step took 2226.70 s, for the graphs of one 2,048-token
prefill bucket and of decode at batch 1 and 4.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its output are
`' \n**Detailed Report: Depot-by-Depot Summary**\n\nThis report s'`. The greedy
completion lists the records of each depot. In its first 400 and last 200
characters, which the smoke records, the entries quote the ledger records,
except one entry that gives day 12 for record 12, whose day is 13; the
Tbilisi entries there go from record 4 to record 12 and leave out record 8.
The rest of the completion is not checked against the ledger.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | FAILED | 0.0374 (> 0.03) at token 4 | 0.0758 (> 0.05) at token 7 | 0.0758 at token 7 | 0.0654 at token 9 | 0.1250 (> 1 ULP) at token 11 |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | FAILED | 0.0305 (> 0.03) at token 0 | 0.0671 (> 0.05) at token 2 | 0.0996 (> 0.08) at token 13 | 0.0996 (> 0.09) at token 13 | 0.0000 at token 8 (within 1 ULP) |
| `[4-2048]` | 1/2 | FAILED | 0.0342 (> 0.03) at token 9 | 0.0704 (> 0.05) at token 7 | 0.0729 at token 9 | 0.0767 at token 9 | 0.1875 (> 1 ULP) at token 11 |
| `[4-2048]` | 2/2 | FAILED | 0.0305 (> 0.03) at token 0 | 0.0705 (> 0.05) at token 2 | 0.0985 (> 0.08) at token 13 | 0.0991 (> 0.09) at token 13 | 0.0000 at token 8 (within 1 ULP) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). The argmax divergence is the gap between the Neuron logits of Neuron's
greedy token and of the CPU BF16 reference's top token, against 1 BF16 ULP at
their magnitude. In `[4-2048]` the maxima are the same in all 4 batch rows.
Before it compares, the validator removes a constant shift from the logits;
the largest shift was 0.521626 for prompt 1 in both cases, and 0.295603
(`[1-2048]`) and 0.335720 (`[4-2048]`) for prompt 2. The 16 greedy tokens of
the FP32 reference are, for prompt 1,
`' blue. 天空是蓝色的。\nThe color of the leaves is green. '` (the Chinese
sentence says that the sky is blue), and for prompt 2,
`' The printing press was invented by Johannes Gutenberg in the 15th century. It'`.

The validator follows the FP32 reference's greedy tokens: when Neuron's greedy
token departs from them, it prompts the engine again with the FP32 tokens up
to and including that token. The log has one generate call for prompt 1 and
two for prompt 2 in `[1-2048]`, and two for each prompt in `[4-2048]`.

- Prompt 1, token 11, where the FP32 token is `' leaves'`. In `[1-2048]`
  Neuron's 16 greedy tokens are the FP32 reference's (one generate call), so
  Neuron picks `' leaves'`. The CPU BF16 reference's top token is a different
  one, 0.1250 below `' leaves'` in the Neuron logits, which is over 1 ULP: at
  this token the CPU BF16 reference, not Neuron, departs from the FP32 greedy
  sequence. In `[4-2048]` Neuron's greedy token also departs from `' leaves'`
  there (the second generate call starts after the FP32 tokens 0 to 11), and
  it is 0.1875 above the CPU BF16 reference's top token in the Neuron logits,
  so the three picks differ at this token.
- Prompt 2, token 8, where the FP32 token is `' in'`. In both cases Neuron's
  greedy token is a different one (the second generate call starts after the
  FP32 tokens 0 to 8), with the same Neuron logit as the CPU BF16 reference's
  top token (gap 0.0000, within 1 ULP).

Both cases passed `result.passed` on the aggregate σ-ratio (0.8854 and 0.8963,
≤ 1.0), not on the per-prompt two-way check (0/2 prompts in both) and not on
`agg_bc` (FAIL in both). The per-prompt FP32 checks `pp_max_linf_1.5x` and
`pp_max_l2_1.5x`, which the test asserts after `result.passed`
(`PER_PROMPT_CHECKS`), are 2/2 in both cases, so that assertion holds in both.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0984 | 0.0852 | 0.87x | 0.1691 | 0.1600 | 0.95x |
| `[1-2048]` | 2/2 | 0.1212 | 0.0593 | 0.49x | 0.2908 | 0.2170 | 0.75x |
| `[4-2048]` | 1/2 | 0.0984 | 0.0906 | 0.92x | 0.1691 | 0.1590 | 0.94x |
| `[4-2048]` | 2/2 | 0.1212 | 0.0648 | 0.53x | 0.2908 | 0.2199 | 0.76x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 0.95x.

Token by token, the largest Neuron / CPU BF16 ratio is at prompt 1, token 1:
1.70x for L-inf and 1.38x for L2 in `[1-2048]`, 1.64x and 1.35x in
`[4-2048]`. Prompt 2 peaks at token 9 with 1.58x (L-inf) and 1.25x (L2) in
both cases. The other checks that the log prints for information, and that
the test does not assert, are `pp_max_linf_2.0x` and `pp_max_l2_2.0x` 2/2,
`pp_tok_linf_1.5x` 0/2 (prompt 1, token 1 and prompt 2, token 9),
`pp_tok_linf_2.0x`, `pp_tok_l2_1.5x` and `pp_tok_l2_2.0x` 2/2,
`pp_static_0.03` and `pp_static_0.05` 0/2, and `agg_linf_1.2x`,
`agg_linf_1.5x`, `agg_l2_1.2x` and `agg_l2_1.5x` PASS, in both cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of France is Paris. The capital of Franc'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 0: \n        return [] \n    elif n == 1: \n     '` |

The first output repeats `The capital of France is Paris.` up to the 32-token
limit. One request with all three prompts at `max_tokens` 16 returned
`' Paris. The capital of Italy is Rome. The capital of Spain is Madrid.'`,
`' 6, 7, 8, 9, 10, '` and `' \n    if n <= 0: \n        return [] \n    elif n'`.
The last two are prefixes of the outputs above. The first one leaves the
single-request output after `' Paris. The capital of'`. The batch-1 and
batch-4 cases of the logit test also give slightly different Neuron logits
(the tables above). No serve output is checked against a reference.

### Model configuration

The architecture class is `MiniMaxM2ForCausalLM` (`src/factory.py` validates
the configs and selects `src/model.py`). Attention runs with tensor
parallelism over padded Q heads: 64 slots for the 48 Q heads, one slot and
one KV head per rank at TP 64. The experts run with expert parallelism over
the same 64 ranks (4 experts each), and the router runs on every rank in FP32
with the NKI router kernel of `src/kernels/`. The FP8 weights become BF16 at
load time, with the block scales applied in FP32. The partial sums of the MoE
outputs are added in FP32 and rounded one time to BF16.

### Exceptions

Not tested or not supported:

- Tensor parallel degrees other than 64 on Neuron (TP 2 and TP 4 run only in
  the CPU unit tests, for a tiny checkpoint), LNC 1, more than one node, Trn3,
  and vLLM Neuron and Neuron SDK versions other than 0.32.0.1.3.0 and 2.34.
- The case of an environment that presets `NEURON_LOGICAL_NC_CONFIG` to
  another value: the run set it to 2 as well as `"logical_nc_config": 2`.
- Logit accuracy for prompts longer than the two short prompts of the
  integration test (6 and 11 tokens): the 1,455-token prompt of the
  long-prompt smoke checks only that the request completes. Model lengths
  above 2,048 (the checkpoint config allows 196,608), and batch sizes other
  than 1 and 4 in the logit test.
- Checkpoints other than `MiniMaxAI/MiniMax-M2.5` at the pinned revision.
- Quantized compute: the model does not run FP8 matrix operations; it
  converts the FP8 weights to BF16. The FP8 KV cache is not supported; the
  factory rejects it.
- Prefix caching, asynchronous scheduling, and chunked or segmented prefill.
  Every run sets `--max-num-batched-tokens` equal to `--max-model-len`, so
  each prompt prefills in one step. The segmented prefill path is in the code
  but untested. The factory rejects a smaller token budget when segmented
  prefill is off.
- Non-greedy on-device sampling.
- Not implemented: speculative decoding and decode context parallelism (the
  factory rejects both), the multi-token prediction modules of the
  checkpoint, and LoRA. The checkpoint is text only.
- The log does not record the FP32, CPU BF16 and Neuron logits of the
  competing tokens at the argmax divergences (prompt 1, token 11 and
  prompt 2, token 8), or name the CPU BF16 top tokens and the Neuron tokens
  that depart from the FP32 tokens there, so this report does not give them.
- The serve outputs and the 512-token completion of the long-prompt smoke are
  not checked against a reference.
- The offline `LLM(...)` example under Usage was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill, `hf_overrides` and LNC arguments, but from a local copy of the
  pinned revision, with its own registration, the logit arguments
  (`max_logprobs=-1`, `logprobs_mode="raw_logits"`) and one decode batch
  bucket per case.
- The integration test packs the logits with its own
  `_full_vocab_generate_fn` instead of the plugin's
  `create_offline_vllm_generate_fn`, so that every row has the 200,064 ids of
  the model; see the function's docstring. The comparison and the tolerance
  map are the plugin's.
- Dataset evaluations and performance figures: none are stated.
