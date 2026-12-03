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
`MiniMaxM2ForCausalLM` in every vLLM process. `vllm serve` and `LLM(...)` then
find the architecture with no other setup. vLLM 0.32.0 ships its own
`MiniMaxM2ForCausalLM`; while this package is installed, the entry point
replaces that registry entry with the Neuron class.

### Serve with the OpenAI-compatible server

These are the flags of the tested serve run. `--host 127.0.0.1` keeps the
server local to the host; it listens on port 8000. The first start compiles
the Neuron graphs, which takes longer than vLLM's default engine-start limit,
so the run raises the time limits:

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

Model-specific arguments:

- `--tensor-parallel-size 64` with `"logical_nc_config": 2` uses all 64
  logical NeuronCores of a `trn2.48xlarge`, with 24 GiB of HBM per rank. The
  model pads the 48 Q heads to 64 slots (8 per KV head), so each rank holds
  one Q slot, one KV head and 4 of the 256 experts.
- `--hf-overrides`: `"num_attention_heads": 64,
  "unpadded_num_attention_heads": 48` passes vLLM's check that the head count
  divides by the TP size (see `src/README.md`). `"quantization_config": {}`
  stops vLLM from setting up FP8 quantization; the model converts the FP8
  weights to BF16 at load time and computes in BF16.
- `--max-num-batched-tokens` must be at least `--max-model-len` unless
  segmented prefill is configured, so that each prompt prefills in one step.
- `all_greedy` makes every request greedy, whatever its `temperature`.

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

## Example Checkpoints

- <https://huggingface.co/MiniMaxAI/MiniMax-M2.5>, revision
  `36f171c15db66576b4b40a4011eb77fe9ac770c2`, the only checkpoint with a
  recorded run. The tests pin this revision (set `MINIMAX_M2_CHECKPOINT_DIR`
  to a local snapshot of it to skip the download). It stores FP8 e4m3 weights
  with 128 x 128 block scales, about 230 GB. The Hub lists its license as
  `other`; read the checkpoint's license file before you use it.

Other `MiniMaxM2ForCausalLM` checkpoints were not run. The loaders need the
FP8 block layout of the published checkpoint (`weight` and `weight_scale_inv`
for each linear weight), and the factory rejects configs that the
implementation cannot run (see "Limits" in `src/README.md`).

## Testing

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`. The
reference (the transformers `MiniMaxM2ForCausalLM`) runs on the host CPU: it
loads the checkpoint once in FP32, which needs about 920 GB of host memory,
and casts that copy to BF16 for the second pass. Set
`MINIMAX_M2_CHECKPOINT_DIR` to a local snapshot of the pinned revision and
`VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits between runs.

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 \
    pytest contrib/models/minimax_m2/test/integration/test_model.py \
    -v -s --timeout=21600
```

The integration test does not need the `pip install`: it registers the factory
itself before it builds the engine, and vLLM's engine-core and worker
processes inherit that registration through the default `fork` start method.
The test skips when `VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]`. Each validates 16 greedy tokens for two short
prompts with the template tolerance map and asserts `result.passed`. Because
`result.passed` can hold on an aggregate score alone, the test then asserts
the per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every
prompt. The transformers FP8 loader needs `accelerate`, which the vLLM Neuron
image does not install, so `load_hf_fp8_reference` in
`test/minimax_m2_test_utils.py` applies the block scales with the transformers
`Fp8Dequantize` operation instead. The test packs the logits with its own
`_full_vocab_generate_fn` so that every row has all 200,064 vocabulary ids.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware and no MiniMax-M2.5 weights; the tests
write a seeded tiny FP8 checkpoint in the layout of the published one:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/minimax_m2/test/unit/ -v --timeout=1800
```

- `test_loading.py` (31 tests): registration, the config mapping of the
  published `config.json`, the TP 64 head and expert layout, the factory and
  engine rejections, the weight mappings of all 64 ranks, the FP8 dequant
  against the transformers `Fp8Dequantize` (bit for bit), and the per-rank
  shards at TP 2 and TP 4.
- `test_components.py` (9 tests): the router, the sharded Q norm, the partial
  RoPE, the attention and the MoE block at TP 4 on thread ranks, each against
  the transformers module, plus the KV write of a padding slot and the kernel
  predicates.
- `test_tiny_e2e.py` (2 tests): the tiny checkpoint through vLLM's `LLM(...)`
  at TP 4 with the padded head count override, against the transformers model
  in FP32 and BF16; and the same engine without the override, which vLLM
  refuses.

CPU mode runs the PyTorch fallbacks of the kernels, so the unit tests check
the model code, the checkpoint layout and the TP collectives, not the NKI
kernels. This folder has no `test/module/` tests.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_minimax_m2_src`,
so the folder keeps working when it is copied into an application.
`test/conftest.py` puts `test/` on `sys.path`, registers the `integration`
marker and shuts down the plugin's worker pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 64 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0. The checkpoint is
`MiniMaxAI/MiniMax-M2.5` at the pinned revision. The integration test and the
server ran with the environment variables of the commands above. Every worker
logged `Neuron HBM: 7.27 GiB used, 16.73 GiB free (trn2, LNC 2)` (7.26 GiB of
model weights in the 24.00 GiB of the logical core), and the engine sized the
KV cache at 224,032 tokens.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` | 42 passed, 0 failed, 0 skipped (14.62 s) |
| `test_model_accuracy[1-2048]` | TP 64, LNC 2, batch 1, max model length 2,048, 2 prompts (6 and 11 tokens) × 16 tokens | PASSED (2154.222 s) |
| `test_model_accuracy[4-2048]` | The same at batch 4 (each prompt in all 4 rows) | PASSED (2202.497 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/minimax_m2` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server; a 1,455-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 512 completion tokens, `finish_reason` `length`, 35.7 s |

The integration test took 4357.62 s for both cases. The engine's init step,
graph compilation included, took 1690.16 s in `[1-2048]` and 1766.69 s in
`[4-2048]`, and 2226.70 s in the server. The HuggingFace reference took
241.90 s in `[1-2048]`; `[4-2048]` read it from the disk cache.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | FAILED | 0.0374 (> 0.03) at token 4 | 0.0758 (> 0.05) at token 7 | 0.0758 at token 7 | 0.0654 at token 9 | 0.1250 (> 1 ULP) at token 11 |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | FAILED | 0.0305 (> 0.03) at token 0 | 0.0671 (> 0.05) at token 2 | 0.0996 (> 0.08) at token 13 | 0.0996 (> 0.09) at token 13 | 0.0000 at token 8 (within 1 ULP) |
| `[4-2048]` | 1/2 | FAILED | 0.0342 (> 0.03) at token 9 | 0.0704 (> 0.05) at token 7 | 0.0729 at token 9 | 0.0767 at token 9 | 0.1875 (> 1 ULP) at token 11 |
| `[4-2048]` | 2/2 | FAILED | 0.0305 (> 0.03) at token 0 | 0.0705 (> 0.05) at token 2 | 0.0985 (> 0.08) at token 13 | 0.0991 (> 0.09) at token 13 | 0.0000 at token 8 (within 1 ULP) |

Neuron against the CPU BF16 reference; tokens are generated tokens, counted
from 0. In `[4-2048]` the maxima are the same in all 4 batch rows. Both cases
pass `result.passed` on the aggregate σ-ratio (0.8854 and 0.8963, ≤ 1.0), not
on the per-prompt two-way check (0/2 prompts) or `agg_bc` (FAIL); the asserted
per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both
cases.

At prompt 1, token 11, Neuron's batch-1 greedy token is the FP32 reference's
(`' leaves'`) and the CPU BF16 reference's top token is a different one,
0.1250 lower in the Neuron logits; at batch 4 Neuron's token there differs
from both references (gap 0.1875). At prompt 2, token 8, Neuron's token
differs from the FP32 token `' in'` in both cases and ties the CPU BF16 top
token (gap 0.0000).

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; `[4-2048]` rows are batch row 0):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0984 | 0.0852 | 0.87x | 0.1691 | 0.1600 | 0.95x |
| `[1-2048]` | 2/2 | 0.1212 | 0.0593 | 0.49x | 0.2908 | 0.2170 | 0.75x |
| `[4-2048]` | 1/2 | 0.0984 | 0.0906 | 0.92x | 0.1691 | 0.1590 | 0.94x |
| `[4-2048]` | 2/2 | 0.1212 | 0.0648 | 0.53x | 0.2908 | 0.2199 | 0.76x |

Informational checks (not asserted), both cases: `pp_tok_linf_1.5x` 0/2 (the
largest per-token L-inf ratio is 1.70x in `[1-2048]` and 1.64x in `[4-2048]`,
at prompt 1, token 1) and `pp_static_0.03` and `pp_static_0.05` 0/2; the other
per-prompt and aggregate L-inf and L2 checks pass.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of France is Paris. The capital of Franc'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` |
| `def fibonacci(n):` | `' \n    if n <= 0: \n        return [] \n    elif n == 1: \n     '` |

One request with all three prompts at `max_tokens` 16 returned
`' Paris. The capital of Italy is Rome. The capital of Spain is Madrid.'`,
`' 6, 7, 8, 9, 10, '` and `' \n    if n <= 0: \n        return [] \n    elif n'`.
The long-prompt smoke (a synthetic ledger of 55 depot records and a request
for a report) checks the prompt length, the completion length and the finish
reason only.

### Model configuration

The architecture class is `MiniMaxM2ForCausalLM` (`src/factory.py` validates
the configs and selects `src/model.py`). Attention uses tensor parallelism
over the padded Q slots, and the experts use expert parallelism over the same
ranks (`src/README.md` describes the layout). The router runs in FP32 in the
NKI kernel of `src/kernels/`, and the FP8 weights become BF16 at load time.

The tested serving configuration is a maximum model length of 2,048 with a
matching 2,048-token batched-token limit, `--max-num-seqs` 1 or 4, prefix
caching off and async scheduling off.

### Exceptions

- **Untested configurations:** tensor parallel degrees other than 64 on
  Neuron (TP 2 and TP 4 run only in the CPU unit tests), LNC 1, an
  environment where `NEURON_LOGICAL_NC_CONFIG` differs from
  `logical_nc_config`, more than one node, Trn3, and vLLM Neuron versions
  other than 0.32.0.1.3.0.
- **Context:** logit accuracy is validated only for the two short prompts (6
  and 11 tokens); the 1,455-token smoke checks only that the request
  completes. Model lengths above 2,048 (the checkpoint config allows 196,608)
  and batch sizes other than 1 and 4 are untested.
- **Prefill and scheduling:** prefix caching, async scheduling, and chunked
  or segmented prefill are untested. The segmented prefill path is in the
  code; without it the factory rejects a token budget below the model length.
- **Sampling:** only on-device greedy sampling was run.
- **Not supported:** FP8 compute (the weights are converted to BF16), an FP8
  KV cache, speculative decoding, decode context parallelism, the
  checkpoint's multi-token prediction modules, LoRA, and non-text input.
- **Offline example:** the `LLM(...)` example under Usage was not run as
  written; the integration test builds `LLM(...)` with the same parallelism,
  length, `hf_overrides` and LNC arguments plus its logit-capture settings.
- **No accuracy-benchmark score and no performance figures.**
