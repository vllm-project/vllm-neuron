# HY-V3 (Text)

Serve a HY-V3 text model (`tencent/Hy3-preview-Base`) with vLLM on AWS
Trainium through the `vllm-neuron` plugin. The implementation is in `src/`,
and `src/README.md` describes the architecture and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/hy_v3
```

The install makes `src/` importable as the `hy_v3_neuron` package and adds a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`HYV3ForCausalLM` in every vLLM process. `vllm serve` and `LLM(...)` then
find the architecture with no other setup.

vLLM ships its own `HYV3ForCausalLM` for GPUs. The install replaces that
registry entry with the Neuron class in this folder, which differs from it in
these ways:

- It runs BF16 checkpoints with default RoPE only (see Example Checkpoints for
  the configs it rejects).
- It does not build the checkpoint's multi-token prediction (MTP) layer, so it
  has no MTP speculative decoding.
- It supports tensor parallelism with expert parallelism; no pipeline
  parallelism and no LoRA.
- With segmented prefill off, it needs `--max-num-batched-tokens` of at least
  `--max-model-len`, so that each prompt prefills in one step.

### Serve with the OpenAI-compatible server

These are the flags of the tested serve run. `--host 127.0.0.1` keeps the
server local to the host; it listens on port 8000. The first start loads about
598 GB of weights and compiles the Neuron graphs, which takes much longer than
vLLM's default 600 s engine-start limit, so the time limits are raised.
`NEURON_LOGICAL_NC_CONFIG` matches `logical_nc_config`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=14400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve tencent/Hy3-preview-Base \
    --host 127.0.0.1 \
    --revision 54a62bb00a50195423bffb6b55e91aa28b6a8ce2 \
    --dtype bfloat16 \
    --tensor-parallel-size 64 \
    --enable-expert-parallel \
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
        "model": "tencent/Hy3-preview-Base",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `"logical_nc_config": 2`: each of the 64 ranks holds 8.84 GiB of model
  weights, with 24.00 GiB of HBM per logical NeuronCore at LNC 2. At the
  0.32.0.1.3.0 default, LNC 1, each logical NeuronCore has 12 GiB, and TP 128
  does not divide the 64 Q heads.
- `--tensor-parallel-size 64` uses all 64 logical NeuronCores of a
  `trn2.48xlarge` (128 physical NeuronCores). With 64 Q heads and 8 KV heads,
  each rank has 1 Q head and 1 KV head, and each KV head is on 8 ranks.
- `--enable-expert-parallel` shards the 192 routed experts over the TP group
  (EP 64): each rank holds 3 experts at the full expert intermediate size of
  1,536. The shared expert and the dense layer 0 MLP use tensor parallelism.
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[4]` limit the
  compile to one prefill graph and one decode graph. A shorter prompt pads to
  the 2,048-token prefill graph.
- `all_greedy` makes every request greedy, whatever its `temperature`.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="tencent/Hy3-preview-Base",
    revision="54a62bb00a50195423bffb6b55e91aa28b6a8ce2",
    dtype="bfloat16",
    tensor_parallel_size=64,
    enable_expert_parallel=True,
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
| Trn2 | Working (TP 64, EP 64, LNC 2) | Not tested |

## Example Checkpoints

- <https://huggingface.co/tencent/Hy3-preview-Base>, revision
  `54a62bb00a50195423bffb6b55e91aa28b6a8ce2`, the only checkpoint with
  recorded runs. The integration test pins this revision (set
  `HY_V3_CHECKPOINT_PATH` to a local snapshot of it to skip the download). The
  Hugging Face model page lists the license as `other`, a license of the
  checkpoint owner; read its terms before use.

Other `HYV3ForCausalLM` checkpoints were not run. The factory rejects a
checkpoint that is not BF16 or is quantized, and a config with
`moe_router_use_sigmoid=False`, `route_norm=False`, a `hidden_act` other than
`silu`, `tie_word_embeddings=True`, `attention_bias=True`, `mlp_bias=True`,
`num_shared_experts` other than 1, or a RoPE type other than `default`. It
also rejects a tensor-parallel degree that does not divide the 64 Q heads, or
that neither divides the 8 KV heads nor is a multiple of them. The model
rejects a degree that does not divide the MLP intermediate sizes, and an
expert-parallel degree that does not divide the 192 experts.

## Testing

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge` (TP
64 with EP 64 at LNC 2; the test sets `logical_nc_config` itself). The
HuggingFace reference runs on the host CPU, in FP32 and then in BF16; the
FP32 model needs about 1.2 TB of host memory. Set
`VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits between runs.

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=14400 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
    pytest contrib/models/hy_v3/test/integration/test_model.py \
    -v -s --timeout=36000
```

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, so the test fails early with an explanation when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The two cases, `test_model_accuracy[1-2048]` and `[4-2048]`, run batch 1 and
batch 4 at a 2,048-token model length. Each validates 16 decoded tokens for two
short prompts with the template tolerance map (K5 0.03, K50 0.05, K1000 0.08,
All 0.09, atol 1e-5) and asserts `result.passed`. Because `result.passed` can
hold on an aggregate score alone, the test then asserts the per-prompt FP32
checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every prompt: the largest
Neuron error against the FP32 reference must be below 1.5 × the largest CPU
BF16 error against it, in L-inf and in L2.

Every contrib folder has a `test/integration/test_model.py`, so a pytest run
over several folders needs `--import-mode=importlib`.

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no HY-V3 weights:

- `test_hy_v3_cpu.py`: the entry point and the registration contract, the
  config mapping, the factory rejections, the full 80-layer model at TP 64
  with EP 64 on the meta device (shapes, KV spec, and weight mappings against
  the checkpoint layout and against a checkpoint that transformers saves), the
  expert weight loaders, the prefill KV write with padding slots (-1), and the
  router against the HF HY-V3 router.
- `test_hy_v3_modules.py`: the MoE block (TP 2, TP 2 with EP 2, and two
  data-parallel replicas with EP 4 or EP 2), the dense MLP (TP 1, 2 and 4) and
  the prefill attention (TP 1, 2 and 4) in the plugin's multi-process
  executor, each against an independent reference of the HF formulas.
- `test_tiny_hy_v3_e2e.py`: a random-weight tiny HY-V3 checkpoint served
  through vLLM in CPU mode at TP 2 with EP 2 and LNC 2 (model build,
  `load_weights`, prefill, decode, sampling), with the logits checked against
  HF in FP32 and BF16, and a check that the factory stops an engine whose
  token budget would split a prompt without segmented prefill.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hy_v3/test/unit/ -v --timeout=1800
```

### Optional: module tests

This folder has no `test/module/` tests. The unit tests check the components
on CPU, and the integration test checks the assembled model on device.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 | 64, with EP 64 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `tencent/Hy3-preview-Base` at revision
`54a62bb00a50195423bffb6b55e91aa28b6a8ce2`. The integration test read a local
snapshot of it through `HY_V3_CHECKPOINT_PATH`; the server loaded it by its
Hub id with `--revision`. In both, the workers log `Compiling at logical NC
config 2`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native` | 64 passed, 0 failed, 0 skipped (28.97 s) |
| `test_model_accuracy[1-2048]` | TP 64 with EP 64, LNC 2, batch 1, model length 2,048, single-step prefill, 2 prompts × 16 greedy tokens | PASSED (3202.240 s, including the HuggingFace reference) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (2062.210 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/hy_v3` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, a 1,446-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 512 completion tokens (1,958 of the 2,048 positions), `finish_reason` `length`, 28.7 s |

Each integration case includes its graph compilation and warmup (1889.81 s
and 1891.77 s); `[1-2048]` also computed the HuggingFace reference (1212.03 s),
which `[4-2048]` read from the cache. The server's graph compilation and
warmup took 1785.67 s.

#### Logit validation

Neuron against the CPU BF16 reference; token = generated token (0 is the
first).

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | FAILED | 0.0149 at token 3 | 0.0542 at token 15, over | 0.0998 at token 1, over | 0.1097 at token 1, over | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0190 at token 15 | 0.0477 at token 15 | 0.0549 at token 15 | 0.0573 at token 15 | 0.0000 at token 7, accepted |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0253 at token 14 | 0.0300 at token 14 | 0.0548 at token 1 | 0.0869 at token 1 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0207 at token 15 | 0.0398 at token 15 | 0.0494 at token 15 | 0.0494 at token 15 | 0.0000 at token 7, accepted |

`[1-2048]` passes `result.passed` on the aggregate σ-ratio (0.8669 ≤ 1.0):
prompt 1 is over K1000 and All at token 1, where the CPU BF16 reference is
furthest from FP32 (L-inf 0.1588; Neuron 0.1606), and over K50 at token 15.
`[4-2048]` passes on the two-way check of both prompts (σ-ratio 0.8425). At
token 7 of prompt 2, in both cases and in all 4 rows of `[4-2048]`, the Neuron
greedy token differs from the CPU BF16 reference token with a Neuron logit gap
of Δ 0.0000, within 1 ULP; the validator accepts it and teacher-forces the
reference token. The `[4-2048]` maxima are the same in all 4 batch rows.
Informational checks, both cases: `agg_bc` and `agg_l2_1.2x` FAIL;
`agg_l2_1.5x`, `agg_linf_1.2x` and `agg_linf_1.5x` PASS.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; batch row 0 for `[4-2048]`, the only row the log prints):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.1588 | 0.1606 | 1.01x | 0.1477 | 0.1898 | 1.29x |
| `[1-2048]` | 2/2 | 0.0690 | 0.0373 | 0.54x | 0.1271 | 0.0689 | 0.54x |
| `[4-2048]` | 1/2 | 0.1588 | 0.1741 | 1.10x | 0.1477 | 0.1834 | 1.24x |
| `[4-2048]` | 2/2 | 0.0690 | 0.0373 | 0.54x | 0.1271 | 0.0703 | 0.55x |

The asserted checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both
cases; the largest ratio is 1.29x.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
one request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output. First 60 characters of each output, as a Python string literal:

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.\nThe capital of France is Paris.\nThe capital of Franc'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

The long-prompt smoke sends a synthetic ledger of 53 trade records and a
request for a report. It checks the prompt length, the completion length and
the finish reason only. Its greedy completion starts
`' Here is a detailed report summarizing the ledger above, dep'`.

### Model configuration

The architecture class is `HYV3ForCausalLM` (`src/factory.py` validates the
config and selects `src/model.py`). Layer 0 has a dense MLP, and layers 1 to
79 have a MoE block: a sigmoid router in FP32 with an expert bias that affects
only the expert selection, 192 routed experts (top 8, renormalized weights
scaled by 2.826) and one shared expert. The routed experts use expert
parallelism over the TP group. The checkpoint's multi-token prediction layer
(layer 80) is not loaded.

The tested configuration is TP 64 with EP 64 at LNC 2 on one
`trn2.48xlarge`, BF16, a 2,048-token model length with a matching
2,048-token batched-token limit, `--max-num-seqs` 1 or 4, prefix caching off,
async scheduling off and greedy on-device sampling.

### Exceptions

- **Other parallel layouts:** TP degrees other than 64, other EP degrees,
  LNC 1, data parallelism and more than one node are untested on device.
  Other TP and EP degrees, and the data-parallel expert path, run only in the
  CPU unit tests. Pipeline parallelism is not supported.
- **Trn3 and other plugin versions:** untested. The code in this folder has
  run on vLLM Neuron 0.32.0.1.3.0 only.
- **Quantization:** weight quantization is not supported. The FP8 KV cache path is in the code and is
  untested.
- **Prefix caching, chunked and segmented prefill:** untested. Every run
  prefills each prompt in one step.
- **Context:** the logits are validated for two short prompts at a 2,048-token
  model length. Logit accuracy at longer prompts, up to 2,048 tokens, is
  untested, and so is any model length above 2,048, up to the 262,144 tokens of
  `max_position_embeddings`. The long-prompt serve smoke reaches 1,958 of the
  2,048 positions, but its output is not compared with a reference.
- **Batch sizes:** the logit test runs batch 1 and batch 4 only. The serve
  smoke sends at most 3 prompts in one request, with `--max-num-seqs 4`.
- **Multi-token prediction and LoRA:** not supported.
- **Other speculative decoding, sampled (non-greedy) on-device sampling and
  asynchronous scheduling:** untested.
- **The offline `LLM(...)` example under Usage** was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, from a local snapshot of the pinned revision and
  with its own registration.
- **Other checkpoints** of the `HYV3ForCausalLM` architecture: not run.
- **No dataset evaluation and no performance figures.**
