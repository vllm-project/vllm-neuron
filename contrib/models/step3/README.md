# Step3 (text model, stepfun-ai/step3)

Serve the text model of `stepfun-ai/step3` with vLLM on AWS Trainium through
the `vllm-neuron` plugin, in BF16. The text model is a 321B-parameter
mixture-of-experts decoder with 61 layers: attention with 64 Q heads and 1 KV
head of `head_dim` 256 and a factored query, a dense SwiGLU MLP in layers 0-3
and 60, and in layers 4-59 a softmax top-3 router over 48 experts plus a
shared expert. The checkpoint is a vision-language model; its vision encoder
and projector are not implemented, so the model takes text in and gives text
out. `src/README.md` describes the architecture, the kernel paths and the
parallel layout.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/step3
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Step3VLForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process. `vllm serve` and `LLM(...)`
then find the architecture with no other setup, and
`pip uninstall vllm-neuron-contrib-step3` removes the registration.

vLLM has its own `Step3VLForConditionalGeneration`, a model that takes image
input. While this package is installed, the registration replaces it for every
checkpoint with that architecture. The differences:

- Text input only. The factory does not implement vLLM's multimodal
  interface, so vLLM serves the checkpoint as a text model. The vision tensors
  (`vision_model.*`, `vit_downsampler.*`, `vit_downsampler2.*`,
  `vit_large_projector.*`) are not loaded.
- BF16 KV cache only; the factory rejects another `--kv-cache-dtype`.
- Speculative decoding is rejected.

vLLM reads `config.json` with its own `Step3VLConfig`, so serving needs no
`--trust-remote-code` and the remote code of the checkpoint does not run. The
model scores 128,815 ids: 128,000 base ids of the tokenizer and 815 added
tokens.

The tested configuration is TP 64 at LNC 2 with EP 16 on one
`trn2.48xlarge`, the 64 logical NeuronCores of the instance. Each rank holds
1 Q head, a copy of the KV head, 3 of the 48 experts with 1280 of their 5120
intermediate columns, and 2013 rows of the embedding and the LM head (the
last rank has 17 zero pad rows, which the model masks). The BF16 text weights
take 11.29 GiB of the 24 GiB of HBM of each rank.

### Serve with the OpenAI-compatible server

The first start reads a checkpoint of about 642 GB and compiles the model
graphs, which takes longer than the default timeouts of vLLM and the Neuron
compiler. Raise them, and set the runtime LNC to match `"logical_nc_config": 2`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2 VLLM_NEURON_BACKEND=neuron_native \
    VLLM_ENGINE_READY_TIMEOUT_S=14400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve stepfun-ai/step3 \
    --host 127.0.0.1 --port 8000 \
    --revision e2d67fc936dc60f8f606f2429728f1dea503e10d \
    --dtype bfloat16 \
    --tensor-parallel-size 64 --enable-expert-parallel \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"ep_degree": 16, "on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--tensor-parallel-size 64` with `"logical_nc_config": 2`: 24 GiB of HBM
  per rank. At LNC 1, the vLLM Neuron 0.32 default, a rank has 12 GiB, which
  would leave 0.71 GiB beside the weights, and TP 128 does not start because
  vLLM requires the TP degree to divide the 64 attention heads.
- `--enable-expert-parallel` with `"ep_degree": 16`: 16 groups of 4 ranks,
  3 experts per group.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`: a prompt
  prefills in one step. The factory rejects a smaller value when segmented
  prefill is off, because a later chunk would not see the earlier ones.
- The bucket lists compile one prefill size and one decode batch size.
- `--no-enable-prefix-caching` and `--no-async-scheduling` keep the setup of
  the integration test.
- `"on_device_sampling_config": {"all_greedy": true}` returns the argmax for
  every request, whatever its `temperature`. Sampling with the request
  parameters is untested.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader downloads the safetensors files of a Hub id without a revision, from
  the default branch, which is the pinned revision at the time of writing. To
  be sure of the weights, download the pinned revision and pass its local
  directory as the model.
- `--host 127.0.0.1` keeps the server local; it listens on port 8000.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "stepfun-ai/step3",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="stepfun-ai/step3",
    revision="e2d67fc936dc60f8f606f2429728f1dea503e10d",
    dtype="bfloat16",
    tensor_parallel_size=64,
    enable_expert_parallel=True,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "ep_degree": 16,
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
for output in llm.generate(["The capital of France is"], sampling_params):
    print(output.outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 64, LNC 2, EP 16)   | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/stepfun-ai/step3/tree/e2d67fc936dc60f8f606f2429728f1dea503e10d>
  — the checkpoint that the tests use, at the pinned revision. The model card
  lists the Apache-2.0 license.

Other Step3 checkpoints are untested. The config and the factory reject a
dtype, quantization or KV cache dtype other than BF16, a KV head count other
than 1, a RoPE type other than the default, `norm_expert_weight` true, a
`moe_top_k` outside `[1, moe_num_experts]`, MoE layer indices outside the
layer range, speculative decoding, a TP degree that does not divide the Q
heads or the intermediate sizes, an EP degree that does not divide the
experts or the TP degree, and a chunked prefill without segmented prefill.

## Testing

The tests load this folder's code by file location through
`test/_local_src.py`, so they need no particular working directory. Every
contrib model names its tests after the template, so collect one model per
invocation, or pass `--import-mode=importlib`. The tests read the pinned
checkpoint from `STEP3_CHECKPOINT_DIR` (a local snapshot) when it is set, and
from the Hugging Face Hub otherwise; the unit tests read only the config, the
index, the tokenizer files and the safetensors headers.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP
64, LNC 2 and EP 16 and validates its logits for two prompts,
`"The color of the sky is"` (6 tokens) and
`"The human genome contains approximately three billion base pairs of DNA, ..."`
(24 tokens), with 16 generated tokens each, at a 2048-token model length,
batch 1 and batch 4. transformers 5.17 has no class for `step3_vl` and an FP32
copy of the 321B parameters would need about 1.3 TB of host memory, so the
reference is the torch implementation of the checkpoint's `modeling_step3.py`
text forward in `test/step3_reference.py`, passed to
`get_cached_reference_goldens` as its `compute_fn`. It keeps the BF16 weights
(about 640 GB of host memory), casts each weight to FP32 or BF16 on use, and
computes the attention softmax in FP32. The test packs the logits with its own
`_full_vocab_generate_fn`, because the model scores 128,815 ids and the
tokenizer reports 128,000 base ids; the comparison and the tolerance map are
the plugin's.

The test asserts `result.passed` with the template tolerance map, and then
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every prompt: the largest Neuron
error of each prompt against FP32 stays below 1.5 times the largest error of
its CPU BF16 reference. `result.passed` is true when every prompt passes its
two-way check, or when `agg_sigma_ratio` is at most 1.0, or when `agg_bc`
passes. The test needs one `trn2.48xlarge`, registers the architecture in its
own process, and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or
`fork`:

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/step3/test/integration/test_model.py \
    -v -s --timeout=36000
```

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device. It covers the registration and the
pinned revision (`test_registration.py`), the config and the rejected
configurations (`test_config.py`), the weight mappings against the safetensors
headers of the pinned revision at TP 64 with EP 16, including the
12,127,856,640 bytes of BF16 parameters of a rank (`test_weight_mapping.py`),
the attention at TP 1, 2, 4 and 8 and the experts at TP 1, TP 8 and TP 8
with EP 2 (`test_components.py`), a tiny checkpoint through `load_weights`
(`test_tiny_model.py`), and a tiny checkpoint with the full vocabulary served
by `LLM(...)` at TP 8 and EP 2, for the two test prompts and for a 700-token
prompt in 512-token segmented-prefill chunks (`test_engine_cpu.py`). The
logits are checked against `test/step3_reference.py`.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/step3/test/unit -v
```

### Optional: module tests

This folder has no module tests. `test/unit/test_components.py` checks the
attention and the experts on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

All results come from one run on one `trn2.48xlarge`: the unit tests, the
integration test, then the serve command under Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2`) | 64 (EP 16) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The checkpoint is at the pinned revision: the integration test read a local
snapshot through `STEP3_CHECKPOINT_DIR`, and the server loaded the Hub id with
`--revision`. The workers log `Compiling at logical NC config 2` and 11.29 GiB
of model weights per rank, of 24.00 GiB of HBM per logical NeuronCore.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native` | 44 passed, 0 failed, 0 skipped (201.11 s) |
| `test_model_accuracy[1-2048]` | TP 64, LNC 2, EP 16, BF16, batch 1, model length 2,048, one-step prefill, 2 prompts (6 and 24 tokens) × 16 greedy tokens | PASSED (1179.198 s, including the CPU reference): `agg_sigma_ratio` 0.9737 ≤ 1.0, `pp_max_linf_1.5x` and `pp_max_l2_1.5x` 2/2; two-way check 1/2 prompts; no argmax divergence |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (487.463 s): `agg_sigma_ratio` 0.7594 ≤ 1.0, `pp_max_linf_1.5x` and `pp_max_l2_1.5x` 2/2; two-way check 1/2 prompts; no argmax divergence |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/step3` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, one 1,451-token prompt (a synthetic ledger of 54 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 512 completion tokens (1,963 of the 2,048 positions), `finish_reason` `length`, 22.5 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0092 at token 15 | 0.0242 at token 2 | 0.0455 at token 2 | 0.0594 at token 2 | 0.0000 (none) |
| `[1-2048]` | 2/2, `The human genome contains approximately three billion base pairs of DNA, ...` | FAILED | 0.0514 (> 0.03) at token 6 | 0.0514 (> 0.05) at token 6 | 0.0644 at token 6 | 0.0680 at token 6 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0135 at token 15 | 0.0401 at token 2 | 0.0679 at token 2 | 0.0871 at token 2 | 0.0000 (none) |
| `[4-2048]` | 2/2, `The human genome contains approximately three billion base pairs of DNA, ...` | FAILED | 0.0346 (> 0.03) at token 3 | 0.0485 at token 2 | 0.0619 at token 3 | 0.0632 at token 2 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token is the generated token (0 is the
first). The per-row maxima of `[4-2048]` are the same in all 4 rows. The only
tokens outside the bounds are generated token 6 of prompt 2 in `[1-2048]` and
generated token 3 of prompt 2 in `[4-2048]` (all 4 rows).

Error against the FP32 reference, max over the 16 generated tokens (the log
prints batch row 0):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0888 | 0.0325 | 0.37x | 0.0479 | 0.0482 | 1.01x |
| `[1-2048]` | 2/2 | 0.0612 | 0.0678 | 1.11x | 0.1168 | 0.1324 | 1.13x |
| `[4-2048]` | 1/2 | 0.0888 | 0.0289 | 0.33x | 0.0479 | 0.0482 | 1.01x |
| `[4-2048]` | 2/2 | 0.0612 | 0.0508 | 0.83x | 0.1168 | 0.0605 | 0.52x |

Both cases pass `result.passed` on the aggregate σ-ratio (0.9737 and 0.7594),
not on the per-prompt two-way check, and `agg_bc` is FAIL in both; the
asserted `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both. At generated
token 6 of prompt 2 in `[1-2048]` the Neuron error against FP32 (L-inf 0.0678,
L2 0.1324) is 2.76x and 3.06x the CPU BF16 error at that token (0.0245 and
0.0432), and below 1.5 times the largest CPU BF16 error of the prompt (0.0612
and 0.1168), the bound of `pp_max_*`. Informational, `[1-2048]` / `[4-2048]`:
`pp_tok_linf_1.5x` and `pp_tok_l2_1.5x` 1/2 / 1/2; `agg_l2_1.5x` and
`agg_linf_1.5x` FAIL / PASS.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
one request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output. First 60 characters of each output, as a Python string literal:

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. 法国的首都是巴黎。\n\nThe capital of the United<think>\n\nStates '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= <think>\n\n</think>\n\nTo solve this problem, we n'` |

The long-prompt smoke checks only the prompt length, the completion length and
the finish reason; its output, which starts
`' : <think>\n\n</think>\n\n### Detailed Ledger Summary Report\n\nTh'`, is not
compared with a reference.

### Exceptions

- Prompt 2 is over the two-way K5 bound at one generated token in both cases
  (and over K50 at batch 1); both cases pass on the aggregate σ-ratio, with
  the asserted per-prompt checks 2/2.
- Only TP 64 at LNC 2 with EP 16 on one `trn2.48xlarge` ran on a device.
  Other TP and EP degrees, LNC 1 and more than one node are untested; TP 1, 2,
  4 and 8, and EP 2 at TP 8, run in the CPU unit tests only, for tiny
  checkpoints.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Logit accuracy beyond the first 16 generated tokens of the two short
  prompts (sequences of at most 40 tokens), and batch sizes other than 1 and
  4, are untested. The long-prompt serve smoke reaches 1,963 positions but
  checks only the lengths. Model lengths above 2048 tokens (up to the 65,536
  of the checkpoint config) are untested.
- Image input is not implemented.
- Only `/v1/completions` ran. The chat template and `/v1/chat/completions` are
  untested.
- Not tested on a device: quantization and the FP8 KV cache (neither
  implemented), prefix caching, segmented prefill (CPU unit tests only),
  decode context-length buckets, LoRA, async scheduling, non-greedy on-device
  sampling, and a dataset accuracy evaluation. Speculative decoding is
  rejected.
- The offline `LLM(...)` example is not run as written; the integration test
  builds its engine with the same TP, LNC, EP, lengths and buckets from a
  local snapshot, with the logit-validation arguments.
