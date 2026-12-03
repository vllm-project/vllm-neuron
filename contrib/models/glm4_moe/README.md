# Glm4Moe (GLM-4.5-Air, Text)

Serve [GLM-4.5-Air](https://huggingface.co/zai-org/GLM-4.5-Air)
(`Glm4MoeForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism on one `trn2.48xlarge`. GLM-4.5-Air is
a mixture-of-experts decoder with about 106B parameters (about 12B active per
token): 46 layers, 128 routed experts with top-8 sigmoid routing and one
shared expert, and grouped-query attention with 96 query and 8 KV heads.
`src/README.md` describes the architecture, the implementation and the status
of each feature.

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
`Glm4MoeForCausalLM` in every vLLM process. `vllm serve` and `LLM(...)` then
find the architecture with no other setup.

vLLM 0.32.0 ships its own `Glm4MoeForCausalLM`. While this folder is
installed, the entry point replaces that registry entry with the Neuron class
(`pip uninstall vllm-neuron-contrib-glm4-moe` removes it). The Neuron class
runs BF16 checkpoints without QK-norm only, supports tensor parallelism only
(no expert parallelism outside the TP group, no pipeline or data parallelism,
no LoRA), and does not load the multi-token prediction (MTP) layer, so
speculative decoding with vLLM's `Glm4MoeMTPModel` draft is not supported. It
needs `--max-num-batched-tokens` of at least `--max-model-len`, so that each
prompt prefills in one step, unless segmented prefill
(`kv_segment_size_buckets`) is on, which is untested on Neuron.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host; it listens on port 8000. The first start compiles the
Neuron graphs of 46 layers, so the time limits for the engine start and for
one model execution are raised. `NEURON_LOGICAL_NC_CONFIG` must match
`logical_nc_config`.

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
  of a `trn2.48xlarge`. The model pads the 12 Q heads of each KV group to 16
  slots, so each rank holds 4 Q slots, 1 KV head, 4 of the 128 routed experts
  and 7.03 GB (6.55 GiB) of BF16 weights. The model builds only at TP 8, 16
  and 32 (see `src/README.md`, "Parallelism"); TP 64 and TP 128 do not divide
  the 96 heads, which vLLM checks before it builds the model.
- `"logical_nc_config": 2` gives each rank 24 GiB of HBM. At the
  0.32.0.1.3.0 default, LNC 1, a rank has 12 GiB; LNC 1 is untested.
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[4]` limit
  the compile to one prefill graph and one decode graph. A shorter prompt
  pads to the 2,048-token prefill graph, and a single request runs in the
  batch-4 decode graph.
- `all_greedy` makes every request greedy, whatever its `temperature`.
  Sampled decoding is untested.
- `--no-enable-prefix-caching`: vLLM Neuron 0.32.0.1.3.0 refuses prefix
  caching without segmented prefill.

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

## Example Checkpoints

- <https://huggingface.co/zai-org/GLM-4.5-Air>, revision
  `a24ceef6ce4f3536971efe9b778bdaa1bab18daa`, the only checkpoint with
  recorded runs. The integration test pins this revision (set
  `GLM4_MOE_CHECKPOINT_DIR` to a local snapshot of it to skip the download).
  The checkpoint license is MIT.

Other `Glm4MoeForCausalLM` checkpoints were not run. `zai-org/GLM-4.5`,
`zai-org/GLM-4.6` and `zai-org/GLM-4.7` (92 layers, 160 experts) set
`use_qk_norm: true`, which the factory rejects. The factory also rejects a
quantized or non-BF16 checkpoint, and a config with `attention_bias: false`,
`tie_word_embeddings: true`, a `hidden_act` other than `silu`, `n_group` or
`topk_group` other than 1, a RoPE type other than `default`, or more than 16
Q heads per KV head.

## Testing

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge` (TP
32 at LNC 2). The reference (the transformers `Glm4MoeForCausalLM`) runs on
the host CPU in FP32 and in BF16; the FP32 model needs about 430 GB of host
memory. Set `GLM4_MOE_CHECKPOINT_DIR` to a local snapshot of the pinned
revision, and `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits
between runs:

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 \
    pytest contrib/models/glm4_moe/test/integration/test_model.py \
    -v -s --timeout=21600
```

The integration test does not need the `pip install`: it registers the factory
itself before it builds the engine, and vLLM's engine-core and worker
processes inherit that registration through the default `fork` start method.
The test fails early when `VLLM_WORKER_MULTIPROC_METHOD` is set to another
method.

The two cases, `test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]`
(batch 1 and batch 4, 2,048-token model length), validate 16 decoded tokens
for two short prompts with the template tolerance map (K5 0.03, K50 0.05,
K1000 0.08, All 0.09, atol 1e-5). The model scores 151,552 ids, more than the
tokenizer reports, so the test requests the logprobs of every id and packs
them into rows of the model's width. The test asserts `result.passed`.

Every contrib folder has a `test/integration/test_model.py`, so collect one
contrib model per pytest run, or pass `--import-mode=importlib`.

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no GLM-4.5-Air weights:

- `test_loading.py` (36 tests): the entry point, the config mapping, the
  factory rejections, and the 46-layer model of one rank at TP 32 on the meta
  device, including weight mappings that cover the 17,925 tensor names of the
  published checkpoint without the MTP layer.
- `test_components.py` (29 tests): the padded head layout, the partial-RoPE
  permutation, the attention, the dense MLP, the router and the MoE block
  against the transformers modules on a tiny configuration, summed over 2 to
  32 TP ranks.
- `test_tiny_e2e.py` (1 test): a random-weight tiny checkpoint served through
  vLLM in CPU mode at TP 8 and batch 2, with the logits checked against
  transformers in FP32 and BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/glm4_moe/test/unit/ -v
```

This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

One run of the code in this folder on one `trn2.48xlarge` at TP 32 and LNC 2:
the CPU unit tests, the integration test, then the serve command under Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 32 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0. Checkpoint:
`zai-org/GLM-4.5-Air` at revision `a24ceef6ce4f3536971efe9b778bdaa1bab18daa`.
Every worker logs `Neuron HBM: 6.56 GiB used, 17.44 GiB free (trn2, LNC 2)`
and 6.55 GiB of model weights per rank, and vLLM logs a KV cache of 301,984
tokens in both integration cases and in the server.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance | 66 passed, 0 failed, 0 skipped (13.64 s) |
| `test_model_accuracy[1-2048]` | TP 32, LNC 2, batch 1, model length 2,048, 2 prompts of 6 and 11 tokens × 16 greedy tokens | PASSED (546.625 s) |
| `test_model_accuracy[4-2048]` | The same at batch 4 (each prompt in all 4 rows) | PASSED (591.486 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/glm4_moe` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server: one 1,455-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 512 completion tokens, `finish_reason` `length`, 17.0 s |

The engine start of the two integration cases took 319.79 s and 400.24 s,
mostly graph compilation (318.48 s and 398.98 s).

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0101 at token 12 | 0.0230 at token 12 | 0.0230 at token 12 | 0.0299 at token 1 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0235 at token 12 | 0.0237 at token 14 | 0.0265 at token 14 | 0.0298 at token 14 | none (max 0.0000) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0158 at row 2, token 12 | 0.0202 at row 3, token 9 | 0.0232 at row 2, token 9 | 0.0391 at row 3, token 9 | none in any row (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0226 at row 0, token 10 | 0.0226 at row 0, token 10 | 0.0295 at row 0, token 14 | 0.0301 at row 3, token 8 | none in any row (max 0.0000) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first), row = batch row of `[4-2048]`. Both cases pass on the per-prompt
two-way check, with no argmax divergence; in every row the Neuron greedy
tokens equal the FP32 tokens from token 0 to token 14. The aggregate σ-ratio
is 0.8925 in `[1-2048]` and 0.9000 in `[4-2048]`; `agg_bc` is FAIL in both.
The 4 rows of a prompt in `[4-2048]` hold the same tokens but do not give
identical logits (Max K5 of prompt 1 in rows 0 to 3: 0.0075, 0.0096, 0.0158
and 0.0101); every row passes every bound.

Error against the FP32 reference (batch row 0, max over the 16 generated
tokens, with the token where it peaks):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0311 (token 1) | 0.0219 (token 12) | 0.70x | 0.0390 (token 7) | 0.0313 (token 9) | 0.80x |
| `[1-2048]` | 2/2 | 0.0279 (token 1) | 0.0257 (token 9) | 0.92x | 0.0360 (token 1) | 0.0321 (token 9) | 0.89x |
| `[4-2048]` | 1/2 | 0.0311 (token 1) | 0.0295 (token 9) | 0.95x | 0.0390 (token 7) | 0.0357 (token 9) | 0.92x |
| `[4-2048]` | 2/2 | 0.0279 (token 1) | 0.0239 (token 14) | 0.86x | 0.0360 (token 1) | 0.0274 (token 1) | 0.76x |

`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both cases. The test does
not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt:

| Prompt | Start of the completion (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. It is one of the most famous cities in the world. Pa'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 1: \n        return n \n    else: \n        retur'` |

One request with all 3 prompts at `max_tokens` 16 returned a prefix of these
outputs for prompts 2 and 3. For prompt 1 it returned
`' Paris. The capital of France is Paris. The capital of France is Paris.'`,
which differs from the single-request output after `' Paris.'`.

### Model configuration

The tested configuration is TP 32 at LNC 2 on one `trn2.48xlarge`, a maximum
model length of 2,048 with a matching batched-token limit (each prompt
prefills in one step), one 2,048-token prefill bucket, a decode bucket equal
to `--max-num-seqs` (1 or 4), greedy on-device sampling, and prefix caching
and async scheduling off.

### Exceptions

- **Untested parallelism.** TP 8 and TP 16 on Neuron (TP 8 runs only in the
  CPU unit tests, on a tiny model), LNC 1, and more than one node.
- **Context.** Logit accuracy is validated only for the two short prompts of
  the integration test. The long-prompt serve smoke checks the token counts
  and the finish reason, not the logits or the text. Model lengths other than
  2,048, up to the 131,072 positions of the config, are untested.
- **Batching.** Batch sizes other than 1 and 4, and batches of different
  prompts, are untested for accuracy on Neuron. The rows of one decode batch
  do not give identical logits for the same input, and the 3-prompt serve
  request changed the greedy output of one prompt.
- **Segmented prefill** runs only in the CPU unit tests, at the
  attention-module level.
- **Offline example.** The `LLM(...)` example under Usage was not run as
  written. The `[4-2048]` case builds `LLM(...)` with the same parallelism,
  length, batch, LNC and bucket arguments, plus its own registration and the
  logit arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- **Not tested or not supported:** quantization (refused), the FP8 KV cache,
  prefix caching, LoRA, the MTP layer and speculative decoding, non-greedy
  on-device sampling, asynchronous scheduling, chat-template prompts and the
  chat endpoint, a dataset accuracy evaluation, Trn3, other vLLM Neuron
  versions and other checkpoints.
