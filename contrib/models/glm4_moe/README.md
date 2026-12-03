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

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 32 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `zai-org/GLM-4.5-Air` at revision `a24ceef6ce4f3536971efe9b778bdaa1bab18daa`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance | 66 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 32, LNC 2, batch 1, model length 2,048, 2 prompts of 6 and 11 tokens × 16 greedy tokens | PASSED, 2/2 prompts within every bound |
| `test_model_accuracy[4-2048]` | The same at batch 4 (each prompt in all 4 rows) | PASSED, 2/2 prompts within every bound in all 4 rows |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/glm4_moe` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server: one 1,455-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 512 completion tokens, `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0101 at token 12 | 0.0230 at token 12 | 0.0230 at token 12 | 0.0299 at token 1 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0235 at token 12 | 0.0237 at token 14 | 0.0265 at token 14 | 0.0298 at token 14 | none (max 0.0000) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0158 at row 2, token 12 | 0.0202 at row 3, token 9 | 0.0232 at row 2, token 9 | 0.0391 at row 3, token 9 | none in any row (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0226 at row 0, token 10 | 0.0226 at row 0, token 10 | 0.0295 at row 0, token 14 | 0.0301 at row 3, token 8 | none in any row (max 0.0000) |

Neuron against the CPU BF16 reference; token is the generated token (0 is the
first) and row is the batch row of `[4-2048]`. Both cases pass on the
per-prompt two-way check (2/2 prompts, in all 4 rows of `[4-2048]`); the
aggregate σ-ratio is 0.8925 and 0.9000 (≤ 1.0), `pp_max_linf_1.5x` is 2/2 and
2/2, `pp_max_l2_1.5x` is 2/2 and 2/2, and `agg_bc` is FAIL in both.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt:

| Prompt | Start of the completion (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. It is one of the most famous cities in the world. Pa'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 1: \n        return n \n    else: \n        retur'` |

The long-prompt smoke checks the token count and the finish reason only, not
the logits or the text.

### Model configuration

The tested configuration is TP 32 at LNC 2 on one `trn2.48xlarge`, a maximum
model length of 2,048 with a matching batched-token limit (each prompt
prefills in one step), one 2,048-token prefill bucket, a decode bucket equal
to `--max-num-seqs` (1 or 4), greedy on-device sampling, and prefix caching
and async scheduling off.

### Exceptions

- **Untested setups:** TP 8 and 16 on Neuron (TP 8 runs only in the CPU unit
  tests), LNC 1, more than one node, Trn3, and other vLLM Neuron versions.
- **Context:** logits are validated only for the two short prompts; model
  lengths other than 2,048 (the config has 131,072 positions) are untested.
- **Batching:** batch sizes other than 1 and 4, and mixed-prompt batches, are
  untested; a 3-prompt serve request changed the greedy output of prompt 1.
- **Prefill and caching:** prefix caching, the FP8 KV cache, and chunked or
  segmented prefill (CPU unit tests only) are untested on Neuron.
- **Not supported:** quantization (refused), QK-norm checkpoints (GLM-4.5,
  GLM-4.6, GLM-4.7), LoRA, the MTP layer and speculative decoding.
- **Not tested:** non-greedy sampling, the chat endpoint, a dataset accuracy
  evaluation, other checkpoints, and the `LLM(...)` example as written.
