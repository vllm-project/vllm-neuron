# Molmo2 (text decoder, Molmo2-8B)

Serve the text path of `allenai/Molmo2-8B` (the Qwen3-style text decoder and
its `lm_head`, in BF16) with vLLM on AWS Trainium through the `vllm-neuron`
plugin. The vision encoder, the attention pooling and the projector are not
implemented: the model takes text in and gives text out. The implementation is
in `src/`, and `src/README.md` describes the architecture and the kernel
paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/molmo2
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
runs in every vLLM process (the front end, the engine core and each Neuron
worker) and registers two things:

- The factory of this folder for `Molmo2ForConditionalGeneration`, the
  architecture in the checkpoint's `config.json`. vLLM ships its own class for
  this architecture, which takes text, image and video input. While the
  package is installed, this registration replaces it with the Neuron text
  decoder, so vLLM does not accept image or video input for the architecture.
- The config class of `src/hf_config.py` for the model type `molmo2`, with
  `transformers.AutoConfig`. The checkpoint names its config class through
  `auto_map` (remote code); `AutoConfig` prefers the registered class, so
  `--trust-remote-code` is not needed, and the commands below do not pass it.
  The tokenizer loads from the checkpoint's `tokenizer.json`.

`vllm serve` and `LLM(...)` then find the architecture with no other setup.
The factory does not implement vLLM's multimodal interface, so vLLM serves the
checkpoint as a text model, and the weight loading skips the vision tensors.

The configuration of the tests and of the commands below is tensor
parallelism 16 at LNC 1 on one `trn2.48xlarge` (16 of the 128 logical
NeuronCores that the instance has at LNC 1), with a model length of 2048
tokens. 32 Q heads and 8 KV heads give each rank 2 Q heads and 1 KV head, and
each KV head is on 2 ranks. The checkpoint stores FP32 weights; the model
casts them to BF16 at load time.

### Serve with the OpenAI-compatible server

The first start compiles the graphs before the engine reports ready. The
integration test raises these timeouts unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve allenai/Molmo2-8B \
    --host 127.0.0.1 --port 8000 \
    --revision e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--dtype bfloat16` is required. The checkpoint's `config.json` sets
  `float32`, and the factory rejects a serving dtype other than BF16.
- `--max-num-batched-tokens` equal to `--max-model-len` prefills a prompt in
  one step. Without segmented prefill (`kv_segment_size_buckets`), the
  factory rejects a smaller token budget.
- `"logical_nc_config": 1` sets LNC 1 explicitly. It is the default of vLLM
  Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size. A
  prefill bucket must be a multiple of the TP degree (sequence parallelism).
- `--revision` pins the config and the tokenizer only: the vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the default branch. To
  serve the pinned weights, download that revision and pass its local
  directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "allenai/Molmo2-8B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="allenai/Molmo2-8B",
    revision="e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b",
    dtype="bfloat16",
    tensor_parallel_size=16,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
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
| Trn2                   | Working (TP 16, LNC 1)          | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/allenai/Molmo2-8B/tree/e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b>
  — the checkpoint that the tests use, pinned at revision
  `e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b`.

License: the model card lists the license as Apache 2.0 and states that the
model is intended for research and educational use in accordance with Ai2's
Responsible Use Guidelines.

Other Molmo2 checkpoints are untested. The config and the factory reject an
activation other than SiLU, post-norm blocks (`norm_after`), a QK norm other
than the per-head `qwen3` form, scaled RoPE (`rope_scaling` or
`rope_scaling_layers`), projection bias, a tied `lm_head`, a serving dtype or
quantization other than BF16, an FP8 KV cache, data or decode context
parallelism, and a TP degree that does not shard the heads, the intermediate
size and the vocabulary.

## Testing

The integration test builds a vLLM engine with `LLM(...)` at TP 16 and LNC 1
and validates its logits against a HuggingFace reference: `transformers`'
`Qwen3ForCausalLM` with the checkpoint's text tensors (the fused `att_proj`
split into Q, K and V, the fused `ff_proj` split into up and gate, the
two-part token embedding and the untied `lm_head`), which is what the
checkpoint's own model computes for token ids without image inputs. The BF16
reference casts the weights and keeps the RoPE inverse frequencies in FP32, as
`from_pretrained(dtype=torch.bfloat16)` does. The test runs two short prompts
with 16 generated tokens each at a 2048-token model length, batch 1 and batch
4: `The human genome contains approximately three billion base pairs of DNA,
encoding the genetic instructions for building and maintaining a human
organism.` and `A short summary of the history of the printing press:`. The
genome sentence replaces the template prompt `The color of the sky is`, on
which the FP32 logits of this checkpoint are themselves outside `TOL_MAP`
against its CPU BF16 reference (K50 0.0524 at generated token 10). The test
asserts `result.passed` of `multi_prompt_logit_validation`. It needs 16
logical NeuronCores (LNC 1) of one `trn2.48xlarge`:

```bash
VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/molmo2/test/integration/test_model.py \
    -v -s --timeout=10800
```

The test registers the config class and the architecture in its own process,
so it does not need the `pip install`. vLLM's engine core and workers inherit
that registration through the `fork` start method; the test fails early when
`VLLM_WORKER_MULTIPROC_METHOD` is set to anything else.

The tests read the pinned checkpoint from `MOLMO2_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
at the pinned revision otherwise, without the checkpoint's Python files. They
load `src/` by file location through `test/_local_src.py`, so they need no
particular working directory. Collect one contrib model per pytest
invocation, or pass `--import-mode=importlib`, because every contrib model has
a `test/integration/test_model.py`.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device:

- `test_registration.py`: the entry point, `register()` (which replaces vLLM's
  class), the config parse without remote code (through `transformers` and
  through vLLM), vLLM's model config of the pinned checkpoint, vLLM's view of
  the factory as a text generation model, and the pinned revision.
- `test_config.py`: the config of the pinned checkpoint in each form, the
  rejected configurations, the TP degrees and the factory's checks.
- `test_weight_mapping.py`: the weight mapping against the tensor names and
  shapes of the pinned checkpoint, the mapping of the HF reference, the fused
  `att_proj` and O loaders at TP 1, 2, 4, 8 and 16, the `ff_proj` loaders and
  the two-part embedding loader.
- `test_tiny_model_cpu.py`: a tiny random FP32 checkpoint with the Molmo2 key
  layout (8 Q heads and 2 KV heads, so that TP 4 gives each rank the per-rank
  head geometry of TP 16 for Molmo2-8B) on 4 CPU ranks. It checks that the
  weight shards reassemble the checkpoint and that the logits match the HF
  reference (three-way) for a padded prefill, a two-chunk segmented prefill
  and batch-2 decode.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/molmo2/test/unit -v
```

This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-05)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `allenai/Molmo2-8B` at the pinned revision `e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU, `MOLMO2_CHECKPOINT_DIR` set to the pinned snapshot | 46 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 16, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts of 24 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED, 2/2 prompts |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED, 2/2 prompts |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | Passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,447-token prompt (a synthetic ledger of 46 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 1,447 prompt tokens, 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, the human genome sentence | PASSED | 0.0220 at token 3 | 0.0262 at token 13 | 0.0220 at token 0 | 0.0106 at token 3 | 0.0000 (no divergence) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0246 at token 9 | 0.0248 at token 10 | 0.0213 at token 12 | 0.0123 at token 12 | 0.0000 (no divergence) |
| `[4-2048]` | 1/2, the human genome sentence | PASSED | 0.0220 at token 3 | 0.0262 at token 13 | 0.0220 at token 0 | 0.0106 at token 3 | 0.0000 (no divergence) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0246 at token 9 | 0.0248 at token 10 | 0.0213 at token 12 | 0.0123 at token 12 | 0.0000 (no divergence) |

Token 0 is the first generated token, and all 4 batch rows of `[4-2048]` (64 tokens per prompt)
give the same values as `[1-2048]`. Both cases pass on the per-prompt two-way check (2/2 prompts);
the aggregate `agg_sigma_ratio` is 1.1753 in both, above 1.0, `agg_bc` is FAIL in both, and
`pp_max_linf_1.5x` is 2/2 and `pp_max_l2_1.5x` 1/2 (prompt 2 is over it) in both.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. Paris is a beautiful city with many famous landmarks'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output, 32 characters) |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

The long-prompt completion starts `' Here is a detailed report summarizing the ledger by depot:\n'`
and goes on with the records of each depot.

### Exceptions

- **Modalities.** Text only: the vision encoder, the attention pooling and the projector are not
  implemented, so a request with an image or a video is not supported.
- **Prompt format.** The checkpoint's HF processor puts `<|im_end|>` (its BOS token) before every
  prompt; the tokenizer, vLLM and the tests do not. Prompts with it and chat requests are untested.
- **Parallelism and hardware.** Only TP 16 at LNC 1 on Trn2 runs on device (the CPU tests run TP 4
  on a tiny model); other TP sizes, LNC 2, multi-node, Trn3 and other plugin versions are untested.
- **Context length.** Logits are validated up to 40 positions at a 2,048-token `max_model_len`, and
  the long-prompt smoke (1,959 positions) checks only token counts; lengths above 2,048 (up to 36,864) are untested.
- **Prefill and caching.** Every device run prefills each prompt in one step. Segmented (chunked)
  prefill runs only in the CPU test, and prefix caching is untested.
- **Features.** BF16 only, no quantization; the factory rejects an FP8 KV cache and the forward rejects
  speculative decoding. Untested: non-greedy sampling, structured outputs, LoRA, dataset evaluation.
