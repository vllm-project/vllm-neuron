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
parallelism 16 at LNC 1 on one `trn2.48xlarge`: 16 logical NeuronCores (16
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 32 Q heads and 8 KV heads give each rank 2 Q heads and 1 KV head, and
each KV head is on 2 ranks. The checkpoint stores FP32 weights; the model
casts them to BF16 at load time. After the BF16 text decoder and `lm_head`
weights load, each rank uses 0.99 GiB of its 12 GiB of HBM. The model length
is 2048 tokens, and a prompt prefills in one step (`--max-num-batched-tokens`
equals `--max-model-len`).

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
  — the checkpoint that the tests use, at revision
  `e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b`, which the tests pin.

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
4: the human genome sentence and
`A short summary of the history of the printing press:`. The genome sentence
replaces the template prompt `The color of the sky is`, on which the FP32
logits of this checkpoint are themselves outside `TOL_MAP` against its CPU
BF16 reference (K50 0.0524 at generated token 10). The test asserts
`result.passed` of `multi_prompt_logit_validation`. It needs 16 logical
NeuronCores (LNC 1) of one `trn2.48xlarge`:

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

Checkpoint: `allenai/Molmo2-8B` at the pinned revision
`e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b`. The tests read a local snapshot
of that revision (`MOLMO2_CHECKPOINT_DIR`), and the server loaded the Hub id
with `--revision`. TP 16 uses 16 of the 128 logical NeuronCores of the
instance. The integration test and the server also ran with
`NEURON_LOGICAL_NC_CONFIG=1` and `VLLM_NEURON_BACKEND=neuron_native` in the
environment, and every worker reported LNC 1. After the weights load, each of
the 16 ranks uses 0.99 GiB of its 12 GiB of HBM. neuronx-cc compiles every
graph at the default `-O2`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU, `MOLMO2_CHECKPOINT_DIR` set to the pinned snapshot | 46 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 16, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts of 24 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED in 301.2 s (145.2 s of HF reference logits on the host CPU, 84.7 s of graph compilation), on the per-prompt two-way check (2/2 prompts) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED in 225.4 s (66.3 s of graph compilation; the reference logits load from the golden cache), on the per-prompt two-way check (2/2 prompts) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/molmo2`; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,447-token prompt (a synthetic ledger of 46 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length`, 4.9 s |

#### Logit validation

Prompt 1 is `The human genome contains approximately three billion base pairs of DNA,
encoding the genetic instructions for building and maintaining a human
organism.` (24 tokens), and prompt 2 is
`A short summary of the history of the printing press:` (11 tokens).

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, human genome | PASSED | 0.0220 at token 3 | 0.0262 at token 13 | 0.0220 at token 0 | 0.0106 at token 3 | 0.0000 (no divergence) |
| `[1-2048]` | 2/2, printing press | PASSED | 0.0246 at token 9 | 0.0248 at token 10 | 0.0213 at token 12 | 0.0123 at token 12 | 0.0000 (no divergence) |
| `[4-2048]` | 1/2, human genome | PASSED | 0.0220 at token 3 | 0.0262 at token 13 | 0.0220 at token 0 | 0.0106 at token 3 | 0.0000 (no divergence) |
| `[4-2048]` | 2/2, printing press | PASSED | 0.0246 at token 9 | 0.0248 at token 10 | 0.0213 at token 12 | 0.0123 at token 12 | 0.0000 (no divergence) |

Tokens are generated tokens (0 is the first). All 4 batch rows of `[4-2048]`
give the same values (64 tokens per prompt, 4 × 16), the same as `[1-2048]`.
Both cases passed on the per-prompt two-way check, with both prompts within
every bound, not on the aggregate score: `agg_sigma_ratio` is 1.1753 in both
cases, above 1.0, and `agg_bc` failed in both. `pp_max_linf_1.5x` is 2/2 and
`pp_max_l2_1.5x` is 1/2 in both cases (prompt 2 is over it); the test asserts
only `result.passed`. The CPU BF16 reference casts only the parameters to
BF16 and keeps the RoPE inverse frequencies (`rotary_emb.inv_freq`) in FP32,
as a `from_pretrained(dtype=torch.bfloat16)` load and the Neuron model do.

Error against the FP32 reference, max over the 16 generated tokens of batch
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0110 (token 6) | 0.0108 (token 4) | 0.98x | 0.0064 (token 6) | 0.0082 (token 14) | 1.28x |
| `[1-2048]` | 2/2 | 0.0104 (token 12) | 0.0152 (token 12) | 1.46x | 0.0052 (token 12) | 0.0091 (token 12) | 1.75x |
| `[4-2048]` | 1/2 | 0.0110 (token 6) | 0.0108 (token 4) | 0.98x | 0.0064 (token 6) | 0.0082 (token 14) | 1.28x |
| `[4-2048]` | 2/2 | 0.0104 (token 12) | 0.0152 (token 12) | 1.46x | 0.0052 (token 12) | 0.0091 (token 12) | 1.75x |

Per token, the largest ratio is the L2 error at generated token 12 of prompt
1 (2.51x in both cases), where the CPU BF16 L2 error is 0.0019, the smallest
of that prompt.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per raw
prompt; the first 60 characters of each output:

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. Paris is a beautiful city with many famous landmarks'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output, 32 characters) |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

The long-prompt completion starts
`' Here is a detailed report summarizing the ledger by depot:\n'` and goes on
with the records of each depot (day, action, units, goods and weather). That
smoke checks only the token counts and the finish reason, and the serve
outputs are not checked against a reference.

### Exceptions

- **Image and video input.** The vision encoder, the attention pooling and the
  projector are not implemented. A request with an image or a video is not
  supported.
- **The first token of a prompt.** The checkpoint's HF processor puts
  `<|im_end|>` (its BOS token) before every prompt, also a text-only one. The
  tokenizer (`add_bos_token` false) and vLLM's text prompt path do not, and
  the tests send their prompts without it. A client that wants the processor's
  input can start the prompt text with `<|im_end|>`; that form is untested.
- **Other tensor-parallel sizes.** TP 16 is the only device setup. The TP 16
  per-rank head geometry runs in the CPU tests at TP 4 on a tiny model; TP 1,
  2, 4 and 8 are built only in the loader tests and are untested on a device.
- **LNC 2, Trn3, more than one node, and other plugin versions** are
  untested.
- **The L2 error of prompt 2.** On the printing-press prompt, the Neuron L2
  error against FP32 is 1.75x the CPU BF16 L2 error (`pp_max_l2_1.5x` 1/2 in
  both cases). The test passes on the per-prompt two-way check and does not
  assert the `pp_max_*` counts.
- **Contexts longer than the tested prompts.** The logit test validates two
  short prompts (24 and 11 tokens) with 16 generated tokens each, up to 40
  positions, under a 2,048-token `max_model_len`. Logit accuracy for longer
  sequences, up to the 2,048 positions, is untested; the long-prompt serve
  smoke reaches 1,959 positions and checks only the prompt and completion
  lengths, not the output.
- **Context beyond 2,048 tokens.** `max_position_embeddings` is 36,864, and
  every length above 2,048 is untested.
- **Chunked and segmented prefill.** Every device test sets
  `max_num_batched_tokens` to `max_model_len`, so each prompt prefills in one
  step. The segmented prefill path runs only in the CPU test. Without
  segmented prefill, the factory rejects `max_num_batched_tokens` below
  `max_model_len`.
- **Prefix caching** is untested; every test turns it off.
- **Quantization.** BF16 weights only. The factory rejects an FP8 KV cache.
- **Sampling.** The tests use greedy on-device sampling (`"all_greedy":
  true`); non-greedy on-device sampling is untested.
- **Chat template.** The tests send raw prompts. A chat request through the
  checkpoint's chat template is untested.
- **Speculative decoding** is not supported: the forward rejects a
  speculative step.
- **Structured outputs, LoRA, and dataset evaluation** are untested.
