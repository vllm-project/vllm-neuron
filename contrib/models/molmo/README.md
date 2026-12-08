# Molmo (text decoder, Molmo-7B-D-0924)

Serve the text path of `allenai/Molmo-7B-D-0924` (the Qwen2-style text decoder
and its LM head, in BF16) with vLLM on AWS Trainium through the `vllm-neuron`
plugin. The vision backbone (the CLIP ViT, the 2x2 attention pooling and the
image projector) is not implemented: the model takes text in and gives text
out. The implementation is in `src/`, and `src/README.md` describes the
architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/molmo
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
runs in every vLLM process (the front end, the engine core and each Neuron
worker) and registers the factory of this folder for `MolmoForCausalLM`, the
architecture in the checkpoint's `config.json`. vLLM ships its own class for
this architecture, which takes text and image input. While the package is
installed, this registration replaces it with the Neuron text decoder, so
vLLM does not accept image input for the architecture. The factory does not
implement vLLM's multimodal interface, so vLLM serves the checkpoint as a text
model, and the weight loading skips the vision backbone tensors.

The checkpoint's config class is remote code (`config_molmo.py`), so the
commands below pass `--trust-remote-code`. The tokenizer is the
`Qwen2Tokenizer` of the checkpoint's `tokenizer.json`.

The configuration of the tests and of the commands below is tensor
parallelism 4 at LNC 1 on one `trn2.48xlarge`: 4 logical NeuronCores (4
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 28 Q heads and 4 KV heads give each rank 7 Q heads and 1 KV head. After
the BF16 text decoder and LM head weights load, each rank uses 3.55 GiB of its
12 GiB of HBM. The model length is 2048 tokens, and a prompt prefills in one
step (`--max-num-batched-tokens` equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the graphs before the engine reports ready. The
integration test raises these timeouts unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve allenai/Molmo-7B-D-0924 \
    --host 127.0.0.1 --port 8000 \
    --revision cab33fb7f1a40091911f81165f8481920621948f \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--trust-remote-code` loads the checkpoint's config class.
- `--dtype bfloat16` is the dtype that the model computes in. The checkpoint
  stores FP32 weights, and the loader casts them to BF16. The factory rejects
  another dtype.
- `--max-num-batched-tokens` equal to `--max-model-len` prefills a prompt in
  one step. Without segmented prefill (`kv_segment_size_buckets`), the
  factory rejects a smaller token budget.
- `"logical_nc_config": 1` sets LNC 1 explicitly. It is the default of vLLM
  Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config, the remote code and the tokenizer only: the
  vLLM Neuron weight loader reads the safetensors files of a Hub id from the
  default branch. To serve the pinned weights, download that revision and
  pass its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "allenai/Molmo-7B-D-0924",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

The prompt is tokenized as given. The checkpoint's HF processor, which this
folder does not use, adds a leading space and an `<|endoftext|>` token before
its prompts (`preprocessing_molmo.py`).

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="allenai/Molmo-7B-D-0924",
    revision="cab33fb7f1a40091911f81165f8481920621948f",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=4,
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
| Trn2                   | Working (TP 4, LNC 1)           | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/allenai/Molmo-7B-D-0924/tree/cab33fb7f1a40091911f81165f8481920621948f>
  — the checkpoint that the tests use, at revision
  `cab33fb7f1a40091911f81165f8481920621948f`, which the tests pin.

License: the model card lists Apache 2.0 and states that the model is
intended for research and educational use, with a link to the publisher's
Responsible Use Guidelines.

Other Molmo checkpoints are untested. The config and the factory reject a
norm type other than RMSNorm, `norm_after`, `attention_layer_norm`,
`clip_qkv`, a checkpoint without a QKV bias, tied embeddings (`weight_tying`
or `tie_word_embeddings`), RoPE scaling, an `embedding_size` other than
`vocab_size`, a checkpoint dtype other than FP32 or BF16, a serving dtype
other than BF16, quantization, an FP8 KV cache, prompt embeddings, data or
decode context parallelism, and a TP degree that does not give one KV head to
each rank.

## Testing

The integration test builds a vLLM engine with `LLM(...)` at TP 4 and LNC 1
and validates its logits against a HuggingFace reference: the `Molmo` module
of the checkpoint's own `modeling_molmo.py` (its remote code) with the decoder
tensors, without the vision backbone, which is what the checkpoint's model
runs on a text-only prompt. It runs two short prompts with 16 generated
tokens each at a 2048-token model length, batch 1 and batch 4, and asserts
`result.passed` of `multi_prompt_logit_validation`. It needs 4 logical
NeuronCores (LNC 1) of one `trn2.48xlarge`:

```bash
VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/molmo/test/integration/test_model.py \
    -v -s --timeout=10800
```

The test registers the architecture in its own process, so it does not need
the `pip install`. vLLM's engine core and workers inherit that registration
through the `fork` start method; the test fails early when
`VLLM_WORKER_MULTIPROC_METHOD` is set to anything else.

The tests read the pinned checkpoint from `MOLMO_CHECKPOINT_PATH` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
at the pinned revision otherwise. They load `src/` by file location through
`test/_local_src.py`, so they need no particular working directory. Collect
one contrib model per pytest invocation, or pass `--import-mode=importlib`,
because every contrib model has a `test/integration/test_model.py`.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device. It reads the config, the remote code and
the safetensors headers of the pinned checkpoint, not its weights:

- `test_registration.py`: the entry point, `register()` (which replaces vLLM's
  class), vLLM's view of the factory as a text generation model, the config
  parse with the remote config class, and the pinned revision.
- `test_config.py`: the config of the pinned checkpoint in each form, the
  rejected configurations, the TP degrees, the MLP kernel chunks and the
  factory's checks.
- `test_weight_mapping.py`: the weight mapping against the tensor names and
  shapes of the pinned checkpoint, the fused QKV loaders at TP 4, and the
  SwiGLU branch loaders in kernel chunks.
- `test_decode_attention.py`: the torch paths of the decode attention on a
  block KV cache and of the FP32 output projection.
- `test_tiny_model_cpu.py`: a tiny random FP32 checkpoint with the decoder
  geometry of Molmo-7B-D (head_dim 128, 4 KV heads, intermediate size 37888)
  and 2 layers, on 4 CPU ranks. It checks that the weight shards reassemble
  the checkpoint and that the bound K and V caches are the only module
  tensors on the KV storage, and it compares the logits with the HF reference
  in FP32 and BF16 for a padded prefill, a two-chunk segmented prefill and
  batch-2 decode. On CPU, the fused QKV projection runs a torch fallback that
  normalizes in BF16, so the test bounds the error of each logit vector
  against FP32 (L-inf below 5x and L2 below 3x the BF16 reference error) and
  the RMS error ratio of each group (below 1.6), instead of the overlap
  criterion of `assert_close_three_way`.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/molmo/test/unit -v --timeout=1800
```

This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-05)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint `allenai/Molmo-7B-D-0924` at revision
`cab33fb7f1a40091911f81165f8481920621948f`: a local snapshot for the tests
(`MOLMO_CHECKPOINT_PATH`), and the Hub id with `--revision` for the server.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `neuron_native` backend, `MOLMO_CHECKPOINT_PATH` set to the pinned snapshot | 42 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 4, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts of 6 and 11 tokens × 16 greedy tokens | PASSED: 2/2 prompts within the two-way bounds, aggregate σ-ratio 1.0090 > 1.0, `pp_max_linf_1.5x` 2/2, `pp_max_l2_1.5x` 2/2 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED: 2/2 prompts within the two-way bounds, aggregate σ-ratio 1.0203 > 1.0, `pp_max_linf_1.5x` 2/2, `pp_max_l2_1.5x` 2/2 |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | Passed, 3 of 3 prompts, 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, one 1,447-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 1,447 prompt tokens, 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0129 at token 4 | 0.0194 at token 13 | 0.0240 at token 14 | 0.0136 at token 3 | 0.0000 (no divergence) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0230 at token 14 | 0.0157 at token 8 | 0.0245 at token 15 | 0.0118 at token 6 | 0.0000 (no divergence) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0131 at token 10 | 0.0213 at token 13 | 0.0325 at token 3 | 0.0130 at token 3 | 0.0000 (no divergence) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0221 at token 14 | 0.0201 at token 8 | 0.0245 at token 15 | 0.0114 at token 0 | 0.0000 (no divergence) |

Neuron against the CPU BF16 reference (FP32 baseline); token 0 is the first
generated token, and the values of `[4-2048]` are the same in all 4 rows.
Both cases pass on the per-prompt two-way check (2/2 prompts within every
bound), not on the aggregate σ-ratio, 1.0090 (`[1-2048]`) and 1.0203
(`[4-2048]`) > 1.0; `agg_bc` fails in both cases, and `pp_max_linf_1.5x` and
`pp_max_l2_1.5x` are 2/2 in both cases.

#### Serve smoke

| Prompt | Start of the completion (first 60 characters) |
|---|---|
| `The capital of France is` | `" Paris. It's a major European city known for its iconic land"` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output, 32 characters) |
| `def fibonacci(n):` | `' \n    if n < 0: \n        return "Invalid input" \n    elif n '` |

The long-prompt smoke (a synthetic ledger of 46 trade records and a request
for a report) checks only the token counts and the finish reason; its
completion starts `' To write a detailed report summarizing the ledger by depot,'`.

### Exceptions

- **Image input:** not implemented; the model runner raises a `ValueError` for
  a prompt with an image token (ids 152064 to 152068, such as `<im_patch>`).
- **Parallelism, hardware, versions:** the model accepts only TP 4 for this
  checkpoint; LNC 2, Trn3, multi-node and other plugin versions are untested.
- **Context and batch:** logits are checked up to 26 positions at batch 1 and
  4; longer contexts, other batch sizes and lengths above 2,048 are untested.
- **Not supported:** quantization, an FP8 KV cache and prompt embeddings (the
  factory rejects them) and speculative decoding (the model rejects it).
- **Untested:** prefix caching, chunked or segmented prefill (CPU unit test
  only), LoRA, non-greedy sampling, async scheduling and chat-template prompts.
- **No dataset evaluation and no performance figures.** The `LLM(...)` example
  as written is not run; `[4-2048]` builds an equivalent engine.
