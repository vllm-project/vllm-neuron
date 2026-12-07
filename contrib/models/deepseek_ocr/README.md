# DeepSeek-OCR (Text)

Serve the text path of `deepseek-ai/DeepSeek-OCR` (the text decoder and the
LM head, in BF16) with vLLM on AWS Trainium through the `vllm-neuron` plugin.
The decoder is a DeepseekV2 decoder without multi-head latent attention: 12
layers, multi-head attention (10 Q heads, 10 KV heads, head_dim 128), a dense
SiLU MLP in layer 0 and a mixture of experts in layers 1-11 (64 routed experts,
top-6 softmax routing, 2 shared experts). The SAM and CLIP vision encoder is
not implemented, so the model takes text in and gives text out. `src/README.md`
describes the architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/deepseek_ocr
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `DeepseekOCRForCausalLM`, the architecture in the checkpoint's
`config.json`, in every vLLM process. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own multimodal class for `DeepseekOCRForCausalLM`; this
registration replaces it while the package is installed. The Neuron class does
not implement vLLM's multimodal interface, so vLLM serves the checkpoint as a
text model and the vision encoder, projector and image separator weights are
not loaded. vLLM reads `config.json` (`model_type` `deepseek_vl_v2`) with its
own config class and the tokenizer is a `LlamaTokenizerFast`, so no
`--trust-remote-code` is needed.

The tested configuration is TP 2 at LNC 1 on one `trn2.48xlarge`: each rank
holds 5 Q heads, 5 KV heads and half of the intermediate dimension of every
expert. The model length is 2048 tokens, and a prompt prefills in one step.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

`--host 127.0.0.1` keeps the server local to the host; it listens on port
8000.

```bash
vllm serve deepseek-ai/DeepSeek-OCR \
    --host 127.0.0.1 --port 8000 \
    --revision 9f30c71f441d010e5429c532364a86705536c53a \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--max-num-batched-tokens` must be at least `--max-model-len` unless
  segmented prefill is on; the factory rejects a smaller value, because a
  later prefill chunk would not see the earlier ones.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the vLLM
  Neuron 0.32 default, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer only. The vLLM Neuron weight
  loader reads the safetensors file of a Hub id from the Hub's default branch.
  To serve the weights of the pinned revision in any case, download that
  revision and pass its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "deepseek-ai/DeepSeek-OCR",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="deepseek-ai/DeepSeek-OCR",
    revision="9f30c71f441d010e5429c532364a86705536c53a",
    dtype="bfloat16",
    tensor_parallel_size=2,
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
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 2, LNC 1) | Not tested |

## Example Checkpoints

- <https://huggingface.co/deepseek-ai/DeepSeek-OCR/tree/9f30c71f441d010e5429c532364a86705536c53a>
  — the only checkpoint with recorded runs, at the revision that the tests
  pin. Its license is MIT.

No other checkpoint was run. The config and the factory reject a DeepseekV2
variant that this implementation does not cover, such as one with multi-head
latent attention, another router mode or a non-BF16 dtype (the full list is
under Limits in `src/README.md`).

## Testing

The integration test builds a vLLM engine with `LLM(...)` at TP 2 and LNC 1 and
validates its logits for two short prompts, 16 generated tokens each, at batch
1 and batch 4 with a 2048-token model length. It needs 2 NeuronCores at LNC 1
on one `trn2.48xlarge`:

```bash
pytest contrib/models/deepseek_ocr/test/integration/test_model.py \
    -v -s --timeout=7200
```

The checkpoint's HF modeling code is remote code with no
`AutoModelForCausalLM` entry, and the transformers `DeepseekV2ForCausalLM`
implements only the latent-attention variant. The golden reference is
therefore `test/deepseek_ocr_reference.py`, an independent PyTorch
transcription of the upstream DeepseekV2 text decoder without latent attention
that reads the checkpoint directly. The test asserts `result.passed` of
`multi_prompt_logit_validation` against the template `TOL_MAP`.

The test registers the architecture in its own process, so it fails early
unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`. All tests read the
pinned checkpoint from `DEEPSEEK_OCR_CHECKPOINT_DIR` (a local snapshot of the
pinned revision) when it is set, and from the HuggingFace Hub otherwise, and
load this folder's code by file location through `test/_local_src.py`. Every
contrib model has a `test/integration/test_model.py`, so collect one model per
pytest invocation or pass `--import-mode=importlib`.

### Unit tests

`test/unit/` needs no Neuron device and reads only small files of the
checkpoint (the safetensors index and the tokenizer files):

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not a
  pooling or multimodal model).
- `test_config.py`: the text config from each config form (vLLM's
  `DeepseekVLV2Config`, a dict, a path and a directory), the rejected
  configurations, the TP degrees, the prefill chunking rule, and the pinned
  revision in the tests and the READMEs.
- `test_weight_mapping.py`: every text tensor of the checkpoint index maps to
  one parameter, and only the vision tensors stay unmapped.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the attention
  geometry of DeepSeek-OCR (3 layers, 8 routed experts) on 2 CPU ranks. It
  checks that the rank shards reassemble the checkpoint, that the router
  matches the reference gate bit for bit (the reference runs at the ranks' CPU
  thread count), and that the logits match the reference (FP32 and BF16,
  three-way) for a padded prefill, a two-chunk segmented prefill and batch-2
  decode steps.
- `test_engine_cpu.py`: the tiny checkpoint with the full 129,280-id
  vocabulary and the tokenizer of the pinned checkpoint, served by `LLM(...)`
  in CPU mode at TP 2 with the logit-test arguments. vLLM serves it as a text
  model, and the raw logits of 4 generated tokens per prompt have the model's
  width and match the reference (FP32 and BF16, three-way).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/deepseek_ocr/test/unit -v --timeout=1800
```

This folder has no module tests; `test_tiny_model_cpu.py` checks the assembled
decoder on the CPU paths of the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` | 1 × `trn2.48xlarge` | 1 | 2 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `deepseek-ai/DeepSeek-OCR` at revision
`9f30c71f441d010e5429c532364a86705536c53a` (the Hub's default branch is at this
revision, so the server and the test's local snapshot read the same weights).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native` | 31 passed |
| `test_model_accuracy[1-2048]` | TP 2, LNC 1, batch 1, model length 2,048, 2 prompts × 16 greedy tokens | PASSED, 2/2 prompts within every bound |
| `test_model_accuracy[4-2048]` | The same at batch 4 (each prompt in all 4 rows) | PASSED, 2/2 prompts within every bound |
| `vllm serve` smoke | The serve command under Usage | Passed, 3 of 3 prompts |
| `vllm serve` long-prompt smoke | The same server, one 1,452-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 512 completion tokens (1,964 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0105 at token 9 (`' for'`) | 0.0141 at token 1 (`' fascinating'`) | 0.0230 at token 1 (`' fascinating'`) | 0.0347 at token 1 (`' fascinating'`) | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0253 at token 8 (`' the'`) | 0.0392 at token 8 (`' the'`) | 0.0708 at token 5 (`' device'`) | 0.0744 at token 5 (`' device'`) | none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0105 at token 9 (`' for'`) | 0.0141 at token 1 (`' fascinating'`) | 0.0230 at token 1 (`' fascinating'`) | 0.0347 at token 1 (`' fascinating'`) | none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0253 at token 8 (`' the'`) | 0.0392 at token 8 (`' the'`) | 0.0708 at token 5 (`' device'`) | 0.0744 at token 5 (`' device'`) | none |

Neuron against the CPU BF16 reference (token 0 is the first generated token,
with the FP32 greedy token at that step); in `[4-2048]` the maxima are the same
in all 4 rows. Both cases pass on the per-prompt two-way check (2/2 prompts
within every `TOL_MAP` bound, no argmax divergence); the aggregate σ-ratio is
0.6895 (≤ 1.0), `pp_max_linf_1.5x` is 1/2 and `pp_max_l2_1.5x` 2/2 (not
asserted), and `agg_bc` fails (0.7336 at its lowest, token 5) in both cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt:

| Prompt | Start of the completion (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. It is located in the north-central part of the count'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `'\r\n    if n <= 1:\r\n        return n\r\n    else:\r\n        retur'` |

The long-prompt completion starts with
`' The following is a detailed report that summarizes the ledg'`.

### Model configuration

The architecture class is `DeepseekOCRForCausalLM`, registered through the
`vllm.general_plugins` entry point. The tested configuration is TP 2 at LNC 1
(every rank holds all 64 experts with half of their intermediate dimension), a
2,048-token model length and batched-token limit (one-step prefill), one
2,048-token prefill bucket, a decode bucket equal to `--max-num-seqs` (1 or 4),
and prefix caching and async scheduling off.

### Exceptions

- **Parallelism and kernels.** TP 1, LNC 2 and Trn3 are untested; expert
  parallelism is not implemented. At LNC 1 the prefill and decode MoE kernels
  (`moe_cte` `shard_on_block`, `moe_block_tkg`) run on their PyTorch fallbacks.
- **Context and batching.** Logits are validated up to 28 tokens at batch 1
  and 4; longer contexts, model lengths above 2,048 (up to 8,192) and other
  batch sizes are untested. The long-prompt smoke checks only the token counts.
- **No image input.** The SAM and CLIP vision encoder and the projector are not
  implemented, so OCR is not available; `/v1/chat/completions` is untested.
- **Features.** Not implemented: quantization, the FP8 KV cache, LoRA and
  speculative decoding. Untested on device: prefix caching, segmented prefill,
  decode context-length buckets, async scheduling and non-greedy sampling.
- **No evaluation.** The serve outputs are not checked against a reference,
  and no dataset accuracy evaluation or performance measurement was run.
- **Other versions.** Other vLLM Neuron versions and other checkpoints are
  untested, and so is the `LLM(...)` example under Usage as written.
