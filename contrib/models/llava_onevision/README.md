# LLaVA-OneVision (language model, llava-onevision-qwen2-7b-ov-hf)

Serve the language model of LLaVA-OneVision
(`llava-hf/llava-onevision-qwen2-7b-ov-hf`, a
`LlavaOnevisionForConditionalGeneration` checkpoint) with vLLM on AWS Trainium
through the `vllm-neuron` plugin: the Qwen2 text decoder and its untied LM
head, in BF16. The SigLIP vision tower and the projector are not implemented,
so the model takes text in and gives text out. The implementation is in
`src/`, and `src/README.md` describes the architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/llava_onevision
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `LlavaOnevisionForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process. `vllm serve` and `LLM(...)`
then find the architecture with no other setup.

vLLM has its own `LlavaOnevisionForConditionalGeneration`, which takes image
and video input. While this package is installed, its registration replaces
that class for every checkpoint with the architecture
(`pip uninstall vllm-neuron-contrib-llava-onevision` removes it). The
differences:

- **Text input only.** The factory does not implement vLLM's multimodal
  interface, so vLLM serves the checkpoint as a text model and a request with
  multimodal data fails. The vision tower, projector and `image_newline`
  tensors are not loaded.
- **BF16 only.** The checkpoint stores FP16 weights and its `config.json` says
  `float16`, so pass `--dtype bfloat16`; the factory refuses another model
  dtype. The loader casts each weight to BF16.

The commands below are the tested configuration: TP 4 at LNC 1 on one
`trn2.48xlarge`, which gives each rank 7 Q heads and 1 KV head.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve llava-hf/llava-onevision-qwen2-7b-ov-hf \
    --host 127.0.0.1 --port 8000 \
    --revision 0d50680527681998e456c7b78950205bedd8a068 \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `"logical_nc_config": 1` is the vLLM Neuron 0.32 default, set explicitly
  because a host's `NEURON_LOGICAL_NC_CONFIG` can select another degree.
- `--max-num-batched-tokens 2048` prefills a prompt in one step. The factory
  rejects a value smaller than `--max-model-len` unless segmented prefill is
  on (`kv_segment_size_buckets`), because a later chunk would not see the
  earlier ones.
- `--no-enable-prefix-caching`: the plugin needs segmented prefill for prefix
  caching.
- `"all_greedy": true` selects greedy on-device sampling, so send
  `temperature` 0. The bucket lists compile one prefill size and one decode
  batch size.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="llava-hf/llava-onevision-qwen2-7b-ov-hf",
    revision="0d50680527681998e456c7b78950205bedd8a068",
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Working (TP 4, LNC 1)                 | Not tested       |

## Example Checkpoints

- <https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf/tree/0d50680527681998e456c7b78950205bedd8a068>
  — the only checkpoint with a recorded run, at the revision that the tests
  pin. The model card gives the license as Apache 2.0.

Other `LlavaOnevisionForConditionalGeneration` checkpoints are untested. The
config and the factory reject a RoPE type other than `default`, an activation
other than SiLU, a sliding window, a quantization or model dtype other than
BF16, a TP degree that does not divide the Q heads, the MLP size or the
vocabulary (or that neither divides nor is a multiple of the KV head count),
and a chunked prefill without segmented prefill.

## Testing

The integration test builds a vLLM engine with `LLM(...)` at TP 4 and LNC 1
and validates its logits against the HuggingFace reference
(`LlavaOnevisionForConditionalGeneration` with text-only input) on two short
prompts with 16 generated tokens each, at batch 1 and batch 4, with the
template's BF16 tolerance map. It needs 4 logical NeuronCores of one
`trn2.48xlarge`:

```bash
pytest contrib/models/llava_onevision/test/integration/test_model.py \
    -v -s --timeout=10800
```

The test registers the architecture itself, so it does not need the
`pip install`. vLLM's engine core and workers inherit that registration
because they are forked, so the test fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`. A first run computes the
HuggingFace references on the host CPU and compiles the graphs.

The tests read the pinned checkpoint from `LLAVA_ONEVISION_CHECKPOINT_PATH` (a
local snapshot of the pinned revision) when it is set, and from the
HuggingFace Hub otherwise. The unit tests read only the JSON and tokenizer
files and the safetensors headers; they download no weights.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory as a text generation model in
  place of its multimodal class.
- `test_config.py`: the text config of the pinned `config.json`, the rejected
  configurations, the TP 4 head and MLP layout, and the pinned revision in the
  tests and this README.
- `test_weight_mapping.py`: the weight mappings and shapes against the
  safetensors headers of the pinned revision (339 language model tensors of
  765).
- `test_tiny_model_cpu.py`: a tiny random FP16 checkpoint with the per-rank
  geometry of the 7B model at TP 4, on 4 CPU ranks. It checks that the weight
  shards reassemble the checkpoint, and that the logits match the HF model
  (FP32 and BF16, three-way) for a padded prefill, a two-chunk segmented
  prefill and batch-2 decode.
- `test_tiny_e2e.py`: the whole vLLM pipeline at TP 4 on a tiny checkpoint
  with the full 152,128-id vocabulary and the pinned tokenizer. It runs the
  integration test's prompts and logit capture and checks the logits against
  the HF reference: per prompt, the L-inf and L2 errors against FP32 are at
  most 5x and 3x those of the CPU BF16 reference, and the greedy tokens are
  the FP32 argmax where the FP32 top-2 margin is clear. It also checks that a
  request with image data is refused.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/llava_onevision/test/unit -v --timeout=1800
```

The tests load this folder's code by file location through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Collect one contrib model per pytest
invocation, or pass `--import-mode=importlib`: every contrib model has a
`test/integration/test_model.py`. This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The tests read a local snapshot of the pinned revision through
`LLAVA_ONEVISION_CHECKPOINT_PATH`, and the server loaded the Hub id with
`--revision`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` | 16 passed |
| `test_model_accuracy[1-2048]` | TP 4, LNC 1, batch 1, model length 2,048, prompts of 6 and 11 tokens × 16 greedy tokens | PASSED, 2/2 prompts (16 of 16 tokens each) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, 2/2 prompts (64 of 64 tokens each) |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, 3 prompts | passed (3/3 prompts) |
| `vllm serve` long-prompt smoke | The same server; a 1,447-token plain-text prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens, `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]`, `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0237 at token 6 | 0.0237 at token 6 | 0.0237 at token 6 | 0.0237 at token 6 | 0.0000 (none) |
| `[1-2048]`, `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0076 at token 9 | 0.0100 at token 3 | 0.0100 at token 3 | 0.0121 at token 11 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token 0 is the first generated token,
and every batch-4 row has the batch-1 maxima. Both cases pass on the
per-prompt two-way check (2/2 prompts), not on the aggregate score: the
aggregate σ-ratio is 1.1939 (> 1.0), `agg_bc` fails, `pp_max_linf_1.5x` is
1/2 and `pp_max_l2_1.5x` is 2/2.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris.'` (the whole output) |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10 11, 12, 13, 14, '` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 0: \n        return 0\n    elif n == 1: \n       '` |

### Model configuration

The architecture class is `LlavaOnevisionForConditionalGeneration`, the
`architectures` field of the checkpoint; `src/factory.py` validates the config
and builds the BF16 Qwen2 decoder of `src/model.py`. It is a dense model. The
tested configuration is TP 4 at LNC 1, a 2048-token model length with a
matching batched-token limit, `--max-num-seqs` 1 or 4 with one decode bucket
of that size, prefix caching off and async scheduling off.

### Exceptions

- **Text input only:** image and video input are not implemented; the vision tower and
  the projector are not built.
- **One setup:** TP 4 at LNC 1 on one `trn2.48xlarge`, batch 1 and 4, vLLM Neuron
  0.32.0.1.3.0. Other TP degrees, LNC 2, Trn3, more nodes and plugin versions are untested.
- **Context:** logits are checked on prompts of 6 and 11 tokens; the long-prompt smoke checks
  only the token counts and the finish reason. Lengths above 2048 (up to 32768) are untested.
- **Offline example and chat:** the `LLM(...)` example was not run as written (the test's
  engine has the same TP, LNC, lengths and buckets); `/v1/chat/completions` is untested.
- **Features:** quantization is rejected (BF16 only). The FP8 KV cache, prefix caching,
  segmented prefill on a device, LoRA, speculative decoding and non-greedy sampling are untested.
- **Not measured:** dataset accuracy, performance, and other checkpoints of the architecture.
