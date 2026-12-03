# PaddleOCR-VL (PaddleOCR-VL-1.6)

Serve `PaddlePaddle/PaddleOCR-VL-1.6`, a document OCR vision-language model,
with vLLM on AWS Trainium through the `vllm-neuron` plugin, in BF16. The model
is a SigLIP-style NaViT vision encoder (27 layers), a projector that merges
each 2 x 2 patch window into one image token, and an ERNIE-4.5 style text
decoder (18 layers, 16 Q heads, 2 KV heads, head_dim 128, 3D M-RoPE, a
separate LM head). A request takes an image and a task prompt such as `OCR:`,
or text only, and returns text. The implementation is in `src/`, and
`src/README.md` describes the architecture, the image path and the kernel
paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/paddleocr_vl
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `PaddleOCRVLForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process. `vllm serve` and `LLM(...)`
then find the architecture with no other setup.

vLLM has its own class for `PaddleOCRVLForConditionalGeneration`, and this
registration replaces it while the package is installed. The factory keeps
vLLM's multimodal processor for the architecture (the image resize and the
expansion of the image placeholder), so the front end accepts images as
before.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve PaddlePaddle/PaddleOCR-VL-1.6 \
    --host 127.0.0.1 --port 8000 \
    --revision 132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd \
    --dtype bfloat16 --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --mm-processor-kwargs '{"max_pixels": 200704}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"num_encoder_input_buckets": [8192], "encoder_attention_block_size": 1024}}'
```

`--host 127.0.0.1` keeps the server on the loopback interface. The
model-specific arguments:

- `encoder_neuron_config` compiles the vision encoder as one graph of 8
  attention blocks of 1024 patch rows (the 8192-row bucket). The encoder runs
  at encoder data parallelism 8, the default when `tp_size` is not set, so each
  rank encodes one block. An image takes one block. The factory rejects an
  engine without `encoder_neuron_config`, with `encoder_graph_shapes` instead
  of `num_encoder_input_buckets`, or with a block size that is not a multiple
  of 128. vLLM Neuron 0.32.0.1.3.0 logs a deprecation warning for
  `num_encoder_input_buckets` and `encoder_attention_block_size`; the engine
  still starts.
- `--mm-processor-kwargs '{"max_pixels": 200704}'` (448 x 448) caps the
  processor so that the largest image has 32 x 32 = 1024 patches and fits one
  block. An image with more patches than the block raises an error.
- `--limit-mm-per-prompt '{"image": 1}'`: one image per prompt, the tested
  setting.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. Without segmented prefill the factory rejects a
  smaller value, because a later chunk would not see the earlier ones.
- `"logical_nc_config": 1` sets LNC 1 explicitly. It is the default of vLLM
  Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `--revision` pins the config, the tokenizer and the processor. The vLLM
  Neuron weight loader reads the safetensors files of a Hub id from the Hub's
  default branch. To serve the weights of the pinned revision, download that
  revision and pass its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "PaddlePaddle/PaddleOCR-VL-1.6",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

An OCR request sends the image through `/v1/chat/completions`, here as a
base64 data URL of a local file, with the task prompt `OCR:`. The chat
template of the checkpoint puts the image placeholder in the prompt:

```bash
IMAGE=$(base64 -w0 page.png)
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "PaddlePaddle/PaddleOCR-VL-1.6",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMAGE"'"}},
            {"type": "text", "text": "OCR:"}
        ]}],
        "max_tokens": 256,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="PaddlePaddle/PaddleOCR-VL-1.6",
    revision="132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd",
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"image": 1},
    mm_processor_kwargs={"max_pixels": 448 * 448},
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
        "encoder_neuron_config": {
            "num_encoder_input_buckets": [8192],
            "encoder_attention_block_size": 1024,
        },
    },
)

# The prompt that the checkpoint's chat template gives for one image and the
# task prompt "OCR:". vLLM expands the image placeholder to the image tokens.
prompt = (
    "<|begin_of_sentence|>User: <|IMAGE_START|><|IMAGE_PLACEHOLDER|>"
    "<|IMAGE_END|>OCR:\nAssistant:\n"
)
image = Image.open("page.png").convert("RGB")
sampling_params = SamplingParams(temperature=0.0, max_tokens=256)
outputs = llm.generate(
    {"prompt": prompt, "multi_modal_data": {"image": image}}, sampling_params
)
print(outputs[0].outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)                 | Not tested       |

## Example Checkpoints

- <https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6/tree/132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd>
  — the only checkpoint with recorded runs, at the revision that the tests
  pin. The model card's license is `apache-2.0`.

Other PaddleOCR-VL checkpoints were not run. The config and the factory reject
configurations that this implementation cannot run (see "Limits" in
`src/README.md`).

## Testing

The tests load this folder's code by file location through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. They read the pinned checkpoint from
`PADDLEOCR_VL_CHECKPOINT_DIR` (a local snapshot of the pinned revision) when
it is set, and from the HuggingFace Hub otherwise. Every contrib model has a
`test/integration/test_model.py`, so collect one model per pytest invocation
or pass `--import-mode=importlib`.

The integration test builds a vLLM engine with `LLM(...)` at TP 8 and LNC 1
and validates its logits against the HF `PaddleOCRVLForConditionalGeneration`
reference at a 2048-token model length, batch 1 and batch 4. It runs three
prompts with 16 greedy tokens each: `"The color of the sky is"` (6 tokens),
`"A short summary of the history of the printing press:"` (11 tokens), and an
OCR request with a 448 x 448 page drawn in the test (1024 patches, 256 image
tokens, 269 prompt tokens). It asserts `result.passed` of
`multi_prompt_logit_validation`, then the per-prompt FP32 checks
`PER_PROMPT_CHECKS` (`pp_max_linf_1.5x` and `pp_max_l2_1.5x`) for every
prompt, and it checks that vLLM expands the image placeholder to the HF
processor's token ids. The HF reference unties the LM head and resizes the
position grid with `align_corners=False`, as the checkpoint's own code does
(see `src/README.md`). With an empty golden cache, the first case computes the
references on the host CPU.

The test registers the architecture in its own process and fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`. A forked process hangs in
its first multi-threaded torch op once its parent has run one, so the test
runs torch on one thread (`OMP_NUM_THREADS=1`) and computes the HF reference
in a forked child. Run it in its own pytest process; it needs 8 NeuronCores of
one `trn2.48xlarge`:

```bash
pytest contrib/models/paddleocr_vl/test/integration/test_model.py \
    -v -s --timeout=10800
```

### Unit tests

`test/unit/` needs no Neuron device. It covers the registration contract and
the pinned revision, the config and the rejected configurations, the weight
mappings against the checkpoint's tensor names and dtypes, the host
preprocessing against transformers, and a tiny random checkpoint (2 text and
2 vision layers with the head geometry of PaddleOCR-VL-1.6) against HF in FP32
and BF16: on 2 CPU ranks without vLLM (`test_tiny_model_cpu.py`, TP 2 and
encoder DP 2) and as an OCR and a text request through vLLM in CPU mode
(`test_tiny_e2e_cpu.py`, TP 1).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/paddleocr_vl/test/unit -v
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` covers the
vision encoder, the image merge and the decoder prefill on the CPU paths of
the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 (vision encoder DP 8) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0. The checkpoint is
`PaddlePaddle/PaddleOCR-VL-1.6` at the pinned revision: the integration test
read a local snapshot through `PADDLEOCR_VL_CHECKPOINT_DIR`, and the server
used the Hub id with `--revision` while the Hub's default branch was at that
revision. Both ran with `NEURON_LOGICAL_NC_CONFIG=1` and the timeouts under
Usage. Each worker held 0.93 GiB of model weights and 0.01 GiB of encoder
cache in the 12.00 GiB of HBM of its logical core, and the engine reported a
KV cache of 385,856 tokens.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, host CPU of the same instance | 36 passed, 0 failed, 0 skipped (50.90 s): 22 in `test_config.py`, 6 in `test_preprocessing.py`, 4 in `test_registration.py`, 3 in `test_tiny_model_cpu.py`, 1 in `test_tiny_e2e_cpu.py` |
| `test_model_accuracy[1-2048]` | TP 8, vision encoder DP 8, LNC 1, batch 1, model length 2,048, one-step prefill, 3 prompts × 16 greedy tokens | PASSED (191.364 s) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (232.794 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/paddleocr_vl` | Passed, 3 of 3 prompts |
| `vllm serve` long-prompt smoke | The same server, a 242-token text prompt, `max_tokens` 16, `temperature` 0, `ignore_eos` | Passed: 242 prompt tokens, 16 completion tokens, `finish_reason` `length`, 0.2 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | FAILED | 0.0415 (> 0.03) at token 3 | 0.0415 at token 3 | 0.0439 at token 3 | 0.0594 at token 3 | none |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0286 at token 0 | 0.0332 at token 2 | 0.0448 at token 2 | 0.0617 at token 0 | 0.0625 at token 5 (within 1 ULP) |
| `[1-2048]` | 3/3, the OCR prompt (448 x 448 page and `OCR:`) | PASSED | 0.0109 at token 15 | 0.0109 at token 15 | 0.0211 at token 15 | 0.0251 at token 15 | none |
| `[4-2048]` | 1/3 | FAILED | 0.0403 (> 0.03) at token 3 | 0.0403 at token 3 | 0.0426 at token 3 | 0.0593 at token 3 | none |
| `[4-2048]` | 2/3 | PASSED | 0.0290 at token 2 | 0.0349 at token 2 | 0.0435 at token 2 | 0.0617 at token 0 | none |
| `[4-2048]` | 3/3 | PASSED | 0.0111 at token 14 | 0.0111 at token 14 | 0.0211 at token 15 | 0.0251 at token 15 | none |

Neuron against the CPU BF16 reference, 16 generated tokens per prompt (token 0
is the first); in `[4-2048]` every token result is the same in all 4 batch
rows. Prompt 1 is over K5 at generated token 3 in both cases, the only token
over a bound. Both cases pass `result.passed` on the aggregate σ-ratio (0.9478
and 0.9521, ≤ 1.0), not on the per-prompt two-way check, so the test also
asserts `PER_PROMPT_CHECKS`: `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 3/3
in both cases. `[4-2048]` also passes `agg_bc`; `[1-2048]` does not.

In `[1-2048]`, Neuron's argmax at generated token 5 of prompt 2 differs from
the CPU BF16 reference's. The gap between the two Neuron logits is 0.0625,
within 1 BF16 ULP, so the token passes and the validator continues along the
reference tokens. At that token the error against FP32 is 0.0259 L-inf and
0.0214 L2 for Neuron, and 0.0241 and 0.0219 for CPU BF16 (BC 0.9955).
`[4-2048]` has no divergence.

Error against the FP32 reference per prompt: the maximum over the generated
tokens, with the token where it peaks. `pp_max_*_1.5x` holds for a prompt when
the Neuron maximum is below 1.5 × the CPU BF16 maximum. The log prints these
metrics for batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.0487 (token 3) | 0.0491 (token 3) | 1.01x | 0.0469 (token 3) | 0.0453 (token 1) | 0.97x |
| `[1-2048]` | 2/3 | 0.0629 (token 0) | 0.0528 (token 0) | 0.84x | 0.1045 (token 0) | 0.0975 (token 0) | 0.93x |
| `[1-2048]` | 3/3 | 0.0241 (token 15) | 0.0323 (token 0) | 1.34x | 0.0497 (token 0) | 0.0636 (token 0) | 1.28x |
| `[4-2048]` | 1/3 | 0.0487 (token 3) | 0.0465 (token 3) | 0.95x | 0.0469 (token 3) | 0.0453 (token 1) | 0.97x |
| `[4-2048]` | 2/3 | 0.0629 (token 0) | 0.0528 (token 0) | 0.84x | 0.1045 (token 0) | 0.0975 (token 0) | 0.93x |
| `[4-2048]` | 3/3 | 0.0241 (token 15) | 0.0323 (token 0) | 1.34x | 0.0497 (token 0) | 0.0636 (token 0) | 1.28x |

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt,
raw text prompts without the chat template; 32 tokens returned per prompt. A
request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output. The smoke checks only that each completion is non-empty.

| Prompt | First 60 characters of the completion |
|---|---|
| `The capital of France is` | `' the time when the city was the capital of the state of the '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'The image is too blurry to be shown and text is too blurry t'` |

The long-prompt request (a synthetic ledger of 6 trade records and a request
for a report) returned `' Write anSW.\n\nThe text in the report is the depot and'`.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `PaddleOCRVLForConditionalGeneration` |
| Implementation | Vision encoder, projector and ERNIE-4.5 style text decoder with M-RoPE, BF16 |
| Parallelism | TP 8 at LNC 1 (2 Q heads and 1 KV head per rank); vision encoder DP 8, each rank holding the full encoder |
| Context length | `--max-model-len 2048` |
| Prefill | One step per prompt (segmented prefill off) |
| Vision encoder | One 1024-row attention block per image; images up to 448 x 448 pixels (`max_pixels` 200704) |
| Registration | `pip install -e contrib/models/paddleocr_vl` (a `vllm.general_plugins` entry point) |

### Exceptions

- **Prompt 1 is over the two-way K5 tolerance** at one generated token in both
  cases; both cases pass on the aggregate σ-ratio and the asserted per-prompt
  FP32 checks.
- **Tested setup.** Only TP 8 at LNC 1 on one `trn2.48xlarge`, with
  `NEURON_LOGICAL_NC_CONFIG=1` set. Other TP degrees, encoder TP (`tp_size` in
  `encoder_neuron_config`), other encoder DP degrees, LNC 2, Trn3 and other
  vLLM Neuron versions are untested. The CPU unit tests run TP 1 and TP 2 with
  the tiny checkpoint.
- **Context.** Contexts above 285 tokens (the 269-token OCR prompt plus 16
  generated tokens) and a `--max-model-len` above 2048 (the checkpoint allows
  131072) are untested.
- **Images.** Images larger than 448 x 448, encoder buckets and attention
  blocks other than 8192 and 1024, and more than one image per prompt are
  untested. The device run used one image size (448 x 448); the CPU tests also
  run 448 x 308.
- **No image request through the server.** The OCR chat request and the
  offline example under Usage were not run as written; the integration test
  sends the image through `LLM.generate` with the same engine configuration.
- **Batch sizes** other than 1 and 4 are untested in the logit test. The serve
  outputs are not checked against a reference.
- **Not supported:** video input, the disaggregated encoder roles
  (`mm_encoder_only`, `mm_language_model_only`) and speculative decoding.
- **Not tested:** quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill, LoRA, non-greedy sampling, asynchronous scheduling, a
  dataset accuracy evaluation and performance measurement.
