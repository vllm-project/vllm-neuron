# MonkeyOCRv2 (MonkeyOCRv2-B-Parsing)

This folder serves MonkeyOCRv2 with vLLM on AWS Trainium through the
`vllm-neuron` plugin: `zenosai/MonkeyOCRv2-B-Parsing`, a document parsing
vision-language model, in BF16. The model is a SwiGLU ViT vision encoder (12
layers), a merger that turns each 2 x 2 patch window into one image token, and
a Qwen3 text decoder (28 layers, 16 Q heads, 8 KV heads, head_dim 128, QK
RMSNorm, 1D RoPE, tied embeddings). A request takes an image and an
instruction, or text only, and gives text out. `src/README.md` describes the
architecture, the image path and the feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/monkeyocrv2
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `MonkeyOCRv2ForCausalLM`, the architecture in the checkpoint's
`config.json`, in every vLLM process: the front end, the engine core and each
Neuron worker. `vllm serve` and `LLM(...)` then find the architecture with no
other setup. vLLM has no class for this architecture. The factory supplies the
multimodal processor (vLLM's Qwen2-VL processor, which runs the checkpoint's
own processor) and declares vLLM's multimodal interface, so the front end
accepts images. The config and the processor of the checkpoint are its own
code, so the engine needs `--trust-remote-code`.

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 1 on one `trn2.48xlarge`: 8 logical NeuronCores (8
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. The text decoder's 16 Q heads and 8 KV heads give each rank 2 Q heads
and 1 KV head. The vision encoder runs at encoder data parallelism 8: each
rank encodes one 1024-row attention block with all 12 heads. Of the 12 GiB of
HBM of each rank, the BF16 weights take about 0.45 GB: one eighth of the text
decoder (about 1.5 GB in all, with the embedding and the LM head) and the full
vision encoder and merger (about 0.25 GB), which each encoder DP rank holds.
The model length is 2048 tokens (the checkpoint's `max_position_embeddings`
is 40960), and each prompt prefills in one step. The integration test reaches
a context of 291 tokens (a 275-token OCR prompt and 16 generated tokens).
Longer contexts are untested.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve zenosai/MonkeyOCRv2-B-Parsing \
    --host 127.0.0.1 --port 8000 \
    --revision e8871a0057c98378219b369f924a25ba10f392bf --trust-remote-code \
    --dtype bfloat16 --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --mm-processor-kwargs '{"max_pixels": 200704}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"num_encoder_input_buckets": [8192], "encoder_attention_block_size": 1024}}'
```

The model-specific arguments:

- `--trust-remote-code` loads the checkpoint's config and processor classes.
- `encoder_neuron_config` compiles the vision encoder for one graph of 8
  attention blocks of 1024 patch rows (the 8192-row bucket). The encoder runs
  at encoder DP 8, the default when `tp_size` is not set: each rank encodes one
  block. An image takes one block, so one encoder call runs up to 8 images.
  The factory rejects an engine without `encoder_neuron_config`, an encoder
  `tp_size` that does not divide the 12 vision heads, or a block size that is
  not a multiple of 4 (the merge window).
- `--mm-processor-kwargs '{"max_pixels": 200704}'` (448 x 448) caps the
  processor so that the largest image has 32 x 32 = 1024 patches and fits one
  block. An image with more patches than the block raises an error. A larger
  `max_pixels` needs a larger `encoder_attention_block_size`, which is
  untested. The checkpoint's processor default is 11289600 pixels.
- `--limit-mm-per-prompt '{"image": 1}'` is the tested setting: one image per
  prompt. The processor takes no video.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step and segmented prefill stays off. The factory rejects a
  `--max-num-batched-tokens` smaller than `--max-model-len` when segmented
  prefill is off, because a later chunk would not see the earlier ones.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `"on_device_sampling_config": {"all_greedy": true}` makes on-device
  sampling greedy, the tested setting. Non-greedy sampling is untested.
- `--no-async-scheduling` and `--dtype bfloat16` are the settings of the
  integration test.
- `--revision` pins the config, the code, the tokenizer and the processor.
  The vLLM Neuron weight loader reads the safetensors files of a Hub id from
  the Hub's default branch (it downloads them without a revision). To serve
  the weights of the pinned revision, download that revision and pass its
  local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "zenosai/MonkeyOCRv2-B-Parsing",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

The checkpoint is trained on chat-format requests that parse document images.
A raw completion prompt gets no meaningful continuation: greedy decoding
continues `The capital of France is` with `y전전정정정...`, in the HF model as
in this folder. A text-only chat request gets the text of the message back.

An OCR request sends the image through `/v1/chat/completions`, here as a
base64 data URL of a local file. The chat template of the checkpoint puts the
image placeholder in the prompt:

```bash
IMAGE=$(base64 -w0 page.png)
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "zenosai/MonkeyOCRv2-B-Parsing",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMAGE"'"}},
            {"type": "text", "text": "Please output the text content from the image."}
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
    model="zenosai/MonkeyOCRv2-B-Parsing",
    revision="e8871a0057c98378219b369f924a25ba10f392bf",
    trust_remote_code=True,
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
# instruction. vLLM expands the image placeholder to the image tokens.
prompt = (
    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
    "Please output the text content from the image.<|im_end|>\n"
    "<|im_start|>assistant\n"
)
image = Image.open("page.png").convert("RGB")
sampling_params = SamplingParams(temperature=0.0, max_tokens=256)
outputs = llm.generate(
    {"prompt": prompt, "multi_modal_data": {"image": image}}, sampling_params
)
print(outputs[0].outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)                 | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/zenosai/MonkeyOCRv2-B-Parsing/tree/e8871a0057c98378219b369f924a25ba10f392bf>
  — the checkpoint that the tests use, at revision
  `e8871a0057c98378219b369f924a25ba10f392bf`, which the tests pin. The model
  card's license is `apache-2.0`.

Other MonkeyOCRv2 checkpoints are untested. The config and the factory reject
a checkpoint dtype other than BF16, a quantized checkpoint or a quantization
other than BF16, a sliding window, an attention bias, a text activation other
than SiLU, a RoPE type other than `default`, a vision tower with bias,
temporal patches, no `post_trunk_norm` or causal attention, a TP size that
does not divide the heads, the intermediate size or the vocabulary (TP 1, 2,
4, 8 and 16 pass), an FP8 KV cache, a missing `encoder_neuron_config`, the
disaggregated encoder roles, an encoder TP that does not divide the vision
heads, an encoder block that is not a multiple of 4, and a chunked prefill
without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `MONKEYOCRV2_CHECKPOINT_DIR` (a
local snapshot of the pinned revision) when it is set, and from the
HuggingFace Hub otherwise. The HF reference is the checkpoint's own
`MonkeyOCRv2ForCausalLM` (`trust_remote_code`), with the eager vision
attention (the config selects flash attention, which needs a GPU) and the
vision RoPE frequencies set again after the load (they are a buffer that the
checkpoint does not store).

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 1 and validates its logits against the HF reference, with three
prompts at a 2048-token model length, batch 1 and batch 4:
`"The color of the sky is"` as a text-only chat request (the checkpoint's
chat template, 14 tokens),
`"A short summary of the history of the printing press:"` as a raw
completion prompt (11 tokens), and an OCR chat request with a 448 x 448
page drawn in the test (four lines of text, 1024 patches, 256 image tokens,
275 prompt tokens). Each prompt generates 16 greedy tokens. The test
asserts `result.passed` of `multi_prompt_logit_validation`, and it checks that
vLLM expands the image placeholder to the HF processor's token ids. The test
needs 8 NeuronCores of one `trn2.48xlarge`. It registers the architecture in
its own process and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset
or `fork`:

```bash
pytest contrib/models/monkeyocrv2/test/integration/test_model.py \
    -v -s --timeout=10800
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory (a multimodal text generation model
  with the processor of `factory.py`), the pinned revision in the tests and
  this README, and the BF16 dtype of every checkpoint tensor.
- `test_config.py`: the config of the pinned checkpoint from each config form,
  the rejected configurations, the prefill chunking check, the TP check, the
  weight mappings against the tensor names of the pinned checkpoint, and the
  vision RoPE tables against the checkpoint's vision tower.
- `test_tiny_model_cpu.py`: a tiny random checkpoint (2 text layers and 2
  vision layers with the head geometry of MonkeyOCRv2-B) on 2 CPU ranks (TP
  2), with the vision encoder at encoder TP 2 and at encoder DP 2. The shards
  of the production `load_weights` put back together give the checkpoint;
  `embed_multimodal` writes image rows for two and three images of different
  sizes that match the HF vision encoder and merger; a prefill with two merged
  images and padding slots, then 3 decode steps, give the HF logits; video
  inputs and bad grids are rejected before any cache block is allocated. The
  comparisons are three-way (FP32 HF, BF16 HF, the model).
- `test_tiny_e2e_cpu.py`: an OCR request and a text request with the tiny
  checkpoint through vLLM in CPU mode at TP 1, from the front end's processor
  to the on-device encoder cache and the decode steps, against HF in FP32 and
  BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/monkeyocrv2/test/unit -v
```

On vLLM Neuron 0.32.0.1.3.0 on a host CPU: 42 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision encoder, the image merge and the decoder prefill and decode on the CPU
paths of the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-04)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 (vision encoder DP 8) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The checkpoint is `zenosai/MonkeyOCRv2-B-Parsing` at revision
`e8871a0057c98378219b369f924a25ba10f392bf`. The tests read a local snapshot
of that revision; the server ran the serve command under Usage (the Hub id
with `--revision`).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native`, on the host CPU of the instance | 42 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, batch 1, model length 2,048, one prefill step per prompt, 3 prompts × 16 greedy tokens | PASSED (197.0 s); per-prompt two-way check 3/3 prompts |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (251.1 s); per-prompt two-way check 3/3 prompts |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, 3 text prompts, `temperature` 0, `max_tokens` 32 | passed (3/3 prompts, 32 completion tokens each) |
| `vllm serve` long-prompt smoke | The same server; a 248-token text prompt, `max_tokens` 16, `ignore_eos` | passed: one prefill step, 16 completion tokens (264 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` (chat format) | PASSED | 0.0146 at token 4 | 0.0327 at token 6 | 0.0327 at token 6 | 0.0327 at token 6 | 0.0000 (none) |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` (raw) | PASSED | 0.0241 at token 3 | 0.0352 at token 0 | 0.0352 at token 0 | 0.0480 at token 0 | 0.0000 (none) |
| `[1-2048]` | 3/3, the OCR request (the 448 x 448 page and `Please output the text content from the image.`) | PASSED | 0.0198 at token 11 | 0.0315 at token 1 | 0.0359 at token 1 | 0.0319 at token 1 | 0.0000 (none) |
| `[4-2048]` | 1/3, `The color of the sky is` (chat format) | PASSED | 0.0146 at token 4 | 0.0297 at token 6 | 0.0297 at token 6 | 0.0297 at token 6 | 0.0000 (none) |
| `[4-2048]` | 2/3, `A short summary of the history of the printing press:` (raw) | PASSED | 0.0241 at token 3 | 0.0352 at token 0 | 0.0352 at token 0 | 0.0480 at token 0 | 0.0000 (none) |
| `[4-2048]` | 3/3, the OCR request | PASSED | 0.0198 at token 11 | 0.0315 at token 1 | 0.0359 at token 1 | 0.0319 at token 1 | 0.0000 (none) |

Both cases pass on the per-prompt two-way check against the CPU BF16
reference (3/3 prompts; token 0 is the first generated token, and all 4 rows
of `[4-2048]` give the same maxima). The aggregate `agg_sigma_ratio` is
1.0337 (`[1-2048]`) and 1.0251 (`[4-2048]`), both > 1.0, and `agg_bc` is
FAIL; `pp_max_linf_1.5x` is 2/3 and `pp_max_l2_1.5x` 3/3 in both cases.

#### Error against FP32

The largest error over the 16 generated tokens of each prompt, against the
HF FP32 logits: L∞ is max|error| / max|FP32|, L2 is norm(error) / norm(FP32).

| Case | Prompt | CPU BF16 L∞ | Neuron L∞ | Ratio | CPU BF16 L2 | Neuron L2 | Ratio |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, sky (chat format) | 0.0259 | 0.0245 | 0.95x | 0.0308 | 0.0435 | 1.41x |
| `[1-2048]` | 2/3, printing press (raw) | 0.0322 | 0.0619 | 1.92x | 0.0418 | 0.0422 | 1.01x |
| `[1-2048]` | 3/3, OCR | 0.0262 | 0.0126 | 0.48x | 0.0374 | 0.0338 | 0.90x |
| `[4-2048]` | 1/3, sky (chat format) | 0.0259 | 0.0245 | 0.95x | 0.0308 | 0.0435 | 1.41x |
| `[4-2048]` | 2/3, printing press (raw) | 0.0322 | 0.0619 | 1.92x | 0.0418 | 0.0422 | 1.01x |
| `[4-2048]` | 3/3, OCR | 0.0262 | 0.0115 | 0.44x | 0.0374 | 0.0338 | 0.90x |

On the printing-press prompt, Neuron's L∞ error is 1.92x that of CPU BF16 at
generated token 0 (0.0619 against 0.0322), which is the `pp_max_linf_1.5x`
miss; the same prompt is within every `TOL_MAP` bound.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, raw text prompts:

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `'y전전정정정정정정정정정정정정정정정정정정정정정정정정정정정정'` (the whole output) |
| `1, 2, 3, 4, 5,` | `'�<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'` (the whole output) |
| `def fibonacci(n):` | `'IAIAIAIAIAIAIAIAIAIAIAIAIAIAIAIAIAIAIAIAIAIAIAIAIAIAIAIAIAIA'` |

A batched request of the three prompts (`max_tokens` 16) gives a prefix of
each text. The checkpoint's HF model in FP32 gives the same greedy text for
these raw prompts (see Usage). The long-prompt smoke (a synthetic ledger of 7
trade records and a request for a report) gives
`'下\\\\\\\\_\\_\\_\\_\\_\\_\\_\\_\\_\\_\\_\\'` (the whole output).

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `MonkeyOCRv2ForCausalLM` (the `architectures` field of the checkpoint) |
| Implementation | Vision encoder, merger and Qwen3 text decoder with 1D RoPE, BF16 |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 1 KV head per rank); vision encoder DP 8 |
| Context length | `--max-model-len 2048`; the integration test prompts have 14 (chat), 11 and 275 (OCR) tokens, plus 16 generated tokens; contexts above 291 tokens are untested |
| Prefill | One step per prompt (segmented prefill off) |
| Vision encoder | One 1024-row attention block per image; images up to 448 x 448 pixels (`max_pixels` 200704) |
| Registration | `pip install -e contrib/models/monkeyocrv2` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--trust-remote-code`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, `--mm-processor-kwargs '{"max_pixels": 200704}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- `pp_max_linf_1.5x` is 2/3 in both cases: on the printing-press prompt,
  Neuron's L∞ error against FP32 is 1.92x that of CPU BF16 (0.0619 against
  0.0322, at generated token 0). The test passes on the per-prompt two-way
  check and does not assert the `pp_max_*` checks; the aggregate
  `agg_sigma_ratio` (1.0337 and 1.0251) is above 1.0 and `agg_bc` is FAIL.
- The serve smokes check only that each completion is non-empty and that the
  long prompt returns all 16 tokens. They send raw prompts, which give no
  meaningful text with this checkpoint (see Usage).
- Only TP 8 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees, encoder TP (`tp_size` in `encoder_neuron_config`), other encoder DP
  degrees and LNC 2 are untested. The CPU unit tests run TP 1 and TP 2 with the
  tiny checkpoint.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Contexts above 291 tokens are untested: the longest test prompt is the
  275-token OCR prompt, with 16 generated tokens. A `--max-model-len` above
  2048, up to the checkpoint's 40960, is untested.
- Encoder buckets and attention blocks other than 8192 and 1024, and images
  larger than 448 x 448, are untested. The integration test runs one image
  size (448 x 448); the CPU tests also run 448 x 308.
- More than one image in one prompt is untested on device. Video input and
  the disaggregated encoder roles are not supported.
- The OCR request through `/v1/chat/completions` and the offline `LLM(...)`
  example in Usage were not run as written. The integration test builds its
  engine with the same TP, LNC, lengths, buckets, `max_pixels` and encoder
  config, plus the logit-validation arguments and its own registration, and
  sends the image through `LLM.generate`.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill, LoRA, speculative decoding, non-greedy on-device
  sampling, and a dataset accuracy evaluation.
- Other MonkeyOCRv2 checkpoints are untested.
