# Nemotron-Parse v1.1 (Image and Text)

Serve `nvidia/NVIDIA-Nemotron-Parse-v1.1` with vLLM on AWS Trainium through the
`vllm-neuron` plugin. Nemotron-Parse reads one document page image and writes
its text as markdown, with optional bounding boxes and element classes. It has
a RADIO ViT-H/16 image encoder with a convolutional neck (3201 encoder rows for
each 2048 x 1648 image) and a 10-layer MBart decoder, in BF16. vLLM Neuron
serves it as a decoder with an image prefix: each prompt starts with one
placeholder for each encoder row. `src/README.md` describes the architecture,
the KV-cache layout and the feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/nemotron_parse
```

The install adds `src/` as the package `nemotron_parse_neuron` and a
`vllm.general_plugins` entry point (`src/plugin.py`). vLLM runs the entry point
in every process it starts, so `vllm serve` and `LLM(...)` need no other
setup. The entry point does two things:

- It registers the native config classes of `src/hf_config.py` with
  `transformers.AutoConfig`. The checkpoint config is remote code that needs
  `timm`; with the native classes, vLLM loads it without remote code. Do not
  pass `--trust-remote-code`: with it, transformers loads the remote config
  instead.
- It registers `NemotronParseForConditionalGeneration`. vLLM has its own
  encoder-decoder class for this architecture; this registration replaces it
  while the package is installed, and the processor of `src/processor.py`
  replaces vLLM's encoder-decoder processor.

The tested configuration is TP 8 at LNC 1 on one `trn2.48xlarge`: each rank
holds 2 decoder heads and 2 encoder heads. Each prompt needs exactly one image;
a request without an image gives no meaningful output.

### Serve with the OpenAI-compatible server

The first start compiles the encoder, prefill and decode graphs, which can take
longer than the default timeouts of vLLM and of the Neuron compiler. The
integration test raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

`--host 127.0.0.1` keeps the server local to the host; it listens on port
8000.

```bash
vllm serve nvidia/NVIDIA-Nemotron-Parse-v1.1 \
    --host 127.0.0.1 --port 8000 \
    --revision 6c8e17ba8001b3e5785a4fb8129b0b2dea951d46 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 4 \
    --block-size 32 \
    --limit-mm-per-prompt '{"image": 1}' \
    --generation-config vllm \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "encoder_neuron_config": {"tp_size": 8, "dp_size": 1, "encoder_attention_block_size": 3328, "num_encoder_input_buckets": [3328]}, "neuron_config": {"num_batched_tokens_buckets": [4096], "num_seqs_buckets": [4]}}'
```

- `encoder_neuron_config` sizes the encoder graph and the on-device encoder
  cache. One cache block holds the 3201 rows of one image, so
  `encoder_attention_block_size` must be at least 3201.
- Each prompt prefills in one step: `--max-num-batched-tokens` and the prefill
  bucket are the model length, and they must be at least 3328, the cache block
  of one image.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the vLLM
  Neuron 0.32 default, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `--generation-config vllm` keeps the checkpoint's `generation_config.json`
  (`repetition_penalty` 1.1) out of the request defaults. The Neuron
  on-device sampler does not apply repetition, presence or frequency
  penalties, so a request is decoded without them.
- `--revision` pins the config and the tokenizer. The Hub's default branch is
  at this revision.

Then send a page image with the task prompt of the model card:

```python
import base64

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
with open("page.png", "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()

response = client.chat.completions.create(
    model="nvidia/NVIDIA-Nemotron-Parse-v1.1",
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "</s><s><predict_bbox><predict_classes><output_markdown>",
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                },
            ],
        }
    ],
    max_tokens=512,
    temperature=0,
    extra_body={"skip_special_tokens": False},
)
print(response.choices[0].message.content)
```

### Offline inference with the Python API

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="nvidia/NVIDIA-Nemotron-Parse-v1.1",
    revision="6c8e17ba8001b3e5785a4fb8129b0b2dea951d46",
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=4096,
    max_num_batched_tokens=4096,
    max_num_seqs=4,
    block_size=32,
    limit_mm_per_prompt={"image": 1},
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "encoder_neuron_config": {
            "tp_size": 8,
            "dp_size": 1,
            "encoder_attention_block_size": 3328,
            "num_encoder_input_buckets": [3328],
        },
        "neuron_config": {
            "num_batched_tokens_buckets": [4096],
            "num_seqs_buckets": [4],
        },
    },
)

prompt = {
    "prompt": "</s><s><predict_bbox><predict_classes><output_markdown>",
    "multi_modal_data": {"image": Image.open("page.png")},
}
sampling_params = SamplingParams(
    temperature=0.0, max_tokens=512, skip_special_tokens=False
)
for output in llm.generate([prompt], sampling_params):
    print(output.outputs[0].text)
```

The processor converts the image to RGB, makes it smaller to fit 2048 x 1648
when it is larger (the aspect ratio is kept), pads it with black at the centre,
and normalizes it with the CLIP mean and standard deviation of
`preprocessor_config.json`.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Device results pending (TP 8, LNC 1) | Not tested |

## Example Checkpoints

- <https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-v1.1/tree/6c8e17ba8001b3e5785a4fb8129b0b2dea951d46>
  — the only checkpoint that the tests use, at the revision that they pin. Its
  license is the NVIDIA Open Model License (see the model card).

No other checkpoint was run. The config rejects a RADIO backbone other than
ViT-H/16, a token layout other than 4 CLS tokens and 4 registers, an image size
whose longer patch side is not the position-embedding grid, a tied `lm_head`
and a decoder activation other than exact GELU.

## Testing

The integration test builds a vLLM engine with `LLM(...)` at TP 8 and LNC 1
and validates its logits for two short text prompts with one image, 16
generated tokens each, at batch 1 and batch 4 with a 4096-token model length.
The image is a deterministic 400 x 600 document image (a header, ruled text
and a table), so each prompt is 3201 image placeholders and the text tokens.
It needs 8 NeuronCores at LNC 1 on one `trn2.48xlarge`:

```bash
pytest contrib/models/nemotron_parse/test/integration/test_model.py \
    -v -s --timeout=10800
```

The checkpoint's HF modeling code is remote code whose RADIO encoder needs
`timm`, so the golden reference is `test/nemotron_parse_reference.py`: the
RADIO encoder and the neck in plain PyTorch, and the transformers
`MBartForCausalLM` decoder (with a zero position table) that cross-attends to
the encoder rows of the same image. It reads the checkpoint directly. The test
asserts `result.passed` of `multi_prompt_logit_validation` against the
template `TOL_MAP`.

The test registers the config classes and the architecture in its own
process, so it fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or
`fork`. It reads the checkpoint from `NEMOTRON_PARSE_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise, and it loads this folder's code by file location through
`test/_local_src.py`. Every contrib model has a
`test/integration/test_model.py`, so collect one model per pytest invocation
or pass `--import-mode=importlib`.

### Unit tests

`test/unit/` needs no Neuron device and no checkpoint download:

- `test_nemotron_parse_cpu.py`: the entry point; the checkpoint config (its
  fields at the pinned revision, with the remote-code `auto_map`) loads with
  the native classes and no remote code; vLLM resolves the architecture to
  this folder's factory and builds the decoder-prefix processor (3201
  placeholders, the pixels of the reference); the config mapping and the
  rejected configs; the image preprocessing; the weight loaders and the weight
  mappings.
- `test_tiny_e2e.py`: a tiny random checkpoint with the real tensor names (a
  192 x 176 image, 25 encoder rows) served by `LLM(...)` in CPU mode with the
  logit-test arguments and the NKI simulator, at TP 1 and TP 2, with a decode
  batch of 2 and 3 requests. Each worker first runs its encoder warmup on the
  model's synthetic encoder inputs. The greedy tokens and the raw logits match
  the FP32 reference.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/nemotron_parse/test/unit -v --timeout=3600
```

This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending.

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native` | 18 passed |
| `test_model_accuracy[1-4096]` | TP 8, LNC 1, batch 1, model length 4,096, 2 prompts with one image × 16 greedy tokens | Pending |
| `test_model_accuracy[4-4096]` | The same at batch 4 (each prompt in all 4 rows) | Pending |
| `vllm serve` smoke | The serve command under Usage | Pending |

### Exceptions

- **Parallelism.** TP 1, 2, 4 and 16, LNC 2 and Trn3 are untested on device;
  TP 1 and TP 2 run only in the CPU tiny test.
- **Context.** The device test covers 3201 image rows plus a short text prompt
  and 16 output tokens at a 4096-token model length. Longer text or output up
  to 4096 positions, and model lengths above 4096 (the checkpoint allows
  9000), are untested.
- **Images.** One image for each prompt, at the 2048 x 1648 processor size.
  More than one image, other processor sizes and requests without an image
  are not supported. Only the deterministic test image runs on device; the
  OCR output quality is not evaluated.
- **Decoding.** The on-device sampler does not apply the repetition penalty
  that the model card uses (1.1). Only greedy decoding is in the device test.
- **Features.** Not supported: chunked or segmented prefill, prefix caching,
  speculative decoding, quantization, the FP8 KV cache and LoRA.
  `/v1/chat/completions` with an image and async scheduling are untested.
- **Other versions.** Other vLLM Neuron versions and other checkpoints are
  untested, and so are the Usage examples as written.
