# PaddleOCR-VL (PaddleOCR-VL-1.6)

This folder serves PaddleOCR-VL with vLLM on AWS Trainium through the
`vllm-neuron` plugin: `PaddlePaddle/PaddleOCR-VL-1.6`, a document OCR
vision-language model, in BF16. The model is a SigLIP-style NaViT vision
encoder (27 layers), a projector that merges each 2 x 2 patch window into one
image token, and an ERNIE-4.5 style text decoder (18 layers, 16 Q heads, 2 KV
heads, head_dim 128, 3D M-RoPE, a separate LM head). A request takes an image
and a task prompt such as `OCR:`, or text only, and gives text out.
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
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `PaddleOCRVLForConditionalGeneration`. This
registration replaces it while the package is installed. The factory keeps
vLLM's multimodal processor of that class (the image resize and the expansion
of the image placeholder) and declares vLLM's multimodal interface, so the
front end accepts images as before. The differences from vLLM's class:

- The engine needs an `encoder_neuron_config` (below): the vision encoder runs
  as its own compiled graph, one image in one attention block, and writes the
  image tokens into an on-device encoder cache. An image with more patches
  than the block raises an error, so `max_pixels` must keep each image within
  the block.
- The disaggregated encoder roles (`mm_encoder_only`, `mm_language_model_only`)
  and speculative decoding are rejected.

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 1 on one `trn2.48xlarge`: 8 logical NeuronCores (8
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. The text decoder's 16 Q heads and 2 KV heads give each rank 2 Q heads
and 1 KV head (each KV head on 4 ranks). The vision encoder runs at encoder
data parallelism 8: each rank encodes one 1024-row attention block with all 16
heads. Of the 12 GiB of HBM of each rank, the BF16 weights take about 1.0 GB:
one eighth of the text decoder (0.93 GB in all) and the full vision encoder
and projector (0.88 GB), which each encoder DP rank holds. The model length is 2048 tokens (the checkpoint's
`max_position_embeddings` is 131072), and each prompt prefills in one step.
The integration test reaches a context of 285 tokens (a 269-token OCR prompt
and 16 generated tokens). Longer contexts are untested.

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

The model-specific arguments:

- `encoder_neuron_config` compiles the vision encoder for one graph of 8
  attention blocks of 1024 patch rows (the 8192-row bucket). The encoder runs
  at encoder DP 8, the default when `tp_size` is not set: each rank encodes one
  block. An image takes one block, so one encoder call runs up to 8 images.
  The factory rejects an engine without `encoder_neuron_config`, with
  `encoder_graph_shapes` instead of `num_encoder_input_buckets`, or with a
  block size that is not a multiple of 128.
- `--mm-processor-kwargs '{"max_pixels": 200704}'` (448 x 448) caps the
  processor so that the largest image has 32 x 32 = 1024 patches and fits one
  block. A larger `max_pixels` needs a larger `encoder_attention_block_size`,
  which is untested.
- `--limit-mm-per-prompt '{"image": 1}'` is the tested setting: one image per
  prompt.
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
- `--revision` pins the config, the tokenizer and the processor. The vLLM
  Neuron weight loader reads the safetensors files of a Hub id from the Hub's
  default branch (it downloads them without a revision). To serve the weights
  of the pinned revision, download that revision and pass its local directory
  as the model.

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
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Device results pending (TP 8, LNC 1)  | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6/tree/132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd>
  — the checkpoint that the tests use, at revision
  `132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd`, which the tests pin. The model
  card's license is `apache-2.0`.

Other PaddleOCR-VL checkpoints are untested. The config and the factory reject
projection bias, a text activation other than SiLU, a RoPE type other than
`default`, M-RoPE sections that do not fill `head_dim / 2`, a vision activation
other than the tanh GELU, a TP size other than 1, 2, 4 or 8, a quantization
other than BF16, a missing `encoder_neuron_config`, `encoder_graph_shapes`, the
disaggregated encoder roles, an encoder attention block that is not a multiple
of 128 or is larger than the largest bucket, and a chunked prefill without
segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `PADDLEOCR_VL_CHECKPOINT_DIR` (a
local snapshot of the pinned revision) when it is set, and from the
HuggingFace Hub otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 1 and validates its logits against the HF
`PaddleOCRVLForConditionalGeneration` reference, with three prompts at a
2048-token model length, batch 1 and batch 4: the text prompts
`"The color of the sky is"` (6 tokens) and
`"A short summary of the history of the printing press:"` (11 tokens), and an
OCR request with a 448 x 448 page drawn in the test (1024 patches, 256 image
tokens, 269 prompt tokens). Each prompt generates 16 greedy tokens. The test
asserts `result.passed` of `multi_prompt_logit_validation`, and it checks that
vLLM expands the image placeholder to the HF processor's token ids. The HF
reference unties the LM head and resizes the position grid with
`align_corners=False`, as the checkpoint's own code does (see
`src/README.md`). The test needs 8 NeuronCores of one `trn2.48xlarge`. It
registers the architecture in its own process and fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.

vLLM forks the engine core from the test process, and a forked process hangs
in its first multi-threaded torch op once its parent has run one (torch's CPU
threads use GNU OpenMP, which does not survive a fork). The engine core runs
such an op at startup, when it processes a dummy image of the largest size.
So the test process runs torch on one thread with `OMP_NUM_THREADS=1`, and the
HF reference runs in a forked child on all threads. Run the integration test
in its own pytest process:

```bash
pytest contrib/models/paddleocr_vl/test/integration/test_model.py \
    -v -s --timeout=10800
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory (a multimodal text generation model
  with vLLM's PaddleOCR-VL processor), and the pinned revision in the tests
  and this README.
- `test_config.py`: the config of the pinned checkpoint from each config form,
  the rejected configurations, the prefill chunking check, the TP check, and
  the weight mappings against the tensor names and dtypes of the pinned
  checkpoint.
- `test_preprocessing.py`: the merge-window patch order, the half-pixel
  position-grid weights against `F.interpolate`, the vision 2D RoPE against
  the transformers rotary embedding, the attention bounds, and the M-RoPE
  positions and the chunked cos and sin against the transformers model.
- `test_tiny_model_cpu.py`: a tiny random checkpoint (2 text layers and 2
  vision layers with the head geometry of PaddleOCR-VL-1.6) on 2 CPU ranks
  (TP 2, encoder DP 2). The shards of the production `load_weights` put back
  together give the checkpoint; `embed_multimodal` writes image rows for two
  images of different sizes that match the HF vision encoder and projector; an
  OCR prefill with the merged image rows, the M-RoPE positions and padding
  slots gives the HF logits. The comparisons are three-way (FP32 HF, BF16 HF,
  the model).
- `test_tiny_e2e_cpu.py`: an OCR request and a text request with the tiny
  checkpoint through vLLM in CPU mode at TP 1, from the front end's processor
  to the on-device encoder cache and the decode steps, against HF in FP32 and
  BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/paddleocr_vl/test/unit -v
```

On vLLM Neuron 0.32.0.1.3.0 on a host CPU: 36 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision encoder, the image merge and the decoder prefill on the CPU paths of
the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `PaddleOCRVLForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Vision encoder, projector and ERNIE-4.5 style text decoder with M-RoPE, BF16 |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 1 KV head per rank); vision encoder DP 8 |
| Context length | `--max-model-len 2048`; the integration test prompts have 6, 11 and 269 (OCR) tokens, plus 16 generated tokens; contexts above 285 tokens are untested |
| Prefill | One step per prompt (segmented prefill off) |
| Vision encoder | One 1024-row attention block per image; images up to 448 x 448 pixels (`max_pixels` 200704) |
| Registration | `pip install -e contrib/models/paddleocr_vl` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, `--mm-processor-kwargs '{"max_pixels": 200704}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- Only TP 8 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees, encoder TP (`tp_size` in `encoder_neuron_config`), other encoder DP
  degrees and LNC 2 are untested. The CPU unit tests run TP 1 and TP 2 with the
  tiny checkpoint.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Contexts above 285 tokens are untested: the longest test prompt is the
  269-token OCR prompt, with 16 generated tokens. A `--max-model-len` above
  2048, up to the checkpoint's 131072, is untested.
- Encoder buckets and attention blocks other than 8192 and 1024, and images
  larger than 448 x 448, are untested. The integration test runs one image
  size (448 x 448); the CPU tests also run 448 x 308.
- More than one image in one prompt is untested. Video input, the
  disaggregated encoder roles and speculative decoding are not supported.
- The OCR request through `/v1/chat/completions` and the offline `LLM(...)`
  example in Usage were not run as written. The integration test builds its
  engine with the same TP, LNC, lengths, buckets, `max_pixels` and encoder
  config, plus the logit-validation arguments and its own registration, and
  sends the image through `LLM.generate`.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill, LoRA, non-greedy on-device sampling, and a dataset
  accuracy evaluation.
- Other PaddleOCR-VL checkpoints are untested.
