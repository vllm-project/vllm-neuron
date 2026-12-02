# LightOnOCR (LightOnOCR-1B-1025)

This folder serves LightOnOCR with vLLM on AWS Trainium through the
`vllm-neuron` plugin: `lightonai/LightOnOCR-1B-1025`, an OCR model that reads
the text of a document image, in BF16. The model is a Pixtral vision encoder
(24 layers), a projector that merges each 2 x 2 patch window into one image
token, and a Qwen3 text decoder (28 layers, 16 Q heads, 8 KV heads, head_dim
128, QK-norm, tied embeddings). A request takes an image and a text
instruction, or text only, and gives text out. `src/README.md` describes the
architecture, the image path and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/lightonocr
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `LightOnOCRForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `LightOnOCRForConditionalGeneration`. This
registration replaces it while the package is installed. The factory keeps
vLLM's multimodal processor of that class (the image resize and the expansion
of the image placeholder) and declares vLLM's multimodal interface, so the
front end accepts images as before. The differences from vLLM's class:

- An image must come as pixel data. Precomputed image embeddings
  (`image_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` (below): the vision encoder runs
  as its own compiled graph, one image in one attention block, and writes the
  image tokens into an on-device encoder cache.
- The disaggregated encoder roles (`mm_encoder_only`, `mm_language_model_only`)
  are rejected.

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 1 on one `trn2.48xlarge`: 8 logical NeuronCores (8
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. The text decoder's 16 Q heads and 8 KV heads give each rank 2 Q heads
and 1 KV head; the vision encoder's 16 heads give each rank 2 heads. The BF16
weights (about 2.3 GB) take about 0.3 GB of the 12 GiB of HBM of each rank.
The model length is 4096 tokens (the checkpoint's `max_position_embeddings`
is 8192), and each prompt prefills in one step. The integration test reaches
a context of 2,345 tokens (a 2,329-token OCR prompt and 16 generated tokens).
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
vllm serve lightonai/LightOnOCR-1B-1025 \
    --host 127.0.0.1 --port 8000 \
    --revision 7e3e7b0cb83e237e7d237af5a583a002ea632547 \
    --dtype bfloat16 --tensor-parallel-size 8 \
    --max-model-len 4096 --max-num-seqs 4 --max-num-batched-tokens 4096 \
    --no-enable-prefix-caching --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [4096], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"num_encoder_input_buckets": [12288], "encoder_attention_block_size": 12288, "tp_size": 8}}'
```

The model-specific arguments:

- `encoder_neuron_config` compiles the vision encoder for one attention block
  of 12288 patch rows, at encoder TP 8. The processor resizes an image so that
  its longest edge is at most 1540 pixels, so the largest image has
  110 x 110 = 12100 patches and fits the block. The factory rejects an engine
  without `encoder_neuron_config`.
- `--limit-mm-per-prompt '{"image": 1}'` is the tested setting: one image per
  prompt.
- `--max-num-batched-tokens 4096` equals `--max-model-len`, so each prompt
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
        "model": "lightonai/LightOnOCR-1B-1025",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

An OCR request sends the image through `/v1/chat/completions`, here as a
base64 data URL of a local file. The chat template of the checkpoint puts the
image placeholder in the prompt:

```bash
IMAGE=$(base64 -w0 page.png)
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "lightonai/LightOnOCR-1B-1025",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMAGE"'"}}
        ]}],
        "max_tokens": 512,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="lightonai/LightOnOCR-1B-1025",
    revision="7e3e7b0cb83e237e7d237af5a583a002ea632547",
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=4096,
    max_num_seqs=4,
    max_num_batched_tokens=4096,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"image": 1},
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [4096],
            "num_seqs_buckets": [4],
        },
        "encoder_neuron_config": {
            "num_encoder_input_buckets": [12288],
            "encoder_attention_block_size": 12288,
            "tp_size": 8,
        },
    },
)

# The prompt that the checkpoint's chat template gives for one image. vLLM
# expands the one <|image_pad|> token to the image's tokens.
prompt = (
    "<|im_start|>system<|im_end|>\n<|im_start|>user\n<|image_pad|>"
    "Read the text in the image.<|im_end|>\n<|im_start|>assistant\n"
)
image = Image.open("page.png").convert("RGB")
sampling_params = SamplingParams(temperature=0.0, max_tokens=512)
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

- <https://huggingface.co/lightonai/LightOnOCR-1B-1025/tree/7e3e7b0cb83e237e7d237af5a583a002ea632547>
  — the checkpoint that the tests use, at revision
  `7e3e7b0cb83e237e7d237af5a583a002ea632547`, which the tests pin. The model
  card's license is `apache-2.0`.

Other LightOnOCR checkpoints are untested. The config and the factory reject
a text activation other than SiLU, attention bias, a sliding window, a RoPE
type other than `default`, a projector with bias or an activation other than
GELU, a vision feature layer other than the last, a quantization other than
BF16, a missing `encoder_neuron_config`, the disaggregated encoder roles, an
encoder attention block that is not a multiple of 128 or is smaller than a
bucket, and a chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `LIGHTONOCR_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 1 and validates its logits against the HF
`LightOnOcrForConditionalGeneration` reference, with two prompts at a
4096-token model length, batch 1 and batch 4: an OCR request with a
1176 x 1540 document page drawn in the test (9240 patches, 2310 image tokens,
2329 prompt tokens), and a short text prompt. Each prompt generates 16
greedy tokens. The test asserts `result.passed` of
`multi_prompt_logit_validation`, and it checks that vLLM expands the image
placeholder to the HF processor's token ids. It needs 8 NeuronCores of one
`trn2.48xlarge`. The test registers the architecture in its own process and
fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.

vLLM forks the engine core from the test process, and a forked process hangs
in its first multi-threaded torch op once its parent has run one (torch's CPU
threads use GNU OpenMP, which does not survive a fork). The engine core runs
such an op at startup, when it processes a dummy image of the largest size.
So the test process runs torch on one thread with `OMP_NUM_THREADS=1`, and the
HF reference runs in a forked child on all threads. Run the integration test
in its own pytest process:

```bash
pytest contrib/models/lightonocr/test/integration/test_model.py \
    -v -s --timeout=10800
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory (a multimodal text generation model
  with vLLM's LightOnOCR processor), and the pinned revision in the tests and
  this README.
- `test_config.py`: the config of the pinned checkpoint from each config form,
  the rejected configurations, the prefill chunking check, and the weight
  mappings against the tensor names of the pinned checkpoint.
- `test_vision_preprocessing.py`: on the test page, the merge-window patch
  order, the patches against the HF patch convolution, the 2D rope against HF
  Pixtral, the projector against the HF projector, and the attention bounds.
- `test_tiny_model_cpu.py`: a tiny random checkpoint (2 text layers and 2
  vision layers with the head geometry of the 1B model) on 2 CPU ranks
  (TP 2). The shards of the production `load_weights` put back together give
  the checkpoint; `embed_multimodal` writes image tokens that match the HF
  vision tower and projector; an OCR prefill with the merged image tokens and
  padding slots gives the HF logits; the decode MLP matches HF. The
  comparisons are three-way (FP32 HF, BF16 HF, the model).
- `test_tiny_e2e_cpu.py`: an OCR request with the tiny checkpoint through
  vLLM in CPU mode at TP 1, from the front end's processor to the on-device
  encoder cache and the decode steps, against HF in FP32 and BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/lightonocr/test/unit -v --timeout=3600
```

On vLLM Neuron 0.32.0.1.3.0 on a host CPU: 30 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision encoder, the image merge and the decoder on the CPU paths of the
kernels.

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
| Architecture class | `LightOnOCRForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Pixtral vision encoder, projector and Qwen3 text decoder, BF16 |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 1 KV head per rank); vision encoder TP 8 |
| Context length | `--max-model-len 4096`; the integration test prompts have 2329 tokens (OCR) and a short text prompt, plus 16 generated tokens; contexts above 2,345 tokens are untested |
| Prefill | One step per prompt (segmented prefill off) |
| Vision encoder | One 12288-row attention block per image; images up to 1540 pixels on the longest edge |
| Registration | `pip install -e contrib/models/lightonocr` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 4096`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- Only TP 8 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees, other encoder TP degrees, encoder data parallelism and LNC 2 are
  untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Contexts above 2,345 tokens are untested: the longest test prompt is the
  2,329-token OCR prompt, with 16 generated tokens. A `--max-model-len` above
  4096, up to the checkpoint's 8192, is untested.
- Encoder buckets and attention blocks other than 12288 are untested. The
  integration test runs one image size (1176 x 1540); the CPU tests run
  392 x 504 with the tiny checkpoint.
- More than one image in one prompt is untested. Precomputed image embeddings
  and the disaggregated encoder roles are not supported.
- The OCR request through `/v1/chat/completions` and the offline `LLM(...)`
  example in Usage were not run as written. The integration test builds its
  engine with the same TP, LNC, lengths, buckets and encoder config, plus the
  logit-validation arguments and its own registration, and sends the image
  through `LLM.generate`.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill, decode context-length buckets, LoRA, speculative
  decoding, non-greedy on-device sampling, and a dataset accuracy evaluation.
- Other LightOnOCR checkpoints are untested.
