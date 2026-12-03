# Phi-3-Vision (Image and Text)

Serve `microsoft/Phi-3-vision-128k-instruct` in BF16 with vLLM on AWS Trainium
through the `vllm-neuron` plugin. The model is a CLIP ViT-L/14-336 image
encoder with an HD transform (a global crop and up to 16 sub crops of 336 x 336
pixels, 2 x 2 token merge, learned separators), a two-layer projector, and a
Phi-3-mini text decoder (32 layers, 32 Q heads and 32 KV heads of dimension 96,
LongRoPE). A request takes images and text, or text only, and gives text out.
The implementation is in `src/`, and `src/README.md` describes the
architecture, the image path and the kernel map.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/phi3_v
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Phi3VForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find the architecture with no other setup.

vLLM has its own class for `Phi3VForCausalLM`, and this registration replaces
it while the package is installed. The factory keeps that class's multimodal
processor (the checkpoint's HD image processor and the expansion of the
`<|image_N|>` placeholders), so the front end accepts images as before. The
differences from vLLM's class:

- An image must come as pixel data. Precomputed image embeddings
  (`image_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` (below): the image encoder runs
  as its own compiled graph on a bucket of crops and writes the image tokens
  into an on-device encoder cache.
- The disaggregated encoder roles (`mm_encoder_only`, `mm_language_model_only`)
  are rejected.
- LongRoPE: a step uses the long factors when one of its positions is 4096 or
  more, as the HF reference does. vLLM's class uses them at every position
  when `--max-model-len` is above 4096. At the tested model length of 4096 both
  use the short factors.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which takes longer than the default
timeouts of vLLM and of the Neuron compiler. The integration test raises them
to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

This is the command of the recorded serve run:

```bash
vllm serve microsoft/Phi-3-vision-128k-instruct \
    --host 127.0.0.1 --port 8000 \
    --revision ed2772fabe9dc9acd0caad54b62761d92520cc44 \
    --trust-remote-code --dtype bfloat16 --tensor-parallel-size 16 \
    --max-model-len 4096 --max-num-seqs 4 --max-num-batched-tokens 4096 \
    --no-enable-prefix-caching --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [4096], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"num_encoder_input_buckets": [20], "tp_size": 16}}'
```

`--host 127.0.0.1` keeps the server on the loopback interface. The
model-specific arguments:

- `--trust-remote-code`: the checkpoint's config and image processor are
  remote code.
- `encoder_neuron_config` compiles the image encoder for one bucket of 20
  crops at encoder TP 16. With the checkpoint's `num_crops` of 16 an image has
  at most 17 crops, so the largest image fits one bucket. The factory rejects
  an engine without `num_encoder_input_buckets`.
- `--max-num-batched-tokens 4096` equals `--max-model-len`, so each prompt
  prefills in one step. Without segmented prefill the factory rejects a
  smaller value, because a later chunk would not see the earlier ones.
- `"logical_nc_config": 1` sets LNC 1 explicitly, in case the environment sets
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `--revision` pins the config, the tokenizer and the processor code. To pin
  the weights too, download that revision and pass its local directory as the
  model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "microsoft/Phi-3-vision-128k-instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

An image request goes through `/v1/chat/completions`, here as a base64 data
URL of a local file. The checkpoint's chat template puts the `<|image_1|>`
placeholder in the prompt:

```bash
IMAGE=$(base64 -w0 photo.jpg)
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "microsoft/Phi-3-vision-128k-instruct",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$IMAGE"'"}},
            {"type": "text", "text": "What is shown in this image?"}
        ]}],
        "max_tokens": 128,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="microsoft/Phi-3-vision-128k-instruct",
    revision="ed2772fabe9dc9acd0caad54b62761d92520cc44",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=16,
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
        "encoder_neuron_config": {"num_encoder_input_buckets": [20], "tp_size": 16},
    },
)

# The chat prompt of the checkpoint for one image. vLLM expands <|image_1|>
# to the image's tokens.
prompt = "<|user|>\n<|image_1|>\nWhat is shown in this image?<|end|>\n<|assistant|>\n"
image = Image.open("photo.jpg").convert("RGB")
sampling_params = SamplingParams(temperature=0.0, max_tokens=128)
outputs = llm.generate(
    {"prompt": prompt, "multi_modal_data": {"image": image}}, sampling_params
)
print(outputs[0].outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 16, LNC 1) | Not tested |

## Example Checkpoints

- <https://huggingface.co/microsoft/Phi-3-vision-128k-instruct/tree/ed2772fabe9dc9acd0caad54b62761d92520cc44>
  — the only checkpoint with recorded runs, at the revision that the tests
  pin. The model card's license is `mit`.

Other `Phi3VForCausalLM` checkpoints are untested. The config and the factory
reject a `model_type` other than `phi3_v`, a text activation other than SiLU, a
RoPE scaling type other than `su` or `longrope`, LongRoPE factor lists that are
not `head_dim / 2` long, a sliding window smaller than
`max_position_embeddings`, an image encoder other than
`openai/clip-vit-large-patch14-336`, an HD transform order other than
`sub_glb`, a projector other than the MLP, a checkpoint without the HD
transform and learnable separators, and a quantization other than BF16.

## Testing

The integration test builds the engine with `LLM(...)` at TP 16 and LNC 1 and
validates its logits against a reference on the host CPU (the `transformers`
`Phi3ForCausalLM` for the text decoder, with the checkpoint's own
`image_embedding_phi3_v.py` for the image tokens). It runs three prompts with
16 greedy tokens each, at batch 1 and batch 4: two text prompts and an image
request with a 640 x 480 image drawn in the test (a 3 x 4 grid of crops, 1,921
image tokens, 1,939 prompt tokens). It needs 16 NeuronCores at LNC 1 on one
`trn2.48xlarge`:

```bash
pytest contrib/models/phi3_v/test/integration/test_model.py \
    -v -s --timeout=10800
```

Run it in its own pytest process. vLLM forks the engine core from the test
process, and torch's GNU OpenMP threads do not survive a fork, so the test runs
torch on one thread (`OMP_NUM_THREADS=1`) and computes the reference in a
forked child. The test registers the factory itself instead of through the
installed entry point, so it fails early unless `VLLM_WORKER_MULTIPROC_METHOD`
is unset or `fork`.

The tests load `src/` by file location through `test/_local_src.py`, so they
need neither the repository root on `sys.path` nor a particular working
directory. They read the checkpoint from `PHI3V_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise. Every contrib model names its integration test `test_model.py`, so
collect one model per pytest invocation, or pass `--import-mode=importlib`.

### Unit tests

`test/unit/` needs no Neuron hardware and reads no weights of the real
checkpoint:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a multimodal text generation
  model with vLLM's Phi-3-Vision processor).
- `test_config.py`: the config parse, the rejected configurations, the weight
  mappings against the checkpoint's tensor names, the image-token count and HD
  gather plan of the test image, vLLM's placeholder expansion against the HF
  processor, the LongRoPE tables against `transformers` (short, boundary and
  long positions), and the padded head layout.
- `test_tiny_model_cpu.py`: a tiny random checkpoint on 2 CPU ranks (2 Q and 2
  KV heads per rank, as at TP 16): weight-shard reconstruction, the image
  encoder against the checkpoint's `Phi3ImageEmbedding`, an image prefill,
  two decode steps at batch 3 with a padding row, and the decode MLP, each
  three-way (FP32 reference, BF16 reference, the model).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/phi3_v/test/unit -v --timeout=3600
```

This folder has no module tests; `test_tiny_model_cpu.py` covers the image
encoder, the image merge and the decoder on the CPU paths of the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 (text decoder and image encoder) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint at revision `ed2772fabe9dc9acd0caad54b62761d92520cc44`: the tests
read a local snapshot through `PHI3V_CHECKPOINT_DIR`, and the server read the
Hub id with `--revision` (the Hub's default branch is that revision).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance | 22 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-4096]` | TP 16, LNC 1, batch 1, max model length 4,096, one-step prefill, 3 prompts of 7, 12 and 1,939 tokens (the third with the test image: 13 crops in one 20-crop encoder call, 1,921 image tokens) × 16 greedy tokens | PASSED, per-prompt two-way check 3/3 |
| `test_model_accuracy[4-4096]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, per-prompt two-way check 3/3 in all 4 rows |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/phi3_v`; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), with 14, 32 and 32 completion tokens |
| `vllm serve` long-prompt smoke | The same server: a 1,922-token text prompt (a synthetic ledger of 53 trade records and a request to summarize it), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,922 prompt tokens, 512 completion tokens, `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/3, `The color of the sky is` | PASSED | 0.0071 at token 12 | 0.0122 at token 13 | 0.0129 at token 13 | 0.0111 at token 13 | none |
| `[1-4096]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0104 at token 7 | 0.0122 at token 0 | 0.0125 at token 1 | 0.0151 at token 1 | none |
| `[1-4096]` | 3/3, the test image and `What shapes are in this image?` | PASSED | 0.0072 at token 15 | 0.0093 at token 5 | 0.0140 at token 15 | 0.0165 at token 15 | none |
| `[4-4096]` | 1/3, `The color of the sky is` | PASSED | 0.0071 at token 12 | 0.0122 at token 13 | 0.0129 at token 13 | 0.0111 at token 13 | none in all 4 rows |
| `[4-4096]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0104 at token 7 | 0.0122 at token 0 | 0.0125 at token 1 | 0.0151 at token 1 | none in all 4 rows |
| `[4-4096]` | 3/3, the test image and `What shapes are in this image?` | PASSED | 0.0072 at token 15 | 0.0093 at token 5 | 0.0140 at token 15 | 0.0165 at token 15 | none in all 4 rows |

Neuron against the CPU BF16 reference over the 16 generated tokens of each
prompt (token 0 is the first; prompt 3 is the checkpoint's chat prompt
`<|user|>\n<|image_1|>\nWhat shapes are in this image?<|end|>\n<|assistant|>\n`
with the test image; `[4-4096]` has the same maxima in all 4 rows). Both cases
pass on the per-prompt two-way check (3/3 prompts), with the aggregate σ-ratio
0.9906 ≤ 1.0, `agg_bc` PASS (lowest 0.9919 at token 7), `pp_max_linf_1.5x` 3/3
and `pp_max_l2_1.5x` 3/3.

#### Serve smoke

| Prompt | First 60 characters of the completion (Python string literal) |
|---|---|
| `The capital of France is` | `' Paris.\n\n The capital of France is Paris.'` (the whole output, 14 tokens) |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 1:\n        return n\n    else:\n        return fi'` |

The long-prompt smoke checks lengths and the finish reason only; its completion
starts `' \nThe ledger above contains records of trade transactions fr'`.

### Model configuration

The architecture class is `Phi3VForCausalLM`. TP 16 at LNC 1 on one
`trn2.48xlarge` gives each rank 2 Q heads and 2 KV heads of the text decoder,
and the image encoder (encoder TP 16) 1 of the 16 CLIP heads, which makes 16
the largest TP degree. Each prompt prefills in one step (one 4,096-token
prefill bucket, segmented prefill off); decode uses one bucket of the batch
size (1 and 4 in the integration test, 4 in the serve run), and the encoder one
bucket of 20 crops, for images of up to 17 crops.

### Exceptions

- Untested: TP other than 16, other encoder TP degrees, encoder data parallelism, LNC 2,
  Trn3, vLLM Neuron other than 0.32.0.1.3.0, and other `Phi3VForCausalLM` checkpoints.
- Context: the logit test reaches 1,955 positions, the long-prompt smoke 2,434 (lengths only).
  Untested on Neuron: longer contexts, `--max-model-len` above 4096, the long LongRoPE factors.
- Images: one 640 x 480 image (13 crops) per prompt, through `LLM.generate`. Untested: more
  images per prompt, other encoder buckets, and the image requests under Usage as written.
- Not supported: precomputed image embeddings, the disaggregated encoder roles, and
  quantization other than BF16.
- Untested features: the FP8 KV cache, prefix caching, chunked or segmented prefill, LoRA,
  speculative decoding and non-greedy sampling.
- No dataset evaluation; the serve smokes check only non-empty outputs and lengths. Both logit
  cases read cached references, so the forked-child reference path did not run on Neuron.
