# Mage-VL (Image and Text)

Serve [Mage-VL](https://huggingface.co/microsoft/Mage-VL)
(`microsoft/Mage-VL`) in BF16 with vLLM on AWS Trainium through the
`vllm-neuron` plugin. A request takes text, or text with an image, and returns
text. The model is a 24-layer ViT vision tower with a 3D RoPE and a 2 x 2 patch
merger, and a Qwen3 text decoder with 36 layers, hidden size 2560, GQA
attention (32 Q heads, 8 KV heads, head_dim 128) with a per-head RMSNorm on Q
and K, a SwiGLU MLP and 1D RoPE. The implementation is in `src/`, and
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
pip install -e contrib/models/mage_vl
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `MageVLForConditionalGeneration` in every vLLM process, so
`vllm serve` and `LLM(...)` need no other setup. vLLM has no class of its own
for this architecture; the entry point also brings the multimodal processor
of `src/factory.py`, which runs the checkpoint's `Qwen2VLImageProcessor` and
expands each `<|image_pad|>` placeholder to the image tokens.
`pip uninstall vllm-neuron-contrib-mage-vl` removes the registration.

`--trust-remote-code` is needed: vLLM reads the config through the
checkpoint's `configuration_mage_vl.py`. The Neuron model does not run the
checkpoint's model code; the tests use it as the reference.

The commands below are the tested configuration: TP 16 at LNC 1 on one
`trn2.48xlarge`, with the vision tower at encoder TP 16 on the same ranks.

### Serve with the OpenAI-compatible server

The first start compiles the text and vision graphs, which takes longer than
the default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve microsoft/Mage-VL \
    --revision d88b153285f1633a61b2f693c59c8576693af185 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1, "video": 0}' \
    --mm-processor-kwargs '{"max_pixels": 262144}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}, "encoder_neuron_config": {"tp_size": 16, "num_encoder_input_buckets": [1024], "encoder_attention_block_size": 1024}}'
```

`--host 127.0.0.1` keeps the server on the local machine; it listens on port
8000. The prefill bucket (2,048 tokens), the decode batch buckets (1 and 4)
and the vision bucket (one attention block of 1,024 patches) are the shapes of
the two integration test cases; each bucket compiles its own graph.

Then send a text request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "microsoft/Mage-VL",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

or an image request through the chat template:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "microsoft/Mage-VL",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/picture.jpg"}},
            {"type": "text", "text": "Describe the picture."}
        ]}],
        "max_tokens": 64,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from PIL import Image
from vllm import LLM, SamplingParams

# With this folder pip-installed, the plugin entry point has already
# registered MageVLForConditionalGeneration.
llm = LLM(
    model="microsoft/Mage-VL",
    revision="d88b153285f1633a61b2f693c59c8576693af185",
    trust_remote_code=True,
    tensor_parallel_size=16,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"image": 1, "video": 0},
    mm_processor_kwargs={"max_pixels": 262144},
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [1, 4],
        },
        "encoder_neuron_config": {
            "tp_size": 16,
            "num_encoder_input_buckets": [1024],
            "encoder_attention_block_size": 1024,
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=64)
prompt = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
    "Describe the picture.<|im_end|>\n<|im_start|>assistant\n"
)
outputs = llm.generate(
    [{"prompt": prompt, "multi_modal_data": {"image": Image.open("picture.jpg")}}],
    sampling_params,
)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application and call
`ModelRegistry.register_model("MageVLForConditionalGeneration", <the factory
class>)` before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). This reaches the engine core and the
workers only when they are forked, not under
`VLLM_WORKER_MULTIPROC_METHOD=spawn`.

Configuration notes:

- **Images.** Each image runs in one attention block of the vision tower, so
  it must have at most `encoder_attention_block_size` (1,024) patches of
  16 x 16 pixels. `"max_pixels": 262144` makes the image processor resize a
  larger image to fit; without it, the checkpoint's processor keeps images up
  to 4,000,000 pixels, and the encoder step raises a `ValueError` for an
  image above 1,024 patches. The commands accept one image per prompt and no
  video; the factory refuses an engine that accepts video.
- **Greedy sampling.** `all_greedy` on-device sampling makes every request
  greedy. Sampled requests are untested.
- **Context length.** `max_position_embeddings` is 262,144. The commands above
  use a 2,048-token model length, the length that the tests run; longer model
  lengths are untested.
- **Prefill steps.** Without segmented prefill, a prefill step attends only to
  its own tokens, so the factory refuses a `--max-num-batched-tokens` below
  `--max-model-len` unless segmented prefill is on. The commands above
  prefill every prompt in one step.
- **Tensor parallelism.** The tensor-parallel size must divide 32 (the Q
  heads), 9,728 (the MLP size) and 151,936 (the vocabulary), and divide or be a
  multiple of the 8 KV heads; the encoder `tp_size` must divide the 16 vision
  heads. Prefill is sequence-parallel, so a prefill bucket must be a multiple
  of the tensor-parallel size and larger than it. Set `"tp_size"` in
  `encoder_neuron_config`: without it the plugin runs the vision tower at
  TP 1 with data parallelism, which is untested.
- **LNC.** The commands set `"logical_nc_config": 1`, the default of vLLM
  Neuron 0.32.0.1.3.0, explicitly. TP 16 then uses 16 of the 128 logical
  NeuronCores of a `trn2.48xlarge`, each with 12 GiB of HBM; the BF16 weights
  (about 9.5 GB) take about 0.6 GB per rank. On Kubernetes, read "LNC on
  Kubernetes" in `docs/guides/features-guide.md` first.
- **Revision.** `--revision` pins the config, the tokenizer and the
  checkpoint's code. The vLLM Neuron weight loader downloads the safetensors
  files of a Hub id from the default branch, without a revision. To serve the
  weights of the pinned revision after the default branch moves, download that
  revision and pass its local directory as the model.
- **Startup time.** See the timeouts above.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1`. See the
top-level `README.md` for the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 16, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only; everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/microsoft/Mage-VL> at revision
  `d88b153285f1633a61b2f693c59c8576693af185`, which the tests pin (Apache 2.0).
  Set `MAGE_VL_CHECKPOINT_PATH` to a local snapshot of that revision to skip
  the download.

Other `MageVLForConditionalGeneration` checkpoints are untested. The factory
refuses a checkpoint that is not BF16 or is quantized, a text config with a
sliding window, an attention bias, an activation other than SiLU or a RoPE
type other than the default, a vision config with an RMSNorm tower, a pooling
head, merger position embeddings, a `temporal_patch_size` other than 1 or an
activation other than the exact GELU, a `quantization` other than `"bf16"` in
`neuron_config`, an FP8 KV cache, a missing `encoder_neuron_config`, the
disaggregated encoder roles, video inputs, and a prompt that can take more
than one prefill step without segmented prefill.

## Testing

The tests load `src/` by file location through `test/_local_src.py`, under
the module name `contrib_mage_vl_src`, so they need neither the repository
root on `sys.path` nor the `pip install`. `test/mage_vl_reference.py` holds the
reference helpers: the checkpoint's own HuggingFace code
(`trust_remote_code`) for the logits and the patch positions, its
`Qwen2VLImageProcessor` for the pixels, the test picture, and the tiny random
checkpoint of the CPU tests. `test/conftest.py` shuts down
the `MPExecutor` worker pool when the session ends. Every contrib folder has a
`test_model.py`, so run one model's tests per pytest invocation, or pass
`--import-mode=importlib`.

### Integration test

`test/integration/test_model.py` serves the model through the offline
`LLM(...)` API at TP 16 and LNC 1, with the vision tower at encoder TP 16, in
two cases, `test_model_accuracy[1-2048]` and `[4-2048]` (batch 1 and 4, model
length 2,048, each prompt prefilled in one step). Each case validates the raw
logits of three prompts, 16 generated tokens each: `The color of the sky is`,
`A short summary of the history of the printing press:`, and the chat-template
text of `Describe the shapes in the picture.` with the 448 x 448 picture that
`mage_vl_reference.make_image` draws (196 image tokens). The reference is the
checkpoint's `MageVLForConditionalGeneration` on the host CPU (Neuron, CPU
BF16 and CPU FP32) with the template tolerance map, and the test asserts
`result.passed`. It also asserts that vLLM expands the image placeholder to
the token ids of the reference prompt. The model scores 151,936 ids and the
tokenizer has 151,665, so the test requests the logits of all 151,936 ids
itself. It needs 16 NeuronCores.

The test reads the checkpoint from `MAGE_VL_CHECKPOINT_PATH`, or downloads the
pinned revision without it:

```bash
hf download microsoft/Mage-VL \
    --revision d88b153285f1633a61b2f693c59c8576693af185 \
    --local-dir /data/Mage-VL
export MAGE_VL_CHECKPOINT_PATH=/data/Mage-VL

NEURON_LOGICAL_NC_CONFIG=1 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
pytest contrib/models/mage_vl/test/integration/test_model.py \
    -v -s --timeout=14400
```

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no weights. It reads the config,
tokenizer, index and code files of the checkpoint from
`MAGE_VL_CHECKPOINT_PATH`, or downloads those small files at the pinned
revision.

- `test_registration.py`: the plugin entry point, the lazy and repeatable
  registration, vLLM's multimodal and text generation checks of the factory,
  the model runner methods, and the pinned revision.
- `test_config.py`: the config mapping of the real `config.json` (as a dict
  and as the checkpoint's HF config object), and the factory and engine checks
  (rejected checkpoint and engine settings).
- `test_weight_mapping.py`: every tensor of the checkpoint's safetensors index
  has one mapping, and the model built on the meta device has exactly the
  mapped parameters.
- `test_vision_rope.py`: the patch positions, the 3D RoPE tables and the
  permuted split rotate_half against the checkpoint's code.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the checkpoint's
  code, on 2 CPU ranks (TP 2, vision TP 2) under `MPExecutor`. The weight
  shards reconstruct the checkpoint; the image tokens in the encoder cache
  (cache blocks of 128 and 8 rows), a prefill with two images and a padded
  bucket followed by 3 decode steps, a text-only prefill and decode, and three
  images split into two encoder runs all match the checkpoint's model in FP32
  and BF16 (three-way); video inputs and bad grids raise before any cache
  block is allocated. The image patches are those of the checkpoint's image
  processor for the test picture.
- `test_tiny_e2e_cpu.py`: the full vLLM `LLM(...)` pipeline in CPU mode at
  TP 1 on the tiny checkpoint (with the real tokenizer and image processor):
  one image request, through the processor of `src/factory.py`, the encoder
  cache and on-device greedy sampling. The prompt ids must equal the
  reference ids, and the full-vocabulary logits of the 4 generated tokens
  must match the checkpoint's model (three-way). It needs 512 MiB of free
  `/dev/shm` and skips on a smaller one.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/mage_vl/test/unit/ -v --timeout=1800
```

On CPU, `NF.flash_attention`, `NF.segmented_attention` and
`NF.attention_decode` run their torch fallbacks, so the unit tests cover how
the model drives these kernels and not the NKI kernels.

### Optional: module tests

This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-04)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 (vision encoder TP 16) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint revision `d88b153285f1633a61b2f693c59c8576693af185`: the tests read
a local snapshot of it, and the server read the Hub id with `--revision` while
the Hub's default branch was at that revision. With the weights loaded, each
rank reported 0.61 GiB of HBM used and 11.39 GiB free at LNC 1.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (default `neuron_native` backend) | 35 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 16, LNC 1, encoder TP 16; batch 1, model length 2,048, one prefill step per prompt; 3 prompts (2 text, 1 image) × 16 greedy tokens | PASSED (226.7 s); two-way check 3/3 prompts |
| `test_model_accuracy[4-2048]` | The same at batch 4 (each prompt in all 4 rows) | PASSED (233.8 s); two-way check 3/3 prompts |
| `vllm serve` smoke | The serve command under Usage; 3 text prompts to `/v1/completions`, `max_tokens` 32 | passed (3/3 prompts) |
| `vllm serve` long-prompt smoke | The same server; a 1,447-token text prompt, `max_tokens` 512, `ignore_eos` | passed: one prefill step, 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length`, 6.3 s |

#### Logit validation

The prompts are `The color of the sky is` (6 tokens),
`A short summary of the history of the printing press:` (11 tokens) and the
image prompt: the chat-template text of `Describe the shapes in the picture.`
with the 448 x 448 test picture (224 tokens, 196 of them image tokens).

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0071 at token 15 | 0.0084 at token 4 | 0.0098 at token 3 | 0.0137 at token 0 | 0.0000, none |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0111 at token 0 | 0.0158 at token 0 | 0.0158 at token 0 | 0.0169 at token 0 | 0.1250 at token 10 (1 ULP, accepted) |
| `[1-2048]` | 3/3, the image prompt | PASSED | 0.0193 at token 14 | 0.0274 at token 13 | 0.0301 at token 13 | 0.0393 at token 15 | 0.0000, none |
| `[4-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0111 at token 14 | 0.0116 at token 4 | 0.0116 at token 4 | 0.0137 at token 0 | 0.0000, none |
| `[4-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0111 at token 0 | 0.0158 at token 0 | 0.0158 at token 0 | 0.0169 at token 0 | 0.0000, none |
| `[4-2048]` | 3/3, the image prompt | PASSED | 0.0203 at token 14 | 0.0275 at token 13 | 0.0276 at token 15 | 0.0393 at token 15 | 0.0000, none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first), and all 4 rows of `[4-2048]` give the same maxima. Both cases pass on
the per-prompt two-way check: 3/3 prompts, with every generated token within
every `TOL_MAP` bound and the argmax check (16 per prompt in `[1-2048]`, 64 in
`[4-2048]`). The
aggregate checks do not pass: `agg_sigma_ratio` is 1.0297 and 1.0174 (> 1.0),
and `agg_bc` is FAIL in both (lowest cross-prompt Bhattacharyya coefficient
0.9814 and 0.9823, at token 13). `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are
3/3 in both cases.

At generated token 10 of the printing-press prompt, the CPU BF16 reference's
top token is not the FP32 greedy token. In `[1-2048]` Neuron picks the FP32
token; its logits for the two tokens are 0.1250 apart, 1 BF16 ULP at their
magnitude, so the check accepts the divergence. In `[4-2048]` Neuron picks the
CPU BF16 token in all 4 rows, so there is no divergence against the reference;
the validation then feeds the FP32 token at that step and generates the
remaining tokens in a second pass.

Largest normalized error against the CPU FP32 reference over the 16 generated
tokens of each prompt (row 0 in `[4-2048]`). The ratio is the Neuron maximum
over the CPU BF16 maximum; `pp_max_linf_1.5x` and `pp_max_l2_1.5x` require it
below 1.5.

| Case | Prompt | CPU BF16 L∞ | Neuron L∞ | Ratio | CPU BF16 L2 | Neuron L2 | Ratio |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.0114 | 0.0100 | 0.88x | 0.0153 | 0.0129 | 0.84x |
| `[1-2048]` | 2/3 | 0.0134 | 0.0135 | 1.01x | 0.0373 | 0.0360 | 0.97x |
| `[1-2048]` | 3/3 | 0.0367 | 0.0384 | 1.05x | 0.0554 | 0.0569 | 1.03x |
| `[4-2048]` | 1/3 | 0.0114 | 0.0108 | 0.95x | 0.0153 | 0.0144 | 0.94x |
| `[4-2048]` | 2/3 | 0.0134 | 0.0135 | 1.01x | 0.0373 | 0.0359 | 0.96x |
| `[4-2048]` | 3/3 | 0.0367 | 0.0358 | 0.98x | 0.0554 | 0.0560 | 1.01x |

Per generated token, the largest Neuron over CPU BF16 L∞ ratio is 2.77x
(`[1-2048]`) and 2.58x (`[4-2048]`), at token 13 of the image prompt, where
the CPU BF16 error is 0.0139 (`pp_tok_linf_1.5x` is 2/3 in both cases).

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
the first 60 characters of each output as a Python string literal:

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of Germany is Berlin. The capital of Ita'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n<0: \n        print("Incorrect input") \n    elif n='` |

One more request with the three prompts and `max_tokens` 16 returned the
beginnings of the same three outputs.

Long-prompt smoke: a synthetic ledger of 46 trade records and a request for a
report, 1,447 prompt tokens, with `max_tokens` 512, `temperature` 0 and
`ignore_eos`, returned 512 completion tokens (1,959 of the 2,048 positions,
the prompt prefilled in one step); it checks the token counts only. The output
starts `' The ledger above provides a detailed record of trade activi'`.

### Model configuration

`MageVLForConditionalGeneration` at TP 16 and LNC 1 (2 Q heads and 1 KV head
per rank, each KV head on 2 ranks; 608 of the 9,728 MLP channels, padded to
640; 9,496 vocabulary rows), the vision tower at encoder TP 16 (1 head per
rank) with one 1,024-patch attention block and bucket, a model length and
batched-token limit of 2,048 (one prefill step per prompt), prefill bucket
`[2048]`, decode buckets `[1, 4]` in the serve command and the batch size of
each test case.

### Exceptions

- **Other parallel layouts:** TP degrees other than 16, LNC 2, vision data
  parallelism and more than one node are untested on device; TP 2 with
  vision TP 2 runs only in the CPU unit tests.
- **Trn3 and other plugin versions:** untested.
- **Quantization and the FP8 KV cache:** not supported. The factory rejects
  both.
- **Video and the StreamMind gate:** not implemented. The factory refuses an
  engine that accepts video, and `embed_multimodal` rejects video inputs.
- **Images:** the logit test covers one 448 x 448 image in one prompt,
  through `LLM.generate`. Image requests through `vllm serve` are untested;
  other image sizes and several images per prompt run only in the CPU unit
  tests, on a tiny checkpoint.
- **Prefix caching, chunked and segmented prefill:** untested on device. The
  segmented-prefill path is in the code; every device run sets
  `--max-num-batched-tokens` equal to `--max-model-len`.
- **Context:** logits are checked up to 240 positions (the 224-token image
  prompt and 16 generated tokens) at a 2,048-token model length, and the
  long-prompt serve smoke reached 1,959 positions, checking token counts only.
  Longer prompts and model lengths, up to the 262,144 positions of the
  checkpoint, are untested.
- **Speculative decoding, LoRA, sampled (non-greedy) on-device sampling and
  async scheduling:** untested.
- **No dataset evaluation and no performance figures.** The serve outputs
  are not compared with a reference. The offline `LLM(...)` example and the
  image chat request under Usage were not run as written.
