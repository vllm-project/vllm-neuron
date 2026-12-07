# Bee (Bee-8B-RL)

Serve `Open-Bee/Bee-8B-RL`, a LLaVA-OneVision style vision-language model,
with vLLM on AWS Trainium through the `vllm-neuron` plugin, in BF16. The model
is a SigLIP vision tower, a two-layer projector with a LayerNorm in front, and
a Qwen3-8B text decoder. An image becomes one base tile and a grid of
384 x 384 tiles (anyres, `anyres_max_6`). A request takes one image and text,
or text only, and gives text out. `src/README.md` describes the architecture,
the image path and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/bee
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `BeeForConditionalGeneration`, the architecture in the checkpoint's
`config.json`, in every vLLM process. `vllm serve` and `LLM(...)` then find
the architecture with no other setup.

vLLM has its own class for `BeeForConditionalGeneration`; this registration
replaces it while the package is installed and keeps vLLM's multimodal
processor of that class (`LlavaNextMultiModalProcessor` with
`BeeProcessingInfo`), so the front end accepts images as before. The vision
tower runs as its own compiled graph and writes the image tokens into an
on-device encoder cache, so the engine needs an `encoder_neuron_config`
(below). The checkpoint's config class, processor and HF model are remote
code, so the commands pass `--trust-remote-code` (`trust_remote_code=True`).

The commands below use the tested configuration: tensor parallelism 16 at
LNC 1 on one `trn2.48xlarge` (16 of its 128 logical NeuronCores), the vision
tower at encoder TP 16, and an 8192-token model length. Each rank holds 2 of
the 32 Q heads and 1 of the 8 KV heads of the text decoder (each KV head is on
2 ranks), and 1 of the 16 vision heads.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=10800 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve Open-Bee/Bee-8B-RL \
    --host 127.0.0.1 --port 8000 \
    --revision ef2808afd00cbd4194e0a5b7e6e8c6253dab37e8 \
    --trust-remote-code \
    --dtype bfloat16 --tensor-parallel-size 16 \
    --max-model-len 8192 --max-num-seqs 4 --max-num-batched-tokens 8192 \
    --no-enable-prefix-caching --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [8192], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"num_encoder_input_buckets": [2916, 29160], "encoder_attention_block_size": 729, "tp_size": 16}}'
```

The model-specific arguments:

- `encoder_neuron_config` compiles the vision tower for 4 tiles (2916 rows)
  and 40 tiles (29160 rows), sharded over the 16 ranks (`tp_size` 16); an
  encoder call runs the smallest bucket that holds its tiles. A tile is 729
  patches (27 x 27), one attention block, and an image needs at most 37 tiles
  (the base tile and a 6 x 6 grid). The factory rejects an engine without
  `encoder_neuron_config`, an attention block other than 729, a bucket that is
  not a multiple of 729, a largest bucket below 37 tiles, and encoder DP > 1.
- `--limit-mm-per-prompt '{"image": 1}'`: one image per prompt, the tested
  setting. One image gives up to about 6,000 image tokens, hence the 8192
  model length.
- `--max-num-batched-tokens 8192` equals `--max-model-len`, so each prompt
  prefills in one step (segmented prefill off). The factory then refuses
  prefix caching, because the prefill attention sees only its own step.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size, and
  `"all_greedy": true` makes on-device sampling greedy, the tested setting.
- `--revision` pins the config, tokenizer, processor and remote code. The
  weight loader reads the safetensors of a Hub id from the default branch, so
  to serve the pinned weights, pass a local snapshot of that revision as the
  model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Open-Bee/Bee-8B-RL",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

An image request goes through `/v1/chat/completions`, here as a base64 data
URL of a local file. The chat template of the checkpoint puts the `<image>`
placeholder in the prompt:

```bash
IMAGE=$(base64 -w0 picture.png)
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Open-Bee/Bee-8B-RL",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMAGE"'"}},
            {"type": "text", "text": "Describe the picture in one sentence."}
        ]}],
        "max_tokens": 64,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="Open-Bee/Bee-8B-RL",
    revision="ef2808afd00cbd4194e0a5b7e6e8c6253dab37e8",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=16,
    max_model_len=8192,
    max_num_seqs=4,
    max_num_batched_tokens=8192,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"image": 1},
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [8192],
            "num_seqs_buckets": [4],
        },
        "encoder_neuron_config": {
            "num_encoder_input_buckets": [2916, 29160],
            "encoder_attention_block_size": 729,
            "tp_size": 16,
        },
    },
)

# The prompt that the checkpoint's chat template gives for one image. vLLM
# expands the one <image> token to the image's tokens.
prompt = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n<image>\nDescribe the picture in one sentence.<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n"
)
image = Image.open("picture.png").convert("RGB")
sampling_params = SamplingParams(temperature=0.0, max_tokens=64)
outputs = llm.generate(
    {"prompt": prompt, "multi_modal_data": {"image": image}}, sampling_params
)
print(outputs[0].outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 16, LNC 1)          | Not tested       |

## Example Checkpoints

- <https://huggingface.co/Open-Bee/Bee-8B-RL/tree/ef2808afd00cbd4194e0a5b7e6e8c6253dab37e8>
  — the revision that the tests pin. The model card's license is `apache-2.0`.

Other Bee checkpoints are untested. The config and the factory reject, in
the text decoder, an activation other than SiLU, attention bias, a sliding
window and a RoPE type other than `default`; in the vision path, an
activation other than `gelu_pytorch_tanh`, a projector activation other than
GELU or a projector without bias, a `vision_feature_layer` other than -1, a
`vision_feature_select_strategy` other than `full`, a `vision_aspect_ratio`
other than `anyres_max_<N>`, and a checkpoint without `image_newline` or
`image_grid_pinpoints`; and quantization, a KV cache dtype other than BF16, a
TP degree that does not split the text heads, the component data-parallel
options (`attention_dp_size` and the like), speculative decoding and decode
context parallelism.

## Testing

The tests load this folder's code by file location (`test/_local_src.py`),
from any working directory. Every contrib model has a
`test/integration/test_model.py`, and pytest's default `prepend` import mode
keys a test module on its basename, so collect one model per invocation or
pass `--import-mode=importlib`. The tests read the pinned checkpoint from
`BEE_CHECKPOINT_PATH` (a local snapshot of the pinned revision) when it is
set, and from the HuggingFace Hub otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 16
and LNC 1 and validates its logits against the checkpoint's own HF
`BeeForConditionalGeneration` (remote code; FP32, and BF16 teacher-forced), at
batch 1 and batch 4 with an 8192-token model length. Three prompts generate 16
greedy tokens each: `"The color of the sky is"` (6 tokens),
`"A short summary of the history of the printing press:"` (11 tokens), and the
chat turn "Describe the picture in one sentence." with a 1920 x 1080 picture
drawn in the test (16 tiles; the unpad and the `anyres_max_6` downscale apply;
5,090 image tokens, 5,119 prompt tokens). The test asserts `result.passed` of
`multi_prompt_logit_validation` and that vLLM expands the image placeholder to
the HF processor's token ids. It needs 16 NeuronCores of one `trn2.48xlarge`.

The test registers the architecture in its own process, so it fails early
unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`. Because GNU OpenMP
does not survive the fork of the engine core, the test process runs torch on
one thread and the HF reference runs in a forked child. Run the integration
test in its own pytest process:

```bash
pytest contrib/models/bee/test/integration/test_model.py \
    -v -s --timeout=14400
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device and no remote code of the
checkpoint:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory and the pinned revision.
- `test_config.py`: the config of the pinned checkpoint, the rejected
  configurations, the TP, prefill and engine checks, and the weight mappings
  against the tensor names of the pinned checkpoint.
- `test_anyres.py`: the image layout for 7 image sizes against the
  checkpoint's `pack_image_features` written out in torch, the image token
  count against vLLM's `BeeProcessingInfo`, and the 37-tile maximum.
- `test_tiny_model_cpu.py`: a tiny random checkpoint (2 Qwen3 layers, 2
  SigLIP layers) on 2 CPU ranks (TP 2, encoder TP 2) at LNC 1: the weight
  shards, the 5,090 image rows of a 1920 x 1080 image, and an image prefill
  with padding slots and one decode step, three-way against a transformers
  reference with the checkpoint's projector and anyres pack.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/bee/test/unit -v --timeout=3600
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision tower, the image merge and the decoder on the CPU paths of the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 (vision encoder TP 16) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The tests and the server used the pinned revision
`ef2808afd00cbd4194e0a5b7e6e8c6253dab37e8` (the Hub's default branch is at the
same revision).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, on the host CPU of the instance | 58 passed, 0 failed, 0 skipped: `test_config.py` 36, `test_anyres.py` 15, `test_registration.py` 4, `test_tiny_model_cpu.py` 3 |
| `test_model_accuracy[1-8192]` | TP 16, LNC 1, BF16, batch 1, model length 8,192, one prefill step per prompt, encoder buckets of 4 and 40 tiles, 3 prompts × 16 greedy tokens | PASSED, 3/3 prompts (16 of 16 tokens each) |
| `test_model_accuracy[4-8192]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, 3/3 prompts (64 of 64 tokens each) |
| `vllm serve` smoke | The serve command under Usage, text prompts | passed (3/3 prompts) |
| `vllm serve` long-prompt smoke | The same server, a 5,095-token text prompt, `max_tokens` 512 | passed: one prefill step, 512 completion tokens, `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-8192]` | 1/3, `The color of the sky is` | PASSED | 0.0072 at token 1 | 0.0107 at token 0 | 0.0107 at token 0 | 0.0107 at token 0 | 0.0000 at token 0 (a tie) |
| `[1-8192]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0079 at token 0 | 0.0119 at token 10 | 0.0140 at token 3 | 0.0163 at token 3 | none |
| `[1-8192]` | 3/3, the image prompt (the picture and `Describe the picture in one sentence.`) | PASSED | 0.0108 at token 4 | 0.0111 at token 15 | 0.0111 at token 15 | 0.0159 at token 15 | none |
| `[4-8192]` | 1/3, `The color of the sky is` | PASSED | 0.0072 at token 1 | 0.0107 at token 0 | 0.0107 at token 0 | 0.0109 at token 4 | 0.0000 at token 0 (a tie, all 4 rows) |
| `[4-8192]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0152 at token 3 | 0.0162 at token 3 | 0.0162 at token 3 | 0.0180 at token 3 | none |
| `[4-8192]` | 3/3, the image prompt | PASSED | 0.0111 at token 3 | 0.0111 at token 3 | 0.0131 at token 15 | 0.0158 at token 15 | none |

Neuron against the CPU BF16 reference; token 0 is the first generated token.
Both cases pass on the per-prompt two-way check (3/3 prompts), and `agg_bc`
passes as well (lowest per-token Bhattacharyya coefficient 0.9920 in
`[1-8192]` and 0.9917 in `[4-8192]`, above 0.99); the aggregate σ-ratio is
0.9813 (≤ 1.0); `pp_max_linf_1.5x` is 3/3 and `pp_max_l2_1.5x` 3/3 in
`[1-8192]`, and the same in `[4-8192]`.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris.'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` |
| `def fibonacci(n):` | `'\n    if n <= 1:\n        return n\n    else:\n        return fi'` |

The long-prompt smoke (a synthetic ledger of 162 trade records and a request
for a report, with `ignore_eos`) reached 5,607 of the 8,192 positions.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `BeeForConditionalGeneration`: SigLIP vision tower, projector, anyres layout and Qwen3 text decoder, in BF16 |
| Parallelism | TP 16 at LNC 1 (2 Q heads and 1 KV head per rank); vision tower at encoder TP 16 |
| Context length | `--max-model-len 8192`, one prefill step per prompt; logit-validated up to 5,135 positions (the 5,119-token image prompt and 16 generated tokens) |
| Vision encoder | One 384 x 384 tile per 729-row attention block; encoder buckets of 4 and 40 tiles; up to 37 tiles per image |

### Exceptions

- **One setup:** TP 16 at LNC 1 (encoder TP 16) on vLLM Neuron 0.32.0.1.3.0.
  Other TP degrees, LNC 2, Trn3 and other plugin versions are untested.
- **Context:** logits are checked up to 5,135 positions, generation up to 5,607.
  Longer contexts and `--max-model-len` above 8192 (up to 40960) are untested.
- **Images:** one size on device (1920 x 1080, 16 tiles), via `LLM.generate`
  only. Other sizes, the 4-tile bucket and more than one image are untested.
- **Not supported:** video input, precomputed image embeddings (`image_embeds`)
  and the disaggregated encoder roles.
- **Rejected by the factory:** quantization, the FP8 KV cache, speculative
  decoding, and prefix caching without segmented prefill, which is untested.
- **Not tested:** LoRA, non-greedy sampling, a dataset accuracy evaluation and
  other Bee checkpoints.
