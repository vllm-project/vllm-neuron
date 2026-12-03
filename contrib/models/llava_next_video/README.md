# LLaVA-NeXT-Video (LLaVA-NeXT-Video-7B-hf)

This folder serves LLaVA-NeXT-Video with vLLM on AWS Trainium through the
`vllm-neuron` plugin: `llava-hf/LLaVA-NeXT-Video-7B-hf`, in BF16. The model
is a CLIP ViT-L/14-336 vision tower, a 2 x 2 average pool (144 video tokens
per 336 x 336 frame), a two-layer projector, and a Llama (vicuna-7b) text
decoder (32 layers, 32 Q heads and 32 KV heads of dimension 128, linear RoPE
scaling with factor 2.5). A request takes one video and text, or text only,
and gives text out. `src/README.md` describes the architecture, the video path
and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/llava_next_video
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `LlavaNextVideoForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `LlavaNextVideoForConditionalGeneration`. This
registration replaces it while the package is installed. The factory keeps
vLLM's multimodal processor of that class (the checkpoint's video processor
and the expansion of the `<video>` token to 144 tokens per frame) and declares
vLLM's multimodal interface, so the front end accepts videos as before. Like
vLLM's class, the model takes videos only, one per prompt. The differences
from vLLM's class:

- The engine needs an `encoder_neuron_config` (below): the vision encoder
  runs as its own compiled graph on a bucket of frames and writes the video
  tokens into an on-device encoder cache.
- A prompt prefills in one step: chunked and segmented prefill are rejected.
- The disaggregated encoder roles (`mm_encoder_only`, `mm_language_model_only`),
  encoder data parallelism, the FP8 KV cache, quantization and speculative
  decoding are rejected.

The configuration of the tests and of the commands below is tensor
parallelism 16 at LNC 1 on one `trn2.48xlarge`: 16 logical NeuronCores (16
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. The text decoder's 32 Q heads and 32 KV heads give each rank 2 Q heads
and 2 KV heads; the vision tower's 16 heads give each rank 1 head at encoder
TP 16, which makes 16 the largest TP degree. The BF16 weights (14.1 GB) take
about 0.9 GB of the 12 GiB of HBM of each rank. The model length is 2048
tokens (the checkpoint's `max_position_embeddings` is 4096), and each prompt
prefills in one step. The longest prompt of the integration test is the video
prompt of 595 tokens (576 video tokens), with 16 generated tokens.
Longer contexts are untested.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve llava-hf/LLaVA-NeXT-Video-7B-hf \
    --host 127.0.0.1 --port 8000 \
    --revision f417d9edeb69a9eaa88283780332d00ce3c66593 \
    --dtype bfloat16 --tensor-parallel-size 16 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --limit-mm-per-prompt '{"video": 1}' \
    --media-io-kwargs '{"video": {"num_frames": 4}}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"num_encoder_input_buckets": [2304], "encoder_attention_block_size": 576, "tp_size": 16}}'
```

The model-specific arguments:

- `encoder_neuron_config` compiles the vision encoder for one bucket of 2304
  patches, which is 4 frames of 576 patches. Each frame takes one attention
  block (`encoder_attention_block_size` 576, the patch count of one frame),
  and the encoder TP degree is the text TP degree (`tp_size` 16). The factory
  rejects an engine without `num_encoder_input_buckets`, another block size,
  a bucket that is not a multiple of 576, and an encoder TP degree that is
  not the text TP degree. A video with more than 4 frames runs in more than
  one encoder call.
- `--limit-mm-per-prompt '{"video": 1}'`: vLLM's processor of this model
  takes one video per prompt.
- `--media-io-kwargs '{"video": {"num_frames": 4}}'` makes vLLM sample 4
  frames from a video that a request sends as a URL (vLLM's default is 32
  frames). The integration test gives its 4 frames directly.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len`, because a later chunk would not see the
  earlier ones.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `"on_device_sampling_config": {"all_greedy": true}` makes on-device
  sampling greedy, the tested setting. Non-greedy sampling is untested.
- `--no-async-scheduling` and `--dtype bfloat16` are the settings of the
  integration test.
- `--revision` pins the config, the tokenizer and the processor files. To
  serve the weights of the pinned revision for certain, download that revision
  and pass its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "llava-hf/LLaVA-NeXT-Video-7B-hf",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

A video request goes through `/v1/chat/completions` with a `video_url`. The
chat template of the checkpoint puts the `<video>` token in the prompt:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "llava-hf/LLaVA-NeXT-Video-7B-hf",
        "messages": [{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"}},
            {"type": "text", "text": "Describe what happens in the video."}
        ]}],
        "max_tokens": 128,
        "temperature": 0
    }'
```

### Offline inference with the Python API

`LLM(...)` starts its engine core as a fork of the calling process. On a host
CPU in CPU mode, that fork hung in OpenMP (libgomp) when it ran the video
processor on its startup dummy video with more than one thread. The tests set
`OMP_NUM_THREADS=1` before they build the engine, and so does this example.
`vllm serve` starts its engine core as a new process.

```python
import os

import numpy as np
from vllm import LLM, SamplingParams

os.environ["OMP_NUM_THREADS"] = "1"
llm = LLM(
    model="llava-hf/LLaVA-NeXT-Video-7B-hf",
    revision="f417d9edeb69a9eaa88283780332d00ce3c66593",
    dtype="bfloat16",
    tensor_parallel_size=16,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"video": 1},
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
        "encoder_neuron_config": {
            "num_encoder_input_buckets": [2304],
            "encoder_attention_block_size": 576,
            "tp_size": 16,
        },
    },
)

# Four RGB frames, [frames, height, width, 3] uint8. vLLM expands <video> to
# 4 x 144 video tokens.
video = np.zeros((4, 336, 336, 3), dtype=np.uint8)
prompt = "USER: <video>\nDescribe what happens in the video. ASSISTANT:"
sampling_params = SamplingParams(temperature=0.0, max_tokens=128)
outputs = llm.generate(
    {"prompt": prompt, "multi_modal_data": {"video": video}}, sampling_params
)
print(outputs[0].outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)        | 2.33 and earlier |
| ---------------------- | -------------------------------------- | ---------------- |
| Trn3                   | Not tested                             | Not tested       |
| Trn2                   | Device results pending (TP 16, LNC 1)  | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/llava-hf/LLaVA-NeXT-Video-7B-hf/tree/f417d9edeb69a9eaa88283780332d00ce3c66593>
  — the checkpoint that the tests use, at revision
  `f417d9edeb69a9eaa88283780332d00ce3c66593`, which the tests pin. The
  checkpoint is not under Apache-2.0: its model card names the `llama2`
  license (the Llama 2 Community License of its vicuna-7b text decoder). Read
  its terms before you use the weights.

Other checkpoints with the `LlavaNextVideoForConditionalGeneration`
architecture are untested. The code reads the key layout of the pinned
checkpoint (`language_model.model.*`, `vision_tower.vision_model.*`); a
checkpoint that `transformers` 5 saved (`model.language_model.*`) does not
load. The config and the factory reject a text activation other than SiLU, an
attention or MLP bias, a RoPE type other than default or linear, tied
embeddings, a vision feature select strategy other than `default`, a list of
vision feature layers, a spatial pool other than `average`, an activation
pair other than (`quick_gelu`, `gelu`), a checkpoint dtype or quantization
other than BF16, a TP degree that does not divide the heads, the intermediate
size or the vocabulary, an engine without `num_encoder_input_buckets`,
`encoder_graph_shapes`, an encoder block size other than 576 patches, encoder
data parallelism, the disaggregated encoder roles, a chunked or segmented
prefill, an FP8 KV cache and speculative decoding.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `LLAVA_NEXT_VIDEO_CHECKPOINT_DIR` (a
local snapshot of the pinned revision) when it is set, and from the
HuggingFace Hub otherwise. The unit tests read only the config, processor and
tokenizer files.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at
TP 16 and LNC 1 and validates its logits against the `transformers`
`LlavaNextVideoForConditionalGeneration` of the checkpoint on the host CPU,
with three prompts at a 2048-token model length, batch 1 and batch 4: the text
prompts `"The color of the sky is"` and
`"A short summary of the history of the printing press:"`, and a video request
with four 336 x 336 frames drawn in the test (576 video tokens, 595
prompt tokens). Each prompt generates 16 greedy tokens. The test asserts
`result.passed` of `multi_prompt_logit_validation`, and it checks that vLLM
expands the video token to the HF processor's token ids. It needs 16
NeuronCores of one `trn2.48xlarge`. The test registers the architecture in its
own process and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or
`fork`:

```bash
pytest contrib/models/llava_next_video/test/integration/test_model.py \
    -v -s --timeout=10800
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory (a multimodal text generation model
  with vLLM's LLaVA-NeXT-Video processor), the runner methods of the model,
  and the pinned revision in the tests and both READMEs.
- `test_config.py`: the config of the pinned checkpoint from each config form,
  the `rope_parameters` form of `transformers` 5, the factory checks of the
  tested setup and of each rejected configuration, the TP degrees that split
  the heads, the engine checks (chunked or segmented prefill, FP8 KV cache,
  speculative decoding), the linear RoPE tables against `transformers`, and
  the bucket choice and cache rows of an encoder call.
- `test_tiny_model_cpu.py`: a tiny random checkpoint (2 text layers with 2 Q
  and 2 KV heads per rank, linear RoPE 2.5, the 32064-id vocabulary; 3 CLIP
  layers with 112 x 112 frames of 64 patches) on 2 CPU ranks (TP 2, encoder
  TP 2). The shards of the production `load_weights` put back together give
  the checkpoint; `embed_multimodal` writes video tokens that match the
  `transformers` video features for encoder cache blocks of 64, 16 and 24 rows,
  including a video that runs in two encoder calls; a prefill with the merged
  video tokens and padding slots, and a text prefill, then three decode steps,
  give the `transformers` logits, and the padding writes do not reach a live
  KV block; bad video inputs raise before any cache block is allocated; the
  pixels and the write indices go to the model device with no dtype change in
  the copy (the Neuron device rejects a copy that also casts).
- `test_engine_cpu.py`: the tiny checkpoint with the tokenizer and processor
  files of the pinned checkpoint, served through `LLM(...)` in CPU mode at
  TP 2 with a text prompt and a 4-frame video prompt in one batch. The video
  token expansion matches the HF processor, and the logits of the generated
  tokens match `transformers`.
  The comparisons are three-way (FP32 reference, BF16 reference, the model).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/llava_next_video/test/unit -v --timeout=3600
```

On vLLM Neuron 0.32.0.1.3.0 on a host CPU: 30 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision encoder, the video merge and the decoder on the CPU paths of the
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
| Architecture class | `LlavaNextVideoForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | CLIP vision tower, 2 x 2 average pool and projector, and a Llama text decoder with linear RoPE scaling, BF16 |
| Parallelism | TP 16 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 2 KV heads per rank); vision encoder TP 16 (1 CLIP head per rank) |
| Context length | `--max-model-len 2048`; the integration test prompts are a 595-token video prompt and two short text prompts, plus 16 generated tokens; longer contexts are untested |
| Prefill | One step per prompt (segmented prefill off) |
| Vision encoder | One bucket of 4 frames (2304 patches) per encoder call; one frame per 576-patch attention block |
| Registration | `pip install -e contrib/models/llava_next_video` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"video": 1}'`, `--media-io-kwargs '{"video": {"num_frames": 4}}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- Only TP 16 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees, other encoder TP degrees, encoder data parallelism and LNC 2 are
  untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Contexts above the longest test prompt (595 tokens plus 16
  generated tokens) are untested, and so is a `--max-model-len` above 2048,
  up to the checkpoint's 4096.
- Videos with other frame counts, other frame sizes, and encoder buckets other
  than 4 frames are untested on a device. A video with more frames than the
  largest bucket runs in more than one encoder call; only the CPU unit tests
  run that path.
- A video request through `/v1/chat/completions`, the `--media-io-kwargs`
  frame sampling of a video URL, and the offline `LLM(...)` example in Usage
  were not run as written. The integration test builds its engine with the
  same TP, LNC, lengths, buckets and encoder config, plus the logit-validation
  arguments and its own registration, and sends the frames through
  `LLM.generate`.
- Image inputs are not supported (vLLM's processor of this model takes videos
  only). The disaggregated encoder roles are not supported.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill, LoRA, speculative decoding, non-greedy on-device
  sampling, and a dataset accuracy evaluation.
- Other `LlavaNextVideoForConditionalGeneration` checkpoints are untested.
