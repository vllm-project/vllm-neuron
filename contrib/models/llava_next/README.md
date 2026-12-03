# LLaVA-NeXT (llava-v1.6-mistral-7b-hf)

This folder serves LLaVA-NeXT with vLLM on AWS Trainium through the
`vllm-neuron` plugin: `llava-hf/llava-v1.6-mistral-7b-hf`, a vision-language
model, in BF16. The model is a CLIP ViT-L/14-336 vision tower (23 of its 24
layers are used), a two-layer GELU projector, and a Mistral-7B text decoder
(32 layers, 32 Q heads, 8 KV heads, head_dim 128, RoPE theta 1e6, full causal
attention). An image becomes one base crop and a grid of 336 x 336 crops
(anyres); the anyres merge removes the padding rows or columns of the grid and
ends each row with an `image_newline` token. A request takes one image and
text, or text only, and gives text out. `src/README.md` describes the
architecture, the image path and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/llava_next
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `LlavaNextForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `LlavaNextForConditionalGeneration`. This
registration replaces it while the package is installed. The factory keeps
vLLM's multimodal processor of that class (the anyres preprocessing and the
expansion of the `<image>` placeholder) and declares vLLM's multimodal
interface, so the front end accepts images as before. The differences from
vLLM's class:

- An image must come as pixel data. Precomputed image embeddings
  (`image_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` (below): the vision tower runs
  as its own compiled graph, one crop in one attention block, and writes the
  image tokens into an on-device encoder cache.
- A prompt prefills in one step. The factory refuses chunked prefill,
  segmented prefill and prefix caching, because the prefill attention sees
  only the tokens of its own step.
- A list of vision feature layers and the disaggregated encoder roles
  (`mm_encoder_only`, `mm_language_model_only`) are not supported.

The configuration of the tests and of the commands below is tensor
parallelism 16 at LNC 1 on one `trn2.48xlarge`: 16 logical NeuronCores (16
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. The text decoder's 32 Q heads and 8 KV heads give each rank 2 Q heads
and 1 KV head (each KV head is on 2 ranks). The vision tower runs at encoder
TP 1 and encoder DP 16: each rank holds the whole tower and encodes one crop
of each encoder call. The BF16 weights take about 1 GB of text weights and the
0.6 GB vision tower on each rank, in the 12 GiB of HBM of a rank. The model
length is 4096 tokens (the checkpoint's `max_position_embeddings` is 32768),
and each prompt prefills in one step. The integration test reaches a context
of 2,374 tokens (a 2,358-token image prompt and 16 generated tokens). Longer
contexts are untested.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=10800 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve llava-hf/llava-v1.6-mistral-7b-hf \
    --host 127.0.0.1 --port 8000 \
    --revision 2424fdd47412fccc66d91719126b420e9fbd7065 \
    --dtype bfloat16 --tensor-parallel-size 16 \
    --max-model-len 4096 --max-num-seqs 4 --max-num-batched-tokens 4096 \
    --no-enable-prefix-caching --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [4096], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"num_encoder_input_buckets": [10240], "encoder_attention_block_size": 640, "tp_size": 1, "dp_size": 16}}'
```

The model-specific arguments:

- `encoder_neuron_config` compiles the vision tower for one call of 16 crops:
  a crop has 577 tokens (the class token and 24 x 24 patches), padded to one
  640-row attention block, and the 10240-token bucket gives 16 blocks, one on
  each of the 16 encoder DP ranks. An image needs at most 5 crops (the base
  crop and a 2 x 2 grid). The factory rejects an engine without
  `encoder_neuron_config`, an attention block other than 640, and a largest
  bucket that holds fewer than 5 crops.
- `--limit-mm-per-prompt '{"image": 1}'` is the tested setting: one image per
  prompt. One image gives at most 2,928 image tokens.
- `--max-num-batched-tokens 4096` equals `--max-model-len`, so each prompt
  prefills in one step and segmented prefill stays off. The factory rejects a
  `--max-num-batched-tokens` smaller than `--max-model-len`, segmented
  prefill and prefix caching.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `"on_device_sampling_config": {"all_greedy": true}` makes on-device
  sampling greedy, the tested setting. Non-greedy sampling is untested.
- `--no-async-scheduling` and `--dtype bfloat16` are the settings of the
  integration test. The checkpoint stores float16; the model loads it and
  runs in BF16.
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
        "model": "llava-hf/llava-v1.6-mistral-7b-hf",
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
        "model": "llava-hf/llava-v1.6-mistral-7b-hf",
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
    model="llava-hf/llava-v1.6-mistral-7b-hf",
    revision="2424fdd47412fccc66d91719126b420e9fbd7065",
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
        "encoder_neuron_config": {
            "num_encoder_input_buckets": [10240],
            "encoder_attention_block_size": 640,
            "tp_size": 1,
            "dp_size": 16,
        },
    },
)

# The prompt that the checkpoint's chat template gives for one image. vLLM
# expands the one <image> token to the image's tokens.
prompt = "[INST] <image>\nDescribe the picture in one sentence. [/INST]"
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)        | 2.33 and earlier |
| ---------------------- | -------------------------------------- | ---------------- |
| Trn3                   | Not tested                             | Not tested       |
| Trn2                   | Device results pending (TP 16, LNC 1)  | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf/tree/2424fdd47412fccc66d91719126b420e9fbd7065>
  — the checkpoint that the tests use, at revision
  `2424fdd47412fccc66d91719126b420e9fbd7065`, which the tests pin. The model
  card's license is `apache-2.0`.

Other LLaVA-NeXT checkpoints (for example the Vicuna, 34B or Llama-3 based
ones) are untested. The config and the factory reject a text activation
other than SiLU, a sliding window, a RoPE type other than `default`, a vision
activation other than `quick_gelu`, a projector activation other than GELU, a
list of vision feature layers, a `vision_feature_select_strategy` other than
`default`, a checkpoint without the `image_newline` parameter, a quantization
other than BF16 or a quantized checkpoint, a missing `encoder_neuron_config`,
an attention block other than one crop, encoder buckets that cannot hold the
crops of one image, the disaggregated encoder roles, the component
data-parallel options, a KV cache dtype other than BF16, speculative decoding,
and a prefill that would not run in one step.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `LLAVA_NEXT_CHECKPOINT_PATH` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 16
and LNC 1 and validates its logits against the HF
`LlavaNextForConditionalGeneration` reference (FP32, and BF16 teacher-forced),
with three prompts at a 4096-token model length, batch 1 and batch 4: the two
text prompts `"The color of the sky is"` (7 tokens) and
`"A short summary of the history of the printing press:"` (12 tokens), and an
image prompt, the chat turn "Describe the picture in one sentence." with a
640 x 480 picture drawn in the test (5 crops, 2,340 image tokens, 2,358 prompt
tokens). Each prompt generates 16 greedy tokens. The test asserts
`result.passed` of `multi_prompt_logit_validation`, and it checks that vLLM
expands the image placeholder to the HF processor's token ids. It needs 16
NeuronCores of one `trn2.48xlarge`. The test registers the architecture in its
own process and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or
`fork`.

vLLM forks the engine core from the test process, and a forked process hangs
in its first multi-threaded torch op once its parent has run one (torch's CPU
threads use GNU OpenMP, which does not survive a fork). The engine core runs
such an op when it builds its scheduler: it processes a dummy image of the
largest size to size its encoder budget. So the test process runs torch on one
thread with `OMP_NUM_THREADS=1`, and the HF reference runs in a forked child
with the default thread count. Run the integration test in its own pytest
process:

```bash
pytest contrib/models/llava_next/test/integration/test_model.py \
    -v -s --timeout=14400
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory (a multimodal text generation model
  with vLLM's LLaVA-NeXT processor and its `<image>` placeholder), and the
  pinned revision in the tests and this README.
- `test_config.py`: the config of the pinned checkpoint from each config form,
  the rejected configurations, the factory and engine checks, and the weight
  mappings against the tensor names of the pinned checkpoint.
- `test_anyres.py`: for 14 image sizes, the crop grid and crop count against
  transformers, the image token count against the HF processor, and the token
  order against the transformers `pack_image_features` merge; the encoder
  cache write indices; the bucket and call helpers.
- `test_tiny_model_cpu.py`: a tiny random checkpoint (2 text layers, 3 CLIP
  layers) on 2 CPU ranks (TP 2, encoder DP 2) at LNC 1, which the test sets
  for its ranks, so a host that exports `NEURON_LOGICAL_NC_CONFIG=2` runs the
  same setup. The shards of the production `load_weights` put back together
  give the checkpoint; `embed_multimodal` writes image tokens that match the
  HF vision tower, projector and anyres merge; an image prefill with padding
  slots and one decode step give the HF logits. The comparisons are three-way
  (FP32 HF, BF16 HF, the model).
- `test_tiny_e2e_cpu.py`: an image request with the tiny checkpoint through
  vLLM in CPU mode at TP 1, from the front end's processor to the on-device
  encoder cache and the decode steps, against HF in FP32 and BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/llava_next/test/unit -v --timeout=3600
```

On vLLM Neuron 0.32.0.1.3.0 on a host CPU: 69 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision tower, the image merge and the decoder on the CPU paths of the kernels.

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
| Architecture class | `LlavaNextForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | CLIP vision tower, GELU projector, anyres merge and Mistral text decoder, BF16 (the checkpoint stores float16) |
| Parallelism | TP 16 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 1 KV head per rank); vision tower at encoder TP 1 and encoder DP 16 |
| Context length | `--max-model-len 4096`; the integration test prompts have 7, 12 and 2,358 tokens, plus 16 generated tokens; contexts above 2,374 tokens are untested |
| Prefill | One step per prompt (segmented prefill off) |
| Vision encoder | One 336 x 336 crop per 640-row attention block; 16 crops per encoder call; up to 5 crops and 2,928 image tokens per image |
| Registration | `pip install -e contrib/models/llava_next` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 4096`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- Only TP 16 at LNC 1 on one `trn2.48xlarge`, with encoder TP 1 and encoder
  DP 16, is the tested setup. Other TP degrees, other encoder TP or DP
  degrees and LNC 2 are untested. TP 2 and TP 1 run only in the CPU unit
  tests.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Contexts above 2,374 tokens are untested: the longest test prompt is the
  2,358-token image prompt, with 16 generated tokens. A `--max-model-len`
  above 4096, up to the checkpoint's 32768, is untested.
- Encoder buckets other than 10240 tokens are untested. The integration test
  runs one image size (640 x 480, 5 crops); the CPU tests run 600 x 320
  (3 crops) with the tiny checkpoint.
- More than one image in one prompt is untested. Precomputed image embeddings
  and the disaggregated encoder roles are not supported.
- The image request through `/v1/chat/completions` and the offline
  `LLM(...)` example in Usage were not run as written. The integration test
  builds its engine with the same TP, LNC, lengths, buckets and encoder
  config, plus the logit-validation arguments and its own registration, and
  sends the image through `LLM.generate`.
- Rejected by the factory: quantization, the FP8 KV cache, prefix caching,
  chunked or segmented prefill, and speculative decoding.
- Not tested: LoRA, non-greedy on-device sampling, and a dataset accuracy
  evaluation.
- Other LLaVA-NeXT checkpoints are untested.
