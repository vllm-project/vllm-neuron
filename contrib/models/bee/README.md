# Bee (Bee-8B-RL)

This folder serves Bee with vLLM on AWS Trainium through the `vllm-neuron`
plugin: `Open-Bee/Bee-8B-RL`, a LLaVA-OneVision style vision-language model,
in BF16. The model is a SigLIP vision tower (26 layers, hidden size 1152,
384 x 384 tiles of 14 x 14 patches), a two-layer projector with a LayerNorm in
front, and a Qwen3-8B text decoder (36 layers, 32 Q heads, 8 KV heads,
head_dim 128, per-head QK RMSNorm, RoPE theta 1e6, full causal attention, a
152,000-entry vocabulary with an untied LM head). An image becomes one base
tile and a grid of 384 x 384 tiles (anyres). The image layout removes the
padding rows or columns of the grid, downscales a grid that is larger than
about 6 tiles (`anyres_max_6`), and ends each row with an `image_newline`
token. A request takes one image and text, or text only, and gives text out.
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
pip install -e contrib/models/bee
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `BeeForConditionalGeneration`, the architecture in the checkpoint's
`config.json`, in every vLLM process: the front end, the engine core and each
Neuron worker. `vllm serve` and `LLM(...)` then find the architecture with no
other setup.

vLLM has its own class for `BeeForConditionalGeneration`. This registration
replaces it while the package is installed. The factory keeps vLLM's
multimodal processor of that class (`LlavaNextMultiModalProcessor` with
`BeeProcessingInfo`: the checkpoint's anyres preprocessing and the expansion
of the `<image>` placeholder) and declares vLLM's multimodal interface, so the
front end accepts images as before. The differences from vLLM's class:

- An image must come as pixel data. Precomputed image embeddings
  (`image_embeds`) raise an error.
- Video input is not supported.
- The engine needs an `encoder_neuron_config` (below): the vision tower runs
  as its own compiled graph, one tile in one attention block, and writes the
  image tokens into an on-device encoder cache.
- With `--max-num-batched-tokens` equal to `--max-model-len` (the tested
  setting), each prompt prefills in one step and segmented prefill stays off.
  The factory then refuses prefix caching, because the prefill attention sees
  only the tokens of its own step. A smaller `--max-num-batched-tokens` turns
  on the plugin's segmented prefill, which is untested.
- The disaggregated encoder roles (`mm_encoder_only`,
  `mm_language_model_only`) are not supported.

The checkpoint's config class, processor and HF model are remote code in the
checkpoint (`configuration_bee.py`, `processing_bee.py`,
`image_processing_bee.py`, `modeling_bee.py`), so the commands below pass
`--trust-remote-code` (`trust_remote_code=True`).

The configuration of the tests and of the commands below is tensor
parallelism 16 at LNC 1 on one `trn2.48xlarge`: 16 logical NeuronCores (16
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. The text decoder's 32 Q heads and 8 KV heads give each rank 2 Q heads
and 1 KV head (each KV head is on 2 ranks). The vision tower runs at encoder
TP 16: each rank holds 1 of the 16 vision heads and 1/16 of the vision MLP and
of the projector, and runs every tile. The BF16 weights take about 1.1 GB on
each rank, in the 12 GiB of HBM of a rank. The model length is 8192 tokens
(the checkpoint's `max_position_embeddings` is 40960), and each prompt
prefills in one step. The integration test reaches a context of 5,135 tokens
(a 5,119-token image prompt and 16 generated tokens). Longer contexts are
untested.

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

- `encoder_neuron_config` compiles the vision tower for two calls: 4 tiles
  (2916 rows) and 40 tiles (29160 rows). A tile has 729 patches (27 x 27), one
  729-row attention block. An image needs at most 37 tiles (the base tile and
  a 6 x 6 grid for the 2304 x 2304 pinpoint). An encoder call runs the
  smallest bucket that holds its tiles. `tp_size` 16 shards the tower over the
  16 ranks. The factory rejects an engine without `encoder_neuron_config`, an
  attention block other than 729, a bucket that is not a multiple of 729, a
  largest bucket that holds fewer than 37 tiles, and an encoder DP degree
  above 1.
- `--trust-remote-code` loads the checkpoint's config class and processor.
- `--limit-mm-per-prompt '{"image": 1}'` is the tested setting: one image per
  prompt. One image gives up to about 6,000 image tokens, so the model length
  is 8192.
- `--max-num-batched-tokens 8192` equals `--max-model-len`, so each prompt
  prefills in one step and segmented prefill stays off.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `"on_device_sampling_config": {"all_greedy": true}` makes on-device
  sampling greedy, the tested setting. Non-greedy sampling is untested.
- `--no-async-scheduling` and `--dtype bfloat16` are the settings of the
  integration test. The checkpoint stores BF16.
- `--revision` pins the config, the tokenizer, the processor and the remote
  code. The vLLM Neuron weight loader reads the safetensors files of a Hub id
  from the Hub's default branch (it downloads them without a revision). To
  serve the weights of the pinned revision, download that revision and pass
  its local directory as the model.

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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)        | 2.33 and earlier |
| ---------------------- | -------------------------------------- | ---------------- |
| Trn3                   | Not tested                             | Not tested       |
| Trn2                   | Device results pending (TP 16, LNC 1)  | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/Open-Bee/Bee-8B-RL/tree/ef2808afd00cbd4194e0a5b7e6e8c6253dab37e8>
  — the checkpoint that the tests use, at revision
  `ef2808afd00cbd4194e0a5b7e6e8c6253dab37e8`, which the tests pin. The model
  card's license is `apache-2.0`.

Other Bee checkpoints are untested. The config and the factory reject a text
activation other than SiLU, attention bias in the text decoder, a sliding
window, a RoPE type other than `default`, a vision activation other than
`gelu_pytorch_tanh`, a projector activation other than GELU, a projector
without bias, a `vision_feature_layer` other than -1, a
`vision_feature_select_strategy` other than `full`, a `vision_aspect_ratio`
other than `anyres_max_<N>`, a checkpoint without the `image_newline`
parameter or without `image_grid_pinpoints`, a quantization other than BF16 or
a quantized checkpoint, a TP degree that does not split the text heads, a
missing `encoder_neuron_config`, an attention block other than one tile,
encoder buckets that cannot hold the tiles of one image, an encoder DP degree
above 1, the disaggregated encoder roles, the component data-parallel options,
a KV cache dtype other than BF16, speculative decoding, decode context
parallelism, and a prefill that would not attend to the cached context.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `BEE_CHECKPOINT_PATH` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 16
and LNC 1 and validates its logits against the checkpoint's own HF
`BeeForConditionalGeneration` (remote code; FP32, and BF16 teacher-forced),
with three prompts at an 8192-token model length, batch 1 and batch 4: the two
text prompts `"The color of the sky is"` (6 tokens) and
`"A short summary of the history of the printing press:"` (11 tokens), and an
image prompt, the chat turn "Describe the picture in one sentence." with a
1920 x 1080 picture drawn in the test (16 tiles; the unpad and the
`anyres_max_6` downscale apply; 5,090 image tokens, 5,119 prompt tokens). Each
prompt generates 16 greedy tokens. The test asserts `result.passed` of
`multi_prompt_logit_validation`, and it checks that vLLM expands the image
placeholder to the HF processor's token ids. It needs 16 NeuronCores of one
`trn2.48xlarge`. The test registers the architecture in its own process and
fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.

vLLM forks the engine core from the test process, and a forked process hangs
in its first multi-threaded torch op once its parent has run one (torch's CPU
threads use GNU OpenMP, which does not survive a fork). The engine core runs
such an op when it builds its scheduler: it processes a dummy image of the
largest size to size its encoder budget. So the test process runs torch on one
thread with `OMP_NUM_THREADS=1`, and the HF reference runs in a forked child
with the default thread count. Run the integration test in its own pytest
process:

```bash
pytest contrib/models/bee/test/integration/test_model.py \
    -v -s --timeout=14400
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device and no remote code of the
checkpoint:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory (a multimodal text generation model
  with vLLM's Bee processor and its `<image>` placeholder), and the pinned
  revision in the tests and this README.
- `test_config.py`: the config of the pinned checkpoint as a dict and as
  transformers config objects, the rejected configurations, the TP, prefill
  and engine checks, and the weight mappings against the tensor names of the
  pinned checkpoint.
- `test_anyres.py`: for 7 image sizes (no unpad, unpad of rows or columns,
  and the downscale), the 4-tap gather of the image layout against the
  `pack_image_features` code of the checkpoint written out in torch, and the
  image token count against vLLM's `BeeProcessingInfo`; the 37-tile maximum.
- `test_tiny_model_cpu.py`: a tiny random checkpoint (2 Qwen3 layers, 2
  SigLIP layers) on 2 CPU ranks (TP 2, encoder TP 2) at LNC 1, which the test
  sets for its ranks, so a host that exports `NEURON_LOGICAL_NC_CONFIG=2` runs
  the same setup. The shards of the production `load_weights` put back
  together give the checkpoint; `embed_multimodal` writes the 5,090 image
  rows of a 1920 x 1080 image that match a reference built from the
  transformers `Qwen3ForCausalLM` and `SiglipVisionModel` with the projector
  and the anyres pack of the checkpoint; an image prefill with padding slots
  and one decode step give the reference logits. The comparisons are
  three-way (FP32 reference, BF16 reference, the model).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/bee/test/unit -v --timeout=3600
```

On vLLM Neuron 0.32.0.1.3.0 on a host CPU: 58 passed, 0 failed, 0 skipped,
with `NEURON_LOGICAL_NC_CONFIG` unset, 1 and 2.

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
| Architecture class | `BeeForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | SigLIP vision tower, projector, anyres layout and Qwen3 text decoder, BF16 |
| Parallelism | TP 16 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 1 KV head per rank); vision tower at encoder TP 16 |
| Context length | `--max-model-len 8192`; the integration test prompts have 6, 11 and 5,119 tokens, plus 16 generated tokens; contexts above 5,135 tokens are untested |
| Prefill | One step per prompt (segmented prefill off) |
| Vision encoder | One 384 x 384 tile per 729-row attention block; encoder buckets of 4 and 40 tiles; up to 37 tiles per image |
| Registration | `pip install -e contrib/models/bee` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--trust-remote-code`, `--max-num-batched-tokens 8192`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- Only TP 16 at LNC 1 on one `trn2.48xlarge`, with encoder TP 16, is the
  tested setup. Other TP degrees, other encoder TP degrees and LNC 2 are
  untested. TP 2 runs only in the CPU unit tests.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Contexts above 5,135 tokens are untested: the longest test prompt is the
  5,119-token image prompt, with 16 generated tokens. A `--max-model-len`
  above 8192, up to the checkpoint's 40960, is untested.
- The integration test runs one image size (1920 x 1080, 16 tiles, in the
  40-tile bucket). The 4-tile encoder bucket and other image sizes on the
  device are untested; the CPU tests check the image layout of 7 sizes.
- More than one image in one prompt is untested. Video input, precomputed
  image embeddings and the disaggregated encoder roles are not supported.
- The image request through `/v1/chat/completions` and the offline
  `LLM(...)` example in Usage were not run as written. The integration test
  builds its engine with the same TP, LNC, lengths, buckets and encoder
  config, plus the logit-validation arguments and its own registration, and
  sends the image through `LLM.generate`.
- Chunked prefill with segmented prefill (a `--max-num-batched-tokens` below
  `--max-model-len`, or `kv_segment_size_buckets`) is untested. With
  segmented prefill off, the factory refuses prefix caching.
- Rejected by the factory: quantization, the FP8 KV cache and speculative
  decoding.
- Not tested: LoRA, non-greedy on-device sampling, and a dataset accuracy
  evaluation.
- Other Bee checkpoints are untested.
