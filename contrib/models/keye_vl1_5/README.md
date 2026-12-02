# Keye-VL-1.5 (Keye-VL-1_5-8B)

This folder serves Keye-VL-1.5 with vLLM on AWS Trainium through the
`vllm-neuron` plugin: `Kwai-Keye/Keye-VL-1_5-8B`, an image and text model, in
BF16. The model is a SigLIP vision encoder (27 layers, hidden size 1152, 16
heads, head_dim 72), the `mlp_AR` projector (a 2 x 2 merge, LayerNorm, Linear,
GELU, Linear), and a Qwen3 text decoder (36 layers, hidden size 4096, 32 Q
heads, 8 KV heads, head_dim 128, a QK RMSNorm, a 151936-id vocabulary with an
untied LM head) with a 3D M-RoPE. A request takes text, or text with an
image, and gives text out. `src/README.md` describes the architecture, the
image path and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/keye_vl1_5
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `KeyeVL1_5ForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup. `pip uninstall vllm-neuron-contrib-keye-vl1-5`
removes the registration.

vLLM has its own class for `KeyeVL1_5ForConditionalGeneration`. This
registration replaces it while the package is installed. The factory keeps
vLLM's multimodal processor of that class (it runs the checkpoint's image
processor and expands each `<|image_pad|>` placeholder to the image tokens)
and declares vLLM's multimodal interface, so the front end accepts images as
before. The differences from vLLM's class:

- The model takes images only. A video input raises an error, and the factory
  refuses an engine that accepts video: set `--limit-mm-per-prompt` with
  `"video": 0`. An image must come as pixel data; precomputed image
  embeddings (`image_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` (below): the vision encoder runs
  as its own compiled graph, with each image in one attention block, and
  writes the image tokens into an on-device encoder cache. An image with more
  patches than the attention block (1024 patches of 14 x 14 pixels in the
  tested setup, for example a 448 x 448 image) makes the encoder step raise an
  error. The plugin's request check of image sizes finds a model through the
  plugin's own model registry, which does not hold contrib models, so it does
  not stop such a request before it is scheduled.
- BF16 only: the factory refuses a quantization setting, a quantized
  checkpoint and a KV cache dtype other than BF16. The disaggregated encoder
  roles (`mm_encoder_only`, `mm_language_model_only`), LoRA and pipeline
  parallelism are not supported.

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 1 on one `trn2.48xlarge`. At LNC 1 the instance has 128
logical NeuronCores, and TP 8 uses 8 of them (8 physical NeuronCores). The
text decoder's 32 Q heads and 8 KV heads give each rank 4 Q heads and 1 KV
head; the vision encoder runs at encoder TP 8 on the same ranks (2 heads per
rank). LNC 1 is the default of vLLM Neuron 0.32.0.1.3.0, with 12 GiB of HBM
per rank; the BF16 weights are 17.4 GB, about 2.2 GB per rank at TP 8. The
commands set the degree with the top-level `"logical_nc_config": 1` key of
`--additional-config`, because a Kubernetes device plugin can set
`NEURON_LOGICAL_NC_CONFIG=2`.

### Serve with the OpenAI-compatible server

The first start compiles the 36-layer text graphs and the 27-layer encoder
graph, which takes longer than the default timeouts of vLLM and of the Neuron
compiler. The integration test raises them to these values unless they are
set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve Kwai-Keye/Keye-VL-1_5-8B \
    --revision b4d413e4f42a3999af1f5ba0e281c7d51d6b93de \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1, "video": 0}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"tp_size": 8, "num_encoder_input_buckets": [1024], "encoder_attention_block_size": 1024}}'
```

The model-specific arguments:

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--trust-remote-code`: the checkpoint's config class, processor and image
  processor are remote code in the checkpoint (`auto_map` in `config.json`
  and `preprocessor_config.json`), and vLLM's processor of this architecture
  runs them. The model code of this folder does not use the checkpoint's
  remote model code.
- `encoder_neuron_config` compiles the vision encoder for one 1024-patch
  attention block at encoder TP 8. Without `"tp_size"`, the encoder runs at
  TP 1 with encoder data parallelism over the ranks, which is untested.
- `--limit-mm-per-prompt '{"image": 1, "video": 0}'`: one image per prompt,
  the tested setting, and no video, which the factory requires.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step and segmented prefill stays off. The factory refuses a
  `--max-num-batched-tokens` smaller than `--max-model-len` when segmented
  prefill is off, because a later chunk would not attend to the earlier ones.
- `"logical_nc_config": 1` sets LNC 1 (see above).
- The bucket lists compile one prefill size and one decode batch size.
- `"on_device_sampling_config": {"all_greedy": true}` makes on-device sampling
  greedy, the tested setting. Non-greedy sampling is untested.
- `--no-enable-prefix-caching` and `--no-async-scheduling` are the settings of
  the integration test.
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
        "model": "Kwai-Keye/Keye-VL-1_5-8B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

An image request sends the image through `/v1/chat/completions`, here as a
base64 data URL of a local 448 x 448 file:

```bash
IMAGE=$(base64 -w0 picture.png)
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Kwai-Keye/Keye-VL-1_5-8B",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMAGE"'"}},
            {"type": "text", "text": "Describe this picture."}
        ]}],
        "max_tokens": 256,
        "temperature": 0
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the three timeouts above in the environment for the first, compiling run):

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="Kwai-Keye/Keye-VL-1_5-8B",
    revision="b4d413e4f42a3999af1f5ba0e281c7d51d6b93de",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"image": 1, "video": 0},
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
        "encoder_neuron_config": {
            "tp_size": 8,
            "num_encoder_input_buckets": [1024],
            "encoder_attention_block_size": 1024,
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=64)
# vLLM expands the <|image_pad|> placeholder to the image's tokens.
image = Image.open("picture.png").convert("RGB").resize((448, 448))
prompt = (
    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
    "Describe this picture.<|im_end|>\n<|im_start|>assistant\n"
)
outputs = llm.generate(
    [
        "The capital of France is",
        {"prompt": prompt, "multi_modal_data": {"image": image}},
    ],
    sampling_params,
)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and
register the factory before you construct `LLM(...)`:
`ModelRegistry.register_model("KeyeVL1_5ForConditionalGeneration",
KeyeVL1_5ForConditionalGeneration)` (option 1 in
[contrib/README.md](../../README.md), "How do I register a custom model with
vLLM?"). That registration reaches vLLM's engine-core and worker processes
only through the default `fork` start method. With
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)      | 2.33 and earlier |
| ---------------------- | ------------------------------------ | ---------------- |
| Trn3                   | Not tested                           | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)                | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/Kwai-Keye/Keye-VL-1_5-8B/tree/b4d413e4f42a3999af1f5ba0e281c7d51d6b93de>
  — the checkpoint that the tests use, at revision
  `b4d413e4f42a3999af1f5ba0e281c7d51d6b93de`, which the tests pin (BF16, 4
  safetensors files, 17.4 GB). The Hub redirects the name to
  `Kling-Keye-Official/Keye-VL-1_5-8B`. The model card's license is
  `apache-2.0`.

Other `KeyeVL1_5ForConditionalGeneration` checkpoints are untested. The config
and the factory refuse a text activation other than SiLU, an attention bias, a
sliding window, a RoPE type other than the checkpoint's M-RoPE, an
`mrope_section` that does not cover the head dimension, a checkpoint dtype
other than BF16, a vision activation other than the tanh GELU, a vision tower
without the learned position table (`has_learnable_position_embedding`
false), a TP degree that does not divide the Q heads, the intermediate size or
the vocabulary, a quantization other than BF16, a quantized checkpoint, a
missing `encoder_neuron_config`, the disaggregated encoder roles, an encoder
attention block that does not divide by the 2 x 2 merge, a KV cache dtype
other than BF16, an engine that accepts video, and a chunked prefill without
segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 1 on one `trn2.48xlarge` and validates its logits against a CPU
reference, at a 2048-token model length, batch 1 and batch 4 (each prompt in
4 sequences): the two text prompts `"The color of the sky is"` and
`"A short summary of the history of the printing press:"`, and an image
prompt, the chat-template text of one user turn with a 448 x 448 picture that
the test draws in code (1024 patches, 256 image tokens) and the question
`"Describe the shapes in the picture."`. Each prompt generates 16 greedy
tokens, and each prompt prefills in one step. The reference
(`test/keye_vl1_5_reference.py`) is an independent torch transcription of the
checkpoint's vision encoder, projector and text decoder that reads the
checkpoint tensors, in FP32 and in BF16; it takes the image pixels from the
checkpoint's image processor. The test asserts `result.passed` of
`multi_prompt_logit_validation` with the template's tolerance map (top-K
bounds 0.03, 0.05, 0.08 and 0.09 with an atol of 1e-5), and it checks that
vLLM expands the image placeholder to the reference prompt ids. It reads the
checkpoint from `KEYE_VL1_5_CHECKPOINT_PATH` (a local snapshot of the pinned
revision) when it is set, and downloads the pinned revision (17.4 GB)
otherwise. It registers the architecture in its own process and fails early
unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
KEYE_VL1_5_CHECKPOINT_PATH=/path/to/Keye-VL-1_5-8B VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/keye_vl1_5/test/integration/test_model.py \
    -v -s --timeout=14400
```

The reference runs the 8B model on the host CPU in FP32 and in BF16 before
the engine starts, and each case compiles its graphs, so the timeout is long.
The `--timeout` option comes from the `pytest-timeout` plugin
(`pip install pytest-timeout`).

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device. It downloads
`config.json` and `model.safetensors.index.json` of the pinned revision
(unless `KEYE_VL1_5_CHECKPOINT_PATH` is set), but no weights:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/keye_vl1_5/test/unit -v
```

- `test_registration.py` (5 tests): the entry point, the lazy and repeatable
  `register()` that replaces vLLM's own class, vLLM's view of the factory (a
  multimodal text generation model with vLLM's Keye-VL-1.5 processor), the
  runner interfaces of the model, and the pinned revision in the tests and
  both READMEs.
- `test_config.py` (25 tests): the config of the pinned `config.json` (from a
  dict, a path and a `PretrainedConfig`) and of the transformers 5 RoPE
  layout, the setup that the factory accepts, each configuration that it
  refuses, the TP head layout, the engine checks (chunked prefill without
  segmented prefill, the KV cache dtype, video), and the padded vision MLP.
- `test_weight_mapping.py` (2 tests): the mappings against the checkpoint
  index of the pinned revision (every used checkpoint key, once), and against
  the parameters of the model built at TP 1.
- `test_vision_inputs.py` (14 tests): the window order of the patches, the
  bilinear position blend against `F.interpolate`, the vision RoPE and the
  text M-RoPE positions and sections against the reference, and the encoder
  cache slots of images in cache blocks larger than an image.
- `test_tiny_model_cpu.py` (6 tests): a tiny random checkpoint (2 text layers
  and 2 vision layers, with 1 KV head per rank and a padded vision MLP) on 2
  CPU ranks (TP 2, encoder TP 2). The shards of the production `load_weights`
  put back together give the checkpoint; `embed_multimodal` writes image
  tokens that match the reference for two images of different sizes, for
  cache blocks larger than an image (the layout that the model runner gives a
  contrib model) and for 8-row blocks; three images of one call run as two
  encoder runs; a prefill with the merged image tokens, the M-RoPE positions
  and padding slots (-1), then 3 decode steps, give the logits of the
  reference; a video, a grid with two frames and an image larger than the
  attention block raise before any cache block is allocated. The comparisons
  are three-way (FP32 reference, BF16 reference, the model).

On vLLM Neuron 0.32.0.1.3.0, in the image of the validation report below:

- On an AMD EPYC 9R14 host CPU without Neuron devices, with the command
  above: 52 passed, 0 failed, 0 skipped. The two
  `test_image_encoder_matches_reference` cases give a Bhattacharyya
  coefficient (BC) of 0.9907 and a σ-ratio of 1.202 there.
- On the host CPU of the `trn2.48xlarge` of the validation report: 50 passed,
  2 failed, 0 skipped. The two failures are those two cases, with a BC of
  0.9898, below the 0.99 bound of `assert_close_three_way`, and a σ-ratio of
  1.213 (see the validation report).

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision encoder, the image merge and the decoder on the CPU paths of the
kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code and tests in this
folder on one `trn2.48xlarge`, at TP 8 and LNC 1: the unit tests on the host
CPU of the instance, the integration test, then the serve command under Usage
with the requests described below. The one exception is the comparison of two
unit tests with a host CPU without Neuron devices, from "Unit tests (CPU
mode)" above.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 (vision encoder TP 8) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [Kwai-Keye/Keye-VL-1_5-8B](https://huggingface.co/Kwai-Keye/Keye-VL-1_5-8B/tree/b4d413e4f42a3999af1f5ba0e281c7d51d6b93de)
at revision `b4d413e4f42a3999af1f5ba0e281c7d51d6b93de`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `KEYE_VL1_5_CHECKPOINT_PATH`. The server got the Hub id with
`--revision` for the config, the tokenizer and the processor; its weight
loader reads the Hub's default branch (see Usage), which is at the same
revision.

The integration test and the server set `"logical_nc_config": 1`, and their
environment also had `NEURON_LOGICAL_NC_CONFIG=1`, the same degree. The
workers log `Neuron HBM: 2.20 GiB used, 9.80 GiB free (trn2, LNC 1)` after the
weights load, and a KV cache budget from 12.00 GiB of HBM per logical
NeuronCore, 2.03 GiB of model weights and 0.16 GiB of encoder cache. TP 8 uses
8 of the 128 logical NeuronCores of the instance at LNC 1 (8 physical
NeuronCores).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (the default `neuron_native` route), with `KEYE_VL1_5_CHECKPOINT_PATH` set | 50 passed, 2 failed, 0 skipped (10.99 s). Failed: `test_tiny_model_cpu.py::test_image_encoder_matches_reference[128]` and `[8]`, each with BC 0.9898 (< 0.99) and σ-ratio 1.213 (> 1.0) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, one prefill step per prompt, vision encoder TP 8 with one 1024-patch block; 2 text prompts and 1 image prompt (a 448 x 448 picture, 256 image tokens), 16 greedy tokens each, on-device greedy sampling | PASSED (166.08 s) on the per-prompt two-way check: 3/3 prompts within every `TOL_MAP` bound, argmax divergences at generated tokens 0 and 6 of prompt 1, each with a gap of 0.0000, within the 1-ULP bound. The aggregate σ-ratio, 0.9731, is also ≤ 1.0; `agg_bc` FAIL |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (128.61 s) on the per-prompt two-way check only: 3/3 prompts within every `TOL_MAP` bound, an argmax divergence at generated token 0 of prompt 1 in all 4 rows, with a gap of 0.0000, within the 1-ULP bound. The aggregate σ-ratio, 1.0005, is above 1.0, and `agg_bc` FAIL |
| `vllm serve` smoke | The serve command under Usage (port 8000) with the three timeouts above, after `pip install --no-deps -e contrib/models/keye_vl1_5`, which adds the `keye_vl1_5_neuron` entry point | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,447-token text prompt (a synthetic ledger of 46 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens (one prefill step), 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length`, 8.5 s |

The integration test took 295.58 s for both cases, including the CPU
reference (computed once, in 25.45 s, then read from the cache) and the engine
start of each case (85.45 s, of which 84.12 s compilation, for `[1-2048]`;
62.29 s, of which 60.92 s compilation, for `[4-2048]`). Both cases and the
server warmed up one prefill graph (`bucket_size=2048`, no KV segment), one
decode batch bucket and one vision encoder graph (bucket 1024, block size
1024).

The two unit failures compare the image tokens that `embed_multimodal` writes
into the encoder cache, for the two images of the tiny checkpoint (8 x 12 and
6 x 6 patches), with the FP32 and BF16 references, for cache blocks of 128 and
of 8 rows. `assert_close_three_way` passes when the BC of the two error
distributions is at least 0.99 or the σ-ratio is at most 1.0, and the worst
L-inf and L2 ratios stay below 5x and 3x. On the host CPU of the
`trn2.48xlarge` both cases gave a BC of 0.9898 and a σ-ratio of 1.213 (worst
L-inf ratio 1.33x, worst L2 ratio 1.23x), so they failed on the BC bound. The
same cases pass on a host CPU without Neuron devices (BC 0.9907, σ-ratio
1.202; see "Unit tests (CPU mode)"). On both hosts the BF16 image tokens of
the model have about 1.2 times the RMS error of the BF16 reference against
FP32, and the BC is within 0.001 of the bound. The other 50 tests, among them
the prefill with the merged image tokens and the 3 decode steps against the
reference (`test_image_prefill_and_decode_match_reference`), passed on the
instance.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check, and the content of
the completion is not checked. The first 60 characters of the completion are
`' The following is a detailed report that summarizes the ledg'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0078 at token 1 | 0.0088 at token 0 | 0.0096 at token 11 | 0.0096 at token 11 | at tokens 0 and 6, gap 0.0000 |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0098 at token 0 | 0.0098 at token 0 | 0.0115 at token 7 | 0.0115 at token 7 | none |
| `[1-2048]` | 3/3, the image prompt, `Describe the shapes in the picture.` | PASSED | 0.0163 at token 0 | 0.0173 at token 0 | 0.0173 at token 0 | 0.0328 at token 0 | none |
| `[4-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0078 at token 1 | 0.0118 at token 8 | 0.0118 at token 8 | 0.0118 at token 8 | at token 0 in all 4 rows, gap 0.0000 |
| `[4-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0098 at token 0 | 0.0111 at token 8 | 0.0111 at token 8 | 0.0111 at token 8 | none |
| `[4-2048]` | 3/3, the image prompt, `Describe the shapes in the picture.` | PASSED | 0.0163 at token 0 | 0.0173 at token 0 | 0.0173 at token 0 | 0.0328 at token 0 | none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the per-row maxima are the same in all 4 rows.
Before it compares, the validator removes a constant shift from the logits;
the largest shift was 0.134486, 0.137783 and 0.495200 (prompts 1 to 3) in
`[1-2048]`, and 0.120436, 0.137783 and 0.495200 in `[4-2048]`.

The argmax divergence is the gap between the Neuron logits of the Neuron
greedy token and of the CPU BF16 argmax, where the two tokens differ. All
three gaps print as 0.0000, a tie in the Neuron logits of the two tokens. The
validator follows the FP32 greedy sequence and re-prompts along it after a
Neuron token that differs from it. In `[4-2048]` the log shows one generate
call for prompt 1, so there the Neuron greedy tokens follow the FP32 sequence
for all 16 tokens in all 4 rows, and the divergence at token 0 is a CPU BF16
argmax that differs from the FP32 token. Token 0 of prompt 1 has the same
errors in both cases (K5 0.0032, K50 0.0088). In `[1-2048]` the log shows two
generate calls for prompt 1: one Neuron greedy token differs from the FP32
sequence, and the validator re-prompts once. The log does not print the token
ids or the FP32 and CPU BF16 logits of the candidates.

`[1-2048]` passed `result.passed` on the per-prompt two-way check (two-way
validation 3/3 prompts), and its aggregate σ-ratio, 0.9731, is also ≤ 1.0.
`[4-2048]` passed on the per-prompt two-way check only (3/3 prompts): its
aggregate σ-ratio, 1.0005, is above 1.0. `agg_bc` is FAIL in both: the
cross-prompt Bhattacharyya coefficient is below 0.99 at 9 of the 16 generated
tokens in `[1-2048]` and at 7 in `[4-2048]` (lowest 0.9340, token 0, in both).
The test asserts only `result.passed`; the per-prompt FP32 checks
`pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which the log prints for
information, are 3/3 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.0118 | 0.0093 | 0.79x | 0.0168 | 0.0176 | 1.05x |
| `[1-2048]` | 2/3 | 0.0121 | 0.0117 | 0.97x | 0.0724 | 0.0726 | 1.00x |
| `[1-2048]` | 3/3 | 0.0376 | 0.0380 | 1.01x | 0.0578 | 0.0569 | 0.98x |
| `[4-2048]` | 1/3 | 0.0118 | 0.0105 | 0.89x | 0.0168 | 0.0190 | 1.13x |
| `[4-2048]` | 2/3 | 0.0121 | 0.0117 | 0.97x | 0.0724 | 0.0726 | 1.00x |
| `[4-2048]` | 3/3 | 0.0376 | 0.0380 | 1.01x | 0.0578 | 0.0570 | 0.99x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
3/3 for L-inf and for L2 in both cases. The largest ratio above is 1.13x.

Token by token, the largest L-inf ratio is 1.60x (prompt 3, token 12) in
`[1-2048]` and 1.72x (prompt 3, token 12) in `[4-2048]`; the largest L2 ratio
is 1.77x (prompt 1, token 0) and 1.89x (prompt 3, token 12). The per-token
checks that the log prints for information are `pp_tok_linf_1.5x` 2/3 and
`pp_tok_l2_1.5x` 2/3 in `[1-2048]`, `pp_tok_linf_1.5x` 2/3 and
`pp_tok_l2_1.5x` 1/3 in `[4-2048]`, and `pp_tok_linf_2.0x` and
`pp_tok_l2_2.0x` 3/3 in both cases. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' a city that is steeped in history, culture and romance.\nIt '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'    if n <= 0:        return "Please enter a positive intege'` |

The 32 tokens of the `def fibonacci(n):` output hold no newline character:
the indented lines of the function follow each other on one line, as the
literal shows.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `KeyeVL1_5ForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | SigLIP vision encoder, `mlp_AR` projector and Qwen3 text decoder with the 3D M-RoPE, BF16 |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (4 Q heads and 1 KV head per rank); vision encoder TP 8 (2 heads per rank) |
| Context length | `--max-model-len 2048`; the integration test prompts have fewer than 300 tokens, plus 16 generated tokens; the long-prompt serve smoke sent one 1,447-token text prompt with 512 generated tokens (1,959 positions), without a reference comparison; positions above 1,959 are untested |
| Prefill | One step per prompt (segmented prefill off) |
| Vision encoder | One 1024-patch attention block per image (a 448 x 448 image) |
| Registration | `pip install -e contrib/models/keye_vl1_5` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--trust-remote-code`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1, "video": 0}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- **Two unit tests fail on the host CPU of the `trn2.48xlarge`.**
  `test_image_encoder_matches_reference[128]` and `[8]` gave a BC of 0.9898,
  below the 0.99 bound, and a σ-ratio of 1.213 there; they pass on a host CPU
  without Neuron devices with a BC of 0.9907 (see Results). The BF16 image
  tokens of the tiny checkpoint carry about 1.2 times the error of the BF16
  reference on both hosts.
- **`test_model_accuracy[4-2048]` passes on the per-prompt two-way check
  only.** Its aggregate σ-ratio is 1.0005, above 1.0, and `agg_bc` is FAIL in
  both cases. The test does not assert the per-prompt FP32 checks
  (`pp_max_*`), which are 3/3 in both cases.
- **Three argmax divergences, all ties.** At generated tokens 0 and 6 of
  prompt 1 in `[1-2048]`, and at token 0 of prompt 1 in all 4 rows of
  `[4-2048]`, the Neuron greedy token differs from the CPU BF16 argmax with a
  gap of 0.0000 in the Neuron logits. The token ids and the FP32 and CPU BF16
  logits of the candidates were not recorded.
- Only TP 8 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees, LNC 2, other encoder TP degrees and encoder data parallelism are
  untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Logit accuracy is tested only for prompts of fewer than 300 tokens with 16
  generated tokens. The long-prompt serve smoke reached 1,959 positions (a
  1,447-token prompt and 512 generated tokens) and checked only the lengths
  and the finish reason. Positions above 1,959, up to the 2,048 of the tested
  `--max-model-len` and beyond it, are untested; the checkpoint allows 131072
  positions.
- The tested `encoder_neuron_config` uses `num_encoder_input_buckets` and
  `encoder_attention_block_size`, which the plugin logs as deprecated in
  favour of `encoder_graph_shapes`. A setup with `encoder_graph_shapes` is
  untested.
- Images other than one 448 x 448 image per prompt (other sizes and aspect
  ratios, larger encoder attention blocks or buckets, more than one image in
  one prompt) are untested on device. Video input is not supported, and
  neither are precomputed image embeddings and the disaggregated encoder
  roles.
- Segmented (chunked) prefill, prefix caching, quantization (refused), the
  FP8 KV cache (refused), LoRA, speculative decoding and pipeline parallelism
  are untested or not supported.
- Non-greedy on-device sampling and asynchronous scheduling are untested.
- The image request through `/v1/chat/completions` and the offline
  `LLM(...)` example in Usage were not run as written. The integration test
  builds its engine with the same TP, LNC, lengths, buckets and encoder
  config, plus the logit-validation arguments and its own registration, and
  sends its prompts as token ids.
- Dataset evaluation (for example MMMU) was not run.
- Other checkpoints of the architecture are untested.
