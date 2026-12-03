# NVLM-D (NVLM-D-72B)

This folder serves NVLM-D with vLLM on AWS Trainium through the `vllm-neuron`
plugin: `nvidia/NVLM-D-72B`, an image and text model, in BF16. The model is
an InternViT-6B vision tower (45 layers, hidden size 3200, 25 heads padded to
32 with 7 zero heads), a pixel shuffle with the `mlp1` projector (LayerNorm,
Linear 12800 to 29568, GELU, Linear 29568 to 8192), and a Qwen2-72B text
decoder (80 layers, hidden size 8192, 64 Q heads, 8 KV heads, head_dim 128, a
bias on Q, K and V, a 152064-id vocabulary with an untied LM head). A request
takes text, or text with an image, and gives text out. `src/README.md`
describes the architecture, the image path and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/nvlm_d
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `NVLM_D`, the architecture in the checkpoint's `config.json`, in
every vLLM process: the front end, the engine core and each Neuron worker.
`vllm serve` and `LLM(...)` then find the architecture with no other setup.
`pip uninstall vllm-neuron-contrib-nvlm-d` removes the registration.

vLLM has its own class for `NVLM_D` (`NVLM_D_Model`). This registration
replaces it while the package is installed. The factory keeps vLLM's
multimodal processor of that class (the InternVL-family tiling, and the
expansion of `<image>` into `<Image>`, a tag such as `<tile_1>` or
`<tile_global_thumbnail>` and 256 `<|vision_pad|>` tokens for each tile, and
`</Image>`) and declares vLLM's multimodal interface, so the front end accepts
images as before. The differences from vLLM's class:

- An image must come as pixel data. Precomputed image embeddings
  (`image_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` (below): the vision tower runs
  as its own compiled graph, one 448 x 448 tile in each 1152-row attention
  block, and writes the image rows into an on-device encoder cache. The
  factory refuses an engine in which an image can have more tiles than the
  largest encoder bucket holds. The tested bucket holds 8 tiles, and the
  checkpoint makes at most 7 of an image (6 tiles and a thumbnail tile).
- BF16 only: the factory refuses a quantization setting, a quantized
  checkpoint and a KV cache dtype other than BF16. The disaggregated encoder
  roles (`mm_encoder_only`, `mm_language_model_only`), LoRA and pipeline
  parallelism are not supported.

The configuration of the tests and of the commands below is tensor
parallelism 64 at LNC 1 on one `trn2.48xlarge`. At LNC 1 the instance has 128
logical NeuronCores, and TP 64 uses 64 of them (64 physical NeuronCores, 8 of
the 16 Trainium2 devices), with 12 GiB of HBM per rank. The text decoder's 64
Q heads and 8 KV heads give each rank 1 Q head and 1 KV head (each KV head is
on 8 ranks). The vision tower runs at encoder TP 8 with encoder DP 8: each
rank holds 4 of the 32 padded heads, and each encoder DP rank runs one tile
block of an encoder run. The BF16 weights are about 145 GB for the text
decoder (about 2.6 GB per rank, with the KV heads replicated) and 13 GB for
the vision tower and `mlp1` (about 1.7 GB per rank), so LNC 1 fits. vLLM Neuron 0.32.0.1.3.0 defaults to
LNC 1; the commands set it explicitly with the top-level
`"logical_nc_config": 1` key of `--additional-config`, so a different
`NEURON_LOGICAL_NC_CONFIG` in the environment does not change it.

### Serve with the OpenAI-compatible server

The first start compiles the 80-layer text graphs and the 45-layer encoder
graph, which takes longer than the default timeouts of vLLM and of the Neuron
compiler. The integration test raises them to these values unless they are
set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=10800 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve nvidia/NVLM-D-72B \
    --revision 11e9e0f8d265d65ddaa8f9445b6f55fdec9d686f \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 64 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"tp_size": 8, "num_encoder_input_buckets": [9216], "encoder_attention_block_size": 1152}}'
```

The model-specific arguments:

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--trust-remote-code`: the checkpoint's config class (`model_type`
  `NVLM_D`) is remote code in the checkpoint. vLLM needs it to read
  `config.json`. The model code of this folder does not use the remote model
  code.
- `encoder_neuron_config` compiles the vision tower at encoder TP 8 (with
  TP 64, the encoder DP degree is 8) for one bucket of 9216 rows: 8 attention
  blocks of 1152 rows, one tile in each block and one block on each encoder
  DP rank. A tile has 1025 rows (1024 patches and the CLS row), padded to
  1152. The encoder DP group then has a rank stride of 8, which Trn2 accepts
  at LNC 1 (the plugin refuses a stride of 4 at LNC 1, so encoder TP 4 does
  not run with TP 64 at LNC 1).
- `--limit-mm-per-prompt '{"image": 1}'` is the tested setting: one image per
  prompt. An image of 7 tiles takes about 1,830 of the 2,048 positions.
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
        "model": "nvidia/NVLM-D-72B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

An image request sends the image through `/v1/chat/completions`, here as a
base64 data URL of a local file:

```bash
IMAGE=$(base64 -w0 picture.png)
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "nvidia/NVLM-D-72B",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMAGE"'"}},
            {"type": "text", "text": "Describe this picture."}
        ]}],
        "max_tokens": 128,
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
    model="nvidia/NVLM-D-72B",
    revision="11e9e0f8d265d65ddaa8f9445b6f55fdec9d686f",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=64,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"image": 1},
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
        "encoder_neuron_config": {
            "tp_size": 8,
            "num_encoder_input_buckets": [9216],
            "encoder_attention_block_size": 1152,
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=64)
# vLLM expands the <image> placeholder to the tile tags and the image tokens.
image = Image.open("picture.png").convert("RGB")
outputs = llm.generate(
    [
        "The capital of France is",
        {"prompt": "<image>\nThe picture shows", "multi_modal_data": {"image": image}},
    ],
    sampling_params,
)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and
register the factory before you construct `LLM(...)`:
`ModelRegistry.register_model("NVLM_D", NVLMDForConditionalGeneration)`
(option 1 in [contrib/README.md](../../README.md), "How do I register a custom
model with vLLM?"). That registration reaches vLLM's engine-core and worker
processes only through the default `fork` start method. With
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Device results pending (TP 64, LNC 1) | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/nvidia/NVLM-D-72B/tree/11e9e0f8d265d65ddaa8f9445b6f55fdec9d686f>
  — the checkpoint that the tests use, at revision
  `11e9e0f8d265d65ddaa8f9445b6f55fdec9d686f`, which the tests pin (46
  safetensors files, about 177 GB). The config sets `torch_dtype` bfloat16;
  the checkpoint stores the Q, K and V weights and biases of the text decoder
  and the QKV, QK norm and output projection weights of the vision attention
  in FP32, and the other tensors in BF16. The loaders cast every tensor to
  BF16. The model card's license
  is `cc-by-nc-4.0` (Creative Commons Attribution-NonCommercial 4.0), which
  does not allow commercial use.

Other `NVLM_D` checkpoints are untested. The config and the factory refuse a
text activation other than SiLU, a sliding window, a RoPE type other than
`default` or `dynamic`, a `--max-model-len` above 32768 (past which the
checkpoint's dynamic NTK RoPE changes the RoPE base), tied word embeddings, a
vision activation other than GELU or a norm other than RMSNorm, a vision QKV
bias, a vision tower without the QK norm, a tile size other than 448 x 448
with 14 x 14 patches, a `downsample_ratio` other than 0.5, a `select_layer`
other than -1, a `ps_version` other than `v2`, a quantization other than
BF16, a quantized checkpoint, a missing `encoder_neuron_config`, the
disaggregated encoder roles, `encoder_graph_shapes`, an encoder attention
block below 1152 rows or not a multiple of 128, an engine without encoder
buckets, an image that can have more tiles than the largest bucket, a KV
cache dtype other than BF16, and a chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 64
and LNC 1 on one `trn2.48xlarge` and validates its logits against a CPU
reference, at a 2048-token model length, batch 1 and batch 4 (each prompt in
4 sequences): the two text prompts `"The color of the sky is"` and
`"A short summary of the history of the printing press:"`, and an image
prompt, `"<image>\nThe picture shows"` with an 896 x 448 picture that the
test draws in code (2 tiles and the thumbnail tile, 768 image tokens, a
791-token prompt). Each prompt generates 16 greedy tokens, and each prompt
prefills in one step. The reference is the transformers `Qwen2ForCausalLM`
with the checkpoint's `language_model.*` weights, with the image rows of a
plain torch transcription of the checkpoint's InternViT-6B and `mlp1`
(`test/nvlm_d_reference.py`), in FP32 and in BF16. The test asserts
`result.passed` of `multi_prompt_logit_validation` with the template's
tolerance map (top-K bounds 0.03, 0.05, 0.08 and 0.09 with an atol of 1e-5),
and it checks that vLLM expands the image placeholder to the reference prompt
ids. It reads the checkpoint from `NVLM_D_CHECKPOINT_PATH` (a local snapshot
of the pinned revision) when it is set, and downloads the pinned revision
(about 177 GB) otherwise. It registers the architecture in its own process
and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.

vLLM forks the engine core from the test process, and a forked process hangs
in its first multi-threaded torch op once its parent has run one (torch's CPU
threads use GNU OpenMP, which does not survive a fork). The engine core runs
such an op at startup, when it processes a dummy image of the largest size.
So the test process runs torch on one thread with `OMP_NUM_THREADS=1`, and the
reference runs in a forked child on all threads. Run the integration test in
its own pytest process:

```bash
NVLM_D_CHECKPOINT_PATH=/path/to/NVLM-D-72B VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/nvlm_d/test/integration/test_model.py \
    -v -s --timeout=28800
```

The reference runs the 72B decoder and the vision tower on the host CPU in
FP32 and in BF16 before the engine starts (the FP32 pass holds about 300 GB
of weights in host memory), and each case compiles its graphs, so the
timeout is long. The `--timeout` option comes from the `pytest-timeout`
plugin (`pip install pytest-timeout`).

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device and no checkpoint
download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/nvlm_d/test/unit -v --timeout=3600
```

- `test_registration.py` (4 tests): the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory (a multimodal text generation model
  with vLLM's NVLM-D processor), and the pinned revision in the tests and
  this README.
- `test_config.py` (31 tests): the config of the pinned `config.json` and of
  its transformers 5 objects, the dynamic NTK RoPE of the checkpoint against
  the default RoPE tables below 32768 positions, the setup that the factory
  accepts, each configuration that it refuses, the engine checks, the
  geometry of TP 64 with encoder TP 8 and encoder DP 8, and the encoder runs,
  cache rows and attention bounds of the vision tower.
- `test_weight_loading.py` (5 tests): the fused Q, K and V bias loader
  against the fused weight loader at TP 64, TP 32 and TP 4, the vision QKV
  loader at encoder TP 8, and the checkpoint mappings against the tensor
  names of the transformers `Qwen2ForCausalLM` and of the tiny checkpoint.
- `test_tiny_model_cpu.py` (5 tests): a tiny random checkpoint (2 text
  layers and 2 vision layers) on 4 CPU ranks (TP 4, with 1 Q head and 1
  replicated KV head per rank; encoder TP 2 with encoder DP 2, with a zero
  vision head). The shards of the production `load_weights` put back
  together give the checkpoint; `embed_multimodal` writes image rows that
  match the vision reference, for cache blocks larger than an image (the
  layout that the model runner gives a contrib model) and for blocks that an
  image spans; three images of one call run as two encoder runs; a prefill
  with the merged image rows, tile tags between them and padding slots (-1),
  then 3 decode steps, give the logits of the transformers
  `Qwen2ForCausalLM` with the reference image rows. The comparisons are
  three-way (FP32 reference, BF16 reference, the model).

On vLLM Neuron 0.32.0.1.3.0 on a host CPU: 45 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision tower, the image merge and the decoder on the CPU paths of the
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
| Architecture class | `NVLM_D` (the `architectures` field of the checkpoint) |
| Implementation | InternViT-6B vision tower, pixel shuffle, `mlp1` projector and Qwen2 text decoder, BF16 |
| Parallelism | TP 64 at LNC 1 on one `trn2.48xlarge`, 64 of the 128 logical NeuronCores (1 Q head and 1 KV head per rank); vision tower at encoder TP 8 and encoder DP 8 (4 heads per rank) |
| Context length | `--max-model-len 2048`; the integration test prompts have at most 791 tokens, plus 16 generated tokens; the long-prompt serve check (results pending) sends one 1,472-token prompt with 512 generated tokens; contexts above 2048 tokens are untested |
| Prefill | One step per prompt (segmented prefill off) |
| Vision tower | Up to 7 tiles of 448 x 448 per image (the checkpoint settings), one tile per 1152-row attention block, a 9216-row (8-block) encoder bucket |
| Registration | `pip install -e contrib/models/nvlm_d` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--trust-remote-code`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- Only TP 64 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees, LNC 2, other encoder TP and DP degrees, and more than one instance
  are untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Contexts above 2048 tokens are untested. The logit test prompts have at
  most 791 tokens; the checkpoint allows 32768 positions with the default
  RoPE.
- The logit test sends one image of 3 tiles. Images of 1 tile or of 4 to 7
  tiles, more than one image in one prompt, several distinct images in
  flight at once, and encoder buckets other than 9216 rows are untested on
  device. Precomputed image embeddings and the disaggregated encoder roles
  are not supported.
- The plugin gives a contrib model encoder-cache blocks of
  `encoder_attention_block_size` rows (1152), and an image takes whole
  blocks (one block for up to 4 tiles, two for 5 to 7 tiles), while the
  scheduler budgets the encoder cache in image tokens (2048 in the tested
  setup, from `--max-num-batched-tokens`).
  With several distinct small images cached at once, the blocks can run out
  before the budget does, and the engine raises `Encoder cache full: cannot
  allocate ...`. This case is untested.
- Segmented (chunked) prefill, prefix caching, quantization (refused), the
  FP8 KV cache (refused), LoRA, speculative decoding and pipeline parallelism
  are untested or not supported.
- Non-greedy on-device sampling and asynchronous scheduling are untested.
- The image request through `/v1/chat/completions` and the offline
  `LLM(...)` example in Usage were not run as written. The integration test
  builds its engine with the same TP, LNC, lengths, buckets and encoder
  config, plus the logit-validation arguments and its own registration, and
  sends its prompts as token ids.
- Dataset evaluation (for example MMMU or ChartQA) was not run.
- Other checkpoints of the architecture are untested.
