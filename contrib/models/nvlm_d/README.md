# NVLM-D (NVLM-D-72B)

This folder serves `nvidia/NVLM-D-72B` with vLLM on AWS Trainium through the
`vllm-neuron` plugin, in BF16. The model is an InternViT-6B vision tower, a
pixel shuffle with the `mlp1` projector, and a Qwen2-72B text decoder. A
request takes text, or text with an image, and returns text. `src/README.md`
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
every vLLM process, so `vllm serve` and `LLM(...)` find it with no other
setup. `pip uninstall vllm-neuron-contrib-nvlm-d` removes the registration.

vLLM has its own class for `NVLM_D` (`NVLM_D_Model`); this registration
replaces it while the package is installed and keeps that class's multimodal
processor (the InternVL-family tiling and the expansion of `<image>` into the
tile tags and 256 `<|vision_pad|>` tokens per tile). The differences:

- An image must come as pixel data; precomputed image embeddings
  (`image_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` (below): the vision tower runs as
  its own compiled graph, one 448 x 448 tile per 1152-row attention block, and
  writes the image rows into an on-device encoder cache. The factory refuses an
  engine in which an image can have more tiles than the largest encoder bucket
  holds (the tested bucket holds 8 tiles; the checkpoint makes at most 7 per
  image, 6 tiles and a thumbnail tile).
- BF16 only. Quantization, quantized checkpoints, a non-BF16 KV cache, the
  disaggregated encoder roles (`mm_encoder_only`, `mm_language_model_only`),
  LoRA and pipeline parallelism are not supported.

The tested configuration is TP 64 at LNC 1 on one `trn2.48xlarge` (64 of the
128 logical NeuronCores, 12 GiB of HBM per rank): 1 Q head and 1 KV head per
rank, and the vision tower at encoder TP 8 with encoder DP 8 (4 of the 32
padded heads per rank). The commands set LNC 1, the 0.32 default, with the
top-level `"logical_nc_config": 1` key of `--additional-config`, so
`NEURON_LOGICAL_NC_CONFIG` in the environment does not change it.

### Serve with the OpenAI-compatible server

The first start compiles the 80-layer text graphs and the 45-layer encoder
graph, which takes longer than the vLLM and compiler default timeouts. Raise
them first:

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

- `--host 127.0.0.1` keeps the server on the local machine (port 8000).
- `--trust-remote-code`: vLLM needs the checkpoint's remote config class
  (`model_type` `NVLM_D`) to read `config.json`; this folder does not use the
  remote model code.
- `encoder_neuron_config` compiles the vision tower at encoder TP 8 (encoder
  DP 8 at TP 64) for one 9216-row bucket: 8 attention blocks of 1152 rows, one
  tile (1024 patches and the CLS row, padded to 1152) per block, one block per
  encoder DP rank. The encoder DP group then has a rank stride of 8, which Trn2
  accepts at LNC 1; the plugin refuses a stride of 4, so encoder TP 4 does not
  run with TP 64 at LNC 1.
- `--limit-mm-per-prompt '{"image": 1}'` is the tested setting. An image of 7
  tiles takes about 1,830 of the 2,048 positions.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step; the factory refuses a smaller value with segmented
  prefill off, because a later chunk would not attend to the earlier ones.
- The bucket lists compile one prefill size and one decode batch size;
  `"all_greedy": true` makes on-device sampling greedy.
- `--revision` pins the config, the tokenizer and the processor. The vLLM
  Neuron weight loader downloads a Hub id's safetensors from the default
  branch, so to serve the pinned weights, pass a local download of that
  revision as the model.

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

An image request goes through `/v1/chat/completions`, here as a base64 data
URL of a local file:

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
the three timeouts above for the first, compiling run):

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

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("NVLM_D", NVLMDForConditionalGeneration)` before
you construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md),
"How do I register a custom model with vLLM?"). That registration reaches the
engine core and the workers only through the default `fork` start method;
with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1`. See the
top-level `README.md` for the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 64, LNC 1)          | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/nvidia/NVLM-D-72B/tree/11e9e0f8d265d65ddaa8f9445b6f55fdec9d686f>
  at revision `11e9e0f8d265d65ddaa8f9445b6f55fdec9d686f`, which the tests pin
  (46 safetensors files, about 177 GB). The checkpoint stores the text Q, K
  and V weights and biases and the vision attention QKV, QK norm and output
  projection in FP32, and the rest in BF16; the loaders cast every tensor to
  BF16. The license is `cc-by-nc-4.0` (Creative Commons
  Attribution-NonCommercial 4.0), which does not allow commercial use.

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

The tests load this folder's code by file location through
`test/_local_src.py`. Every contrib folder has a `test_model.py`, so collect
one model per pytest invocation, or pass `--import-mode=importlib`.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 64
and LNC 1 on one `trn2.48xlarge`, at a 2048-token model length with batch 1
and batch 4 (each prompt in 4 sequences). It sends two text prompts and the
image prompt `"<image>\nThe picture shows"` with an 896 x 448 picture drawn in
the test (2 tiles and the thumbnail tile, 768 image tokens, a 791-token
prompt), 16 greedy tokens each. The CPU reference, in FP32 and BF16, is the
transformers `Qwen2ForCausalLM` with the checkpoint's `language_model.*`
weights, fed the image rows of a torch transcription of InternViT-6B and
`mlp1` (`test/nvlm_d_reference.py`). The test asserts `result.passed` of
`multi_prompt_logit_validation` with the template's `TOL_MAP`, and that vLLM
expands the image placeholder to the reference prompt ids.

torch's CPU threads (GNU OpenMP) do not survive vLLM's fork of the engine core,
so the test process runs torch on one thread (`OMP_NUM_THREADS=1`) and the
reference runs in a forked child on all threads. Run the integration test in
its own pytest process:

```bash
NVLM_D_CHECKPOINT_PATH=/path/to/NVLM-D-72B VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/nvlm_d/test/integration/test_model.py \
    -v -s --timeout=28800
```

`NVLM_D_CHECKPOINT_PATH` points to a local snapshot of the pinned revision;
without it, the test downloads that revision. The CPU reference (the FP32 pass
holds about 300 GB of weights in host memory) and the compile of each case make
the timeout long; `--timeout` needs `pytest-timeout`. The test requires
`VLLM_WORKER_MULTIPROC_METHOD` unset or `fork`.

### Unit tests (CPU mode)

`test/unit/` runs with no Neuron device and no checkpoint download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/nvlm_d/test/unit -v --timeout=3600
```

- `test_registration.py` (4 tests): the entry point, `register()`, vLLM's view
  of the factory, and the pinned revision.
- `test_config.py` (31 tests): the pinned `config.json`, the dynamic NTK RoPE
  against the default RoPE below 32768 positions, the accepted setup and each
  refused configuration, the TP 64 and encoder TP 8 / DP 8 geometry, and the
  encoder runs, cache rows and attention bounds.
- `test_weight_loading.py` (5 tests): the fused Q, K and V bias loader at TP
  64, 32 and 4, the vision QKV loader at encoder TP 8, and the name mappings.
- `test_tiny_model_cpu.py` (5 tests): a tiny random checkpoint (2 text and 2
  vision layers) on 4 CPU ranks (TP 4, encoder TP 2 with encoder DP 2): weight
  sharding, `embed_multimodal` against the vision reference (images smaller
  than and spanning cache blocks, three images as two encoder runs), and a
  prefill with merged image rows and padding slots (-1) plus 3 decode steps
  against the FP32 and BF16 references.

### Module tests

This folder has no module tests; `test/unit/test_tiny_model_cpu.py` covers the
vision tower, the image merge and the decoder on the kernels' CPU paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 | 64 (encoder TP 8, encoder DP 8) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `nvidia/NVLM-D-72B` at revision `11e9e0f8d265d65ddaa8f9445b6f55fdec9d686f`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` | 45 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 64, LNC 1, batch 1, max model length 2048, 3 prompts with 16 generated tokens each | PASSED, 3/3 prompts within `TOL_MAP` |
| `test_model_accuracy[4-2048]` | The same at batch 4 (each prompt in 4 rows) | PASSED, 3/3 prompts within `TOL_MAP` |
| `vllm serve` smoke | The serve command under Usage, after `pip install -e` | passed (3/3 prompts) |
| `vllm serve` long-prompt smoke | The same server, one 1,447-token prompt, `max_tokens` 512, `ignore_eos` | passed: 512 tokens, `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max divergence (1 ULP) | Max K5 (0.03) | Max K50 (0.05) | Max K1000 (0.08) | Max All (0.09) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0000 | 0.0080 (token 5) | 0.0085 (token 10) | 0.0120 (token 10) | 0.0128 (token 1) |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0000 (tie at token 5, teacher-forced) | 0.0073 (token 9) | 0.0091 (token 0) | 0.0091 (token 0) | 0.0077 (token 0) |
| `[1-2048]` | 3/3, `<image>\nThe picture shows` (3 tiles, 791 tokens) | PASSED | 0.0000 | 0.0179 (token 10) | 0.0311 (token 13) | 0.0363 (token 13) | 0.0363 (token 13) |
| `[4-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0000 | 0.0080 (token 5) | 0.0085 (token 10) | 0.0120 (token 10) | 0.0128 (token 1) |
| `[4-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0000 (tie at token 5, teacher-forced) | 0.0073 (token 9) | 0.0091 (token 0) | 0.0091 (token 0) | 0.0077 (token 0) |
| `[4-2048]` | 3/3, `<image>\nThe picture shows` (3 tiles, 791 tokens) | PASSED | 0.0000 | 0.0179 (token 10) | 0.0311 (token 13) | 0.0363 (token 13) | 0.0363 (token 13) |

Token 0 is the first generated token; in `[4-2048]` the maxima are the same in
all 4 rows. Both cases pass on the per-prompt two-way check (3/3 prompts within
`TOL_MAP`, no argmax divergence over 1 ULP); the aggregate σ-ratio is 1.0258
(above 1.0), `agg_bc` fails, and `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 3/3
(not asserted) in both cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt; 32
tokens returned for each:

| Prompt | Start of the completion (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. The capital of the United States is Washington, D.C.'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` |
| `def fibonacci(n):` | `' # n is the number of terms\n    fib_list = []\n    a, b = 0, '` |

The long-prompt request (46 numbered records and a summary question, 1,959 of
the 2,048 positions) returns a completion that starts with
`' The ledger above contains a detailed record of trade activi'`.

### Exceptions

- **Parallelism and versions.** Only TP 64 at LNC 1 on one `trn2.48xlarge` ran.
  Other TP, encoder TP and encoder DP degrees, LNC 2, more than one instance,
  Trn3 and other vLLM Neuron versions are untested.
- **Context.** Logits are checked up to a 791-token prompt; the long-prompt
  serve smoke has no logit check, and contexts above 2048 tokens are untested.
- **Images.** On device, only one 3-tile image ran. Images of 1 or of 4 to 7
  tiles, more than one image per prompt, encoder buckets other than 9216 rows
  and the image request through `/v1/chat/completions` are untested.
- **Encoder cache.** An image takes whole 1152-row cache blocks while the
  scheduler budgets image tokens (2048 here), so several distinct small images
  cached at once can raise `Encoder cache full: cannot allocate ...`; untested.
- **Features.** Quantization and the FP8 KV cache are refused. Segmented
  (chunked) prefill, prefix caching, LoRA, speculative decoding, pipeline
  parallelism, non-greedy sampling and async scheduling are untested or not
  supported.
- **No evaluation.** No dataset evaluation (for example MMMU or ChartQA) and no
  performance measurement; the offline `LLM(...)` example was not run as written.
