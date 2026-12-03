# Skywork-R1V (Skywork-R1V-38B)

Serve `Skywork/Skywork-R1V-38B`, an image and text reasoning model, with vLLM
on AWS Trainium through the `vllm-neuron` plugin, in BF16. The model is an
InternViT-style vision encoder (45 layers, hidden size 3200, 25 heads), a
pixel shuffle with the `mlp1` projector, and a Qwen2 text decoder (64 layers,
hidden size 5120, 40 Q heads, 8 KV heads, head_dim 128, a bias on Q, K and V,
a 152064-id vocabulary with an untied LM head). A request takes text, or text
with an image, and returns text. `src/README.md` describes the architecture,
the image path and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/skywork_r1v
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `SkyworkR1VChatModel` and the `skywork_r1v` tokenizer mode
(`src/tokenizer.py`) in every vLLM process, so `vllm serve` and `LLM(...)`
need no other setup. `pip uninstall vllm-neuron-contrib-skywork-r1v` removes
the registrations.

vLLM has its own `SkyworkR1VChatModel` class; this registration replaces it
while the package is installed and keeps vLLM's InternVL-family multimodal
processor (the image tiling and the expansion of the `<image>` placeholder),
so the front end accepts images as before. Unlike vLLM's class, the vision
encoder runs as its own compiled graph, one 448 x 448 tile in each 1024-patch
attention block, and writes the image tokens into an on-device encoder cache,
so the engine needs an `encoder_neuron_config` (below). Precomputed image
embeddings (`image_embeds`) raise an error, and the factory refuses a
quantization setting, a quantized checkpoint and a KV cache dtype other than
BF16. The disaggregated encoder roles (`mm_encoder_only`,
`mm_language_model_only`), LoRA and pipeline parallelism are not supported.

The tested configuration is TP 8 at LNC 2 on one `trn2.48xlarge` (8 of the 64
logical NeuronCores), with encoder TP 8. The BF16 weights (about 77 GB, about
9.7 GB per rank) leave little room for the KV and encoder caches at the
0.32.0.1.3.0 default of LNC 1 (12 GiB of HBM per rank), so the commands set
LNC 2 (24 GiB per rank) with `"logical_nc_config": 2` in `--additional-config`
(`NEURON_LOGICAL_NC_CONFIG=2` has the same effect).

### Serve with the OpenAI-compatible server

The first start compiles the 64-layer text graphs and the 45-layer encoder
graph, which outlasts the default timeouts of vLLM and of the Neuron compiler.
Raise them first (the integration test sets the same values unless set):

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=10800 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve Skywork/Skywork-R1V-38B \
    --revision 363f7c8e12c537b1ef468193597f9e58f998eab9 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --tokenizer-mode skywork_r1v \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --mm-processor-kwargs '{"max_dynamic_patch": 1}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"tp_size": 8, "num_encoder_input_buckets": [1024], "encoder_attention_block_size": 1024}}'
```

The model-specific arguments:

- `--host 127.0.0.1` keeps the server (port 8000) on the local machine.
- `--revision` pins the config, the tokenizer and the processor. The vLLM
  Neuron weight loader reads the safetensors files of a Hub id from the
  default branch; to serve a pinned revision's weights, download that revision
  and pass its local directory as the model.
- `--trust-remote-code` lets vLLM read `config.json` with the checkpoint's
  remote config class (`model_type` `skywork_chat`); this folder's model code
  does not use the remote model code.
- `--tokenizer-mode skywork_r1v` is required: transformers 5.17.0 loads the
  `LlamaTokenizerFast` that `tokenizer_config.json` names without the
  byte-level pre-tokenizer and decoder of `tokenizer.json`, with other ids for
  the image tokens and without BOS. This mode loads `tokenizer.json` as it is
  and prepends BOS (`src/README.md`, "Tokenizer").
- `encoder_neuron_config` compiles the encoder for one 1024-patch attention
  block (one tile) at encoder TP 8. Without `"tp_size": 8` every rank holds
  the whole vision tower (about 11 GB).
- `--mm-processor-kwargs '{"max_dynamic_patch": 1}'` makes each image one
  448 x 448 tile (256 image tokens) and `--limit-mm-per-prompt` allows one
  image per prompt. The factory refuses an engine in which an image can have
  more tiles than the largest encoder bucket (the checkpoint default is up to
  6 tiles plus a thumbnail tile).
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step; with segmented prefill off, the factory refuses a
  smaller value, because a later chunk would not attend to the earlier ones.
- The bucket lists compile one prefill size and one decode batch size; greedy
  on-device sampling (`all_greedy`), `--no-enable-prefix-caching` and
  `--no-async-scheduling` are the tested settings.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Skywork/Skywork-R1V-38B",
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
        "model": "Skywork/Skywork-R1V-38B",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMAGE"'"}},
            {"type": "text", "text": "Describe this picture."}
        ]}],
        "max_tokens": 512,
        "temperature": 0
    }'
```

### Offline inference with the Python API

With the package installed, `LLM(...)` finds the architecture and the
tokenizer mode. Set the three timeouts above for the first, compiling run:

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="Skywork/Skywork-R1V-38B",
    revision="363f7c8e12c537b1ef468193597f9e58f998eab9",
    trust_remote_code=True,
    tokenizer_mode="skywork_r1v",
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"image": 1},
    mm_processor_kwargs={"max_dynamic_patch": 1},
    additional_config={
        "logical_nc_config": 2,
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
# vLLM expands the <image> placeholder to the image's tokens.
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

Without the install, copy `src/` into your application as a package and,
before you construct `LLM(...)`, call
`ModelRegistry.register_model("SkyworkR1VChatModel", SkyworkR1VChatModel)`
(option 1 in [contrib/README.md](../../README.md)) and
`register_tokenizer_mode("<package>.tokenizer")` of `plugin.py`, with the name
of your package. These registrations reach vLLM's engine-core and worker
processes only through the default `fork` start method; with
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 8, LNC 2)           | Not tested       |

## Example Checkpoints

- <https://huggingface.co/Skywork/Skywork-R1V-38B/tree/363f7c8e12c537b1ef468193597f9e58f998eab9>
  — the checkpoint of the validation report, at the revision that the tests
  pin (BF16, 16 safetensors files, about 77 GB). The model card's license is
  `mit`.

Other `SkyworkR1VChatModel` checkpoints are untested. The factory refuses a
checkpoint outside the geometry listed in `src/README.md`, "Limits".

## Testing

The tests load this folder's code by file location (`test/_local_src.py`), so
they need neither the `pip install` nor the repository root on `sys.path`.
Other contrib models have test files with the same names, so collect one model
per pytest invocation, or pass `--import-mode=importlib`.

`test/integration/test_model.py` builds a vLLM engine at TP 8 and LNC 2 and
validates 16 greedy tokens of two text prompts and one image prompt (a
448 x 448 picture drawn in code: one tile, 256 image tokens) at a 2048-token
model length, batch 1 and 4, against an FP32 and a BF16 CPU reference
(`test/skywork_r1v_reference.py`: the transformers `Qwen2ForCausalLM` with the
checkpoint's `language_model.*` weights and a plain torch transcription of the
vision encoder and `mlp1`). The test asserts `result.passed` of
`multi_prompt_logit_validation` with the template's tolerance map, the prompt
token ids, and the expansion of the image placeholder.

The test reads the checkpoint from `SKYWORK_R1V_CHECKPOINT_PATH` (a local
snapshot of the pinned revision) or downloads the pinned revision (about
77 GB). It registers the architecture and the tokenizer mode in its own
process, so leave `VLLM_WORKER_MULTIPROC_METHOD` unset or `fork`, and run it
in its own pytest process (the forked engine core needs a parent that has not
run multi-threaded torch ops).

```bash
SKYWORK_R1V_CHECKPOINT_PATH=/path/to/Skywork-R1V-38B VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/skywork_r1v/test/integration/test_model.py \
    -v -s --timeout=21600
```

The CPU references of the 38B model run before the engine starts, so the
timeout is long. `--timeout` needs the `pytest-timeout` plugin.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device and no checkpoint download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/skywork_r1v/test/unit -v --timeout=3600
```

They cover the registration and the entry point, the config parse and the
setups that the factory accepts and refuses, the weight loaders and checkpoint
mappings at TP 8, the `skywork_r1v` tokenizer mode on a tiny tokenizer, and a
tiny random checkpoint on 2 CPU ranks (TP 2, encoder TP 2) whose weight
shards, image tokens, prefill (with merged image tokens and padding slots) and
3 decode steps are compared three-way with the FP32 and BF16 references.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` covers the
vision encoder, the image merge and the decoder on the CPU paths of the
kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` | 1 × `trn2.48xlarge` | 2 | 8 (encoder TP 8) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The integration test read a local snapshot of the pinned revision; the server
loaded the Hub id with `--revision`, and the Hub default branch is at that
revision, so both ran the same weights.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` | 42 passed |
| `test_model_accuracy[1-2048]` | TP 8, LNC 2, encoder TP 8, batch 1, model length 2,048; 2 text prompts (7 and 12 tokens with BOS) and 1 image prompt (263 tokens) × 16 greedy tokens | PASSED: 3/3 prompts within every `TOL_MAP` bound, no argmax divergence |
| `test_model_accuracy[4-2048]` | The same, batch 4 | PASSED: 3/3 prompts within every `TOL_MAP` bound, no argmax divergence in any row |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts); one request with all three at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server; a 1,448-token prompt (a synthetic ledger of 46 trade records), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 512 completion tokens (1,960 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

Neuron against the CPU BF16 reference; token = generated token (0 first). In
`[4-2048]` the per-row maxima are the same in all 4 rows:

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0085 at token 13 | 0.0132 at token 14 | 0.0132 at token 14 | 0.0160 at token 13 | none (max 0.0000) |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0090 at token 12 | 0.0090 at token 12 | 0.0090 at token 12 | 0.0106 at token 11 | none (max 0.0000) |
| `[1-2048]` | 3/3, `<image>\nThe picture shows` with the test picture | PASSED | 0.0085 at token 6 | 0.0132 at token 15 | 0.0153 at token 1 | 0.0152 at token 1 | none (max 0.0000) |
| `[4-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0087 at token 14 | 0.0133 at token 14 | 0.0133 at token 14 | 0.0125 at token 14 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0055 at token 3 | 0.0093 at token 8 | 0.0093 at token 8 | 0.0099 at token 3 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 3/3, `<image>\nThe picture shows` with the test picture | PASSED | 0.0109 at token 1 | 0.0130 at token 15 | 0.0130 at token 15 | 0.0133 at token 12 | none in any of the 4 rows (max 0.0000) |

Both cases pass on the per-prompt two-way check (3/3 prompts); the aggregate
`agg_sigma_ratio` is 0.9658 (`[1-2048]`) and 0.9656 (`[4-2048]`) against 1.0,
`agg_bc` is FAIL in both (below 0.99 at generated token 2 only), and
`pp_max_linf_1.5x` is 2/3 (prompt 1 over 1.5x) and `pp_max_l2_1.5x` 3/3 in both.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. Paris is located in the northern part of France. The'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 1: \n        return n \n    else: \n        retur'` |

The long-prompt smoke checks only the lengths and the finish reason; its
completion starts
`' The ledger contains 46 trade records across various depots,'`.

### Model configuration

`SkyworkR1VChatModel` in BF16, at TP 8 and encoder TP 8 with LNC 2 on one
`trn2.48xlarge`: a 2048-token model length with each prompt prefilled in one
step, one 448 x 448 tile per image in one 1024-patch encoder bucket, and
`--tokenizer-mode skywork_r1v`.

### Exceptions

- **Parallelism and hardware.** Only TP 8 and encoder TP 8 at LNC 2 on Trn2
  ran; other TP and encoder TP degrees, encoder data parallelism, LNC 1, Trn3
  and vLLM Neuron versions other than 0.32.0.1.3.0 are untested.
- **Context and batch.** Logit accuracy is checked up to 279 positions (263 +
  16) at batch 1 and 4; the long-prompt smoke reaches 1,960 with no reference
  check. Other batch sizes and contexts above 2,048 tokens (the checkpoint
  allows 131072) are untested.
- **Images.** On device, only one 448 x 448 tile per image and one image per
  prompt ran, in the logit test only; images of more than one tile run in the
  CPU unit tests only. Precomputed image embeddings and the disaggregated
  encoder roles are not supported.
- **Features.** Untested: segmented (chunked) prefill, prefix caching, async
  scheduling, speculative decoding, and non-greedy on-device sampling (the
  checkpoint's `generation_config.json` defaults to `temperature` 0.6 and
  `top_p` 0.95). Not supported: quantization, the FP8 KV cache, LoRA and
  pipeline parallelism.
- **Tokenizer and endpoints.** vLLM's default tokenizer mode is not supported
  for this checkpoint (see Usage). Only `/v1/completions` ran; the
  `/v1/chat/completions` image request and the offline `LLM(...)` example in
  Usage were not run as written.
- **No dataset evaluation** (for example MMMU or MathVista).
