# R-4B (YannQi/R-4B)

This folder serves `YannQi/R-4B`, an image and text model, in BF16 with vLLM
on AWS Trainium through the `vllm-neuron` plugin: a SigLIP vision tower (26
layers), a two-layer projector and a Qwen3-4B text decoder (36 layers, 32 Q
heads, 8 KV heads, QK RMSNorm, default 1D RoPE, LM head tied to the
embedding), with 384 x 384 anyres image crops. A request takes text, or text
with one image, and gives text out. `src/README.md` describes the
architecture, the image path and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/r_vl
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `RForConditionalGeneration` in every vLLM process, so `vllm serve`
and `LLM(...)` need no other setup. It replaces vLLM's own class
(`vllm/model_executor/models/rvl.py`) while the package is installed, and
keeps its multimodal processor (the LLaVA-NeXT anyres processor, which
expands each `<image>` placeholder to the image tokens). The differences from
vLLM's class:

- One image per prompt (`--limit-mm-per-prompt '{"image": 1}'`): with more
  images the checkpoint's model code uses only the base crop of each, which
  vLLM's processor does not model.
- Images only: video input and precomputed image embeddings raise an error.
- The engine needs an `encoder_neuron_config` (below): the vision tower runs
  as its own compiled graph and writes the image tokens into an on-device
  encoder cache.
- BF16 only: the factory refuses quantization, a KV cache dtype other than
  BF16 and the disaggregated encoder roles (`mm_encoder_only`,
  `mm_language_model_only`).

The tested configuration, TP 16 at LNC 1, uses 16 of the 128 logical
NeuronCores of one `trn2.48xlarge`. Each rank holds 2 of the 32 Q heads and 1
of the 8 KV heads, and the whole vision tower and projector, which run at
encoder TP 1 with encoder DP 16 (each rank encodes its share of the crops).

### Serve with the OpenAI-compatible server

The first start compiles the text and encoder graphs, which takes longer than
the default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve YannQi/R-4B \
    --revision 0fbbf22db6867d9ac260d8181ac655fd915c9415 \
    --host 127.0.0.1 --trust-remote-code --dtype bfloat16 \
    --tensor-parallel-size 16 --max-model-len 2048 \
    --max-num-batched-tokens 2048 --max-num-seqs 4 \
    --no-enable-prefix-caching --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"num_encoder_input_buckets": [3840], "encoder_attention_block_size": 768}}'
```

`--host 127.0.0.1` keeps the server on the local machine (port 8000). The
model-specific arguments:

- `--trust-remote-code`: the checkpoint's `model_type` (`R`) is not in
  transformers, so vLLM runs the checkpoint's config class and processors.
  This folder does not use the checkpoint's remote model code.
- `--dtype bfloat16`: `config.json` gives `float32`, but the tensors are BF16.
- `encoder_neuron_config` compiles the vision tower for one 3840-row bucket:
  5 attention blocks of 768 rows, the crops of the largest anyres grid (2 x 2
  and the base crop). A block must be a multiple of 128 rows and hold one
  crop (at least 768). Without `"tp_size"`, the encoder runs at TP 1 with
  encoder DP over the 16 ranks.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step; with segmented prefill off, the factory refuses a
  smaller value.
- `"logical_nc_config": 1` sets LNC 1, the 0.32.0.1.3.0 default, explicitly,
  because a Kubernetes device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size;
  `all_greedy`, no prefix caching and no async scheduling are the tested
  settings.
- `--revision` pins the config, tokenizer and processor, but the vLLM Neuron
  weight loader downloads the safetensors files of a Hub id from the default
  branch; to serve the pinned weights, pass a local snapshot as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "YannQi/R-4B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

An image request sends the image through `/v1/chat/completions`, here as a
base64 data URL of a local 384 x 384 file:

```bash
IMAGE=$(base64 -w0 picture.png)
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "YannQi/R-4B",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMAGE"'"}},
            {"type": "text", "text": "Describe this picture."}
        ]}],
        "max_tokens": 256,
        "temperature": 0
    }'
```

### Offline inference with the Python API

Set the three timeouts above for the first, compiling run:

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="YannQi/R-4B",
    revision="0fbbf22db6867d9ac260d8181ac655fd915c9415",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=16,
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
            "num_encoder_input_buckets": [3840],
            "encoder_attention_block_size": 768,
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=64)
# The checkpoint's chat template for one user turn with one image (it ends the
# generation prompt with <think>). vLLM expands <image> to the image's tokens.
image = Image.open("picture.png").convert("RGB").resize((384, 384))
prompt = (
    "<|im_start|>user\n<image>\nDescribe this picture.<|im_end|>\n"
    "<|im_start|>assistant\n<think>"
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

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("RForConditionalGeneration",
RForConditionalGeneration)` before `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). That registration reaches vLLM's
engine-core and worker processes only through the default `fork` start method.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1`. See the
top-level `README.md` for the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)      | 2.33 and earlier |
| ---------------------- | ------------------------------------ | ---------------- |
| Trn3                   | Not tested                           | Not tested       |
| Trn2                   | Working (TP 16, LNC 1)               | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only; everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/YannQi/R-4B/tree/0fbbf22db6867d9ac260d8181ac655fd915c9415>
  — the checkpoint of the tests, at the revision that they pin,
  `0fbbf22db6867d9ac260d8181ac655fd915c9415` (BF16 tensors, 9.6 GB). The
  model card's license is `apache-2.0`.

Other `RForConditionalGeneration` checkpoints are untested. The config and
the factory refuse: a text activation other than SiLU, an attention bias, a
sliding window, a non-default RoPE or a RoPE scaling; a vision activation
other than the tanh GELU, a projector activation other than the exact GELU or
a projector without bias; a missing `image_newline`, a vision feature layer
other than -1, a feature strategy other than `full`, an aspect ratio mode
other than `anyres` and grid pinpoints that are not whole crops; a TP degree
that does not divide the Q heads, the MLP or the vocabulary, or a KV head
count and TP degree that do not divide each other; an encoder TP degree that
does not divide the vision heads or the vision MLP; quantization, a quantized
checkpoint, a KV cache dtype other than BF16 and the disaggregated encoder
roles; an encoder config with more than one attention block size or a block
that does not hold one crop; and a chunked prefill without segmented prefill.

## Testing

The tests load this folder's code by file location through
`test/_local_src.py`, so they need neither the install nor the repository root
on `sys.path`. They read the checkpoint from `R_VL_CHECKPOINT_PATH` (a local
snapshot of the pinned revision) when it is set, and download the pinned
revision otherwise. Every contrib model names its tests after the template,
so collect one model per pytest invocation, or pass `--import-mode=importlib`.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 16
and LNC 1, model length 2048, batch 1 and batch 4 (each prompt in 4
sequences). Each of its prompts prefills in one step and generates 16 greedy
tokens: `"The color of the sky is"`,
`"A short summary of the history of the printing press:"`, and a chat-template
user turn with a 384 x 384 picture that the test draws (3 crops, 1512 image
tokens) and `"Describe the shapes in the picture."` (1529 prompt tokens). The
reference is the checkpoint's own model code (`modeling_r.py`) on the host
CPU, in FP32 and in BF16. The test asserts `result.passed` of
`multi_prompt_logit_validation` with the template's tolerance map (true when
every prompt passes the two-way check, or the aggregate σ-ratio is at most
1.0, or `agg_bc` passes), and that vLLM expands the image placeholder to the
reference prompt ids.

The test registers the architecture in its own process, so it fails early
unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`. Because GNU OpenMP
does not survive a fork, it runs torch on one thread (`OMP_NUM_THREADS=1`) and
computes the HF reference in a forked child; run it in its own pytest process.
The `--timeout` option needs `pytest-timeout`:

```bash
R_VL_CHECKPOINT_PATH=/path/to/R-4B VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/r_vl/test/integration/test_model.py \
    -v -s --timeout=14400
```

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device. It downloads the config, tokenizer,
processor and remote code files of the pinned revision (unless
`R_VL_CHECKPOINT_PATH` is set), but no weights:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/r_vl/test/unit -v
```

- `test_registration.py` (5 tests) and `test_config.py` (20 tests): the entry
  point and vLLM's view of the factory, the pinned revision and `config.json`,
  each refused config feature, the factory and engine checks, the encoder
  geometry and the RoPE.
- `test_anyres.py` (4 tests) and `test_weight_mapping.py` (2 tests): for 9
  image sizes, the crop grid, packed token order and image token count against
  the checkpoint's model code and vLLM's processor; the weight mappings
  against the checkpoint index and the model parameters.
- `test_tiny_model_cpu.py` (10 tests, at encoder TP 2 and at encoder TP 1
  with encoder DP 2): a tiny random checkpoint on 2 CPU ranks (TP 2) against
  the checkpoint's model class in FP32 and BF16 (weight shards, the image
  tokens of 3- and 5-crop images, an image prefill with 15 decode steps, a
  text prompt, input checks). The image token comparison uses a
  Bhattacharyya floor of 0.98 instead of 0.99: on the tiny checkpoint it
  measures BC 0.9896 (sigma ratio 1.243), because the CPU paths of the tower
  round to BF16 at other points than the HF modules.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision tower, the image merge and the decoder on the CPU paths of the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 (vision tower at encoder TP 1, encoder DP 16) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The tests read a local snapshot of the pinned revision through
`R_VL_CHECKPOINT_PATH`; the server loaded the Hub id with `--revision`
(weights from the default branch, see Usage).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native`, with `R_VL_CHECKPOINT_PATH` set | 41 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 16, LNC 1, batch 1, model length 2,048, vision tower at encoder TP 1 and encoder DP 16 (one 3,840-row bucket of 768-row blocks), 3 prompts (2 text, 1 image) × 16 greedy tokens | PASSED, per-prompt two-way check 3/3 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, per-prompt two-way check 3/3 in all 4 rows |
| `vllm serve` smoke | The serve command under Usage; text only, `/v1/completions`, `temperature` 0, `max_tokens` 32 | passed (3/3 prompts) |
| `vllm serve` long-prompt smoke | The same server; a 1,447-token text prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens in one prefill step, 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0144 at token 6 | 0.0232 at token 8 | 0.0232 at token 8 | 0.0262 at token 13 | 0.0000 (none) |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0101 at token 6 | 0.0248 at token 0 | 0.0248 at token 0 | 0.0248 at token 0 | 0.0000 (none) |
| `[1-2048]` | 3/3, the image prompt (the picture and `Describe the shapes in the picture.`, 1,529 tokens) | PASSED | 0.0160 at token 0 | 0.0160 at token 0 | 0.0166 at token 15 | 0.0166 at token 15 | 0.0000 (at token 0, a tie) |
| `[4-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0149 at token 5 | 0.0221 at token 5 | 0.0245 at token 5 | 0.0478 at token 8 | 0.0000 (none) |
| `[4-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0130 at token 7 | 0.0248 at token 0 | 0.0248 at token 0 | 0.0248 at token 0 | 0.0000 (none) |
| `[4-2048]` | 3/3, the image prompt | PASSED | 0.0160 at token 0 | 0.0160 at token 0 | 0.0160 at token 0 | 0.0161 at token 15 | 0.0000 (at token 0, a tie, in all 4 rows) |

Both cases pass on the per-prompt two-way check against the CPU BF16
reference (3/3 prompts; token 0 is the first generated token, and the 4 rows
of `[4-2048]` have the same maxima). `[1-2048]` also passes on the aggregate
σ-ratio, 0.9908 (≤ 1.0), with `agg_bc` PASS, `pp_max_linf_1.5x` 3/3 and
`pp_max_l2_1.5x` 3/3; `[4-2048]` has an aggregate σ-ratio of 1.0212 (> 1.0),
`agg_bc` FAIL, `pp_max_linf_1.5x` 3/3 and `pp_max_l2_1.5x` 3/3.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. The capital of Germany is Berlin. The capital of Ita'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return []\n    elif n == 1:\n        r'` |

The long-prompt completion starts
`"-\nTo\nOkay, let's tackle this problem. The user wants a detai"`.

### Model configuration

The architecture class is `RForConditionalGeneration`, the `architectures`
field of the checkpoint. The tested configuration is TP 16 at LNC 1 (2 Q
heads and 1 KV head per rank), the vision tower at encoder TP 1 with encoder
DP 16 (one 384 x 384 crop per 768-row attention block, one bucket of 5
blocks), and `--max-model-len 2048`.

### Exceptions

- **One setup:** TP 16 at LNC 1 (encoder TP 1, DP 16) on one `trn2.48xlarge`, batch 1 and 4,
  vLLM Neuron 0.32.0.1.3.0. Other TP, encoder TP or DP and LNC values, more nodes, Trn3 and other
  plugin versions are untested; TP 2 runs only in the CPU unit tests, on a tiny random checkpoint.
- **Context:** logits are checked up to 1,545 positions (16 generated tokens per prompt); the
  long-prompt smoke checks only the token counts and the finish reason. Contexts above its 1,959
  positions and a `--max-model-len` above 2048 (the config allows 40,960) are untested.
- **Images:** one 384 x 384 image (3 crops) on Neuron; other sizes ran only in the CPU tests. Other
  encoder buckets, block sizes and `encoder_graph_shapes`, an image request through `vllm serve`,
  and the chat and offline `LLM(...)` examples as written are untested.
- **Not supported:** more than one image per prompt, video and precomputed image embeddings. The
  factory refuses quantization, the FP8 KV cache, the disaggregated encoder roles and a chunked
  prefill without segmented prefill.
- **Untested features:** segmented prefill, prefix caching, LoRA, speculative decoding, pipeline
  parallelism, non-greedy sampling and asynchronous scheduling.
- **Not measured:** dataset accuracy (for example MMMU), performance, and other checkpoints of the
  architecture.
