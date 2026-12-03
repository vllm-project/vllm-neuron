# Idefics3 (Idefics3-8B-Llama3)

Serve `HuggingFaceM4/Idefics3-8B-Llama3` in BF16 with vLLM on AWS Trainium
through the `vllm-neuron` plugin. The model is a SigLIP vision encoder (27
layers, 364 x 364 tiles of 14 x 14 patches), a pixel-shuffle connector (scale
factor 2, one projection to the text width) and a Llama 3 text decoder (32
layers, 32 Q heads and 8 KV heads of dimension 128, `llama3` RoPE scaling). A
request takes one image and text, or text only, and returns text.
`src/README.md` describes the architecture, the image path and the kernels.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/idefics3
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Idefics3ForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process. `vllm serve` and
`LLM(...)` then find the architecture with no other setup.

vLLM has its own class for this architecture, and the registration replaces it
while the package is installed. The factory keeps vLLM's Idefics3 multimodal
processor (the checkpoint's image processor and the expansion of `<image>`
into the tile tokens), so the front end accepts images as before. The
differences from vLLM's class:

- An image must come as pixel data; precomputed `image_embeds` raise an error.
- Each tile must be a full 364 x 364 tile, as the checkpoint's image processor
  gives for one image per prompt. A tile with a partial pixel mask raises an
  error.
- The engine needs an `encoder_neuron_config` (below): the vision encoder runs
  as its own compiled graph on a bucket of tiles and writes the image tokens
  into an on-device encoder cache.
- The disaggregated encoder roles (`mm_encoder_only`,
  `mm_language_model_only`) and LoRA are not supported.

The tested configuration is TP 16 at LNC 2 on one `trn2.48xlarge` (16 of the
64 logical NeuronCores). Each text rank holds 2 Q heads and 1 KV head, which 2
ranks share; the vision encoder runs at encoder TP 4 x encoder DP 4 on the
same 16 ranks. Each rank holds 1.21 GiB of the BF16 weights (about 17 GB in
total) in its 24 GiB of HBM.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs. The integration test and the
validation run use these timeouts:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve HuggingFaceM4/Idefics3-8B-Llama3 \
    --host 127.0.0.1 --port 8000 \
    --revision fddb4ff79181e55a994674777e06cd5456ce3dc3 \
    --dtype bfloat16 --tensor-parallel-size 16 \
    --max-model-len 2048 --max-num-batched-tokens 2048 --max-num-seqs 4 \
    --no-enable-prefix-caching --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --mm-processor-kwargs '{"size": {"longest_edge": 728}}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"num_encoder_input_buckets": [5408], "encoder_attention_block_size": 676, "tp_size": 4, "dp_size": 4}}'
```

The model-specific arguments:

- `encoder_neuron_config` compiles the vision encoder for one bucket of 5408
  patches (8 tiles of 676 patches), one tile per attention block, at encoder
  TP 4 x encoder DP 4. The factory rejects an engine without
  `num_encoder_input_buckets`, an attention block size other than 676, and a
  bucket smaller than one tile. vLLM Neuron 0.32 sizes the encoder-cache
  blocks of this model at `encoder_attention_block_size` rows (676), so a
  5-tile image (845 tokens) takes 2 blocks.
- `--mm-processor-kwargs '{"size": {"longest_edge": 728}}'` resizes each image
  to a longest edge of 728 pixels, which gives at most 2 x 2 tiles plus one
  global tile (5 tiles, 845 image tokens) and fits the 8-tile bucket. The
  checkpoint's default of 1456 gives up to 17 tiles and is untested.
- `--limit-mm-per-prompt '{"image": 1}'`: one image per prompt.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. With segmented prefill off, the factory rejects a
  smaller value, because a later chunk would not see the earlier ones.
- `"logical_nc_config": 2` sets LNC 2; vLLM Neuron 0.32 defaults to LNC 1.
- The bucket lists compile one prefill size and one decode batch size, and
  `on_device_sampling_config` makes sampling greedy. Non-greedy sampling is
  untested.
- `--revision` pins the config, tokenizer and processor files. To serve the
  weights of the pinned revision for certain, download that revision and pass
  its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "HuggingFaceM4/Idefics3-8B-Llama3",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="HuggingFaceM4/Idefics3-8B-Llama3",
    revision="fddb4ff79181e55a994674777e06cd5456ce3dc3",
    dtype="bfloat16",
    tensor_parallel_size=16,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"image": 1},
    mm_processor_kwargs={"size": {"longest_edge": 728}},
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
        "encoder_neuron_config": {
            "num_encoder_input_buckets": [5408],
            "encoder_attention_block_size": 676,
            "tp_size": 4,
            "dp_size": 4,
        },
    },
)

# The chat prompt of the checkpoint for one image. vLLM expands <image> to the
# image's tile tokens.
prompt = "<|begin_of_text|>User:<image>What is shown in this image?<end_of_utterance>\nAssistant:"
image = Image.open("photo.jpg").convert("RGB")
sampling_params = SamplingParams(temperature=0.0, max_tokens=128)
outputs = llm.generate(
    {"prompt": prompt, "multi_modal_data": {"image": image}}, sampling_params
)
print(outputs[0].outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)        | 2.33 and earlier |
| ---------------------- | -------------------------------------- | ---------------- |
| Trn3                   | Not tested                             | Not tested       |
| Trn2                   | Working (TP 16, LNC 2)                 | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only; everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/HuggingFaceM4/Idefics3-8B-Llama3/tree/fddb4ff79181e55a994674777e06cd5456ce3dc3>
  — the checkpoint of the tests, which pin revision
  `fddb4ff79181e55a994674777e06cd5456ce3dc3`. License `apache-2.0`.

Other `Idefics3ForConditionalGeneration` checkpoints are untested; for
example, `ibm-granite/granite-docling-258M` has 9 Q heads, which TP 16 does
not divide. The config and the factory reject a text RoPE type other than
`default` or `llama3`, attention or MLP bias, a text activation other than
SiLU, a vision activation other than `gelu_pytorch_tanh`, a tile size that is
not a multiple of the patch size, a quantization other than BF16, a KV cache
dtype other than BF16 and `encoder_graph_shapes`.

## Testing

The tests load this folder's code by file location through
`test/_local_src.py`, so they need no particular working directory. Every
contrib model has a `test/integration/test_model.py`, so collect one model per
pytest invocation or pass `--import-mode=importlib`. The tests read the
checkpoint from `IDEFICS3_CHECKPOINT_DIR` (a local snapshot of the pinned
revision) when it is set, and from the HuggingFace Hub otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 16
and LNC 2 and validates its logits against the `transformers`
`Idefics3ForConditionalGeneration` on the host CPU, at batch 1 and batch 4
with a 2048-token model length. It runs three prompts with 16 greedy tokens
each: `"The color of the sky is"`,
`"A short summary of the history of the printing press:"`, and an image
request with a 728 x 728 image drawn in the test (5 tiles, 845 image tokens,
904 prompt tokens). Both reference passes compute the vision patch position
coordinates in FP32 (see `test/idefics3_reference.py`). The test asserts
`result.passed` of `multi_prompt_logit_validation` and checks that vLLM
expands the image placeholder to the HF processor's token ids.

The test registers the architecture in its own process, so it fails early
unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`. It runs torch on one
thread (`OMP_NUM_THREADS=1`) and computes the HF reference in a forked child,
because a process forked after a multi-threaded torch op hangs in GNU OpenMP.
Run it in its own pytest process:

```bash
VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/idefics3/test/integration/test_model.py \
    -v -s --timeout=14400
```

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device and reads only the config, tokenizer and
processor files of the checkpoint:

- `test_registration.py`: the entry point, a lazy and repeatable `register()`,
  a plugin import that loads no vLLM code, vLLM's view of the factory, and the
  pinned revision in the tests and this README.
- `test_config.py`: the config parse, the `llama3` RoPE against
  `transformers` up to position 131071, the rejected configurations, the
  encoder budget and cache layout (the 676-row block that vLLM Neuron gives
  this model, and the image cache rows against the model runner's read at six
  block sizes from 1 to 1000), and the expansion of the test image against
  the HF processor's token ids.
- `test_reference.py`: the reference's FP32 patch positions equal the
  `transformers` FP32 ones, and the `transformers` BF16 path moves the
  positions of a full tile.
- `test_tiny_model_cpu.py`: a tiny random checkpoint (2 text layers, 2 SigLIP
  layers of the 364 x 364 tile geometry) on 4 CPU ranks (TP 4, encoder TP 2 x
  encoder DP 2), with the NKI kernels in the NKI CPU simulator. It checks that
  the weight shards reconstruct the checkpoint, and compares the image tokens
  (in 676-row cache blocks), an image prefill and two decode steps at batch 3
  with the FP32 and BF16 references.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/idefics3/test/unit -v --timeout=3600
```

There are no module tests; `test_tiny_model_cpu.py` covers the vision
encoder, the image merge and the decoder on the NKI CPU simulator.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 16 (vision encoder TP 4 x encoder DP 4) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The tests read a local snapshot of the pinned revision
`fddb4ff79181e55a994674777e06cd5456ce3dc3` through `IDEFICS3_CHECKPOINT_DIR`,
and the server loaded the Hub id with that `--revision`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, on the host CPU of the instance | 38 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 16, LNC 2, batch 1, model length 2,048, one prefill step per prompt; 2 text prompts and the 904-token image prompt (5 tiles in the 8-tile encoder bucket), 16 greedy tokens each | PASSED, 3/3 prompts (16 of 16 tokens each) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, 3/3 prompts (64 of 64 tokens each) |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, 3 text prompts | passed (3/3 prompts, 32 completion tokens each) |
| `vllm serve` long-prompt smoke | The same server; a 1,454-token text prompt, `max_tokens` 512, `ignore_eos` | passed: 512 completion tokens (1,966 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]`, `[4-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0084 at token 3 | 0.0084 at token 3 | 0.0087 at token 0 | 0.0109 at token 14 | 0.0000 (none) |
| `[1-2048]`, `[4-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0068 at token 14 | 0.0094 at token 0 | 0.0094 at token 12 | 0.0097 at token 12 | 0.0000 (none) |
| `[1-2048]`, `[4-2048]` | 3/3, the image prompt (904 tokens, `Describe the shapes in the picture.`) | PASSED | 0.0116 at token 1 | 0.0150 at token 6 | 0.0194 at token 0 | 0.0286 at token 0 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token 0 is the first generated token.
Both cases pass on the per-prompt two-way check (3/3 prompts); `agg_bc` fails,
`pp_max_linf_1.5x` is 3/3 and `pp_max_l2_1.5x` 2/3 in each case, and the
aggregate σ-ratio is 0.9832 (≤ 1.0).

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. It is located in the northern part of the country, o'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 0: \n        return [] \n    elif n == 1: \n     '` |

The long-prompt smoke (a synthetic ledger of 54 trade records and a request for
a report) began `' \n\n**Depot in Quito:**\n- On day 126, the depot in Quito weig'`.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `Idefics3ForConditionalGeneration` (the `architectures` field of the checkpoint), BF16 |
| Parallelism | TP 16 at LNC 2 (2 Q heads and 1 KV head per rank); vision encoder TP 4 x encoder DP 4 on the same 16 ranks (4 heads per rank) |
| Context length | `--max-model-len 2048`, one prefill step per prompt (segmented prefill off) |
| Vision encoder | One bucket of 8 tiles (5408 patches) per encoder call, one tile per attention block; images resized to a longest edge of 728 pixels (at most 5 tiles) |

### Exceptions

- **One setup:** TP 16 at LNC 2 (encoder TP 4 x DP 4) on vLLM Neuron 0.32.0.1.3.0.
  Other TP degrees, encoder layouts, LNC 1, Trn3 and plugin versions are untested.
- **Context:** logits are checked up to 920 positions, generation up to 1,966.
  Longer contexts and `--max-model-len` above 2048 (up to 131072) are untested.
- **Images:** one size (728 x 728, 5 tiles) in the integration test. Other sizes or
  `longest_edge` values, several images, and images through `vllm serve` are untested.
- **Offline example:** not run as written; the integration test's engine has the
  same TP, LNC, lengths, buckets, processor resize and encoder config.
- **Not supported:** `image_embeds`, partial tiles, disaggregated encoder roles,
  LoRA, quantization, the FP8 KV cache and speculative decoding.
- **Not tested:** prefix caching, segmented (chunked) prefill, non-greedy sampling,
  a dataset accuracy evaluation and other Idefics3 checkpoints.
