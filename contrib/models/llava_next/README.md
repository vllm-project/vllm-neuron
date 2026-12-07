# LLaVA-NeXT (llava-v1.6-mistral-7b-hf)

Serve the vision-language model `llava-hf/llava-v1.6-mistral-7b-hf` with vLLM
on AWS Trainium through the `vllm-neuron` plugin, in BF16. A request takes one
image and text, or text only, and returns text. The model is a CLIP
ViT-L/14-336 vision tower (23 of its 24 layers are used), a two-layer GELU
projector and a Mistral-7B text decoder (32 layers, 32 Q heads, 8 KV heads,
full causal attention). An image becomes one base crop and a grid of
336 x 336 crops (anyres). The implementation is in `src/`, and `src/README.md`
describes the architecture, the image path and the kernel paths.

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
registers `LlavaNextForConditionalGeneration` in every vLLM process, so
`vllm serve` and `LLM(...)` find the architecture with no other setup. The
registration replaces vLLM's own class for this architecture while the package
is installed, and keeps its multimodal processor (the anyres preprocessing and
the `<image>` placeholder expansion). The differences from vLLM's class:

- An image must come as pixel data; precomputed image embeddings
  (`image_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` (below): the vision tower runs
  as its own compiled graph and writes the image tokens into an on-device
  encoder cache.
- A prompt prefills in one step: chunked prefill, segmented prefill and prefix
  caching are refused.
- A list of vision feature layers and the disaggregated encoder roles
  (`mm_encoder_only`, `mm_language_model_only`) are not supported.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which takes longer than the default
timeouts of vLLM and the Neuron compiler. The integration test raises them to
these values unless they are set:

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

`--host 127.0.0.1` keeps the server on the loopback interface. TP 16 at LNC 1
uses 16 of the 128 logical NeuronCores of a `trn2.48xlarge`. The
model-specific arguments:

- `encoder_neuron_config` compiles the vision tower for one call of 16 crops:
  a crop has 577 tokens (the class token and 24 x 24 patches), padded to one
  640-row attention block, and the 10240-token bucket gives 16 blocks, one on
  each encoder DP rank. An image needs at most 5 crops (the base crop and a
  2 x 2 grid). The factory rejects an engine without `encoder_neuron_config`,
  an attention block other than 640, a largest bucket that holds fewer than 5
  crops, and `encoder_graph_shapes`. vLLM Neuron 0.32.0.1.3.0 logs
  `num_encoder_input_buckets` and `encoder_attention_block_size` as deprecated
  in favor of `encoder_graph_shapes`, which this model does not accept.
- `--limit-mm-per-prompt '{"image": 1}'`: one image per prompt (at most 2,928
  image tokens), the tested setting.
- `--max-num-batched-tokens 4096` equals `--max-model-len`, so each prompt
  prefills in one step. The factory rejects a smaller value.
- `"logical_nc_config": 1` sets LNC 1, the default of vLLM Neuron 0.32,
  explicitly, because a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size;
  `all_greedy` is the tested sampling setting.
- `--revision` pins the config, the tokenizer and the processor, but the vLLM
  Neuron weight loader downloads the safetensors files of a Hub id from the
  default branch. To serve the weights of the pinned revision, download that
  revision and pass its local directory as the model.

Then send a text request:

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
URL of a local file. The checkpoint's chat template puts the `<image>`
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
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)        | 2.33 and earlier |
| ---------------------- | -------------------------------------- | ---------------- |
| Trn3                   | Not tested                             | Not tested       |
| Trn2                   | Working (TP 16, LNC 1)                 | Not tested       |

## Example Checkpoints

- <https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf/tree/2424fdd47412fccc66d91719126b420e9fbd7065>
  — the only checkpoint with recorded runs, at revision
  `2424fdd47412fccc66d91719126b420e9fbd7065`, which the tests pin. Its model
  card license is `apache-2.0`.

Other LLaVA-NeXT checkpoints (for example the Vicuna, 34B or Llama-3 based
ones) are untested. The config and the factory reject what this
implementation cannot run (`src/README.md`, "Limits"), for example a text
activation other than SiLU, a sliding window, a RoPE type other than
`default`, a checkpoint without `image_newline`, or a quantized checkpoint.

## Testing

The tests load this folder's code by file location through
`test/_local_src.py`, so they need neither the `pip install` nor the
repository root on `sys.path`. They read the pinned checkpoint from
`LLAVA_NEXT_CHECKPOINT_PATH` (a local snapshot of the pinned revision) when it
is set, and from the HuggingFace Hub otherwise. Every contrib model has a
`test/integration/test_model.py`, so collect one model per pytest invocation,
or pass `--import-mode=importlib`.

`test/integration/test_model.py` builds a vLLM engine at TP 16 and LNC 1 and
validates its logits against the HuggingFace
`LlavaNextForConditionalGeneration` reference (FP32, and BF16 teacher-forced)
at a 4096-token model length, batch 1 and batch 4. Its three prompts generate
16 greedy tokens each: `"The color of the sky is"` (7 tokens),
`"A short summary of the history of the printing press:"` (12 tokens), and the
chat turn "Describe the picture in one sentence." with a 640 x 480 picture
drawn in the test (5 crops, 2,340 image tokens, 2,358 prompt tokens). It
asserts `result.passed` of `multi_prompt_logit_validation`, and that vLLM
expands the image placeholder to the HF processor's token ids. The reference
logits go through the plugin's golden cache (`VLLM_NEURON_GOLDEN_CACHE_DIR`).
The model scores 32,064 ids and the tokenizer has 32,000 base tokens, so the
test packs the logits with its own `_full_vocab_generate_fn` instead of the
plugin's `create_offline_vllm_generate_fn`; the comparison and the tolerance
map are the plugin's.

The test registers the architecture in its own process, so it fails early
unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`. Because GNU OpenMP
does not survive a fork, it runs torch on one thread (`OMP_NUM_THREADS=1`) and
computes the HF reference in a forked child; run it in its own pytest process.
It needs 16 logical NeuronCores (LNC 1) of one `trn2.48xlarge`:

```bash
pytest contrib/models/llava_next/test/integration/test_model.py \
    -v -s --timeout=14400
```

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device:

- `test_registration.py`: the entry point, `register()`, vLLM's view of the
  factory (a multimodal model with vLLM's LLaVA-NeXT processor), and the
  pinned revision in the tests and this README.
- `test_config.py`: the config of the pinned checkpoint, the rejected
  configurations, the factory and engine checks, and the weight mappings
  against the tensor names of the pinned checkpoint.
- `test_anyres.py`: for 14 image sizes, the crop grid, the image token count
  and the token order against transformers and the HF processor; the encoder
  cache write indices and the bucket helpers.
- `test_tiny_model_cpu.py`: a tiny random checkpoint (2 text layers, 3 CLIP
  layers) on 2 CPU ranks (TP 2, encoder DP 2, LNC 1): the weight shards, the
  image tokens that `embed_multimodal` writes, and an image prefill and a
  decode step, against HF in FP32 and BF16.
- `test_tiny_e2e_cpu.py`: an image request with the tiny checkpoint through
  vLLM in CPU mode at TP 1, against HF in FP32 and BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/llava_next/test/unit -v --timeout=3600
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision tower, the image merge and the decoder on the CPU paths of the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 (vision tower at encoder TP 1, encoder DP 16) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: the pinned revision `2424fdd47412fccc66d91719126b420e9fbd7065`,
which the tests read from a local snapshot (`LLAVA_NEXT_CHECKPOINT_PATH`) and
the server by Hub id with `--revision` (weights from the default branch, see
Usage).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU of the instance, with `LLAVA_NEXT_CHECKPOINT_PATH` set | 69 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-4096]` | TP 16, LNC 1, BF16, batch 1, model length 4,096, one prefill step per prompt, vision tower at encoder TP 1 and encoder DP 16 with one 10,240-token encoder bucket, 3 prompts (2 text, 1 image) × 16 greedy tokens, on-device greedy sampling | PASSED, per-prompt two-way check 3/3 |
| `test_model_accuracy[4-4096]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, per-prompt two-way check 3/3 in all 4 rows |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/llava_next`; `/v1/completions`, `temperature` 0, `max_tokens` 32, one text request per prompt | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server: a 2,330-token text prompt (a synthetic ledger of 66 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 2,330 prompt tokens in one prefill step, 512 completion tokens (2,842 of the 4,096 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/3, `The color of the sky is` | PASSED | 0.0073 at token 8 | 0.0091 at token 0 | 0.0091 at token 0 | 0.0091 at token 0 | 0.0000 (none) |
| `[1-4096]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0215 at token 1 | 0.0246 at token 1 | 0.0361 at token 1 | 0.0331 at token 1 | 0.0000 (at token 1) |
| `[1-4096]` | 3/3, the image prompt (the picture and `Describe the picture in one sentence.`) | PASSED | 0.0072 at token 3 | 0.0117 at token 13 | 0.0117 at token 13 | 0.0117 at token 13 | 0.0000 (at token 6) |
| `[4-4096]` | 1/3, `The color of the sky is` | PASSED | 0.0073 at token 8 | 0.0091 at token 0 | 0.0091 at token 0 | 0.0091 at token 3 | 0.0000 (none) |
| `[4-4096]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0212 at token 1 | 0.0269 at token 1 | 0.0337 at token 1 | 0.0371 at token 1 | 0.0000 (at token 1, in all 4 rows) |
| `[4-4096]` | 3/3, the image prompt | PASSED | 0.0068 at token 3 | 0.0119 at token 13 | 0.0119 at token 13 | 0.0119 at token 13 | 0.0000 (none) |

Neuron against the CPU BF16 reference over the 16 generated tokens of each
prompt (token 0 is the first; `[4-4096]` has the same maxima in all 4 rows).
Both cases pass on the per-prompt two-way check (3/3 prompts) and on `agg_bc`
(lowest 0.9928 and 0.9909 against 0.99), with `pp_max_linf_1.5x` 2/3 (prompt
2, at its divergent token 1) and `pp_max_l2_1.5x` 3/3; the aggregate σ-ratio
is 1.1401 and 1.1355, above 1.0.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. It is one of the most popular tourist destinations i'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return 0\n    elif n == 1:\n        re'` |

The long-prompt smoke checks lengths and the finish reason only; its
completion starts `' The ledger above provides a detailed record of trade activi'`.

### Model configuration

The architecture class is `LlavaNextForConditionalGeneration` (the
`architectures` field of the checkpoint), run in BF16 (the checkpoint stores
float16). TP 16 at LNC 1 gives each rank 2 Q heads and 1 KV head; the vision
tower runs at encoder TP 1 and encoder DP 16, with one 336 x 336 crop per
640-row attention block and 16 crops per encoder call. The `vllm.general_plugins`
entry point registers the model; it is not in `vllm_neuron/model/registry.py`.

### Exceptions

Not tested or not supported:

- TP other than 16 on Neuron (CPU tests: TP 2 and TP 1, tiny checkpoint), other
  encoder TP or DP degrees, LNC 2, Trn3, and vLLM Neuron other than 0.32.0.1.3.0.
- Logit checks past 16 tokens per prompt (at most 2,374 positions), batch sizes other
  than 1 and 4, context past 2,842 positions, and `--max-model-len` above 4096.
- Image sizes other than 640 x 480 (5 crops) on Neuron, encoder buckets other than
  10240 tokens, more than one image per prompt, and image requests to `vllm serve`.
- Refused: quantization, the FP8 KV cache, prefix caching, chunked or segmented
  prefill, speculative decoding, precomputed image embeddings, disaggregated encoder roles.
- LoRA, non-greedy on-device sampling, dataset evaluation, other LLaVA-NeXT checkpoints,
  and the `/v1/chat/completions` and offline `LLM(...)` examples as written.
