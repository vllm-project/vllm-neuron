# LightOnOCR (LightOnOCR-1B-1025)

Serve `lightonai/LightOnOCR-1B-1025`, an OCR model that reads the text of a
document image, with vLLM on AWS Trainium through the `vllm-neuron` plugin, in
BF16. The model is a Pixtral vision encoder (24 layers), a projector that
merges each 2 x 2 patch window into one image token, and a Qwen3 text decoder
(28 layers, 16 Q heads, 8 KV heads, head_dim 128, QK-norm, tied embeddings). A
request takes an image and a text instruction, or text only, and gives text
out. The implementation is in `src/`, and `src/README.md` describes the
architecture, the image path and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/lightonocr
```

The install adds `src/` as the package `lightonocr_neuron` and a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`LightOnOCRForConditionalGeneration` in every vLLM process. `vllm serve` and
`LLM(...)` then find the architecture with no other setup.

vLLM has its own class for `LightOnOCRForConditionalGeneration`; this
registration replaces it while the package is installed. The factory keeps
vLLM's multimodal processor of that class (the image resize and the expansion
of the image placeholder), so the front end accepts images as before. The
differences from vLLM's class:

- An image must come as pixel data. Precomputed image embeddings
  (`image_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` (below): the vision encoder runs
  as its own compiled graph, one image in one attention block, and writes the
  image tokens into an on-device encoder cache.
- The disaggregated encoder roles (`mm_encoder_only`, `mm_language_model_only`)
  are rejected.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

This is the command of the tested serve run. `--host 127.0.0.1` keeps the
server on the loopback interface.

```bash
vllm serve lightonai/LightOnOCR-1B-1025 \
    --host 127.0.0.1 --port 8000 \
    --revision 7e3e7b0cb83e237e7d237af5a583a002ea632547 \
    --dtype bfloat16 --tensor-parallel-size 8 \
    --max-model-len 4096 --max-num-seqs 4 --max-num-batched-tokens 4096 \
    --no-enable-prefix-caching --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [4096], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"num_encoder_input_buckets": [12288], "encoder_attention_block_size": 12288, "tp_size": 8}}'
```

The model-specific arguments:

- `encoder_neuron_config` (required) compiles the vision encoder at encoder
  TP 8 for one attention block of 12288 patch rows. The processor caps the
  longest image edge at 1540 pixels, so the largest image (110 x 110 = 12100
  patches) fits the block.
- `--max-num-batched-tokens 4096` equals `--max-model-len`, so each prompt
  prefills in one step. Without segmented prefill the factory rejects a smaller
  value, because a later chunk would not see the earlier ones.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `--limit-mm-per-prompt '{"image": 1}'` and greedy on-device sampling are the
  tested settings. The bucket lists compile one prefill size and one decode
  batch size.
- `--revision` pins the config, the tokenizer and the processor. The vLLM
  Neuron weight loader reads the safetensors files of a Hub id from the Hub's
  default branch. To serve the weights of the pinned revision, download that
  revision and pass its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "lightonai/LightOnOCR-1B-1025",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

An OCR request sends the image through `/v1/chat/completions`, here as a
base64 data URL of a local file. The checkpoint's chat template puts the image
placeholder in the prompt:

```bash
IMAGE=$(base64 -w0 page.png)
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "lightonai/LightOnOCR-1B-1025",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMAGE"'"}}
        ]}],
        "max_tokens": 512,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="lightonai/LightOnOCR-1B-1025",
    revision="7e3e7b0cb83e237e7d237af5a583a002ea632547",
    dtype="bfloat16",
    tensor_parallel_size=8,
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
            "num_encoder_input_buckets": [12288],
            "encoder_attention_block_size": 12288,
            "tp_size": 8,
        },
    },
)

# The prompt that the checkpoint's chat template gives for one image. vLLM
# expands the one <|image_pad|> token to the image's tokens.
prompt = (
    "<|im_start|>system<|im_end|>\n<|im_start|>user\n<|image_pad|>"
    "Read the text in the image.<|im_end|>\n<|im_start|>assistant\n"
)
image = Image.open("page.png").convert("RGB")
sampling_params = SamplingParams(temperature=0.0, max_tokens=512)
outputs = llm.generate(
    {"prompt": prompt, "multi_modal_data": {"image": image}}, sampling_params
)
print(outputs[0].outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

## Example Checkpoints

- <https://huggingface.co/lightonai/LightOnOCR-1B-1025/tree/7e3e7b0cb83e237e7d237af5a583a002ea632547>
  — the only checkpoint with recorded runs. The tests pin this revision. The
  model card's license is `apache-2.0`.

Other LightOnOCR checkpoints are untested. The config and the factory reject
a text activation other than SiLU, attention bias, a sliding window, a RoPE
type other than `default`, a projector with bias or an activation other than
GELU, a vision feature layer other than the last, and a quantization other
than BF16 (`src/README.md`, "Limits").

## Testing

The tests read the pinned checkpoint from `LIGHTONOCR_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise. They load this folder's code by file location through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model has a
`test/integration/test_model.py`, so collect one model per pytest invocation,
or pass `--import-mode=importlib`.

The integration test serves the model through vLLM on Neuron at TP 8 and LNC 1
and validates its logits against the HF `LightOnOcrForConditionalGeneration`
reference. It needs 8 NeuronCores of one `trn2.48xlarge`:

```bash
pytest contrib/models/lightonocr/test/integration/test_model.py \
    -v -s --timeout=10800
```

It runs batch 1 and batch 4 at a 4096-token model length, with two prompts of
16 greedy tokens each: an OCR request with a 1176 x 1540 document page drawn
in the test (9240 patches, 2310 image tokens, 2329 prompt tokens), and a short
text prompt. It asserts `result.passed` of `multi_prompt_logit_validation` and
that vLLM expands the image placeholder to the HF processor's token ids.

The test registers the architecture in its own process, so it fails early
unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`. Because vLLM forks
the engine core from the test process, and GNU OpenMP does not survive a fork,
the test process runs torch on one thread (`OMP_NUM_THREADS=1`) and computes
the HF reference in a forked child. Run it in its own pytest process.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device:

- `test_registration.py`: the entry point, `register()`, vLLM's view of the
  factory, and the pinned revision in the tests and this README.
- `test_config.py`: the config of the pinned checkpoint, the rejected
  configurations, the prefill chunking check, and the weight mappings against
  the pinned checkpoint's tensor names.
- `test_vision_preprocessing.py`: the merge-window patch order, the patches,
  the 2D rope, the projector and the attention bounds against HF.
- `test_tiny_model_cpu.py`: a tiny random checkpoint (2 text and 2 vision
  layers with the 1B model's head geometry) at TP 2: the weight shards, the
  image tokens, an OCR prefill and the decode MLP against HF in FP32 and BF16.
- `test_tiny_e2e_cpu.py`: an OCR request with the tiny checkpoint through vLLM
  in CPU mode at TP 1, against HF in FP32 and BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/lightonocr/test/unit -v --timeout=3600
```

This folder has no module tests; `test_tiny_model_cpu.py` covers the vision
encoder, the image merge and the decoder on the CPU paths of the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 (vision encoder TP 8) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `lightonai/LightOnOCR-1B-1025` at the pinned revision. The unit and
integration tests read a local snapshot through `LIGHTONOCR_CHECKPOINT_DIR`;
the server loaded the Hub id with `--revision` (weights from the default
branch, see Usage). The integration test and the server ran with
`VLLM_NEURON_BACKEND=neuron_native`, `NEURON_LOGICAL_NC_CONFIG=1` and the
compile timeouts under Usage. Each worker logged `Neuron HBM: 0.33 GiB used,
11.67 GiB free (trn2, LNC 1)`, and the KV cache budget line gives 12.00 GiB of
HBM per logical NeuronCore, 0.28 GiB of model weights and 0.05 GiB of encoder
cache per rank.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, `LIGHTONOCR_CHECKPOINT_DIR` set | 30 passed, 0 failed, 0 skipped (50.36 s) |
| `test_model_accuracy[1-4096]` | TP 8, LNC 1, batch 1, model length 4,096, one prefill step per prompt, 2 prompts × 16 greedy tokens | PASSED (519.239 s) |
| `test_model_accuracy[4-4096]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (242.411 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/lightonocr`; 3 text prompts, `max_tokens` 32 | passed (3/3 prompts) |
| `vllm serve` long-prompt smoke | The same server; a 2,311-token text prompt, `max_tokens` 512, `ignore_eos` | passed: one prefill step, 512 completion tokens (2,823 of the 4,096 positions), `finish_reason` `length`, 5.5 s |

Engine start, mostly graph compilation: 440.09 s (`[1-4096]`) and 106.53 s
(`[4-4096]`) in the integration test, 110.05 s for the server.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2, the OCR request (the page and `Read the text in the image.`) | PASSED | 0.0079 at token 10 | 0.0079 at token 10 | 0.0079 at token 10 | 0.0102 at token 10 | 0.0000 (none) |
| `[1-4096]` | 2/2, `The color of the sky is` | PASSED | 0.0106 at token 0 | 0.0115 at token 5 | 0.0132 at token 0 | 0.0152 at token 3 | 0.0000 (none) |
| `[4-4096]` | 1/2, the OCR request | PASSED | 0.0079 at token 10 | 0.0079 at token 10 | 0.0079 at token 10 | 0.0102 at token 10 | 0.0000 (none) |
| `[4-4096]` | 2/2, `The color of the sky is` | PASSED | 0.0106 at token 0 | 0.0115 at token 5 | 0.0132 at token 0 | 0.0152 at token 3 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token 0 is the first generated token.
In `[4-4096]` all 4 rows give the same maxima. Both cases pass on the
per-prompt two-way check (2/2 prompts); the informational aggregate checks
fail in both: σ-ratio 1.1010 > 1.0, and `agg_bc` FAIL (lowest cross-prompt
Bhattacharyya coefficient 0.9185, at token 9).

Error against the FP32 reference, max over the 16 generated tokens (batch row
0; the values are the same in both cases):

| Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|
| 1/2, OCR | 0.0093 | 0.0145 | 1.56x | 0.0118 | 0.0142 | 1.20x |
| 2/2, text | 0.0115 | 0.0114 | 0.99x | 0.0081 | 0.0081 | 1.00x |

The test does not assert these per-prompt FP32 checks: `pp_max_l2_1.5x` is
2/2, and `pp_max_linf_1.5x` is 1/2 because the OCR prompt's ratio is 1.56x;
`pp_max_linf_2.0x`, `pp_static_0.03` and `pp_static_0.05` are 2/2.

#### Serve smoke

`/v1/completions`, `temperature` 0, one request per prompt, text only; first
60 characters of each output as a Python string literal. The smoke checks only
that each request returns text.

| Prompt | `max_tokens` | Output |
|---|---|---|
| `The capital of France is` | 32 | `' Paris. The capital of France is Paris. The capital of Franc'` |
| `1, 2, 3, 4, 5,` | 32 | `' 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5'` (the whole output) |
| `def fibonacci(n):` | 32 | `' return n + 1 if n == 0: return n return 1 if n == 1: return'` |
| 2,311-token synthetic ledger of 74 trade records and a request for a report (`ignore_eos`) | 512 | `' The ledger above provides a detailed record of trade record'` |

One request with the 3 short prompts at `max_tokens` 16 returned a prefix of
each output.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `LightOnOCRForConditionalGeneration` |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 1 KV head per rank; 8 of the instance's 128 logical NeuronCores); vision encoder TP 8 (2 heads per rank) |
| Context length | `--max-model-len 4096` (the checkpoint's `max_position_embeddings` is 8192) |
| Vision encoder | One 12288-row attention block per image; images up to 1540 pixels on the longest edge |

### Exceptions

- **Only TP 8 at LNC 1 ran on Neuron.** Other TP degrees, other encoder TP
  degrees, encoder data parallelism and LNC 2 are untested. The CPU unit tests
  run the model components at TP 2 and the tiny end-to-end request at TP 1.
- **Context.** Logits are checked up to 2,345 positions (the 2,329-token OCR
  prompt and 16 generated tokens), at batch 1 and 4. The long-prompt smoke
  reached 2,823 positions with no reference comparison. Contexts above 2,823
  tokens and a `--max-model-len` above 4096 are untested.
- **Images.** More than one image per prompt, and encoder buckets and
  attention blocks other than 12288, are untested; one image size
  (1176 x 1540) ran on Neuron. Precomputed image embeddings and the
  disaggregated encoder roles are not supported.
- **No image request through `vllm serve`.** The serve smokes sent text only,
  and the OCR chat request and the offline example in Usage were not run as
  written. The integration test sends the image through `LLM.generate`, with
  the same TP, LNC, lengths and encoder configuration.
- **Own logit packing.** The integration test packs the logits with
  `_full_vocab_generate_fn` instead of the plugin's
  `create_offline_vllm_generate_fn`, because the model scores 151,936 ids and
  the tokenizer has 151,643 base tokens. The comparison and the tolerance map
  are the plugin's.
- **Not tested:** quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill, decode context-length buckets, LoRA, speculative
  decoding, non-greedy on-device sampling, a dataset accuracy evaluation (OCR
  or text), Trn3, and any vLLM Neuron version other than 0.32.0.1.3.0.
