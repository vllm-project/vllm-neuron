# LightOnOCR (LightOnOCR-1B-1025)

This folder serves LightOnOCR with vLLM on AWS Trainium through the
`vllm-neuron` plugin: `lightonai/LightOnOCR-1B-1025`, an OCR model that reads
the text of a document image, in BF16. The model is a Pixtral vision encoder
(24 layers), a projector that merges each 2 x 2 patch window into one image
token, and a Qwen3 text decoder (28 layers, 16 Q heads, 8 KV heads, head_dim
128, QK-norm, tied embeddings). A request takes an image and a text
instruction, or text only, and gives text out. `src/README.md` describes the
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

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `LightOnOCRForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `LightOnOCRForConditionalGeneration`. This
registration replaces it while the package is installed. The factory keeps
vLLM's multimodal processor of that class (the image resize and the expansion
of the image placeholder) and declares vLLM's multimodal interface, so the
front end accepts images as before. The differences from vLLM's class:

- An image must come as pixel data. Precomputed image embeddings
  (`image_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` (below): the vision encoder runs
  as its own compiled graph, one image in one attention block, and writes the
  image tokens into an on-device encoder cache.
- The disaggregated encoder roles (`mm_encoder_only`, `mm_language_model_only`)
  are rejected.

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 1 on one `trn2.48xlarge`: 8 logical NeuronCores (8
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. The text decoder's 16 Q heads and 8 KV heads give each rank 2 Q heads
and 1 KV head; the vision encoder's 16 heads give each rank 2 heads. The BF16
weights (about 2.3 GB) take about 0.3 GB of the 12 GiB of HBM of each rank.
The model length is 4096 tokens (the checkpoint's `max_position_embeddings`
is 8192), and each prompt prefills in one step. The integration test checks
the logits up to a context of 2,345 tokens (a 2,329-token OCR prompt and 16
generated tokens). The long-prompt serve smoke of the validation report
reached 2,823 tokens (a 2,311-token text prompt and 512 generated tokens)
with no reference comparison. Longer contexts are untested.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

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

- `encoder_neuron_config` compiles the vision encoder for one attention block
  of 12288 patch rows, at encoder TP 8. The processor resizes an image so that
  its longest edge is at most 1540 pixels, so the largest image has
  110 x 110 = 12100 patches and fits the block. The factory rejects an engine
  without `encoder_neuron_config`.
- `--limit-mm-per-prompt '{"image": 1}'` is the tested setting: one image per
  prompt.
- `--max-num-batched-tokens 4096` equals `--max-model-len`, so each prompt
  prefills in one step and segmented prefill stays off. The factory rejects a
  `--max-num-batched-tokens` smaller than `--max-model-len` when segmented
  prefill is off, because a later chunk would not see the earlier ones.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `"on_device_sampling_config": {"all_greedy": true}` makes on-device
  sampling greedy, the tested setting. Non-greedy sampling is untested.
- `--no-async-scheduling` and `--dtype bfloat16` are the settings of the
  integration test.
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
        "model": "lightonai/LightOnOCR-1B-1025",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

An OCR request sends the image through `/v1/chat/completions`, here as a
base64 data URL of a local file. The chat template of the checkpoint puts the
image placeholder in the prompt:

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
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/lightonai/LightOnOCR-1B-1025/tree/7e3e7b0cb83e237e7d237af5a583a002ea632547>
  — the checkpoint that the tests use, at revision
  `7e3e7b0cb83e237e7d237af5a583a002ea632547`, which the tests pin. The model
  card's license is `apache-2.0`.

Other LightOnOCR checkpoints are untested. The config and the factory reject
a text activation other than SiLU, attention bias, a sliding window, a RoPE
type other than `default`, a projector with bias or an activation other than
GELU, a vision feature layer other than the last, a quantization other than
BF16, a missing `encoder_neuron_config`, the disaggregated encoder roles, an
encoder attention block that is not a multiple of 128 or is smaller than a
bucket, and a chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `LIGHTONOCR_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 1 and validates its logits against the HF
`LightOnOcrForConditionalGeneration` reference, with two prompts at a
4096-token model length, batch 1 and batch 4: an OCR request with a
1176 x 1540 document page drawn in the test (9240 patches, 2310 image tokens,
2329 prompt tokens), and a short text prompt. Each prompt generates 16
greedy tokens. The test asserts `result.passed` of
`multi_prompt_logit_validation`, and it checks that vLLM expands the image
placeholder to the HF processor's token ids. It needs 8 NeuronCores of one
`trn2.48xlarge`. The test registers the architecture in its own process and
fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.

vLLM forks the engine core from the test process, and a forked process hangs
in its first multi-threaded torch op once its parent has run one (torch's CPU
threads use GNU OpenMP, which does not survive a fork). The engine core runs
such an op at startup, when it processes a dummy image of the largest size.
So the test process runs torch on one thread with `OMP_NUM_THREADS=1`, and the
HF reference runs in a forked child on all threads. Run the integration test
in its own pytest process:

```bash
pytest contrib/models/lightonocr/test/integration/test_model.py \
    -v -s --timeout=10800
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory (a multimodal text generation model
  with vLLM's LightOnOCR processor), and the pinned revision in the tests and
  this README.
- `test_config.py`: the config of the pinned checkpoint from each config form,
  the rejected configurations, the prefill chunking check, and the weight
  mappings against the tensor names of the pinned checkpoint.
- `test_vision_preprocessing.py`: on the test page, the merge-window patch
  order, the patches against the HF patch convolution, the 2D rope against HF
  Pixtral, the projector against the HF projector, and the attention bounds.
- `test_tiny_model_cpu.py`: a tiny random checkpoint (2 text layers and 2
  vision layers with the head geometry of the 1B model) on 2 CPU ranks
  (TP 2). The shards of the production `load_weights` put back together give
  the checkpoint; `embed_multimodal` writes image tokens that match the HF
  vision tower and projector; an OCR prefill with the merged image tokens and
  padding slots gives the HF logits; the decode MLP matches HF. The
  comparisons are three-way (FP32 HF, BF16 HF, the model).
- `test_tiny_e2e_cpu.py`: an OCR request with the tiny checkpoint through
  vLLM in CPU mode at TP 1, from the front end's processor to the on-device
  encoder cache and the decode steps, against HF in FP32 and BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/lightonocr/test/unit -v --timeout=3600
```

On vLLM Neuron 0.32.0.1.3.0, on the host CPU of a `trn2.48xlarge` with
`LIGHTONOCR_CHECKPOINT_DIR` set: 30 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision encoder, the image merge and the decoder on the CPU paths of the
kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code and tests in this
folder on one `trn2.48xlarge`, at TP 8 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 (vision encoder TP 8) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [lightonai/LightOnOCR-1B-1025](https://huggingface.co/lightonai/LightOnOCR-1B-1025/tree/7e3e7b0cb83e237e7d237af5a583a002ea632547)
at revision `7e3e7b0cb83e237e7d237af5a583a002ea632547`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `LIGHTONOCR_CHECKPOINT_DIR`. The server loaded the model by
its Hub id with `--revision`, so its config, tokenizer and processor came from
the pinned revision; its weight loader resolves the safetensors files of a Hub
id on the default branch (see Usage), and the log does not show their
revision.

The integration test and the server ran with
`VLLM_NEURON_BACKEND=neuron_native`, `NEURON_LOGICAL_NC_CONFIG=1`,
`VLLM_ENGINE_READY_TIMEOUT_S=5400`, `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`
and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600` in the environment, and with
`"logical_nc_config": 1`. `neuron-ls` on the instance reported a
`logical-neuroncore-config` of 2; each worker logged `Neuron HBM: 0.33 GiB
used, 11.67 GiB free (trn2, LNC 1)`, and the KV cache budget line gives
12.00 GiB of HBM per logical NeuronCore, 0.28 GiB of model weights and
0.05 GiB of encoder cache per rank. TP 8 uses 8 of the 128 logical
NeuronCores of the instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (no `VLLM_NEURON_BACKEND`, so the default `neuron_native` route), with `LIGHTONOCR_CHECKPOINT_DIR` set | 30 passed, 0 failed, 0 skipped (50.36 s), including the tiny-checkpoint OCR request through vLLM in CPU mode, `test_ocr_request_matches_hf` (34.00 s) |
| `test_model_accuracy[1-4096]` | TP 8, LNC 1, BF16, batch 1, model length 4,096, one prefill step per prompt (`max_num_batched_tokens` 4,096, segmented prefill off), vision encoder TP 8 in one 12,288-row attention block, 2 prompts × 16 greedy tokens (the OCR request with the 1176 x 1540 page, 2,310 image tokens and 2,329 prompt tokens, and `The color of the sky is`), on-device greedy sampling | PASSED (519.239 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Aggregate σ-ratio 1.1010 > 1.0 and `agg_bc` FAIL |
| `test_model_accuracy[4-4096]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (242.411 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound in all 4 rows, no argmax divergence. Aggregate σ-ratio 1.1010 > 1.0 and `agg_bc` FAIL |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/lightonocr`, which adds the `lightonocr_neuron.plugin:register` entry point to `vllm.general_plugins` | passed (3/3 prompts), text only, 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 2,311-token text prompt (a synthetic ledger of 74 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 2,311 prompt tokens in one prefill step; 512 completion tokens (2,823 of the 4,096 positions), `finish_reason` `length`, 5.5 s |

The integration test took 762.56 s for both cases, including the HuggingFace
reference (computed once, in 17.65 s, then read from the cache) and the
engine start of each case, mostly graph compilation (440.09 s and 106.53 s).
The server's engine start took 110.05 s (compilation 108.81 s). Each engine
logged `encoder_cache_num_blocks=2`, derived from the scheduler's encoder
cache size of 4096 merged tokens (1 block and 1 scratch block). The model
owns one block per image (`src/README.md`), so the encoder cache holds the
tokens of one image at a time.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`' The ledger above provides a detailed record of trade record'`; the
completion describes the ledger in general terms, and its last 200
characters repeat one sentence
(`The ledger is presented in a way that is both informative and informative, making`).

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2, the OCR request (the page and `Read the text in the image.`) | PASSED | 0.0079 at token 10 | 0.0079 at token 10 | 0.0079 at token 10 | 0.0102 at token 10 | 0.0000 (none) |
| `[1-4096]` | 2/2, `The color of the sky is` | PASSED | 0.0106 at token 0 | 0.0115 at token 5 | 0.0132 at token 0 | 0.0152 at token 3 | 0.0000 (none) |
| `[4-4096]` | 1/2, the OCR request | PASSED | 0.0079 at token 10 | 0.0079 at token 10 | 0.0079 at token 10 | 0.0102 at token 10 | 0.0000 (none) |
| `[4-4096]` | 2/2, `The color of the sky is` | PASSED | 0.0106 at token 0 | 0.0115 at token 5 | 0.0132 at token 0 | 0.0152 at token 3 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed: 16 per prompt in
`[1-4096]` and 64 per prompt (16 in each of 4 batch rows) in `[4-4096]`. In
`[4-4096]` the per-row maxima are the same in all 4 rows, and every value
that the log prints for `[4-4096]` equals the one for `[1-4096]`. Before it
compares, the validator removes a constant shift from the logits; the largest
shift was 0.022365 (prompt 1) and 0.027560 (prompt 2) in both cases. No
generated token of either prompt has an argmax divergence.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio is 1.1010 (> 1.0) in both
cases, and `agg_bc` is FAIL in both: the cross-prompt Bhattacharyya
coefficient is below 0.99 at generated tokens 2, 3, 4, 5, 6, 8, 9, 10 and 15
(lowest 0.9185, at token 9). So both cases passed on the per-prompt check
alone. Of the validation result, the test asserts only `result.passed`; it
also asserts that vLLM's prompt ids are the HF prompt ids. It does not assert
the per-prompt FP32 checks, which the log prints for information:
`pp_max_l2_1.5x` is 2/2 and `pp_max_linf_1.5x` is 1/2 in both cases (below).

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-4096]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2 | 0.0093 | 0.0145 | 1.56x | 0.0118 | 0.0142 | 1.20x |
| `[1-4096]` | 2/2 | 0.0115 | 0.0114 | 0.99x | 0.0081 | 0.0081 | 1.00x |
| `[4-4096]` | 1/2 | 0.0093 | 0.0145 | 1.56x | 0.0118 | 0.0142 | 1.20x |
| `[4-4096]` | 2/2 | 0.0115 | 0.0114 | 0.99x | 0.0081 | 0.0081 | 1.00x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. For
L2 it holds for both prompts. For L-inf it fails for the OCR prompt: its
largest Neuron error (0.0145, at generated token 9) is 1.56x the largest
CPU BF16 error (0.0093, at generated token 8). The same check at 2.0x
(`pp_max_linf_2.0x`) is 2/2, and the static per-prompt checks
`pp_static_0.03` and `pp_static_0.05` (largest Neuron L-inf below 0.03 and
0.05) are 2/2.

Token by token, the largest L-inf ratio is 1.78x and the largest L2 ratio is
2.14x, both at the OCR prompt's generated token 9; for the text prompt they
are 1.09x and 1.21x, both at token 9. The values are the same in both cases.
The per-token checks that the log prints for information are
`pp_tok_linf_1.5x` 1/2, `pp_tok_l2_1.5x` 1/2, `pp_tok_linf_2.0x` 2/2 and
`pp_tok_l2_2.0x` 1/2, in both cases. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt,
text only; first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of France is Paris. The capital of Franc'` |
| `1, 2, 3, 4, 5,` | `' 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5'` (the whole output) |
| `def fibonacci(n):` | `' return n + 1 if n == 0: return n return 1 if n == 1: return'` |

The first output repeats `The capital of France is Paris.` up to the token
limit, the second repeats ` 5,`, and the third continues with more `if` and
`return` clauses on one line. The smoke checks only that each request returns
text; it compares no output with a reference. The text prompt of the logit
test is the accuracy check of the text path.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `LightOnOCRForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Pixtral vision encoder, projector and Qwen3 text decoder, BF16 |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 1 KV head per rank); vision encoder TP 8 |
| Context length | `--max-model-len 4096`; the logit test checks up to 2,345 positions (the 2,329-token OCR prompt and 16 generated tokens, plus a short text prompt); the long-prompt serve smoke reached 2,823 positions with no reference comparison; contexts above 2,823 tokens are untested |
| Prefill | One step per prompt (segmented prefill off) |
| Vision encoder | One 12288-row attention block per image; images up to 1540 pixels on the longest edge |
| Registration | `pip install -e contrib/models/lightonocr` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 4096`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- Only TP 8 at LNC 1 on one `trn2.48xlarge` ran on Neuron. Other TP
  degrees, other encoder TP degrees, encoder data parallelism and LNC 2 are
  untested. The CPU unit tests run the model components at TP 2 and the tiny
  end-to-end request at TP 1, on a tiny random-weight checkpoint.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Logit accuracy is checked up to 2,345 positions (the 2,329-token OCR prompt
  and 16 generated tokens), for the first 16 generated tokens of each prompt,
  and at batch sizes 1 and 4 only. The long-prompt serve smoke reached 2,823
  positions (a 2,311-token text prompt and 512 generated tokens) with no
  reference comparison. Contexts above 2,823 tokens, and a `--max-model-len`
  above 4096 (up to the checkpoint's 8192), are untested.
- Encoder buckets and attention blocks other than 12288 are untested. The
  integration test runs one image size (1176 x 1540); the CPU tests run
  392 x 504 with the tiny checkpoint.
- More than one image in one prompt is untested. Precomputed image embeddings
  and the disaggregated encoder roles are not supported.
- No image request went through `vllm serve`: the serve smokes sent text
  prompts only. The OCR request through `/v1/chat/completions` and the
  offline `LLM(...)` example in Usage were not run as written. The
  integration test builds its engine with the same TP, LNC, lengths, buckets
  and encoder config, but from a local copy of the pinned revision, with the
  logit-validation arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`),
  one decode batch bucket per case and its own registration, and sends the
  image through `LLM.generate`.
- The integration test packs the logits with its own
  `_full_vocab_generate_fn` instead of the plugin's
  `create_offline_vllm_generate_fn`, because the model scores 151,936 ids and
  the tokenizer has 151,643 base tokens; see the function's docstring. The
  comparison and the tolerance map are the plugin's.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill, decode context-length buckets, LoRA, speculative
  decoding, non-greedy on-device sampling, and a dataset accuracy evaluation
  (OCR or text).
- Other LightOnOCR checkpoints are untested.
