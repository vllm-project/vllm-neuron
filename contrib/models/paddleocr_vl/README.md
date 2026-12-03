# PaddleOCR-VL (PaddleOCR-VL-1.6)

This folder serves PaddleOCR-VL with vLLM on AWS Trainium through the
`vllm-neuron` plugin: `PaddlePaddle/PaddleOCR-VL-1.6`, a document OCR
vision-language model, in BF16. The model is a SigLIP-style NaViT vision
encoder (27 layers), a projector that merges each 2 x 2 patch window into one
image token, and an ERNIE-4.5 style text decoder (18 layers, 16 Q heads, 2 KV
heads, head_dim 128, 3D M-RoPE, a separate LM head). A request takes an image
and a task prompt such as `OCR:`, or text only, and gives text out.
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
pip install -e contrib/models/paddleocr_vl
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `PaddleOCRVLForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `PaddleOCRVLForConditionalGeneration`. This
registration replaces it while the package is installed. The factory keeps
vLLM's multimodal processor of that class (the image resize and the expansion
of the image placeholder) and declares vLLM's multimodal interface, so the
front end accepts images as before. The differences from vLLM's class:

- The engine needs an `encoder_neuron_config` (below): the vision encoder runs
  as its own compiled graph, one image in one attention block, and writes the
  image tokens into an on-device encoder cache. An image with more patches
  than the block raises an error, so `max_pixels` must keep each image within
  the block.
- The disaggregated encoder roles (`mm_encoder_only`, `mm_language_model_only`)
  and speculative decoding are rejected.

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 1 on one `trn2.48xlarge`: 8 logical NeuronCores (8
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. The text decoder's 16 Q heads and 2 KV heads give each rank 2 Q heads
and 1 KV head (each KV head on 4 ranks). The vision encoder runs at encoder
data parallelism 8: each rank encodes one 1024-row attention block with all 16
heads. Of the 12 GiB of HBM of each rank, the BF16 weights take about 1.0 GB:
one eighth of the text decoder (0.93 GB in all) and the full vision encoder
and projector (0.88 GB), which each encoder DP rank holds. Each worker of the
validation run logged 0.93 GiB of model weights. The model length is 2048
tokens (the checkpoint's `max_position_embeddings` is 131072), and each prompt
prefills in one step. The integration test reaches a context of 285 tokens (a
269-token OCR prompt and 16 generated tokens). Longer contexts are untested.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve PaddlePaddle/PaddleOCR-VL-1.6 \
    --host 127.0.0.1 --port 8000 \
    --revision 132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd \
    --dtype bfloat16 --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --mm-processor-kwargs '{"max_pixels": 200704}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"num_encoder_input_buckets": [8192], "encoder_attention_block_size": 1024}}'
```

The model-specific arguments:

- `encoder_neuron_config` compiles the vision encoder for one graph of 8
  attention blocks of 1024 patch rows (the 8192-row bucket). The encoder runs
  at encoder DP 8, the default when `tp_size` is not set: each rank encodes one
  block. An image takes one block, so one encoder call runs up to 8 images.
  The factory rejects an engine without `encoder_neuron_config`, with
  `encoder_graph_shapes` instead of `num_encoder_input_buckets`, or with a
  block size that is not a multiple of 128. vLLM Neuron 0.32.0.1.3.0 logs a
  deprecation warning for `num_encoder_input_buckets` and
  `encoder_attention_block_size` that points to `encoder_graph_shapes`; this
  model needs the two options, and the warning does not stop the engine.
- `--mm-processor-kwargs '{"max_pixels": 200704}'` (448 x 448) caps the
  processor so that the largest image has 32 x 32 = 1024 patches and fits one
  block. A larger `max_pixels` needs a larger `encoder_attention_block_size`,
  which is untested.
- `--limit-mm-per-prompt '{"image": 1}'` is the tested setting: one image per
  prompt.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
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
        "model": "PaddlePaddle/PaddleOCR-VL-1.6",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

An OCR request sends the image through `/v1/chat/completions`, here as a
base64 data URL of a local file, with the task prompt `OCR:`. The chat
template of the checkpoint puts the image placeholder in the prompt:

```bash
IMAGE=$(base64 -w0 page.png)
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "PaddlePaddle/PaddleOCR-VL-1.6",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMAGE"'"}},
            {"type": "text", "text": "OCR:"}
        ]}],
        "max_tokens": 256,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="PaddlePaddle/PaddleOCR-VL-1.6",
    revision="132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd",
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"image": 1},
    mm_processor_kwargs={"max_pixels": 448 * 448},
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
        "encoder_neuron_config": {
            "num_encoder_input_buckets": [8192],
            "encoder_attention_block_size": 1024,
        },
    },
)

# The prompt that the checkpoint's chat template gives for one image and the
# task prompt "OCR:". vLLM expands the image placeholder to the image tokens.
prompt = (
    "<|begin_of_sentence|>User: <|IMAGE_START|><|IMAGE_PLACEHOLDER|>"
    "<|IMAGE_END|>OCR:\nAssistant:\n"
)
image = Image.open("page.png").convert("RGB")
sampling_params = SamplingParams(temperature=0.0, max_tokens=256)
outputs = llm.generate(
    {"prompt": prompt, "multi_modal_data": {"image": image}}, sampling_params
)
print(outputs[0].outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)                 | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6/tree/132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd>
  — the checkpoint that the tests use, at revision
  `132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd`, which the tests pin. The model
  card's license is `apache-2.0`.

Other PaddleOCR-VL checkpoints are untested. The config and the factory reject
projection bias, a text activation other than SiLU, a RoPE type other than
`default`, M-RoPE sections that do not fill `head_dim / 2`, a vision activation
other than the tanh GELU, a TP size other than 1, 2, 4 or 8, a quantization
other than BF16, a missing `encoder_neuron_config`, `encoder_graph_shapes`, the
disaggregated encoder roles, an encoder attention block that is not a multiple
of 128 or is larger than the largest bucket, and a chunked prefill without
segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `PADDLEOCR_VL_CHECKPOINT_DIR` (a
local snapshot of the pinned revision) when it is set, and from the
HuggingFace Hub otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 1 and validates its logits against the HF
`PaddleOCRVLForConditionalGeneration` reference, with three prompts at a
2048-token model length, batch 1 and batch 4: the text prompts
`"The color of the sky is"` (6 tokens) and
`"A short summary of the history of the printing press:"` (11 tokens), and an
OCR request with a 448 x 448 page drawn in the test (1024 patches, 256 image
tokens, 269 prompt tokens). Each prompt generates 16 greedy tokens. The test
asserts `result.passed` of `multi_prompt_logit_validation`, which is true when
every prompt passes the two-way check against `TOL_MAP`, or when the
aggregate σ-ratio is at most 1.0, or when the aggregate Bhattacharyya check
passes. It then asserts the per-prompt FP32 checks `PER_PROMPT_CHECKS`
(`pp_max_linf_1.5x` and `pp_max_l2_1.5x`) for all three prompts, and it
checks that vLLM expands the image placeholder to the HF processor's token
ids. The HF reference unties the LM head and resizes the position grid with
`align_corners=False`, as the checkpoint's own code does (see
`src/README.md`). The test needs 8 NeuronCores of one `trn2.48xlarge`. It
registers the architecture in its own process and fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.

vLLM forks the engine core from the test process, and a forked process hangs
in its first multi-threaded torch op once its parent has run one (torch's CPU
threads use GNU OpenMP, which does not survive a fork). The engine core runs
such an op at startup, when it processes a dummy image of the largest size.
So the test process runs torch on one thread with `OMP_NUM_THREADS=1`, and the
HF reference runs in a forked child on all threads. Run the integration test
in its own pytest process:

```bash
pytest contrib/models/paddleocr_vl/test/integration/test_model.py \
    -v -s --timeout=10800
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory (a multimodal text generation model
  with vLLM's PaddleOCR-VL processor), and the pinned revision in the tests
  and this README.
- `test_config.py`: the config of the pinned checkpoint from each config form,
  the rejected configurations, the prefill chunking check, the TP check, and
  the weight mappings against the tensor names and dtypes of the pinned
  checkpoint.
- `test_preprocessing.py`: the merge-window patch order, the half-pixel
  position-grid weights against `F.interpolate`, the vision 2D RoPE against
  the transformers rotary embedding, the attention bounds, and the M-RoPE
  positions and the chunked cos and sin against the transformers model.
- `test_tiny_model_cpu.py`: a tiny random checkpoint (2 text layers and 2
  vision layers with the head geometry of PaddleOCR-VL-1.6) on 2 CPU ranks
  (TP 2, encoder DP 2). The shards of the production `load_weights` put back
  together give the checkpoint; `embed_multimodal` writes image rows for two
  images of different sizes that match the HF vision encoder and projector; an
  OCR prefill with the merged image rows, the M-RoPE positions and padding
  slots gives the HF logits. The comparisons are three-way (FP32 HF, BF16 HF,
  the model).
- `test_tiny_e2e_cpu.py`: an OCR request and a text request with the tiny
  checkpoint through vLLM in CPU mode at TP 1, from the front end's processor
  to the on-device encoder cache and the decode steps, against HF in FP32 and
  BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/paddleocr_vl/test/unit -v
```

On vLLM Neuron 0.32.0.1.3.0 on a host CPU: 36 passed, 0 failed, 0 skipped,
also on the host CPU of the `trn2.48xlarge` of the validation report (49.90 s).

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision encoder, the image merge and the decoder prefill on the CPU paths of
the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

Every result in this section comes from one run on one `trn2.48xlarge`, at
TP 8 and LNC 1, of the tests in this folder: the unit tests, the integration
test, then the serve command under Usage with the requests described below.
The integration test of that run asserted `result.passed` and the image
placeholder expansion, and both held in both cases. It did not yet assert
`PER_PROMPT_CHECKS`: the test asserts them now, after `result.passed`, because
both cases pass `result.passed` on the aggregate score (below). The run
measured `pp_max_linf_1.5x` and `pp_max_l2_1.5x` at 3/3 in both cases, the
values that the assertions require.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 (vision encoder DP 8) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint:
[PaddlePaddle/PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6)
at revision `132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`PADDLEOCR_VL_CHECKPOINT_DIR`. The server was started with the Hub id and
`--revision`; the default branch of the Hub repository was at the pinned
revision, so the weight loader read the same files (see the `--revision` note
under Usage).

The integration test and the server ran with
`VLLM_NEURON_BACKEND=neuron_native` (the default), `NEURON_LOGICAL_NC_CONFIG=1`,
`VLLM_ENGINE_READY_TIMEOUT_S=5400`, `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`
and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600` in the environment, in addition
to `"logical_nc_config": 1`. In each integration case and in the server,
every HBM line that the workers logged reads
`Neuron HBM: 0.94 GiB used, 11.06 GiB free (trn2, LNC 1)`, with 0.93 GiB of
model weights and 0.01 GiB of encoder cache in the 12.00 GiB of HBM of its
logical core, and the engine logged a KV cache of 385,856 tokens. TP 8 uses
8 of the 128 logical NeuronCores of the instance. The log has no
`[lnc1-fallback]` warning.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, on the host CPU of the same instance | 36 passed, 0 failed, 0 skipped (49.90 s): 22 in `test_config.py`, 6 in `test_preprocessing.py`, 4 in `test_registration.py`, 3 in `test_tiny_model_cpu.py`, 1 in `test_tiny_e2e_cpu.py` |
| `test_model_accuracy[1-2048]` | TP 8 and vision encoder DP 8, LNC 1, BF16, batch 1, model length 2,048, one-step prefill (`max_num_batched_tokens` 2,048), 3 prompts (text prompts of 6 and 11 tokens, and the OCR prompt of 269 tokens with a 448 x 448 page) × 16 greedy tokens, on-device greedy sampling | PASSED (183.265 s). `result.passed` on the aggregate σ-ratio 0.9478 ≤ 1.0; two-way validation 2/3 prompts: prompt 1 is over K5 at generated token 3 (0.0415 > 0.03); `agg_bc` FAIL. `pp_max_linf_1.5x` 3/3 and `pp_max_l2_1.5x` 3/3 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, 64 validated tokens per prompt) | PASSED (236.999 s). `result.passed` on the aggregate σ-ratio 0.9521 ≤ 1.0 and on `agg_bc` (PASS); two-way validation 2/3 prompts: prompt 1 is over K5 at generated token 3 (0.0403 > 0.03) in all 4 rows. `pp_max_linf_1.5x` 3/3 and `pp_max_l2_1.5x` 3/3. Every token result is the same in all 4 rows |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/paddleocr_vl` (the plugin entry point registers the model) | passed (3/3 prompts): a non-empty completion of 32 tokens each. One request with all 3 prompts at `max_tokens` 16 returned, for each prompt, a prefix of its 32-token output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 242-token text prompt (a synthetic ledger of 6 trade records and a request for a report), `max_tokens` 16, `temperature` 0, `ignore_eos` | passed: 242 prompt tokens, 16 completion tokens (258 of the 2,048 positions), `finish_reason` `length`, 0.2 s |

The integration test took 421.18 s for both cases, including the engine start
of each case. Both cases read the CPU references from the golden cache
(`VLLM_NEURON_GOLDEN_CACHE_DIR`), which already held them for these prompts,
this revision and this `golden_variant`, and the test checked that the cached
prompt ids are the prompt ids of the run. On an empty cache the first case
computes them on the host CPU. No image request went through the server.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. Its 242-token prompt
is shorter than the 269-token OCR prompt of the logit test, so it reaches no
longer context. Its whole completion (53 characters) is
`' Write anSW.\n\nThe text in the report is the depot and'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | FAILED | 0.0415 (> 0.03) at token 3 | 0.0415 at token 3 | 0.0439 at token 3 | 0.0594 at token 3 | none |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0286 at token 0 | 0.0332 at token 2 | 0.0448 at token 2 | 0.0617 at token 0 | 0.0625 at token 5 (within 1 ULP) |
| `[1-2048]` | 3/3, the OCR prompt (448 x 448 page and `OCR:`) | PASSED | 0.0109 at token 15 | 0.0109 at token 15 | 0.0211 at token 15 | 0.0251 at token 15 | none |
| `[4-2048]` | 1/3 | FAILED | 0.0403 (> 0.03) at token 3 | 0.0403 at token 3 | 0.0426 at token 3 | 0.0593 at token 3 | none |
| `[4-2048]` | 2/3 | PASSED | 0.0290 at token 2 | 0.0349 at token 2 | 0.0435 at token 2 | 0.0617 at token 0 | none |
| `[4-2048]` | 3/3 | PASSED | 0.0111 at token 14 | 0.0111 at token 14 | 0.0211 at token 15 | 0.0251 at token 15 | none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). In `[4-2048]` every token result is the same in all 4 batch rows.
The only generated token with an error over a bound is token 3 of prompt 1,
in both cases. Before it compares, the validator removes a constant shift from
the logits; the largest shift was 0.107593, 0.145543 and 0.072558 (prompts 1
to 3) in `[1-2048]`, and 0.090893, 0.145543 and 0.051482 in `[4-2048]`.

The two cases compile different decode graphs (batch 1 and batch 4), and
their values differ slightly. In `[1-2048]`, Neuron's argmax at generated
token 5 of prompt 2 differs from the CPU BF16 reference's. The gap between the
Neuron logits of the two tokens is 0.0625, within 1 BF16 ULP at their
magnitude, so the token passes, and the validator continues along the
reference tokens. `[4-2048]` has no divergence. The errors against the FP32
reference at that token:

| Case, prompt, token | Gap of the Neuron logits | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 | BC |
|---|---|---|---|---|---|---|---|---|
| `[1-2048]`, 2/3, token 5 | 0.0625 | 0.0241 | 0.0259 | 1.07x | 0.0219 | 0.0214 | 0.98x | 0.9955 |

The log does not record the logits of the two competing tokens, so this
report does not say which of the references picks Neuron's token (see
Exceptions).

Both cases passed `result.passed` on the aggregate σ-ratio (0.9478 and
0.9521, both ≤ 1.0: the RMS of the Neuron errors against FP32 over every
prompt, batch row and generated token, divided by the RMS of the CPU BF16
errors against FP32), not on the per-prompt two-way check (2/3 prompts in
both). `[4-2048]` also passes `agg_bc`, which needs a Bhattacharyya
coefficient of at least 0.99 at every generated token over the errors of all
prompts (0.9903 at its lowest, token 0); `[1-2048]` fails it (0.9882 at
token 15). The per-prompt FP32 checks `pp_max_linf_1.5x` and
`pp_max_l2_1.5x`, which the test now asserts after `result.passed`, are 3/3
in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.0487 (token 3) | 0.0491 (token 3) | 1.01x | 0.0469 (token 3) | 0.0453 (token 1) | 0.97x |
| `[1-2048]` | 2/3 | 0.0629 (token 0) | 0.0528 (token 0) | 0.84x | 0.1045 (token 0) | 0.0975 (token 0) | 0.93x |
| `[1-2048]` | 3/3 | 0.0241 (token 15) | 0.0323 (token 0) | 1.34x | 0.0497 (token 0) | 0.0636 (token 0) | 1.28x |
| `[4-2048]` | 1/3 | 0.0487 (token 3) | 0.0465 (token 3) | 0.95x | 0.0469 (token 3) | 0.0453 (token 1) | 0.97x |
| `[4-2048]` | 2/3 | 0.0629 (token 0) | 0.0528 (token 0) | 0.84x | 0.1045 (token 0) | 0.0975 (token 0) | 0.93x |
| `[4-2048]` | 3/3 | 0.0241 (token 15) | 0.0323 (token 0) | 1.34x | 0.0497 (token 0) | 0.0636 (token 0) | 1.28x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
3/3 for L-inf and for L2 in both cases. The largest ratio above is 1.34x
(prompt 3, L-inf).

Token by token, the largest Neuron / CPU BF16 ratio for L-inf is 1.52x at
generated token 0 of prompt 1 in `[1-2048]` (0.0346 against 0.0228) and 1.87x
at generated token 9 of prompt 3 in `[4-2048]` (0.0133 against 0.0071). For
L2 it is 1.28x at generated token 0 of prompt 3 in both cases. The per-prompt
and aggregate checks that the log prints for information, and that the test
does not assert, are `pp_max_linf_2.0x` and `pp_max_l2_2.0x` 3/3,
`pp_tok_l2_1.5x` and `pp_tok_l2_2.0x` 3/3, `pp_tok_linf_2.0x` 3/3,
`pp_static_0.03` 0/3, `pp_static_0.05` 2/3, `agg_linf_1.5x` and
`agg_l2_1.5x` PASS, and `agg_linf_1.2x` and `agg_l2_1.2x` FAIL, in both
cases; `pp_tok_linf_1.5x` is 2/3 in `[1-2048]` and 1/3 in `[4-2048]`.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The second
output has 32 characters, so its literal is the whole output.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' the time when the city was the capital of the state of the '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` |
| `def fibonacci(n):` | `'The image is too blurry to be shown and text is too blurry t'` |

The requests are raw text prompts, without the chat template of the
checkpoint. The serve smoke checks only that each request returns a non-empty
completion, not its content; the logit test is the accuracy check.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `PaddleOCRVLForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Vision encoder, projector and ERNIE-4.5 style text decoder with M-RoPE, BF16 |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 1 KV head per rank); vision encoder DP 8 |
| Context length | `--max-model-len 2048`; the integration test prompts have 6, 11 and 269 (OCR) tokens, plus 16 generated tokens; the long-prompt serve smoke sent a 242-token text prompt with 16 generated tokens and checks only the lengths and the finish reason; contexts above 285 tokens are untested |
| Prefill | One step per prompt (segmented prefill off) |
| Vision encoder | One 1024-row attention block per image; images up to 448 x 448 pixels (`max_pixels` 200704) |
| Registration | `pip install -e contrib/models/paddleocr_vl` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, `--mm-processor-kwargs '{"max_pixels": 200704}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- Only TP 8 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees, encoder TP (`tp_size` in `encoder_neuron_config`), other encoder DP
  degrees and LNC 2 are untested. The CPU unit tests run TP 1 and TP 2 with the
  tiny checkpoint.
- The run set `NEURON_LOGICAL_NC_CONFIG=1` as well as `"logical_nc_config": 1`,
  so it did not exercise an environment that presets
  `NEURON_LOGICAL_NC_CONFIG=2`.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The device run of the validation report used the integration test before it
  asserted `PER_PROMPT_CHECKS`. The run measured both checks at 3/3 in both
  cases, but the test with these assertions has not run on a device.
- Contexts above 285 tokens are untested: the longest test prompt is the
  269-token OCR prompt, with 16 generated tokens. The long-prompt serve smoke
  (242 prompt tokens and 16 generated tokens) stays below that and checks
  only the token counts and the finish reason. A `--max-model-len` above
  2048, up to the checkpoint's 131072, is untested.
- Batch sizes other than 1 and 4 in the logit test are untested. The server's
  request with 3 prompts is not checked against a reference.
- Encoder buckets and attention blocks other than 8192 and 1024, and images
  larger than 448 x 448, are untested. The integration test runs one image
  size (448 x 448); the CPU tests also run 448 x 308.
- More than one image in one prompt is untested. Video input, the
  disaggregated encoder roles and speculative decoding are not supported.
- No image request went through the server: the OCR request through
  `/v1/chat/completions` and the offline `LLM(...)` example in Usage were not
  run as written. The integration test builds its engine with the same TP,
  LNC, lengths, `max_pixels` and encoder config, plus the logit-validation
  arguments, its own registration and one decode batch bucket per case, and
  sends the image through `LLM.generate`.
- The logits at the argmax divergence. The log does not record the logits of
  the two competing tokens at generated token 5 of prompt 2 in `[1-2048]`, so
  this report gives no FP32, CPU BF16 and Neuron logits for it. It gives the
  gap between the Neuron logits (0.0625, within 1 BF16 ULP) and the errors
  against FP32 at that token.
- The serve outputs and the long-prompt completion are not checked against a
  reference.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill, LoRA, non-greedy on-device sampling, asynchronous
  scheduling, and a dataset accuracy evaluation. The run times above are not
  performance measurements.
- Other PaddleOCR-VL checkpoints are untested.
