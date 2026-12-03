# dots.ocr (`dots-studio/dots.ocr`)

This folder serves `dots-studio/dots.ocr` with vLLM on AWS Trainium through
the `vllm-neuron` plugin, in BF16: the vision tower (42 ViT layers with 2D
RoPE and a 2 x 2 patch merger) and the Qwen2 text stack (28 layers, GQA
attention with 12 Q heads and 2 KV heads of 128, a bias on Q, K and V, a SiLU
gated MLP and an untied LM head). A request takes text, or one image and text,
and gives text. `src/README.md` describes the architecture and the kernel
paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/dots_ocr
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `DotsOCRForCausalLM`, the architecture in the checkpoint's
`config.json`, in every vLLM process: the front end, the engine core and each
Neuron worker. `vllm serve` and `LLM(...)` then find the architecture with no
other setup.

vLLM has its own class for `DotsOCRForCausalLM`. This registration replaces it
while the package is installed. The class of this folder keeps the multimodal
processor of vLLM's class (`Qwen2VLMultiModalProcessor` with vLLM's
`DotsOCRProcessingInfo`: the image resize and the expansion of the
`<|imgpad|>` placeholder) and its image placeholder string, so the front end
handles a request as before. The differences from vLLM's class:

- The engine needs an `encoder_neuron_config` (below). The vision tower runs
  as its own compiled graph, one image in one attention block, and writes the
  image tokens into an on-device encoder cache.
- An image must come as pixel data. Video input is not implemented.
- LoRA and pipeline parallelism are not implemented.

The checkpoint ships its config class as remote code
(`configuration_dots.py`), and vLLM parses `config.json` with it, so the
server needs `--trust-remote-code`. The image processor and the tokenizer are
transformers classes.

The configuration of the tests and of the commands below is tensor
parallelism 2 at LNC 1 on one `trn2.48xlarge`: 2 logical NeuronCores (2
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. The text stack's 12 Q heads and 2 KV heads give each rank 6 Q heads and
1 KV head, and the vision tower's 12 heads give each rank 6 heads at encoder
TP 2. The BF16 weights are about 6.1 GB; in the validation run below, each
worker logged 2.83 GiB of model weights in the 12.00 GiB of HBM of its logical
core. The model length is 2048 tokens, and a prompt prefills in one step
(`--max-num-batched-tokens` equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

`--host 127.0.0.1` keeps the server local to the host; it listens on port
8000.

```bash
vllm serve dots-studio/dots.ocr \
    --host 127.0.0.1 --port 8000 \
    --revision c0111ce6bc07803dbc267932ffef0ae3a51dc951 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --mm-processor-kwargs '{"max_pixels": 401408}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"num_encoder_input_buckets": [2048], "encoder_attention_block_size": 2048, "tp_size": 2}}'
```

The model-specific arguments:

- `encoder_neuron_config` compiles the vision tower for one attention block
  of 2048 patch rows (one bucket of 2048 patches), at encoder TP 2. One image
  takes one block.
- `--mm-processor-kwargs '{"max_pixels": 401408}'` (2048 patches of 14 x 14
  pixels) makes the image processor resize a larger image so that it fits one
  block. Without it, the processor keeps images of up to 11,289,600 pixels,
  and `embed_multimodal` raises `No vision bucket of [2048] holds <n>
  patches in 1 attention blocks of 2048` for an image of more than 2048
  patches.
- `--limit-mm-per-prompt '{"image": 1}'` is the tested setting: one image per
  prompt.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on, because a
  later chunk would not see the earlier ones. Segmented prefill is untested
  on a device.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size, and
  `on_device_sampling_config` makes on-device sampling greedy, as in the
  integration test.
- `--no-async-scheduling` matches the integration test, which needs it for
  the logprobs.
- `--revision` pins the config, the remote config code and the tokenizer. The
  vLLM Neuron weight loader reads the safetensors files of a Hub id from the
  Hub's default branch (it downloads them without a revision). To serve the
  weights of the pinned revision, download that revision and pass its local
  directory as the model.

Each image takes one whole block of the on-device encoder cache. This folder's
model is not in the plugin's own registry, so the plugin sizes a cache block
from the encoder attention block (2048 rows) and derives one block from the
scheduler's encoder budget of 2048 tokens. Two different images in flight at
the same time then need more blocks than the cache has, and the encoder step
stops with `Encoder cache full: cannot allocate mm_hash=...`. To serve more
than one image at a time, set `encoder_cache_num_blocks` in
`encoder_neuron_config` to the number of images in flight plus one (the
scratch block). This setting is untested.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "dots-studio/dots.ocr",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

An OCR request puts the image placeholder of the checkpoint's chat template
(`chat_template.json`) in the prompt. vLLM expands the one `<|imgpad|>` token
to the image's tokens.

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="dots-studio/dots.ocr",
    revision="c0111ce6bc07803dbc267932ffef0ae3a51dc951",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=2,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"image": 1},
    mm_processor_kwargs={"max_pixels": 401408},
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
        "encoder_neuron_config": {
            "num_encoder_input_buckets": [2048],
            "encoder_attention_block_size": 2048,
            "tp_size": 2,
        },
    },
)

# The prompt that chat_template.json gives for one image and a question.
prompt = " <|img|><|imgpad|><|endofimg|>Extract the text content from this image.<|assistant|>"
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)      | 2.33 and earlier |
| ---------------------- | ------------------------------------ | ---------------- |
| Trn3                   | Not tested                           | Not tested       |
| Trn2                   | Working (TP 2, LNC 1)                | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken. The device run of the
validation report predates the current revision of the tests, and a rerun on
a device is pending (see the validation report).

## Example Checkpoints

- <https://huggingface.co/dots-studio/dots.ocr/tree/c0111ce6bc07803dbc267932ffef0ae3a51dc951>
  — the checkpoint that the tests use, at revision
  `c0111ce6bc07803dbc267932ffef0ae3a51dc951`, which the tests pin. The model
  card gives the MIT license, and the checkpoint also ships the
  "dots.ocr LICENSE AGREEMENT", which adds an acceptable use policy and
  prohibited uses (for example the unauthorized digitization of copyrighted
  publications, and the processing of sensitive personal data without a
  lawful basis). Read it before you use the checkpoint.

Other dots.ocr checkpoints are untested. The factory rejects a dtype other
than BF16, `use_sliding_window`, a RoPE type other than `default`, a config
without attention bias, an activation other than SiLU, a quantization other
than BF16, a missing `encoder_neuron_config`, the disaggregated encoder
roles, more than one encoder attention block size, an
`encoder_cache_block_size` (the plugin does not read it for this model), and
a chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `DOTS_OCR_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise. The unit tests read only the config, tokenizer, processor,
safetensors index and remote-code files of the checkpoint.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 2
and LNC 1 and validates its logits against a HuggingFace reference (the
transformers `Qwen2ForCausalLM` class for the text stack and the checkpoint's
remote-code `DotsVisionTransformer` for the image embeddings), with three
prompts at a 2048-token model length, batch 1 and batch 4: the two short text
prompts of the merged contrib tests (6 and 11 tokens), and an OCR request with
a 448 x 448 document page drawn in the test (1024 patches, 256 image tokens,
268 prompt tokens). Each prompt generates 16 greedy tokens. The test asserts
`result.passed` of `multi_prompt_logit_validation`, which is true when every
prompt passes the two-way check against `TOL_MAP`, when the aggregate σ-ratio
is at most 1.0, or when the aggregate Bhattacharyya check passes. It then
asserts the per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`
(`PER_PROMPT_CHECKS`) for every prompt, and it checks that vLLM expands the
image placeholder to the HF prompt ids. It needs 2 NeuronCores of one
`trn2.48xlarge`. The test registers the architecture in its own process
and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/dots_ocr/test/integration/test_model.py \
    -v -s --timeout=10800
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory (a multimodal text generation model
  with vLLM's dots.ocr processor), and the pinned revision in the tests and
  the READMEs.
- `test_config.py`: the config of the pinned checkpoint from each config form
  (the remote-code config class, a dict and the file), the rejected
  configurations, the prefill chunking check, the weight mappings against the
  tensor names of the pinned checkpoint, and the vision helpers (one image
  per attention block, the encoder runs of one step, the attention bounds, and
  the 2D RoPE against the remote-code vision tower).
- `test_tiny_model_cpu.py`: a tiny random checkpoint (2 text layers and 2
  vision layers, heads of 128) on 2 CPU ranks (TP 2, encoder TP 2). The shards
  of the production `load_weights` put back together give the checkpoint;
  `embed_multimodal` writes image tokens that match the HF vision tower; an
  OCR prefill with the merged image tokens and padding slots gives the HF
  logits; four decode steps give the HF logits. The comparisons are three-way
  (FP32 HF, BF16 HF, the model).
- `test_tiny_e2e_cpu.py`: an OCR request with the tiny checkpoint through
  vLLM in CPU mode at TP 1, with `trust_remote_code`, from the front end's
  processor to the on-device encoder cache and the decode steps, against HF in
  FP32 and BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/dots_ocr/test/unit -v --timeout=3600
```

`test_tiny_e2e_cpu.py` runs its engine at LNC 1 whatever the host sets: it
sets `NEURON_LOGICAL_NC_CONFIG=1` for the module (and restores the value of
the host after it) and `"logical_nc_config": 1` in `additional_config`. The
other unit tests run at the LNC of the host.

On vLLM Neuron 0.32.0.1.3.0, in the image of the validation report, on a host
CPU without Neuron devices: 22 passed, 0 failed, 0 skipped, with
`NEURON_LOGICAL_NC_CONFIG` unset, set to 1 and set to 2. Before
`test_tiny_e2e_cpu.py` set the degree itself, it failed at LNC 2 (see the
validation report).

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision tower, the image merge and the decoder on the CPU paths of the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section, apart from the second unit-test row, comes from
one run on one `trn2.48xlarge`, at TP 2 and LNC 1, of the tests in this
folder at that time: the unit tests on the host CPU, the integration test,
then the serve command under Usage with the requests described below. The
second unit-test row is a run of the current unit tests in the same image on
a host CPU without Neuron devices.

**A device rerun is pending.** The device run predates two changes to the
tests:

- The integration test now also asserts `PER_PROMPT_CHECKS`
  (`pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every prompt). In the device
  run the test asserted `result.passed` and the prompt ids of the image
  placeholder only. The run logged both per-prompt checks at 3/3 in both
  cases, the values that the new assertions require, but no device run has
  asserted them yet.
- `test_tiny_e2e_cpu.py` now sets LNC 1 itself. In the device run it ran at
  the LNC 2 of the instance and failed (the first unit-test row).

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 2 (encoder TP 2) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint: [dots-studio/dots.ocr](https://huggingface.co/dots-studio/dots.ocr)
at revision `c0111ce6bc07803dbc267932ffef0ae3a51dc951`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `DOTS_OCR_CHECKPOINT_DIR`. The server took the config, the
remote config code and the tokenizer of that revision through `--revision`,
and the weights by the Hub id (see the `--revision` note under Usage).

The integration test and the server ran with
`VLLM_NEURON_BACKEND=neuron_native`, `NEURON_LOGICAL_NC_CONFIG=1`,
`VLLM_ENGINE_READY_TIMEOUT_S=5400`, `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`
and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600` in the environment, in addition
to `"logical_nc_config": 1`. The environment of the instance itself sets
LNC 2 (`neuron-ls` reports `logical-neuroncore-config: 2`), and the unit tests
ran with `VLLM_NEURON_CPU_MODE=1` only, so they ran at LNC 2 (the worker of
the tiny end-to-end test logged `Compiling at logical NC config 2`; the run
predates the LNC setting of that test). In each
integration case and in the server, every HBM line that the workers logged
reads `Neuron HBM: 2.85 GiB used, 9.15 GiB free (trn2, LNC 1)`, with 2.83 GiB
of model weights and 0.01 GiB of encoder cache in the 12.00 GiB of HBM of its
logical core, and the engine logged a KV cache of 248,032 tokens. The log has
no `[lnc1-fallback]` line. TP 2 uses 2 of the 128 logical NeuronCores of the
instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` (before `test_tiny_e2e_cpu.py` set LNC 1) | `VLLM_NEURON_CPU_MODE=1` (the default `neuron_native` route), on the host CPU of the same instance, at the LNC 2 of its environment | 21 passed, 1 failed, 0 skipped (36.54 s). Failed: `test_tiny_e2e_cpu.py::test_ocr_request_matches_hf` with `AssertionError: Step 1: non-finite logits.`: the logits that vLLM returns for the second generated token of the tiny checkpoint are not finite (the values that the assertion message shows are NaN) |
| CPU unit tests, `test/unit/` (current) | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native`, the same image on a host CPU without Neuron devices, with `NEURON_LOGICAL_NC_CONFIG` unset, set to 1 and set to 2 | 22 passed, 0 failed, 0 skipped at each of the three settings (39.71 s, 48.55 s and 37.76 s): 13 in `test_config.py`, 4 in `test_registration.py`, 1 in `test_tiny_e2e_cpu.py`, 4 in `test_tiny_model_cpu.py`. At each setting the worker of `test_tiny_e2e_cpu.py` logged `Compiling at logical NC config 1`, and its L-inf error against FP32 was 0.82x, 0.73x, 0.76x and 0.78x of the base error (the CPU BF16 error against FP32, at least 1% of the largest FP32 logit) at the four generated tokens; the bound is 5x |
| `test_model_accuracy[1-2048]` | TP 2 and encoder TP 2, LNC 1, BF16, batch 1, model length 2,048, single-step prefill (`max_num_batched_tokens` 2,048), 3 prompts (two text prompts of 6 and 11 tokens, and the OCR prompt of 268 tokens with a 448 x 448 page) × 16 greedy tokens, on-device greedy sampling | PASSED (291.845 s). `result.passed` on the aggregate σ-ratio 0.7268 ≤ 1.0; two-way validation 0/3 prompts: each prompt is over K5, K50 and K1000 (below); `agg_bc` FAIL. `pp_max_linf_1.5x` 3/3 and `pp_max_l2_1.5x` 3/3 in the log (the run predates their assertion) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, 64 validated tokens per prompt) | PASSED (265.467 s). The same values: σ-ratio 0.7268 ≤ 1.0, two-way validation 0/3 prompts, `agg_bc` FAIL, `pp_max_linf_1.5x` 3/3 and `pp_max_l2_1.5x` 3/3 in the log. Every token result is the same in all 4 rows and the same as in `[1-2048]` |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/dots_ocr` (the plugin entry point registers the model) | passed (3/3 prompts): a non-empty completion each, of 32, 32 and 28 tokens. One request with all 3 prompts at `max_tokens` 16 returned the start of each of the three outputs below |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 248-token text prompt (a synthetic ledger of 7 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 248 prompt tokens, 512 completion tokens (760 of the 2,048 positions), `finish_reason` `length`, 7.6 s |

The integration test took 558.22 s for both cases, including the CPU
reference (computed once, in 27.72 s, then read from the cache) and the engine
start of each case (188.42 s and 67.52 s). No image request went through the
server.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`' The report should include the total weight of goods shipped'`, and the
completion repeats its own sentences: the first 400 and the last 200
characters, the parts that the run keeps, both contain "each with its own
heading. The report should be structured".

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | FAILED | 0.0354 (> 0.03) at token 0 | 0.0589 (> 0.05) at token 0 | 0.0989 (> 0.08) at token 0 | 0.0896 at token 0 | 0.1875 at token 0 (> 1 ULP); 0.0625 at token 5 (within 1 ULP) |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | FAILED | 0.0611 (> 0.03) at token 0 | 0.1313 (> 0.05) at token 14 | 0.1699 (> 0.08) at token 0 | 0.1902 (> 0.09) at token 0 | 0.1250 at token 15 (> 1 ULP); 0.0625 at token 5 (within 1 ULP) |
| `[1-2048]` | 3/3, the OCR prompt (page and question) | FAILED | 0.1990 (> 0.03) at token 3 | 0.1990 (> 0.05) at token 3 | 0.1990 (> 0.08) at token 3 | 0.2360 (> 0.09) at token 3 | none |
| `[4-2048]` | 1/3 | FAILED | 0.0354 (> 0.03) at token 0 | 0.0589 (> 0.05) at token 0 | 0.0989 (> 0.08) at token 0 | 0.0896 at token 0 | 0.1875 at token 0 (> 1 ULP); 0.0625 at token 5 (within 1 ULP) |
| `[4-2048]` | 2/3 | FAILED | 0.0611 (> 0.03) at token 0 | 0.1313 (> 0.05) at token 14 | 0.1699 (> 0.08) at token 0 | 0.1902 (> 0.09) at token 0 | 0.1250 at token 15 (> 1 ULP); 0.0625 at token 5 (within 1 ULP) |
| `[4-2048]` | 3/3 | FAILED | 0.1990 (> 0.03) at token 3 | 0.1990 (> 0.05) at token 3 | 0.1990 (> 0.08) at token 3 | 0.2360 (> 0.09) at token 3 | none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). The argmax divergence is the gap between the Neuron logits of the two
competing tokens (Neuron's top-1 and the reference's top-1), against 1 BF16
ULP at their magnitude. In `[4-2048]` every token result is the same in all
4 batch rows. Generated tokens with an error over a bound or a divergence:
5 of 16 for prompt 1, 12 of 16 for prompt 2 and 11 of 16 for prompt 3. Before
it compares, the validator removes a constant shift from the logits; the
largest shift was 0.088705 (prompt 1), 0.279179 (prompt 2) and 1.064406
(prompt 3), in both cases.

Neuron's argmax differs from the CPU BF16 reference's at 4 generated tokens,
in both cases and in every batch row, and the validator then continues along
the reference tokens. Two of the gaps are within 1 BF16 ULP and two are over
it. The errors against the FP32 reference at those tokens (batch row 0):

| Prompt, token | Gap of the Neuron logits | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 | BC |
|---|---|---|---|---|---|---|---|---|
| 1/3, token 0 | 0.1875 (> 1 ULP) | 0.0955 | 0.0164 | 0.17x | 0.0399 | 0.0081 | 0.20x | 0.7347 |
| 1/3, token 5 | 0.0625 (within 1 ULP) | 0.0597 | 0.0218 | 0.37x | 0.0334 | 0.0110 | 0.33x | 0.8299 |
| 2/3, token 5 | 0.0625 (within 1 ULP) | 0.0754 | 0.0150 | 0.20x | 0.0438 | 0.0247 | 0.56x | 0.7042 |
| 2/3, token 15 | 0.1250 (> 1 ULP) | 0.0728 | 0.0138 | 0.19x | 0.0844 | 0.0152 | 0.18x | 0.7019 |

At all 4 tokens, Neuron is closer to the FP32 reference than the CPU BF16
reference is, in L-inf and in L2. The log does not record the logits of the
two competing tokens, so this report does not say which of the references
picks Neuron's token (see Exceptions).

Both cases passed `result.passed` on the aggregate σ-ratio (0.7268 ≤ 1.0 in
both: the RMS of the Neuron errors against FP32 over every prompt, batch row
and generated token, divided by the RMS of the CPU BF16 errors against FP32),
not on the per-prompt two-way check (0/3 prompts) and not on `agg_bc` (FAIL
in both). The per-prompt FP32 checks `pp_max_linf_1.5x` and
`pp_max_l2_1.5x`, which the current test asserts after `result.passed`, are
3/3 in both cases in the log; the run predates that assertion, and the rerun
is pending.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; ratio of the two printed maxima). The
`[4-2048]` tables in the log are the same as the `[1-2048]` tables:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.0955 (token 0) | 0.0288 (token 13) | 0.30x | 0.0586 (token 3) | 0.0380 (token 12) | 0.65x |
| `[1-2048]` | 2/3 | 0.2004 (token 0) | 0.0347 (token 14) | 0.17x | 0.2095 (token 0) | 0.1356 (token 14) | 0.65x |
| `[1-2048]` | 3/3 | 0.2019 (token 3) | 0.0468 (token 3) | 0.23x | 0.3225 (token 3) | 0.3590 (token 3) | 1.11x |
| `[4-2048]` | 1/3 | 0.0955 (token 0) | 0.0288 (token 13) | 0.30x | 0.0586 (token 3) | 0.0380 (token 12) | 0.65x |
| `[4-2048]` | 2/3 | 0.2004 (token 0) | 0.0347 (token 14) | 0.17x | 0.2095 (token 0) | 0.1356 (token 14) | 0.65x |
| `[4-2048]` | 3/3 | 0.2019 (token 3) | 0.0468 (token 3) | 0.23x | 0.3225 (token 3) | 0.3590 (token 3) | 1.11x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
3/3 for L-inf and for L2 in both cases. The largest ratio above is 1.11x
(prompt 3, L2). In L-inf, the largest Neuron error against FP32 is 0.17x to
0.30x of the largest CPU BF16 error for each prompt: the CPU BF16 reference
that the two-way check compares against is itself further from FP32 than
Neuron is.

Token by token, the largest Neuron / CPU BF16 ratios are 0.53x for L-inf (at
generated token 0 of prompt 3) and 1.11x for L2 (at generated token 3 of
prompt 3: Neuron L2 0.3590 against 0.3225, Bhattacharyya coefficient 0.2547),
the same in both cases. The per-prompt and aggregate checks that the log
prints for information, and that the test does not assert, are
`pp_max_linf_2.0x` and `pp_max_l2_2.0x` 3/3, `pp_tok_linf_1.5x`,
`pp_tok_linf_2.0x`, `pp_tok_l2_1.5x` and `pp_tok_l2_2.0x` 3/3,
`pp_static_0.03` 1/3, `pp_static_0.05` 3/3, and `agg_linf_1.2x`,
`agg_linf_1.5x`, `agg_l2_1.2x` and `agg_l2_1.5x` PASS, in both cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris, which is located in the Paris region. The capital of'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` |
| `def fibonacci(n):` | `' \n    if n == 1: \n        return 1 \n    else: \n        retur'` |

The second output has 32 characters, so its literal is the whole output. The
third request returned 28 completion tokens, fewer than `max_tokens`; the run
does not record its finish reason. The serve smoke checks only that each
request returns a non-empty completion, not its content (the third output
goes on with `return 2 * n - 1`, which is not the Fibonacci recurrence); the
logit test is the accuracy check.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `DotsOCRForCausalLM` (the `architectures` field of the checkpoint) |
| Implementation | Vision tower and Qwen2 text stack, BF16 |
| Parallelism | TP 2 at LNC 1 on one `trn2.48xlarge` (6 Q heads and 1 KV head per rank); vision tower encoder TP 2 (6 heads per rank) |
| Context length | `--max-model-len 2048`; the integration test prompts have 6, 11 and 268 (OCR) tokens, plus 16 generated tokens (284 positions at most); the long-prompt serve smoke sent a 248-token text prompt with 512 generated tokens (760 positions) and checks only the lengths and the finish reason; logit accuracy above 284 positions is untested |
| Prefill | One step per prompt (segmented prefill off) |
| Vision tower | One 2048-row attention block per image; `max_pixels` 401408 (2048 patches of 14 x 14 pixels) |
| Registration | `pip install -e contrib/models/dots_ocr` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--trust-remote-code`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, `--mm-processor-kwargs '{"max_pixels": 401408}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

Not tested or not supported:

- **Other parallel setups.** TP 2 at LNC 1, with encoder TP 2, on one
  `trn2.48xlarge` is the only device setup. TP 1 and encoder TP 1 run in the
  CPU tests only, with a tiny checkpoint. Other TP degrees, other encoder TP
  degrees, encoder data parallelism and LNC 2 are untested on a device.
- **The current tests on a device.** The device run predates the
  `PER_PROMPT_CHECKS` assertion of the integration test and the LNC setting
  of `test_tiny_e2e_cpu.py`. A rerun of the current tests on a device is
  pending.
- **LNC 2 in the tiny end-to-end CPU test.** `test_tiny_e2e_cpu.py` runs its
  engine at LNC 1. Before it set the degree itself, it failed at LNC 2: the
  logits of the second generated token were not finite (NaN), on the host CPU
  of the `trn2.48xlarge`, whose environment sets LNC 2, and with
  `NEURON_LOGICAL_NC_CONFIG=2` on a host CPU without Neuron devices. The
  cause is not established. `test_tiny_model_cpu.py` runs at the LNC of the
  host and passed at LNC 1 and LNC 2 on a host CPU without Neuron devices.
- **An environment that presets `NEURON_LOGICAL_NC_CONFIG=2`.** The
  integration test and the server set `NEURON_LOGICAL_NC_CONFIG=1` as well as
  `"logical_nc_config": 1`, so the run did not exercise
  `"logical_nc_config": 1` alone on such an instance.
- **Trn3 and other plugin versions.** No Trn3 run, and no run on a vLLM
  Neuron version other than 0.32.0.1.3.0.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 6, 11 and 268 tokens with 16 generated tokens (284 positions at
  most) under a 2,048-token `max_model_len`. Logit accuracy for longer
  sequences, up to the 2,048 positions, is untested. The long-prompt serve
  smoke reaches 760 positions with a text prompt, but it checks only the
  prompt length, the completion length and the finish reason, not the
  output. A `--max-model-len` above 2048, up to the checkpoint's 131072, is
  untested.
- **Batch sizes other than 1 and 4** in the logit test.
- **Images.** The device run validated one 448 x 448 page, drawn in code, sent
  with the prompt token ids through `LLM.generate`. Other image sizes,
  encoder buckets and attention blocks other than 2048 are untested on a
  device (the CPU tests run 224 x 280 with the tiny checkpoint). Image
  requests through the OpenAI-compatible server, including
  `/v1/chat/completions`, are untested. More than one image in one prompt,
  and more than one different image in flight at the same time, are untested
  (see the encoder cache note under Usage). Video input, precomputed image
  embeddings and the disaggregated encoder roles are not supported.
- **Prefill, caching and other features.** Segmented (chunked) prefill is
  implemented but untested; the factory rejects a chunked prefill without
  it. Prefix caching and speculative decoding are untested. Quantization
  (the factory rejects a quantization other than BF16), the FP8 KV cache,
  LoRA and pipeline parallelism are not implemented.
- **Sampling and scheduling.** The tests use greedy on-device sampling
  (`"all_greedy": true`) and synchronous scheduling; non-greedy on-device
  sampling and asynchronous scheduling are untested.
- **The logits at the argmax divergences.** The log does not record the
  logits of the two competing tokens at the 4 divergences of each case, so
  this report gives no FP32, CPU BF16 and Neuron logits for them. It gives
  the gap between the Neuron logits (over 1 BF16 ULP at 2 of the 4 tokens)
  and the errors against FP32 above.
- **The serve outputs** and the 512-token completion of the long-prompt smoke
  are not checked against a reference.
- **The offline `LLM(...)` example in Usage** was not run as written. The
  integration test builds its engine with the same TP, LNC, lengths,
  buckets, `max_pixels` and encoder config, but from a local snapshot of the
  pinned revision, with the logit-validation arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`), its own registration and one decode batch
  bucket per case, and sends its prompts as token ids.
- **Dataset evaluation** (for example an OCR benchmark) was not run, and the
  run times above are not performance measurements.
- **Checkpoints other than `dots-studio/dots.ocr`** are untested.
