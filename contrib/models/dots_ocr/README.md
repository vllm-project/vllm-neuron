# dots.ocr (`dots-studio/dots.ocr`)

Serve `dots-studio/dots.ocr` with vLLM on AWS Trainium through the
`vllm-neuron` plugin, in BF16: the vision tower (42 ViT layers with 2D RoPE
and a 2 x 2 patch merger) and the Qwen2 text stack (28 layers, GQA attention
with 12 Q heads and 2 KV heads of 128, a bias on Q, K and V, a SiLU gated MLP
and an untied LM head). A request takes text, or one image and text, and gives
text. `src/README.md` describes the architecture, the kernel paths and the
per-feature status.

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
`config.json`, in every vLLM process. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `DotsOCRForCausalLM`, and this registration
replaces it while the package is installed. The Neuron class keeps vLLM's
multimodal processor (`Qwen2VLMultiModalProcessor` with
`DotsOCRProcessingInfo`) and image placeholder string, so the front end
handles a request as before. The vision tower runs as its own compiled graph
and writes the image tokens into an on-device encoder cache, so the engine
needs an `encoder_neuron_config` (below). The checkpoint ships its config
class as remote code (`configuration_dots.py`), so the engine also needs
`--trust-remote-code`.

The tested configuration is TP 2 at LNC 1 on one `trn2.48xlarge` (6 Q heads
and 1 KV head per rank, and 6 of the 12 vision heads per rank at encoder TP
2), with a 2048-token model length and each prompt prefilled in one step.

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
  of 2048 patch rows at encoder TP 2. One image takes one block.
- `--mm-processor-kwargs '{"max_pixels": 401408}'` (2048 patches of 14 x 14
  pixels) makes the image processor resize a larger image to fit one block.
  Without it, an image of more than 2048 patches fails with `No vision bucket
  of [2048] holds <n> patches in 1 attention blocks of 2048`.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a smaller value unless segmented
  prefill is on, because a later chunk would not see the earlier ones.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `--revision` pins the config, the remote config code and the tokenizer. The
  vLLM Neuron weight loader reads the safetensors files of a Hub id from the
  default branch; to serve the weights of the pinned revision, download it
  and pass its local directory as the model.

Each image takes one whole block of the on-device encoder cache, and the
plugin derives one block from the scheduler's encoder budget of 2048 tokens.
Two different images in flight at the same time then stop the encoder step
with `Encoder cache full: cannot allocate mm_hash=...`. To serve more than
one image at a time, set `encoder_cache_num_blocks` in `encoder_neuron_config`
to the number of images in flight plus one (the scratch block); this setting
is untested.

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

The tests load this folder's code by file location through
`test/_local_src.py`, so they need neither the `pip install` nor the
repository root on `sys.path`; collect one contrib model per pytest
invocation, or pass `--import-mode=importlib`. They read the pinned checkpoint
from `DOTS_OCR_CHECKPOINT_DIR` (a local snapshot of the pinned revision) when
it is set, and from the HuggingFace Hub otherwise.

`test/integration/test_model.py` serves the model through `LLM(...)` at TP 2
and LNC 1, batch 1 and 4, and validates 16 greedy tokens of three prompts
against a HuggingFace reference (transformers `Qwen2ForCausalLM` for the text
stack, the checkpoint's remote-code `DotsVisionTransformer` for the image
embeddings): two short text prompts, and an OCR request with a 448 x 448
document page drawn in the test (1024 patches, 256 image tokens).
`result.passed` of `multi_prompt_logit_validation` holds when every prompt
passes the two-way check against `TOL_MAP` or when an aggregate check passes,
so the test also asserts `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every
prompt, and that vLLM expands the image placeholder to the HF prompt ids. It
needs 2 NeuronCores. It registers the architecture in its own process, so it
fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/dots_ocr/test/integration/test_model.py \
    -v -s --timeout=10800
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, `register()`, vLLM's view of the
  factory (a multimodal text generation model), and the pinned revision.
- `test_config.py`: the config parse, the rejected configurations, the weight
  mappings against the pinned checkpoint, and the vision helpers (image
  packing, attention bounds, 2D RoPE against the remote-code vision tower).
- `test_tiny_model_cpu.py`: a tiny random checkpoint (2 text and 2 vision
  layers) on 2 CPU ranks: the weight shards, the image tokens, an OCR prefill
  and four decode steps against HF (three-way).
- `test_tiny_e2e_cpu.py`: an OCR request with the tiny checkpoint through
  vLLM in CPU mode at TP 1, against HF in FP32 and BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/dots_ocr/test/unit -v --timeout=3600
```

`test_tiny_e2e_cpu.py` runs its engine at LNC 1 whatever the host sets; the
other unit tests run at the LNC of the host.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision tower, the image merge and the decoder on the CPU paths of the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

One run on one `trn2.48xlarge` at TP 2 and LNC 1: the unit tests on the host
CPU, the integration test, then the serve command under Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 2 (encoder TP 2) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

The tests read a local snapshot of the pinned revision through
`DOTS_OCR_CHECKPOINT_DIR`; the server took the config, the remote config code
and the tokenizer through `--revision` and the weights by the Hub id. The
integration test and the server ran with `VLLM_NEURON_BACKEND=neuron_native`,
`NEURON_LOGICAL_NC_CONFIG=1` and the timeouts under Usage. Each worker logged
`Neuron HBM: 2.85 GiB used, 9.15 GiB free (trn2, LNC 1)`, with 2.83 GiB of
model weights and 0.01 GiB of encoder cache in the 12.00 GiB of HBM of its
logical core, and the engine logged a KV cache of 248,032 tokens.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU, LNC 2 environment (`test_tiny_e2e_cpu.py` sets LNC 1 for its engine) | 22 passed, 0 failed, 0 skipped (53.18 s): 13 in `test_config.py`, 4 in `test_registration.py`, 1 in `test_tiny_e2e_cpu.py`, 4 in `test_tiny_model_cpu.py` |
| `test_model_accuracy[1-2048]` | TP 2 and encoder TP 2, LNC 1, BF16, batch 1, model length 2,048, single-step prefill, 3 prompts (6, 11 and 268 tokens, the last with a 448 x 448 page) × 16 greedy tokens, on-device greedy sampling | PASSED (263.684 s) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (259.471 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/dots_ocr` | passed (3/3 prompts), 32, 32 and 28 completion tokens |
| `vllm serve` long-prompt smoke | The same server; a 248-token text prompt (a synthetic ledger of 7 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 512 completion tokens (760 of the 2,048 positions), `finish_reason` `length`, 7.7 s |

No image request went through the server. The long-prompt smoke checks only
the lengths and the finish reason; its completion starts
`' The report should include the total weight of goods shipped'`.

#### Logit validation

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). `[1-2048]` and `[4-2048]` give the same values, in every batch row of
`[4-2048]`:

| Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|
| 1/3, `The color of the sky is` | FAILED | 0.0354 (> 0.03) at token 0 | 0.0589 (> 0.05) at token 0 | 0.0989 (> 0.08) at token 0 | 0.0896 at token 0 | 0.1875 at token 0 (> 1 ULP); 0.0625 at token 5 (within 1 ULP) |
| 2/3, `A short summary of the history of the printing press:` | FAILED | 0.0611 (> 0.03) at token 0 | 0.1313 (> 0.05) at token 14 | 0.1699 (> 0.08) at token 0 | 0.1902 (> 0.09) at token 0 | 0.1250 at token 15 (> 1 ULP); 0.0625 at token 5 (within 1 ULP) |
| 3/3, the OCR prompt (page and question) | FAILED | 0.1990 (> 0.03) at token 3 | 0.1990 (> 0.05) at token 3 | 0.1990 (> 0.08) at token 3 | 0.2360 (> 0.09) at token 3 | none |

Every prompt fails the two-way check (generated tokens with an error over a
bound or a divergence: 5 of 16 for prompt 1, 12 of 16 for prompt 2 and 11 of
16 for prompt 3), so both cases pass `result.passed` on the aggregate
σ-ratio, 0.7268 ≤ 1.0: the RMS of the Neuron errors against FP32 over every
prompt, batch row and generated token, divided by the RMS of the CPU BF16
errors against FP32. `agg_bc` is FAIL in both. The asserted
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 3/3 in both cases.

The argmax divergence is the gap between the Neuron logits of Neuron's top-1
and the reference's top-1 token, against 1 BF16 ULP at their magnitude; the
validator then continues along the reference tokens. The errors against the
FP32 reference at the 4 divergences (batch row 0):

| Prompt, token | Gap of the Neuron logits | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 | BC |
|---|---|---|---|---|---|---|---|---|
| 1/3, token 0 | 0.1875 (> 1 ULP) | 0.0955 | 0.0164 | 0.17x | 0.0399 | 0.0081 | 0.20x | 0.7347 |
| 1/3, token 5 | 0.0625 (within 1 ULP) | 0.0597 | 0.0218 | 0.37x | 0.0334 | 0.0110 | 0.33x | 0.8299 |
| 2/3, token 5 | 0.0625 (within 1 ULP) | 0.0754 | 0.0150 | 0.20x | 0.0438 | 0.0247 | 0.56x | 0.7042 |
| 2/3, token 15 | 0.1250 (> 1 ULP) | 0.0728 | 0.0138 | 0.19x | 0.0844 | 0.0152 | 0.18x | 0.7019 |

At all 4 tokens, Neuron is closer to the FP32 reference than the CPU BF16
reference is, in L-inf and in L2.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; the same in both cases):

| Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|
| 1/3 | 0.0955 (token 0) | 0.0288 (token 13) | 0.30x | 0.0586 (token 3) | 0.0380 (token 12) | 0.65x |
| 2/3 | 0.2004 (token 0) | 0.0347 (token 14) | 0.17x | 0.2095 (token 0) | 0.1356 (token 14) | 0.65x |
| 3/3 | 0.2019 (token 3) | 0.0468 (token 3) | 0.23x | 0.3225 (token 3) | 0.3590 (token 3) | 1.11x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. Token
by token, the largest Neuron / CPU BF16 ratios are 0.53x for L-inf (generated
token 0 of prompt 3) and 1.11x for L2 (generated token 3 of prompt 3,
Bhattacharyya coefficient 0.2547). The checks that the log prints for
information, in both cases: `pp_max_linf_2.0x`, `pp_max_l2_2.0x`,
`pp_tok_linf_1.5x`, `pp_tok_linf_2.0x`, `pp_tok_l2_1.5x`, `pp_tok_l2_2.0x`
and `pp_static_0.05` 3/3, `pp_static_0.03` 1/3, and `agg_linf_1.2x`,
`agg_linf_1.5x`, `agg_l2_1.2x` and `agg_l2_1.5x` PASS.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. One request
with all 3 prompts at `max_tokens` 16 returned the start of each output.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris, which is located in the Paris region. The capital of'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n == 1: \n        return 1 \n    else: \n        retur'` |

The smoke checks that each request returns a non-empty completion; the logit
test is the accuracy check.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `DotsOCRForCausalLM` (the `architectures` field of the checkpoint) |
| Implementation | Vision tower and Qwen2 text stack, BF16 |
| Tested configuration | TP 2 at LNC 1 on one `trn2.48xlarge` (6 Q heads and 1 KV head per rank), encoder TP 2 (6 vision heads per rank), `--max-model-len 2048`, one prefill step per prompt (segmented prefill off), batch 1 and 4 |
| Vision tower | One 2048-row attention block per image; `max_pixels` 401408 (2048 patches of 14 x 14 pixels) |
| Context length | The logit test validates up to 284 positions (268 + 16); logit accuracy above 284 positions is untested |
| Registration | `pip install -e contrib/models/dots_ocr` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--trust-remote-code`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, `--mm-processor-kwargs '{"max_pixels": 401408}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- **Parallelism and LNC.** TP 2 and encoder TP 2 at LNC 1 on one
  `trn2.48xlarge` is the only device setup. TP 1 and encoder TP 1 run in the
  CPU tests only, with a tiny checkpoint. Other TP and encoder TP degrees,
  encoder data parallelism and LNC 2 are untested on a device, and so is
  `"logical_nc_config": 1` alone in an environment that presets
  `NEURON_LOGICAL_NC_CONFIG=2` (the run also set the variable).
- **Trn3 and other plugin versions.** No Trn3 run, and no run on a vLLM
  Neuron version other than 0.32.0.1.3.0.
- **Context and batch.** The logit test covers at most 284 positions under a
  2,048-token `max_model_len`, at batch 1 and 4; logit accuracy for longer
  sequences and other batch sizes is untested. The long-prompt serve smoke
  reaches 760 positions with a text prompt and checks only the lengths and the
  finish reason. A `--max-model-len` above 2048, up to the checkpoint's
  131072, is untested.
- **Images.** The device run validated one 448 x 448 page, sent with the
  prompt token ids through `LLM.generate`. Other image sizes, and encoder
  buckets and attention blocks other than 2048, are untested on a device (the
  CPU tests run 224 x 280 with the tiny checkpoint). Image requests through
  the OpenAI-compatible server, including `/v1/chat/completions`, more than
  one image in one prompt, and more than one different image in flight are
  untested (see the encoder cache note under Usage). Video input,
  precomputed image embeddings and the disaggregated encoder roles are not
  supported.
- **Not tested:** segmented (chunked) prefill (implemented; the factory
  rejects a chunked prefill without it), prefix caching, speculative
  decoding, non-greedy on-device sampling and asynchronous scheduling.
- **Not implemented:** quantization other than BF16, the FP8 KV cache, LoRA
  and pipeline parallelism.
- **Usage examples.** The offline `LLM(...)` example was not run as written.
  The integration test builds its engine with the same TP, LNC, lengths,
  buckets, `max_pixels` and encoder config, from a local snapshot of the
  pinned revision, with the logit-validation arguments and one decode batch
  bucket per case, and sends its prompts as token ids.
- **No dataset evaluation** (for example an OCR benchmark) and no
  performance measurement; the serve outputs are not checked against a
  reference.
- **Checkpoints other than `dots-studio/dots.ocr`** are untested.
