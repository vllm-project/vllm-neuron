# LLaVA-NeXT (llava-v1.6-mistral-7b-hf)

This folder serves LLaVA-NeXT with vLLM on AWS Trainium through the
`vllm-neuron` plugin: `llava-hf/llava-v1.6-mistral-7b-hf`, a vision-language
model, in BF16. The model is a CLIP ViT-L/14-336 vision tower (23 of its 24
layers are used), a two-layer GELU projector, and a Mistral-7B text decoder
(32 layers, 32 Q heads, 8 KV heads, head_dim 128, RoPE theta 1e6, full causal
attention). An image becomes one base crop and a grid of 336 x 336 crops
(anyres); the anyres merge removes the padding rows or columns of the grid and
ends each row with an `image_newline` token. A request takes one image and
text, or text only, and gives text out. `src/README.md` describes the
architecture, the image path and the kernel paths.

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
registers `LlavaNextForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `LlavaNextForConditionalGeneration`. This
registration replaces it while the package is installed. The factory keeps
vLLM's multimodal processor of that class (the anyres preprocessing and the
expansion of the `<image>` placeholder) and declares vLLM's multimodal
interface, so the front end accepts images as before. The differences from
vLLM's class:

- An image must come as pixel data. Precomputed image embeddings
  (`image_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` (below): the vision tower runs
  as its own compiled graph, one crop in one attention block, and writes the
  image tokens into an on-device encoder cache.
- A prompt prefills in one step. The factory refuses chunked prefill,
  segmented prefill and prefix caching, because the prefill attention sees
  only the tokens of its own step.
- A list of vision feature layers and the disaggregated encoder roles
  (`mm_encoder_only`, `mm_language_model_only`) are not supported.

The configuration of the tests and of the commands below is tensor
parallelism 16 at LNC 1 on one `trn2.48xlarge`: 16 logical NeuronCores (16
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. The text decoder's 32 Q heads and 8 KV heads give each rank 2 Q heads
and 1 KV head (each KV head is on 2 ranks). The vision tower runs at encoder
TP 1 and encoder DP 16: each rank holds the whole tower and encodes one crop
of each encoder call. The BF16 weights take about 1 GB of text weights and the
0.6 GB vision tower on each rank, in the 12 GiB of HBM of a rank; in the
validation run each worker logged 1.46 GiB of model weights. The model
length is 4096 tokens (the checkpoint's `max_position_embeddings` is 32768),
and each prompt prefills in one step. The integration test checks the logits
up to a context of 2,374 tokens (a 2,358-token image prompt and 16 generated
tokens). The long-prompt serve smoke of the validation report reached 2,842
tokens (a 2,330-token text prompt and 512 generated tokens) with no reference
comparison. Longer contexts are untested.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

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

The model-specific arguments:

- `encoder_neuron_config` compiles the vision tower for one call of 16 crops:
  a crop has 577 tokens (the class token and 24 x 24 patches), padded to one
  640-row attention block, and the 10240-token bucket gives 16 blocks, one on
  each of the 16 encoder DP ranks. An image needs at most 5 crops (the base
  crop and a 2 x 2 grid). The factory rejects an engine without
  `encoder_neuron_config`, an attention block other than 640, and a largest
  bucket that holds fewer than 5 crops.
- `--limit-mm-per-prompt '{"image": 1}'` is the tested setting: one image per
  prompt. One image gives at most 2,928 image tokens.
- `--max-num-batched-tokens 4096` equals `--max-model-len`, so each prompt
  prefills in one step and segmented prefill stays off. The factory rejects a
  `--max-num-batched-tokens` smaller than `--max-model-len`, segmented
  prefill and prefix caching.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `"on_device_sampling_config": {"all_greedy": true}` makes on-device
  sampling greedy, the tested setting. Non-greedy sampling is untested.
- `--no-async-scheduling` and `--dtype bfloat16` are the settings of the
  integration test. The checkpoint stores float16; the model loads it and
  runs in BF16.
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
        "model": "llava-hf/llava-v1.6-mistral-7b-hf",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

An image request goes through `/v1/chat/completions`, here as a base64 data
URL of a local file. The chat template of the checkpoint puts the `<image>`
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
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)        | 2.33 and earlier |
| ---------------------- | -------------------------------------- | ---------------- |
| Trn3                   | Not tested                             | Not tested       |
| Trn2                   | Working (TP 16, LNC 1)                 | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf/tree/2424fdd47412fccc66d91719126b420e9fbd7065>
  — the checkpoint that the tests use, at revision
  `2424fdd47412fccc66d91719126b420e9fbd7065`, which the tests pin. The model
  card's license is `apache-2.0`.

Other LLaVA-NeXT checkpoints (for example the Vicuna, 34B or Llama-3 based
ones) are untested. The config and the factory reject a text activation
other than SiLU, a sliding window, a RoPE type other than `default`, a vision
activation other than `quick_gelu`, a projector activation other than GELU, a
list of vision feature layers, a `vision_feature_select_strategy` other than
`default`, a checkpoint without the `image_newline` parameter, a quantization
other than BF16 or a quantized checkpoint, a missing `encoder_neuron_config`,
an attention block other than one crop, encoder buckets that cannot hold the
crops of one image, the disaggregated encoder roles, the component
data-parallel options, a KV cache dtype other than BF16, speculative decoding,
and a prefill that would not run in one step.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `LLAVA_NEXT_CHECKPOINT_PATH` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 16
and LNC 1 and validates its logits against the HF
`LlavaNextForConditionalGeneration` reference (FP32, and BF16 teacher-forced),
with three prompts at a 4096-token model length, batch 1 and batch 4: the two
text prompts `"The color of the sky is"` (7 tokens) and
`"A short summary of the history of the printing press:"` (12 tokens), and an
image prompt, the chat turn "Describe the picture in one sentence." with a
640 x 480 picture drawn in the test (5 crops, 2,340 image tokens, 2,358 prompt
tokens). Each prompt generates 16 greedy tokens. The test asserts
`result.passed` of `multi_prompt_logit_validation`, and it checks that vLLM
expands the image placeholder to the HF processor's token ids. It needs 16
logical NeuronCores (LNC 1) of one `trn2.48xlarge`. The test registers the
architecture in its own process and fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`. The reference logits go
through the plugin's golden cache (`VLLM_NEURON_GOLDEN_CACHE_DIR`): a run with
the same prompts and picture reads them from the cache instead of running the
reference.

vLLM forks the engine core from the test process, and a forked process hangs
in its first multi-threaded torch op once its parent has run one (torch's CPU
threads use GNU OpenMP, which does not survive a fork). The engine core runs
such an op when it builds its scheduler: it processes a dummy image of the
largest size to size its encoder budget. So the test process runs torch on one
thread with `OMP_NUM_THREADS=1`, and the HF reference runs in a forked child
with the default thread count. Run the integration test in its own pytest
process:

```bash
pytest contrib/models/llava_next/test/integration/test_model.py \
    -v -s --timeout=14400
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory (a multimodal text generation model
  with vLLM's LLaVA-NeXT processor and its `<image>` placeholder), and the
  pinned revision in the tests and this README.
- `test_config.py`: the config of the pinned checkpoint from each config form,
  the rejected configurations, the factory and engine checks, and the weight
  mappings against the tensor names of the pinned checkpoint.
- `test_anyres.py`: for 14 image sizes, the crop grid and crop count against
  transformers, the image token count against the HF processor, and the token
  order against the transformers `pack_image_features` merge; the encoder
  cache write indices; the bucket and call helpers.
- `test_tiny_model_cpu.py`: a tiny random checkpoint (2 text layers, 3 CLIP
  layers) on 2 CPU ranks (TP 2, encoder DP 2) at LNC 1, which the test sets
  for its ranks, so a host that exports `NEURON_LOGICAL_NC_CONFIG=2` runs the
  same setup. The shards of the production `load_weights` put back together
  give the checkpoint; `embed_multimodal` writes image tokens that match the
  HF vision tower, projector and anyres merge; an image prefill with padding
  slots and one decode step give the HF logits. The comparisons are three-way
  (FP32 HF, BF16 HF, the model).
- `test_tiny_e2e_cpu.py`: an image request with the tiny checkpoint through
  vLLM in CPU mode at TP 1, from the front end's processor to the on-device
  encoder cache and the decode steps, against HF in FP32 and BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/llava_next/test/unit -v --timeout=3600
```

On vLLM Neuron 0.32.0.1.3.0, on the host CPU of the `trn2.48xlarge` of the
validation report: 69 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision tower, the image merge and the decoder on the CPU paths of the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

Every result in this section comes from one run of the code and tests in this
folder on one `trn2.48xlarge`, at TP 16 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below. The integration test read its HuggingFace reference logits
from the golden cache (see Results).

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 (vision tower at encoder TP 1, encoder DP 16) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [llava-hf/llava-v1.6-mistral-7b-hf](https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf/tree/2424fdd47412fccc66d91719126b420e9fbd7065)
at revision `2424fdd47412fccc66d91719126b420e9fbd7065`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `LLAVA_NEXT_CHECKPOINT_PATH`. The server loaded the model by
its Hub id with `--revision`, so its config, tokenizer and processor came from
the pinned revision; its weight loader resolves the safetensors files of a Hub
id on the default branch (see Usage), and the log does not show their
revision.

The integration test and the server ran with
`VLLM_NEURON_BACKEND=neuron_native`, `NEURON_LOGICAL_NC_CONFIG=1`,
`VLLM_ENGINE_READY_TIMEOUT_S=10800`, `NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600`
and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600` in the environment, and with
`"logical_nc_config": 1`. `neuron-ls` on the instance reported a
`logical-neuroncore-config` of 2; each worker logged `Compiling at logical NC
config 1` and `Neuron HBM: 1.50 GiB used, 10.50 GiB free (trn2, LNC 1)`, and
the KV cache budget line gives 12.00 GiB of HBM per logical NeuronCore,
1.46 GiB of model weights and 0.04 GiB of encoder cache per rank. Each engine
logged a KV cache of 217,024 tokens. TP 16 uses 16 of the 128 logical
NeuronCores of the instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU of the instance, with `LLAVA_NEXT_CHECKPOINT_PATH` set | 69 passed, 0 failed, 0 skipped (63.43 s), including the tiny-checkpoint image request through vLLM in CPU mode, `test_image_request_matches_hf` (36.24 s) |
| `test_model_accuracy[1-4096]` | TP 16, LNC 1, BF16, batch 1, model length 4,096, one prefill step per prompt (`max_num_batched_tokens` 4,096), vision tower at encoder TP 1 and encoder DP 16 with one 10,240-token encoder bucket, 3 prompts × 16 greedy tokens (`The color of the sky is`, `A short summary of the history of the printing press:`, and the chat turn with the 640 x 480 picture: 5 crops, 2,340 image tokens, 2,358 prompt tokens), on-device greedy sampling | PASSED (145.041 s) on the per-prompt two-way check: 3/3 prompts within every `TOL_MAP` bound; 2 argmax divergences, both within 1 ULP (Δ 0.0000). Also `agg_bc` PASS. Aggregate σ-ratio 1.1401 > 1.0 |
| `test_model_accuracy[4-4096]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (121.741 s) on the per-prompt two-way check: 3/3 prompts within every `TOL_MAP` bound in all 4 rows; 1 argmax divergence in each row, within 1 ULP (Δ 0.0000). Also `agg_bc` PASS. Aggregate σ-ratio 1.1355 > 1.0 |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/llava_next`, which adds the `llava_next_neuron.plugin:register` entry point to `vllm.general_plugins` | passed (3/3 prompts), text only, 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 2,330-token text prompt (a synthetic ledger of 66 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 2,330 prompt tokens in one prefill step; 512 completion tokens (2,842 of the 4,096 positions), `finish_reason` `length`, 7.5 s |

The integration test took 267.69 s for both cases. Neither case ran the
HuggingFace reference: both read the reference logits from the plugin's
golden cache on disk (`VLLM_NEURON_GOLDEN_CACHE_DIR`; the log shows
`[GoldenCache] Disk hit`). The cache key holds the model id, the target dtype
(BF16), the output length, the golden variant and the prompts, with the image
prompt keyed by its question and the SHA-256 of the picture pixels; the entry
was written by `test/llava_next_reference.py` as it is in this folder, from the
pinned revision, and the test checked that the cached prompt ids are the ones
it builds with the HF processor. With an empty cache the test computes the
reference first, in a forked child (see Testing); this run did not exercise
that path. The engine start of each case took 103.36 s and 69.84 s, nearly all
graph compilation (101.99 s and 68.49 s). The server's engine start took
64.65 s (compilation 63.29 s).

Each engine logged `encoder_cache_num_blocks=8`, derived from the scheduler's
encoder cache size of 4096 merged tokens (7 blocks and 1 scratch block). One
block holds 640 rows (`src/README.md`), so the 2,340 image tokens of the test
picture take 4 blocks. Each engine also logged that `num_encoder_input_buckets`
and `encoder_attention_block_size` are deprecated options of
`encoder_neuron_config`, with `encoder_graph_shapes` as their replacement. The
factory rejects `encoder_graph_shapes` (`src/README.md`, Limits), so the
commands and the test set the two options.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`' The ledger above provides a detailed record of trade activi'`. The
completion summarizes the ledger depot by depot. The 400 leading and 200
trailing characters that the smoke keeps quote six records by day, quantity
and item: four as the prompt gives them (records 1, 2, 7 and 39, the last one
cut off after its quantity), and two with another day (317 for the day 307 of
record 57, and 245 for the day 277 of record 14).

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/3, `The color of the sky is` | PASSED | 0.0073 at token 8 | 0.0091 at token 0 | 0.0091 at token 0 | 0.0091 at token 0 | 0.0000 (none) |
| `[1-4096]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0215 at token 1 | 0.0246 at token 1 | 0.0361 at token 1 | 0.0331 at token 1 | 0.0000 (at token 1) |
| `[1-4096]` | 3/3, the image prompt (the picture and `Describe the picture in one sentence.`) | PASSED | 0.0072 at token 3 | 0.0117 at token 13 | 0.0117 at token 13 | 0.0117 at token 13 | 0.0000 (at token 6) |
| `[4-4096]` | 1/3, `The color of the sky is` | PASSED | 0.0073 at token 8 | 0.0091 at token 0 | 0.0091 at token 0 | 0.0091 at token 3 | 0.0000 (none) |
| `[4-4096]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0212 at token 1 | 0.0269 at token 1 | 0.0337 at token 1 | 0.0371 at token 1 | 0.0000 (at token 1, in all 4 rows) |
| `[4-4096]` | 3/3, the image prompt | PASSED | 0.0068 at token 3 | 0.0119 at token 13 | 0.0119 at token 13 | 0.0119 at token 13 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Each case validates 16 generated tokens per prompt in `[1-4096]` and
64 per prompt (16 in each of 4 batch rows) in `[4-4096]`. In `[4-4096]` the
per-row maxima are the same in all 4 rows. Before it compares, the validator
removes a constant shift from the logits; the largest shift was 0.008179,
0.132958 and 0.009246 (prompts 1 to 3) in `[1-4096]`, and 0.007730, 0.128926
and 0.018896 in `[4-4096]`.

Neuron's next token differs from the top-1 token of the CPU BF16 reference at
prompt 2, generated token 1, in both cases (in all 4 rows of `[4-4096]`), and
at prompt 3, generated token 6, in `[1-4096]` only. At each of them the log
gives a divergence of 0.0000: Neuron's logits of its own token and of the
reference's token are equal to the four decimals that the log prints (a
tie), inside the 1-ULP bound. The validator then continues along the
reference tokens (teacher forcing), and the remaining tokens pass. At prompt 2, generated token 1, the CPU BF16
reference is itself far from FP32 (L-inf 0.0486, against at most 0.0059 at
the other 15 tokens). The log does not give the ids of the two tokens or their
FP32 and CPU BF16 logits.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 3/3 prompts: every prompt within every `TOL_MAP` bound, and every
divergence within 1 ULP), and also on `agg_bc` (PASS: the cross-prompt
Bhattacharyya coefficient is at least 0.99 at every generated token; the
lowest is 0.9928, at token 1, in `[1-4096]` and 0.9909, at token 12, in
`[4-4096]`). Either one passes the test. The aggregate σ-ratio is 1.1401 in
`[1-4096]` and 1.1355 in `[4-4096]`, above 1.0, so that criterion did not
pass. Of the validation result, the test asserts only `result.passed`; it
also asserts that vLLM's prompt ids are the HF prompt ids, with the image
placeholder expanded to 2,340 image tokens. It does not assert the per-prompt
FP32 checks, which the log prints for information: `pp_max_l2_1.5x` is 3/3
and `pp_max_linf_1.5x` is 2/3 in both cases (below).

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-4096]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/3 | 0.0062 | 0.0054 | 0.87x | 0.0047 | 0.0047 | 1.00x |
| `[1-4096]` | 2/3 | 0.0486 | 0.0765 | 1.57x | 0.0456 | 0.0576 | 1.26x |
| `[1-4096]` | 3/3 | 0.0104 | 0.0106 | 1.02x | 0.0092 | 0.0086 | 0.93x |
| `[4-4096]` | 1/3 | 0.0062 | 0.0076 | 1.23x | 0.0047 | 0.0052 | 1.11x |
| `[4-4096]` | 2/3 | 0.0486 | 0.0838 | 1.72x | 0.0456 | 0.0568 | 1.25x |
| `[4-4096]` | 3/3 | 0.0104 | 0.0108 | 1.04x | 0.0092 | 0.0091 | 0.99x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. For L2
it holds for all 3 prompts. For L-inf it fails for prompt 2: its largest
Neuron error and its largest CPU BF16 error are both at the divergent
generated token 1, and the ratio is 1.57x in `[1-4096]` and 1.72x in
`[4-4096]` (row 0). `pp_max_linf_2.0x` is 3/3. The static per-prompt checks
`pp_static_0.03` and `pp_static_0.05` (largest Neuron L-inf below 0.03 and
0.05) are 2/3, failing for the same prompt. The per-token checks that the log
prints for information are `pp_tok_linf_1.5x` 1/3 in `[1-4096]` (prompt 2 at
token 1, 1.58x, and prompt 3 at token 1, 1.51x, are over 1.5x) and 2/3 in
`[4-4096]`, and `pp_tok_l2_1.5x`, `pp_tok_linf_2.0x` and `pp_tok_l2_2.0x` 3/3
in both cases. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt,
text only; first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. It is one of the most popular tourist destinations i'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return 0\n    elif n == 1:\n        re'` |

The first output goes on to what Paris is known for, the second counts on to
14, and the third gives the base cases of a Fibonacci function and stops at
the token limit. The smoke checks only that each request returns text; it
compares no output with a reference. The text prompts of the logit test are
the accuracy check of the text path.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `LlavaNextForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | CLIP vision tower, GELU projector, anyres merge and Mistral text decoder, BF16 (the checkpoint stores float16) |
| Parallelism | TP 16 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 1 KV head per rank); vision tower at encoder TP 1 and encoder DP 16 |
| Context length | `--max-model-len 4096`; the logit test checks up to 2,374 positions (the 2,358-token image prompt and 16 generated tokens, plus text prompts of 7 and 12 tokens); the long-prompt serve smoke reached 2,842 positions with no reference comparison; contexts above 2,842 tokens are untested |
| Prefill | One step per prompt (segmented prefill off) |
| Vision encoder | One 336 x 336 crop per 640-row attention block; 16 crops per encoder call; up to 5 crops and 2,928 image tokens per image |
| Registration | `pip install -e contrib/models/llava_next` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 4096`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- Only TP 16 at LNC 1 on one `trn2.48xlarge`, with encoder TP 1 and encoder
  DP 16, ran on Neuron. Other TP degrees, other encoder TP or DP degrees and
  LNC 2 are untested. TP 2 and TP 1 run only in the CPU unit tests, on a tiny
  random-weight checkpoint.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Logit accuracy is checked up to 2,374 positions (the 2,358-token image
  prompt and 16 generated tokens), for the first 16 generated tokens of each
  prompt, and at batch sizes 1 and 4 only. The long-prompt serve smoke
  reached 2,842 positions (a 2,330-token text prompt and 512 generated
  tokens) with no reference comparison. Contexts above 2,842 tokens, and a
  `--max-model-len` above 4096 (up to the checkpoint's 32768), are untested.
- Encoder buckets other than 10240 tokens are untested. The integration test
  runs one image size (640 x 480, 5 crops); the CPU tests run 600 x 320
  (3 crops) with the tiny checkpoint.
- More than one image in one prompt is untested. Precomputed image embeddings
  and the disaggregated encoder roles are not supported.
- No image request went through `vllm serve`: the serve smokes sent text
  prompts only. The image request through `/v1/chat/completions` and the
  offline `LLM(...)` example in Usage were not run as written. The
  integration test builds its engine with the same TP, LNC, lengths, prefill
  bucket and encoder config, but from a local snapshot of the pinned
  revision, with the logit-validation arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`), the decode batch bucket of its case (1 or 4,
  where the commands in Usage use 4) and its own registration, and sends the
  image through `LLM.generate`.
- In the reported run both integration cases read the HuggingFace reference
  from the golden cache, so the reference did not run on the instance, and
  neither did the forked child that computes it (`_run_in_forked_child`).
- The integration test packs the logits with its own
  `_full_vocab_generate_fn` instead of the plugin's
  `create_offline_vllm_generate_fn`, because the model scores 32,064 ids and
  the tokenizer has 32,000 base tokens; see the function's docstring. The
  comparison and the tolerance map are the plugin's.
- Rejected by the factory: quantization, the FP8 KV cache, prefix caching,
  chunked or segmented prefill, and speculative decoding.
- Not tested: LoRA, non-greedy on-device sampling, and a dataset accuracy
  evaluation.
- Other LLaVA-NeXT checkpoints are untested.
