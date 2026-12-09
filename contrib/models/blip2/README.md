# BLIP-2 (blip2-opt-2.7b)

This folder serves BLIP-2 with vLLM on AWS Trainium through the `vllm-neuron`
plugin: `Salesforce/blip2-opt-2.7b`, an image-to-text model, in BF16. The model
has three parts: a ViT-g image encoder (39 layers, hidden size 1408, 16 heads of
head_dim 88, 257 tokens for a 224 x 224 image), a Q-Former (12 layers, hidden
size 768) that turns the image tokens into 32 query embeddings, and a linear
projection into the OPT-2.7B text decoder (32 layers, hidden size 2560, 32
heads of head_dim 80 with no GQA, a ReLU MLP, learned absolute positions and
an LM head tied to the 50,304-row token embedding). A request takes text, or
text with one image, and gives text out. `src/README.md` describes the
architecture, the image path and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/blip2
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Blip2ForConditionalGeneration`, the architecture in the checkpoint's
`config.json`, in every vLLM process: the front end, the engine core and each
Neuron worker. `vllm serve` and `LLM(...)` then find the architecture with no
other setup. `pip uninstall vllm-neuron-contrib-blip2` removes the
registration.

vLLM has its own class for `Blip2ForConditionalGeneration`. This registration
replaces it while the package is installed. The factory keeps vLLM's
multimodal processor of that class (the BLIP image preprocessing to 224 x 224
and the insertion of the 32 image tokens at the start of a prompt with an
image) and declares vLLM's multimodal interface, so the front end accepts
images as before. The differences from vLLM's class:

- An image must come as pixel data. Precomputed image embeddings
  (`image_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` (below): the image encoder (the
  vision tower, the Q-Former and the projection) runs as its own compiled
  graph, one image in each 32-token block, and writes the 32 image embeddings
  into an on-device encoder cache.
- A prompt prefills in one step: the factory refuses a
  `--max-num-batched-tokens` below `--max-model-len`, segmented prefill
  (`kv_segment_size_buckets`) and prefix caching, because the prefill
  attention sees only the tokens of its own step.
- The text model must be OPT: the factory refuses the Flan-T5 BLIP-2
  checkpoints.
- BF16 only: the factory refuses a quantization setting, a quantized
  checkpoint and a KV cache dtype other than BF16. It also refuses speculative
  decoding, decode context parallelism, the Neuron component data parallelism
  (`attention_dp_size`, `embedding_dp_size`, `mlp_dp_size`,
  `lm_head_dp_size`), encoder data parallelism and the disaggregated encoder
  roles. The model has no LoRA support.

The configuration of the tests and of the commands below is tensor
parallelism 16 at LNC 1 on one `trn2.48xlarge`. At LNC 1, the vLLM Neuron
0.32.0.1.3.0 default, the instance has 128 logical NeuronCores, and TP 16 uses
16 of them (16 physical NeuronCores), with 12 GiB of HBM per rank. The BF16
weights are about 7.5 GB, under 1 GB per rank (the Q-Former, about 0.2 GB,
is replicated on each rank). The text model's 32 heads
give each rank 2 query heads and 2 KV heads. The image encoder runs at
encoder TP 16: the vision tower's 16 heads give each rank 1 head; the
Q-Former and the projection are replicated on each rank. The commands set
LNC 1 explicitly with the top-level `"logical_nc_config": 1` key of
`--additional-config`.

### Serve with the OpenAI-compatible server

The first start compiles the 32-layer text graphs and the 39-layer encoder
graph, which can take longer than the default timeouts of vLLM and of the
Neuron compiler. The integration test raises them to these values unless they
are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=10800 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve Salesforce/blip2-opt-2.7b \
    --host 127.0.0.1 \
    --revision 59a1ef6c1e5117b3f65523d1c6066825bcf315e3 \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --chat-template contrib/models/blip2/chat_template.jinja \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"tp_size": 16, "num_encoder_input_buckets": [32], "encoder_attention_block_size": 32}}'
```

Run the command from the repository root, or give the full path of
`chat_template.jinja`.

The model-specific arguments:

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--dtype bfloat16`: the checkpoint stores FP32 weights, and the
  implementation serves BF16 only.
- `--max-model-len 2048` is the `max_position_embeddings` of the OPT text
  model.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step.
- `--no-enable-prefix-caching` is required: the factory refuses prefix
  caching. `--no-async-scheduling` is the setting of the integration test.
- `--limit-mm-per-prompt '{"image": 1}'`: BLIP-2 takes one image per prompt
  (vLLM's BLIP-2 processor supports at most one).
- `--chat-template contrib/models/blip2/chat_template.jinja`: the checkpoint
  ships no chat template. This one renders a user turn as the BLIP-2
  question-answer prompt `Question: <text> Answer:` after the BOS token `</s>`,
  which is the prompt that the transformers `Blip2Processor` builds from that
  text. A chat request adds no special tokens to the rendered prompt by
  default (`add_special_tokens` is false), so the template writes the BOS
  token. Without `--chat-template`, vLLM uses its own BLIP-2 fallback template,
  which renders the same text without the BOS token. The template renders user
  and assistant turns only.
- `encoder_neuron_config` compiles the image encoder for one 32-token block
  (one image) at encoder TP 16. `"tp_size": 16` is required: without it the
  plugin runs the encoder at TP 1 with encoder data parallelism, which the
  factory refuses.
- `"logical_nc_config": 1` sets LNC 1 (see above).
- The bucket lists compile one prefill size and one decode batch size.
- `"on_device_sampling_config": {"all_greedy": true}` makes on-device sampling
  greedy, the tested setting. Non-greedy sampling is untested.
- `--revision` pins the revision that vLLM reads from the Hub. The
  integration test serves a local snapshot of that revision.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Salesforce/blip2-opt-2.7b",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

A text prompt runs the OPT text decoder alone. A chat request takes a question
and at most one image, here a local PNG file:

```bash
IMAGE=$(base64 -w 0 photo.png)
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Salesforce/blip2-opt-2.7b",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMAGE"'"}},
            {"type": "text", "text": "What colors are in this image?"}
        ]}],
        "max_tokens": 32,
        "temperature": 0
    }'
```

With the template, the server gives this request the prompt tokens of the
offline example below: the 32 image tokens, the BOS token, then
`Question: What colors are in this image? Answer:`.

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the three timeouts above in the environment for the first, compiling run):

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="Salesforce/blip2-opt-2.7b",
    revision="59a1ef6c1e5117b3f65523d1c6066825bcf315e3",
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
            "tp_size": 16,
            "num_encoder_input_buckets": [32],
            "encoder_attention_block_size": 32,
        },
    },
)

# The BLIP-2 question-answer format. vLLM's processor puts the 32 image tokens
# before the prompt.
image = Image.open("photo.png").convert("RGB")
outputs = llm.generate(
    [
        {
            "prompt": "Question: What colors are in this image? Answer:",
            "multi_modal_data": {"image": image},
        }
    ],
    SamplingParams(temperature=0.0, max_tokens=32),
)
print(outputs[0].outputs[0].text)
```

The checkpoint's EOS is the newline token, so a short answer ends at the
first newline.

Without the install, copy `src/` into your application as a package and
register the factory before you construct `LLM(...)`:
`ModelRegistry.register_model("Blip2ForConditionalGeneration",
Blip2ForConditionalGeneration)` (option 1 in
[contrib/README.md](../../README.md), "How do I register a custom model with
vLLM?"). That registration reaches vLLM's engine-core and worker processes
only through the default `fork` start method. With
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 16, LNC 1)          | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/Salesforce/blip2-opt-2.7b/tree/59a1ef6c1e5117b3f65523d1c6066825bcf315e3>
  — the checkpoint that the tests use, at revision
  `59a1ef6c1e5117b3f65523d1c6066825bcf315e3`, which the tests pin (FP32, 2
  safetensors files, about 15 GB). The model card's license is `mit`.

Other `Blip2ForConditionalGeneration` checkpoints (for example the larger OPT
variant or the fine-tuned COCO checkpoints) are untested. The config and the
factory refuse a text model other than OPT (the Flan-T5 checkpoints), an OPT
model with a `project_in` / `project_out` layer, post-LayerNorm, no biases or
an activation other than ReLU, a vision tower without the QKV bias or with an
activation other than the exact GELU, the InstructBLIP Q-Former text input, a
quantization other than BF16, a quantized checkpoint, a checkpoint whose
tensors do not match the BLIP-2 OPT layout, a missing `encoder_neuron_config`,
an encoder block other than the 32 query tokens, encoder buckets that are not
multiples of 32, `encoder_graph_shapes`, an encoder cache block other than 32,
encoder data parallelism, the disaggregated encoder roles, a KV cache dtype
other than BF16, chunked or segmented prefill, prefix caching, speculative
decoding, decode context parallelism and the Neuron component data
parallelism.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at
TP 16 and LNC 1 on one `trn2.48xlarge` and validates its logits against a CPU
reference, at a 2048-token model length, batch 1 and batch 4 (each prompt in
4 sequences): the two text prompts
`"The human genome contains approximately three billion base pairs of DNA, encoding the genetic instructions for building and maintaining a human organism."`
and `"A short summary of the history of the printing press:"` (25 and 12
tokens with BOS), and an image prompt, the question
`"Question: What colors are in this image? Answer:"` with a 224 x 224 picture
that the test draws in code (44 tokens: 32 image tokens, BOS and 11 text
tokens). Each prompt generates 16 greedy tokens, and each prompt prefills in
one step. The genome sentence replaces the template prompt
`"The color of the sky is"`, and the question replaces
`"Question: What is shown in this image? Answer:"`: on each of those the
transformers BF16 model of this checkpoint on a host CPU (AMD EPYC 9R14) is
itself off FP32. At the fifth generated token FP32 scores `"It"` 16.4246 and
`"I"` 16.4216, and BF16 (ULP 0.125 there) gives both 16.375 and picks `"I"`;
at the second, FP32 scores `" square"` 14.6734 and `" red"` 14.6343, and BF16
(ULP 0.0625) gives both 14.625 and picks `" red"`. The reference is the
transformers `Blip2ForConditionalGeneration` (eager attention) at the pinned
revision: its OPT language model for a text prompt and the whole model with
the picture for the image prompt, in FP32 and in BF16
(`test/blip2_reference.py`). The test asserts `result.passed` of
`multi_prompt_logit_validation` with the template's tolerance map (top-K
bounds 0.03, 0.05, 0.08 and 0.09 with an atol of 1e-5). `result.passed` is
true when every prompt passes the two-way check against those bounds, or when
the aggregate σ-ratio is at most 1.0, or when the aggregate Bhattacharyya check
passes. It also checks that vLLM puts the image tokens at the positions of the
reference prompt. It reads the checkpoint from `BLIP2_CHECKPOINT_PATH` (a
local snapshot of the pinned revision) when it is set, and downloads the
pinned revision (about 15 GB) otherwise. It registers the architecture in its
own process and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or
`fork`.

vLLM forks the engine core from the test process, and a forked process hangs
in its first multi-threaded torch op once its parent has run one (torch's CPU
threads use GNU OpenMP, which does not survive a fork). The engine core runs
such an op at startup, when it processes a dummy image of the largest size.
So the test process runs torch on one thread with `OMP_NUM_THREADS=1`, and the
reference runs in a forked child on the default thread count. Run the
integration test in its own pytest process:

```bash
BLIP2_CHECKPOINT_PATH=/path/to/blip2-opt-2.7b VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/blip2/test/integration/test_model.py \
    -v -s --timeout=10800
```

The reference runs the 3.8B-parameter model on the host CPU in FP32 and in
BF16 before the engine starts, and each case compiles its graphs, so the
timeout is long. The `--timeout` option comes from the `pytest-timeout` plugin
(`pip install pytest-timeout`).

Logit accuracy is tested for these short prompts only (at most 44 prompt
tokens and 60 positions with the generated tokens). Longer prompts and
contexts, up to the 2048-token model length, are untested.

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device and no checkpoint
download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/blip2/test/unit -v --timeout=3600
```

- `test_config_and_registration.py` (41 tests): the entry point, the lazy and
  repeatable `register()`, vLLM's view of the factory (a multimodal text
  generation model with vLLM's BLIP-2 processor), and the pinned revision in
  the tests and this README; the config of the pinned `config.json`, read as a
  plain dict and through the transformers `Blip2Config`; each checkpoint
  variant and Neuron or engine setting that the config and the factory refuse,
  and the setup that the factory accepts; the kernel routing of
  `src/kernel_routing.py`; the TP 16 head split and parameter shapes of one
  rank; the weight mappings against the tensors of the transformers model (all
  1,247 checkpoint keys); the weight loaders, whose 16 shards put the
  checkpoint tensors back together; and the encoder runs of
  `embed_multimodal`, which split the images of one step into runs of the
  largest bucket and write the pad images to the scratch block.
- `test_chat_template.py` (2 tests): the text that `chat_template.jinja`
  renders for one and for several turns, and the prompt tokens that vLLM's
  server chat path (the preprocessing of `/v1/chat/completions`) gives a text
  request and an image request with the tiny random checkpoint of
  `test_tiny_e2e.py`: the tokens of the same text prompt in the offline API
  (the image tokens, one BOS, then the text). The test also checks that vLLM's
  fallback template renders the same text without the BOS token.
- `test_tiny_e2e.py` (1 test): the full vLLM pipeline on CPU at TP 2 and
  encoder TP 2 with a tiny random checkpoint that keeps the head dimensions of
  the real model (text head_dim 80 with 2 heads on each rank, vision head_dim 88
  with 1 head on each rank): registration, vLLM's BLIP-2 processor, the
  FP32-to-BF16 load, the encoder warmup, the image encoder run into the encoder
  cache, the prefill with the image merge and padding slots (-1), 8 decode
  steps across a KV block boundary, and on-device greedy sampling, for an image
  prompt and a text prompt. The raw logits of the whole vocabulary match the
  transformers model three-way (FP32 reference, BF16 reference, the model).

On vLLM Neuron 0.32.0.1.3.0, on the host CPU of the `trn2.48xlarge` of the
validation report: 44 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_e2e.py` checks the image
encoder, the image merge and the decoder on the CPU paths of the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-09)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 (encoder TP 16) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The checkpoint is `Salesforce/blip2-opt-2.7b` at revision
`59a1ef6c1e5117b3f65523d1c6066825bcf315e3`. TP 16 at LNC 1 uses 16 of the 128
logical NeuronCores, and each worker reports 12 GiB of HBM at LNC 1.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (`VLLM_NEURON_BACKEND` unset, which selects `neuron_native`) | 44 passed, 0 failed, 0 skipped (42.80 s) |
| `test_model_accuracy[1-2048]` | TP 16, LNC 1, encoder TP 16, BF16, batch 1, model length 2,048, one prefill step per prompt, 3 prompts (25, 12 and 44 tokens) × 16 greedy tokens, on-device greedy sampling | PASSED (173.28 s) on the per-prompt two-way check: 3/3 prompts within every `TOL_MAP` bound, one argmax divergence (prompt 1, generated token 7) with a gap of 0.0000, within the 1-ULP bound. The aggregate σ-ratio, 1.0295, is above 1.0, and `agg_bc` is FAIL |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (296.36 s) on the per-prompt two-way check: 3/3 prompts within every `TOL_MAP` bound, argmax divergences at generated token 7 of prompt 1 in all 4 rows, with gaps of 0.0000, within the 1-ULP bound. The aggregate σ-ratio, 1.0280, is above 1.0, and `agg_bc` is FAIL |
| `vllm serve` smoke | The serve command under Usage, with the timeout variables, after `pip install --no-deps -e contrib/models/blip2`; `/v1/completions`, the 3 raw text prompts, `temperature` 0, `max_tokens` 32 | 3/3 requests completed (3, 32 and 32 completion tokens): `' Paris.'`, the count from 6 to 21, and 32 spaces for `def fibonacci(n):`, which is also the greedy output of the transformers model (below) |
| `vllm serve` chat smoke | The same server; `/v1/chat/completions` through `chat_template.jinja`, `temperature` 0, `max_tokens` 32: the 3 prompts as user turns, and 1 request with a 640 x 320 PNG of text | 4/4 non-empty answers (3, 32, 2 and 10 completion tokens for prompts of 10, 15, 12 and 45 tokens), the same 4 answers as the transformers FP32 model (below) |
| `vllm serve` long-prompt smoke | The same server; `/v1/completions` with a 1,471-token text prompt (a synthetic ledger of 57 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: one prefill step, 512 completion tokens (1,983 of the 2,048 positions), `finish_reason` `length`, 24.3 s |

Both integration cases read the CPU references from the golden cache of
`get_cached_reference_goldens` (the same prompts, picture and revision), so
the case times do not include the reference runs.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The human genome contains approximately three billion base pairs …` | PASSED | 0.0070 at token 3 | 0.0116 at token 11 | 0.0116 at token 11 | 0.0129 at token 3 | at token 7, gap 0.0000 |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0097 at token 0 | 0.0097 at token 0 | 0.0147 at token 0 | 0.0168 at token 0 | none |
| `[1-2048]` | 3/3, the test picture and `Question: What colors are in this image? Answer:` | PASSED | 0.0149 at token 5 | 0.0235 at token 0 | 0.0235 at token 0 | 0.0239 at token 5 | none |
| `[4-2048]` | 1/3, `The human genome contains approximately three billion base pairs …` | PASSED | 0.0073 at token 3 | 0.0116 at token 11 | 0.0116 at token 11 | 0.0142 at token 3 | at token 7 in all 4 rows, gap 0.0000 |
| `[4-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0097 at token 0 | 0.0097 at token 0 | 0.0147 at token 0 | 0.0168 at token 0 | none |
| `[4-2048]` | 3/3, the test picture and `Question: What colors are in this image? Answer:` | PASSED | 0.0149 at token 5 | 0.0235 at token 0 | 0.0235 at token 0 | 0.0249 at token 5 | none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound, and the 4
rows of `[4-2048]` give the same maxima.

The argmax divergence is the gap between the Neuron logits of the Neuron
greedy token and of the CPU BF16 argmax, where the two tokens differ. At
generated token 7 of the genome sentence the two Neuron logits are equal
(0.0000), within the 1-ULP bound, in both cases and in all 4 rows of
`[4-2048]`; the validator then continues along the reference tokens. That
token is the closest call of the prompt for the reference too: the
transformers FP32 model scores `" major"` 13.1980 and `" main"` 13.1832, and
its BF16 model on a host CPU (AMD EPYC 9R14) gives both 13.1875 (ULP 0.0625
there). The log does not name the Neuron token.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 3/3 prompts). Neither aggregate rule passes them: the aggregate
`agg_sigma_ratio` is 1.0295 (`[1-2048]`) and 1.0280 (`[4-2048]`), both above
1.0, and `agg_bc` is FAIL. The per-prompt checks against the FP32 reference,
which the test does not assert, give `pp_max_l2_1.5x` 3/3 and
`pp_max_linf_1.5x` 2/3 in both cases:

| Case | Prompt | CPU BF16 L∞ | Neuron L∞ | Ratio | CPU BF16 L2 | Neuron L2 | Ratio |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, genome sentence | 0.0105 (token 3) | 0.0075 (token 0) | 0.71x | 0.0152 (token 9) | 0.0104 (token 13) | 0.68x |
| `[1-2048]` | 2/3, printing press | 0.0104 (token 0) | 0.0106 (token 0) | 1.02x | 0.0147 (token 13) | 0.0137 (token 0) | 0.93x |
| `[1-2048]` | 3/3, image prompt | 0.0142 (token 7) | 0.0237 (token 8) | 1.67x | 0.0265 (token 8) | 0.0302 (token 8) | 1.14x |
| `[4-2048]` | 1/3, genome sentence | 0.0105 (token 3) | 0.0075 (token 0) | 0.71x | 0.0152 (token 9) | 0.0104 (token 13) | 0.68x |
| `[4-2048]` | 2/3, printing press | 0.0104 (token 0) | 0.0106 (token 0) | 1.02x | 0.0147 (token 13) | 0.0137 (token 0) | 0.93x |
| `[4-2048]` | 3/3, image prompt | 0.0142 (token 7) | 0.0215 (token 8) | 1.51x | 0.0265 (token 8) | 0.0303 (token 8) | 1.14x |

L∞ is max|error| / max|FP32| and L2 is ‖error‖ / ‖FP32‖ of one generated
token against the transformers FP32 reference; each cell is the largest value
over the 16 generated tokens. The image prompt misses `pp_max_linf_1.5x`
(1.67x and 1.51x).

#### Serve smoke

`/v1/completions` to the server under Usage, `temperature` 0, `max_tokens`
32, the raw text prompts:

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris.'` (the whole output) |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,'` (the whole output) |
| `def fibonacci(n):` | `'                                '` (32 spaces, the whole output) |

The transformers model of the pinned revision on a host CPU gives the same
three greedy outputs in FP32 and in BF16; for `def fibonacci(n):` its FP32
model scores `' '` 14.2088 and `'\n'` 14.1825 at the first step and then
continues with spaces. A batched request of the three prompts (`max_tokens`
16) returned a prefix of each output.

The chat smoke sends the same prompts as user turns to
`/v1/chat/completions` (`temperature` 0, `max_tokens` 32), which
`chat_template.jinja` renders as `Question: <text> Answer:` after the BOS
token, and one request with a 640 x 320 PNG of black text on white,
`INVOICE 2041` above `Total: 37.50`, and the question
`What text is written in this image?`:

| Request | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris.'` |
| `1, 2, 3, 4, 5,` | `' 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,'` |
| `def fibonacci(n):` | `' n'` |
| the PNG and `What text is written in this image?` | `' invoice 2441 total, $37,500'` |

Each cell is the whole output; all but the count end at the newline, the
checkpoint's EOS. With the same prompt tokens and pixels, the transformers
FP32 model on a host CPU gives the same four outputs, including the misread
`2441` and `$37,500`; its BF16 model gives the same three text outputs and
`' invoice 2441 total, $3750'`.

The long-prompt smoke checks only that all 512 tokens come back. Its output
starts with `' The depot in Quito sold 955 units of tea. The road was mudd'`
and repeats that sentence.

### Exceptions

These are untested or not supported:

- Other TP degrees and other LNC settings. TP 2 runs only in the CPU unit
  tests.
- Trn3, other instance types and other vLLM Neuron versions.
- Prompts longer than 44 tokens: logit accuracy at longer contexts, up to the
  2048-token model length, is untested. The long-prompt serve smoke (1,471
  prompt tokens, 512 generated) checks only that the tokens come back.
- Image requests through the OpenAI-compatible server other than the one
  request of the chat smoke, whose answer is not compared with reference
  logits, and more than one image in a prompt (vLLM's BLIP-2 processor takes
  one).
- System messages in a chat request: the chat template does not render them.
- The offline `LLM(...)` example as written: the integration test builds the
  same engine from a local snapshot, with `max_logprobs=-1` and
  `logprobs_mode="raw_logits"`, and sends the picture through `LLM.generate`.
- Quantization and the FP8 KV cache (refused).
- Prefix caching, chunked prefill and segmented prefill (refused).
- LoRA, speculative decoding and non-greedy on-device sampling.
- Encoder data parallelism and the disaggregated encoder roles (refused).
- Dataset evaluation (for example image captioning or VQA scores).
