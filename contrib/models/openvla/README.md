# OpenVLA (openvla-7b)

Serve OpenVLA (`openvla/openvla-7b`), a vision-language-action model, in BF16
with vLLM on AWS Trainium through the `vllm-neuron` plugin. The model is a
fused vision backbone of two ViT towers (DINOv2 ViT-L/14 with register tokens
and SigLIP So400m/14), a 3-layer MLP projector and a Llama-2-7B language model.
A request takes text, or text with one 224 x 224 image. For a robot instruction
with a camera image, the model predicts the robot action as action tokens; the
checkpoint's action statistics (`norm_stats`) turn those tokens into robot
actions on the client side, which this folder does not do. `src/README.md`
describes the architecture, the image path and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/openvla
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `OpenVLAForActionPrediction`, the architecture in the checkpoint's
`config.json`, in every vLLM process. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `OpenVLAForActionPrediction`, which builds the
vision towers with `timm`; this registration replaces it while the package is
installed. The factory keeps vLLM's OpenVLA multimodal processor (the 6-channel
DINOv2- and SigLIP-normalized image preprocessing, and the 256 image tokens
inserted right after BOS), so the front end accepts images as before. The
differences from vLLM's class:

- `timm` is not needed: `src/` builds the vision towers itself.
- An image must come as pixel data; precomputed `image_embeds` raise an error.
- The engine needs an `encoder_neuron_config` (below). The vision backbone runs
  as its own compiled graph, one image in each 256-token attention block,
  sharded over all ranks, and writes the image tokens into an on-device encoder
  cache.
- A prompt prefills in one step: the factory refuses a
  `--max-num-batched-tokens` below `--max-model-len`, segmented prefill
  (`kv_segment_size_buckets`) and prefix caching.
- BF16 only. The other settings that the factory refuses are listed under
  Exceptions.

The tested configuration is TP 16 at LNC 1 on one `trn2.48xlarge`: 16 of the
128 logical NeuronCores, with 12 GiB of HBM per rank and about 1 GB of the
15 GB of BF16 weights per rank. Each rank holds 2 Q heads and 2 KV heads of the
text model, and 1 head of each vision tower at encoder TP 16. The commands set
LNC 1 explicitly with the top-level `"logical_nc_config": 1` key of
`--additional-config`.

### Serve with the OpenAI-compatible server

The first start compiles the 32-layer text graphs and the 49-block vision
graph, which takes longer than the default timeouts of vLLM and of the Neuron
compiler. The integration test uses these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=10800 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve openvla/openvla-7b \
    --host 127.0.0.1 \
    --revision 47a0ec7fc4ec123775a391911046cf33cf9ed83f \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"tp_size": 16, "num_encoder_input_buckets": [256], "encoder_attention_block_size": 256}}'
```

`--host 127.0.0.1` keeps the server on the local machine; it listens on port
8000. The model-specific arguments:

- `--max-model-len 2048` is the `max_position_embeddings` of the Llama-2 text
  model; `--max-num-batched-tokens 2048` matches it, so each prompt prefills in
  one step. `--no-enable-prefix-caching` is required.
- `--limit-mm-per-prompt '{"image": 1}'`: vLLM's OpenVLA processor supports at
  most one image per prompt.
- `encoder_neuron_config` compiles the vision backbone for one 256-token
  attention block (one image) at encoder TP 16. `"tp_size": 16` is required:
  without it the plugin runs the encoder at TP 1 with encoder data
  parallelism, which the factory refuses.
- `"all_greedy": true` is the tested sampling setting and the decoding that
  OpenVLA uses for actions. `--revision` pins the tested checkpoint revision.

No `--trust-remote-code` is needed: vLLM ships its own config class for
`model_type` `openvla`.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "openvla/openvla-7b",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

The tokenizer has no chat template. The model answers text prompts like this
one with action tokens as well (see "Serve smoke" below). The tested image path
is the offline API below; image requests through the server were not tested.

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the three timeouts above for the first, compiling run):

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="openvla/openvla-7b",
    revision="47a0ec7fc4ec123775a391911046cf33cf9ed83f",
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
            "num_encoder_input_buckets": [256],
            "encoder_attention_block_size": 256,
        },
    },
)

# The OpenVLA prompt format. OpenVLA ends the prompt with the SentencePiece
# space token (29871); vLLM inserts the 256 image tokens after BOS.
prompt = "In: What action should the robot take to pick up the red block?\nOut:"
ids = llm.get_tokenizer()(prompt)["input_ids"]
if ids[-1] != 29871:
    ids.append(29871)
image = Image.open("camera.png").convert("RGB")
outputs = llm.generate(
    [{"prompt_token_ids": ids, "multi_modal_data": {"image": image}}],
    SamplingParams(temperature=0.0, max_tokens=7),
)
print(outputs[0].outputs[0].token_ids)  # the tokens of one 7-dimensional action
```

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("OpenVLAForActionPrediction",
OpenVLAForActionPrediction)` before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). That registration reaches vLLM's
engine-core and worker processes only through the default `fork` start method;
with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 16, LNC 1)          | Not tested       |

## Example Checkpoints

- <https://huggingface.co/openvla/openvla-7b/tree/47a0ec7fc4ec123775a391911046cf33cf9ed83f>
  — the only checkpoint with recorded runs. The tests pin revision
  `47a0ec7fc4ec123775a391911046cf33cf9ed83f` (BF16, 3 safetensors files, about
  15 GB). The model card's license is `mit`.

Other `OpenVLAForActionPrediction` checkpoints (for example OpenVLA fine-tunes
on other robot datasets) are untested. The config refuses a vision backbone
other than the fused `vit_large_patch14_reg4_dinov2.lvd142m` +
`vit_so400m_patch14_siglip_224` pair, an image size other than 224 x 224, an
override of the timm activation layers, and a text model with an activation
other than SiLU, biases, tied embeddings or a RoPE type other than `default`.

## Testing

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 16
and LNC 1 on one `trn2.48xlarge` and validates its logits against a CPU
reference at a 2048-token model length, batch 1 and batch 4 (each prompt in 4
sequences). It runs two text prompts, `"The color of the sky is"` and
`"A short summary of the history of the printing press:"` (7 and 12 tokens with
BOS), and an image prompt: the instruction
`"In: What action should the robot take to pick up the red block and put it in the bowl?\nOut:"`
with a 224 x 224 picture that the test draws in code (283 tokens: 27 text
tokens and 256 image tokens). Each prompt prefills in one step and generates
16 greedy tokens.

The reference is the transformers `LlamaForCausalLM` with the checkpoint's
`language_model.*` weights, fed the image tokens of a plain torch
transcription of the two timm towers and the projector
(`test/openvla_reference.py`), in FP32 and in BF16. The test asserts
`result.passed` of `multi_prompt_logit_validation` with the template's
tolerance map. Because `result.passed` can also hold on an aggregate score, the
test then asserts `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every prompt (the
largest Neuron error against FP32 is below 1.5 × the largest CPU BF16 error),
and that vLLM inserts the image tokens at the positions of the reference
prompt.

The test reads the checkpoint from `OPENVLA_CHECKPOINT_PATH` (a local snapshot
of the pinned revision) when it is set, and downloads the pinned revision
(about 15 GB) otherwise. It registers the architecture in its own process, so
it fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`. The
CPU reference and the compile of each case make it slow (`--timeout` comes from
`pytest-timeout`):

```bash
OPENVLA_CHECKPOINT_PATH=/path/to/openvla-7b VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/openvla/test/integration/test_model.py \
    -v -s --timeout=14400
```

The tests load this folder's code by file location through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model has a
`test/integration/test_model.py`, so collect one model per pytest invocation,
or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device and no checkpoint download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/openvla/test/unit -v --timeout=3600
```

- `test_registration.py` (4 tests): the entry point, `register()`, vLLM's view
  of the factory (a multimodal text generation model with vLLM's OpenVLA
  processor) and the pinned revision.
- `test_config.py` (32 tests): the config of the pinned `config.json`, every
  setting that the config and the factory refuse, the accepted setup, the patch
  flattening and the head sharding of the fused vision QKV loaders.
- `test_tiny_model_cpu.py` (6 tests): a tiny random checkpoint on 2 CPU ranks
  (TP 2, encoder TP 2). It checks the weight shards and the checkpoint key
  coverage, the image tokens of `embed_multimodal` against the vision reference
  (including three images split into two encoder runs), and a prefill plus 6
  decode steps against the transformers reference for an image prompt and a
  text-only prompt, three-way (FP32 reference, BF16 reference, the model).

This folder has no module tests; `test_tiny_model_cpu.py` covers the vision
backbone, the image merge and the decoder on the CPU paths of the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

One run on one `trn2.48xlarge`, at TP 16 and LNC 1: the unit tests, the
integration test as it ships, then the serve command under Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 (encoder TP 16) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint: [openvla/openvla-7b](https://huggingface.co/openvla/openvla-7b) at
the pinned revision `47a0ec7fc4ec123775a391911046cf33cf9ed83f`, read by the
integration test from a local snapshot (`OPENVLA_CHECKPOINT_PATH`) and by the
server through `--revision`. Both ran with `VLLM_NEURON_BACKEND=neuron_native`,
`NEURON_LOGICAL_NC_CONFIG=1` and the three timeouts under Usage. Every worker
logged `Neuron HBM: 0.93 GiB used, 11.07 GiB free (trn2, LNC 1)` (0.91 GiB of
model weights and 0.02 GiB of encoder cache in the 12.00 GiB of its logical
core), and the engine logged a KV cache of 108,512 tokens.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native`, on the host CPU | 42 passed, 0 failed, 0 skipped (23.64 s) |
| `test_model_accuracy[1-2048]` | TP 16 and encoder TP 16, LNC 1, BF16, batch 1, model length 2,048, 3 prompts × 16 greedy tokens | PASSED (189.049 s) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (116.378 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/openvla` | Passed, 3 of 3 prompts (32 tokens each) |
| `vllm serve` long-prompt smoke | The same server, a 1,460-token text prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 512 completion tokens (1,972 of the 2,048 positions), `finish_reason` `length`, 7.5 s |

The integration test took 306.46 s for both cases, including the CPU reference
(30.46 s, computed by `[1-2048]` and read from the cache by `[4-2048]`).

#### Logit validation

Both cases pass `result.passed` on the aggregate σ-ratio, 0.9393 ≤ 1.0 (the RMS
of the Neuron errors against FP32 over every prompt, batch row and generated
token, divided by the RMS of the CPU BF16 errors against FP32). No prompt
passes the two-way check, and `agg_bc` fails. The asserted per-prompt checks
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 3/3 in both cases. Every token
result of `[4-2048]` is the same in all 4 batch rows and the same as in
`[1-2048]`, so each table below covers both cases.

Neuron against the CPU BF16 reference (token = generated token, 0 is the
first):

| Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|
| 1/3, `The color of the sky is` | FAILED | 0.0547 (> 0.03) at token 2 | 0.0690 (> 0.05) at token 2 | 0.0779 at token 2 | 0.0507 at token 2 | 0.2812 at token 8 (> 1 ULP) |
| 2/3, `A short summary of the history of the printing press:` | FAILED | 0.0940 (> 0.03) at token 5 | 0.0940 (> 0.05) at token 5 | 0.1103 (> 0.08) at token 6 | 0.0655 at token 6 | 0.1562 at tokens 8 and 11 (> 1 ULP) |
| 3/3, the image prompt (instruction and picture) | FAILED | 0.0375 (> 0.03) at token 5 | 0.0732 (> 0.05) at token 10 | 0.0732 at token 10 | 0.0630 at token 13 | 0.2500 at token 12 (> 1 ULP) |

The argmax divergence is the gap between the Neuron logits of Neuron's top-1
and the reference's top-1, against 1 BF16 ULP at their magnitude; after a
divergence the validator continues along the reference tokens. Generated
tokens with an error over a bound or a divergence: 10 of 16 for prompt 1, 16 of
16 for prompt 2 and 6 of 16 for prompt 3.

Errors against the FP32 reference at the 4 divergences (batch row 0). At
token 8 of prompt 1 and token 12 of prompt 3, Neuron is closer to the FP32
reference than the CPU BF16 reference is:

| Prompt, token | Gap of the Neuron logits | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 | BC |
|---|---|---|---|---|---|---|---|---|
| 1/3, token 8 | 0.2812 | 0.0318 | 0.0146 | 0.46x | 0.0183 | 0.0041 | 0.23x | 0.3912 |
| 2/3, token 8 | 0.1562 | 0.0368 | 0.0413 | 1.12x | 0.0171 | 0.0141 | 0.83x | 0.9742 |
| 2/3, token 11 | 0.1562 | 0.0483 | 0.0393 | 0.81x | 0.0242 | 0.0258 | 1.07x | 0.9805 |
| 3/3, token 12 | 0.2500 | 0.0574 | 0.0268 | 0.47x | 0.0109 | 0.0086 | 0.79x | 0.9888 |

Error against the FP32 reference per prompt, the maximum over the 16 generated
tokens with the token where it peaks (batch row 0, the row the log prints):

| Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|
| 1/3 | 0.0363 (token 13) | 0.0316 (token 0) | 0.87x | 0.0268 (token 2) | 0.0220 (token 0) | 0.82x |
| 2/3 | 0.0520 (token 3) | 0.0714 (token 5) | 1.37x | 0.0316 (token 3) | 0.0370 (token 4) | 1.17x |
| 3/3 | 0.0574 (token 12) | 0.0521 (token 13) | 0.91x | 0.0226 (tokens 4 and 11) | 0.0234 (token 11) | 1.04x |

Token by token, the largest Neuron / CPU BF16 ratios are 2.35x for L-inf and
5.45x for L2, both at generated token 0 of prompt 1 (Neuron L2 0.0220 against
0.0040, Bhattacharyya coefficient 0.1711).

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt.
Each output has 32 characters, one per completion token, shown in full as a
Python string literal. One request with all 3 prompts at `max_tokens` 16
returned the first 16 characters of each output.

| Prompt | Output |
|---|---|
| `The capital of France is` | `'ḳ➖역反ự甲料Ÿ➖ദ食Ě개개➖➖➖개➖개➖개➖➖➖개➖개➖反食➖'` |
| `1, 2, 3, 4, 5,` | `'甲甲甲健操ḳਿਿ甲健健甲健ĚĚ反ḳ反ḳ反甲健甲健甲健甲健甲健甲健'` |
| `def fibonacci(n):` | `'개ŸŸ식Ÿḷ嘉微微微微微微微微微微微微微現現現現微微微微微現甲甲'` |

The outputs are action tokens, not text: each character is one token of the
pinned tokenizer with an id from 31744 to 31999, the last 256 ids of the
32,000-id Llama-2 vocabulary, which `predict_action` in the checkpoint's model
code turns into action bins. The long-prompt completion is action tokens too;
its first 60 characters are
`'ὺὺὺ과ὺ测ὺ과ὺ测ὺὺὺ論ὺ测ὺ과ὺ测ὺ과ὺ测ὺ과ὺ测飛ὺ测ὺ员健論员员测飛雅과员员员员员ὺ論员健論员员员员ὺ論员健論'`.
The serve smoke checks only for a non-empty completion (and, for the long
prompt, the token counts and the finish reason); the logit test is the accuracy
check.

### Model configuration

The architecture class is `OpenVLAForActionPrediction` (the `architectures`
field of the checkpoint), registered through the `vllm.general_plugins` entry
point and not in `vllm_neuron/model/registry.py`. The tested configuration is
TP 16 at LNC 1 with encoder TP 16 on one `trn2.48xlarge`, BF16, a maximum model
length of 2048 with a matching batched-token limit (one prefill step per
prompt, no prefix caching), `--max-num-seqs` 1 or 4, one 224 x 224 image per
prompt in one 256-token encoder block, greedy on-device sampling and async
scheduling off.

### Exceptions

- **Parallel setups.** TP 16 at LNC 1, with encoder TP 16, on one
  `trn2.48xlarge` is the only device setup; TP 2 and encoder TP 2 run in the
  CPU tests only. Other TP and encoder TP degrees and LNC 2 are untested. The
  run set `NEURON_LOGICAL_NC_CONFIG=1` as well as `"logical_nc_config": 1`, so
  an environment that presets another LNC degree is untested.
- **Trn3 and other plugin versions** are untested.
- **Context.** Logit accuracy is validated up to 299 positions. The long-prompt
  serve smoke reaches 1,972 positions but checks only the lengths and the
  finish reason. A `--max-model-len` above 2,048, the text model's
  `max_position_embeddings`, needs `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` and is
  untested.
- **Batch sizes** other than 1 and 4 are untested in the logit test.
- **Images.** vLLM's OpenVLA processor takes at most one image per prompt. The
  device run validated one picture in one encoder run per prompt; encoder
  buckets other than 256 (several images in one encoder run) are untested on
  device. Image requests through the OpenAI-compatible server are untested.
  Precomputed image embeddings and the disaggregated encoder roles are not
  supported.
- **Refused or not implemented.** The factory refuses chunked or segmented
  prefill, prefix caching, quantization, a quantized checkpoint, a KV cache
  dtype other than BF16, speculative decoding, decode context parallelism, the
  Neuron component data parallelism (`attention_dp_size`, `embedding_dp_size`,
  `mlp_dp_size`, `lm_head_dp_size`) and encoder data parallelism. LoRA and
  pipeline parallelism are not implemented.
- **Sampling and scheduling.** Only greedy on-device sampling and synchronous
  scheduling were tested.
- **The offline `LLM(...)` example** was not run as written. The integration
  test builds the same TP, LNC, lengths, buckets and encoder config, with the
  logit-capture arguments, its own registration and one decode batch bucket per
  case.
- **Robot actions.** The conversion of action tokens to robot actions is not
  part of this folder. No robot or dataset evaluation was run, and the run
  times above are not performance measurements.
- **Checkpoints other than `openvla/openvla-7b`** are untested.
