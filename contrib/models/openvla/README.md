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
- The engine needs an `encoder_neuron_config` (below): the vision backbone runs
  as its own compiled graph, sharded over all ranks, and writes the image
  tokens into an on-device encoder cache.
- A prompt prefills in one step: the factory refuses a
  `--max-num-batched-tokens` below `--max-model-len`, segmented prefill
  (`kv_segment_size_buckets`) and prefix caching.
- BF16 only; Exceptions lists the other settings that the factory refuses.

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
one with action tokens as well (see "Serve smoke" below): each token has an id
from 31744 to 31999, the last 256 ids of the 32,000-id Llama-2 vocabulary,
which `predict_action` in the checkpoint's model code turns into action bins.
The tested image path is the offline API below; image requests through the
server were not tested.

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

Everything outside the tested cell is untested, not known-broken.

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
BOS), and an OpenVLA robot instruction with a 224 x 224 picture that the test
draws in code (283 tokens: 27 text tokens and 256 image tokens). Each prompt
prefills in one step and generates 16 greedy tokens.

The reference is the transformers `LlamaForCausalLM` with the checkpoint's
`language_model.*` weights, fed the image tokens of a plain torch
transcription of the two timm towers and the projector
(`test/openvla_reference.py`), in FP32 and in BF16. The test asserts
`result.passed` of `multi_prompt_logit_validation` with the template's
tolerance map, then `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every prompt
(the largest Neuron error against FP32 is below 1.5 × the largest CPU BF16
error), and that vLLM inserts the image tokens at the positions of the
reference prompt.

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
  of the factory (with vLLM's OpenVLA processor) and the pinned revision.
- `test_config.py` (32 tests): the pinned `config.json`, every setting that the
  config and the factory refuse, the accepted setup, the patch flattening and
  the head sharding of the fused vision QKV loaders.
- `test_tiny_model_cpu.py` (6 tests): a tiny random checkpoint at TP 2 and
  encoder TP 2 on CPU. It checks the weight shards and the key coverage, the
  image tokens of `embed_multimodal` (including three images in two encoder
  runs), and a prefill plus 6 decode steps for an image prompt and a text-only
  prompt against FP32 and BF16 references.

This folder has no module tests; `test_tiny_model_cpu.py` covers the vision
backbone, the image merge and the decoder on the CPU paths of the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 (encoder TP 16) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: the pinned revision `47a0ec7fc4ec123775a391911046cf33cf9ed83f`
(a local snapshot for the integration test, `--revision` for the server).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native`, on the host CPU | 42 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 16 and encoder TP 16, LNC 1, BF16, batch 1, model length 2,048, 3 prompts × 16 greedy tokens | PASSED; two-way check 0/3 prompts, aggregate σ-ratio 0.9393 ≤ 1.0, `pp_max_linf_1.5x` 3/3, `pp_max_l2_1.5x` 3/3 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED; two-way check 0/3 prompts, aggregate σ-ratio 0.9393 ≤ 1.0, `pp_max_linf_1.5x` 3/3, `pp_max_l2_1.5x` 3/3 |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, a 1,460-token text prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 512 completion tokens (1,972 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

Neuron against the CPU BF16 reference over the 16 generated tokens of each
prompt (token 0 is the first):

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | FAILED | 0.0547 (> 0.03) at token 2 | 0.0690 (> 0.05) at token 2 | 0.0779 at token 2 | 0.0507 at token 2 | 0.2812 at token 8 (> 1 ULP) |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | FAILED | 0.0940 (> 0.03) at token 5 | 0.0940 (> 0.05) at token 5 | 0.1103 (> 0.08) at token 6 | 0.0655 at token 6 | 0.1562 at tokens 8 and 11 (> 1 ULP) |
| `[1-2048]` | 3/3, the image prompt (instruction and picture) | FAILED | 0.0375 (> 0.03) at token 5 | 0.0732 (> 0.05) at token 10 | 0.0732 at token 10 | 0.0630 at token 13 | 0.2500 at token 12 (> 1 ULP) |
| `[4-2048]` | 1/3, `The color of the sky is` | FAILED | 0.0547 (> 0.03) at token 2 | 0.0690 (> 0.05) at token 2 | 0.0779 at token 2 | 0.0507 at token 2 | 0.2812 at token 8 in all 4 rows (> 1 ULP) |
| `[4-2048]` | 2/3, `A short summary of the history of the printing press:` | FAILED | 0.0940 (> 0.03) at token 5 | 0.0940 (> 0.05) at token 5 | 0.1103 (> 0.08) at token 6 | 0.0655 at token 6 | 0.1562 at tokens 8 and 11 in all 4 rows (> 1 ULP) |
| `[4-2048]` | 3/3, the image prompt (instruction and picture) | FAILED | 0.0375 (> 0.03) at token 5 | 0.0732 (> 0.05) at token 10 | 0.0732 at token 10 | 0.0630 at token 13 | 0.2500 at token 12 in all 4 rows (> 1 ULP) |

Both cases pass on the aggregate σ-ratio, 0.9393 ≤ 1.0: the per-prompt two-way
check passes for 0/3 prompts, `agg_bc` fails, and the asserted
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 3/3 in both cases. At two of the
four argmax divergences, token 8 of prompt 1 and token 12 of prompt 3, Neuron
is closer to the FP32 reference than CPU BF16 is (L-inf 0.0146 against 0.0318,
and 0.0268 against 0.0574).

Error against the FP32 reference per prompt, the maximum over the 16 generated
tokens with the token where it peaks (batch row 0; the same in both cases):

| Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|
| 1/3 | 0.0363 (token 13) | 0.0316 (token 0) | 0.87x | 0.0268 (token 2) | 0.0220 (token 0) | 0.82x |
| 2/3 | 0.0520 (token 3) | 0.0714 (token 5) | 1.37x | 0.0316 (token 3) | 0.0370 (token 4) | 1.17x |
| 3/3 | 0.0574 (token 12) | 0.0521 (token 13) | 0.91x | 0.0226 (tokens 4 and 11) | 0.0234 (token 11) | 1.04x |

#### Serve smoke

| Prompt | Output (in full; action tokens, see Usage) |
|---|---|
| `The capital of France is` | `'ḳ➖역反ự甲料Ÿ➖ദ食Ě개개➖➖➖개➖개➖개➖➖➖개➖개➖反食➖'` |
| `1, 2, 3, 4, 5,` | `'甲甲甲健操ḳਿਿ甲健健甲健ĚĚ反ḳ反ḳ反甲健甲健甲健甲健甲健甲健'` |
| `def fibonacci(n):` | `'개ŸŸ식Ÿḷ嘉微微微微微微微微微微微微微現現現現微微微微微現甲甲'` |

The long-prompt smoke checks only the token counts and the finish reason; its
completion is action tokens too and starts
`'ὺὺὺ과ὺ测ὺ과ὺ测ὺὺὺ論ὺ测ὺ과ὺ测ὺ과ὺ测ὺ과ὺ测飛ὺ测ὺ员健論员员测飛雅과员员员员员ὺ論员健論员员员员ὺ論员健論'`.

### Model configuration

The architecture class is `OpenVLAForActionPrediction` (the `architectures`
field of the checkpoint), registered through the `vllm.general_plugins` entry
point and not in `vllm_neuron/model/registry.py`. The tested configuration is
the one under Usage, with `--max-num-seqs` 1 or 4 and one 224 x 224 image per
prompt in one 256-token encoder block.

### Exceptions

- Untested: TP and encoder TP other than 16 on device (the CPU tests run TP 2),
  LNC 2, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- Untested: logit accuracy past 299 positions or at batch sizes other than 1
  and 4 (the long-prompt smoke reaches 1,972 positions), and a
  `--max-model-len` above 2,048 (needs `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`).
- Refused by the factory: quantization and quantized checkpoints, a KV cache
  dtype other than BF16 (for example FP8), prefix caching, chunked or segmented
  prefill, speculative decoding, decode context parallelism, and component or
  encoder data parallelism. LoRA and pipeline parallelism are not implemented.
- Images: requests through the server are untested, and so are encoder buckets
  other than 256 on device; more than one image per prompt, precomputed image
  embeddings and the disaggregated encoder roles are not supported.
- Untested: non-greedy on-device sampling, async scheduling, and robot or
  dataset evaluation. Turning action tokens into robot actions is not part of
  this folder.
- Untested: other `OpenVLAForActionPrediction` checkpoints, and the offline
  `LLM(...)` example as written (the integration test builds the same engine
  with its own registration).
