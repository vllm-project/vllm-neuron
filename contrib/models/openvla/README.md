# OpenVLA (openvla-7b)

This folder serves OpenVLA with vLLM on AWS Trainium through the
`vllm-neuron` plugin: `openvla/openvla-7b`, a vision-language-action model, in
BF16. The model is a fused vision backbone of two ViT towers (DINOv2 ViT-L/14
with register tokens and SigLIP So400m/14), a 3-layer MLP projector, and a
Llama-2-7B language model (32 layers, hidden size 4096, 32 Q heads and 32 KV
heads of head_dim 128, a 32064-id vocabulary with an untied LM head). A
request takes text, or text with one 224 x 224 image, and gives tokens out.
For a robot instruction with a camera image, the model predicts the robot
action as action tokens; the checkpoint's action statistics (`norm_stats`)
turn those tokens into robot actions on the client side, which this folder
does not do. `src/README.md` describes the architecture, the image path and
the kernel paths.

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
`config.json`, in every vLLM process: the front end, the engine core and each
Neuron worker. `vllm serve` and `LLM(...)` then find the architecture with no
other setup. `pip uninstall vllm-neuron-contrib-openvla` removes the
registration.

vLLM has its own class for `OpenVLAForActionPrediction`, which builds the
vision towers with `timm`. This registration replaces it while the package is
installed. The factory keeps vLLM's multimodal processor of that class (the
6-channel image preprocessing, DINOv2-normalized and SigLIP-normalized, and
the insertion of the 256 image tokens right after BOS) and declares vLLM's
multimodal interface, so the front end accepts images as before. The
differences from vLLM's class:

- The Neuron implementation in `src/` builds the vision towers itself, so the
  package does not need `timm`.
- An image must come as pixel data. Precomputed image embeddings
  (`image_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` (below): the vision backbone
  runs as its own compiled graph, one image in each 256-token attention block,
  sharded over all ranks, and writes the image tokens into an on-device
  encoder cache.
- A prompt prefills in one step: the factory refuses a
  `--max-num-batched-tokens` below `--max-model-len`, segmented prefill
  (`kv_segment_size_buckets`) and prefix caching, because the prefill
  attention sees only the tokens of its own step.
- BF16 only: the factory refuses a quantization setting, a quantized
  checkpoint and a KV cache dtype other than BF16. Speculative decoding, decode
  context parallelism, the Neuron component data parallelism
  (`attention_dp_size`, `embedding_dp_size`, `mlp_dp_size`,
  `lm_head_dp_size`), encoder data parallelism and the disaggregated encoder
  roles are refused.

The configuration of the tests and of the commands below is tensor
parallelism 16 at LNC 1 on one `trn2.48xlarge`. At LNC 1, the vLLM Neuron
0.32.0.1.3.0 default, the instance has 128 logical NeuronCores, and TP 16 uses
16 of them (16 physical NeuronCores), with 12 GiB of HBM per rank. The BF16
weights are about 15 GB, about 1 GB per rank. The text model's 32 Q heads and
32 KV heads give each rank 2 Q heads and 2 KV heads. The vision backbone runs
at encoder TP 16: each tower has 16 heads, so each rank holds 1 head of each
tower. The commands set LNC 1 explicitly with the top-level
`"logical_nc_config": 1` key of `--additional-config`.

### Serve with the OpenAI-compatible server

The first start compiles the 32-layer text graphs and the 49-block vision
graph, which can take longer than the default timeouts of vLLM and of the
Neuron compiler. The integration test raises them to these values unless they
are set:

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

The model-specific arguments:

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--max-model-len 2048` is the `max_position_embeddings` of the Llama-2 text
  model (the checkpoint's `text_config` does not set it, so it takes the
  transformers default of 2048).
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step.
- `--no-enable-prefix-caching` is required: the factory refuses prefix
  caching. `--no-async-scheduling` is the setting of the integration test.
- `--limit-mm-per-prompt '{"image": 1}'`: OpenVLA takes one image per prompt
  (vLLM's OpenVLA processor supports at most one).
- `encoder_neuron_config` compiles the vision backbone for one 256-token
  attention block (one image) at encoder TP 16. `"tp_size": 16` is required:
  without it the plugin runs the encoder at TP 1 with encoder data
  parallelism, which the factory refuses.
- `"logical_nc_config": 1` sets LNC 1 (see above).
- The bucket lists compile one prefill size and one decode batch size.
- `"on_device_sampling_config": {"all_greedy": true}` makes on-device sampling
  greedy, the tested setting and the decoding that OpenVLA uses for actions.
  Non-greedy sampling is untested.
- `--revision` pins the revision that vLLM reads from the Hub. The
  integration test serves a local snapshot of that revision.

The checkpoint's config class and model code in the Hub repository are remote
code; this setup needs no `--trust-remote-code`, because vLLM ships its own
config class for `model_type` `openvla`.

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

The tokenizer has no chat template. The tested image path is the offline API
below, with the image passed as `multi_modal_data`; image requests through the
server were not tested. For text prompts like this one, the model answers with
action tokens as well, which decode to unrelated characters (see "Serve
smoke" in the validation report).

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the three timeouts above in the environment for the first, compiling run):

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

Without the install, copy `src/` into your application as a package and
register the factory before you construct `LLM(...)`:
`ModelRegistry.register_model("OpenVLAForActionPrediction",
OpenVLAForActionPrediction)` (option 1 in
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

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/openvla/openvla-7b/tree/47a0ec7fc4ec123775a391911046cf33cf9ed83f>
  — the checkpoint that the tests use, at revision
  `47a0ec7fc4ec123775a391911046cf33cf9ed83f`, which the tests pin (BF16, 3
  safetensors files, about 15 GB). The model card's license is `mit`.

Other `OpenVLAForActionPrediction` checkpoints (for example the fine-tuned
OpenVLA checkpoints of other robot datasets) are untested. The config and the
factory refuse a vision backbone other than the fused
`vit_large_patch14_reg4_dinov2.lvd142m` + `vit_so400m_patch14_siglip_224`
pair, an image size other than 224 x 224, an override of the timm activation
layers, a text model with another activation than SiLU, biases, tied
embeddings or a RoPE type other than `default`, a quantization other than BF16,
a quantized checkpoint, a missing `encoder_neuron_config`, an encoder
attention block other than 256, encoder buckets that are not multiples of 256,
`encoder_graph_shapes`, encoder data parallelism, the disaggregated encoder
roles, a KV cache dtype other than BF16, chunked or segmented prefill, prefix
caching, speculative decoding, decode context parallelism and the Neuron
component data parallelism.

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
4 sequences): the two text prompts `"The color of the sky is"` and
`"A short summary of the history of the printing press:"` (7 and 12 tokens
with BOS), and an image prompt, the instruction
`"In: What action should the robot take to pick up the red block and put it in the bowl?\nOut:"`
with a 224 x 224 picture that the test draws in code (283 tokens: 27 text
tokens and 256 image tokens). Each prompt generates 16 greedy tokens, and
each prompt prefills in one step. The reference is the transformers
`LlamaForCausalLM` with the checkpoint's
`language_model.*` weights, with the image tokens of a plain torch
transcription of the two timm towers and the projector
(`test/openvla_reference.py`), in FP32 and in BF16. The test asserts
`result.passed` of `multi_prompt_logit_validation` with the template's
tolerance map (top-K bounds 0.03, 0.05, 0.08 and 0.09 with an atol of 1e-5).
`result.passed` is true when every prompt passes the two-way check against
those bounds, or when the aggregate σ-ratio is at most 1.0, or when the
aggregate Bhattacharyya check passes. Because it can pass on the aggregate
alone, the test then asserts the per-prompt FP32 checks `PER_PROMPT_CHECKS`
(`pp_max_linf_1.5x` and `pp_max_l2_1.5x`) for every prompt: the largest
Neuron error against the FP32 reference is below 1.5 × the largest CPU BF16
error against FP32, in L-inf and in L2. It also checks that vLLM inserts the
image tokens at the positions of the reference prompt. It reads the
checkpoint from `OPENVLA_CHECKPOINT_PATH` (a local snapshot of the pinned
revision) when it is set, and downloads the
pinned revision (about 15 GB) otherwise. It registers the architecture in its
own process and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or
`fork`:

```bash
OPENVLA_CHECKPOINT_PATH=/path/to/openvla-7b VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/openvla/test/integration/test_model.py \
    -v -s --timeout=14400
```

The reference runs the 7B model on the host CPU in FP32 and in BF16 before
the engine starts, and each case compiles its graphs, so the timeout is long.
The `--timeout` option comes from the `pytest-timeout` plugin
(`pip install pytest-timeout`).

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device and no checkpoint
download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/openvla/test/unit -v --timeout=3600
```

- `test_registration.py` (4 tests): the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory (a multimodal text generation model
  with vLLM's OpenVLA processor), and the pinned revision in the tests and
  this README.
- `test_config.py` (32 tests): the config of the pinned `config.json`, read
  through vLLM's `OpenVLAConfig` and as a plain dict; each text model, vision
  backbone and Neuron or engine setting that the config and the factory
  refuse; the setup that the factory accepts; the patch flattening against a
  `Conv2d` patch embedding; and the head sharding of the fused vision QKV
  loaders.
- `test_tiny_model_cpu.py` (6 tests): a tiny random checkpoint (2 text layers
  with 2 KV heads per rank, two 2-block vision towers with the DINOv2 prefix
  tokens and LayerScale, an odd vision MLP shard, and the projector) on 2 CPU
  ranks (TP 2, encoder TP 2). The shards of the production `load_weights` put
  back together give the checkpoint; the weight map covers every checkpoint
  key except the ones that Prismatic does not read; `embed_multimodal` writes
  image tokens that match the vision reference, and three images of one call
  run as two encoder runs whose pad block writes only the scratch block; a
  prefill with the merged image tokens and padding slots (-1), then 6 decode
  steps, give the logits of the transformers `LlamaForCausalLM` with the
  reference image tokens, and a text-only prompt does too. The comparisons are
  three-way (FP32 reference, BF16 reference, the model).

On vLLM Neuron 0.32.0.1.3.0 on a host CPU: 42 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision backbone, the image merge and the decoder on the CPU paths of the
kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run on one `trn2.48xlarge`, at
TP 16 and LNC 1, of the tests in this folder: the unit tests, the integration
test, then the serve command under Usage with the requests described below.
The integration test ran as it ships: in both cases it asserted
`result.passed`, the per-prompt FP32 checks `PER_PROMPT_CHECKS`
(`pp_max_linf_1.5x` and `pp_max_l2_1.5x`, 3/3 in both cases) and the
image-token positions, and every assertion held.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 (encoder TP 16) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint: [openvla/openvla-7b](https://huggingface.co/openvla/openvla-7b)
at revision `47a0ec7fc4ec123775a391911046cf33cf9ed83f`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`OPENVLA_CHECKPOINT_PATH`; the server loaded the same revision by its Hub id
with `--revision`.

The integration test and the server ran with
`VLLM_NEURON_BACKEND=neuron_native`, `NEURON_LOGICAL_NC_CONFIG=1`,
`VLLM_ENGINE_READY_TIMEOUT_S=10800`, `NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600`
and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600` in the environment, in addition
to `"logical_nc_config": 1`. In each integration case and in the server,
every HBM line that the workers logged reads
`Neuron HBM: 0.93 GiB used, 11.07 GiB free (trn2, LNC 1)`, with 0.91 GiB of
model weights and 0.02 GiB of encoder cache in the 12.00 GiB of HBM of its
logical core, and the engine logged a KV cache of 108,512 tokens. TP 16 uses
16 of the 128 logical NeuronCores of the instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native`, on the host CPU of the same instance | 42 passed, 0 failed, 0 skipped (23.64 s): 32 in `test_config.py`, 6 in `test_tiny_model_cpu.py`, 4 in `test_registration.py` |
| `test_model_accuracy[1-2048]` | TP 16 and encoder TP 16, LNC 1, BF16, batch 1, model length 2,048, single-step prefill (`max_num_batched_tokens` 2,048), 3 prompts (two text prompts of 7 and 12 tokens, and the image prompt of 283 tokens) × 16 greedy tokens, on-device greedy sampling | PASSED (189.049 s). `result.passed` on the aggregate σ-ratio 0.9393 ≤ 1.0; two-way validation 0/3 prompts: each prompt is over K5 and K50 and has an argmax divergence beyond 1 ULP (below); `agg_bc` FAIL. The asserted `pp_max_linf_1.5x` 3/3 and `pp_max_l2_1.5x` 3/3 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, 64 validated tokens per prompt) | PASSED (116.378 s). The same values: σ-ratio 0.9393 ≤ 1.0, two-way validation 0/3 prompts, `agg_bc` FAIL, the asserted `pp_max_linf_1.5x` 3/3 and `pp_max_l2_1.5x` 3/3. Every token result is the same in all 4 rows and the same as in `[1-2048]` |
| `vllm serve` smoke | The serve command under Usage (with `--port 8000`), after `pip install --no-deps -e contrib/models/openvla` (the plugin entry point registers the model) | passed (3/3 prompts): a non-empty completion of 32 tokens each. One request with all 3 prompts at `max_tokens` 16 returned the first 16 characters of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,460-token text prompt (a synthetic ledger of 40 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,460 prompt tokens, 512 completion tokens (1,972 of the 2,048 positions), `finish_reason` `length`, 7.5 s |

The integration test took 306.46 s for both cases, including the CPU
reference (computed once by `[1-2048]`, in 30.46 s, then read from the cache
by `[4-2048]`) and the engine start of each case. No image request went
through the server.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. Like the short serve
outputs below, its completion is action tokens: the first 60 characters are
`'ὺὺὺ과ὺ测ὺ과ὺ测ὺὺὺ論ὺ测ὺ과ὺ测ὺ과ὺ测ὺ과ὺ测飛ὺ测ὺ员健論员员测飛雅과员员员员员ὺ論员健論员员员员ὺ論员健論'`. In the
first 400 and last 200 characters, the parts that the run keeps, each
character is one token of the pinned tokenizer, with an id from 31744 to
31999.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | FAILED | 0.0547 (> 0.03) at token 2 | 0.0690 (> 0.05) at token 2 | 0.0779 at token 2 | 0.0507 at token 2 | 0.2812 at token 8 (> 1 ULP) |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | FAILED | 0.0940 (> 0.03) at token 5 | 0.0940 (> 0.05) at token 5 | 0.1103 (> 0.08) at token 6 | 0.0655 at token 6 | 0.1562 at tokens 8 and 11 (> 1 ULP) |
| `[1-2048]` | 3/3, the image prompt (instruction and picture) | FAILED | 0.0375 (> 0.03) at token 5 | 0.0732 (> 0.05) at token 10 | 0.0732 at token 10 | 0.0630 at token 13 | 0.2500 at token 12 (> 1 ULP) |
| `[4-2048]` | 1/3 | FAILED | 0.0547 (> 0.03) at token 2 | 0.0690 (> 0.05) at token 2 | 0.0779 at token 2 | 0.0507 at token 2 | 0.2812 at token 8 (> 1 ULP) |
| `[4-2048]` | 2/3 | FAILED | 0.0940 (> 0.03) at token 5 | 0.0940 (> 0.05) at token 5 | 0.1103 (> 0.08) at token 6 | 0.0655 at token 6 | 0.1562 at tokens 8 and 11 (> 1 ULP) |
| `[4-2048]` | 3/3 | FAILED | 0.0375 (> 0.03) at token 5 | 0.0732 (> 0.05) at token 10 | 0.0732 at token 10 | 0.0630 at token 13 | 0.2500 at token 12 (> 1 ULP) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). The argmax divergence is the gap between the Neuron logits of the two
competing tokens (Neuron's top-1 and the reference's top-1), against 1 BF16
ULP at their magnitude. In `[4-2048]` every token result is the same in all
4 batch rows. Generated tokens with an error over a bound or a divergence:
10 of 16 for prompt 1, 16 of 16 for prompt 2 and 6 of 16 for prompt 3. Before
it compares, the validator removes a constant shift from the logits; the
largest shift was 0.113892 (prompt 1), 0.266436 (prompt 2) and 0.188314
(prompt 3), in both cases.

Neuron's argmax differs from the CPU BF16 reference's at 4 generated tokens,
in both cases and in every batch row, and the validator then continues along
the reference tokens. Each gap is over 1 BF16 ULP. The errors against the
FP32 reference at those tokens (batch row 0):

| Prompt, token | Gap of the Neuron logits | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 | BC |
|---|---|---|---|---|---|---|---|---|
| 1/3, token 8 | 0.2812 | 0.0318 | 0.0146 | 0.46x | 0.0183 | 0.0041 | 0.23x | 0.3912 |
| 2/3, token 8 | 0.1562 | 0.0368 | 0.0413 | 1.12x | 0.0171 | 0.0141 | 0.83x | 0.9742 |
| 2/3, token 11 | 0.1562 | 0.0483 | 0.0393 | 0.81x | 0.0242 | 0.0258 | 1.07x | 0.9805 |
| 3/3, token 12 | 0.2500 | 0.0574 | 0.0268 | 0.47x | 0.0109 | 0.0086 | 0.79x | 0.9888 |

At token 8 of prompt 1 and token 12 of prompt 3, Neuron is closer to the FP32
reference than the CPU BF16 reference is. The log does not record the logits
of the two competing tokens, so this report does not say which of the
references picks Neuron's token (see Exceptions).

Both cases passed `result.passed` on the aggregate σ-ratio (0.9393 ≤ 1.0 in
both: the RMS of the Neuron errors against FP32 over every prompt, batch row
and generated token, divided by the RMS of the CPU BF16 errors against FP32),
not on the per-prompt two-way check (0/3 prompts) and not on `agg_bc` (FAIL
in both). The per-prompt FP32 checks `pp_max_linf_1.5x` and
`pp_max_l2_1.5x`, which the test asserts after `result.passed`, are 3/3 in
both cases, so those assertions held as well.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.0363 (token 13) | 0.0316 (token 0) | 0.87x | 0.0268 (token 2) | 0.0220 (token 0) | 0.82x |
| `[1-2048]` | 2/3 | 0.0520 (token 3) | 0.0714 (token 5) | 1.37x | 0.0316 (token 3) | 0.0370 (token 4) | 1.17x |
| `[1-2048]` | 3/3 | 0.0574 (token 12) | 0.0521 (token 13) | 0.91x | 0.0226 (tokens 4 and 11) | 0.0234 (token 11) | 1.04x |
| `[4-2048]` | 1/3 | 0.0363 (token 13) | 0.0316 (token 0) | 0.87x | 0.0268 (token 2) | 0.0220 (token 0) | 0.82x |
| `[4-2048]` | 2/3 | 0.0520 (token 3) | 0.0714 (token 5) | 1.37x | 0.0316 (token 3) | 0.0370 (token 4) | 1.17x |
| `[4-2048]` | 3/3 | 0.0574 (token 12) | 0.0521 (token 13) | 0.91x | 0.0226 (tokens 4 and 11) | 0.0234 (token 11) | 1.04x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
3/3 for L-inf and for L2 in both cases. The largest ratio above is 1.37x
(prompt 2, L-inf).

Token by token, the largest Neuron / CPU BF16 ratios are 2.35x for L-inf and
5.45x for L2, both at generated token 0 of prompt 1 (Neuron L2 0.0220 against
0.0040, Bhattacharyya coefficient 0.1711), the same in both cases. The
per-prompt and aggregate checks that the log prints for information, and
that the test does not assert, are `pp_max_linf_2.0x` and `pp_max_l2_2.0x`
3/3, `pp_tok_linf_1.5x` 1/3, `pp_tok_linf_2.0x` 2/3, `pp_tok_l2_1.5x` and
`pp_tok_l2_2.0x` 2/3, `pp_static_0.03` 0/3, `pp_static_0.05` 1/3, and
`agg_linf_1.2x`, `agg_linf_1.5x`, `agg_l2_1.2x` and `agg_l2_1.5x` FAIL, in
both cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. Each output
has 32 characters, so the literals are the whole outputs.

| Prompt | Output |
|---|---|
| `The capital of France is` | `'ḳ➖역反ự甲料Ÿ➖ദ食Ě개개➖➖➖개➖개➖개➖➖➖개➖개➖反食➖'` |
| `1, 2, 3, 4, 5,` | `'甲甲甲健操ḳਿਿ甲健健甲健ĚĚ反ḳ反ḳ反甲健甲健甲健甲健甲健甲健'` |
| `def fibonacci(n):` | `'개ŸŸ식Ÿḷ嘉微微微微微微微微微微微微微現現現現微微微微微現甲甲'` |

The outputs are action tokens, not text. Each of the 32 characters of an
output, as many as its completion tokens, is one token of the pinned
tokenizer with an id from 31744 to 31999: the last 256 ids of the 32,000-id
Llama-2 vocabulary, which `predict_action` in the checkpoint's model code
turns into action bins.
openvla-7b answers these text prompts with action tokens too. The serve smoke
checks only that each request returns a non-empty completion, not its
content; the logit test is the accuracy check.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `OpenVLAForActionPrediction` (the `architectures` field of the checkpoint) |
| Implementation | DINOv2 + SigLIP vision backbone, MLP projector and Llama-2 text model, BF16 |
| Parallelism | TP 16 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 2 KV heads per rank); vision backbone at encoder TP 16 (1 head of each tower per rank) |
| Context length | `--max-model-len 2048`; the integration test prompts have 7, 12 and 283 tokens, plus 16 generated tokens (299 positions at most); the long-prompt serve smoke sent one text prompt of 1,460 tokens with 512 generated tokens (1,972 positions) and checks only the lengths and the finish reason; logit accuracy above 299 positions is untested |
| Prefill | One step per prompt (no chunked or segmented prefill, no prefix caching) |
| Vision backbone | One 224 x 224 image per prompt, one image per 256-token attention block |
| Registration | `pip install -e contrib/models/openvla` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

Not tested or not supported:

- **Other parallel setups.** TP 16 at LNC 1, with encoder TP 16, on one
  `trn2.48xlarge` is the only device setup. TP 2 and encoder TP 2 run in the
  CPU tests only. Other TP degrees, other encoder TP degrees and LNC 2 are
  untested; encoder data parallelism is refused.
- **An environment that presets `NEURON_LOGICAL_NC_CONFIG=2`.** The run set
  `NEURON_LOGICAL_NC_CONFIG=1` as well as `"logical_nc_config": 1`, so it did
  not exercise that case.
- **Trn3 and other plugin versions.** No Trn3 run, and no run on a vLLM
  Neuron version other than 0.32.0.1.3.0.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 7, 12 and 283 tokens with 16 generated tokens (299 positions at
  most) under a 2,048-token `max_model_len`. Logit accuracy for longer
  sequences, up to the 2,048 positions, is untested. The long-prompt serve
  smoke reaches 1,972 positions with a text prompt, but it checks only the
  prompt length, the completion length and the finish reason, not the output.
- **Context beyond 2,048 tokens.** This is the `max_position_embeddings` of
  the text model. vLLM stops with an error for a `--max-model-len` above the
  length it derives from the model config unless
  `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` is set; a longer `--max-model-len` is
  untested.
- **Batch sizes other than 1 and 4** in the logit test.
- **Images.** More than one image in a prompt is not supported by vLLM's
  OpenVLA processor. The device run validated one picture, drawn in code, in
  one encoder run per prompt; encoder buckets other than 256 (several images
  in one encoder run) are untested on device. Image requests through the
  OpenAI-compatible server are untested. Precomputed image embeddings and the
  disaggregated encoder roles are not supported.
- **Refused or not implemented.** Chunked or segmented prefill, prefix
  caching, quantization, the FP8 KV cache, speculative decoding, decode
  context parallelism and the Neuron component data parallelism are refused.
  LoRA and pipeline parallelism are not implemented.
- **Sampling and scheduling.** The tests use greedy on-device sampling
  (`"all_greedy": true`) and synchronous scheduling; non-greedy on-device
  sampling and asynchronous scheduling are untested.
- **The logits at the argmax divergences.** The log does not record the
  logits of the two competing tokens at the 4 divergences of each case, so
  this report gives no FP32, CPU BF16 and Neuron logits for them. It gives
  the gap between the Neuron logits, which is over 1 BF16 ULP at each of the
  4 tokens, and the errors against FP32 above.
- **The serve outputs** and the 512-token completion of the long-prompt smoke
  are not checked against a reference.
- **Robot actions.** The conversion of action tokens to robot actions is not
  part of this folder, and no robot evaluation was run.
- **The offline `LLM(...)` example in Usage** was not run as written. The
  integration test builds its engine with the same TP, LNC, lengths, buckets
  and encoder config, but from a local copy of the pinned revision, with the
  logit-validation arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`),
  its own registration and one decode batch bucket per case, and sends its
  prompts as token ids.
- **Dataset evaluation** was not run, and the run times above are not
  performance measurements.
- **Checkpoints other than `openvla/openvla-7b`** are untested.
