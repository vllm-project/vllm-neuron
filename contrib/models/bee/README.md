# Bee (Bee-8B-RL)

This folder serves Bee with vLLM on AWS Trainium through the `vllm-neuron`
plugin: `Open-Bee/Bee-8B-RL`, a LLaVA-OneVision style vision-language model,
in BF16. The model is a SigLIP vision tower (26 layers, hidden size 1152,
384 x 384 tiles of 14 x 14 patches), a two-layer projector with a LayerNorm in
front, and a Qwen3-8B text decoder (36 layers, 32 Q heads, 8 KV heads,
head_dim 128, per-head QK RMSNorm, RoPE theta 1e6, full causal attention, a
152,000-entry vocabulary with an untied LM head). An image becomes one base
tile and a grid of 384 x 384 tiles (anyres). The image layout removes the
padding rows or columns of the grid, downscales a grid that is larger than
about 6 tiles (`anyres_max_6`), and ends each row with an `image_newline`
token. A request takes one image and text, or text only, and gives text out.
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
pip install -e contrib/models/bee
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `BeeForConditionalGeneration`, the architecture in the checkpoint's
`config.json`, in every vLLM process: the front end, the engine core and each
Neuron worker. `vllm serve` and `LLM(...)` then find the architecture with no
other setup.

vLLM has its own class for `BeeForConditionalGeneration`. This registration
replaces it while the package is installed. The factory keeps vLLM's
multimodal processor of that class (`LlavaNextMultiModalProcessor` with
`BeeProcessingInfo`: the checkpoint's anyres preprocessing and the expansion
of the `<image>` placeholder) and declares vLLM's multimodal interface, so the
front end accepts images as before. The differences from vLLM's class:

- An image must come as pixel data. Precomputed image embeddings
  (`image_embeds`) raise an error.
- Video input is not supported.
- The engine needs an `encoder_neuron_config` (below): the vision tower runs
  as its own compiled graph, one tile in one attention block, and writes the
  image tokens into an on-device encoder cache.
- With `--max-num-batched-tokens` equal to `--max-model-len` (the tested
  setting), each prompt prefills in one step and segmented prefill stays off.
  The factory then refuses prefix caching, because the prefill attention sees
  only the tokens of its own step. A smaller `--max-num-batched-tokens` turns
  on the plugin's segmented prefill, which is untested.
- The disaggregated encoder roles (`mm_encoder_only`,
  `mm_language_model_only`) are not supported.

The checkpoint's config class, processor and HF model are remote code in the
checkpoint (`configuration_bee.py`, `processing_bee.py`,
`image_processing_bee.py`, `modeling_bee.py`), so the commands below pass
`--trust-remote-code` (`trust_remote_code=True`).

The configuration of the tests and of the commands below is tensor
parallelism 16 at LNC 1 on one `trn2.48xlarge`: 16 logical NeuronCores (16
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. The text decoder's 32 Q heads and 8 KV heads give each rank 2 Q heads
and 1 KV head (each KV head is on 2 ranks). The vision tower runs at encoder
TP 16: each rank holds 1 of the 16 vision heads and 1/16 of the vision MLP and
of the projector, and runs every tile. The BF16 weights take 1.06 GiB on each
rank, in the 12 GiB of HBM of a rank. The model length is 8192 tokens (the
checkpoint's `max_position_embeddings` is 40960), and each prompt prefills in
one step. The logit test reaches 5,135 positions (a 5,119-token image prompt
and 16 generated tokens), and the long-prompt serve smoke reaches 5,607
positions (a 5,095-token text prompt and 512 generated tokens) with no
reference comparison. Longer contexts are untested.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=10800 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve Open-Bee/Bee-8B-RL \
    --host 127.0.0.1 --port 8000 \
    --revision ef2808afd00cbd4194e0a5b7e6e8c6253dab37e8 \
    --trust-remote-code \
    --dtype bfloat16 --tensor-parallel-size 16 \
    --max-model-len 8192 --max-num-seqs 4 --max-num-batched-tokens 8192 \
    --no-enable-prefix-caching --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [8192], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"num_encoder_input_buckets": [2916, 29160], "encoder_attention_block_size": 729, "tp_size": 16}}'
```

The model-specific arguments:

- `encoder_neuron_config` compiles the vision tower for two calls: 4 tiles
  (2916 rows) and 40 tiles (29160 rows). A tile has 729 patches (27 x 27), one
  729-row attention block. An image needs at most 37 tiles (the base tile and
  a 6 x 6 grid for the 2304 x 2304 pinpoint). An encoder call runs the
  smallest bucket that holds its tiles. `tp_size` 16 shards the tower over the
  16 ranks. The factory rejects an engine without `encoder_neuron_config`, an
  attention block other than 729, a bucket that is not a multiple of 729, a
  largest bucket that holds fewer than 37 tiles, and an encoder DP degree
  above 1.
- `--trust-remote-code` loads the checkpoint's config class and processor.
- `--limit-mm-per-prompt '{"image": 1}'` is the tested setting: one image per
  prompt. One image gives up to about 6,000 image tokens, so the model length
  is 8192.
- `--max-num-batched-tokens 8192` equals `--max-model-len`, so each prompt
  prefills in one step and segmented prefill stays off.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `"on_device_sampling_config": {"all_greedy": true}` makes on-device
  sampling greedy, the tested setting. Non-greedy sampling is untested.
- `--no-async-scheduling` and `--dtype bfloat16` are the settings of the
  integration test. The checkpoint stores BF16.
- `--revision` pins the config, the tokenizer, the processor and the remote
  code. The vLLM Neuron weight loader reads the safetensors files of a Hub id
  from the Hub's default branch (it downloads them without a revision). To
  serve the weights of the pinned revision, download that revision and pass
  its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Open-Bee/Bee-8B-RL",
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
        "model": "Open-Bee/Bee-8B-RL",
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
    model="Open-Bee/Bee-8B-RL",
    revision="ef2808afd00cbd4194e0a5b7e6e8c6253dab37e8",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=16,
    max_model_len=8192,
    max_num_seqs=4,
    max_num_batched_tokens=8192,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"image": 1},
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [8192],
            "num_seqs_buckets": [4],
        },
        "encoder_neuron_config": {
            "num_encoder_input_buckets": [2916, 29160],
            "encoder_attention_block_size": 729,
            "tp_size": 16,
        },
    },
)

# The prompt that the checkpoint's chat template gives for one image. vLLM
# expands the one <image> token to the image's tokens.
prompt = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n<image>\nDescribe the picture in one sentence.<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n"
)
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 16, LNC 1)          | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/Open-Bee/Bee-8B-RL/tree/ef2808afd00cbd4194e0a5b7e6e8c6253dab37e8>
  — the checkpoint that the tests use, at revision
  `ef2808afd00cbd4194e0a5b7e6e8c6253dab37e8`, which the tests pin. The model
  card's license is `apache-2.0`.

Other Bee checkpoints are untested. The config and the factory reject a text
activation other than SiLU, attention bias in the text decoder, a sliding
window, a RoPE type other than `default`, a vision activation other than
`gelu_pytorch_tanh`, a projector activation other than GELU, a projector
without bias, a `vision_feature_layer` other than -1, a
`vision_feature_select_strategy` other than `full`, a `vision_aspect_ratio`
other than `anyres_max_<N>`, a checkpoint without the `image_newline`
parameter or without `image_grid_pinpoints`, a quantization other than BF16 or
a quantized checkpoint, a TP degree that does not split the text heads, a
missing `encoder_neuron_config`, an attention block other than one tile,
encoder buckets that cannot hold the tiles of one image, an encoder DP degree
above 1, the disaggregated encoder roles, the component data-parallel options,
a KV cache dtype other than BF16, speculative decoding, decode context
parallelism, and a prefill that would not attend to the cached context.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `BEE_CHECKPOINT_PATH` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 16
and LNC 1 and validates its logits against the checkpoint's own HF
`BeeForConditionalGeneration` (remote code; FP32, and BF16 teacher-forced),
with three prompts at an 8192-token model length, batch 1 and batch 4: the two
text prompts `"The color of the sky is"` (6 tokens) and
`"A short summary of the history of the printing press:"` (11 tokens), and an
image prompt, the chat turn "Describe the picture in one sentence." with a
1920 x 1080 picture drawn in the test (16 tiles; the unpad and the
`anyres_max_6` downscale apply; 5,090 image tokens, 5,119 prompt tokens). Each
prompt generates 16 greedy tokens. The test asserts `result.passed` of
`multi_prompt_logit_validation`, and it checks that vLLM expands the image
placeholder to the HF processor's token ids. It needs 16 NeuronCores of one
`trn2.48xlarge`. The test registers the architecture in its own process and
fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.

vLLM forks the engine core from the test process, and a forked process hangs
in its first multi-threaded torch op once its parent has run one (torch's CPU
threads use GNU OpenMP, which does not survive a fork). The engine core runs
such an op when it builds its scheduler: it processes a dummy image of the
largest size to size its encoder budget. So the test process runs torch on one
thread with `OMP_NUM_THREADS=1`, and the HF reference runs in a forked child
with the default thread count. Run the integration test in its own pytest
process:

```bash
pytest contrib/models/bee/test/integration/test_model.py \
    -v -s --timeout=14400
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device and no remote code of the
checkpoint:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory (a multimodal text generation model
  with vLLM's Bee processor and its `<image>` placeholder), and the pinned
  revision in the tests and this README.
- `test_config.py`: the config of the pinned checkpoint as a dict and as
  transformers config objects, the rejected configurations, the TP, prefill
  and engine checks, and the weight mappings against the tensor names of the
  pinned checkpoint.
- `test_anyres.py`: for 7 image sizes (no unpad, unpad of rows or columns,
  and the downscale), the 4-tap gather of the image layout against the
  `pack_image_features` code of the checkpoint written out in torch, and the
  image token count against vLLM's `BeeProcessingInfo`; the 37-tile maximum.
- `test_tiny_model_cpu.py`: a tiny random checkpoint (2 Qwen3 layers, 2
  SigLIP layers) on 2 CPU ranks (TP 2, encoder TP 2) at LNC 1, which the test
  sets for its ranks, so a host that exports `NEURON_LOGICAL_NC_CONFIG=2` runs
  the same setup. The shards of the production `load_weights` put back
  together give the checkpoint; `embed_multimodal` writes the 5,090 image
  rows of a 1920 x 1080 image that match a reference built from the
  transformers `Qwen3ForCausalLM` and `SiglipVisionModel` with the projector
  and the anyres pack of the checkpoint; an image prefill with padding slots
  and one decode step give the reference logits. The comparisons are
  three-way (FP32 reference, BF16 reference, the model).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/bee/test/unit -v --timeout=3600
```

On vLLM Neuron 0.32.0.1.3.0, on the host CPU of the `trn2.48xlarge` of the
validation report: 58 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision tower, the image merge and the decoder on the CPU paths of the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

Every result in this section comes from one run of the code and tests in this
folder on one `trn2.48xlarge`, at TP 16 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 (vision encoder TP 16) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [Open-Bee/Bee-8B-RL](https://huggingface.co/Open-Bee/Bee-8B-RL/tree/ef2808afd00cbd4194e0a5b7e6e8c6253dab37e8)
at revision `ef2808afd00cbd4194e0a5b7e6e8c6253dab37e8`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `BEE_CHECKPOINT_PATH`. The server loaded the model by its Hub
id with `--revision`, so its config, tokenizer, processor and remote code came
from the pinned revision; the default branch of the Hub repository is at the
same revision, so its weights did too.

The integration test and the server ran with
`VLLM_NEURON_BACKEND=neuron_native`, `NEURON_LOGICAL_NC_CONFIG=1`,
`VLLM_ENGINE_READY_TIMEOUT_S=10800`, `NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600`
and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600` in the environment, and with
`"logical_nc_config": 1`. `neuron-ls` on the instance reported a
`logical-neuroncore-config` of 2; each worker logged `Neuron HBM: 1.14 GiB
used, 10.86 GiB free (trn2, LNC 1)`, and the KV cache budget line gives
12.00 GiB of HBM per logical NeuronCore, 1.06 GiB of model weights and
0.07 GiB of encoder cache per rank. TP 16 uses 16 of the 128 logical
NeuronCores of the instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (no `VLLM_NEURON_BACKEND`, so the default `neuron_native` route), with `BEE_CHECKPOINT_PATH` set | 58 passed, 0 failed, 0 skipped (37.66 s): `test_config.py` 36, `test_anyres.py` 15, `test_registration.py` 4, `test_tiny_model_cpu.py` 3 |
| `test_model_accuracy[1-8192]` | TP 16, LNC 1, BF16, batch 1, model length 8,192, one prefill step per prompt (`max_num_batched_tokens` 8,192, segmented prefill off), vision encoder TP 16 with buckets of 4 and 40 tiles, 3 prompts × 16 greedy tokens (`The color of the sky is`, 6 tokens; `A short summary of the history of the printing press:`, 11 tokens; the image prompt with the 1920 x 1080 picture, 16 tiles, 5,090 image tokens and 5,119 prompt tokens), on-device greedy sampling | PASSED (600.319 s): 3/3 prompts within every `TOL_MAP` bound (two-way check), aggregate σ-ratio 0.9813 ≤ 1.0, `agg_bc` PASS. One argmax divergence within 1 ULP (prompt 1, generated token 0, Δ 0.0000) |
| `test_model_accuracy[4-8192]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (218.814 s): 3/3 prompts within every `TOL_MAP` bound in all 4 rows (two-way check), aggregate σ-ratio 0.9813 ≤ 1.0, `agg_bc` PASS. The same argmax divergence within 1 ULP in each of the 4 rows (prompt 1, generated token 0, Δ 0.0000) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/bee`, which adds the `bee_neuron.plugin:register` entry point to `vllm.general_plugins` | passed (3/3 prompts), text only. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 5,095-token text prompt (a synthetic ledger of 162 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 5,095 prompt tokens in one prefill step; 512 completion tokens (5,607 of the 8,192 positions), `finish_reason` `length`, 8.8 s |

The integration test took 820.04 s for both cases, including the engine
start of each case, mostly graph compilation (531.71 s and 112.16 s). The
server's engine start took 101.72 s (compilation 100.24 s).

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; it compares nothing with a reference, and the logit test
is the accuracy check. The first 60 characters of its completion are
`'\n\n\n用户现在需要总结每个仓库的交易记录，所以首先得把每个depot（仓库）的记录分类整理，统计每个仓库的活动，包括日期'`
(three newlines, then a restatement of the task in Chinese). The completion
lists the 12 depots of the ledger and quotes their records depot by depot.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-8192]` | 1/3, `The color of the sky is` | PASSED | 0.0072 at token 1 | 0.0107 at token 0 | 0.0107 at token 0 | 0.0107 at token 0 | 0.0000 at token 0 |
| `[1-8192]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0079 at token 0 | 0.0119 at token 10 | 0.0140 at token 3 | 0.0163 at token 3 | none |
| `[1-8192]` | 3/3, the image prompt (the picture and `Describe the picture in one sentence.`) | PASSED | 0.0108 at token 4 | 0.0111 at token 15 | 0.0111 at token 15 | 0.0159 at token 15 | none |
| `[4-8192]` | 1/3, `The color of the sky is` | PASSED | 0.0072 at token 1 | 0.0107 at token 0 | 0.0107 at token 0 | 0.0109 at token 4 | 0.0000 at token 0 (all 4 rows) |
| `[4-8192]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0152 at token 3 | 0.0162 at token 3 | 0.0162 at token 3 | 0.0180 at token 3 | none |
| `[4-8192]` | 3/3, the image prompt | PASSED | 0.0111 at token 3 | 0.0111 at token 3 | 0.0131 at token 15 | 0.0158 at token 15 | none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed: 16 per prompt in
`[1-8192]` and 64 per prompt (16 in each of 4 batch rows) in `[4-8192]`. In
`[4-8192]` the per-row maxima are the same in all 4 rows. Before it compares,
the validator removes a constant shift from the logits; the largest shift was
0.023631, 0.020488 and 0.036226 (prompts 1 to 3) in `[1-8192]`, and
0.017994, 0.040429 and 0.034006 in `[4-8192]`.

At generated token 0 of prompt 1, Neuron's top-1 token is not the top-1
token of the CPU BF16 reference, and Neuron's logits of the two tokens are
equal (Δ 0.0000, within the 1 ULP bound). The validator continues along the
reference tokens (teacher forcing). The log does not print the two token ids
or their FP32 and CPU BF16 logits.

Both cases passed `result.passed` on all three criteria: the per-prompt
two-way check (3/3 prompts), the aggregate σ-ratio (0.9813 ≤ 1.0) and the
aggregate Bhattacharyya check (`agg_bc` PASS: the cross-prompt coefficient
is above 0.99 at every generated token, lowest 0.9920 in `[1-8192]` and
0.9917 in `[4-8192]`). Of the validation result, the test asserts only
`result.passed`; it also asserts that vLLM's prompt ids are the HF prompt
ids. It does not assert the per-prompt FP32 checks, which the log prints for
information: `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 3/3 in both cases
(below).

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-8192]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-8192]` | 1/3 | 0.0084 | 0.0069 | 0.82x | 0.0115 | 0.0121 | 1.05x |
| `[1-8192]` | 2/3 | 0.0130 | 0.0126 | 0.97x | 0.0133 | 0.0136 | 1.02x |
| `[1-8192]` | 3/3 | 0.0124 | 0.0136 | 1.10x | 0.0119 | 0.0128 | 1.08x |
| `[4-8192]` | 1/3 | 0.0084 | 0.0069 | 0.82x | 0.0115 | 0.0121 | 1.05x |
| `[4-8192]` | 2/3 | 0.0130 | 0.0143 | 1.10x | 0.0133 | 0.0121 | 0.91x |
| `[4-8192]` | 3/3 | 0.0124 | 0.0111 | 0.90x | 0.0119 | 0.0128 | 1.08x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token; it
holds for every prompt in both cases. Token by token, the largest L-inf ratio
is 1.68x in `[1-8192]` (prompt 3, generated token 11) and 1.62x in
`[4-8192]` (prompt 3, generated token 5), and the largest L2 ratio is 1.38x
and 1.27x. The per-token checks that the log prints for information are
`pp_tok_linf_1.5x` 1/3, `pp_tok_l2_1.5x` 3/3, `pp_tok_linf_2.0x` 3/3 and
`pp_tok_l2_2.0x` 3/3, in both cases. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt,
text only; first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.'` (the whole output, 3 tokens) |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output, 32 tokens) |
| `def fibonacci(n):` | `'\n    if n <= 1:\n        return n\n    else:\n        return fi'` |

The first request ended after 3 tokens; the other two used all 32. The third
output continues with `fibonacci(n - 1) + fibonacci(n - 2)`. The smoke checks
only that each request returns text; it compares no output with a reference.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `BeeForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | SigLIP vision tower, projector, anyres layout and Qwen3 text decoder, BF16 |
| Parallelism | TP 16 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 1 KV head per rank); vision tower at encoder TP 16 |
| Context length | `--max-model-len 8192`; the logit test prompts have 6, 11 and 5,119 tokens, plus 16 generated tokens (up to 5,135 positions); the long-prompt serve smoke reached 5,607 positions with no reference comparison; contexts above 5,607 tokens are untested |
| Prefill | One step per prompt (segmented prefill off) |
| Vision encoder | One 384 x 384 tile per 729-row attention block; encoder buckets of 4 and 40 tiles; up to 37 tiles per image |
| Registration | `pip install -e contrib/models/bee` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--trust-remote-code`, `--max-num-batched-tokens 8192`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- Only TP 16 at LNC 1 on one `trn2.48xlarge`, with encoder TP 16, is the
  tested setup. Other TP degrees, other encoder TP degrees and LNC 2 are
  untested. TP 2 runs only in the CPU unit tests.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Logit accuracy is checked up to 5,135 positions (the 5,119-token image
  prompt and 16 generated tokens), for the first 16 generated tokens of each
  prompt, and at batch sizes 1 and 4 only. The long-prompt serve smoke
  reached 5,607 positions (a 5,095-token text prompt and 512 generated
  tokens) with no reference comparison. Contexts above 5,607 tokens, and a
  `--max-model-len` above 8192 (up to the checkpoint's 40960), are untested.
- The integration test runs one image size (1920 x 1080, 16 tiles, in the
  40-tile bucket). The 4-tile encoder bucket and other image sizes on the
  device are untested; the CPU tests check the image layout of 7 sizes.
- More than one image in one prompt is untested. Video input, precomputed
  image embeddings and the disaggregated encoder roles are not supported.
- No image request went through `vllm serve`: the serve smokes sent text
  prompts only. The image request through `/v1/chat/completions` and the
  offline `LLM(...)` example in Usage were not run as written. The
  integration test builds its engine with the same TP, LNC, lengths, buckets
  and encoder config, but from a local copy of the pinned revision, with the
  logit-validation arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`),
  one decode batch bucket per case and its own registration, and sends the
  image through `LLM.generate`.
- Chunked prefill with segmented prefill (a `--max-num-batched-tokens` below
  `--max-model-len`, or `kv_segment_size_buckets`) is untested. With
  segmented prefill off, the factory refuses prefix caching.
- Rejected by the factory: quantization, the FP8 KV cache and speculative
  decoding.
- Not tested: LoRA, non-greedy on-device sampling, and a dataset accuracy
  evaluation.
- Other Bee checkpoints are untested.
