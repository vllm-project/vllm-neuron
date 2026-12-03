# R-4B (YannQi/R-4B)

This folder serves R-4B with vLLM on AWS Trainium through the `vllm-neuron`
plugin: `YannQi/R-4B`, an image and text model, in BF16. The model is a SigLIP
vision tower (26 layers, hidden size 1152, 16 heads, head_dim 72), a two-layer
projector (LayerNorm, Linear, GELU, Linear) and a Qwen3-4B text decoder (36
layers, hidden size 2560, 32 Q heads, 8 KV heads, head_dim 128, a QK RMSNorm,
the default 1D RoPE, and a 152000-row LM head tied to the embedding). Images
are split into 384 x 384 anyres crops. A request takes text, or text with one
image, and gives text out. `src/README.md` describes the architecture, the
image path and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/r_vl
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `RForConditionalGeneration`, the architecture in the checkpoint's
`config.json`, in every vLLM process: the front end, the engine core and each
Neuron worker. `vllm serve` and `LLM(...)` then find the architecture with no
other setup. `pip uninstall vllm-neuron-contrib-r-vl` removes the
registration.

vLLM has its own class for `RForConditionalGeneration`
(`vllm/model_executor/models/rvl.py`). This registration replaces it while the
package is installed. The factory keeps vLLM's multimodal processor of that
class (the LLaVA-NeXT anyres processor, which runs the checkpoint's image
processor and expands each `<image>` placeholder to the image tokens) and
declares vLLM's multimodal interface, so the front end accepts images as
before. The differences from vLLM's class:

- One image per prompt. The checkpoint's model code uses the anyres grid only
  for a prompt with one image; with more images it uses only the base crop of
  each, which vLLM's processor does not model. Set
  `--limit-mm-per-prompt '{"image": 1}'`.
- Images only: a video input and precomputed image embeddings
  (`image_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` with one attention block size
  (below): the vision tower runs as its own compiled graph, with each 384 x 384
  crop in one 768-row attention block, and writes the image tokens into an
  on-device encoder cache.
- BF16 only: the factory refuses a quantization setting, a quantized
  checkpoint and a KV cache dtype other than BF16. The disaggregated encoder
  roles (`mm_encoder_only`, `mm_language_model_only`) are not supported.

The configuration of the tests and of the commands below is tensor
parallelism 16 at LNC 1 on one `trn2.48xlarge`. At LNC 1 the instance has 128
logical NeuronCores, and TP 16 uses 16 of them (16 physical NeuronCores). The
text decoder's 32 Q heads and 8 KV heads give each rank 2 Q heads and 1 KV
head (each KV head is on 2 ranks). The vision tower runs at encoder TP 1 with
encoder DP 16 on the same ranks: each rank holds the whole tower and encodes
its share of the crops. LNC 1 is the default of vLLM Neuron 0.32.0.1.3.0, with
12 GiB of HBM per rank; the BF16 weights are 9.6 GB, and at TP 16 a rank holds
about 0.58 GB of text weights and all 0.82 GB of the vision tower and
projector. The commands set the degree with the top-level
`"logical_nc_config": 1` key of `--additional-config`, because a Kubernetes
device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.

### Serve with the OpenAI-compatible server

The first start compiles the 36-layer text graphs and the 26-layer encoder
graph, which takes longer than the default timeouts of vLLM and of the Neuron
compiler. The integration test raises them to these values unless they are
set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve YannQi/R-4B \
    --revision 0fbbf22db6867d9ac260d8181ac655fd915c9415 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"num_encoder_input_buckets": [3840], "encoder_attention_block_size": 768}}'
```

The model-specific arguments:

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--trust-remote-code`: the checkpoint's `model_type` (`R`) is not in
  transformers. Its config class, processor and image processor are remote
  code in the checkpoint (`auto_map` in `config.json` and
  `preprocessor_config.json`), and vLLM's processor of this architecture runs
  them. The model code of this folder does not use the checkpoint's remote
  model code.
- `--dtype bfloat16`: the checkpoint's `config.json` gives `float32`, but its
  tensors are BF16, the dtype that the model serves.
- `encoder_neuron_config` compiles the vision tower for one bucket of 3840
  rows: 5 attention blocks of 768 rows, the crops of the largest anyres grid
  (2 x 2 and the base crop). The block size must be a multiple of 128 and at
  least 768, so that one block holds one crop. Without `"tp_size"`, the
  encoder runs at TP 1 with encoder DP over the 16 ranks, the tested layout.
- `--limit-mm-per-prompt '{"image": 1}'`: one image per prompt (see above).
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step and segmented prefill stays off. The factory refuses a
  `--max-num-batched-tokens` smaller than `--max-model-len` when segmented
  prefill is off, because a later chunk would not attend to the earlier ones.
- `"logical_nc_config": 1` sets LNC 1 (see above).
- The bucket lists compile one prefill size and one decode batch size.
- `"on_device_sampling_config": {"all_greedy": true}` makes on-device sampling
  greedy, the tested setting. Non-greedy sampling is untested.
- `--no-enable-prefix-caching` and `--no-async-scheduling` are the settings of
  the integration test.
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
        "model": "YannQi/R-4B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

An image request sends the image through `/v1/chat/completions`, here as a
base64 data URL of a local 384 x 384 file:

```bash
IMAGE=$(base64 -w0 picture.png)
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "YannQi/R-4B",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMAGE"'"}},
            {"type": "text", "text": "Describe this picture."}
        ]}],
        "max_tokens": 256,
        "temperature": 0
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the three timeouts above in the environment for the first, compiling run):

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="YannQi/R-4B",
    revision="0fbbf22db6867d9ac260d8181ac655fd915c9415",
    trust_remote_code=True,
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
            "num_encoder_input_buckets": [3840],
            "encoder_attention_block_size": 768,
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=64)
# vLLM expands the <image> placeholder to the image's tokens.
image = Image.open("picture.png").convert("RGB").resize((384, 384))
prompt = (
    "<|im_start|>user\n<image>\nDescribe this picture.<|im_end|>\n"
    "<|im_start|>assistant\n<think>"
)
outputs = llm.generate(
    [
        "The capital of France is",
        {"prompt": prompt, "multi_modal_data": {"image": image}},
    ],
    sampling_params,
)
for output in outputs:
    print(output.outputs[0].text)
```

The image prompt is the text that the checkpoint's chat template gives for one
user turn with one image (the template ends the generation prompt with
`<think>`).

Without the install, copy `src/` into your application as a package and
register the factory before you construct `LLM(...)`:
`ModelRegistry.register_model("RForConditionalGeneration",
RForConditionalGeneration)` (option 1 in [contrib/README.md](../../README.md),
"How do I register a custom model with vLLM?"). That registration reaches
vLLM's engine-core and worker processes only through the default `fork` start
method. With `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)      | 2.33 and earlier |
| ---------------------- | ------------------------------------ | ---------------- |
| Trn3                   | Not tested                           | Not tested       |
| Trn2                   | Working (TP 16, LNC 1)               | Not tested       |

The Trn2 cell is the configuration of the validation report below. The code
in this folder has run on vLLM Neuron 0.32.0.1.3.0 only; everything outside
the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/YannQi/R-4B/tree/0fbbf22db6867d9ac260d8181ac655fd915c9415>
  — the checkpoint that the tests use, at revision
  `0fbbf22db6867d9ac260d8181ac655fd915c9415`, which the tests pin (BF16
  tensors, 3 safetensors files, 9.6 GB). The model card's license is
  `apache-2.0`.

Other `RForConditionalGeneration` checkpoints are untested. The config and
the factory refuse a text activation other than SiLU, an attention bias, a
sliding window, a RoPE type other than the default or a RoPE scaling, a vision
activation other than the tanh GELU, a projector activation other than the
exact GELU, a projector without bias, a missing `image_newline`, a vision
feature layer other than -1, a feature strategy other than `full`, an aspect
ratio mode other than `anyres` (for example `anyres_max_9`), grid pinpoints
that are not whole crops, a TP degree that does not divide the Q heads, the
MLP or the vocabulary, a KV head count and TP degree that do not divide each
other, an encoder TP degree that does not divide the vision heads or the
vision MLP, a quantization other than BF16, a quantized checkpoint, the
disaggregated encoder roles, an encoder config with more than one attention
block size or an attention block that does not hold one crop, a KV cache
dtype other than BF16, and a chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 16
and LNC 1 on one `trn2.48xlarge` and validates its logits against a CPU
reference, at a 2048-token model length, batch 1 and batch 4 (each prompt in
4 sequences): the two text prompts `"The color of the sky is"` and
`"A short summary of the history of the printing press:"`, and an image
prompt, the chat-template text of one user turn with a 384 x 384 picture that
the test draws in code (3 crops, 1512 image tokens) and the question
`"Describe the shapes in the picture."` (1529 prompt tokens). Each prompt
generates 16 greedy tokens, and each prompt prefills in one step. The
reference is the checkpoint's own model code (`modeling_r.py`, loaded with
`trust_remote_code`) on the host CPU, in FP32 and in BF16, through the
plugin's reference functions; it takes the image pixels from the checkpoint's
image processor. The test asserts `result.passed` of
`multi_prompt_logit_validation` with the template's tolerance map (top-K
bounds 0.03, 0.05, 0.08 and 0.09 with an atol of 1e-5), and it checks that
vLLM expands the image placeholder to the reference prompt ids. It reads the
checkpoint from `R_VL_CHECKPOINT_PATH` (a local snapshot of the pinned
revision) when it is set, and downloads the pinned revision (9.6 GB)
otherwise. It registers the architecture in its own process and fails early
unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.

vLLM forks the engine core from the test process, and a forked process hangs
in its first multi-threaded torch op once its parent has run one (torch's CPU
threads use GNU OpenMP, which does not survive a fork). The engine core runs
such an op when it builds its scheduler: it processes a dummy image of the
largest size to size its encoder budget. So the test process runs torch on one
thread with `OMP_NUM_THREADS=1`, and the HF reference runs in a forked child
with the default thread count. Run the integration test in its own pytest
process:

```bash
R_VL_CHECKPOINT_PATH=/path/to/R-4B VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/r_vl/test/integration/test_model.py \
    -v -s --timeout=14400
```

The reference runs the 4.8B model on the host CPU in FP32 and in BF16 before
the engine starts, and each case compiles its graphs, so the timeout is long.
The `--timeout` option comes from the `pytest-timeout` plugin
(`pip install pytest-timeout`).

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device. It downloads the
configuration, tokenizer, processor and remote code files of the pinned
revision (unless `R_VL_CHECKPOINT_PATH` is set), but no weights:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/r_vl/test/unit -v
```

- `test_registration.py` (5 tests): the entry point, the lazy and repeatable
  `register()` that replaces vLLM's own class, vLLM's view of the factory (a
  multimodal text generation model with vLLM's R-VL processor), the runner
  interfaces of the model (encoder warmup, no M-RoPE), and the pinned
  revision in the tests and both READMEs.
- `test_config.py` (20 tests): the config of the pinned `config.json` (from a
  dict, a path and the checkpoint's `PretrainedConfig`) and of the
  transformers 5 RoPE layout, each config feature that it refuses (13 cases),
  the setup that the factory accepts and each setting that it refuses, the
  engine checks (the KV cache dtype, a chunked prefill without segmented
  prefill), the encoder block size, bucket selection and vision MLP chunks,
  and the 1D RoPE against the transformers Qwen3 RoPE.
- `test_anyres.py` (4 tests): for 9 image sizes, the grid, the crop count and
  the packed token order against `pack_image_features` of the checkpoint's
  model code, the image token count against the checkpoint's processor and
  vLLM's processor, the patch rows against the patch convolution, and the
  prompt of the test picture (3 crops, 1512 image tokens, 1529 tokens).
- `test_weight_mapping.py` (2 tests): the mappings against the checkpoint
  index of the pinned revision (every used checkpoint key, once; the only
  unused keys are the tied `lm_head.weight` and the SigLIP `post_layernorm`),
  and against the parameters of the model built at TP 1.
- `test_tiny_model_cpu.py` (10 tests: 5 tests, each at encoder TP 2 and at
  encoder TP 1 with encoder DP 2): a tiny random checkpoint (2 text layers
  and 2 vision layers, with 1 KV head per rank and a padded vision MLP) on 2
  CPU ranks (TP 2), against the checkpoint's own model class with the same
  weights. The shards of the production `load_weights` put back together give
  the checkpoint; `embed_multimodal` writes the packed tokens of two images
  (3 and 5 crops, two encoder runs) that match the reference; a prefill with
  the merged image tokens and padding slots (-1), then 15 teacher-forced
  decode steps, give the logits of the reference at all 16 steps, and so does
  a text-only prompt; a video, image embeddings, a wrong cache block size, a
  missing mm_hash and too few crops raise before any cache block is
  allocated. The comparisons are three-way
  (FP32 reference, BF16 reference, the model). The image token comparison uses
  a Bhattacharyya floor of 0.98 instead of 0.99, with the measured values in
  the test (BC 0.9896, sigma ratio 1.243, worst L-inf ratio 1.54x, worst L2
  ratio 1.30x); the prefill comparisons that read these tokens use the
  defaults. The prefill comparisons check 16 logit rows, so that each
  Bhattacharyya coefficient bins 8192 errors: with 4 rows (2048 errors) the
  histograms are too sparse to reach 0.99 reliably even for two samples of
  one error distribution (the test gives the measured values).

In the validation run below, on the host CPU of the `trn2.48xlarge` with
`R_VL_CHECKPOINT_PATH` set: 41 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision tower, the image merge and the decoder on the CPU paths of the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

One run on one `trn2.48xlarge` at TP 16 and LNC 1: the unit tests, the
integration test, then the serve command under Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 (vision tower at encoder TP 1, encoder DP 16) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: the pinned revision `0fbbf22db6867d9ac260d8181ac655fd915c9415`,
read by the tests from a local snapshot through `R_VL_CHECKPOINT_PATH`. The
server loaded it by its Hub id with `--revision` (config, tokenizer and
processor at the pinned revision; weights from the default branch, see
Usage). The environment also set `VLLM_NEURON_BACKEND=neuron_native`,
`NEURON_LOGICAL_NC_CONFIG=1` and the three timeouts under Usage. Each worker
logged `Neuron HBM: 1.33 GiB used, 10.67 GiB free (trn2, LNC 1)` and a KV
cache budget from 12.00 GiB of HBM per logical NeuronCore, 1.30 GiB of model
weights and 0.02 GiB of encoder cache per rank; each engine logged a KV cache
of 192,928 tokens.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU of the instance, with `R_VL_CHECKPOINT_PATH` set | 41 passed, 0 failed, 0 skipped (44.43 s) |
| `test_model_accuracy[1-2048]` | TP 16, LNC 1, BF16, batch 1, model length 2,048, one prefill step per prompt, vision tower at encoder TP 1 and encoder DP 16 with one 3,840-row encoder bucket of 768-row blocks, 3 prompts (2 text, 1 image) × 16 greedy tokens, on-device greedy sampling | PASSED (220.809 s), per-prompt two-way check 3/3 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (174.456 s), per-prompt two-way check 3/3 in all 4 rows |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/r_vl` | passed (3/3 prompts), text only, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server: a 1,447-token text prompt (a synthetic ledger of 46 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens in one prefill step, 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length`, 6.7 s |

The integration test took 396.35 s for both cases. The first case computed
the HuggingFace FP32 and BF16 reference logits in a forked child (35.08 s)
and stored them in the plugin's golden cache; the second case read them from
that cache. The engine start took 124.03 s and 77.29 s (graph compilation
122.57 s and 75.92 s), and the server's 72.49 s (compilation 71.12 s). The
serve smokes check that each completion is non-empty, and for the long prompt
the token counts and the finish reason; they have no reference. The
long-prompt completion starts
`"-\nTo\nOkay, let's tackle this problem. The user wants a detai"`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0144 at token 6 | 0.0232 at token 8 | 0.0232 at token 8 | 0.0262 at token 13 | 0.0000 (none) |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0101 at token 6 | 0.0248 at token 0 | 0.0248 at token 0 | 0.0248 at token 0 | 0.0000 (none) |
| `[1-2048]` | 3/3, the image prompt (the picture and `Describe the shapes in the picture.`, 1,529 tokens) | PASSED | 0.0160 at token 0 | 0.0160 at token 0 | 0.0166 at token 15 | 0.0166 at token 15 | 0.0000 (at token 0) |
| `[4-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0149 at token 5 | 0.0221 at token 5 | 0.0245 at token 5 | 0.0478 at token 8 | 0.0000 (none) |
| `[4-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0130 at token 7 | 0.0248 at token 0 | 0.0248 at token 0 | 0.0248 at token 0 | 0.0000 (none) |
| `[4-2048]` | 3/3, the image prompt | PASSED | 0.0160 at token 0 | 0.0160 at token 0 | 0.0160 at token 0 | 0.0161 at token 15 | 0.0000 (at token 0, in all 4 rows) |

Neuron against the CPU BF16 reference; token 0 is the first generated token.
`[4-2048]` validates 16 tokens in each of its 4 batch rows, with the same
per-row maxima in all rows. Before it compares, the validator removes a
constant shift from the logits; the largest shift was 0.106273, 0.028256 and
0.086056 (prompts 1 to 3) in `[1-2048]`, and 0.138942, 0.033167 and 0.064742
in `[4-2048]`.

The argmax divergence at the first generated token of the image prompt is a
tie: Neuron's logits of its own token and of the CPU BF16 reference's top-1
token are equal to the four printed decimals (0.0000), inside the 1-ULP
bound, and the validator continues along the reference tokens.

`[1-2048]` meets `result.passed` on the per-prompt two-way check, and also on
the aggregate σ-ratio (0.9908 ≤ 1.0) and on `agg_bc` (the lowest cross-prompt
Bhattacharyya coefficient is 0.9920, at token 10, against 0.99). `[4-2048]`
meets it on the per-prompt two-way check only: its aggregate σ-ratio is
1.0212, and `agg_bc` fails (0.9853 at token 7).

Error against the FP32 reference (max over the 16 generated tokens; batch row
0 for `[4-2048]`, the only row the log prints; the ratios are those of the
printed maxima):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.0265 | 0.0229 | 0.86x | 0.0319 | 0.0300 | 0.94x |
| `[1-2048]` | 2/3 | 0.0141 | 0.0159 | 1.13x | 0.0236 | 0.0233 | 0.99x |
| `[1-2048]` | 3/3 | 0.0118 | 0.0113 | 0.96x | 0.0182 | 0.0163 | 0.90x |
| `[4-2048]` | 1/3 | 0.0265 | 0.0292 | 1.10x | 0.0319 | 0.0320 | 1.00x |
| `[4-2048]` | 2/3 | 0.0141 | 0.0159 | 1.13x | 0.0236 | 0.0233 | 0.99x |
| `[4-2048]` | 3/3 | 0.0118 | 0.0121 | 1.03x | 0.0182 | 0.0163 | 0.90x |

The informational checks, which the test does not assert, over all rows:
`pp_max_l2_1.5x`, `pp_max_linf_1.5x`, `pp_static_0.03` and `pp_static_0.05`
are 3/3 in both cases, and every other `pp_*` check is 3/3 in `[1-2048]`. In
`[4-2048]`, `pp_tok_l2_1.5x` and `pp_tok_linf_2.0x` are 2/3 and
`pp_tok_linf_1.5x` is 0/3; in row 0 the per-token L-inf ratio reaches 2.28x
at token 5 of prompt 1 (Neuron 0.0292, CPU BF16 0.0128), 1.65x at token 7 of
prompt 2 and 1.52x at token 13 of prompt 3.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt,
text only; first 60 characters of each output as a Python string literal. One
request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of Germany is Berlin. The capital of Ita'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return []\n    elif n == 1:\n        r'` |

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `RForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | SigLIP vision tower, projector and anyres packing, and the Qwen3 text decoder with the default 1D RoPE, BF16 |
| Parallelism | TP 16 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 1 KV head per rank); vision tower at encoder TP 1 with encoder DP 16 |
| Context length | `--max-model-len 2048`; the logit test reaches 1,545 positions (the 1,529-token image prompt and 16 generated tokens), the long-prompt serve smoke 1,959 with no reference comparison |
| Prefill | One step per prompt (segmented prefill off) |
| Vision tower | One 384 x 384 crop per 768-row attention block; one bucket of 5 blocks |
| Registration | `pip install -e contrib/models/r_vl` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--trust-remote-code`, `--dtype bfloat16`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

Not tested or not supported:

- TP degrees other than 16, other encoder TP or DP degrees, LNC 2,
  multi-node setups, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
  TP 2 (encoder TP 2, or encoder TP 1 with encoder DP 2) runs only in the CPU
  unit tests, on a tiny random-weight checkpoint.
- Logit accuracy beyond the first 16 generated tokens of each prompt (at most
  1,545 positions), and batch sizes other than 1 and 4. Contexts above the
  1,959 positions of the long-prompt serve smoke, and a `--max-model-len`
  above 2048 (the config allows 40,960 positions), are untested.
- Images other than one 384 x 384 image (3 crops) on Neuron (the CPU tests
  cover 3- and 5-crop grids with the tiny checkpoint), other encoder buckets
  or block sizes, and `encoder_graph_shapes`, which the plugin logs as the
  replacement of the two encoder options that the commands use.
- An image request through `vllm serve` (the serve smokes sent text only), and
  the `/v1/chat/completions` and offline `LLM(...)` examples as written. The
  integration test sends its image through `LLM.generate` with the same TP,
  LNC, lengths, prefill bucket and encoder config, but from a local snapshot,
  with its own registration, the logit-validation arguments and the decode
  batch bucket of its case.
- Not supported: more than one image per prompt, video input and precomputed
  image embeddings. Refused by the factory: the disaggregated encoder roles,
  quantization, the FP8 KV cache, and a chunked prefill without segmented
  prefill.
- Segmented prefill, prefix caching, LoRA, speculative decoding, pipeline
  parallelism, non-greedy on-device sampling, asynchronous scheduling, a
  dataset accuracy evaluation (for example MMMU), and other checkpoints of
  the architecture.
