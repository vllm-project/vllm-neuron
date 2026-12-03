# Keye-VL-1.5 (Image and Text)

Serve Keye-VL-1.5 (`Kwai-Keye/Keye-VL-1_5-8B`) in BF16 with vLLM on AWS
Trainium through the `vllm-neuron` plugin. A request takes text, or text with
an image, and returns text. The model is a SigLIP vision encoder, the `mlp_AR`
projector and a Qwen3 text decoder with a 3D M-RoPE. The implementation is in
`src/`, and `src/README.md` describes the architecture, the image path and the
kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/keye_vl1_5
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `KeyeVL1_5ForConditionalGeneration` in every vLLM process, so
`vllm serve` and `LLM(...)` find the architecture with no other setup. vLLM
has its own class for this architecture; the registration replaces it while
the package is installed. The factory keeps vLLM's multimodal processor of
that class (it runs the checkpoint's image processor and expands each
`<|image_pad|>` placeholder to the image tokens), so the front end accepts
images as before.

The commands below are the tested configuration: TP 8 at LNC 1 on one
`trn2.48xlarge`, with the vision encoder at encoder TP 8 on the same ranks.
LNC 1 is the vLLM Neuron 0.32.0.1.3.0 default; `"logical_nc_config": 1` sets it
explicitly because a Kubernetes device plugin can set
`NEURON_LOGICAL_NC_CONFIG=2`.

### Serve with the OpenAI-compatible server

The first start compiles the text and vision encoder graphs, which takes
longer than the default timeouts of vLLM and of the Neuron compiler. The
integration test raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve Kwai-Keye/Keye-VL-1_5-8B \
    --revision b4d413e4f42a3999af1f5ba0e281c7d51d6b93de \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1, "video": 0}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"tp_size": 8, "num_encoder_input_buckets": [1024], "encoder_attention_block_size": 1024}}'
```

The model-specific arguments:

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--trust-remote-code`: the checkpoint's config class, processor and image
  processor are remote code, and vLLM's processor for this architecture runs
  them. The model code in `src/` does not use the checkpoint's model code.
- `--limit-mm-per-prompt '{"image": 1, "video": 0}'`: one image per prompt.
  The factory refuses an engine that accepts video.
- `encoder_neuron_config` is required. It compiles the vision encoder for one
  1024-patch attention block at encoder TP 8; without `"tp_size"` the encoder
  runs at TP 1 with encoder data parallelism, which is untested.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. The factory refuses a smaller value when segmented
  prefill is off.
- `--revision` pins the config, the tokenizer and the processor. The vLLM
  Neuron weight loader reads the safetensors files of a Hub id from the
  default branch; to serve the weights of the pinned revision, download it and
  pass the local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Kwai-Keye/Keye-VL-1_5-8B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

An image request goes through `/v1/chat/completions`, here as a base64 data
URL of a local 448 x 448 file:

```bash
IMAGE=$(base64 -w0 picture.png)
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Kwai-Keye/Keye-VL-1_5-8B",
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
the three timeouts above for the first, compiling run):

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="Kwai-Keye/Keye-VL-1_5-8B",
    revision="b4d413e4f42a3999af1f5ba0e281c7d51d6b93de",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"image": 1, "video": 0},
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
        "encoder_neuron_config": {
            "tp_size": 8,
            "num_encoder_input_buckets": [1024],
            "encoder_attention_block_size": 1024,
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=64)
# vLLM expands the <|image_pad|> placeholder to the image's tokens.
image = Image.open("picture.png").convert("RGB").resize((448, 448))
prompt = (
    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
    "Describe this picture.<|im_end|>\n<|im_start|>assistant\n"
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

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("KeyeVL1_5ForConditionalGeneration",
KeyeVL1_5ForConditionalGeneration)` before you construct `LLM(...)`. That
registration reaches vLLM's engine-core and worker processes only through the
default `fork` start method.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 8, LNC 1) | Not tested |

## Example Checkpoints

- <https://huggingface.co/Kwai-Keye/Keye-VL-1_5-8B/tree/b4d413e4f42a3999af1f5ba0e281c7d51d6b93de>
  — the only checkpoint with recorded runs, at revision
  `b4d413e4f42a3999af1f5ba0e281c7d51d6b93de`, which the tests pin (BF16, 4
  safetensors files, 17.4 GB). The Hub redirects the name to
  `Kling-Keye-Official/Keye-VL-1_5-8B`. The model card's license is
  `apache-2.0`.

Other `KeyeVL1_5ForConditionalGeneration` checkpoints are untested. The config
and the factory refuse a geometry that the implementation does not cover (see
`src/README.md`, "Limits"), for example an attention bias, a sliding window, a
RoPE other than the M-RoPE or a checkpoint dtype other than BF16.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 and validates its logits against a CPU reference, at a 2048-token model
length with batch 1 and batch 4. It runs two text prompts and one image prompt
(a 448 x 448 picture that the test draws, 256 image tokens), 16 greedy tokens
each. The reference, `test/keye_vl1_5_reference.py`, is an independent torch
transcription of the checkpoint's vision encoder, projector and text decoder,
run in FP32 and in BF16. The test reads the checkpoint from
`KEYE_VL1_5_CHECKPOINT_PATH` when it is set, and downloads the pinned revision
(17.4 GB) otherwise:

```bash
KEYE_VL1_5_CHECKPOINT_PATH=/path/to/Keye-VL-1_5-8B VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/keye_vl1_5/test/integration/test_model.py \
    -v -s --timeout=14400
```

The test registers the factory itself, so it does not need the `pip install`,
and it fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.
The `--timeout` option comes from the `pytest-timeout` plugin.

### Unit tests

`test/unit/` runs with no Neuron device. It downloads `config.json` and
`model.safetensors.index.json` of the pinned revision (unless
`KEYE_VL1_5_CHECKPOINT_PATH` is set), but no weights:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/keye_vl1_5/test/unit -v
```

The 52 tests cover the registration contract, the config and factory checks,
the weight mappings against the checkpoint index, the CPU inputs of the vision
encoder and the M-RoPE positions, and a tiny random checkpoint on 2 CPU ranks
(TP 2, encoder TP 2) whose image tokens, prefill and decode logits are compared
three-way with FP32 and BF16 references. The folder has no module tests.

The tests load `src/` and the test helpers by file location through
`test/_local_src.py`. Every contrib model has a `test/integration/test_model.py`,
so collect one model per pytest invocation or pass `--import-mode=importlib`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 (vision encoder TP 8) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint revision `b4d413e4f42a3999af1f5ba0e281c7d51d6b93de`. The tests read
a local snapshot through `KEYE_VL1_5_CHECKPOINT_PATH`; the server got the Hub
id with `--revision`, and the Hub's default branch is at the same revision.
After the weights load each worker logs
`Neuron HBM: 2.20 GiB used, 9.80 GiB free (trn2, LNC 1)`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance | 50 passed, 2 failed (see below) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, batch 1, model length 2,048, vision encoder TP 8 with one 1024-patch block; 2 text prompts and 1 image prompt, 16 greedy tokens each | PASSED (166.08 s) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (128.61 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/keye_vl1_5` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, one 1,447-token text prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: one prefill step, 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length`, 8.5 s |

Both cases and the server warmed up one prefill graph (`bucket_size=2048`), one
decode batch bucket and one vision encoder graph (bucket 1024, block size
1024). The long-prompt smoke checks lengths and the finish reason only.

The two unit failures are `test_tiny_model_cpu.py::test_image_encoder_matches_reference[128]`
and `[8]`, which compare the image tokens of the tiny checkpoint with the FP32
and BF16 references. On the host CPU of the instance both give a BC of 0.9898,
below the 0.99 bound of `assert_close_three_way`, and a σ-ratio of 1.213. On a
host CPU without Neuron devices, in the same image, the suite gives 52 passed,
with a BC of 0.9907 and a σ-ratio of 1.202 for these two cases.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0078 at token 1 | 0.0088 at token 0 | 0.0096 at token 11 | 0.0096 at token 11 | at tokens 0 and 6, gap 0.0000 |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0098 at token 0 | 0.0098 at token 0 | 0.0115 at token 7 | 0.0115 at token 7 | none |
| `[1-2048]` | 3/3, the image prompt, `Describe the shapes in the picture.` | PASSED | 0.0163 at token 0 | 0.0173 at token 0 | 0.0173 at token 0 | 0.0328 at token 0 | none |
| `[4-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0078 at token 1 | 0.0118 at token 8 | 0.0118 at token 8 | 0.0118 at token 8 | at token 0 in all 4 rows, gap 0.0000 |
| `[4-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0098 at token 0 | 0.0111 at token 8 | 0.0111 at token 8 | 0.0111 at token 8 | none |
| `[4-2048]` | 3/3, the image prompt, `Describe the shapes in the picture.` | PASSED | 0.0163 at token 0 | 0.0173 at token 0 | 0.0173 at token 0 | 0.0328 at token 0 | none |

Neuron against the CPU BF16 reference; token is the generated token (0 is the
first). Every generated token of every prompt is within every bound, and in
`[4-2048]` the per-row maxima are the same in all 4 rows. Each argmax
divergence is a tie: the Neuron logits of the Neuron greedy token and of the
CPU BF16 argmax are equal (gap 0.0000).

`[1-2048]` also passes on the aggregate σ-ratio (0.9731 ≤ 1.0); `[4-2048]`
passes on the per-prompt two-way check only (aggregate σ-ratio 1.0005).
`agg_bc` is FAIL in both (lowest cross-prompt BC 0.9340, at token 0).

Error against the FP32 reference, per prompt (maximum over the 16 generated
tokens, batch row 0):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.0118 | 0.0093 | 0.79x | 0.0168 | 0.0176 | 1.05x |
| `[1-2048]` | 2/3 | 0.0121 | 0.0117 | 0.97x | 0.0724 | 0.0726 | 1.00x |
| `[1-2048]` | 3/3 | 0.0376 | 0.0380 | 1.01x | 0.0578 | 0.0569 | 0.98x |
| `[4-2048]` | 1/3 | 0.0118 | 0.0105 | 0.89x | 0.0168 | 0.0190 | 1.13x |
| `[4-2048]` | 2/3 | 0.0121 | 0.0117 | 0.97x | 0.0724 | 0.0726 | 1.00x |
| `[4-2048]` | 3/3 | 0.0376 | 0.0380 | 1.01x | 0.0578 | 0.0570 | 0.99x |

`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 3/3 in both cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
one request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output. First 60 characters of each output, as a Python string literal (the
`def fibonacci(n):` output has no newline characters):

| Prompt | Output |
|---|---|
| `The capital of France is` | `' a city that is steeped in history, culture and romance.\nIt '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'    if n <= 0:        return "Please enter a positive intege'` |

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `KeyeVL1_5ForConditionalGeneration` |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (4 Q heads and 1 KV head per rank); vision encoder TP 8 (2 heads per rank) |
| Lengths and buckets | `--max-model-len 2048`, `--max-num-batched-tokens 2048` (one prefill step per prompt), prefill bucket `[2048]`, decode batch bucket `[batch size]` |
| Vision encoder | One 1024-patch attention block and bucket (a 448 x 448 image), one image per prompt |
| Cases | batch 1 and batch 4; prompts of fewer than 300 tokens with 16 generated tokens |
| Context | Logit accuracy is tested only for prompts of fewer than 300 tokens. The long-prompt serve smoke reached 1,959 positions without a reference comparison; positions above 1,959 are untested (the checkpoint allows 131072) |

### Exceptions

- **Two CPU unit tests fail on the host CPU of the `trn2.48xlarge`**, on the
  BC bound, and pass on a host CPU without Neuron devices (see Results).
- **`test_model_accuracy[4-2048]` passes on the per-prompt two-way check
  only**; its aggregate σ-ratio is above 1.0.
- **Images only.** A video input raises an error and the factory refuses an
  engine that accepts video. Precomputed image embeddings (`image_embeds`)
  raise an error.
- **Image size.** An image must fit one encoder attention block (1024 patches
  of 14 x 14 pixels in the tested setup). The plugin's request check of image
  sizes does not cover contrib models, so a larger image raises in the encoder
  step instead of being rejected at the request.
- **BF16 only.** Quantization, quantized checkpoints and a KV cache dtype
  other than BF16 are refused. The disaggregated encoder roles
  (`mm_encoder_only`, `mm_language_model_only`), LoRA and pipeline
  parallelism are not supported.
- **Deprecated encoder keys.** The tested `encoder_neuron_config` uses
  `num_encoder_input_buckets` and `encoder_attention_block_size`, which the
  plugin logs as deprecated in favour of `encoder_graph_shapes`. A setup with
  `encoder_graph_shapes` is untested.
- **Not run as written:** the image request through `/v1/chat/completions` and
  the offline `LLM(...)` example. The integration test builds its engine with
  the same TP, LNC, lengths, buckets and encoder config and sends token ids.
- **Untested configurations.** TP degrees other than 8, LNC 2, other encoder
  TP degrees and encoder data parallelism; images other than one 448 x 448
  image per prompt; segmented prefill, prefix caching, speculative decoding,
  non-greedy sampling and asynchronous scheduling; dataset evaluation; other
  checkpoints; Trn3 and any vLLM Neuron version other than 0.32.0.1.3.0.
