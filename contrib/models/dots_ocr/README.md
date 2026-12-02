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
TP 2. The BF16 weights (about 6.1 GB) take about 3 GB of the 12 GiB of HBM of
each rank. The model length is 2048 tokens, and a prompt prefills in one step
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
| Trn2                   | Device results pending (TP 2, LNC 1) | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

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
`result.passed` of `multi_prompt_logit_validation`, and it checks that vLLM
expands the image placeholder to the HF prompt ids. It needs 2 NeuronCores of
one `trn2.48xlarge`. The test registers the architecture in its own process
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

On vLLM Neuron 0.32.0.1.3.0 on a host CPU: 22 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision tower, the image merge and the decoder on the CPU paths of the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `DotsOCRForCausalLM` (the `architectures` field of the checkpoint) |
| Implementation | Vision tower and Qwen2 text stack, BF16 |
| Parallelism | TP 2 at LNC 1 on one `trn2.48xlarge` (6 Q heads and 1 KV head per rank); vision tower encoder TP 2 (6 heads per rank) |
| Context length | `--max-model-len 2048`; the integration test prompts have 6, 11 and 268 (OCR) tokens, plus 16 generated tokens; longer contexts are untested |
| Prefill | One step per prompt (segmented prefill off) |
| Vision tower | One 2048-row attention block per image; `max_pixels` 401408 (2048 patches of 14 x 14 pixels) |
| Registration | `pip install -e contrib/models/dots_ocr` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--trust-remote-code`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, `--mm-processor-kwargs '{"max_pixels": 401408}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- Only TP 2 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees, other encoder TP degrees (the CPU unit tests run encoder TP 1 and
  2 with a tiny checkpoint), encoder data parallelism and LNC 2 are untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Contexts above the tested prompts are untested: the longest test prompt is
  the 268-token OCR prompt, with 16 generated tokens. A `--max-model-len`
  above 2048, up to the checkpoint's 131072, is untested.
- Encoder buckets and attention blocks other than 2048 are untested. The
  integration test runs one image size (448 x 448); the CPU tests run
  224 x 280 with the tiny checkpoint.
- More than one image in one prompt, and more than one different image in
  flight at the same time, are untested (see the encoder cache note under
  Usage). Video input, precomputed image embeddings and the disaggregated
  encoder roles are not supported.
- The OCR request in the offline `LLM(...)` example in Usage was not run as
  written. The integration test builds its engine with the same TP, LNC,
  lengths, buckets, `max_pixels` and encoder config, from a local snapshot of
  the pinned revision, plus the logit-validation arguments and its own
  registration, and sends the image with the prompt token ids through
  `LLM.generate`. `/v1/chat/completions` is untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill, LoRA, speculative decoding, non-greedy on-device
  sampling, and a dataset accuracy evaluation.
- Other dots.ocr checkpoints are untested.
