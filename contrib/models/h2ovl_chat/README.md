# H2OVL-Mississippi (h2ovl-mississippi-2b)

Serve `h2oai/h2ovl-mississippi-2b`, an image and text to text model, in BF16
with vLLM on AWS Trainium through the `vllm-neuron` plugin. The model is an
InternViT-300M vision encoder, a pixel shuffle with the `mlp1` projector, and a
Mistral text decoder (32 Q heads, 8 KV heads, head_dim 80, an untied LM head
over 32010 ids). The implementation is in `src/`, and `src/README.md`
describes the architecture, the image path and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/h2ovl_chat
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `H2OVLChatModel`, the architecture in the checkpoint's
`config.json`, in every vLLM process, so `vllm serve` and `LLM(...)` need no
other setup. `pip uninstall vllm-neuron-contrib-h2ovl-chat` removes the
registration.

vLLM has its own `H2OVLChatModel` class, which this registration replaces
while the package is installed. The factory keeps vLLM's H2OVL multimodal
processor (the tiling with multi-scale adaptive cropping and the expansion of
the `<image>` placeholder), so the front end accepts images as before. The
differences from vLLM's class:

- An image must come as pixel data. Precomputed image embeddings
  (`image_embeds`) raise an error.
- The engine needs an `encoder_neuron_config`. The vision encoder runs as its
  own compiled graph, one 448 x 448 tile in each 1024-patch attention block,
  and writes the image tokens into an on-device encoder cache. The factory
  refuses an engine in which an image can have more tiles than the largest
  encoder bucket. With the checkpoint defaults (`max_dynamic_patch` 6, a
  thumbnail tile, and `use_msac` for a prompt with one image) an image has up
  to 13 tiles, so the tested setup compiles a 16-tile encoder graph.
- BF16 only: the factory refuses a quantization setting, a quantized
  checkpoint and a KV cache dtype other than BF16. The disaggregated encoder
  roles (`mm_encoder_only`, `mm_language_model_only`), LoRA and pipeline
  parallelism are not supported.

The tested configuration is TP 16 at LNC 2 on one `trn2.48xlarge`: 16 of the
instance's 64 logical NeuronCores (32 physical), with 24 GiB of HBM per rank
for about 4.3 GB of BF16 weights (under 0.5 GB per rank). Each rank holds 2 Q
heads and 1 KV head, which two ranks share. The vision encoder runs at encoder
TP 4 and encoder DP 4 (the tiles split over 4 groups of 4 ranks). LNC 2 is
required by that layout, not by memory: each encoder DP group holds ranks 4
apart (`[0, 4, 8, 12]`, ...), which at LNC 1 spans two devices of 8 logical
cores, a shape that vLLM Neuron refuses when the workers start (the runtime
cannot build its collective). At LNC 2 the group puts one rank on each of 4
devices. vLLM Neuron 0.32.0.1.3.0 defaults to LNC 1, so the commands set the
top-level `"logical_nc_config": 2` key of `--additional-config`.

### Serve with the OpenAI-compatible server

The first start compiles the text graphs and the encoder graph, which can take
longer than the default timeouts of vLLM and the Neuron compiler. The
integration test raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve h2oai/h2ovl-mississippi-2b \
    --revision 50fe0c0661b595aaf709a8a6b92fc5c207a681e4 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [4096], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"tp_size": 4, "dp_size": 4, "num_encoder_input_buckets": [16384], "encoder_attention_block_size": 1024}}'
```

The model-specific arguments:

- `--trust-remote-code`: vLLM needs the checkpoint's remote config class
  (`model_type` `h2ovl_chat`) to read `config.json`. The model code of this
  folder does not use the remote model code.
- `encoder_neuron_config` compiles one 16-tile vision encoder graph (16384
  patches, one 1024-patch tile per attention block) at encoder TP 4 and DP 4.
- `--max-num-batched-tokens 4096` equals `--max-model-len`, so each prompt
  prefills in one step. The factory refuses an engine in which a prompt can
  prefill in more than one step while segmented prefill is off, because a
  later chunk would not attend to the earlier ones.
- `"logical_nc_config": 2` sets LNC 2 (see above). One image per prompt, the
  bucket lists (one prefill size, one decode batch size), greedy on-device
  sampling, and prefix caching and async scheduling off are the tested
  settings.
- `--revision` pins the config, the tokenizer and the processor. The vLLM
  Neuron weight loader downloads a Hub id's safetensors from the default
  branch, so to serve the pinned weights for certain, pass a local download of
  that revision as the model.
- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.

Then send a request. The checkpoint is a chat model, so write the prompt in
its `h2ogpt2` chat format, `<|prompt|>{text}<|end|><|answer|>`:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "h2oai/h2ovl-mississippi-2b",
        "prompt": "<|prompt|>The capital of France is<|end|><|answer|>",
        "max_tokens": 32,
        "temperature": 0
    }'
```

`/v1/chat/completions` builds the same prompt from the checkpoint's chat
template. The model ends an answer with `<|end|>` (id 32009), one of the two
stop ids in the checkpoint's `generation_config.json`.

A plain text prompt without the chat format gives repetitive output, from the
transformers reference on CPU as well: on the prompt ids of vLLM's tokenizer,
the FP32 reference continues `The capital of France is` with ` in in in ...`
and `def fibonacci(n):` with `))))))))))))`.

vLLM loads the tokenizer with transformers' `AutoTokenizer`, which in
transformers 5.17.0 maps `model_type` `h2ovl_chat` to the generic
`TokenizersBackend` instead of the checkpoint's `LlamaTokenizer`. That
tokenizer does not add SentencePiece's leading `▁`: a prompt that starts with
`The` gets the id of `The` (1014), where the checkpoint's `LlamaTokenizer`
gives `▁The` (415). The integration test tokenizes with the same
`AutoTokenizer`.

### Offline inference with the Python API

With the package installed, `LLM(...)` needs no registration call (set the
three timeouts above for the first, compiling run):

```python
from PIL import Image
from vllm import LLM, SamplingParams

llm = LLM(
    model="h2oai/h2ovl-mississippi-2b",
    revision="50fe0c0661b595aaf709a8a6b92fc5c207a681e4",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=16,
    max_model_len=4096,
    max_num_batched_tokens=4096,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"image": 1},
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [4096],
            "num_seqs_buckets": [4],
        },
        "encoder_neuron_config": {
            "tp_size": 4,
            "dp_size": 4,
            "num_encoder_input_buckets": [16384],
            "encoder_attention_block_size": 1024,
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=64)
# Both prompts use the checkpoint's h2ogpt2 chat format. vLLM expands the
# <image> placeholder to the image's tokens.
image = Image.open("picture.png").convert("RGB")
outputs = llm.generate(
    [
        "<|prompt|>The capital of France is<|end|><|answer|>",
        {
            "prompt": "<|prompt|><image>\nDescribe the picture.<|end|><|answer|>",
            "multi_modal_data": {"image": image},
        },
    ],
    sampling_params,
)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("H2OVLChatModel", H2OVLChatModel)` before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)). That
registration reaches vLLM's engine-core and worker processes only through the
default `fork` start method. With `VLLM_WORKER_MULTIPROC_METHOD=spawn`,
install the folder instead.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Device results pending (TP 16, LNC 2) | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only.

## Example Checkpoints

- <https://huggingface.co/h2oai/h2ovl-mississippi-2b/tree/50fe0c0661b595aaf709a8a6b92fc5c207a681e4>
  — the checkpoint that the tests pin, at revision
  `50fe0c0661b595aaf709a8a6b92fc5c207a681e4` (BF16, one safetensors file,
  about 4.3 GB, license `apache-2.0`).

Other `H2OVLChatModel` checkpoints are untested. Besides the engine checks
under Usage, the config and the factory refuse a text activation other than
SiLU, a sliding window, a RoPE type other than `default`, a text head_dim that
is odd or above 128, a vision activation other than GELU or a norm other than
LayerNorm, a vision QK normalization, a vision QKV without a bias, a tile size
other than 448 x 448 with 14 x 14 patches, a `force_image_size` other than the
vision `image_size`, a `select_layer` other than -1, a `ps_version` other than
`v2`, a `downsample_ratio` other than 1/n, and an encoder attention block other
than 1024 or a bucket that is not a multiple of 1024.

## Testing

The tests load this folder's code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model has a
`test/integration/test_model.py`, so collect one model per pytest invocation,
or pass `--import-mode=importlib`.

`test/integration/test_model.py` builds an engine with `LLM(...)` at TP 16 and
LNC 2 on one `trn2.48xlarge`, at a 4096-token model length, batch 1 and batch 4
(each prompt in 4 sequences), and validates its logits against a CPU
reference. Each of the three prompts prefills in one step and generates 16
greedy tokens:

- `"The color of the sky is"`
- `"A short summary of the history of the printing press:"`
- `"<|prompt|><image>\nDescribe the picture.<|end|><|answer|>"` (the
  checkpoint's chat format) with a 448 x 448 picture that the test draws in
  code. vLLM's processor cuts it into 5 tiles (multi-scale adaptive cropping:
  the 4 crops of a 2 x 2 grid and a thumbnail), so the prompt has 1280 image
  tokens and about 1,300 tokens in all.

The reference is the transformers `MistralForCausalLM` with the checkpoint's
`language_model.*` weights and the image tokens of a plain torch transcription
of the checkpoint's vision encoder and `mlp1` (`test/h2ovl_chat_reference.py`),
in FP32 and in BF16. The test asserts `result.passed` of
`multi_prompt_logit_validation` with top-K bounds of 0.03, 0.05, 0.08 and 0.09
and a divergence atol of 1e-5, and checks that vLLM expands the image
placeholder to the reference prompt ids.

The test reads the checkpoint from `H2OVL_CHAT_CHECKPOINT_PATH` (a local
snapshot of the pinned revision) when it is set, and downloads the pinned
revision (about 4.3 GB) otherwise. It registers the architecture in its own
process and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or
`fork`.

vLLM forks the engine core from the test process, and a forked process hangs
in its first multi-threaded torch op once its parent has run one (torch's CPU
threads use GNU OpenMP, which does not survive a fork). The engine core runs
such an op at startup, when it processes a dummy image of the largest size.
So the test process runs torch on one thread with `OMP_NUM_THREADS=1`, and the
reference runs in a forked child on all threads. Run the integration test in
its own pytest process:

```bash
H2OVL_CHAT_CHECKPOINT_PATH=/path/to/h2ovl-mississippi-2b VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/h2ovl_chat/test/integration/test_model.py \
    -v -s --timeout=10800
```

The reference runs the 2B model on the host CPU in FP32 and in BF16 before the
engine starts, and each case compiles its own graphs, hence the long timeout.
`--timeout` comes from the `pytest-timeout` plugin
(`pip install pytest-timeout`).

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device and no checkpoint
download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/h2ovl_chat/test/unit -v --timeout=3600
```

- `test_registration.py` (4 tests): the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory (a multimodal text generation model
  with vLLM's H2OVL processor), and the pinned revision in the tests and this
  README.
- `test_config.py` (29 tests): the pinned `config.json` and its transformers 5
  layout, each setting that the config classes and the factory refuse, the
  engine checks, the tile bound against vLLM's H2OVL tiling over many image
  sizes, the encoder bucket selection and the encoder runs of several images,
  and the encoder DP groups of the integration layout against the plugin's
  Trn2 group-shape check (accepted at LNC 2, refused at LNC 1).
- `test_components.py` (8 tests): the head padding with the padded RoPE
  tables, the padded Q, K, V and o_proj loaders at TP 16, the vision QKV
  loaders, the patch embedding as a matmul against the checkpoint's Conv2d,
  the pixel shuffle, the position embedding loader, and the fp32 output of
  `mlp_fp32_out` on the torch path.
- `test_tiny_model_cpu.py` (5 tests): a tiny random checkpoint (2 text and 2
  vision layers, head_dim 80 padded to 128, 1 KV head shared by 2 ranks, a
  vocabulary that does not divide by 4) on 4 CPU ranks (TP 4, encoder TP 2 x
  DP 2). The weight shards reassemble the checkpoint; `embed_multimodal`
  writes image tokens that match the vision reference, for cache blocks larger
  than an image and for one-tile blocks; three images in one call run as two
  encoder runs; and a prefill with merged image tokens and padding slots (-1),
  then 3 decode steps, match the transformers `MistralForCausalLM`. Each
  comparison is three-way (FP32 reference, BF16 reference, the model).

On vLLM Neuron 0.32.0.1.3.0 on a host CPU: 46 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision encoder, the image merge and the decoder on the CPU paths of the
kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending: environment, integration test results, logit
validation and serve smoke.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `H2OVLChatModel` (the `architectures` field of the checkpoint) |
| Implementation | InternViT-300M vision encoder, pixel shuffle, `mlp1` projector and Mistral text decoder (head_dim 80 padded to 128 for the kernels), BF16 |
| Parallelism | TP 16 at LNC 2 on one `trn2.48xlarge`; vision encoder TP 4 and encoder DP 4 |
| Context length | `--max-model-len 4096`; the longest integration test prompt (the image prompt) has about 1,300 tokens, plus 16 generated tokens; the long-prompt serve check (results pending) sends one 3,008-token text prompt with 1,024 generated tokens |
| Prefill | One step per prompt (segmented prefill off) |
| Vision encoder | Checkpoint default tiling (up to 13 tiles for one image), one 16-tile encoder graph, one tile per 1024-patch attention block |
| Buckets | One 4096-token prefill bucket, one decode batch-size bucket (the batch size in the test, 4 in the serve command), one 16384-patch encoder bucket |
| Registration | `pip install -e contrib/models/h2ovl_chat` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Serving flags | The serve command under Usage |

### Exceptions

- **One tested setup.** TP 16 at LNC 2 on one `trn2.48xlarge`, on vLLM Neuron
  0.32.0.1.3.0. Other TP degrees, other encoder TP and DP degrees, Trn3 and
  other vLLM Neuron versions are untested. LNC 1 with encoder TP 4 x DP 4 does
  not start (see Usage).
- **Context.** Logit accuracy at prompts longer than the image prompt (about
  1,300 tokens) and at contexts above 4096 tokens is untested. The checkpoint
  allows 8192 positions.
- **Images.** Only the 5-tile image of the integration test runs on device.
  Other tile counts (up to 13), more than one image in one prompt (where the
  processor turns off multi-scale adaptive cropping) and other encoder
  buckets are untested on device. Precomputed image embeddings and the
  disaggregated encoder roles are not supported.
- **Untested or not supported.** Requests through `/v1/chat/completions`,
  segmented (chunked) prefill, prefix caching, LoRA, speculative decoding,
  pipeline parallelism, non-greedy on-device sampling and asynchronous
  scheduling. Quantization and the FP8 KV cache are refused.
- **Offline example.** The `LLM(...)` example in Usage was not run as written.
  The integration test builds its engine with the same TP, LNC, lengths,
  buckets and encoder config, plus the logit-validation arguments and its own
  registration, and sends its prompts as token ids.
- **No dataset evaluation** (for example MMMU or DocVQA), and no other
  checkpoint of the architecture.
