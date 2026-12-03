# Skywork-R1V (Skywork-R1V-38B)

This folder serves Skywork-R1V with vLLM on AWS Trainium through the
`vllm-neuron` plugin: `Skywork/Skywork-R1V-38B`, an image and text reasoning
model, in BF16. The model is an InternViT-style vision encoder (45 layers,
hidden size 3200, 25 heads), a pixel shuffle with the `mlp1` projector, and a
Qwen2 text decoder (64 layers, hidden size 5120, 40 Q heads, 8 KV heads,
head_dim 128, a bias on Q, K and V, a 152064-id vocabulary with an untied LM
head). A request takes text, or text with an image, and gives text out.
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
pip install -e contrib/models/skywork_r1v
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `SkyworkR1VChatModel`, the architecture in the checkpoint's
`config.json`, and the `skywork_r1v` tokenizer mode (`src/tokenizer.py`) in
every vLLM process: the front end, the engine core and each Neuron worker.
`vllm serve` and `LLM(...)` then find the architecture and the mode with no
other setup. `pip uninstall vllm-neuron-contrib-skywork-r1v` removes the
registrations.

vLLM has its own class for `SkyworkR1VChatModel`. This registration replaces
it while the package is installed. The factory keeps vLLM's multimodal
processor of that class (the InternVL-family tiling and the expansion of the
`<image>` placeholder) and declares vLLM's multimodal interface, so the front
end accepts images as before. The differences from vLLM's class:

- An image must come as pixel data. Precomputed image embeddings
  (`image_embeds`) raise an error.
- The engine needs an `encoder_neuron_config` (below): the vision encoder runs
  as its own compiled graph, one 448 x 448 tile in each 1024-patch attention
  block, and writes the image tokens into an on-device encoder cache. The
  factory refuses an engine in which an image can have more tiles than the
  largest encoder bucket, so the tested setup sets `max_dynamic_patch` 1 (one
  tile for each image; the checkpoint default is up to 6 tiles plus a
  thumbnail tile).
- BF16 only: the factory refuses a quantization setting, a quantized
  checkpoint and a KV cache dtype other than BF16. The disaggregated encoder
  roles (`mm_encoder_only`, `mm_language_model_only`), LoRA and pipeline
  parallelism are not supported.

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 2 on one `trn2.48xlarge`. At LNC 2 the instance has 64
logical NeuronCores, and TP 8 uses 8 of them (16 physical NeuronCores). The
text decoder's 40 Q heads and 8 KV heads give each rank 5 Q heads and 1 KV
head; the vision encoder runs at encoder TP 8, where its 25 heads pad to 32 (4
head slots per rank). vLLM Neuron 0.32.0.1.3.0 defaults to LNC 1, where a rank
has 12 GiB of HBM. The BF16 weights are about 77 GB, about 9.7 GB per rank at
TP 8, which leaves little room for the KV cache and the encoder cache at
LNC 1, so this configuration sets LNC 2 (24 GiB of HBM per rank) with the
top-level `"logical_nc_config": 2` key of `--additional-config`. Setting
`NEURON_LOGICAL_NC_CONFIG=2` in the environment has the same effect.

### Serve with the OpenAI-compatible server

The first start compiles the 64-layer text graphs and the 45-layer encoder
graph, which takes longer than the default timeouts of vLLM and of the Neuron
compiler. The integration test raises them to these values unless they are
set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=10800 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve Skywork/Skywork-R1V-38B \
    --revision 363f7c8e12c537b1ef468193597f9e58f998eab9 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --tokenizer-mode skywork_r1v \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --mm-processor-kwargs '{"max_dynamic_patch": 1}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}, "encoder_neuron_config": {"tp_size": 8, "num_encoder_input_buckets": [1024], "encoder_attention_block_size": 1024}}'
```

The model-specific arguments:

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--trust-remote-code`: the checkpoint's config class (`model_type`
  `skywork_chat`) is remote code in the checkpoint. vLLM needs it to read
  `config.json`. The model code of this folder does not use the remote model
  code.
- `--tokenizer-mode skywork_r1v`: the tokenizer of the checkpoint is the
  byte-level BPE of its `tokenizer.json`, with the image tokens of
  `added_tokens.json` after its ids, but its `tokenizer_config.json` names
  `LlamaTokenizerFast`. transformers 5.17.0 of the 0.32.0.1.3.0 image loads
  that class with a Metaspace pre-tokenizer and decoder in place of the
  byte-level ones, with other ids for the added tokens and without the BOS
  token that `tokenizer_config.json` asks for. With vLLM's default tokenizer
  mode a prompt loses the spaces between its words, `<img>`, `</img>` and
  `<IMG_CONTEXT>` get the ids 151643 to 151645 (the ids of
  `<｜end▁of▁sentence｜>`, `<｜User｜>` and `<｜Assistant｜>` in
  `tokenizer.json`) in place of 151665 to 151667, and the returned text keeps
  the symbols `Ġ` (space) and `Ċ` (newline). The `skywork_r1v` mode
  (`src/tokenizer.py`, registered by the install) loads `tokenizer.json` as it
  is, appends the tokens of `added_tokens.json` after its ids and prepends
  BOS. For the prompt `The color of the sky is` it gives the ids
  `[151646, 785, 1894, 315, 279, 12884, 374]` (BOS, `The`, `Ġcolor`, `Ġof`,
  `Ġthe`, `Ġsky`, `Ġis`).
- `encoder_neuron_config` compiles the vision encoder for one 1024-patch
  attention block (one tile) at encoder TP 8. Without `"tp_size": 8` the
  encoder runs at TP 1 and every rank holds the whole vision tower (about
  11 GB).
- `--mm-processor-kwargs '{"max_dynamic_patch": 1}'` makes each image one
  448 x 448 tile (256 image tokens), the tested setting, which fits the
  1024-patch bucket. `--limit-mm-per-prompt '{"image": 1}'` is the tested
  setting: one image per prompt.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step and segmented prefill stays off. The factory refuses a
  `--max-num-batched-tokens` smaller than `--max-model-len` when segmented
  prefill is off, because a later chunk would not attend to the earlier ones.
- `"logical_nc_config": 2` sets LNC 2 (see above).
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
        "model": "Skywork/Skywork-R1V-38B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

An image request sends the image through `/v1/chat/completions`, here as a
base64 data URL of a local file:

```bash
IMAGE=$(base64 -w0 picture.png)
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Skywork/Skywork-R1V-38B",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMAGE"'"}},
            {"type": "text", "text": "Describe this picture."}
        ]}],
        "max_tokens": 512,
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
    model="Skywork/Skywork-R1V-38B",
    revision="363f7c8e12c537b1ef468193597f9e58f998eab9",
    trust_remote_code=True,
    tokenizer_mode="skywork_r1v",
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    limit_mm_per_prompt={"image": 1},
    mm_processor_kwargs={"max_dynamic_patch": 1},
    additional_config={
        "logical_nc_config": 2,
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
# vLLM expands the <image> placeholder to the image's tokens.
image = Image.open("picture.png").convert("RGB")
outputs = llm.generate(
    [
        "The capital of France is",
        {"prompt": "<image>\nThe picture shows", "multi_modal_data": {"image": image}},
    ],
    sampling_params,
)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and
register the factory and the tokenizer mode before you construct `LLM(...)`:
`ModelRegistry.register_model("SkyworkR1VChatModel", SkyworkR1VChatModel)`
(option 1 in [contrib/README.md](../../README.md), "How do I register a custom
model with vLLM?") and `register_tokenizer_mode("<package>.tokenizer")` of
`plugin.py`, with the name of your package. These registrations reach vLLM's
engine-core and worker processes only through the default `fork` start
method. With `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)      | 2.33 and earlier |
| ---------------------- | ------------------------------------ | ---------------- |
| Trn3                   | Not tested                           | Not tested       |
| Trn2                   | Working (TP 8, LNC 2)                | Not tested       |

The code in this folder is for vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken. The Trn2 cell records
the configuration of the device validation, whose results are pending (see
Validation report).

## Example Checkpoints

- <https://huggingface.co/Skywork/Skywork-R1V-38B/tree/363f7c8e12c537b1ef468193597f9e58f998eab9>
  — the checkpoint that the tests use, at revision
  `363f7c8e12c537b1ef468193597f9e58f998eab9`, which the tests pin (BF16, 16
  safetensors files, about 77 GB). The model card's license is `mit`.

Other `SkyworkR1VChatModel` checkpoints are untested. The config and the
factory refuse a text activation other than SiLU, a sliding window, a RoPE
type other than `default`, a vision activation other than GELU or a norm other
than RMSNorm, a vision QKV bias, a tile size other than 448 x 448 with 14 x 14
patches, a `select_layer` other than -1, a `ps_version` other than `v2`, a
quantization other than BF16, a quantized checkpoint, a missing
`encoder_neuron_config`, the disaggregated encoder roles, an encoder attention
block other than 1024 or a bucket that is not a multiple of 1024, an image
that can have more tiles than the largest bucket, a KV cache dtype other than
BF16, and a chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 2 on one `trn2.48xlarge` and validates its logits against a CPU
reference, at a 2048-token model length, batch 1 and batch 4 (each prompt in
4 sequences): the two text prompts `"The color of the sky is"` and
`"A short summary of the history of the printing press:"`, and an image
prompt, `"<image>\nThe picture shows"` with a 448 x 448 picture that the test
draws in code (one tile, 256 image tokens). Each prompt generates 16 greedy
tokens, and each prompt prefills in one step. The reference is the
transformers `Qwen2ForCausalLM` with the checkpoint's `language_model.*`
weights, with the image tokens of a plain torch transcription of the
checkpoint's vision encoder and `mlp1` (`test/skywork_r1v_reference.py`), in
FP32 and in BF16. The test asserts `result.passed` of
`multi_prompt_logit_validation` with the template's tolerance map (top-K
bounds 0.03, 0.05, 0.08 and 0.09 with an atol of 1e-5): every prompt passes
its two-way check against the tolerance map, or the aggregate sigma ratio is
at most 1.0, or the aggregate Bhattacharyya check passes. It also checks that
vLLM expands the image placeholder to the reference prompt ids. It reads the
checkpoint from `SKYWORK_R1V_CHECKPOINT_PATH` (a local snapshot of the pinned
revision) when it is set, and downloads the pinned revision (about 77 GB)
otherwise. It registers the architecture and the `skywork_r1v` tokenizer mode
in its own process and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is
unset or `fork`.

The reference tokenizes the prompts with `load_tokenizer` of
`src/tokenizer.py` (the byte-level `tokenizer.json`, the image tokens of
`added_tokens.json` after its ids, and BOS), and the engine runs the
`skywork_r1v` tokenizer mode of the serve command. Before the reference runs,
the test asserts that each text prompt is BOS followed by the ids that
`tokenizer.json` alone gives (7 and 12 ids) and decodes back to the prompt,
that BOS has its id of `tokenizer.json` (151646), that `<img>`, `</img>` and
`<IMG_CONTEXT>` have the ids after the ids of `tokenizer.json` in the order
of `added_tokens.json` (151665, 151666 and 151667), and that the image prompt
starts with BOS and decodes back to its text. After the engine starts, it
asserts that the engine's tokenizer gives the same ids for the text prompts
and for BOS and the image tokens.

vLLM forks the engine core from the test process, and a forked process hangs
in its first multi-threaded torch op once its parent has run one (torch's CPU
threads use GNU OpenMP, which does not survive a fork). The engine core runs
such an op at startup, when it processes a dummy image to size its encoder
budget. So the test process runs torch on one thread with `OMP_NUM_THREADS=1`,
and the reference runs in a forked child on all threads. Run the integration
test in its own pytest process:

```bash
SKYWORK_R1V_CHECKPOINT_PATH=/path/to/Skywork-R1V-38B VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/skywork_r1v/test/integration/test_model.py \
    -v -s --timeout=21600
```

The reference runs the 38B model on the host CPU in FP32 and in BF16 before
the engine starts, and each case compiles its graphs, so the timeout is long.
The `--timeout` option comes from the `pytest-timeout` plugin
(`pip install pytest-timeout`).

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device and no checkpoint
download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/skywork_r1v/test/unit -v --timeout=3600
```

- `test_registration.py` (4 tests): the entry point, the lazy and repeatable
  registration of the model by `register()`, vLLM's view of the factory (a multimodal text generation model
  with vLLM's InternVL-family processor of this architecture), and the pinned
  revision in the tests and this README.
- `test_config.py` (22 tests): the config of the pinned `config.json` and of
  its transformers 5 layout, the setup that the factory accepts, each
  configuration that it refuses, the engine checks (chunked prefill without
  segmented prefill, the KV cache dtype, the tiles of an image against the
  largest encoder bucket), the encoder runs of several images, and the
  vision head and row padding.
- `test_weight_loading.py` (4 tests): the fused Q, K and V bias loader at
  TP 8, the padded vision loaders at TP 8 with the 25 real heads, and the
  checkpoint mappings against the tensor names of the transformers
  `Qwen2ForCausalLM` and of the vision encoder.
- `test_tiny_model_cpu.py` (5 tests): a tiny random checkpoint (2 text
  layers and 2 vision layers, with 1 KV head per rank and padded vision heads)
  on 2 CPU ranks (TP 2, encoder TP 2). The shards of the production
  `load_weights` put back together give the checkpoint; `embed_multimodal`
  writes image tokens that match the vision reference, for cache blocks larger
  than an image (the layout that the model runner gives a contrib model) and
  for one-tile blocks; three images of one call run as two encoder runs; a
  prefill with the merged image tokens and padding slots (-1), then 3 decode
  steps, give the logits of the transformers
  `Qwen2ForCausalLM` with the reference image tokens. The comparisons are
  three-way (FP32 reference, BF16 reference, the model).
- `test_tokenizer.py` (7 tests): a tiny tokenizer in the file layout of the
  checkpoint's tokenizer (byte-level BPE `tokenizer.json` with the NFC
  normalizer and the split regex of the checkpoint, `added_tokens.json` and
  `special_tokens_map.json` with the image tokens, `tokenizer_config.json`
  with `LlamaTokenizerFast` and `add_bos_token`). `load_tokenizer` encodes
  like `tokenizer.json` with BOS in front and decodes back to the text; BOS
  and EOS keep their ids of `tokenizer.json` and the image tokens get the ids
  after them in the order of `added_tokens.json`; BOS follows
  `add_bos_token`; the `skywork_r1v` mode as vLLM loads it gives the same ids
  with vLLM's HF renderer; vLLM's InternVL-family processor with that
  tokenizer expands `<image>` to the ids of the reference image prompt; and
  `register()` registers the mode by module path.

On vLLM Neuron 0.32.0.1.3.0 on a host CPU: 42 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
vision encoder, the image merge and the decoder on the CPU paths of the
kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending. The device validation runs the unit tests and the
integration test with the commands under Testing, then the serve command
under Usage, on one `trn2.48xlarge` at TP 8 and LNC 2.

#### Environment

Device results pending.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending. The serve check sends the three prompts
`The capital of France is`, `1, 2, 3, 4, 5,` and `def fibonacci(n):` to
`/v1/completions` with `temperature` 0 and `max_tokens` 32, and one prompt of
1,280 to 1,472 tokens with `max_tokens` 512, to the server of the Usage
command.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `SkyworkR1VChatModel` (the `architectures` field of the checkpoint) |
| Implementation | InternViT-style vision encoder, pixel shuffle, `mlp1` projector and Qwen2 text decoder, BF16 |
| Parallelism | TP 8 at LNC 2 on one `trn2.48xlarge` (5 Q heads and 1 KV head per rank); vision encoder TP 8 (4 head slots per rank) |
| Context length | `--max-model-len 2048`; the logit test reaches 279 positions (the 263-token image prompt and 16 generated tokens); the long-prompt serve smoke runs a longer prompt with no reference check; contexts above 2048 tokens are untested |
| Prefill | One step per prompt (segmented prefill off) |
| Vision encoder | One 448 x 448 tile per image (`max_dynamic_patch` 1), one tile per 1024-patch attention block |
| Registration | `pip install -e contrib/models/skywork_r1v` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Tokenizer | `--tokenizer-mode skywork_r1v` (`src/tokenizer.py`): the byte-level `tokenizer.json` of the checkpoint, the image tokens of `added_tokens.json` after its ids, and BOS |
| Model-specific serving args | `--trust-remote-code`, `--tokenizer-mode skywork_r1v`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, `--mm-processor-kwargs '{"max_dynamic_patch": 1}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- Tokenizer modes: the tests and the serve command use
  `--tokenizer-mode skywork_r1v`. vLLM's default tokenizer mode loads the
  tokenizer of the checkpoint without its byte-level pre-tokenizer and
  decoder, with other ids for BOS and the image tokens, and without BOS (see
  Usage), and is not supported.
- Only TP 8 at LNC 2 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees, LNC 1, other encoder TP degrees and encoder data parallelism are
  untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Logit accuracy beyond the first 16 generated tokens of the three prompts
  (sequences of at most 279 tokens), and batch sizes other than 1 and 4 in the
  logit test. A longer context runs on Neuron only in the long-prompt serve
  smoke, whose 512-token completion is not checked against a reference.
- Context beyond the positions that the long-prompt smoke reaches. The test
  and the serve command use a 2,048-token model length; the checkpoint allows
  131072 positions.
- Images of more than one tile (`max_dynamic_patch` above 1, with a larger
  encoder bucket), more than one image in one prompt, and encoder buckets
  other than 1024 are untested on device. Only the logit test sends an image
  (the one test picture); the serve check sends no image request.
  Precomputed image embeddings and the disaggregated encoder roles are not
  supported.
- Segmented (chunked) prefill, prefix caching, quantization (refused), the
  FP8 KV cache (refused), LoRA, speculative decoding and pipeline parallelism
  are untested or not supported.
- Non-greedy on-device sampling and asynchronous scheduling are untested.
  Every smoke request sets `temperature` 0. The checkpoint's
  `generation_config.json` sets default sampling parameters (`temperature`
  0.6, `top_p` 0.95); a request that leaves them to the default is untested.
- `/v1/chat/completions` and the chat template of the checkpoint: the serve
  check sends `/v1/completions` requests only. The image request through
  `/v1/chat/completions` and the offline `LLM(...)` example in Usage are not
  run as written. The integration test builds its engine with the same TP,
  LNC, lengths, tokenizer mode and encoder config (and, in its batch-4 case,
  the same buckets), but from a local copy of the pinned revision, with its
  own registration and the logit-validation arguments, and sends its prompts
  as token ids.
- Dataset evaluation (for example MMMU or MathVista) was not run.
- Other checkpoints of the architecture are untested.
