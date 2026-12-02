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
server were not tested.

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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Device results pending (TP 16, LNC 1) | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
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
`"A short summary of the history of the printing press:"`, and an image
prompt, the instruction
`"In: What action should the robot take to pick up the red block and put it in the bowl?\nOut:"`
with a 224 x 224 picture that the test draws in code (256 image tokens). Each
prompt generates 16 greedy tokens, and each prompt prefills in one step. The
reference is the transformers `LlamaForCausalLM` with the checkpoint's
`language_model.*` weights, with the image tokens of a plain torch
transcription of the two timm towers and the projector
(`test/openvla_reference.py`), in FP32 and in BF16. The test asserts
`result.passed` of `multi_prompt_logit_validation` with the template's
tolerance map (top-K bounds 0.03, 0.05, 0.08 and 0.09 with an atol of 1e-5),
and it checks that vLLM inserts the image tokens at the positions of the
reference prompt. It reads the checkpoint from `OPENVLA_CHECKPOINT_PATH` (a
local snapshot of the pinned revision) when it is set, and downloads the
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
| Architecture class | `OpenVLAForActionPrediction` (the `architectures` field of the checkpoint) |
| Implementation | DINOv2 + SigLIP vision backbone, MLP projector and Llama-2 text model, BF16 |
| Parallelism | TP 16 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 2 KV heads per rank); vision backbone at encoder TP 16 (1 head of each tower per rank) |
| Context length | `--max-model-len 2048`; the integration test prompts have fewer than 300 tokens, plus 16 generated tokens; the long-prompt serve check (results pending) sends one text prompt of up to 1,472 tokens with 512 generated tokens; logit accuracy above 300 tokens is untested |
| Prefill | One step per prompt (no chunked or segmented prefill, no prefix caching) |
| Vision backbone | One 224 x 224 image per prompt, one image per 256-token attention block |
| Registration | `pip install -e contrib/models/openvla` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets`, `num_seqs_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- Only TP 16 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees, LNC 2 and other encoder TP degrees are untested; encoder data
  parallelism is refused.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Logit accuracy at prompts longer than 300 tokens is untested. Contexts above
  2048 tokens are beyond the model's `max_position_embeddings`.
- More than one image in a prompt is not supported by vLLM's OpenVLA
  processor. Encoder buckets other than 256 (several images in one encoder
  run) are untested on device. Image requests through the OpenAI-compatible
  server are untested. Precomputed image embeddings and the disaggregated
  encoder roles are not supported.
- Chunked or segmented prefill, prefix caching, quantization, the FP8 KV
  cache, speculative decoding, decode context parallelism and the Neuron
  component data parallelism are refused. LoRA and pipeline parallelism are
  not implemented.
- Non-greedy on-device sampling and asynchronous scheduling are untested.
- The conversion of action tokens to robot actions is not part of this
  folder, and no robot evaluation was run.
- The offline `LLM(...)` example in Usage was not run as written. The
  integration test builds its engine with the same TP, LNC, lengths, buckets
  and encoder config, plus the logit-validation arguments and its own
  registration, and sends its prompts as token ids.
- Dataset evaluation was not run.
- Other checkpoints of the architecture are untested.
