# LLaVA-1.5 (llava-1.5-7b-hf)

[llava-1.5-7b-hf](https://huggingface.co/llava-hf/llava-1.5-7b-hf)
(`LlavaForConditionalGeneration`) is a vision-language model with about 7.1B
parameters: a CLIP ViT-L/14 vision tower at 336 x 336 pixels (24 layers, of
which LLaVA reads the output of layer 23), a two-layer GELU projector, and a
Llama-2 text decoder (Vicuna-7B v1.5: 32 layers, hidden size 4096, 32 query
and 32 KV heads of size 128, RoPE theta 10,000, a SiLU gated MLP of size
11008, RMSNorm and a 32,064-entry vocabulary). One image becomes 576 image
tokens in the prompt.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. `src/README.md` describes the
implementation, the kernels it uses and the status of each feature.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install vLLM Neuron 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/llava
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
runs in every vLLM process (the front end, the engine core and each Neuron
worker), so `vllm serve` and `LLM(...)` find the model with no other setup.
vLLM 0.32.0 ships its own `LlavaForConditionalGeneration`. While this folder is
installed, the Neuron implementation replaces vLLM's class for every
checkpoint with this architecture string. It keeps vLLM's LLaVA multimodal
processor, so the prompt format and the image preprocessing are the same.
`pip uninstall vllm-neuron-contrib-llava` removes the registration.

The Neuron implementation accepts less than vLLM's class:

- only a CLIP vision tower (`clip_vision_model`, `quick_gelu`) and a Llama text
  decoder. vLLM's class also serves other `LlavaForConditionalGeneration`
  checkpoints, for example with a SigLIP tower
  (`TIGER-Lab/Mantis-8B-siglip-llama3`) or a Pixtral tower and a Mistral
  decoder (`ServiceNow-AI/Apriel-1.5-15b-Thinker`). With this folder installed,
  these checkpoints get a `ValueError` at load;
- one integer `vision_feature_layer` and the `default` feature-select
  strategy;
- `pixel_values` image inputs only (no `image_embeds`), one image per prompt
  in the tested setup;
- no LoRA, no pipeline parallelism, no quantized checkpoints.

The factory and the config raise a `ValueError` for any other of these
settings (see Example Checkpoints).

### Serve with the OpenAI-compatible server

This configuration has the model length, the prefill step, the prefill
bucket, the encoder config and the LNC of the integration test (a 2048-token
model length):

```bash
vllm serve llava-hf/llava-1.5-7b-hf \
    --revision b234b804b114d9e37bb655e11cbbb5f5e971b7a9 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --limit-mm-per-prompt '{"image": 1}' \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048]}, "encoder_neuron_config": {"num_encoder_input_buckets": [576], "encoder_attention_block_size": 576}}'
```

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--tensor-parallel-size 16` with `"logical_nc_config": 1`: each rank holds 2
  of the 32 query heads and 2 of the 32 KV heads. At LNC 1 a `trn2.48xlarge`
  has 128 logical NeuronCores, and TP 16 uses 16 of them (16 physical
  NeuronCores, 12 GiB of HBM per rank). The BF16 weights are about 0.9 GB per
  rank. LNC 1 is the default of vLLM Neuron 0.32.0.1.3.0; the key sets it
  explicitly, because a Kubernetes Neuron device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `encoder_neuron_config` builds the vision encoder. One encoder attention
  block holds the 576 tokens of one image (`encoder_attention_block_size`
  must be 576), and the bucket of 576 tokens compiles one encoder graph for one
  image. The encoder runs at encoder TP 1 and encoder DP 16 (the defaults for
  16 ranks). The factory refuses a missing encoder config.
- `--max-model-len 2048` is the model length of the integration test. It is
  below the 4096 positions of the config, so `VLLM_ALLOW_LONG_MAX_MODEL_LEN`
  is not needed. Model lengths other than 2048 are untested.
- `--max-num-batched-tokens 2048` equals the model length, so every prompt
  prefills in one step, and vLLM Neuron leaves segmented prefill off.
  `num_batched_tokens_buckets: [2048]` compiles one prefill graph, so a
  shorter prompt is padded to 2048 tokens. The decode graphs use the default
  batch buckets of `--max-num-seqs 4`. The factory refuses a
  `--max-num-batched-tokens` below `--max-model-len` and
  `kv_segment_size_buckets`, because the prefill attention of this model reads
  only the tokens of its own step.
- `--no-enable-prefix-caching`: prefix caching is on by default in vLLM. The
  factory refuses it, for the same reason.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`:
  synchronous scheduling and greedy sampling on the device, as in the
  integration test. With `all_greedy` the server samples greedily for every
  request.
- `--limit-mm-per-prompt '{"image": 1}'`: one image per prompt, the tested
  form.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "llava-hf/llava-1.5-7b-hf",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

The tokenizer adds the BOS token `<s>` to a completion prompt. A chat request
applies the chat template of the checkpoint (`USER: <image>\n... ASSISTANT:`)
and accepts an image. No test sends an image to the Neuron server (see
Exceptions):

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "llava-hf/llava-1.5-7b-hf",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_PNG>"}},
            {"type": "text", "text": "What is in this picture?"}
        ]}],
        "max_tokens": 64,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/llava), the plugin
# entry point registers LlavaForConditionalGeneration in every vLLM process.
llm = LLM(
    model="llava-hf/llava-1.5-7b-hf",
    revision="b234b804b114d9e37bb655e11cbbb5f5e971b7a9",
    tensor_parallel_size=16,
    dtype="bfloat16",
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
        },
        "encoder_neuron_config": {
            "num_encoder_input_buckets": [576],
            "encoder_attention_block_size": 576,
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

An image prompt holds one `<image>` placeholder, which vLLM expands to the 576
image tokens: `llm.generate({"prompt": "USER: <image>\nWhat is in this
picture? ASSISTANT:", "multi_modal_data": {"image": pil_image}},
sampling_params)`.

Without the install, copy `src/` into your application as a package and
register the factory before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md), "How do I register a custom model with
vLLM?"):

```python
from vllm import ModelRegistry

# Your copy of contrib/models/llava/src/, under the name you gave it.
from your_package.factory import LlavaForConditionalGeneration

ModelRegistry.register_model(
    "LlavaForConditionalGeneration", LlavaForConditionalGeneration
)
```

That registration reaches vLLM's engine-core and worker processes only through
the default `fork` start method. With `VLLM_WORKER_MULTIPROC_METHOD=spawn`,
install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e_cpu.py`). The
`VLLM_NEURON_*` environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Device results pending (TP 16, LNC 1) | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/llava-hf/llava-1.5-7b-hf> at revision
  `b234b804b114d9e37bb655e11cbbb5f5e971b7a9`, the revision that the tests and
  the commands above pin (FP16, three safetensors files, about 14 GB). The
  model loads the FP16 weights as BF16. The text decoder is fine-tuned from
  Llama 2, and the checkpoint is under the Llama 2 Community License: read the
  license of the checkpoint before you use it.

Other `LlavaForConditionalGeneration` checkpoints are untested, among them
`llava-hf/llava-1.5-13b-hf` and the checkpoints with a SigLIP or Pixtral
vision tower named under Usage (refused). Check them against the list below.

The config (`src/config.py`) and the factory (`src/factory.py`) refuse, with a
`ValueError`:

- a text decoder other than Llama (`text_config.model_type` other than
  `llama`), a `hidden_act` other than `silu`, an attention or MLP bias, or a
  RoPE type other than `default`;
- a vision tower other than CLIP (`vision_config.model_type` other than
  `clip_vision_model`), a vision `hidden_act` other than `quick_gelu`, or an
  `image_size` that is not a multiple of `patch_size`;
- a `vision_feature_select_strategy` other than `default`, a list
  `vision_feature_layer`, or a layer index outside the tower;
- a `projector_hidden_act` other than `gelu`, or a projector without bias;
- a quantized checkpoint (`quantization_config`) or a `quantization` other
  than none or `bf16`;
- a missing `encoder_neuron_config`, an `encoder_attention_block_size` other
  than 576, `encoder_graph_shapes`, an encoder bucket below 576 tokens, and the
  separate encoder or language-model pools (`mm_encoder_only`,
  `mm_language_model_only`);
- a `--max-num-batched-tokens` below `--max-model-len`,
  `kv_segment_size_buckets`, prefix caching, an FP8 KV cache, LoRA,
  speculative decoding, decode context parallelism, and the component
  data-parallel options (`attention_dp_size`, `embedding_dp_size`,
  `mlp_dp_size`, `lm_head_dp_size`), `fp8_packed_kv`, `gk_decode` and
  `enable_decode_sequence_parallel`.

The model refuses a TP size that does not divide the 32 query heads, the 32
KV heads (or a multiple of them) and the 32,064-entry vocabulary.

## Testing

The integration test serves the model through vLLM on Neuron at TP 16 and LNC
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from `LLAVA_CHECKPOINT_PATH` (a
local snapshot of the pinned revision). Without it, it downloads the pinned
revision from the HuggingFace hub (about 14 GB).

vLLM forks the engine core from the test process, and a forked process hangs
in its first multi-threaded torch op once its parent has run one (torch's CPU
threads use GNU OpenMP, which does not survive a fork). The engine core runs
such an op when it builds its scheduler: it processes a dummy image of the
largest size to size its encoder budget. So the test process runs torch on one
thread with `OMP_NUM_THREADS=1`, and the HF reference runs in a forked child
with the default thread count. Run the integration test in its own pytest
process:

```bash
LLAVA_CHECKPOINT_PATH=/path/to/llava-1.5-7b-hf VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/llava/test/integration/test_model.py \
    -v -s --timeout=10800 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]`: batch 1 and batch 4 (each prompt in 4
sequences) at a 2048-token model length. It has two short text prompts,
defined in the test file: `"The color of the sky is"` and
`"A short summary of the history of the printing press:"`. The tokenizer adds
the BOS token `<s>`. Each prompt prefills in one step
(`max_num_batched_tokens` 2048, segmented prefill off). The engine has the
encoder config of the serve command, so it builds, compiles and warms up the
vision encoder, but no image goes through it in this test.

The test validates the raw logits of 16 decoded tokens per prompt against the
HuggingFace reference (`multi_prompt_logit_validation`, three-way: FP32 HF,
BF16 HF and Neuron) with the template's BF16 tolerance map: top-K bounds 0.03
(K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09 (all), each with an atol of 1e-5.
The HF reference is transformers' `LlavaForConditionalGeneration` on the text
prompts. It asserts only `result.passed`, which is true when every prompt
passes the two-way check against the tolerance map and the argmax bound, or
when the aggregate sigma-ratio is at most 1.0, or when the aggregate
Bhattacharyya check passes.

The model scores 32,064 ids, and the tokenizer has 32,000 base tokens (32,002
with `<image>` and `<pad>`). The test therefore requests the logits of all
32,064 ids (`_full_vocab_generate_fn`), so that every row has the width of the
HF reference, and it turns detokenization off, because 62 of the ids have no
token in the tokenizer.

The test does not need the `pip install`: it registers the factory itself,
from the test process, before it builds the engine. vLLM's engine-core and
worker processes inherit that registration through the default `fork` start
method, so the test stops early when `VLLM_WORKER_MULTIPROC_METHOD` names
another method.

Every contrib folder has a `test_model.py`, so collect one model folder per
pytest invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint weights. The tests download the config,
tokenizer, processor and weight-index files of the pinned revision (a few MB),
or read them from `LLAVA_CHECKPOINT_PATH`:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/llava/test/unit/ -v --timeout=3600
```

On vLLM Neuron 0.32.0.1.3.0, in the Deep Learning Container under Usage on a
host CPU: 65 passed, 0 failed, 0 skipped (4 in `test_registration.py`, 43 in
`test_config.py`, 8 in `test_loaders.py`, 9 in `test_tiny_model_cpu.py` and 1
in `test_tiny_e2e_cpu.py`).

- `test_registration.py`: the `pyproject.toml` entry point, the lazy and
  repeatable `register()`, the factory as a multimodal text generation model
  with vLLM's LLaVA processor, and the revision that the READMEs pin.
- `test_config.py`: the config of the pinned `config.json` and of the HF
  `LlavaConfig` object of transformers 5, the config and factory checks of the
  list above, the engine checks, the weight mappings against the tensor names
  of the pinned checkpoint (from its index file), and the three key layouts of
  llava-hf checkpoints.
- `test_loaders.py`: the fused CLIP QKV loaders at TP 1, 2 and 4, the patch
  embedding against `Conv2d`, the `quick_gelu` activation and the vision MLP
  against the HF CLIP MLP, and the encoder bucket selection.
- `test_tiny_model_cpu.py`: on a tiny random checkpoint (2 Llama layers with 4
  Q and 4 KV heads, 3 CLIP layers, the real vocabulary and image processor),
  through `MPExecutor` workers: the weight load at TP 1 and TP 2 in two key
  layouts, the vision tower and projector against HF at encoder TP 1, TP 2 and
  DP 2, a text decoder layer against HF for a padded prefill (with -1 slots)
  at TP 1 and TP 2, and the composed model at TP 2 for a text prompt and an
  image prompt (prefill and 4 decode steps), each compared three-way (FP32
  HF, BF16 HF and the model) with `assert_close_three_way`. The HF reference
  uses eager attention, which rounds the attention weights to BF16 as the CPU
  paths of the plugin's attention functions do. The layer test also runs 16
  decode steps of the attention block on the cache of the prefill, and checks
  three-way that they are as accurate against FP32 HF as a prefill of the same
  tokens. That check uses the prefill path of the model, not HF BF16, as the
  same-dtype reference, because on CPU the torch paths of `NF.qkv_proj` and
  `NF.mlp` compute their fused RMSNorm in BF16 without an FP32 upcast; the
  composed-model check covers the decode MLP through the logits.
- `test_tiny_e2e_cpu.py`: the full vLLM offline pipeline on CPU with the tiny
  checkpoint at TP 1 (`NKI_SIMULATOR=1`): one image request and one text
  request in one batch, 4 greedy tokens each, the expanded prompt ids against
  the HF processor, and the raw logits against HF three-way.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name `contrib_llava_src`,
so no test needs the repository root on `sys.path` or the folder installed.
`test/llava_test_utils.py` holds the shared helpers (the pinned revision,
checkpoint resolution, the HF reference, the test picture and the tiny
checkpoint). `test/conftest.py` puts the `test/` directory on `sys.path`,
provides the `dist_cleanup` fixture, and shuts down the plugin's `MPExecutor`
worker pool when the session ends.

### Optional: module tests

This folder has no `test/module/` directory.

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
| Architecture class | `LlavaForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | CLIP vision tower, projector and Llama text decoder, BF16 |
| Parallelism | TP 16 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 2 KV heads per rank); vision encoder at encoder TP 1 and encoder DP 16 |
| Context length | `--max-model-len 2048`; the integration test prompts are short text prompts, plus 16 generated tokens; longer contexts are untested |
| Prefill | One step per prompt (segmented prefill off) |
| Sampling | Greedy on-device sampling (`all_greedy`) |
| Images | One per prompt, 336 x 336 after the HF image processor, 576 image tokens |
| Registration | `pip install -e contrib/models/llava` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--limit-mm-per-prompt '{"image": 1}'`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets` and `encoder_neuron_config` in `--additional-config` |

### Exceptions

- Image inputs on Neuron are untested. The integration test sends text
  prompts only; the engine compiles and warms up the vision encoder but runs
  no image through it. The image path (vision tower, projector, encoder cache,
  merge and a vLLM image request) runs only in the CPU unit tests, on a tiny
  random checkpoint.
- Only TP 16 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  sizes (TP 1 and TP 2 run only in the CPU unit tests), LNC 2 and more than
  one node are untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Accuracy of prompts longer than the two short prompts of the integration
  test (each with 16 generated tokens) is untested. Model lengths other than
  2048, up to the 4096 positions of the config, are untested.
- Batch sizes other than 1 and 4 in the logit test, and batches that hold
  different prompts, are untested: the logit test puts the same prompt in
  every batch row.
- More than one image per prompt, and more than one encoder bucket, are
  untested.
- The offline `LLM(...)` example under Usage was not run as written. The
  `[4-2048]` case of the integration test builds `LLM(...)` with the same
  parallelism, length, batch, encoder and LNC arguments and the same prefill
  bucket, but from a local snapshot of the pinned revision, with its own
  registration, one decode bucket (`num_seqs_buckets: [4]`) and the logit
  arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- The chat endpoint and the chat template are not exercised by any test.
- Not tested: quantization (a quantized checkpoint is refused), the FP8 KV
  cache, prefix caching, chunked or segmented prefill, LoRA, speculative
  decoding, pipeline parallelism, disaggregated inference, the separate
  encoder and language-model pools, non-greedy on-device sampling, sampling
  without on-device sampling, asynchronous scheduling, and a dataset accuracy
  evaluation.
- Other `LlavaForConditionalGeneration` checkpoints are untested.
