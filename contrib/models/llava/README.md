# LLaVA-1.5 (llava-1.5-7b-hf)

Serve [llava-1.5-7b-hf](https://huggingface.co/llava-hf/llava-1.5-7b-hf)
(`LlavaForConditionalGeneration`, about 7.1B parameters) with vLLM on AWS
Trainium2 through the `vllm-neuron` plugin, in BF16 with tensor parallelism.
The model is a CLIP ViT-L/14 vision tower at 336 x 336 pixels (24 layers, of
which LLaVA reads the output of layer 23), a two-layer GELU projector, and a
Llama-2 text decoder (Vicuna-7B v1.5: 32 layers, hidden size 4096, 32 query
and 32 KV heads of size 128, RoPE theta 10,000, a SiLU gated MLP of size
11008, RMSNorm and a 32,064-entry vocabulary). One image becomes 576 image
tokens in the prompt. `src/README.md` describes the implementation, the
kernels it uses and the status of each feature.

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
registers the model in every vLLM process, so `vllm serve` and `LLM(...)` need
no other setup. vLLM 0.32.0 ships its own `LlavaForConditionalGeneration`.
While this folder is installed, the Neuron class replaces it for every
checkpoint with this architecture string and keeps vLLM's LLaVA multimodal
processor, so the prompt format and the image preprocessing are the same.
`pip uninstall vllm-neuron-contrib-llava` removes the registration.

The Neuron class accepts only a CLIP vision tower and a Llama text decoder,
and `pixel_values` image inputs (no `image_embeds`). Other
`LlavaForConditionalGeneration` checkpoints that vLLM's class serves, such as
`TIGER-Lab/Mantis-8B-siglip-llama3` (SigLIP tower) or
`ServiceNow-AI/Apriel-1.5-15b-Thinker` (Pixtral tower, Mistral decoder), get a
`ValueError` at load while this folder is installed. Pipeline parallelism is
not supported. Example Checkpoints lists every refused setting.

### Serve with the OpenAI-compatible server

The model length, prefill bucket, encoder config and LNC are those of the
integration test:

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

- `--host 127.0.0.1` keeps the server on the local machine (port 8000).
- TP 16 at LNC 1 uses 16 of the 128 logical NeuronCores of a `trn2.48xlarge`
  (16 physical NeuronCores, 12 GiB of HBM per rank). Each rank holds 2 of the
  32 query heads, 2 of the 32 KV heads and about 0.9 GB of BF16 weights. LNC
  1 is the default of vLLM Neuron 0.32.0.1.3.0; the key sets it explicitly
  because a Kubernetes Neuron device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `encoder_neuron_config` is required. One encoder attention block holds the
  576 tokens of one image (`encoder_attention_block_size` must be 576), and
  the 576-token bucket compiles one encoder graph for one image. The encoder
  runs at encoder TP 1 and encoder DP 16, the defaults for 16 ranks.
- `--max-model-len 2048` is below the 4096 positions of the config, so
  `VLLM_ALLOW_LONG_MAX_MODEL_LEN` is not needed. Other model lengths are
  untested.
- The prefill attention reads only the tokens of its own step, so a prompt
  must prefill in one step: the factory refuses a `--max-num-batched-tokens`
  below `--max-model-len`, `kv_segment_size_buckets` and prefix caching (on by
  default in vLLM). `num_batched_tokens_buckets: [2048]` compiles one prefill
  graph, so a shorter prompt is padded to 2048 tokens. The decode graphs use
  the default batch buckets of `--max-num-seqs 4`.
- `--no-async-scheduling` and `all_greedy`: synchronous scheduling and greedy
  on-device sampling for every request, as in the integration test.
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
[contrib/README.md](../../README.md)). The registration reaches vLLM's
engine-core and worker processes only through the default `fork` start
method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

```python
from vllm import ModelRegistry

# Your copy of contrib/models/llava/src/, under the name you gave it.
from your_package.factory import LlavaForConditionalGeneration

ModelRegistry.register_model(
    "LlavaForConditionalGeneration", LlavaForConditionalGeneration
)
```

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e_cpu.py`). The
`VLLM_NEURON_*` environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Device results pending (TP 16, LNC 1) | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only.

## Example Checkpoints

- <https://huggingface.co/llava-hf/llava-1.5-7b-hf> at revision
  `b234b804b114d9e37bb655e11cbbb5f5e971b7a9`, the revision that the tests and
  the commands above pin (FP16, three safetensors files, about 14 GB; loaded
  as BF16). The text decoder is fine-tuned from Llama 2, and the checkpoint is
  under the Llama 2 Community License.

Other `LlavaForConditionalGeneration` checkpoints, among them
`llava-hf/llava-1.5-13b-hf`, are untested. The config (`src/config.py`) and
the factory (`src/factory.py`) refuse, with a `ValueError`:

- a text decoder other than Llama, a `hidden_act` other than `silu`, an
  attention or MLP bias, or a RoPE type other than `default`;
- a vision tower other than `clip_vision_model`, a vision `hidden_act` other
  than `quick_gelu`, an `image_size` that is not a multiple of `patch_size`, a
  `vision_feature_select_strategy` other than `default`, a list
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
  speculative decoding, decode context parallelism, `attention_dp_size`,
  `embedding_dp_size`, `mlp_dp_size`, `lm_head_dp_size`, `fp8_packed_kv`,
  `gk_decode` and `enable_decode_sequence_parallel`;
- a TP size that does not divide the 32 query heads, the 32 KV heads (or a
  multiple of them) and the 32,064-entry vocabulary.

## Testing

The integration test serves the model at TP 16 and LNC 1 on one
`trn2.48xlarge` and validates its per-token logits against a HuggingFace
reference. It reads the checkpoint from `LLAVA_CHECKPOINT_PATH` (a local
snapshot of the pinned revision), or downloads the pinned revision (about
14 GB). Run it in its own pytest process:

```bash
LLAVA_CHECKPOINT_PATH=/path/to/llava-1.5-7b-hf VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/llava/test/integration/test_model.py \
    -v -s --timeout=10800 > /tmp/test_output.txt 2>&1
```

A forked process hangs in its first multi-threaded torch op once its parent
has run one (GNU OpenMP does not survive a fork), and the engine core that vLLM
forks runs such an op on a dummy image when it builds its scheduler. So the
test process runs torch on one thread with `OMP_NUM_THREADS=1`, and the HF
reference runs in a forked child with the default thread count.

The two cases, `test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]`,
run batch 1 and batch 4 (each prompt in 4 sequences) at a 2048-token model
length, on the text prompts `"The color of the sky is"` and
`"A short summary of the history of the printing press:"` (with the BOS token
`<s>`, each prefilled in one step). The engine builds, compiles and warms up
the vision encoder, but no image goes through it.

The test compares the raw logits of 16 decoded tokens per prompt three-way
(FP32 HF, BF16 HF and Neuron) with `multi_prompt_logit_validation` and the
template's BF16 tolerance map: top-K bounds 0.03 (K=5), 0.05 (K=50), 0.08
(K=1000) and 0.09 (all), each with an atol of 1e-5. The reference is
transformers' `LlavaForConditionalGeneration`. The test asserts
`result.passed`, which is true when every prompt passes the two-way check
against the tolerance map and the argmax bound, or when the aggregate
sigma-ratio is at most 1.0, or when the aggregate Bhattacharyya check passes.

The model scores 32,064 ids and the tokenizer has 32,000 base tokens (32,002
with `<image>` and `<pad>`), so `_full_vocab_generate_fn` requests the logits
of all 32,064 ids, giving every row the width of the HF reference, with
detokenization off because 62 of the ids have no token in the tokenizer.

The test registers the factory itself, so it does not need the
`pip install`. vLLM's engine-core and worker processes inherit that
registration through the default `fork` start method, so the test stops early
when `VLLM_WORKER_MULTIPROC_METHOD` names another method. Every contrib folder
has a `test_model.py`, so collect one model folder per pytest invocation, or
pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint weights. The tests download the config,
tokenizer, processor and weight-index files of the pinned revision (a few MB),
or read them from `LLAVA_CHECKPOINT_PATH`:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/llava/test/unit/ -v --timeout=3600
```

On vLLM Neuron 0.32.0.1.3.0, in the Deep Learning Container under Usage on a
host CPU: 65 passed, 0 failed, 0 skipped.

- `test_registration.py` (4): the entry point, `register()`, the factory's
  multimodal interface and processor, and the revision that the READMEs pin.
- `test_config.py` (43): the config parse, the config, factory and engine
  checks above, the weight mappings against the pinned checkpoint's index
  file, and the three key layouts of llava-hf checkpoints.
- `test_loaders.py` (8): the fused CLIP QKV loaders at TP 1, 2 and 4, the
  patch embedding, `quick_gelu`, the vision MLP and the encoder buckets.
- `test_tiny_model_cpu.py` (9): on a tiny random checkpoint (2 Llama layers,
  3 CLIP layers, the real vocabulary and image processor), the weight load,
  the vision tower and projector (encoder TP 1, TP 2 and DP 2), a text decoder
  layer in a padded prefill and its decode attention (TP 1 and TP 2), and the
  composed model at TP 2 on a text prompt and an image prompt, each three-way
  against HF.
- `test_tiny_e2e_cpu.py` (1): one image request and one text request through
  the full vLLM offline pipeline at TP 1 (`NKI_SIMULATOR=1`), with the
  expanded prompt ids against the HF processor and the raw logits against HF
  three-way.

All tests load `src/` through `test/_local_src.py`, by file location under
the module name `contrib_llava_src`, so no test needs the repository root on
`sys.path` or the folder installed. `test/llava_test_utils.py` holds the
shared helpers (pinned revision, checkpoint resolution, HF reference, test
picture, tiny checkpoint). `test/conftest.py` puts `test/` on `sys.path`,
provides the `dist_cleanup` fixture, and shuts down the plugin's `MPExecutor`
worker pool at the end of the session.

### Optional: module tests

This folder has no `test/module/` directory.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending (environment, results, logit validation, serve smoke).

### Model configuration

| Item | Value |
|---|---|
| Implementation | CLIP vision tower, projector and Llama text decoder, BF16 |
| Parallelism | TP 16 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 2 KV heads per rank); vision encoder at encoder TP 1 and encoder DP 16 |
| Context length | `--max-model-len 2048`; two short text prompts plus 16 generated tokens each |
| Prefill | One step per prompt (segmented prefill off) |
| Sampling | Greedy on-device sampling (`all_greedy`) |
| Images | One per prompt, 336 x 336 after the HF image processor, 576 image tokens |
| Registration | `pip install -e contrib/models/llava` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |

### Exceptions

- **Image inputs on Neuron are untested.** The integration test sends text
  prompts only. The image path (vision tower, projector, encoder cache, merge
  and a vLLM image request) runs only in the CPU unit tests, on a tiny random
  checkpoint. No test exercises the chat endpoint or the chat template.
- **One tested setup:** TP 16 at LNC 1 on one `trn2.48xlarge`, vLLM Neuron
  0.32.0.1.3.0. Other TP sizes (TP 1 and TP 2 run only in the CPU unit
  tests), LNC 2, more than one node, Trn3 and other vLLM Neuron versions are
  untested.
- **Short prompts, one model length.** Longer prompts, model lengths other
  than 2048 (up to the 4096 positions of the config), batch sizes other than
  1 and 4, batches that hold different prompts (the logit test puts the same
  prompt in every batch row), more than one image per prompt and more than
  one encoder bucket are untested.
- **The offline `LLM(...)` example was not run as written.** The `[4-2048]`
  case uses the same parallelism, length, batch, encoder, LNC and prefill
  bucket arguments, but a local snapshot of the pinned revision, its own
  registration, one decode bucket (`num_seqs_buckets: [4]`) and the logit
  arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- **Not tested:** pipeline parallelism, disaggregated inference, non-greedy
  on-device sampling, sampling without on-device sampling, asynchronous
  scheduling, a dataset accuracy evaluation, and other
  `LlavaForConditionalGeneration` checkpoints. Quantization, the FP8 KV cache,
  prefix caching, chunked or segmented prefill, LoRA, speculative decoding and
  the separate encoder and language-model pools are refused (see Example
  Checkpoints).
