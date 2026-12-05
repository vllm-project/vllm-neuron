# ERNIE 4.5 VL MoE (text decoder, ERNIE-4.5-VL-28B-A3B-Thinking)

Serve the text path of ERNIE 4.5 VL MoE (`baidu/ERNIE-4.5-VL-28B-A3B-Thinking`)
with vLLM on AWS Trainium through the `vllm-neuron` plugin: the MoE text
decoder and the tied LM head, in BF16. The decoder has 28 layers (layer 0
dense, layers 1 to 27 MoE with 64 text and 64 vision experts, top-6, two
shared experts) and GQA attention with 20 Q heads and 4 KV heads. The vision
encoder and the resampler are not implemented, so the model takes text in and
gives text out. `src/README.md` describes the architecture, the kernel paths
and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/ernie4_5_vl_moe
```

The install makes `src/` importable as the `ernie4_5_vl_moe_neuron` package
and adds a `vllm.general_plugins` entry point (`src/plugin.py`) that runs in
every vLLM process. It registers three things:

- `Ernie4_5_VLMoeForConditionalGeneration`, the architecture in the
  checkpoint's `config.json`. vLLM has its own multimodal class for this
  architecture (image, video and text input), and this registration replaces
  it while the package is installed. The factory does not implement vLLM's
  multimodal interface, so vLLM serves the checkpoint as a text model: a
  request with an image or a video is not accepted, and the weight loading
  skips the vision encoder and the resampler.
- The tokenizer mode `ernie4_5_vl`. The checkpoint's tokenizer class is in
  its remote file `processing_ernie4_5_vl.py`, which imports `decord` for its
  video reader, and the vLLM Neuron 0.32.0.1.3.0 DLC has no `decord`. With
  `--tokenizer-mode ernie4_5_vl`, vLLM loads the SentencePiece tokenizer of
  `src/tokenizer.py` instead, which reads the same tokenizer files and gives
  the same token ids (see `src/README.md`). The LM head has 103,424 rows and
  the tokenizer 101,310 tokens (100,295 SentencePiece pieces and the added
  tokens); an id past both decodes to an empty string, as in the `tokenizers`
  backend of transformers.
- The renderer of the tokenizer mode `ernie4_5_vl`. vLLM builds the prompt
  renderer of an engine from its tokenizer mode, so the plugin maps the mode
  to vLLM's `HfRenderer`, the renderer of the `hf` mode.

The config class of the checkpoint is remote code
(`configuration_ernie4_5_vl.py`), so the commands below pass
`--trust-remote-code`; the checkpoint's modeling and processing code is not
used.

### Serve with the OpenAI-compatible server

These are the flags of the tested serve run. `--host 127.0.0.1` keeps the
server on the loopback interface; it listens on port 8000. The engine start
compiles the Neuron graphs, so the command raises the engine-start limit
(600 s by default) and the compile limit. It also sets the LNC degree in the
environment to the value of `logical_nc_config`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600
vllm serve baidu/ERNIE-4.5-VL-28B-A3B-Thinking \
    --host 127.0.0.1 \
    --revision e7487b6ff5e726e21bb8bcf9af83b34a82fcdaae \
    --trust-remote-code \
    --tokenizer-mode ernie4_5_vl \
    --tensor-parallel-size 4 \
    --dtype bfloat16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "baidu/ERNIE-4.5-VL-28B-A3B-Thinking",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--tokenizer-mode ernie4_5_vl` selects the tokenizer of `src/tokenizer.py`
  and vLLM's `HfRenderer` (see above).
- `"logical_nc_config": 2` gives each rank 24 GiB of HBM. The model weights
  take 14.1 GiB per rank at TP 4 (`test/unit/test_weight_mapping.py`
  counts them), more than the 12 GiB per rank of the 0.32.0.1.3.0 default,
  LNC 1. LNC 1 is untested.
- `--tensor-parallel-size 4` uses 4 of the 64 logical NeuronCores of a
  `trn2.48xlarge` at LNC 2 (8 physical NeuronCores). Attention is replicated:
  each rank holds all 20 Q heads and 4 KV heads. Each rank holds 16 of the 64
  text experts, 16 of the 64 vision experts, and a quarter of the dense MLP,
  the shared experts and the vocabulary. vLLM requires the 20 Q heads to
  divide by the TP degree, and the model requires it to divide the vocabulary
  (103,424) and the expert count (64), which leaves TP 1, 2 and 4; TP 1 and 2
  do not fit the weights of one rank.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. Without segmented prefill (`kv_segment_size_buckets`)
  the factory rejects a smaller value, because a later chunk would not see the
  earlier ones.
- `"all_greedy": true` compiles the greedy on-device sampler, and the bucket
  lists compile one prefill size and the decode batch sizes 1 and 4.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the default branch, so
  to serve the weights of the pinned revision, download that revision and pass
  its local directory as the model.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="baidu/ERNIE-4.5-VL-28B-A3B-Thinking",
    revision="e7487b6ff5e726e21bb8bcf9af83b34a82fcdaae",
    trust_remote_code=True,
    tokenizer_mode="ernie4_5_vl",
    tensor_parallel_size=4,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [1, 4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
for output in llm.generate(["The capital of France is"], sampling_params):
    print(output.outputs[0].text)
```

The integration test builds `LLM(...)` with these arguments (`max_num_seqs`
and the decode bucket set to its batch size) plus its logit-capture settings;
this example was not run as written.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Device results pending (TP 4, LNC 2)  | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/baidu/ERNIE-4.5-VL-28B-A3B-Thinking/tree/e7487b6ff5e726e21bb8bcf9af83b34a82fcdaae>
  at revision `e7487b6ff5e726e21bb8bcf9af83b34a82fcdaae`, which the tests pin.
  The model card's license is Apache 2.0.

`baidu/ERNIE-4.5-VL-28B-A3B-PT` has the same `config.json` and architecture,
but it is untested here, as are the other ERNIE 4.5 VL checkpoints. The
factory and the model reject a dtype other than BF16, a quantized checkpoint
or a Neuron quantization other than BF16, `rope_3d=False`, a RoPE type other
than `default`, projection bias (`use_bias`), a TP degree that does not fit
the experts, the MLP or the vocabulary, and a chunked prefill without
segmented prefill.

## Testing

The tests read the pinned checkpoint from `ERNIE4_5_VL_CHECKPOINT_DIR` (a
local snapshot of the pinned revision) when it is set, and from the
HuggingFace Hub otherwise; the unit tests download only the configs, the
remote code, the tokenizer and the safetensors index. They load this folder's
code by file location through `test/_local_src.py`, so they need neither the
repository root on `sys.path` nor the `pip install`. Every contrib model has a
`test/integration/test_model.py`, so collect one model per pytest invocation,
or pass `--import-mode=importlib`.

The integration test builds a vLLM engine with `LLM(...)` at TP 4 and LNC 2
and validates its logits against a CPU reference, with two short prompts and
16 generated tokens each, at batch 1 and batch 4, at a 2,048-token model
length. It needs 4 logical NeuronCores of one `trn2.48xlarge` at LNC 2:

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    pytest contrib/models/ernie4_5_vl_moe/test/integration/test_model.py \
    -v -s --timeout=14400
```

The test registers the architecture, the tokenizer mode and its renderer in
its own process, so it fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or
`fork`. It asserts `result.passed` with the template's BF16 tolerance map
(K5 0.03, K50 0.05, K1000 0.08, all 0.09, atol 1e-5). The reference is
`test/ernie4_5_vl_reference.py`: the text stack of the checkpoint's remote
modeling code as a torch module that reads the safetensors shards, in FP32
and BF16. The installed transformers has no class for the `ernie4_5_moe_vl`
model type, and the remote modeling code needs the 3D position ids of its
multimodal processor. The model scores 103,424 ids and the tokenizer has
100,295 SentencePiece pieces, so the test packs the logits with its own
`_full_vocab_generate_fn` instead of the plugin's
`create_offline_vllm_generate_fn`; the comparison and the tolerance map are
the plugin's. The first run computes the reference on the host CPU; the FP32
pass holds the text weights in FP32 in host memory.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()` of the architecture, the tokenizer mode and its renderer, and
  vLLM's view of the factory (a text generation model, not a pooling or
  multimodal model).
- `test_config.py`: the config of the pinned checkpoint from each config
  form, the rejected configurations, the TP 4 layout, and the pinned revision
  in the tests and this README.
- `test_tokenizer.py`: the tokenizer of `src/` against the checkpoint's own
  tokenizer class (ids, decoded text, vocabulary and special tokens), the
  decoded text of each of the 103,424 LM head ids against the `tokenizers`
  backend of transformers, vLLM's logprobs and incremental detokenizer paths
  over all LM head ids, and vLLM's `get_tokenizer` with
  `tokenizer_mode="ernie4_5_vl"`.
- `test_weight_mapping.py`: the weight mappings of the 4 ranks of TP 4
  against the checkpoint index of the pinned revision, and the weight bytes
  of one rank.
- `test_components.py`: a tiny random checkpoint with the head geometry of
  the 28B checkpoint (3 layers, 8 text and 8 vision experts). Attention
  prefill with padding slots, the dense MLP at TP 4 and the MoE block at TP 1,
  4 and 16, with image patch tokens, against the remote-code math (FP32 and
  BF16, three-way).
- `test_tiny_vllm_cpu.py`: the same tiny checkpoint, with the checkpoint's
  remote config class, served through vLLM's `LLM(...)` at TP 4 with
  `tokenizer_mode="ernie4_5_vl"`. The raw logits of 4 greedy steps match the
  reference (FP32 and BF16, three-way), and the engine's renderer is
  `HfRenderer` and tokenizes text prompts as the tokenizer of `src/` does.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/ernie4_5_vl_moe/test/unit -v
```

On the host CPU (no Neuron device) with vLLM Neuron 0.32.0.1.3.0:
30 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_components.py` checks the
components on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC
(`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`)
on one `trn2.48xlarge` at LNC 2 and TP 4 (4 of its 64 logical NeuronCores),
with the checkpoint at the pinned revision. It runs the unit tests, the two
integration test cases and a serve smoke: the serve command under Usage, the
three prompts `The capital of France is`, `1, 2, 3, 4, 5,` and
`def fibonacci(n):` to `/v1/completions` with `temperature` 0 and
`max_tokens` 32, then one prompt of about 1,470 tokens with `max_tokens` 512.

### Model configuration

The architecture class is `Ernie4_5_VLMoeForConditionalGeneration`
(`src/factory.py` validates the config and builds `src/model.py`), a BF16
MoE text decoder. The configuration under test is TP 4 at LNC 2 on one
`trn2.48xlarge`, a 2,048-token model length with a 2,048-token batched-token
limit (one-step prefill), one prefill bucket, the decode batch buckets of the
case (1 or 4 in the test, 1 and 4 in the server), greedy on-device sampling,
the `ernie4_5_vl` tokenizer mode and prefix caching off.

### Exceptions

- **Not implemented:** image and video input (the vision encoder and the
  resampler), quantized weights, FP8 KV cache, LoRA.
- **Device:** TP 4 at LNC 2 only. LNC 1, Trn3, other vLLM Neuron and Neuron
  SDK versions are untested. The CPU unit tests also check the MoE block at
  TP 1 and 16; neither degree ran on a device.
- **Context and batches:** the logit test validates two short prompts
  (6 and 11 tokens, 16 generated tokens each) at model length 2,048, batch 1
  and 4. Logit accuracy for longer contexts, model lengths above 2,048 (up to
  the checkpoint's 131,072) and other batch sizes are untested.
- **Untested on Neuron:** prefix caching, segmented (chunked) prefill,
  non-greedy sampling, speculative decoding, image patch tokens in a text
  prompt.
- **Also untested:** `baidu/ERNIE-4.5-VL-28B-A3B-PT` and the other
  checkpoints, `/v1/chat/completions` and the chat template (including the
  thinking output of the Thinking checkpoint), and logit accuracy with async
  scheduling.
- **No dataset evaluation (accuracy-benchmark score) and no performance figures.**
