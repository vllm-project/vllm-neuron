# GLM-5.3-Flash (Text)

Serve the text model of
[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)
(`Glm5NextForConditionalGeneration`) with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, in BF16 with tensor parallelism. The text model is a
hybrid MoE decoder (`glm5_next_text`): 34 Kimi delta attention (KDA) layers
with a recurrent state, 11 multi-head latent attention (MLA) layers, a
288-expert MoE block with a shared expert in 42 of the 45 layers, and
manifold-constrained hyper-connections with 4 residual streams. The vision
tower, the multi-token-prediction (MTP) layer and the sparse-attention
indexer are not implemented: the model takes text prompts only, up to 2,048
tokens of context. The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the recurrent
state and the feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/glm5_next
```

The install adds a `vllm.general_plugins` entry point that runs in every vLLM
process and registers `Glm5NextForConditionalGeneration`, so `vllm serve`
and `LLM(...)` find the model with no other setup. transformers ships the
`glm5_next` config class, so `--trust-remote-code` is not needed. vLLM 0.32
ships its own `Glm5NextForConditionalGeneration`, which also takes images and
video; while this folder is installed, the entry point replaces vLLM's class
for that architecture with this text-only one, and
`pip uninstall vllm-neuron-contrib-glm5_next` removes the replacement.

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 64 at LNC 2 on one `trn2.48xlarge` (all
64 of its logical NeuronCores at LNC 2), a 2048-token model length, up to 4
sequences.

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=21600
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=10800
export TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=10800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve zai-org/GLM-5.3-Flash \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 46a050bec13002ad29ee795c16e61cf4fa3c4a9c \
    --dtype bfloat16 \
    --tensor-parallel-size 64 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --hf-overrides '{"quantization_config": null}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the config and the tokenizer. The plugin's checkpoint
  loader downloads the safetensors files of a Hub id from its default branch;
  to pin the weights as well, pass the directory that
  `huggingface_hub.snapshot_download("zai-org/GLM-5.3-Flash", revision="46a050bec13002ad29ee795c16e61cf4fa3c4a9c")`
  returns as the model.
- `--hf-overrides '{"quantization_config": null}'` is required: the checkpoint
  declares an FP8 `quantization_config`, which vLLM Neuron 0.32.0.1.3.0 does
  not accept. The model reads the FP8 weights and their 128 x 128 block
  scales itself and dequantizes them to BF16 when it loads them.
- `--max-model-len 2048` is the `index_topk` of the sparse-attention indexer.
  The MLA layers use dense causal attention in place of the indexer, which is
  the same function while the context has at most `index_topk` tokens, so the
  factory refuses a longer model length.
- `--max-num-batched-tokens` equals the model length, so every prompt is
  prefilled in one step. The factory refuses a smaller value, segmented
  prefill and prefix caching, so `--no-enable-prefix-caching` is required.
- The model is hybrid, so vLLM Neuron serves it on Model Runner V2 with a
  recurrent state cache. The platform sets the KV block size so that an
  attention page holds one recurrent state page; do not pass `--block-size`.
- `"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2` select LNC 2,
  which gives each of the 64 ranks 24 GiB of HBM for its about 10.2 GB of
  BF16 weights. The vLLM Neuron 0.32 default is LNC 1.
- The two bucket lists compile one prefill graph (2048 tokens; shorter
  prompts are padded to it) and one decode graph (batch 4).
- `all_greedy` selects greedy on-device sampling, which the tests use.
- The first start dequantizes the weights and compiles the Neuron graphs.
  The environment variables raise vLLM's engine startup timeout, the
  per-graph compile timeout, the compile cache lock timeout and the model
  execution timeout for a cold start.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "zai-org/GLM-5.3-Flash",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
import os

os.environ["NEURON_LOGICAL_NC_CONFIG"] = "2"

from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/glm5_next), the
# plugin entry point registers the model in every vLLM process.
llm = LLM(
    model="zai-org/GLM-5.3-Flash",
    revision="46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
    dtype="bfloat16",
    tensor_parallel_size=64,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    hf_overrides={"quantization_config": None},
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("Glm5NextForConditionalGeneration", Glm5NextForConditionalGeneration)`
before you construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)).
That registration reaches vLLM's engine-core and worker processes only through
the default `fork` start method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`,
install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` (see
`test/unit/test_tiny_e2e.py`). `vllm_neuron/envs.py` lists the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Device results pending (TP 64, LNC 2) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/zai-org/GLM-5.3-Flash> at revision
  `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`, the revision the tests pin.
  The checkpoint is published under the MIT license. It stores the MLA
  projections (except `kv_b_proj`), the dense MLPs, the shared experts and
  the routed experts in FP8 E4M3 with 128 x 128 block scales, and the other
  tensors in BF16 and FP32 (about 328 GB with the vision tower and the MTP
  layer).

No other `Glm5NextForConditionalGeneration` checkpoint was run. The factory
refuses a text config other than `glm5_next_text`, RoPE in the MLA layers
(`qk_rope_head_dim` other than 0), a key-value head count other than the
query head count, router scores other than sigmoid, an activation other than
silu, attention biases, tied embeddings, a quantization other than FP8 with
128 x 128 blocks, a `neuron_config` quantization other than `bf16`, an engine
dtype other than bfloat16, a model length above `index_topk`, a prompt that
cannot prefill in one step, segmented prefill, prefix caching, speculative
decoding, expert parallelism, an FP8 KV cache and recurrent state dtypes
other than BF16 (conv) and FP32 (KDA state). The model refuses a
tensor-parallel degree that does not divide the 64 MLA heads, the 64 KDA
heads, the vocabulary, the dense MLP and shared-expert intermediate dims, or
the expert intermediate dim among the ranks of an expert group.

## Testing

### Integration test

The integration test reads the checkpoint from `GLM5_NEXT_CHECKPOINT_PATH`
(a local directory with the pinned revision), or downloads the JSON,
tokenizer and safetensors files of the pinned revision from the HuggingFace
Hub (about 330 GB). It serves the model through vLLM on Neuron at TP 64 and
LNC 2 on one `trn2.48xlarge`, batch 1 and batch 4 at a 2048-token model
length, and validates the raw logits of 16 decoded tokens for each of two
short prompts (6 and 11 tokens) against a HuggingFace reference
(`multi_prompt_logit_validation`, FP32 and BF16 HF against Neuron) with the
template's BF16 tolerance map. The reference is the transformers
`Glm5NextTextModel` with the LM head, filled from the checkpoint with the FP8
weights dequantized (`load_text_reference` in
`test/glm5_next_test_utils.py`); it runs the HF sparse-attention indexer, and
it needs about 1.25 TB of host memory for the FP32 pass and about 630 GB for
the BF16 pass, one after the other. Batch 4 runs four copies of each prompt.
Each prompt is prefilled in one step. The test asserts `result.passed`: every
prompt passes the two-way check, or the aggregate three-way score passes.
Longer prompts, up to the 2048-token model length, are untested for
accuracy.

```bash
GLM5_NEXT_CHECKPOINT_PATH=/data/glm-5.3-flash \
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=21600 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=10800 \
TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=10800 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
    pytest contrib/models/glm5_next/test/integration/test_model.py \
    -v -s --timeout=36000
```

`--timeout` comes from the `pytest-timeout` plugin; drop it if the plugin is
not installed. The test registers the factory itself (it does not need the
`pip install`). The registration reaches the engine processes through the
`fork` start method, so the test fails if `VLLM_WORKER_MULTIPROC_METHOD`
selects another one. `VLLM_NEURON_GOLDEN_CACHE_DIR` keeps the HF reference
logits between runs.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/glm5_next/test/unit -v
```

Result on the 0.32.0.1.3.0 image (host CPU): 65 passed, 0 failed, 0 skipped.

- `test_components.py` (17 tests): the chunked KDA form against the HF
  token-by-token recurrence (1, 64 and 150 tokens, and keys of one shared
  direction at 64 and 150 tokens) and against the HF chunked form from an
  initial state; the stability of the chunk inverse; the one-token KDA step;
  the short convolution for a prefill from a saved state, a decode step and a
  pad row against the HF causal conv; the mHC hyper-connection, the gated
  output norm (FP32 and BF16) and the sigmoid router against the HF modules.
- `test_loading.py` (42 tests): the entry point, the `ModelRegistry` entry,
  the replacement of vLLM's class and the hybrid flags; the config parse of
  the pinned `config.json` (as `AutoConfig`, text config, JSON file and
  dict); the config, factory and engine-setting refusals; the recurrent state
  geometry at TP 64 from the model and from the factory; the expert layout at
  TP 64; the model built on the meta device at TP 1, 8 and 64 with the shard
  shapes of each layer type and the cache declaration, and refused at TP 3,
  48 and 128; the checkpoint mappings of the 4 ranks of TP 4 against the
  tensors of a tiny FP8 checkpoint; and the weight shards of each TP 4 rank
  against an independent dequantization of that checkpoint.
- `test_model_cpu.py` (4 tests): the tiny random-weight FP8 checkpoint,
  loaded through `load_weights` and run with step metadata in the Model
  Runner V2 format: two requests (70 and 23 tokens) prefilled in one step
  each from a cold state, then three decode steps of both requests with a pad
  row (pad slot -1, null state page). In FP32 at TP 1, TP 2 and TP 4, the
  logits of every step match the HF `Glm5NextTextModel` within 1e-4 of the
  largest logit (the measured error is below 1e-5). In BF16 at TP 2 the error
  against HF FP32 stays within 5x the HF BF16 error.
- `test_tiny_e2e.py` (2 tests): the tiny checkpoint through `LLM(...)` on
  Model Runner V2 at TP 2, with one prompt (70 tokens) and with two prompts
  (70 and 23 tokens) prefilled and decoded together, 4 greedy tokens each,
  the raw logits of every vocabulary id against FP32 and BF16 HF references
  (at most 5x the BF16 error).

This folder has no module tests.

### Test layout

Every test reaches the implementation through `test/_local_src.py`, which
loads `src/` by file location under the module name `contrib_glm5_next_src`,
so no test needs the repository root on `sys.path` or the folder installed.
`test/glm5_next_test_utils.py` holds the pinned config, the HF reference
loader and the tiny checkpoint writer. `test/conftest.py` puts `test/` on
`sys.path`, registers the `integration` marker, and shuts down the plugin's
`MPExecutor` worker pool when the session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default `prepend` import mode gives
those files the same module name.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC
(`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`)
on one `trn2.48xlarge` at LNC 2 and TP 64, with the checkpoint at the pinned
revision. It runs the unit tests, the two integration test cases and a serve
smoke: the serve command under Usage, the three prompts
`The capital of France is`, `1, 2, 3, 4, 5,` and `def fibonacci(n):` to
`/v1/completions` with `temperature` 0 and `max_tokens` 32, then one prompt of
about 1,470 tokens with `max_tokens` 512.

### Model configuration

The architecture class is `Glm5NextForConditionalGeneration`
(`src/factory.py` validates the config and builds `src/model.py`). At TP 64
each rank holds 1 of the 64 KDA heads, 1 of the 64 MLA heads with a copy of
the 512-wide latent projection, 9 of the 288 routed experts with half of the
expert intermediate dim (1,024 of 2,048), 1/64 of the dense MLPs and the
shared experts, and 2,420 vocabulary rows: about 10.2 GB of BF16 weights per
rank, with 24 GiB of HBM per rank at LNC 2. The recurrent state of a KDA layer
takes one 67,840-byte page per request on each rank (a BF16 conv state and an
FP32 KDA state), and each MLA layer caches 1,024 bytes per token.

### Exceptions

- **Other parallel layouts:** TP degrees other than 64, LNC 1 and more than
  one node are untested on device; TP 1, 2 and 4 run only in the CPU unit
  tests, on a tiny random-weight checkpoint. Expert parallelism is refused.
- **Trn3 and other plugin versions:** untested.
- **Context:** logits are checked on two short prompts (6 and 11 tokens)
  with 16 generated tokens at a 2048-token model length; the serve smoke adds
  one prompt of about 1,470 tokens without a logit check. Longer prompts are
  untested for accuracy, and model lengths above 2,048 (the config allows
  1,048,576 positions) are refused.
- **Not supported:** images and video, the MTP layer and speculative
  decoding, prefix caching, segmented prefill, expert parallelism, prompt
  embeddings, quantization in `neuron_config` and the FP8 KV cache (each
  refused by the factory or the model, or not loaded), LoRA and data
  parallelism.
- **Untested on Neuron:** non-greedy sampling.
- **Also untested:** checkpoints other than `zai-org/GLM-5.3-Flash` at the
  pinned revision, and the offline `LLM(...)` example as written.
- **No dataset evaluation (accuracy-benchmark score) and no performance figures.**
