# Qwen3.5 MoE (Text, Qwen3.5-35B-A3B)

Serve the text model of
[Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)
(`Qwen3_5MoeForConditionalGeneration`) with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, in BF16 with tensor and expert parallelism. The text
model is a hybrid MoE decoder (`qwen3_5_moe_text`): 30 gated-delta-net (GDN)
linear-attention layers with a recurrent state, 10 gated full-attention
layers, and a 256-expert MoE block with a shared expert in each layer. The
vision tower and the multi-token-prediction (MTP) head are not implemented:
the model takes text prompts only. The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the kernels and
the feature status.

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
pip install -e contrib/models/qwen3_5_moe
```

The install adds a `vllm.general_plugins` entry point that runs in every vLLM
process and registers `Qwen3_5MoeForConditionalGeneration`, so `vllm serve`
and `LLM(...)` find the model with no other setup. transformers ships the
`qwen3_5_moe` config class, so `--trust-remote-code` is not needed. vLLM 0.32
ships its own `Qwen3_5MoeForConditionalGeneration`, which also takes images
and video; while this folder is installed, the entry point replaces vLLM's
class for that architecture with this text-only one, and
`pip uninstall vllm-neuron-contrib-qwen3_5_moe` removes the replacement.

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 16 with expert parallelism (EP 16) at
LNC 1 on one `trn2.48xlarge` (16 of its 128 logical NeuronCores), a
2048-token model length, up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=18000 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
vllm serve Qwen/Qwen3.5-35B-A3B \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 2508b2437e382c605eb0fc52b83f5545960f6b4a \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --enable-expert-parallel \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the config and the tokenizer. The plugin's checkpoint
  loader downloads the safetensors files of a Hub id from its default branch;
  to pin the weights as well, pass the directory that
  `huggingface_hub.snapshot_download("Qwen/Qwen3.5-35B-A3B", revision="2508b2437e382c605eb0fc52b83f5545960f6b4a")`
  returns as the model.
- `--enable-expert-parallel` splits the 256 experts over the 16 ranks (16
  experts with the full intermediate dim on each rank), which the MoE kernels
  need. Without it each rank keeps all experts with a 32-wide intermediate
  shard, and the routed experts run a dense torch path.
- The model is hybrid, so vLLM Neuron serves it on Model Runner V2 with a
  recurrent state cache. The platform sets the KV block size so that an
  attention page holds one recurrent state page; do not pass `--block-size`.
- `--no-enable-prefix-caching` is required: the factory refuses prefix
  caching, because the GDN layers do not save intermediate state
  checkpoints.
- `--max-num-batched-tokens` equals the model length, so every prompt is
  prefilled in one step. Without segmented prefill
  (`kv_segment_size_buckets`), the factory refuses a smaller value.
- `"logical_nc_config": 1` sets LNC 1 explicitly, because a Kubernetes Neuron
  device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.
- The two bucket lists compile one prefill graph (2048 tokens; shorter
  prompts are padded to it) and one decode graph (batch 4).
- `all_greedy` selects greedy on-device sampling, which the tests use.
- The first start compiles the Neuron graphs. The two environment variables
  raise vLLM's engine startup timeout (600 s by default) and the per-graph
  compile timeout for a cold compile.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen3.5-35B-A3B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/qwen3_5_moe), the
# plugin entry point registers the model in every vLLM process.
llm = LLM(
    model="Qwen/Qwen3.5-35B-A3B",
    revision="2508b2437e382c605eb0fc52b83f5545960f6b4a",
    dtype="bfloat16",
    tensor_parallel_size=16,
    enable_expert_parallel=True,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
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
`ModelRegistry.register_model("Qwen3_5MoeForConditionalGeneration", Qwen3_5MoeForConditionalGeneration)`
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
| Trn2 | Device results pending (TP 16 with EP 16, LNC 1) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/Qwen/Qwen3.5-35B-A3B> at revision
  `2508b2437e382c605eb0fc52b83f5545960f6b4a`, the revision the tests pin.
  The checkpoint is published under Apache 2.0.

No other `Qwen3_5MoeForConditionalGeneration` checkpoint was run.
`Qwen/Qwen3.6-35B-A3B` has the same architecture and the same text-model
geometry, and is untested. The factory refuses a text config other than
`qwen3_5_moe_text` (for example the dense `qwen3_5_text`), a dtype other than
bfloat16, a `quantization_config`, a `neuron_config` quantization other than
`bf16`, tied embeddings, attention biases, a RoPE type other than `default`,
a head_dim of 128 or less, a recurrent state dtype other than float32, a
layer type other than `linear_attention` and `full_attention`, speculative
decoding, prefix caching and an FP8 KV cache. The model refuses a
tensor-parallel degree that does not divide the 16 attention heads, the 16
GDN key heads, the 32 GDN value heads, the expert and shared-expert
intermediate dims (512) and the vocabulary, or that is neither a divisor nor
a multiple of the 2 KV heads.

## Testing

### Integration test

The integration test reads the checkpoint from `QWEN3_5_MOE_CHECKPOINT` (a
local directory with the pinned revision), or downloads the JSON, tokenizer
and safetensors files of the pinned revision from the HuggingFace Hub (about
72 GB). It serves the model through vLLM on Neuron at TP 16 with EP 16 and
LNC 1 on one `trn2.48xlarge`, batch 1 and batch 4 at a 2048-token model
length, and validates the raw logits of 16 decoded tokens for each of two
short prompts (6 and 11 tokens) against a HuggingFace reference
(`multi_prompt_logit_validation`, FP32 and BF16 HF against Neuron) with the
template's BF16 tolerance map. The reference is the text model of the
checkpoint loaded as the `Qwen3_5MoeForCausalLM` of transformers
(`load_text_stack_reference` in `test/qwen3_5_moe_test_utils.py`); it needs
about 140 GB of host memory for the FP32 pass. Batch 4 runs four copies of
each prompt. Each prompt is prefilled in one step. The test asserts
`result.passed`: every prompt passes the two-way check, or the aggregate
three-way score passes. It also asserts, for every prompt, that the largest
L-inf and L2 errors of the Neuron logits against FP32 are below 1.5x those
of the CPU BF16 reference (`pp_max_linf_1.5x`, `pp_max_l2_1.5x`). Longer
prompts, up to the 2048-token model length, are untested for accuracy.

```bash
QWEN3_5_MOE_CHECKPOINT=/data/qwen3.5-35b-a3b \
VLLM_ENGINE_READY_TIMEOUT_S=18000 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
    pytest contrib/models/qwen3_5_moe/test/integration/test_model.py \
    -v -s --timeout=10800
```

`--timeout` comes from the `pytest-timeout` plugin; drop it if the plugin is
not installed. The test registers the factory itself (it does not need the
`pip install`). The registration reaches the engine processes through the
`fork` start method, so the test fails if `VLLM_WORKER_MULTIPROC_METHOD`
selects another one.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen3_5_moe/test/unit -v
```

Result on the 0.32.0.1.3.0 image (host CPU): 48 passed, 0 failed, 0 skipped.

- `test_loading.py` (34 tests): the entry point, the `ModelRegistry`
  entry, the replacement of vLLM's class and the hybrid flags; the config
  parse of the pinned `config.json`; the config, factory and engine-setting
  refusals; the recurrent state geometry at TP 16 from the model and from
  the factory; the model built on the meta device at TP 1, 2, 4, 8 and 16
  with the shard shapes of each layer type and the KV cache declaration, and
  refused at TP 3 and 32; the checkpoint mappings against the tensor names of
  the HF text model.
- `test_model_cpu.py` (12 tests): a tiny random-weight checkpoint
  in the layout of the real one, loaded through `load_weights` and run with
  step metadata in the Model Runner V2 format: a prefill in one step or in
  two chunks (the second chunk reads the state and the KV cache of the
  first), then four decode steps with a pad row (pad slot -1, null state
  page). In FP32 at TP 1, TP 2 and TP 2 with EP 2, the logits of every step
  match HF `Qwen3_5MoeForCausalLM` within 1e-4 of the largest logit. At TP 2
  with EP 2 on a checkpoint whose expert intermediate dim selects the MoE
  kernel paths (`moe_cte` in prefill, `moe_block_tkg` in decode), batch 1 and
  4 (the requests prefilled in one step, then decoded together) match HF in
  FP32 within the same bound. In BF16 at TP 2, the NKI kernels in the
  simulator (`NKI_SIMULATOR=1`) and the torch paths stay within 5x the HF
  BF16 error against HF FP32.
- `test_tiny_e2e.py` (2 tests): a tiny checkpoint through `LLM(...)`
  on Model Runner V2 at TP 2, without and with expert parallelism: two
  prompts (37 and 42 tokens) prefilled and decoded together, 4 greedy tokens
  each, the raw logits of every vocabulary id against FP32 and BF16 HF
  references (at most 5x the BF16 error). Its checkpoint routes each token to
  all 8 experts, so BF16 rounding cannot flip a top-k choice;
  `test_model_cpu.py` checks the top-2 routing in FP32.

This folder has no module tests.

### Test layout

Every test reaches the implementation through `test/_local_src.py`, which
loads `src/` by file location under the module name `contrib_qwen3_5_moe_src`,
so no test needs the repository root on `sys.path` or the folder installed.
`test/qwen3_5_moe_test_utils.py` holds the pinned config, the HF reference
loader and the tiny checkpoint. `test/conftest.py` puts `test/` on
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
on one `trn2.48xlarge` at LNC 1 and TP 16 with EP 16, with the checkpoint at
the pinned revision. It runs the unit tests, the two integration test cases
and a serve smoke: the serve command under Usage, the three prompts
`The capital of France is`, `1, 2, 3, 4, 5,` and `def fibonacci(n):` to
`/v1/completions` with `temperature` 0 and `max_tokens` 32, then one prompt of
about 1,470 tokens with `max_tokens` 512.

### Model configuration

The architecture class is `Qwen3_5MoeForConditionalGeneration`
(`src/factory.py` validates the config and builds `src/model.py`). At TP 16
each rank holds 1 query head of the attention layers (each of the 2 KV heads
is on 8 ranks), 1 GDN key head and 2 GDN value heads, 16 of the 256 experts
(EP 16), 32 of the 512 shared-expert channels and 15,520 vocabulary rows,
about 4.4 GB of BF16 weights per rank, with 12 GiB of HBM per rank at LNC 1.
The recurrent state of a GDN layer takes one 134,144-byte page per request on
each rank (a BF16 conv state and an fp32 delta-rule state).

### Exceptions

- **Other parallel layouts:** TP degrees other than 16, TP 16 without EP,
  LNC 2 and more than one node are untested on device; TP 1 and 2 run only in
  the CPU unit tests, on a tiny random-weight checkpoint.
- **Trn3 and other plugin versions:** untested.
- **Context:** logits are checked on two short prompts (6 and 11 tokens)
  with 16 generated tokens at a 2048-token model length. Longer prompts and
  model lengths (the config allows 262,144 positions) are untested.
- **Not supported:** images and video, the MTP head and speculative decoding,
  quantization and the FP8 KV cache, prefix caching (each refused by the
  factory, or not loaded), LoRA and data parallelism.
- **Untested on Neuron:** chunked prefill with segmented prefill, prompt
  embeddings, non-greedy sampling. The state hand-off between two prefill
  chunks runs only in the CPU unit tests.
- **Also untested:** checkpoints other than `Qwen/Qwen3.5-35B-A3B` at the
  pinned revision, and the offline `LLM(...)` example as written.
- **No dataset evaluation (accuracy-benchmark score) and no performance figures.**
