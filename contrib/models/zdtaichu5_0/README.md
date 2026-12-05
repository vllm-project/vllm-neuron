# ZDTaichu5.0 (Text)

Serve the text decoder of
[ZDTaichu5.0-9B](https://huggingface.co/TaichuAI/ZDTaichu5.0-9B)
(`ZDTaichu5_0_ForConditionalGeneration`) with vLLM on AWS Trainium2 through
the `vllm-neuron` plugin, in BF16 with tensor parallelism. The text decoder is
a Qwen3.5 hybrid of 32 layers: every fourth layer is gated full attention, and
the other 24 are gated delta net (GDN) linear attention with a recurrent state
for each request. The checkpoint also has a vision encoder; this
implementation serves text only. The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the caches, the
kernels and the feature status.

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
pip install -e contrib/models/zdtaichu5_0
```

The install adds a `vllm.general_plugins` entry point that registers
`ZDTaichu5_0_ForConditionalGeneration` in every vLLM process, so `vllm serve`
and `LLM(...)` find it with no other setup. vLLM 0.32 has no class for this
architecture.

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 8 at LNC 1 on one `trn2.48xlarge` (8 of
its 128 logical NeuronCores), a 2048-token model length, 512-token KV blocks,
up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
vllm serve TaichuAI/ZDTaichu5.0-9B \
    --host 127.0.0.1 \
    --port 8000 \
    --revision bc125a9819a421755f4dcebe498eb81c139b65a3 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --block-size 512 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the config and the tokenizer. The plugin's checkpoint
  loader downloads the safetensors files of a Hub id from its default branch;
  to pin the weights as well, pass the directory that
  `huggingface_hub.snapshot_download("TaichuAI/ZDTaichu5.0-9B", revision="bc125a9819a421755f4dcebe498eb81c139b65a3")`
  returns as the model.
- `--trust-remote-code` is required: the checkpoint config class
  (`configuration.py` of the checkpoint) is not part of transformers.
- `--dtype bfloat16` is the dtype of the checkpoint; the factory refuses
  another serving dtype.
- `"logical_nc_config": 1` sets LNC 1 explicitly, because a Kubernetes Neuron
  device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`. At TP 8 a rank holds
  about 2.3 GB of BF16 weights, well inside the 12 GiB of HBM of a logical
  NeuronCore at LNC 1.
- `--no-enable-prefix-caching` is required, and `--max-num-batched-tokens`
  must be at least `--max-model-len`, so that every prompt is prefilled in
  one step: the factory refuses prefix caching and a smaller batched-token
  limit.
- `--block-size 512` is required. The decode attention kernel needs a
  power-of-two KV block size, and the model refuses another one at startup.
  The attention page of a block must also hold one GDN state page (268,288
  bytes at TP 8, 262 tokens of K/V). 512 is the smallest power of two that
  does; without `--block-size`, vLLM picks a 288-token block.
- The two bucket lists compile one prefill graph (2048 tokens; shorter
  prompts are padded to it) and one decode graph (batch 4).
- `all_greedy` selects greedy on-device sampling, which the tests use.
- The first start compiles the Neuron graphs. The two environment variables
  raise vLLM's engine startup timeout and the per-graph compile timeout (600 s
  each by default) for a cold compile.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "TaichuAI/ZDTaichu5.0-9B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/zdtaichu5_0), the
# plugin entry point registers ZDTaichu5_0_ForConditionalGeneration in every
# vLLM process.
llm = LLM(
    model="TaichuAI/ZDTaichu5.0-9B",
    revision="bc125a9819a421755f4dcebe498eb81c139b65a3",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    block_size=512,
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
`ModelRegistry.register_model("ZDTaichu5_0_ForConditionalGeneration", ZDTaichu5_0_ForConditionalGeneration)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). That registration reaches vLLM's
engine-core and worker processes only through the default `fork` start
method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` (see
`test/unit/test_tiny_e2e.py`). `vllm_neuron/envs.py` lists the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Device results pending (TP 8, LNC 1) | Not tested |

The code in this folder has run on 0.32.0.1.3.0 only, in the Neuron Deep
Learning Container named under Usage: vLLM 0.32.0, transformers 5.17.0, torch
2.13.0, Python 3.14. Everything outside the tested cell is untested, not
known-broken.

## Example Checkpoints

- <https://huggingface.co/TaichuAI/ZDTaichu5.0-9B> at revision
  `bc125a9819a421755f4dcebe498eb81c139b65a3`, the revision the tests pin. The
  model weights are under the NVIDIA Open Model License Agreement (see the
  `LICENSE` and `NOTICE` files of the checkpoint).

No other checkpoint of this architecture was run. The factory refuses a
`quantization_config`, a `neuron_config` quantization other than `bf16`, a
text decoder dtype other than BF16, tied embeddings, an attention bias, a RoPE
type other than `default`, an activation other than SiLU, a serving dtype
other than BF16, a KV cache dtype or a GDN state cache dtype other than the
default, prefix caching, segmented prefill, a batched-token limit below the
model length and speculative decoding. The model refuses a KV block size
that is not a power of two, and a tensor-parallel degree that does not divide
the 16 Q heads, the 16 GDN key heads, the 32 GDN value heads, the MLP size and
the vocabulary, or that is not a divisor or a multiple of the 4 KV heads.

## Testing

### Integration test

The integration test reads the checkpoint from `ZDTAICHU5_0_CHECKPOINT` (a
local directory with the pinned revision), or downloads the JSON, Python and
safetensors files of the pinned revision from the HuggingFace Hub (about
20 GB). It serves the model through vLLM on Neuron at TP 8 and LNC 1 on one
`trn2.48xlarge` with 512-token KV blocks, batch 1 and batch 4 at a 2048-token
model length, and validates the raw logits of 16 decoded tokens for each of
two short prompts against a HuggingFace reference of the text decoder
(`multi_prompt_logit_validation`, FP32 and BF16 HF `Qwen3_5ForCausalLM`
against Neuron) with the template's BF16 tolerance map. Batch 4 runs four
copies of each prompt. Each prompt is prefilled in one step. The test asserts
`result.passed`: every prompt passes the two-way check, or the aggregate
three-way score passes. It also asserts, for every prompt, that the largest
L-inf and L2 errors of the Neuron logits against FP32 are below 1.5x those
of the CPU BF16 reference (`pp_max_linf_1.5x`, `pp_max_l2_1.5x`). Longer
prompts, up to the 2,048-token model length, are untested for accuracy.

```bash
ZDTAICHU5_0_CHECKPOINT=/data/ZDTaichu5.0-9B \
VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    pytest contrib/models/zdtaichu5_0/test/integration/test_model.py \
    -v -s --timeout=10800
```

The test registers the factory itself (it does not need the `pip install`).
The registration reaches the engine processes through the `fork` start
method, so the test fails if `VLLM_WORKER_MULTIPROC_METHOD` selects another
one. The HF reference needs about 40 GB of host memory in FP32.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/zdtaichu5_0/test/unit -v
```

The NKI simulator launches the kernels on the grid of
`NEURON_LOGICAL_NC_CONFIG` (1 when unset); the tests pass at 1 and at 2.

- `test_loading.py`: the entry point, the `ModelRegistry` entry and the
  hybrid interface; the config parse of the pinned config; the factory
  refusals of the checkpoint config and of the engine settings; the model
  built on the meta device at TP 1, 2, 4, 8 and 16 with the shard shapes of
  every layer, and refused at TP 3 and 32; the cache declaration and binding,
  and the refusal of a 288-token KV block; the decode block-table padding at
  LNC 1 and LNC 2; the checkpoint mappings; the fused attention and GDN
  loaders at TP 2 and 8; and a TP 2 CPU `load_weights` of a tiny random-weight
  checkpoint.
- `test_components.py`: one GDN mixer and one attention layer of the tiny
  checkpoint at TP 1 against the HF layers in FP32 and BF16 (two right-padded
  prefills, then batched decode with a padding row), through the torch paths
  and through the NKI kernels in the NKI simulator.
- `test_tiny_e2e.py`: the tiny checkpoint through `LLM(...)` at TP 2 on Model
  Runner V2 with 256-token KV blocks: one prompt, and two prompts in one
  decode batch, through the NKI kernels in the NKI simulator and through the
  torch paths. The raw logits of every vocabulary id are checked against FP32
  and BF16 HF `Qwen3_5ForCausalLM` references.

This folder has no module tests.

### Test layout

Every test reaches the implementation through `test/_local_src.py`, which
loads `src/` by file location under the module name `contrib_zdtaichu5_0_src`,
so no test needs the repository root on `sys.path` or the folder installed.
`test/zdtaichu_test_utils.py` holds the shared helpers, and
`test/configuration_zdtaichu5_0.py` is the config class of the tiny
checkpoints (the CPU tests load them with `trust_remote_code=True`, as vLLM
loads the real one). `test/conftest.py` puts `test/` on `sys.path`, registers
the `integration` marker, and shuts down the plugin's `MPExecutor` worker pool
when the session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default `prepend` import mode gives
those files the same module name.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | pending | pending | pending |

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native` | Pending |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, 512-token KV blocks, one 2,048-token prefill bucket, 2 short prompts × 16 greedy tokens | Pending |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | Pending |
| `vllm serve` smoke | The serve command under Usage, `/v1/completions`, `temperature` 0, `max_tokens` 32 | Pending |
| `vllm serve` long-prompt smoke | The same server, one prompt of about 1,470 tokens, `max_tokens` 512, `temperature` 0, `ignore_eos` | Pending |

#### Logit validation

Pending.

#### Serve smoke

Pending: `The capital of France is`, `1, 2, 3, 4, 5,` and `def fibonacci(n):`.

### Exceptions

- **Device:** TP 8, LNC 1, 512-token KV blocks, one `trn2.48xlarge` only.
  Other TP degrees and LNC 2 (CPU unit tests only), other block sizes,
  multi-node, Trn3 and other plugin versions are untested.
- **Context:** logits checked on two short prompts × 16 tokens at model length
  2,048. Longer prompts, other model lengths and the 262,144 positions of the
  config are untested.
- **Text only:** image and video inputs are not supported; the vision encoder
  and the projector of the checkpoint are not loaded.
- **Not supported:** prefix caching, chunked and segmented prefill,
  speculative decoding, quantization, the FP8 KV cache, prompt embeddings (all
  refused), LoRA and data parallelism.
- **Untested on Neuron:** non-greedy sampling.
- **Also untested:** checkpoints other than `TaichuAI/ZDTaichu5.0-9B` at the
  pinned revision, and the offline `LLM(...)` example as written.
- **No dataset evaluation (accuracy-benchmark score) and no performance figures.**
