# Zamba2 (Zamba2-7B-Instruct)

Serve [Zamba2-7B-Instruct](https://huggingface.co/Zyphra/Zamba2-7B-Instruct)
(`Zamba2ForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. Zamba2 is a hybrid model: each of its
81 layers has a Mamba2 mixer, and 13 of them also run one of two shared
transformer blocks (attention and MLP) with a per-layer LoRA adapter. The
implementation is in `src/`, and [src/README.md](src/README.md) describes the
architecture, the state layout, the kernels and the feature status.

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
pip install -e contrib/models/zamba2
```

The install adds a `vllm.general_plugins` entry point that registers
`Zamba2ForCausalLM` in every vLLM process, so `vllm serve` and `LLM(...)` find
it with no other setup. vLLM ships its own `Zamba2ForCausalLM`; while this
folder is installed, the entry point replaces vLLM's class for that
architecture, and `pip uninstall vllm-neuron-contrib-zamba2` removes the
replacement. vLLM's class declares the model hybrid and keeps the Mamba2 state
in vLLM's Mamba state cache. This implementation instead keeps the state of
each request in the first block of an ordinary paged cache (see
[src/README.md](src/README.md)), which is why it needs 64-token blocks, cannot
use prefix caching, and prefills each prompt in one step.

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 8 at LNC 1 on one `trn2.48xlarge` (8 of
its 128 logical NeuronCores), a 2048-token model length, up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=14400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
vllm serve Zyphra/Zamba2-7B-Instruct \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 3146688c5286a3d1ac54ac287bc276b6803e193e \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --block-size 64 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the config, the tokenizer and the weights: the checkpoint
  reader of this folder (`src/checkpoint.py`) downloads the safetensors shards
  of that revision. It reads only the shard set that
  `model.safetensors.index.json` names, as HF `from_pretrained` does; the
  repository has a second shard set with other tensor names.
- `--dtype bfloat16` is the dtype of the checkpoint; the factory refuses
  another serving dtype.
- `"logical_nc_config": 1` sets LNC 1 explicitly, because a Kubernetes Neuron
  device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`. At TP 8 and LNC 1 a rank
  holds about 2.9 GB of BF16 weights.
- `--block-size 64` is required: at TP 8 the Mamba2 state of one request
  (14 heads of `64 x 64` FP32 values and `1,024 x 3` conv values) needs a
  64-token block. The factory refuses a smaller block.
- `--no-enable-prefix-caching` is required: the factory refuses prefix
  caching.
- `--max-num-batched-tokens` equals the model length, so every prompt is
  prefilled in one step; the factory refuses a smaller value.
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
        "model": "Zyphra/Zamba2-7B-Instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/zamba2), the
# plugin entry point registers Zamba2ForCausalLM in every vLLM process.
llm = LLM(
    model="Zyphra/Zamba2-7B-Instruct",
    revision="3146688c5286a3d1ac54ac287bc276b6803e193e",
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    block_size=64,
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
`ModelRegistry.register_model("Zamba2ForCausalLM", Zamba2ForCausalLM)` before
you construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)).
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
| Trn2 | Device results pending (TP 8, LNC 1) | Not tested |

The code in this folder has run on 0.32.0.1.3.0 only, in the Neuron Deep
Learning Container named under Usage: vLLM 0.32.0, transformers 5.17.0, torch
2.13.0, Python 3.14. Everything outside the tested cell is untested, not
known-broken.

## Example Checkpoints

- <https://huggingface.co/Zyphra/Zamba2-7B-Instruct> (Apache-2.0) at revision
  `3146688c5286a3d1ac54ac287bc276b6803e193e`, the revision the tests pin.

No other `Zamba2ForCausalLM` checkpoint was run. The factory refuses a dtype
other than BF16, a `quantization_config`, a `neuron_config` quantization other
than `bf16`, attention adapters (`use_shared_attention_adapter`), a
checkpoint without MLP adapters, linear biases, a checkpoint without the conv
bias, `use_mem_rope` false, `use_long_context` true, a `hidden_act` other than
`gelu`, an attention head dimension above 256, a KV cache dtype other than
BF16, a block too small for the Mamba2 state, prefix caching, speculative
decoding, and `max_num_batched_tokens` below `max_model_len`. The TP degree
must divide the 32 attention heads and the 112 Mamba heads (TP 1, 2, 4, 8 or
16).

## Testing

### Integration test

The integration test reads the checkpoint from `ZAMBA2_CHECKPOINT` (a local
directory with the pinned revision), or downloads the JSON files and the
indexed safetensors shards of the pinned revision from the HuggingFace Hub
(about 15 GB). It serves the model through vLLM on Neuron at TP 8 and LNC 1
on one `trn2.48xlarge`, batch 1 and batch 4 at a 2048-token model length, and
validates the raw logits of 16 decoded tokens for each of two short prompts
against a HuggingFace reference (`multi_prompt_logit_validation`, FP32 and
BF16 HF against Neuron) with the template's BF16 tolerance map. Batch 4 runs
four copies of each prompt. Each prompt is prefilled in one step. The test
asserts `result.passed`: every prompt passes the two-way check, or the
aggregate three-way score passes. Longer prompts, up to the 2,048-token model
length, are untested for accuracy.

```bash
ZAMBA2_CHECKPOINT=/data/Zamba2-7B-Instruct \
VLLM_ENGINE_READY_TIMEOUT_S=14400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    pytest contrib/models/zamba2/test/integration/test_model.py \
    -v -s --timeout=14400
```

The test registers the factory itself (it does not need the `pip install`).
The registration reaches the engine processes through the `fork` start
method, so the test fails if `VLLM_WORKER_MULTIPROC_METHOD` selects another
one.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/zamba2/test/unit -v
```

- `test_loading.py`: the entry point and the `ModelRegistry` entry; the config
  parse of the pinned `config.json`; the factory refusals of the checkpoint
  config and of the engine settings; the block size that the state needs at
  TP 1, 2, 8 and 16; the model built on the meta device at TP 1, 2, 4, 8 and
  16 with the shard shapes of every kind of layer, and refused at TP 3 and
  32; the cache declaration and binding; the checkpoint mappings (the tiny
  index, and the 786 tensors of the pinned index); the attention, MLP and
  mixer loaders against mock slices; the reader of the indexed shard set; and
  a TP 2 CPU `load_weights` of a tiny random-weight checkpoint.
- `test_state_cache.py`: the state layout in the paged cache: the block-size
  arithmetic, the FP32 round trip through the BF16 K and V blocks, the state
  block of padding rows, and whole-block writes.
- `test_kernels_simulator.py`: the conv1d, SSD prefill, SSD decode and
  wide-head attention NKI kernels in the NKI simulator at the TP 8 shapes, at
  LNC 1 and 2, against token-by-token references.
- `test_components.py`: one mixer at TP 1 against the HF `Zamba2MambaMixer`
  and its cache in FP32 (two right-padded prefills, then batched decode with a
  padding row; a new request on a stale state block); the time-step softplus
  against an FP64 softplus and against the BF16 rounding of the HF reference;
  and the golden generator of the integration test on HF Zamba2.
- `test_tiny_e2e.py`: a tiny random-weight Zamba2 checkpoint (two shared
  blocks, two hybrid layers, a decoy shard set) through `LLM(...)` at TP 2
  and LNC 1:
  one prompt, two prompts in one decode batch (on Model Runner V1 through the
  Mamba2 kernels in the simulator and through the torch paths, and on Model
  Runner V2 compiled), a 300-token prompt, and a checkpoint with one Mamba2
  group. The raw logits of every vocabulary id are checked against FP32 and
  BF16 HF `Zamba2ForCausalLM` references.

This folder has no module tests.

### Test layout

Every test reaches the implementation through `test/_local_src.py`, which
loads `src/` by file location under the module name `contrib_zamba2_src`, so
no test needs the repository root on `sys.path` or the folder installed.
`test/zamba2_test_utils.py` holds the shared helpers. `test/conftest.py` puts
`test/` on `sys.path`, registers the `integration` marker, and shuts down the
plugin's `MPExecutor` worker pool when the session ends.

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
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 short prompts × 16 greedy tokens | Pending |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | Pending |
| `vllm serve` smoke | The serve command under Usage, `/v1/completions`, `temperature` 0, `max_tokens` 32 | Pending |
| `vllm serve` long-prompt smoke | The same server, one prompt of about 1,470 tokens, `max_tokens` 512, `temperature` 0, `ignore_eos` | Pending |

#### Logit validation

Pending.

#### Serve smoke

Pending: `The capital of France is`, `1, 2, 3, 4, 5,` and `def fibonacci(n):`.

### Exceptions

- **Device:** TP 8, LNC 1, one `trn2.48xlarge` only. Other TP degrees (CPU unit
  tests only), LNC 2 (NKI simulator only), multi-node, Trn3 and other plugin
  versions are untested.
- **Context:** logits checked on two short prompts × 16 tokens at model length
  2,048. Longer prompts (the SSD scan crosses a chunk every 128 tokens; CPU
  tests only) and other model lengths are untested.
- **Not supported:** prefix caching, chunked prefill, speculative decoding,
  quantization, the FP8 KV cache, prompt embeddings (all refused), LoRA and
  data parallelism.
- **Untested on Neuron:** non-greedy sampling.
- **Also untested:** checkpoints other than `Zyphra/Zamba2-7B-Instruct` at the
  pinned revision, and the offline `LLM(...)` example as written.
- **No dataset evaluation (accuracy-benchmark score) and no performance figures.**
