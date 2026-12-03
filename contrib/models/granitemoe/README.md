# GraniteMoe (granite-3.0-1b-a400m-base, Text)

Serve [granite-3.0-1b-a400m-base](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base)
(`GraniteMoeForCausalLM`, `model_type` `granitemoe`) with vLLM on AWS
Trainium2 through the `vllm-neuron` plugin, in BF16 with tensor parallelism.
The model is a 24-layer mixture-of-experts decoder with 32 experts (top-8)
per layer, grouped-query attention with 16 query and 8 KV heads, fixed
multipliers on the embeddings, attention scores, residual branches and
logits, and a 49152-entry vocabulary with tied embeddings. The checkpoint
stores FP32 weights (about 5.5 GB). [src/README.md](src/README.md) describes
the architecture, the kernel paths and the status of each feature.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/granitemoe
```

The install makes `src/` importable as the `granitemoe_neuron` package and
adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`GraniteMoeForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM ships its own
`GraniteMoeForCausalLM`; while this folder is installed, the entry point
replaces it with the Neuron implementation
(`pip uninstall vllm-neuron-contrib-granitemoe` removes it). The Neuron class
serves only BF16, keeps every expert on every rank (no expert or data
parallelism), and does not accept prompt embeddings.

### Serve with the OpenAI-compatible server

These flags match the batch-4 case of the integration test. `--host
127.0.0.1` keeps the server local to the host; it listens on port 8000.

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
vllm serve ibm-granite/granite-3.0-1b-a400m-base \
    --revision d91cbed802d85eb1b32374623331f6ab2b37403a \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "ibm-granite/granite-3.0-1b-a400m-base",
        "prompt": "The color of the sky is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--dtype bfloat16`: the checkpoint stores FP32 weights and its
  `config.json` has no `torch_dtype`; the weight load casts each tensor to
  BF16 (the router weight stays FP32). The factory rejects another model
  dtype.
- `"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2` select LNC 2. At
  the 0.32.0.1.3.0 default of LNC 1 the BF16 prefill MoE kernel (`moe_cte`
  with `shard_on_block`) takes its PyTorch fallback, because it needs 2
  physical cores for each logical core.
- `--tensor-parallel-size 4` puts 4 query heads, 2 KV heads and 128 of the
  512 expert channels on each rank, and uses 4 of the 64 logical NeuronCores
  of a `trn2.48xlarge` (8 physical cores), with 24 GiB of HBM per rank.
- `--max-num-batched-tokens` equal to `--max-model-len` prefills every prompt
  in one step. A smaller budget needs segmented prefill, which is untested
  (see [src/README.md](src/README.md#prefill-attention)).
- The bucket lists compile one prefill graph and one decode graph.
  `all_greedy` makes every request greedy; sampled requests (without it and
  `--no-async-scheduling`) are untested.
- The timeouts raise vLLM's engine start and graph compile limits above their
  600-second defaults for the first start, which compiles every graph.

### Offline inference with the Python API

```python
import os

# Set the LNC degree before vLLM Neuron is imported.
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

from vllm import LLM, SamplingParams

# With `pip install -e contrib/models/granitemoe` the architecture is
# registered in every vLLM process; no registration call is needed here.
llm = LLM(
    model="ibm-granite/granite-3.0-1b-a400m-base",
    revision="d91cbed802d85eb1b32374623331f6ab2b37403a",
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
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The color of the sky is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application and register the
factory from your script before you build `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)):
`ModelRegistry.register_model("GraniteMoeForCausalLM", GraniteMoeForCausalLM)`.
The engine core and the TP workers inherit that registration only under the
default `fork` start method, so leave `VLLM_WORKER_MULTIPROC_METHOD` unset.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True`; `test/unit/test_tiny_e2e.py` shows a complete CPU-mode
configuration.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Device results pending (TP 4, LNC 2) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only; everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base>
  (Apache 2.0), revision `d91cbed802d85eb1b32374623331f6ab2b37403a`. The
  tests pin this revision.

Other `GraniteMoeForCausalLM` checkpoints were not run. When it builds the
model, the factory rejects an activation other than `silu`, attention bias,
RoPE scaling (any `rope_type` other than `default`), a quantized checkpoint
(`quantization_config`), a `neuron_config` quantization other than `bf16`, a
checkpoint dtype other than BF16 or FP32, a model dtype other than BF16,
`attention_dp_size` or `mlp_dp_size` above 1, expert or data parallelism, an
FP8 KV cache, and `--max-num-batched-tokens` below `--max-model-len` without
segmented prefill. The model also rejects a TP degree that does not divide
the 16 query heads, the 512 expert channels or the 49152-entry vocabulary, or
that neither divides nor is a multiple of the 8 KV heads.

## Testing

The integration test serves the model through vLLM at TP 4 and LNC 2 on one
`trn2.48xlarge` and validates its logits against a HuggingFace reference that
runs on the host CPU in FP32 and BF16: batch 1 and batch 4 at a 2048-token
model length, two one-sentence prompts, 16 generated tokens per prompt and
the template's tolerance map. The test asserts `result.passed`, which is true
when every prompt passes the two-way check against the CPU BF16 reference, or
the aggregate σ-ratio is at most 1.0, or the aggregate Bhattacharyya check
passes.

```bash
GRANITEMOE_CHECKPOINT_DIR=/path/to/granite-3.0-1b-a400m-base \
NEURON_LOGICAL_NC_CONFIG=2 \
VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/granitemoe/test/integration/test_model.py -v -s --timeout=10800
```

Without `GRANITEMOE_CHECKPOINT_DIR` the test downloads the pinned revision.
It does not need the `pip install`: it registers the factory itself before it
builds the engine, and vLLM's engine-core and worker processes inherit that
registration through the default `fork` start method. The test fails early
when `VLLM_WORKER_MULTIPROC_METHOD` selects another start method.

Every contrib folder has a `test/integration/test_model.py`, so run the tests
of one model folder per pytest invocation, or pass `--import-mode=importlib`.

The tests load `src/` by file location through `test/_local_src.py` (module
name `contrib_granitemoe_src`), so none needs the repository root on
`sys.path`. `test/conftest.py` puts `test/` on `sys.path` and shuts down the
plugin's `MPExecutor` worker pool at the end of the session, without which
pytest does not exit.

### Optional: unit tests

No Neuron hardware and no checkpoint download are needed. The tests read the
pinned `config.json` and tensor names from `test/granitemoe_test_utils.py`
and build tiny random-weight checkpoints (2 layers, 8 experts, top-2, the
attention geometry of the real checkpoint; and one layer with its MoE
geometry) in a temporary directory:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/granitemoe/test/unit/ -v -s --timeout=1800
```

The suite has 67 tests:

- `test_loading.py` (43): the entry point and vLLM model protocol, the
  config parse, the factory rejections, the TP 1 / 2 / 4 / 8 split and the
  refused TP degrees, the weight-map coverage against the pinned tensor names
  and an HF `save_pretrained` checkpoint (tied and untied), and a full
  `load_weights` at TP 1.
- `test_components.py` (21): the router and its kernel gate, the expert
  loaders at TP 1, 2 and 4, the MoE block in prefill and decode at the MoE
  geometry of the real checkpoint, and one attention layer (a prefill with
  `-1` padding slots, then 2 decode steps, with 8, 2 and 1 KV heads per rank)
  against the HF modules.
- `test_tiny_e2e.py` (3): the full vLLM pipeline at TP 4, 2 and 1, from
  registration to on-device greedy sampling, with full-vocabulary raw logits
  against HF teacher forcing.

This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC
(`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`)
on one `trn2.48xlarge` at LNC 2 and TP 4, with the checkpoint at the pinned
revision. It runs the unit tests, the two integration test cases and a serve
smoke: the serve command under Usage, the three prompts
`The capital of France is`, `1, 2, 3, 4, 5,` and `def fibonacci(n):` to
`/v1/completions` with `temperature` 0 and `max_tokens` 32, then one prompt of
about 1,470 tokens with `max_tokens` 512.

### Model configuration

The tested configuration is TP 4 at LNC 2 on one `trn2.48xlarge`, BF16, a
maximum model length of 2,048 with a matching batched-token limit (each
prompt prefills in one step), one 2,048-token prefill bucket, a decode bucket
equal to `--max-num-seqs` (1 or 4), greedy on-device sampling, and prefix
caching and async scheduling off.

### Exceptions

- **Parallelism:** only TP 4 at LNC 2 on one node is in the device test (TP 1,
  2 and 8 only in the CPU unit tests); other TP degrees, LNC 1 and multi-node
  are untested.
- **Context:** logits are validated for two short prompts at a 2,048-token
  model length; longer prompts and model lengths above 2048 (up to the
  checkpoint's 4096 positions) are untested.
- **Untested:** prefix caching, segmented prefill, LoRA, non-greedy sampling,
  asynchronous scheduling, structured outputs, speculative decoding, pipeline
  parallelism, and batch sizes other than 1 and 4.
- **Rejected by the factory:** quantized checkpoints, the FP8 KV cache, a model
  dtype other than BF16, attention or MLP data parallelism, expert and data
  parallelism, chunked prefill without segmented prefill.
- **Not supported:** prompt embeddings (the model raises for `inputs_embeds`).
- **Not covered:** Trn3, other Neuron SDK and plugin versions, other checkpoints,
  dataset evaluation, performance, and the offline `LLM(...)` and `curl`
  examples as written.
