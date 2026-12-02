# GritLM (GritLM-7B, Text)

[GritLM-7B](https://huggingface.co/GritLM/GritLM-7B) is a Mistral-7B decoder
fine-tuned for both text generation and text embedding. This folder serves
the [`parasail-ai/GritLM-7B-vllm`](https://huggingface.co/parasail-ai/GritLM-7B-vllm)
checkpoint (architecture string `GritLM`, `model_type: mistral`) for **text
generation** with vLLM on AWS Trainium2 through the `vllm-neuron` plugin, in
BF16 with tensor parallelism: 32 layers, hidden size 4096, grouped-query
attention with 32 query heads and 8 KV heads of size 128 and no biases, the
default RoPE (theta 10000), RMSNorm, a SwiGLU MLP of size 14336, and a
32000-token vocabulary with an untied LM head. Every layer has a 4096-token
sliding window. In text generation GritLM-7B has the Llama decoder layout and
the Llama weight names, so the implementation in `src/` is adapted from the
BF16 path of the plugin's Llama3 model with the classes renamed;
[src/README.md](src/README.md) describes it and the per-feature status.

The implementation runs full causal attention, which is the same as the
4096-token sliding window while the context is at most 4096 tokens. The
factory therefore refuses a `--max-model-len` above 4096. The GritLM embedding
mode (bidirectional attention with mean pooling) is not implemented: the
factory refuses `--runner pooling`. The checkpoint is licensed Apache-2.0.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder as a vLLM plugin (Option 3 in
[contrib/README.md](../../README.md)):

```bash
pip install -e contrib/models/gritlm
```

The install adds a `vllm.general_plugins` entry point (`gritlm_neuron`) that
registers the `GritLM` architecture in every vLLM process (the API server,
the engine core and each tensor-parallel worker), so `vllm serve` and
`LLM(...)` with tensor parallelism find it with no other setup. vLLM 0.32.0
ships no `GritLM` class: its model registry lists the architecture as
supported only up to vLLM 0.28.0 and refuses it, so the install replaces no
vLLM class. vLLM loads the general plugins before it validates the model
config, and the registered class is a text-generation model, so
`--runner auto` resolves to `generate`.
`pip uninstall vllm-neuron-contrib-gritlm` removes the registration.

The checkpoint's `auto_map` points at remote modeling code; vLLM builds the
Neuron class from `src/` and does not import it, so `--trust-remote-code` is
not needed.

### Serve with the OpenAI-compatible server

The configuration below is the batch-4 configuration of the integration
test: one trn2.48xlarge node, TP 8 at LNC 1, a 4096-token model length (the
largest that the factory accepts) with 4096-token prefill steps, and up to 4
sequences:

```bash
export VLLM_NEURON_BACKEND=neuron_native

vllm serve parasail-ai/GritLM-7B-vllm \
    --host 127.0.0.1 \
    --revision d6ec7afefec5032020b47db967a86e556312c957 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [4096], "num_seqs_buckets": [4]}}'
```

`--host 127.0.0.1` keeps the server local to the host; it listens on port
8000. The setup runs TP 8 at LNC 1 (`"logical_nc_config": 1`, the vLLM Neuron
0.32.0.1.3.0 default, set explicitly): a rank has 12 GiB of HBM, and the BF16
weights are about 14.5 GB, about 1.8 GB per rank at TP 8. TP 8 uses 8 of the
128 logical NeuronCores of a trn2.48xlarge at LNC 1 (8 physical
NeuronCores). `--max-num-batched-tokens` equals `--max-model-len`, so every
prompt prefills in one step. `"all_greedy": true` makes on-device sampling
greedy for every request; the two bucket lists compile one prefill graph and
one decode graph.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "parasail-ai/GritLM-7B-vllm",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

The checkpoint's tokenizer has a chat template (`<|user|>` and
`<|assistant|>` turns) that `/v1/chat/completions` would use; the tests send
completions requests only.

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="parasail-ai/GritLM-7B-vllm",
    revision="d6ec7afefec5032020b47db967a86e556312c957",
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=4096,
    max_num_batched_tokens=4096,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [4096],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, register the factory from your own script before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)), as
`test/integration/test_model.py` does:

```python
from vllm import ModelRegistry

# Your copy of contrib/models/gritlm/src/, under whatever name you gave it.
from your_package.factory import GritLMForCausalLM

ModelRegistry.register_model("GritLM", GritLMForCausalLM)
```

That registration reaches vLLM's engine-core and worker processes only
because the offline path starts them with the `fork` start method, the default
for a Python script. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a child
re-imports from scratch and does not see the registration; use the package
install in that case. The `vllm` command line sets
`VLLM_WORKER_MULTIPROC_METHOD=spawn` when it is not already set, so
`vllm serve` needs the package install.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`; `test/unit/test_tiny_gritlm_e2e.py` shows a complete
CPU-mode configuration.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2 (trn2.48xlarge)   | Device results pending (TP 8, LNC 1, one node, 4096-token model length) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only.
Everything outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/parasail-ai/GritLM-7B-vllm>, the checkpoint the
  tests run. They pin revision `d6ec7afefec5032020b47db967a86e556312c957`.

Other `GritLM` checkpoints are untested. The config check in `src/config.py`
rejects a checkpoint with an option the implementation does not have:
attention or MLP biases, a RoPE type other than `default`, an activation
other than SiLU, a quantized checkpoint and a dtype other than bfloat16. The
factory also rejects a `max_model_len` above the checkpoint's
`sliding_window`, `--runner pooling`, a TP size that does not split the
attention heads, and `max_num_batched_tokens` below `max_model_len` unless
segmented prefill is on (`kv_segment_size_buckets`).

## Testing

### Integration test

The integration test serves the model through vLLM on Neuron at TP 8 and
LNC 1 on one node, with the offline `LLM(...)` API, in the configuration of
the serve example above (with `max_num_seqs` equal to the batch size): a
4096-token model length, one 4096-token prefill step per prompt, BF16 and
on-device greedy sampling. It validates the two short prompts defined in the
test file, `"The color of the sky is"` and `"A short summary of the history
of the printing press:"`. The 4096-token sliding window has no effect at the
lengths the factory accepts, so the model has no position-dependent feature
for a longer prompt to reach, and the test has no long-prompt case. The test
validates the raw logits of 16 decoded tokens per prompt against the
HuggingFace reference (FP32 baseline and BF16 teacher-forced pass), at batch
1 and batch 4 (four copies of each prompt), cases `[1-4096]` and `[4-4096]`.
The tolerance map is the bf16 dense-golden map of the template (argmax bound
1e-5; top-5 0.03, top-50 0.05, top-1000 0.08, all 0.09). The test asserts
`result.passed`: every prompt passes the two-way check against the tolerance
map, or the aggregate sigma ratio is at most 1.0, or the aggregate
Bhattacharyya check passes.

```bash
GRITLM_CHECKPOINT_PATH=/path/to/GritLM-7B-vllm \
    VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/gritlm/test/integration/test_model.py \
    -v -s --timeout=7200
```

`GRITLM_CHECKPOINT_PATH` points at a local copy of the pinned revision;
without it the test downloads the pinned revision (about 15 GB of
safetensors) from the HuggingFace hub. The checkpoint's remote modeling code
targets transformers 4.37, so the reference is the built-in transformers
`MistralForCausalLM` on the same weights (`model_loader` and
`golden_variant` of `get_cached_reference_goldens`). A first run computes the
references on the host CPU: the FP32 model (about 29 GB of host memory) and
then the BF16 model, one at a time, with SDPA attention. The run then
compiles the TP 8 graphs for each case. The test sets
`VLLM_ENGINE_READY_TIMEOUT_S=3600`, `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`
and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800` unless they are already set, and
it sets `logical_nc_config` 1 in `additional_config`.

The test registers the factory itself, from the test process, before it
builds the engine, so it does not need the `pip install`. Leave
`VLLM_WORKER_MULTIPROC_METHOD` unset or set to `fork`; the test fails early
with another start method.

Every contrib folder has a `test_model.py`, so run one model folder per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint download are needed. The tests read the
pinned `config.json` from `test/gritlm_test_utils.py` and build tiny
random-weight checkpoints with the GritLM layout in a temporary directory:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/gritlm/test/unit/ -v -s --timeout=3600
```

The folder has 35 unit tests. On vLLM Neuron 0.32.0.1.3.0 in CPU mode:
35 passed, 0 failed, 0 skipped.

- `test_gritlm_config.py` (25 tests): the registration contract (vLLM 0.32.0
  has no `GritLM` class, vLLM's model protocol, the plugin entry point, and
  vLLM's resolution of the pinned config to the factory as a text-generation
  model with `--runner auto`), the config parse from the transformers
  `MistralConfig`, `AutoConfig`, a dictionary and the `config.json` path, the
  rejected options, the factory's engine checks (a `max_model_len` above the
  sliding window, `--runner pooling`, chunked prefill without segmented
  prefill, TP sizes), and the pinned revision in the tests and this README.
- `test_gritlm_weights.py` (5 tests): the weight mapping of the 32-layer model
  against every tensor name of the transformers `MistralForCausalLM`, the
  TP 8 parameter shapes and KV spec, and the TP 8 fused QKV, O, gate, up,
  down, embedding and LM head shards of ranks 0, 3 and 7 against independent
  slices of random tensors of the checkpoint shapes.
- `test_gritlm_kv_write.py` (1 test): the prefill KV write with pad slots
  (-1) in the slot mapping sends them to the null block and leaves the last
  block of the cache untouched.
- `test_tiny_gritlm_e2e.py` (4 tests): the whole vLLM pipeline (registration,
  load, prefill, decode, greedy sampling, full-vocabulary raw logits) on a
  random-weight 2-layer GritLM checkpoint against the HF
  `MistralForCausalLM`, at TP 2 (4 query heads and 1 KV head per rank, as the
  real model has at TP 8) and TP 1. It runs single-step prefill, and
  segmented (chunked) prefill of a 600-token prompt in two chunks of at most
  512 tokens. The TP 2 engine needs at least 256 MiB free in `/dev/shm`
  (vLLM's worker queues); in a container started with the docker default of
  64 MiB the TP 2 cases skip, so start the container with `--shm-size` or
  `--ipc=host`.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_gritlm_src`, so the folder keeps working when it is copied into an
application. `test/gritlm_test_utils.py` holds the shared checkpoint,
reference and stub helpers, and `test/conftest.py` puts the `test/` directory
on `sys.path` and shuts down the plugin's `MPExecutor` worker pool at the end
of the session.

### Optional: module tests

This folder has no `test/module/` tests. The component checks against
HuggingFace run in CPU mode in `test/unit/`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC
(`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`)
on one `trn2.48xlarge` at LNC 1 and TP 8.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending: the three prompts `The capital of France is`,
`1, 2, 3, 4, 5,` and `def fibonacci(n):` at `max_tokens` 32 and `temperature`
0, and one long-prompt request (a 3,008-token prompt, `max_tokens` 1024) that
checks the prompt and completion lengths only.

### Exceptions

- **Other tensor-parallel sizes.** TP 8 is the only device setup. TP 1 and
  TP 2 run in the CPU tests only (tiny models); TP 4, 16 and 32 are untested.
- **LNC 2, more than one node, Trn3, and other plugin versions** are
  untested.
- **Contexts longer than the tested prompts.** The logit test validates the
  two short prompts with 16 generated tokens under a 4,096-token
  `max_model_len`. Logit accuracy for longer sequences, up to the 4,096
  positions, is untested; the long-prompt serve smoke checks only the prompt
  and completion lengths, not the output.
- **Contexts beyond 4,096 tokens** (the checkpoint has 32768 positions) need
  the sliding window, which is not implemented; the factory refuses them.
- **Embedding mode.** GritLM embeddings (`--runner pooling`) are not
  implemented.
- **Chunked and segmented prefill.** Every device test sets
  `max_num_batched_tokens` to `max_model_len`, so each prompt prefills in one
  step. The segmented prefill path runs in the CPU tests only. Without
  segmented prefill, the factory rejects `max_num_batched_tokens` below
  `max_model_len`.
- **Batch sizes** other than 1 and 4 are untested.
- **Logits** are validated for the first 16 generated tokens of each prompt
  only.
- **Chat completions** (the checkpoint's chat template) are untested.
- **Quantization, the FP8 KV cache, prefix caching, data and context
  parallelism, speculative decoding, non-greedy on-device sampling and
  dataset evaluation** are untested. LoRA is not implemented.
