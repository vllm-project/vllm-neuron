# Contrib Model: GraniteMoeShared (moe-7b-1b-active-shared-experts)

[moe-7b-1b-active-shared-experts](https://huggingface.co/ibm-research/moe-7b-1b-active-shared-experts)
is a mixture-of-experts decoder with the GraniteMoeShared architecture
(`GraniteMoeSharedForCausalLM`, `model_type` `granitemoeshared`): 40 layers,
hidden size 1536, grouped-query attention with 12 query heads and 4 KV heads of
size 128, standard RoPE, and in every layer 62 routed experts (top-6,
intermediate size 512) plus one shared expert (intermediate size 1024). It
scales the embeddings, the attention scores, the residual branches and the
logits with fixed multipliers, and has a 50257-entry vocabulary with tied
embeddings. The checkpoint stores FP32 weights (about 25.5 GB).

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. See [src/README.md](src/README.md)
for the architecture, the kernel paths and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below states
> what the tests cover, and the validation report records their results.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/granitemoeshared
```

The install makes `src/` importable as the `granitemoeshared_neuron` package
and adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`GraniteMoeSharedForCausalLM` in every vLLM process (the API server, the
engine core and each tensor-parallel worker), so `vllm serve` and `LLM(...)`
find it with no other setup. vLLM ships its own `GraniteMoeSharedForCausalLM`;
this registration replaces it with the Neuron implementation while the
package is installed. Unlike vLLM's own class, this implementation serves only
BF16, does not support structured outputs, prompt embeddings or speculative
decoding, and rejects the configurations listed under
[Example Checkpoints](#example-checkpoints) when it builds the model.
`pip uninstall vllm-neuron-contrib-granitemoeshared` removes the registration.

Four settings are specific to this model:

- **Serve in BF16.** Pass `--dtype bfloat16`. The checkpoint stores FP32
  weights and its `config.json` has no `torch_dtype`; the weight load casts
  each tensor to BF16.
- **Use LNC 2.** vLLM Neuron 0.32.0.1.3.0 defaults to LNC 1, where the BF16
  MoE kernels (`moe_cte` in prefill and `moe_block_tkg` in decode) take their
  PyTorch fallbacks, because they need 2 physical cores for each logical
  core. Set `NEURON_LOGICAL_NC_CONFIG=2` and `"logical_nc_config": 2`.
- **Use a TP degree that divides the 12 query heads and that divides, or is a
  multiple of, the 4 KV heads.** The device test uses TP 4 (3 query heads and
  one KV head on each rank).
- **Prefill every prompt in one step, as the tested setup does.** The
  commands below set `--max-num-batched-tokens` equal to `--max-model-len`.
  A smaller token budget splits a long prompt into several prefill steps,
  which needs the plugin's segmented prefill; that path is not tested, and
  the factory rejects the chunked configurations without it (see
  [src/README.md](src/README.md#prefill-attention)).

### Serve with the OpenAI-compatible server

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
vllm serve ibm-research/moe-7b-1b-active-shared-experts \
    --revision 6194d7218c3e792b939b535f5640f9c32be9b442 \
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

`--host 127.0.0.1` keeps the server local to the host; it listens on port
8000. This is the configuration of the batch-4 case of the integration test:
a 2048-token model length, one prefill step of up to 2048 tokens per prompt,
and up to 4 sequences in a decode step.

- **LNC.** `"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2` select
  LNC 2. At LNC 2, TP 4 uses 4 of the 64 logical NeuronCores of a
  `trn2.48xlarge` (8 physical cores), with 24 GiB of HBM per rank; the BF16
  weights take about 3.2 GB per rank.
- **Timeouts.** The first start compiles the 40 MoE layers, which can take
  longer than vLLM's default engine start timeout of 600 seconds and the
  default graph compile timeout of 600 seconds, so
  `VLLM_ENGINE_READY_TIMEOUT_S` and `NEURON_LIBTORCH_COMPILATION_TIMEOUT`
  raise them.
- **Prefill.** `--max-num-batched-tokens 2048` equals the model length, so
  every prompt prefills in one step, without segmented prefill.
- **Buckets.** The two bucket lists compile one prefill graph and one decode
  graph instead of a ladder of each.
- **Context.** The logit test validates two one-sentence prompts at this
  2048-token model length. Longer prompts, and longer model lengths up to the
  checkpoint's 4096 positions, are untested.
- **Sampling.** `all_greedy` makes every request greedy; remove it (and
  `--no-async-scheduling`) to serve sampled requests, a path that was not run
  for this model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "ibm-research/moe-7b-1b-active-shared-experts",
        "prompt": "The color of the sky is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
import os

# Set the LNC degree before vLLM Neuron is imported.
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

from vllm import LLM, SamplingParams

# With `pip install -e contrib/models/granitemoeshared` the architecture is
# registered in every vLLM process; no registration call is needed here.
llm = LLM(
    model="ibm-research/moe-7b-1b-active-shared-experts",
    revision="6194d7218c3e792b939b535f5640f9c32be9b442",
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

Without the install, register the factory from your script before you build
`LLM(...)` (option 1 in [contrib/README.md](../../README.md)), with `src/`
copied into your application:
`ModelRegistry.register_model("GraniteMoeSharedForCausalLM", GraniteMoeSharedForCausalLM)`.
The engine core and the TP workers inherit that registration only under the
default `fork` start method, so leave `VLLM_WORKER_MULTIPROC_METHOD` unset.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True`; `test/unit/test_tiny_e2e.py` shows a complete CPU-mode
configuration.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | TP 4, LNC 2: device results pending, see the [validation report](#validation-report) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

| Feature | Status |
|---|---|
| FP32 checkpoint, BF16 serving | Supported (the weight load casts to BF16; a float16 checkpoint dtype is rejected by the factory) |
| Tensor parallelism | TP 4 at LNC 2 (integration test). TP 1, 2 and 4 run in the CPU tiny end-to-end test. No test in this folder runs a TP other than 4 on device |
| Context length | 2048-token model length with two one-sentence prompts; the integration test validates the logits of the first 16 generated tokens of each. Longer prompts and model lengths above 2048 (the checkpoint has 4096 positions) are untested |
| Batch size | 1 and 4 (integration test) |
| Prefill | Full prefill, one step per prompt (integration test). Segmented prefill (a token budget below the model length) is implemented but not tested. Chunked prefill without segmented prefill is rejected by the factory |
| Prefix caching | Not validated (every test disables prefix caching) |
| Structured outputs, prompt embeddings, speculative decoding | Not supported |
| Quantized checkpoints, FP8 KV cache, data parallelism | Not supported (rejected by the factory) |

## Example Checkpoints

- <https://huggingface.co/ibm-research/moe-7b-1b-active-shared-experts>
  (Apache 2.0) — the tests pin revision
  `6194d7218c3e792b939b535f5640f9c32be9b442`.

Other `GraniteMoeSharedForCausalLM` checkpoints are untested. The factory
rejects, when it builds the model:

- an activation other than `silu`;
- attention bias;
- RoPE scaling (any `rope_type` other than `default`);
- a model without a shared expert (`shared_intermediate_size` 0);
- a quantized checkpoint (`quantization_config`), a `neuron_config`
  quantization other than `bf16`, or a checkpoint dtype other than BF16 or
  FP32;
- structured outputs, `attention_dp_size` or `mlp_dp_size` above 1;
- an FP8 KV cache;
- `--max-num-batched-tokens` below `--max-model-len` without segmented
  prefill.

The model also rejects a TP degree that does not divide the 12 query heads,
the routed and shared intermediate sizes, or that neither divides nor is a
multiple of the 4 KV heads.

## Testing

The integration test serves the model through vLLM at TP 4 and LNC 2 on one
`trn2.48xlarge` and validates its logits against a HuggingFace reference:
batch 1 and batch 4, a 2048-token model length, the two one-sentence prompts
defined in the test file, 16 generated tokens per prompt and the template's
tolerance map. The test asserts only `result.passed`, which is true when
every prompt passes the two-way check against the CPU BF16 reference, or the
aggregate σ-ratio is at most 1.0, or the aggregate Bhattacharyya check
passes. The tokenizer has 49152 tokens and the model scores 50257 ids, so the
test reads the vLLM logits of all 50257 ids at each step
(`_full_vocab_generate_fn`) to match the width of the HF reference. The test
needs 4 logical NeuronCores at LNC 2, and the HF reference runs the 7B model
on the host CPU in FP32 and BF16:

```bash
GRANITEMOESHARED_CHECKPOINT_DIR=/path/to/moe-7b-1b-active-shared-experts \
NEURON_LOGICAL_NC_CONFIG=2 \
VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/granitemoeshared/test/integration/test_model.py -v -s --timeout=14400
```

Without `GRANITEMOESHARED_CHECKPOINT_DIR` the test downloads the pinned
revision.

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, and the test fails early when `VLLM_WORKER_MULTIPROC_METHOD`
selects another start method.

Every contrib folder has a `test/integration/test_model.py`, so run the tests
of one model folder per pytest invocation, or pass `--import-mode=importlib`.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_granitemoeshared_src`, so no test needs the repository root on
`sys.path`. `test/conftest.py` puts the `test/` directory on `sys.path`, and
shuts down the plugin's `MPExecutor` worker pool at the end of the session;
without that pytest prints its summary and then does not exit.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint download are needed. The tests read the
pinned `config.json` and tensor names from
`test/granitemoeshared_test_utils.py` and build a tiny random-weight
checkpoint (2 layers, 8 routed experts, top-2, the attention geometry of the
real checkpoint) in a temporary directory:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/granitemoeshared/test/unit/ -v -s --timeout=1800
```

| File | Covers |
|---|---|
| `test_loading.py` | Plugin entry point and vLLM model protocol, config parse (HF config, raw `config.json`, transformers 5 `rope_parameters`, dtype resolution), factory guards (including the FP8 KV cache and chunked prefill without segmented prefill), the TP 1 / 2 / 4 head and expert split and the refused TP degrees, and the weight-map coverage against the pinned tensor names and against an HF `save_pretrained` checkpoint (tied and untied) |
| `test_components.py` | The router against HF and the router kernel constraints, the routed and shared expert loaders at TP 1, 2 and 4, the MoE block (routed + shared experts) in prefill and decode three-way against HF, the attention of one layer (a prefill with `-1` padding slots, then 2 decode steps on the paged cache) with a 4D cache (4 KV heads per rank) and a 3D cache (1 KV head per rank) three-way against HF, and the padded LM head of the 50257-entry vocabulary |
| `test_tiny_e2e.py` | The full vLLM pipeline at TP 4 (one KV head per rank, the decode branch of the integration test), TP 2 and TP 1: registration, BF16 load, prefill and decode of 4 generated tokens, on-device greedy sampling, full-vocabulary raw logits against HF teacher forcing |

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending. The run uses the configuration above: one
`trn2.48xlarge`, TP 4, LNC 2, the checkpoint
`ibm-research/moe-7b-1b-active-shared-experts` at
`6194d7218c3e792b939b535f5640f9c32be9b442`, the unit tests, both integration
cases and a `vllm serve` smoke with the Usage command.

On the host CPU (`VLLM_NEURON_CPU_MODE=1`), the unit tests give 66 passed,
0 failed, 0 skipped.

### Exceptions

- **Logit accuracy is validated for the first 16 generated tokens after each
  of two one-sentence prompts.** Longer prompts, generation further into the
  context, and model lengths above 2048 (up to the checkpoint's 4096
  positions) are untested.
- **TP sizes other than 4 are not run on device.** TP 1 and TP 2 run only in
  the CPU tests with a tiny model.
- **LNC 1** is not tested. At LNC 1 the BF16 MoE kernels take their PyTorch
  fallbacks.
- **Sampling.** The tests use on-device greedy sampling (`all_greedy`);
  sampled serving is not tested.
- Trn3, plugin versions other than 0.32.0.1.3.0, prefix caching, chunked or
  segmented prefill, quantized checkpoints, the FP8 KV cache, LoRA,
  speculative decoding and dataset evaluation are not tested.
