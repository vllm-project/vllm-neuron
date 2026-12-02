# Contrib Model: SmolVLM text decoder (SmolVLM2-2.2B-Instruct)

[SmolVLM2-2.2B-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct)
is a 2.2B-parameter vision-language model (`SmolVLMForConditionalGeneration`,
`model_type` `smolvlm`): a SigLIP vision encoder and a pixel-shuffle connector
in front of a Llama text decoder with 24 layers, hidden size 2048, 32 query
heads and 32 KV heads of size 64, a SiLU MLP of size 8192, the default RoPE
with theta 130000 and a 49280-token vocabulary with a separate LM head. The
checkpoint stores FP32 weights.

This folder serves the **text decoder** of the checkpoint with vLLM on AWS
Trainium2 through the `vllm-neuron` plugin, in BF16 with tensor parallelism,
for **text prompts only**. The vision encoder and the connector are not
implemented, so image inputs are not supported. See
[src/README.md](src/README.md) for the architecture and the per-feature
status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below states
> what the tests cover, and the validation report records their results.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/smolvlm
```

The install makes `src/` importable as the `smolvlm_neuron` package and adds a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`SmolVLMForConditionalGeneration` in every vLLM process (the API server, the
engine core and each tensor-parallel worker), so `vllm serve` and `LLM(...)`
find it with no other setup. vLLM ships its own
`SmolVLMForConditionalGeneration`, which accepts image inputs; this
registration replaces it with the Neuron text decoder while the package is
installed. The Neuron class declares no multimodal support, so vLLM serves
the checkpoint as a text generation model, and the vision weights of the
checkpoint are not loaded. `pip uninstall vllm-neuron-contrib-smolvlm`
removes the registration.

Three settings are specific to this model:

- **Serve in BF16.** Pass `--dtype bfloat16`. The checkpoint stores FP32
  weights; the implementation supports only the BF16 served dtype (the
  factory rejects others) and casts each weight when it loads it.
- **Use a TP degree that divides the 32 heads, the intermediate size of 8192
  and the 49280-token vocabulary.** The device test uses TP 16 (2 query heads
  and 2 KV heads on each rank).
- **Prefill every prompt in one step, as the tested setup does.** The
  commands below set `--max-num-batched-tokens` equal to `--max-model-len`.
  A smaller token budget splits a long prompt into several prefill steps,
  which needs the plugin's segmented prefill (a budget of 512, 1024, 2048,
  4096 or 8192, or `kv_segment_size_buckets`); that path is not tested, and
  the factory rejects the other chunked configurations (see
  [src/README.md](src/README.md#prefill-attention)).

### Serve with the OpenAI-compatible server

```bash
vllm serve HuggingFaceTB/SmolVLM2-2.2B-Instruct \
    --revision be92141c8d0ceb98596a923c308ac2bbb4a7c466 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

`--host 127.0.0.1` keeps the server local to the host; it listens on port
8000. This is the configuration of the batch-4 case of the integration test:
a 2048-token model length, one prefill step of up to 2048 tokens per prompt,
and up to 4 sequences in a decode step.

- **LNC.** `"logical_nc_config": 1` selects LNC 1, the default of vLLM Neuron
  0.32.0.1.3.0. It is set explicitly so that a `NEURON_LOGICAL_NC_CONFIG`
  from the environment does not change it (on Kubernetes the Neuron device
  plugin sets 2). At LNC 1, TP 16 uses 16 of the 128 logical NeuronCores of a
  `trn2.48xlarge` (16 physical cores), with 12 GiB of HBM per rank; the BF16
  text-decoder weights take about 0.23 GB per rank.
- **Prefill.** `--max-num-batched-tokens 2048` equals the model length, so
  every prompt prefills in one step, without segmented prefill.
- **Buckets.** The two bucket lists compile one prefill graph and one decode
  graph instead of a ladder of each.
- **Context.** The logit test validates two one-sentence prompts at this
  2048-token model length. Longer prompts, and longer model lengths up to
  the checkpoint's 8192 positions, are untested.
- **Sampling.** `all_greedy` makes every request greedy; remove it (and
  `--no-async-scheduling`) to serve sampled requests, a path that was not run
  for this model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
        "prompt": "The color of the sky is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With `pip install -e contrib/models/smolvlm` the architecture is registered
# in every vLLM process; no registration call is needed here.
llm = LLM(
    model="HuggingFaceTB/SmolVLM2-2.2B-Instruct",
    revision="be92141c8d0ceb98596a923c308ac2bbb4a7c466",
    tensor_parallel_size=16,
    dtype="bfloat16",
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
outputs = llm.generate(["The color of the sky is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, register the factory from your script before you build
`LLM(...)` (option 1 in [contrib/README.md](../../README.md)), with `src/`
copied into your application:
`ModelRegistry.register_model("SmolVLMForConditionalGeneration", SmolVLMForConditionalGeneration)`.
The engine core and the TP workers inherit that registration only under the
default `fork` start method, so leave `VLLM_WORKER_MULTIPROC_METHOD` unset.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True`; `test/unit/test_smolvlm_tiny_e2e.py` shows a complete
CPU-mode configuration.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | TP 16, LNC 1: device results pending, see the [validation report](#validation-report) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

| Feature | Status |
|---|---|
| Text prompts, FP32 checkpoint, BF16 serving | Supported (other served dtypes are rejected by the factory) |
| Image input | Not supported (the vision encoder and the connector are not implemented) |
| Tensor parallelism | TP 16 at LNC 1 (integration test). The decode branch of TP 16 (2 KV heads per rank) is CPU-tested with a tiny model at TP 2. No test in this folder runs a TP other than 16 on device |
| Context length | 2048-token model length with two one-sentence prompts; the integration test validates the logits of the first 16 generated tokens of each. Longer prompts and model lengths above 2048 (the checkpoint has 8192 positions) are untested |
| Batch size | 1 and 4 (integration test) |
| Prefill | Full prefill, one step per prompt (integration test). Segmented prefill (a token budget below the model length) is untested. Chunked prefill without segmented prefill is rejected by the factory |
| Prefix caching | Not validated (every test disables prefix caching) |
| Speculative decoding, quantized checkpoints, FP8 KV cache, data parallelism | Not tested |

## Example Checkpoints

- <https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct> (Apache 2.0) —
  the tests pin revision `be92141c8d0ceb98596a923c308ac2bbb4a7c466`.

Other `SmolVLMForConditionalGeneration` checkpoints are untested. The factory
and the config reject, when the model is built:

- a served dtype other than BF16, and a quantization other than `bf16`;
- a text decoder with a RoPE type other than the default (for example
  `llama3` RoPE scaling);
- attention or MLP bias;
- an activation other than `silu`;
- a TP degree that does not divide the heads, the intermediate size or the
  vocabulary;
- `--max-num-batched-tokens` below `--max-model-len` without segmented
  prefill.

## Testing

The integration test serves the model through vLLM at TP 16 and LNC 1 on one
`trn2.48xlarge` and validates its logits against a HuggingFace reference:
batch 1 and batch 4, a 2048-token model length, the two one-sentence prompts
defined in the test file (text only), 16 generated tokens per prompt and the
template's tolerance map. The reference is the built-in transformers
`SmolVLMForConditionalGeneration` on text input. The test asserts only
`result.passed`, which is true when every prompt passes the two-way check
against the CPU BF16 reference, or the aggregate σ-ratio is at most 1.0, or
the aggregate Bhattacharyya check passes. The test needs 16 logical
NeuronCores, and the HF reference runs the model on the host CPU in FP32 and
BF16:

```bash
SMOLVLM_CHECKPOINT_PATH=/path/to/SmolVLM2-2.2B-Instruct \
VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/smolvlm/test/integration/test_model.py -v -s --timeout=7200
```

Without `SMOLVLM_CHECKPOINT_PATH` the test downloads the pinned revision.

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, and the test fails early when `VLLM_WORKER_MULTIPROC_METHOD`
selects another start method.

Every contrib folder has a `test/integration/test_model.py`, so run the tests
of one model folder per pytest invocation, or pass `--import-mode=importlib`.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_smolvlm_src`, so no test needs the repository root on `sys.path`.
`test/conftest.py` puts the `test/` directory on `sys.path`, and shuts down
the plugin's `MPExecutor` worker pool at the end of the session; without that
pytest prints its summary and then does not exit.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint download are needed. The tests read the
pinned `config.json` from `test/smolvlm_test_utils.py` and build a tiny
random-weight SmolVLM checkpoint with the SmolVLM2 text layout in a temporary
directory:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/smolvlm/test/unit/ -v -s --timeout=1800
```

| File | Covers |
|---|---|
| `test_smolvlm_config.py` | Plugin entry point and vLLM model protocol (text generation, no multimodal support), the pinned revision in the tests and READMEs, config parse (transformers 5 `rope_parameters`, raw `config.json`, plain dict), factory guards (quantization, RoPE type, bias, activation, served dtype, chunked prefill without segmented prefill), RoPE against the HF Llama RoPE, weight-map coverage against the HF model and a saved checkpoint (the vision keys are not read), TP 16 head split and the weight-loader shards on each TP 16 rank |
| `test_smolvlm_tiny_e2e.py` | The full vLLM pipeline at TP 2 (2 KV heads per rank, the decode branch of TP 16): registration, FP32-to-BF16 load that skips the vision weights, prefill with padding slots, 8 decode steps across a KV block boundary, on-device greedy sampling, full-vocabulary raw logits against HF teacher forcing |

The tiny end-to-end test starts vLLM worker processes, whose message queues
reserve a few hundred MiB of `/dev/shm`. It skips itself when less than
512 MiB is free; run it on a host or in a container with a larger `/dev/shm`
(for example `docker run --shm-size=1g`).

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending. The run uses the configuration above: one
`trn2.48xlarge`, TP 16, LNC 1, the checkpoint
`HuggingFaceTB/SmolVLM2-2.2B-Instruct` at
`be92141c8d0ceb98596a923c308ac2bbb4a7c466`, the unit tests, both integration
cases and a `vllm serve` smoke with the Usage command.

On the host CPU (`VLLM_NEURON_CPU_MODE=1`), the unit tests give 16 passed,
0 failed, 0 skipped.

### Exceptions

- **Text only.** The vision encoder and the connector are not implemented,
  and no test sends an image. vLLM's own class for this architecture accepts
  images; the class this folder registers does not.
- **Logit accuracy is validated for the first 16 generated tokens after each
  of two one-sentence prompts.** Longer prompts, generation further into the
  context, and model lengths above 2048 (up to the checkpoint's 8192
  positions) are untested.
- **TP sizes other than 16 are not run on device.** The TP 16 decode branch
  is CPU-tested at TP 2 with a tiny model only.
- **Sampling.** The tests use on-device greedy sampling (`all_greedy`);
  sampled serving is not tested.
- LNC 2, Trn3, plugin versions other than 0.32.0.1.3.0, prefix caching,
  chunked or segmented prefill, quantized checkpoints, the FP8 KV cache,
  LoRA, speculative decoding and dataset evaluation are not tested.
