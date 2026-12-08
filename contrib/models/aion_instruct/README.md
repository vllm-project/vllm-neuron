# Aion Instruct (Aion-1.0-Instruct-2.3B)

Serve Aion Instruct
([`microsoft/Aion-1.0-Instruct-2.3B`](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B),
architecture `AionInstructForCausalLM`) with vLLM on AWS Trainium2 through
the `vllm-neuron` plugin, in BF16. The decoder has 28 layers with hybrid
attention: 21 sliding-window layers (a 2,048-token window, default RoPE) and
7 full-attention layers (YaRN RoPE), a per-head QK norm and a tied LM head.
The implementation is in `src/`, and `src/README.md` describes the
architecture, the kernel paths and the status of each feature.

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
pip install -e contrib/models/aion_instruct
```

The install makes `src/` importable as the `aion_instruct_neuron` package and
adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers, in
every vLLM process, the config class of the `aion_instruct` model type with
transformers' `AutoConfig` and `AionInstructForCausalLM` with vLLM's
`ModelRegistry`. `vllm serve` and `LLM(...)` then find the architecture with
no other setup.

transformers 5.17.0 has no `aion_instruct` model type, and the checkpoint
ships its own configuration and modeling code. With this package installed,
vLLM reads `config.json` with the config class of `src/hf_config.py` and runs
the model of `src/model.py`, so the commands below do not pass
`--trust-remote-code` and do not run the code files of the checkpoint.
`pip uninstall vllm-neuron-contrib-aion-instruct` removes the registration.

The tested configuration is tensor parallelism 8 at LNC 1 on one
`trn2.48xlarge`: 8 of its 128 physical NeuronCores, with 12 GiB of HBM each,
and 3 Q heads, 1 KV head and 0.63 GiB of BF16 weights on each rank. LNC 1 is
the default of vLLM Neuron 0.32.0.1.3.0; the commands set it with the
top-level `"logical_nc_config": 1` key of `--additional-config` so that an
inherited `NEURON_LOGICAL_NC_CONFIG` does not change it.

### Serve with the OpenAI-compatible server

The integration test uses these timeouts for the first, compiling start
unless they are already set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=3600 NEURON_LIBTORCH_COMPILATION_TIMEOUT=1800 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
```

```bash
vllm serve microsoft/Aion-1.0-Instruct-2.3B \
    --revision c29e95f3e7ad3df7f539aba7c362d3f654091563 \
    --host 127.0.0.1 \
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
8000. The other flags:

- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the default branch, so
  to serve the weights of the pinned revision after the default branch moves,
  download that revision and pass its local directory as the model.
- `--max-model-len 4096` is the tested model length. The config allows
  32,768 positions; longer model lengths are untested.
- `--max-num-batched-tokens 4096` equals the model length, so every prompt
  prefills in one step and segmented prefill stays off. The factory refuses a
  smaller value while segmented prefill is off. The two bucket lists compile
  one prefill graph (4096 tokens) and one decode graph (4 sequences).
- `--no-enable-prefix-caching`: vLLM Neuron needs segmented prefill for prefix
  caching. `--no-async-scheduling` and `all_greedy` match the integration
  test; with `all_greedy` every request samples greedily.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "microsoft/Aion-1.0-Instruct-2.3B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the three timeouts above for the first, compiling run):

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="microsoft/Aion-1.0-Instruct-2.3B",
    revision="c29e95f3e7ad3df7f539aba7c362d3f654091563",
    dtype="bfloat16",
    tensor_parallel_size=8,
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

Without the install, copy `src/` into your application as a package, then call
its `register_hf_config()` (`hf_config.py`) and
`ModelRegistry.register_model("AionInstructForCausalLM",
AionInstructForCausalLM)` before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). That registration reaches vLLM's
engine-core and worker processes only through the default `fork` start
method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Device results pending (TP 8, LNC 1, one `trn2.48xlarge`) | Not tested |

The code in this folder has run on 0.32.0.1.3.0 only; everything outside the
tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B/tree/c29e95f3e7ad3df7f539aba7c362d3f654091563>
  at revision `c29e95f3e7ad3df7f539aba7c362d3f654091563`, the revision that
  the tests and the commands above pin (BF16, one safetensors file, about
  4.6 GB, MIT license).

Other `AionInstructForCausalLM` checkpoints are untested.

The config (`src/config.py`) and the factory (`src/factory.py`) raise a
`ValueError` for a dtype or quantization other than BF16 (including a
`quantization_config` and `--kv-cache-dtype`), a `hidden_act` other than
`silu`, attention bias, a RoPE type other than `yarn` or `default` on the
full layers or other than `default` on the sliding layers, a partial rotary
factor, an unknown or wrong-length `layer_types`, sliding layers without a
`sliding_window`, and a `max_num_batched_tokens` below `max_model_len` with
segmented prefill off. The model refuses a TP size that does not divide the
24 Q heads or the 8192 MLP columns, that is neither a divisor nor a multiple
of the 8 KV heads, or that splits a group of Q heads across ranks. That
leaves TP 1, 2, 4 and 8.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from
`AION_INSTRUCT_CHECKPOINT_PATH` (a local snapshot of the pinned revision), or
downloads the pinned revision from the Hub (about 4.6 GB).

```bash
AION_INSTRUCT_CHECKPOINT_PATH=/path/to/Aion-1.0-Instruct-2.3B VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/aion_instruct/test/integration/test_model.py \
    -v -s --timeout=10800 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-4096]` and
`test_model_accuracy[4-4096]`: batch 1 and batch 4 (each prompt in all 4
rows) at a 4096-token model length, with three prompts: `"The color of the
sky is"`, `"A short summary of the history of the printing press:"`, and a
long prompt of 2,688 to 2,944 tokens built in the test file (a ledger of seed
packets with a question about its first entries). The long prompt crosses the
2,048-token window of the sliding layers in prefill and in every decode step,
and its answer is reachable only through the full-attention layers.

The test decodes 16 greedy tokens per prompt and compares the raw logits with
FP32 and BF16 passes of the checkpoint's own `AionInstructForCausalLM`
(`modeling_aion_instruct.py` of the pinned revision, loaded with
`trust_remote_code` for the reference only) on the host CPU through
`multi_prompt_logit_validation`, with the template's BF16 tolerance map (top-K
bounds 0.03, 0.05, 0.08 and 0.09 for K=5, 50, 1000 and all; argmax bound
1e-5). It asserts `result.passed`: every prompt passes the two-way check, or
the aggregate σ-ratio is at most 1.0, or the aggregate Bhattacharyya check
passes. It requests the logits of all 200,029 ids that the model scores (the
tokenizer's `vocab_size` is 200,019), and it ignores EOS so that vLLM decodes
16 tokens, as the reference does.

The test registers the config class and the factory itself, so it needs no
`pip install`. vLLM's engine-core and worker processes inherit that
registration only through the default `fork` start method, so the test stops
early when `VLLM_WORKER_MULTIPROC_METHOD` names another method. Collect one
contrib model folder per pytest invocation, or pass `--import-mode=importlib`.
`--timeout` comes from the `pytest-timeout` plugin.

### Unit tests (CPU mode)

The unit tests need no Neuron hardware and no weight download. They read
`config.json`, `configuration_aion_instruct.py` and the safetensors header of
the pinned revision from `AION_INSTRUCT_CHECKPOINT_PATH`, or from the Hub.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/aion_instruct/test/unit -v
```

- `test_registration.py` (5 tests): the entry point, `register()`, the
  `AutoConfig` registration, vLLM's view of the factory as a text model, and
  the pinned revision.
- `test_config.py` (21 tests): the config class against the checkpoint's
  configuration code (read as text, not run), config parsing and refusals,
  and the factory checks.
- `test_weight_mapping.py` (5 tests): mapping coverage against the
  safetensors header, the TP 8 loaders, the vocabulary padding and the pad
  logits, and `load_weights` on a tiny checkpoint.
- `test_components.py` (12 tests): YaRN, the RoPE of each layer type and
  RMSNorm against transformers; a sliding and a full decoder layer against
  the reference; the prefill KV write of padding slots; the MLP chunks.
- `test_tiny_e2e.py` (3 tests): the full vLLM pipeline at TP 2 and LNC 1 on a
  tiny checkpoint with a 256-token window (single-step prefill, two-step
  segmented prefill and a batch of two, each with decode), checked against
  the reference.
- `test_reference.py` (4 tests): the reference of the unit tests against the
  transformers Qwen3 model and its RoPE for each layer type. Two of the
  tests run only with `AION_INSTRUCT_CHECKPOINT_PATH` set: they compare the
  reference with the checkpoint's own classes and run the golden path of the
  integration test on a tiny checkpoint with the checkpoint's code.

The reference of the unit tests (`test/aion_instruct_reference.py`) is the
transformers Qwen3 decoder with one RoPE for each layer type, which is the
layout of the checkpoint's `modeling_aion_instruct.py`.
`test/_local_src.py` loads `src/` by file location (module name
`contrib_aion_instruct_src`), so the tests need neither the repository root
on `sys.path` nor the install. `test/aion_instruct_test_utils.py` holds the
pinned revision and the checkpoint resolution, `test/aion_instruct_tiny.py`
writes the tiny checkpoint, and `test/conftest.py` shuts down the plugin's
`MPExecutor` worker pool at the end of the session. There is no
`test/module/`; the per-component comparisons are in
`test/unit/test_components.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending. This section will report, from one `trn2.48xlarge`
with the 0.32.0.1.3.0 Deep Learning Container at TP 8 and LNC 1: the
environment (image, instance, LNC, TP and the versions of vLLM, vllm-neuron,
torch, transformers and neuronx-cc), the unit test counts, both cases of the
integration test with the per-prompt logit validation table and the
per-prompt errors against FP32, and a `vllm serve` smoke run of the command
above (`/v1/completions`, `temperature` 0, `max_tokens` 32, the prompts
`The capital of France is`, `1, 2, 3, 4, 5,` and `def fibonacci(n):`), plus
one serve request with a prompt of about 2,800 tokens and 1,024 generated
tokens, which checks only that the request completes with 1,024 tokens.

### Exceptions

- **Parallelism and hardware.** Only TP 8 at LNC 1 on Trn2 runs on device. Other TP sizes
  (TP 2 only in CPU tests), LNC 2, multi-node, Trn3 and other vLLM Neuron versions are untested.
- **Context length.** Logits are validated up to 2,960 positions at a 4096-token
  `max_model_len`; other model lengths (the config allows 32,768) are untested.
- **Prefill and caching.** Every device run prefills each prompt in one step; chunked and
  segmented prefill run only in the CPU tests. Prefix caching is untested.
- **Features.** BF16 weights and KV cache only (no quantization, no FP8 KV cache); no LoRA.
  Speculative decoding, non-greedy sampling and async scheduling are untested.
- **No dataset evaluation and no performance figures.** Batch sizes other than 1 and 4, the
  chat template and the offline `LLM(...)` example as written are untested.
