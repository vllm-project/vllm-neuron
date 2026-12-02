# Ouro (Text)

[Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) is a looped
(Universal Transformer) decoder-only language model. One stack of 24 decoder
layers (hidden size 2048, 16 attention heads of size 128 with 16 KV heads,
SwiGLU MLP of size 5632, default RoPE) runs 4 times with shared weights. Each
decoder layer has two extra "sandwich" RMSNorms, and an early-exit gate after
each loop step selects the hidden state that the language-model head uses.
Each loop step keeps its own KV cache, so the model has 96 KV cache layers.
The checkpoint is licensed Apache-2.0.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, from the BF16 checkpoint with tensor parallelism. See
[src/README.md](src/README.md) for the architecture, the KV cache layout, the
numerics and the kernels.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/ouro
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`). vLLM
calls it in every process it starts (the API server, the engine core and each
tensor-parallel worker), and it registers two things:

- **The `"ouro"` config type.** transformers does not include Ouro, and the
  checkpoint's own `configuration_ouro.py` loads only with
  `--trust-remote-code`. `src/hf_config.py` gives a local configuration class
  and registers it with `AutoConfig`, so vLLM parses the checkpoint config
  without remote code. Do not pass `--trust-remote-code`.
- **The `OuroForCausalLM` architecture.** vLLM 0.32.0 has no Ouro
  implementation. Without this registration it stops with "Model architecture
  OuroForCausalLM was supported in vLLM until v0.26.0, and is not supported
  anymore".

`pip uninstall vllm-neuron-contrib-ouro` removes both registrations.

Four settings are specific to this model:

- **BF16.** The tests run the BF16 checkpoint with `--dtype bfloat16`. The
  factory rejects quantized checkpoints.
- **Use a TP degree that divides 16.** The 16 heads, the vocabulary of 49152
  and the MLP size of 5632 must divide by the TP degree; the model stops at
  construction otherwise. The device configuration uses TP 8.
- **LNC 1.** TP 8 at LNC 1 (the vLLM Neuron 0.32 default, set explicitly in
  the command below) uses 8 of the 128 logical NeuronCores of a
  `trn2.48xlarge`, which at LNC 1 are 8 physical NeuronCores with 12 GiB of
  HBM per rank. A rank holds about 0.4 GB of weights. `logical_nc_config`
  takes precedence over `NEURON_LOGICAL_NC_CONFIG`; if your environment sets
  that variable (on Kubernetes the Neuron device plugin sets 2 on Trn2 unless
  the node is configured for LNC 1), set it to 1 as well.
- **KV memory is 4x a 24-layer model.** Each of the 4 loop steps writes its
  own KV cache. At TP 8 one token takes 96 KiB of KV cache on each rank, so
  4 sequences of 2048 tokens take 0.75 GiB on each rank.

### Serve with the OpenAI-compatible server

These are the flags of the device configuration: a maximum model length of
2048 tokens and up to 4 sequences. `--host 127.0.0.1` keeps the server local
to the host; it listens on port 8000.

```bash
vllm serve ByteDance/Ouro-1.4B \
    --host 127.0.0.1 \
    --revision 574fa66cb8bf5abdc979642d01cf2b79b16bfab1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

These are the engine settings of the batch-4 case of the integration test.
`--max-num-batched-tokens` equals `--max-model-len`, so every prompt
prefills in one step. The two
bucket lists compile one prefill graph and one decode graph instead of a
power-of-two ladder of each. The factory stops at startup if a prompt would
prefill in chunks without segmented prefill (see
[src/README.md](src/README.md)). `all_greedy` makes every request greedy;
remove it to serve sampled requests, a path that is not validated for this
model. `--no-async-scheduling` matches the integration test, which needs it
because the async path returns before it computes logprobs. The first start
compiles the graphs; if that takes longer than vLLM's default engine startup
timeout of 600 s, raise `VLLM_ENGINE_READY_TIMEOUT_S`.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "ByteDance/Ouro-1.4B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With `pip install -e contrib/models/ouro` the config type and the
# architecture are registered in every vLLM process; no registration call is
# needed here. These are the engine settings of the batch-4 case of the
# integration test.
llm = LLM(
    model="ByteDance/Ouro-1.4B",
    revision="574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
    tensor_parallel_size=8,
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
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application and import it before
you build `LLM(...)` (option 1 in [contrib/README.md](../../README.md)). The
import registers the `"ouro"` config type; then register the factory:
`ModelRegistry.register_model("OuroForCausalLM", OuroForCausalLM)`. The engine
core and the TP workers inherit both registrations only under the default
`fork` start method, so leave `VLLM_WORKER_MULTIPROC_METHOD` unset.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True`; `test/unit/test_tiny_e2e.py` shows a complete CPU-mode
configuration.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Device results pending (TP 8, LNC 1) | Not tested  |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known to be broken.

| Feature | Status |
|---|---|
| BF16 checkpoint | Tested with BF16 only. Quantized checkpoints are rejected by the factory |
| Tensor parallelism | TP 8 at LNC 1 in the device configuration; TP 2 and 4 in the CPU tests (TP 8 for the CPU KV spec check); other TP degrees not validated on device |
| Context length | Maximum model length 2048 in the device configuration. The integration test validates the logits of two short prompts (see [Integration test](#integration-test-neuron)), and the serve smoke runs one prompt of up to 1728 tokens with 256 generated tokens (device results pending). Longer prompts, and every context above 2048 tokens (the checkpoint allows 65536), are untested |
| Batch size | 1 and 4 in the device configuration; larger batches not validated |
| Chunked (segmented) prefill | Implemented. Covered by the CPU tests only (512-token chunks and segments in the CPU end-to-end test, 64-token segments in the component tests); not tested on device. Chunked prefill without segmented prefill is rejected by the factory |
| Early exit | Threshold exit (`early_exit_threshold`; the checkpoint uses 1.0). A fixed `early_exit_step` is implemented and covered by a CPU unit test only |
| Prefix caching | Not validated (every test disables it) |
| Sampled (non-greedy) requests | Not validated (every test decodes greedily) |
| FP8 KV cache, prompt embeddings | Implemented, not tested |
| RoPE scaling, sliding-window attention | Not supported (rejected by the factory) |
| Speculative decoding | Not supported (the model stops with an error) |
| Performance | Not measured |

## Example Checkpoints

- <https://huggingface.co/ByteDance/Ouro-1.4B> (Apache-2.0). The tests pin
  revision `574fa66cb8bf5abdc979642d01cf2b79b16bfab1` and check its identity
  (`config.json` fields and the `model.safetensors` size). Set
  `OURO_CHECKPOINT_PATH` to a local copy to skip the download.

Other Ouro checkpoints with the same layout (BF16, `model_type: "ouro"`, full
attention, default RoPE, untied LM head) should load, but none was run. The
factory rejects quantized checkpoints, RoPE scaling, sliding-window layers,
an activation other than SiLU, tied embeddings and `total_ut_steps` below 1.

## Testing

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_ouro_src`, so the tests do not need the `pip install`.
`test/conftest.py` puts `test/` on `sys.path` (for `_local_src.py`, the
shared helpers `ouro_test_utils.py` and `ouro_component_checks.py`, and the
independent reference `ouro_reference.py`) and shuts down the plugin's
`MPExecutor` worker pool at the end of the session. Every contrib folder has
a `test_model.py`, so run one folder per pytest invocation.

The reference (`test/ouro_reference.py`) is an independent torch
implementation of the rounding order of the checkpoint's `modeling_ouro.py`
that reads the safetensors weights directly. transformers does not include
Ouro, and the checkpoint's remote code targets an older transformers, so
every test compares against this reference.

### Unit tests (CPU mode)

No Neuron hardware is needed. Without `OURO_CHECKPOINT_PATH`, only
`config.json` (1.5 kB) is downloaded. The component and end-to-end tests
build a tiny random-weight checkpoint with the Ouro layout (2 layers, 4 loop
steps, sandwich norms, early-exit gate) in a temporary directory:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/ouro/test/unit/ -v -s --timeout=3600
```

| File | Tests | Covers |
|---|---|---|
| `test_registration_config.py` | 7 | `register()` registers the `"ouro"` config type and the architecture; the installed package layout resolves and passes vLLM's model inspection; the pinned `config.json` parses without remote code (transformers and vLLM); factory guards; the chunked-prefill guard; vLLM model protocol; KV layer names |
| `test_components_cpu.py` | 16 | Tiny checkpoint: decoder layer prefill at TP 2; flash and segmented attention prefill at TP 2; decode attention at TP 2 and TP 4; padding slots (-1) in prefill and decode; MLP prefill and decode; each attention check also verifies the KV cache writes and that the caches of the other loop steps stay zero; early-exit selection bitwise equal to the reference; fixed exit step; KV spec, binding and full weight load |
| `test_tiny_e2e.py` | 2 | The full vLLM pipeline at TP 2: config parse, load, prefill and decode of 8 generated tokens, on-device greedy sampling, full-vocabulary raw logits against the reference with teacher forcing; once with a one-step prefill and once with a 900-token prompt in two 512-token segmented chunks |
| `test_checkpoint_cpu.py` | 6 | Tests with the real weights (skipped unless `OURO_CHECKPOINT_PATH` is set): decoder layer prefill at TP 2, early-exit selection with the real gate, KV spec at TP 8, full weight load at TP 2 |

`test_tiny_e2e.py` needs at least 240 MiB free in `/dev/shm` (vLLM's TP
worker queues) and skips otherwise; run the container with a larger
`--shm-size` or with `--ipc=host`.

In the vLLM Neuron 0.32.0.1.3.0 DLC in CPU mode, the unit tests gave 31
passed, 0 failed with `OURO_CHECKPOINT_PATH` set, and 25 passed, 6 skipped
without it.

### Optional: module tests

This folder has no module tests. The CPU component tests in `test/unit/`
compare each module with the reference.

### Integration test (Neuron)

Serves the model through vLLM at TP 8 and LNC 1 on one `trn2.48xlarge` and
validates its logits against the reference:

- batch 1 and batch 4, at a maximum model length of 2048 tokens with
  `max_num_batched_tokens` 2048, so each prompt prefills in one step;
- two short prompts defined in the test, of 27 and 24 tokens with the
  checkpoint's tokenizer. Ouro uses full attention with default RoPE in every
  layer (no sliding window, no ALiBi, no chunked attention), so the test has
  no long-prompt case;
- 16 generated tokens per prompt and the template's tolerance map
  (0.03/0.05/0.08/0.09, atol 1e-5). The test asserts `result.passed` and the
  per-prompt checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` (2/2 prompts)
  against the CPU BF16 reference.

The reference runs on the host CPU in FP32 and in BF16; the second case
reads the cached reference logits. The test needs 8 logical NeuronCores:

```bash
OURO_CHECKPOINT_PATH=/path/to/Ouro-1.4B \
pytest contrib/models/ouro/test/integration/test_model.py -v -s --timeout=7200
```

Without `OURO_CHECKPOINT_PATH` the test downloads the pinned revision. The
test registers the architecture itself, from the test process; the engine
core and the workers inherit the registration through the default `fork`
start method, so do not set `VLLM_WORKER_MULTIPROC_METHOD=spawn`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending: the integration test above (`test_model_accuracy[1-2048]`
and `test_model_accuracy[4-2048]`), the CPU unit tests, a `vllm serve` smoke
with the command in [Usage](#serve-with-the-openai-compatible-server) (three
short `/v1/completions` requests, `max_tokens` 32, `temperature` 0), and one
`vllm serve` request with a prompt of up to 1728 tokens and 256 generated
tokens.

### Exceptions

- TP degrees other than 8 on device, LNC 2, Trn3 and other vLLM Neuron
  versions are not tested.
- Batch sizes other than 1 and 4 are not tested on device. Logit validation
  covers only the two short prompts; the long serve request has no logit
  check. Prompts longer than 1728 tokens and every context above 2048 tokens
  (the checkpoint allows 65536) are untested.
- Chunked (segmented) prefill runs only in the CPU tests; it is not tested on
  device.
- Prefix caching, sampled (non-greedy) requests, the FP8 KV cache, prompt
  embeddings, a fixed `early_exit_step` on device, LoRA, quantized
  checkpoints and dataset evaluation are not tested. Speculative decoding is
  not supported.
