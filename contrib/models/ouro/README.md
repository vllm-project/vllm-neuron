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
numerics, the kernels and the per-feature status.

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

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
vLLM calls in every process it starts. It registers two things:

- **The `"ouro"` config type.** transformers does not include Ouro, and the
  checkpoint's own `configuration_ouro.py` loads only with
  `--trust-remote-code`. `src/hf_config.py` registers a local configuration
  class with `AutoConfig`, so vLLM parses the checkpoint config without remote
  code. Do not pass `--trust-remote-code`.
- **The `OuroForCausalLM` architecture.** vLLM 0.32.0 has no Ouro
  implementation. Without this registration it stops with "Model architecture
  OuroForCausalLM was supported in vLLM until v0.26.0, and is not supported
  anymore".

Four settings are specific to this model:

- **BF16.** Serve the BF16 checkpoint with `--dtype bfloat16`. The factory
  rejects quantized checkpoints.
- **A TP degree that divides 16.** The 16 heads, the vocabulary of 49152 and
  the MLP size of 5632 must divide by the TP degree; the model stops at
  construction otherwise. The tested degree is TP 8.
- **LNC 1.** The vLLM Neuron 0.32 default, set explicitly in the commands
  below. `logical_nc_config` takes precedence over `NEURON_LOGICAL_NC_CONFIG`;
  if your environment sets that variable (on Kubernetes the Neuron device
  plugin sets 2 on Trn2 unless the node is configured for LNC 1), set it to 1
  as well.
- **KV memory is 4x a 24-layer model.** At TP 8 one token takes 96 KiB of KV
  cache on each rank, so 4 sequences of 2048 tokens take 0.75 GiB on each
  rank.

### Serve with the OpenAI-compatible server

These are the flags of the tested serve run. `--host 127.0.0.1` keeps the
server local to the host; it listens on port 8000.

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

`--max-num-batched-tokens` equals `--max-model-len`, so every prompt
prefills in one step; the factory stops at startup if a prompt could prefill
in chunks without segmented prefill (see [src/README.md](src/README.md)). The
two bucket lists compile one prefill graph and one decode graph. `all_greedy`
makes every request greedy; sampled requests are not validated for this
model. The first start compiles the graphs; if that takes longer than vLLM's
default engine startup timeout of 600 s, raise `VLLM_ENGINE_READY_TIMEOUT_S`.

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

With the folder installed, `LLM(...)` finds the config type and the
architecture without a registration call. These are the engine settings of
the batch-4 case of the integration test:

```python
from vllm import LLM, SamplingParams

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
import registers the `"ouro"` config type; then call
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
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. The
Exceptions section of the validation report lists what was not tested.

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

The tests do not need the `pip install`: `test/_local_src.py` loads `src/`
by file location under the module name `contrib_ouro_src`. `test/conftest.py`
puts `test/` on `sys.path` for the shared helpers and shuts down the plugin's
`MPExecutor` worker pool at the end of the session. Every contrib folder has a
`test_model.py`, so run one folder per pytest invocation.

transformers does not include Ouro, and the checkpoint's remote code targets
an older transformers, so every test compares against `test/ouro_reference.py`:
an independent torch implementation of the rounding order of the checkpoint's
`modeling_ouro.py` that reads the safetensors weights directly.

### Integration test (Neuron)

Serves the model through vLLM at TP 8 and LNC 1 and validates its logits
against the reference. It needs 8 logical NeuronCores:

```bash
OURO_CHECKPOINT_PATH=/path/to/Ouro-1.4B \
pytest contrib/models/ouro/test/integration/test_model.py -v -s --timeout=7200
```

Without `OURO_CHECKPOINT_PATH` the test downloads the pinned revision. It
runs batch 1 and batch 4 at a maximum model length of 2048 with
`max_num_batched_tokens` 2048, on two short prompts defined in the test (6
and 11 tokens) with 16 generated tokens each and the template's tolerance
map. Ouro uses full attention with default RoPE in every layer (no sliding
window, no ALiBi, no chunked attention), so the test has no long-prompt case.
Besides `result.passed`, it asserts `pp_max_linf_1.5x` and `pp_max_l2_1.5x`
for every prompt: the largest Neuron error against the FP32 reference must
stay below 1.5 times the largest CPU BF16 error against FP32.

The test registers the architecture itself; the engine core and the workers
inherit the registration through the default `fork` start method, so do not
set `VLLM_WORKER_MULTIPROC_METHOD=spawn`.

### Unit tests (CPU mode)

No Neuron hardware is needed. Without `OURO_CHECKPOINT_PATH`, only
`config.json` (1.5 kB) is downloaded and the 6 tests of
`test_checkpoint_cpu.py` skip. The component and end-to-end tests build a
tiny random-weight checkpoint with the Ouro layout (2 layers, 4 loop steps,
sandwich norms, early-exit gate):

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/ouro/test/unit/ -v -s --timeout=3600
```

| File | Tests | Covers |
|---|---|---|
| `test_registration_config.py` | 7 | Plugin registration and the installed package layout; the pinned `config.json` parses without remote code; factory and chunked-prefill guards; vLLM model protocol; KV layer names |
| `test_components_cpu.py` | 16 | Tiny checkpoint: decoder layer, flash and segmented prefill attention and MLP at TP 2; decode attention at TP 2 and 4; padding slots; per-step KV cache writes; early-exit selection (bitwise) and fixed exit step; KV spec, binding and full weight load |
| `test_tiny_e2e.py` | 2 | The full vLLM pipeline at TP 2 with raw full-vocabulary logits against the reference, once with a one-step prefill and once with a 900-token prompt in two 512-token segmented chunks |
| `test_checkpoint_cpu.py` | 6 | Real weights: decoder layer prefill at TP 2, early-exit selection, KV spec at TP 8, full weight load at TP 2 |

`test_tiny_e2e.py` needs at least 240 MiB free in `/dev/shm` (vLLM's TP
worker queues) and skips otherwise; run the container with a larger
`--shm-size` or with `--ipc=host`.

This folder has no module tests; the CPU component tests in `test/unit/`
compare each module with the reference.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

One run on one `trn2.48xlarge` at TP 8 and LNC 1: the unit tests, the
integration test, then the serve command under Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: the pinned revision `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`,
read by the tests from a local snapshot through `OURO_CHECKPOINT_PATH` and by
the server by its Hub id with `--revision`, without `--trust-remote-code`.
The integration test and the server also set `NEURON_LOGICAL_NC_CONFIG=1`,
`VLLM_ENGINE_READY_TIMEOUT_S=7200` and
`NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`. Each worker logged
`Neuron HBM: 0.34 GiB used, 11.66 GiB free (trn2, LNC 1)`. The KV cache
budget gives 12.00 GiB of HBM per logical NeuronCore, 0.33 GiB of model
weights per rank and 3.31 GiB of KV cache per rank, which vLLM reports as
36,160 tokens. TP 8 uses 8 of the 128 logical NeuronCores of the instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (the default `neuron_native` route), with `OURO_CHECKPOINT_PATH` set | 31 passed, 0 failed, 0 skipped (62.88 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, `max_num_batched_tokens` 2,048, 2 prompts of 6 and 11 tokens × 16 greedy tokens | PASSED (379.881 s), per-prompt two-way check 2/2 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (448.852 s), per-prompt two-way check 2/2 |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/ouro` | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server: a 1,708-token prompt (a synthetic list of 52 trade records and a request for a report), `max_tokens` 256, `temperature` 0, `ignore_eos` | passed: 1,708 prompt tokens, prefilled in one step; 256 completion tokens (1,964 of the 2,048 positions), `finish_reason` `length`, 4.6 s |

Every prompt prefilled in one step through `NF.flash_attention`: the prefill
warmup of each integration case and of the server logs
`bucket_size=2048, kv_segment_size=0`. The integration test took 832.16 s for
both cases, including the reference (14.37 s, computed once) and the engine
start of each case, mostly graph compilation (332.41 s and 375.27 s). The
server's engine start took 304.52 s. The long-prompt smoke checks lengths and
the finish reason only; its completion starts
`'\n\nDepot 1: Quito\n- On day 126, the depot weighed 955 units o'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0078 at token 13 | 0.0088 at token 1 | 0.0098 at token 8 | 0.0102 at token 13 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0077 at token 3 | 0.0093 at token 0 | 0.0178 at token 0 | 0.0130 at token 0 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0078 at token 13 (row 0) | 0.0088 at token 1 (row 1) | 0.0098 at token 8 (row 1) | 0.0103 at token 14 (row 0) | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0077 at token 3 | 0.0093 at token 0 | 0.0178 at token 0 | 0.0130 at token 0 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token 0 is the first generated token,
and row is the batch row where the log places the maximum. Every generated
token of every prompt is within every bound (16 per prompt in `[1-2048]`, 64
in `[4-2048]`). In `[4-2048]` prompt 2 has the same maxima in all 4 rows; for
prompt 1, K5 and K50 are the same in all 4 rows, row 1 has the `[1-2048]`
K1000 and All maxima, and rows 0, 2 and 3 have 0.0094 and 0.0103. The FP32 reference continues the prompts with
`' blue. The sky is blue. The sky is blue. The sky is blue'` and
`'\n\nThe printing press was invented by Johannes Gutenberg in the mid-15'`.

Both cases meet `result.passed` on the per-prompt two-way check; the
aggregate σ-ratio, 0.5913 (`[1-2048]`) and 0.5840 (`[4-2048]`), is also
≤ 1.0. `agg_bc` is FAIL in both: the cross-prompt Bhattacharyya coefficient
of the errors is below 0.99 at 15 of the 16 generated tokens (lowest 0.8532,
at token 0).

Error against the FP32 reference (max over the 16 generated tokens; batch row
0 for `[4-2048]`, the only row the log prints):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0102 | 0.0071 | 0.70x | 0.0107 | 0.0108 | 1.01x |
| `[1-2048]` | 2/2 | 0.0118 | 0.0053 | 0.45x | 0.0161 | 0.0079 | 0.49x |
| `[4-2048]` | 1/2 | 0.0102 | 0.0061 | 0.60x | 0.0107 | 0.0102 | 0.95x |
| `[4-2048]` | 2/2 | 0.0118 | 0.0053 | 0.45x | 0.0161 | 0.0079 | 0.49x |

The asserted checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` (maxima over
every row and token) are 2/2 in both cases. Per token, the largest ratios are
1.27x (L-inf) and 1.42x (L2), both at prompt 1, token 14, in `[1-2048]`; the
informational per-token checks (`pp_tok_*_1.5x`, `pp_tok_*_2.0x`) are 2/2 in
both cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
one request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output. First 60 characters of each output as a Python string literal:

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.\n\n## Step 1: Identify the capital of France\nThe capit'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return "Input should be a positive i'` |

### Exceptions

- **Tested configuration only.** TP 8 at LNC 1 on Trn2 with vLLM Neuron
  0.32.0.1.3.0. Other TP sizes on Neuron (TP 2 and 4 run only in the CPU
  tests), LNC 2 and Trn3 are untested.
- **Context.** Logits are checked for the first 16 generated tokens of the
  two short prompts (sequences of at most 27 tokens) at batch 1 and 4. The
  long-prompt smoke reaches 1,964 positions without a reference check.
  Prompts longer than 1,708 tokens and every context above 2,048 tokens (the
  checkpoint allows 65536) are untested.
- **Segmented (chunked) prefill** runs only in the CPU tests; every prompt of
  the device run prefilled in one step.
- **Not validated:** prefix caching, asynchronous scheduling, non-greedy
  sampling, the FP8 KV cache, prompt embeddings, a fixed `early_exit_step` on
  Neuron (the checkpoint uses the threshold exit), LoRA and pipeline
  parallelism.
- **Not supported:** quantized checkpoints, RoPE scaling, sliding-window
  attention and tied embeddings (the factory rejects them), and speculative
  decoding (the model stops with an error).
- **Offline example not run as written.** The `[4-2048]` case builds
  `LLM(...)` with the same engine arguments plus its logit arguments, from a
  local copy of the pinned revision. The `curl` body was sent from Python.
- **No dataset evaluation** (for example GSM8K or MMLU) **and no performance
  figures.**
- **No other checkpoint** of the architecture was run.
