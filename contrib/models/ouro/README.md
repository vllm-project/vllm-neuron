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
  HBM per rank. In the validation run, each rank held 0.33 GiB of model
  weights. `logical_nc_config`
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
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known to be broken.

| Feature | Status |
|---|---|
| BF16 checkpoint | Tested with BF16 only. Quantized checkpoints are rejected by the factory |
| Tensor parallelism | TP 8 at LNC 1 in the device configuration; TP 2 and 4 in the CPU tests (TP 8 for the CPU KV spec check); other TP degrees not validated on device |
| Context length | Maximum model length 2048 in the device configuration. The integration test validates the logits of two short prompts (6 and 11 tokens, 16 generated tokens each; see [Integration test](#integration-test-neuron)), and the long-prompt serve smoke ran one 1,708-token prompt with 256 generated tokens (1,964 of the 2,048 positions) without a logit check. Longer prompts, and every context above 2048 tokens (the checkpoint allows 65536), are untested |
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

In the vLLM Neuron 0.32.0.1.3.0 DLC, on the host CPU of the `trn2.48xlarge`
of the validation run, with `VLLM_NEURON_CPU_MODE=1` and
`OURO_CHECKPOINT_PATH` set, the unit tests gave 31 passed, 0 failed, 0
skipped. Without `OURO_CHECKPOINT_PATH`, the 6 tests of
`test_checkpoint_cpu.py` skip.

### Optional: module tests

This folder has no module tests. The CPU component tests in `test/unit/`
compare each module with the reference.

### Integration test (Neuron)

Serves the model through vLLM at TP 8 and LNC 1 on one `trn2.48xlarge` and
validates its logits against the reference:

- batch 1 and batch 4, at a maximum model length of 2048 tokens with
  `max_num_batched_tokens` 2048, so each prompt prefills in one step;
- two short prompts defined in the test, of 6 and 11 tokens with the
  checkpoint's tokenizer. Ouro uses full attention with default RoPE in every
  layer (no sliding window, no ALiBi, no chunked attention), so the test has
  no long-prompt case;
- 16 generated tokens per prompt and the template's tolerance map
  (0.03/0.05/0.08/0.09, atol 1e-5). The test asserts `result.passed`, then
  the per-prompt checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every
  prompt: the largest Neuron error against the FP32 reference must stay below
  1.5 times the largest CPU BF16 error against FP32.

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

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code and tests in this
folder on one `trn2.48xlarge`, at TP 8 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B)
at revision `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `OURO_CHECKPOINT_PATH`. The server loaded the same revision
by its Hub id with `--revision`, without `--trust-remote-code`, and resolved
the architecture `OuroForCausalLM`.

The integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1`,
`VLLM_ENGINE_READY_TIMEOUT_S=7200` and
`NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400` in the environment, and with
`"logical_nc_config": 1`. Each worker logged `Neuron HBM: 0.34 GiB used,
11.66 GiB free (trn2, LNC 1)`. The KV cache budget line gives 12.00 GiB of
HBM per logical NeuronCore, 0.33 GiB of model weights per rank and 3.31 GiB
of KV cache per rank, which vLLM reports as 36,160 tokens (96 KiB per token,
as Usage computes). TP 8 uses 8 of the 128 logical NeuronCores of the
instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (no `VLLM_NEURON_BACKEND`, so the default `neuron_native` route), with `OURO_CHECKPOINT_PATH` set | 31 passed, 0 failed, 0 skipped (62.88 s): 7 in `test_registration_config.py`, 16 in `test_components_cpu.py`, 2 in `test_tiny_e2e.py` and the 6 real-weight tests of `test_checkpoint_cpu.py` |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, `max_num_batched_tokens` 2,048 (each prompt prefills in one step), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (379.881 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Aggregate σ-ratio 0.5913 ≤ 1.0; `agg_bc` FAIL. Asserted per-prompt checks: `pp_max_linf_1.5x` 2/2, `pp_max_l2_1.5x` 2/2 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (448.852 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound (64 of 64 tokens each), no argmax divergence. Aggregate σ-ratio 0.5840 ≤ 1.0; `agg_bc` FAIL. Asserted per-prompt checks: `pp_max_linf_1.5x` 2/2, `pp_max_l2_1.5x` 2/2 |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/ouro`, which adds the `ouro_neuron.plugin:register` entry point to `vllm.general_plugins` | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,708-token prompt (a synthetic list of 52 trade records and a request for a report), `max_tokens` 256, `temperature` 0, `ignore_eos` | passed: 1,708 prompt tokens, prefilled in one step; 256 completion tokens (1,964 of the 2,048 positions), `finish_reason` `length`, 4.6 s |

Every prompt of the run prefilled in one step through the flash prefill path
(`NF.flash_attention`): the prefill warmup of each integration case and of
the server logs `bucket_size=2048, kv_segment_size=0`. The integration test
ran with `--timeout=14400` and took 832.16 s for both cases, including the
reference (computed once, in 14.37 s, then read from the cache) and the
engine start of each case, mostly graph compilation (332.41 s and 375.27 s).
The server's engine start took 304.52 s, 303.43 s of it compilation.

The long-prompt smoke checks the prompt length, the completion length and
the finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`'\n\nDepot 1: Quito\n- On day 126, the depot weighed 955 units o'`; the
completion lists records under a depot heading, and the 256-token limit cuts
it off inside a record.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0078 at token 13 | 0.0088 at token 1 | 0.0098 at token 8 | 0.0102 at token 13 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0077 at token 3 | 0.0093 at token 0 | 0.0178 at token 0 | 0.0130 at token 0 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0078 at token 13 (row 0) | 0.0088 at token 1 (row 1) | 0.0098 at token 8 (row 1) | 0.0103 at token 14 (row 0) | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0077 at token 3 | 0.0093 at token 0 | 0.0178 at token 0 | 0.0130 at token 0 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first), row = the batch row where the log places the maximum. Every
generated token of every prompt passed: 16 per prompt in `[1-2048]` and 64
per prompt (16 in each of 4 batch rows) in `[4-2048]`. In `[4-2048]` the
per-row maxima of prompt 2 are the same in all 4 rows and equal the
`[1-2048]` values. For prompt 1, K5 and K50 are the same in all 4 rows; row 1
has the `[1-2048]` K1000 and All maxima (0.0098 and 0.0102), and rows 0, 2
and 3 have 0.0094 and 0.0103. Before it compares, the validator removes a
constant shift from the logits; the largest shift was 0.019070 (prompt 1)
and 0.015846 (prompt 2) in both cases. The FP32 reference continues the
prompts with `' blue. The sky is blue. The sky is blue. The sky is blue'`
and `'\n\nThe printing press was invented by Johannes Gutenberg in the mid-15'`.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio, 0.5913 (`[1-2048]`) and
0.5840 (`[4-2048]`), is also ≤ 1.0, so that criterion is met as well.
`agg_bc` is FAIL in both cases: the cross-prompt Bhattacharyya coefficient of
the errors is below 0.99 at 15 of the 16 generated tokens (lowest 0.8532, at
token 0; only token 14 reaches 0.99, with 0.9995 and 0.9986). After
`result.passed`, the test asserts
`PER_PROMPT_CHECKS`: `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both
cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0102 | 0.0071 | 0.70x | 0.0107 | 0.0108 | 1.01x |
| `[1-2048]` | 2/2 | 0.0118 | 0.0053 | 0.45x | 0.0161 | 0.0079 | 0.49x |
| `[4-2048]` | 1/2 | 0.0102 | 0.0061 | 0.60x | 0.0107 | 0.0102 | 0.95x |
| `[4-2048]` | 2/2 | 0.0118 | 0.0053 | 0.45x | 0.0161 | 0.0079 | 0.49x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.01x
(prompt 1, L2, `[1-2048]`).

Token by token, the largest ratios that the log prints are 1.27x (L-inf) and
1.42x (L2), both at prompt 1, token 14, in `[1-2048]`, and 1.08x and 1.34x at
the same token in row 0 of `[4-2048]`; for prompt 2 they are 0.83x (token 6)
and 0.71x (token 15) in both cases. The per-token checks that the log prints
for information, `pp_tok_linf_1.5x`, `pp_tok_l2_1.5x`, `pp_tok_linf_2.0x`
and `pp_tok_l2_2.0x`, are 2/2 in both cases. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.\n\n## Step 1: Identify the capital of France\nThe capit'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return "Input should be a positive i'` |

The first output goes on to state that the capital of France is Paris and
starts a `## Step 2` heading. The third continues with an `elif n == 1:`
branch that returns 0, then a second `elif` that the 32-token limit cuts
off.

### Exceptions

Not tested or not supported:

- TP sizes other than 8 on Neuron (TP 2 and 4 run only in the CPU unit
  tests, and TP 8 in the CPU KV spec check), LNC 2, Trn3, and vLLM Neuron
  versions other than 0.32.0.1.3.0.
- Logit accuracy beyond the first 16 generated tokens of the two short
  prompts (sequences of at most 27 tokens), and batch sizes other than 1 and
  4 in the logit test. The long-prompt smoke reaches 1,964 positions, but its
  completion is not checked against a reference. Prompts longer than 1,708
  tokens and every context above 2,048 tokens (the checkpoint allows 65536)
  are untested.
- Chunked (segmented) prefill on Neuron. Every prompt of the device run
  prefilled in one step; the segmented path runs only in the CPU tests.
- Prefix caching, asynchronous scheduling, non-greedy on-device sampling,
  the FP8 KV cache, prompt embeddings, a fixed `early_exit_step` on Neuron
  (the checkpoint uses the threshold exit), LoRA and pipeline parallelism.
- Not supported: quantized checkpoints, RoPE scaling, sliding-window
  attention and tied embeddings (the factory rejects them), and speculative
  decoding (the model stops with an error).
- The offline `LLM(...)` example under Usage was not run as written. The
  `[4-2048]` case of the integration test builds `LLM(...)` with the same
  engine arguments, but from a local copy of the pinned revision, with its
  own registration and the logit arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`). The `curl` request under Usage was sent
  with the same body from Python, as the first serve smoke request.
- Dataset evaluation (for example GSM8K or MMLU) and performance.
- Other checkpoints of the architecture.
