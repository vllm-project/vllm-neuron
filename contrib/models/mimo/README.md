# Contrib Model: MiMo-7B-RL (Text)

[MiMo-7B-RL](https://huggingface.co/XiaomiMiMo/MiMo-7B-RL) is a 7B parameter
dense decoder-only reasoning language model with a Qwen2 decoder stack: 36
layers, hidden size 4096, grouped-query attention with 32 query heads and 8 KV
heads (head_dim 128) and a QKV bias, full causal attention on every layer,
RoPE with theta 640000, a SwiGLU MLP of size 11008, RMSNorm and a 151680-id
vocabulary with an untied LM head. The checkpoint also has one multi-token
prediction (MTP) layer, which the HF forward does not call and this folder
does not load. This folder serves the checkpoint (architecture
`MiMoForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. The implementation is in `src/`,
and [src/README.md](src/README.md) describes the architecture, the
parallelism and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

The checkpoint is released under the MIT license. The code in this folder is
Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/mimo
```

The install adds a `vllm.general_plugins` entry point (`mimo_neuron`) that
registers `MiMoForCausalLM` in every vLLM process (the front end, the engine
core and each Neuron worker), so `vllm serve` and `LLM(...)` with tensor
parallelism find it with no other setup. `pip uninstall
vllm-neuron-contrib-mimo` removes it.

vLLM 0.32.0 registers `MiMoForCausalLM` itself
(`vllm/model_executor/models/mimo.py`, a `Qwen2ForCausalLM` that also skips
the MTP tensors). While this package is installed, its registration replaces
that entry for the architecture string. Compared with vLLM's class, this
implementation runs BF16 weights only (the factory rejects quantized
checkpoints and an FP8 KV cache), takes `input_ids` only (no
`inputs_embeds`), and has no LoRA, no pipeline parallelism and no MTP
speculative decoding.

### Serve with the OpenAI-compatible server

The configuration below runs on one trn2.48xlarge node at TP 8 and LNC 1
(`"logical_nc_config": 1`, the default of vLLM Neuron 0.32.0.1.3.0, set
explicitly). TP 8 uses 8 of the node's 128 logical NeuronCores; at LNC 1 a
logical NeuronCore is one physical NeuronCore with 12 GiB of HBM. In the
validation run the workers logged 1.78 GiB of that HBM in use for the BF16
model weights. These are the flags of the serve smoke in the validation
report:

```bash
vllm serve XiaomiMiMo/MiMo-7B-RL \
    --revision 732bc55e9159c2f11dd049a700af0a3dbf916668 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048]}}'
```

- `--trust-remote-code` is needed because the checkpoint's `config.json` has
  `model_type` `mimo`, which transformers does not define. vLLM then reads
  the config through the checkpoint's `configuration_mimo.py` (a
  `Qwen2Config` subclass).
- `--max-model-len 2048` is the model length of the integration test. It is
  below the checkpoint's `max_position_embeddings` (32768), so no
  `VLLM_ALLOW_LONG_MAX_MODEL_LEN` is needed. Model lengths above 2048 are
  untested. The logits are validated only for the two short prompts of the
  integration test (6 and 11 tokens); accuracy at longer prompts is
  untested.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so every prompt
  prefills in one step with flash attention. `num_batched_tokens_buckets`
  `[2048]` keeps prefill to one 2048-token graph. The factory refuses a
  `--max-num-batched-tokens` below `--max-model-len` unless segmented prefill
  (`kv_segment_size_buckets`) is on; that setup is untested on device.
- Prefix caching and asynchronous scheduling are off in every tested run.
- The engine compiles the graphs at start. In the validation run the engine
  start, compilation included, took 187.70 s for this server, below vLLM's
  600 s default engine start timeout. The serve smoke still raised that
  timeout with `VLLM_ENGINE_READY_TIMEOUT_S=7200`, and the 600 s default
  compile timeout of one graph with `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`.
  It also set `NEURON_LOGICAL_NC_CONFIG=1`, the same degree as
  `logical_nc_config`.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "XiaomiMiMo/MiMo-7B-RL",
        "prompt": "The color of the sky is",
        "max_tokens": 32
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="XiaomiMiMo/MiMo-7B-RL",
    revision="732bc55e9159c2f11dd049a700af0a3dbf916668",
    trust_remote_code=True,
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {"num_batched_tokens_buckets": [2048]},
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The color of the sky is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, register the factory from your own script before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)), as
`test/integration/test_model.py` does:

```python
from vllm import ModelRegistry

# Your copy of contrib/models/mimo/src/, under whatever name you gave it.
from your_package.factory import MiMoForCausalLM

ModelRegistry.register_model("MiMoForCausalLM", MiMoForCausalLM)
```

That registration reaches vLLM's engine-core and worker processes only
because the offline path starts them with the `fork` start method, the default
for a Python script. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a child
re-imports from scratch and resolves vLLM's own `MiMoForCausalLM` entry; use
the package install in that case.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

The matrix is keyed on the Neuron SDK of the container and the vLLM Neuron
plugin version it ran.

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 8, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only, on one
trn2.48xlarge at TP 8 and LNC 1 (see the validation report). Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/XiaomiMiMo/MiMo-7B-RL>, revision
  `732bc55e9159c2f11dd049a700af0a3dbf916668`. The tests pin this revision.

Other `MiMoForCausalLM` checkpoints, for example `XiaomiMiMo/MiMo-7B-Base`,
have the same architecture, but none was tested. The factory rejects a
non-BF16 checkpoint, a checkpoint with a `quantization_config`, a
`neuron_config` `quantization` other than `bf16`, a config without the
attention bias, a sliding window, a RoPE type other than the default, an
activation other than SiLU, and an FP8 KV cache. The model rejects a tensor
parallel size that is not a multiple of the 8 KV heads, or that does not
split the query heads, the MLP size or the vocabulary evenly (TP 8, 16 and 32
pass these checks).

## Testing

The tests read the checkpoint from `MIMO_7B_RL_CHECKPOINT`, a local copy of
the pinned revision. Without it, the integration test downloads the pinned
revision (about 15.7 GB) from the HuggingFace hub. The unit tests need no
download.

Every contrib folder has a `test/integration/test_model.py`, so run one model
folder per pytest invocation, or pass `--import-mode=importlib`.

### Integration test

Serves the model through vLLM on Neuron at TP 8 and LNC 1 on one node, with
the offline `LLM(...)` API, and validates the raw logits of 16 decoded tokens
for 2 short prompts (6 and 11 tokens) against a HuggingFace reference (an
FP32 baseline and a BF16 pass teacher-forced along the FP32 tokens). The
reference is the `Qwen2ForCausalLM` built into transformers with the
checkpoint's weights, because the checkpoint's remote `MiMoForCausalLM` is
that class plus the MTP layers, which its forward does not call. It runs two
cases, `[1-2048]` (batch 1) and `[4-2048]` (batch 4, four copies of each
prompt), both at a 2048-token model length with a 2048-token prefill step;
each prompt prefills in one step. MiMo-7B-RL has full causal attention on
every layer (no sliding window, chunked or local attention, and no ALiBi), so
the test has no long-prompt case. The tolerance map is the bf16 dense-golden
map of the template (argmax bound 1e-5; top-5 0.03, top-50 0.05, top-1000
0.08, all 0.09). The test asserts `result.passed` of
`multi_prompt_logit_validation`: every prompt passes the two-way check
against the tolerance map, or the aggregate σ-ratio is at most 1.0, or the
aggregate Bhattacharyya check passes. Because `result.passed` can pass on the
aggregate alone, the test then asserts the per-prompt FP32 checks
`PER_PROMPT_CHECKS` (`pp_max_linf_1.5x` and `pp_max_l2_1.5x`) for every
prompt: the largest Neuron error against the FP32 reference is below 1.5 ×
the largest CPU BF16 error against the FP32 reference, in L-inf and in L2.
It needs 8 logical NeuronCores at LNC 1, which are 8 physical NeuronCores:

```bash
MIMO_7B_RL_CHECKPOINT=/path/to/MiMo-7B-RL \
    pytest contrib/models/mimo/test/integration/test_model.py \
    -v -s --timeout=7200
```

A first run computes the HuggingFace references on the host CPU (the FP32
model alone takes about 31 GB of host memory) and compiles the TP 8 graphs.
The test raises `VLLM_ENGINE_READY_TIMEOUT_S`,
`NEURON_LIBTORCH_COMPILATION_TIMEOUT` and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`
unless they are already set. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the
references for later runs.

### Unit tests (CPU mode)

No Neuron hardware is needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/mimo/test/unit/ -v -s --timeout=3600
```

- `test_loading.py`: the registration contract (architecture string, vLLM's
  model protocol, `src/plugin.py` and the `pyproject.toml` entry point), the
  config parse, the factory checks (unsupported configs, chunked prefill
  without segmented prefill, the KV cache dtype), the TP size checks, the
  weight mapping against the checkpoint's tensor names (the MTP tensors stay
  unmapped), the fused QKV bias loader, and a TP 2 and TP 4 load of a tiny
  random-weight checkpoint through `load_weights`.
- `test_components.py`: RoPE and RMSNorm against HF; the MLP (torch
  fallbacks) and the attention at TP 2 and TP 4, three-way against the HF
  Qwen2 modules on a tiny random-weight checkpoint: a 1024-token flash
  prefill with 4 decode steps through the NKI kernels in the simulator, and a
  1224-token segmented prefill in 512-token chunks with 2 decode steps,
  through the simulator and through the torch fallbacks; and the
  padded-prefill KV write (slot -1 goes to the null block).
- `test_tiny_e2e.py`: the whole vLLM pipeline (load, prefill, decode, greedy
  sampling, raw logits) at TP 2 on a random-weight 2-layer MiMo with the same
  attention layout per rank as the real model at TP 8, against HF, through
  the NKI simulator and through the torch fallbacks.

The run of the validation report on vLLM Neuron 0.32.0.1.3.0 gives 50
passed, 0 failed, 0 skipped.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_mimo_src`, so the folder keeps working when it is copied into an
application. `test/mimo_test_utils.py` holds the shared checkpoint, reference
and CPU-rank helpers, and `test/conftest.py` puts the `test/` directory on
`sys.path` and shuts down the plugin's `MPExecutor` worker pool at the end of
the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code in this folder at
this revision on one `trn2.48xlarge`, at TP 8 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint: [XiaomiMiMo/MiMo-7B-RL](https://huggingface.co/XiaomiMiMo/MiMo-7B-RL)
at revision `732bc55e9159c2f11dd049a700af0a3dbf916668`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`MIMO_7B_RL_CHECKPOINT`; the server loaded the same revision by its Hub id with
`--revision`.

The integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1`,
`VLLM_ENGINE_READY_TIMEOUT_S=7200` and `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`
in the environment, in addition to `"logical_nc_config": 1`. The integration
test ran with the command under Testing, with `--timeout=14400`. The workers of
each integration case and of the server logged `Neuron HBM: 1.78 GiB used,
10.22 GiB free (trn2, LNC 1)`, which the plugin's KV cache budget counts as
1.78 GiB of model weights in the 12.00 GiB of HBM of the logical core. The
engine sized the KV cache at 192,928 tokens in each case and in the server.
TP 8 uses 8 of the 128 logical NeuronCores of the instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU (the default native route), no Neuron device | 50 passed, 0 failed, 0 skipped (46.73 s): 35 in `test_loading.py`, 13 in `test_components.py`, 2 in `test_tiny_e2e.py` |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, single-step prefill (`max_num_batched_tokens` 2,048), 2 prompts (6 and 11 tokens) × 16 greedy tokens, on-device greedy sampling | PASSED (229.419 s). `result.passed` holds on the aggregate σ-ratio 0.9894 ≤ 1.0. Two-way validation 1/2 prompts: prompt 2 has an argmax divergence of 0.5000, over 1 ULP, at generated token 8 (below); every top-K error of both prompts is within `TOL_MAP`. The asserted `PER_PROMPT_CHECKS` hold: `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, 64 validated tokens per prompt = 4 × 16) | PASSED (331.210 s). `result.passed` holds on the aggregate σ-ratio 0.9894 ≤ 1.0. Two-way validation 1/2 prompts, the same divergence of prompt 2 in all 4 rows. The asserted `PER_PROMPT_CHECKS` hold: `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 |
| `vllm serve` smoke | The serve command under Usage (port 8000, the default), after `pip install --no-deps -e contrib/models/mimo` (the plugin entry point registers the model; the package has no dependencies) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,447-token prompt (a synthetic ledger of 46 depot records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length`, 5.4 s |

The integration test took 561.54 s for both cases, including the HuggingFace
reference (computed once, in 27.68 s, then read from the disk cache) and the
graph compilation of each case (engine start 131.00 s and 127.21 s). The
server's engine start took 187.70 s, for the graphs of one 2,048-token
prefill bucket and of decode at batch 1, 2 and 4.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its output are
`' \nThe ledger provides a detailed record of depot activities '`. The greedy
completion continues with a list of records per depot; its content is not
checked against the ledger.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0124 at token 12 | 0.0199 at token 9 | 0.0241 at token 13 | 0.0357 at token 14 | 0.0000 at token 2 (within 1 ULP) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | FAILED | 0.0275 at token 8 | 0.0288 at token 7 | 0.0338 at token 7 | 0.0339 at token 11 | 0.5000 (> 1 ULP) at token 8 |
| `[4-2048]` | 1/2 | PASSED | 0.0124 at token 12 | 0.0199 at token 9 | 0.0241 at token 13 | 0.0357 at token 14 | 0.0000 at token 2 (within 1 ULP) |
| `[4-2048]` | 2/2 | FAILED | 0.0275 at token 8 | 0.0288 at token 7 | 0.0338 at token 7 | 0.0339 at token 11 | 0.5000 (> 1 ULP) at token 8 |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). The argmax divergence is the gap between the Neuron logits of Neuron's
greedy token and of the CPU BF16 reference's top token, against 1 BF16 ULP at
their magnitude. In `[4-2048]` the maxima are the same in all 4 batch rows.
Before it compares, the validator removes a constant shift from the logits; the
largest shift was 0.058624 (prompt 1) and 0.033442 (prompt 2) in both cases.
The 16 greedy tokens of the FP32 reference are, for prompt 1,
`' blue. The color of the sea is blue. The color of the ocean is'`, and for
prompt 2,
`' the first printing press was invented by a German named Johannes Gutenberg in the mid-'`.

The validator follows the FP32 reference's greedy tokens: when Neuron's greedy
token departs from them, it prompts the engine again with the FP32 tokens up to
that point. The log has two generate calls for prompt 1 and one for prompt 2,
in both cases.

- Prompt 1, token 2: Neuron's greedy token is not the CPU BF16 reference's top
  token, and the two have the same Neuron logit (gap 0.0000, within 1 ULP).
  The second generate call shows that Neuron's greedy sequence also left the
  FP32 tokens once.
- Prompt 2, token 8: with one generate call, Neuron's greedy tokens 0 to 14
  are the FP32 reference's, so at token 8 Neuron picks the FP32 token
  `' German'`. The CPU BF16 reference's top token there is a different one,
  0.5000 below `' German'` in the Neuron logits, which is over 1 ULP. At this
  token the CPU BF16 reference, not Neuron, departs from the FP32 greedy
  sequence.

Both cases passed `result.passed` on the aggregate σ-ratio (0.9894 in both,
≤ 1.0), not on the per-prompt two-way check (1/2 prompts) and not on `agg_bc`
(FAIL in both). The per-prompt FP32 checks `pp_max_linf_1.5x` and
`pp_max_l2_1.5x`, which the test asserts after `result.passed`
(`PER_PROMPT_CHECKS`), are 2/2 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0273 | 0.0300 | 1.10x | 0.0234 | 0.0243 | 1.04x |
| `[1-2048]` | 2/2 | 0.0266 | 0.0235 | 0.88x | 0.0176 | 0.0222 | 1.26x |
| `[4-2048]` | 1/2 | 0.0273 | 0.0300 | 1.10x | 0.0234 | 0.0243 | 1.04x |
| `[4-2048]` | 2/2 | 0.0266 | 0.0235 | 0.88x | 0.0176 | 0.0222 | 1.26x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.26x.

Token by token, the largest Neuron / CPU BF16 ratio is 1.48x for L-inf and
1.68x for L2, both at prompt 2, token 5 (L2 is also 1.65x at token 4). At
prompt 2, token 8, the ratios are 1.25x (L-inf) and 1.28x (L2). The per-prompt
and aggregate checks that the log prints for information, and that the test
does not assert, are `pp_max_linf_2.0x` and `pp_max_l2_2.0x` 2/2,
`pp_tok_linf_1.5x` 2/2, `pp_tok_l2_1.5x` 1/2 (prompt 2,
tokens 4 and 5), `pp_static_0.03` and `pp_static_0.05` 2/2, `agg_linf_1.5x`
and `agg_l2_1.5x` PASS, and `agg_linf_1.2x` and `agg_l2_1.2x` FAIL, in both
cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The city of Paris is located on the river Seine. The'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'  # 斐波那契数列\n    if n == 1:\n        return 1\n    elif n == 2:\n'` |

The third output opens with a comment in Chinese ("Fibonacci sequence").

### Exceptions

Not tested or not supported:

- Tensor parallel degrees other than 8 on Neuron (TP 2 and TP 4 run only in
  the CPU unit tests, on a tiny random-weight model), LNC 2, Trn3, and vLLM
  Neuron and Neuron SDK versions other than 0.32.0.1.3.0 and 2.34.
- Logit accuracy for prompts longer than the two short prompts of the
  integration test (6 and 11 tokens): the 1,447-token prompt of the
  long-prompt smoke checks only that the request completes. Model lengths
  above 2,048 (the checkpoint allows 32,768), and batch sizes other than 1 and
  4 in the logit test.
- The case of an environment that presets `NEURON_LOGICAL_NC_CONFIG` to 2: the
  run set it to 1 as well as `"logical_nc_config": 1`.
- Checkpoints other than `XiaomiMiMo/MiMo-7B-RL` at the pinned revision.
- Prefix caching, asynchronous scheduling, and chunked or segmented prefill
  on device (segmented prefill runs only in the CPU unit tests).
- Non-greedy on-device sampling and speculative decoding.
- Not implemented: the MTP layer and MTP speculative decoding, quantized
  weights, the FP8 KV cache, LoRA, `inputs_embeds`, pipeline parallelism and
  multimodal input.
- The log does not record the FP32, CPU BF16 and Neuron logits of the two
  competing tokens at the argmax divergences, or name the CPU BF16 top token
  at prompt 2, token 8, so this report does not give them.
- The serve outputs and the 512-token completion of the long-prompt smoke are
  not checked against a reference.
- The offline `LLM(...)` example under Usage was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, but from a local copy of the pinned revision,
  with its own registration, the logit arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`) and one decode batch bucket per case.
- The integration test packs logits with its own `_full_vocab_generate_fn`
  instead of the plugin's `create_offline_vllm_generate_fn`, because the
  model scores 151680 ids and the tokenizer has 151643 base tokens; see the
  function's docstring. The comparison and the tolerance map are the
  plugin's.
- Dataset evaluations and performance figures: none are stated.
