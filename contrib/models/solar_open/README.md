# Solar-Open-100B (Text, MoE)

Serve [Solar-Open-100B](https://huggingface.co/upstage/Solar-Open-100B)
(`SolarOpenForCausalLM`, `model_type: solar_open`), a 102.65B-parameter
sparse mixture-of-experts text model with 128 routed experts (top-8) and one
shared expert in each of its 48 layers, with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin. It runs in BF16 with tensor and expert parallelism on one
`trn2.48xlarge`. The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the parallel layout,
the kernel paths and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

The checkpoint is released under the Upstage Solar License (`license_name:
upstage-solar-license` on the model card). It adopts the Apache License 2.0
and adds conditions for a derivative AI model in its Section 4(e): the model
name must begin with "Solar", its documentation must show "Built with Solar",
and a copy of the license must ship with it. Read the license before you use
or redistribute the weights. The code in this folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/solar_open
```

The install adds a `vllm.general_plugins` entry point (`solar_open_neuron`,
in `src/plugin.py`) that registers `SolarOpenForCausalLM` in every vLLM
process, so `vllm serve` and `LLM(...)` find it with no other setup. vLLM
0.32.0 has no class for this architecture, so the install adds it.

### Serve with the OpenAI-compatible server

This is the command of the serve smoke in the validation report: TP 32 at LNC 2
(32 of the 64 logical NeuronCores, 24 GiB of HBM per rank) with expert
parallelism over the same 32 ranks (4 complete experts per rank), a 2048-token
model length and up to 4 sequences. The first start compiles the 48-layer
graphs, which can take longer than the default engine-start and per-graph
compile timeouts (600 s each), so raise them:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=10800
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600

vllm serve upstage/Solar-Open-100B \
    --revision 1f591439b14055004d1a5d1a975608953a022fea \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 32 \
    --enable-expert-parallel \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

`--host 127.0.0.1` keeps the server local to the host. The model-specific
arguments:

- `"logical_nc_config": 2` (or `NEURON_LOGICAL_NC_CONFIG=2`) selects LNC 2;
  vLLM Neuron 0.32.0.1.3.0 defaults to LNC 1. The blockwise prefill MoE kernel
  needs 2 physical NeuronCores, and at LNC 1 it runs its PyTorch fallback,
  which was not tested.
- `--enable-expert-parallel` is required: the model holds complete experts
  with an EP degree equal to the TP size, and raises an error without it.
- `--max-num-batched-tokens` equal to `--max-model-len` prefills each prompt
  in one step, and the plugin then leaves segmented prefill off. The factory
  refuses a smaller step budget while segmented prefill is off, because a
  second prefill step would not attend to the earlier tokens. Prefix caching
  needs segmented prefill, so it is off.
- The two bucket lists compile one 2048-token prefill graph and one
  4-sequence decode graph. Prefill is sequence-parallel, so the prefill bucket
  must be a multiple of the TP size larger than it (2048 is 64 × 32).

Model lengths above 2048 are untested (see Exceptions). Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "upstage/Solar-Open-100B",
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
    model="upstage/Solar-Open-100B",
    revision="1f591439b14055004d1a5d1a975608953a022fea",
    tensor_parallel_size=32,
    enable_expert_parallel=True,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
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

Without the install, register the factory from your copy of `src/` with
`ModelRegistry.register_model` before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)), as `test/integration/test_model.py`
does. That reaches the engine processes only under the default `fork` start
method; use the install under `VLLM_WORKER_MULTIPROC_METHOD=spawn` and for
`vllm serve`.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md)
for the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2                   | Working (TP 32 with EP 32, LNC 2) | Not tested |

Everything outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/upstage/Solar-Open-100B>, revision
  `1f591439b14055004d1a5d1a975608953a022fea`, the revision that the tests pin.

No other `SolarOpenForCausalLM` checkpoint was tested. A different head count,
expert count or hidden size changes the parallel layout (the query heads and
the experts must divide by the TP size). The factory rejects a non-BF16 or
quantized checkpoint, group-limited routing, dense layers, tied embeddings,
partial RoPE, an attention bias, a `hidden_act` other than `silu`, a RoPE type
other than `default` or `yarn`, and an FP8 KV cache.

## Testing

The integration test serves the model with the offline `LLM(...)` API at
TP 32 / EP 32 and LNC 2, in the configuration of the serve example with
`max_num_seqs` equal to the batch size. It validates the raw logits of 16
greedy tokens for each of two prompts ("The color of the sky is" and "A short
summary of the history of the printing press:") against a HuggingFace
reference (FP32 baseline, BF16 teacher-forced pass), at batch 1 and batch 4,
cases `[1-2048]` and `[4-2048]`. It uses the template's bf16 tolerance map and
asserts `result.passed`. It needs 32 logical NeuronCores at LNC 2:

```bash
SOLAR_OPEN_CHECKPOINT_DIR=/path/to/Solar-Open-100B \
NEURON_LOGICAL_NC_CONFIG=2 \
    pytest contrib/models/solar_open/test/integration/test_model.py \
    -v -s --timeout=21600
```

`SOLAR_OPEN_CHECKPOINT_DIR` is a local copy of the pinned revision; without it
the test downloads that revision (about 205 GB). A first run computes the
HuggingFace references on the host CPU, the FP32 model (about 410 GB of host
memory) and then the BF16 model, and caches them in
`VLLM_NEURON_GOLDEN_CACHE_DIR`. The test sets the three timeouts of the serve
example unless they are already set.

The test does not need the `pip install`: it registers the factory itself.
The engine processes inherit that registration only through `fork`, so the
test fails early under `VLLM_WORKER_MULTIPROC_METHOD=spawn`. It collects the
logits with its own `_greedy_generate_fn` rather than
`create_offline_vllm_generate_fn`: that sets `ignore_eos`, because the
reference always decodes 16 tokens and the checkpoint's generation config has
three end ids, and it gives every logits row the full 196608-id width.

### Unit tests (CPU mode)

No Neuron hardware and no download are needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/solar_open/test/unit/ -v --timeout=1800
```

- `test_loading.py` (7 tests): the registration contract and the plugin entry
  point, the config parse of the pinned `config.json`, the factory and prefill
  step-budget checks, the TP 32 / EP 32 weight mapping against a fingerprint of
  the 18963 tensor names of the pinned checkpoint index, the expert loader
  layout, and a TP 2 / EP 2 `load_weights` of a tiny random-weight checkpoint.
- `test_components.py` (4 tests): the YaRN RoPE tables against transformers up
  to 131072 positions, the RoPE build on the meta device, the sigmoid router
  with the selection bias against `SolarOpenTopkRouter`, and the prefill KV
  write with padding slots (-1).
- `test_tiny_model.py` (2 tests): the whole model on 2 ranks with EP 2 (2 query
  heads, 1 KV head and 4 experts per rank, as at TP 32), a prefill and 3 decode
  steps compared three-way with transformers, for one-step prefill of a
  160-token prompt and for segmented prefill in two 128-token chunks.

In CPU mode every NKI op runs its PyTorch fallback, so these tests check the
model code and the layouts, not the NKI kernels. There are no `test/module/`
tests.

All test modules load `src/` by file location through `test/_local_src.py`
(module name `contrib_solar_open_src`), so the folder keeps working when it is
copied into an application. `test/solar_open_test_utils.py` holds the pinned
checkpoint metadata and the tiny-checkpoint helpers; `test/conftest.py` shuts
down the plugin's `MPExecutor` worker pool at the end of the session. Collect
one contrib model per pytest invocation, or pass `--import-mode=importlib`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 32, with EP 32 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint `upstage/Solar-Open-100B` at revision
`1f591439b14055004d1a5d1a975608953a022fea`: the integration test read a local
snapshot through `SOLAR_OPEN_CHECKPOINT_DIR`, and the server loaded it from
the Hub with `--revision`. `neuron-ls` reported `logical-neuroncore-config: 2`,
and the logs have no `[lnc1-fallback]` line. Each worker logged `Neuron HBM:
7.51 GiB used, 16.49 GiB free (trn2, LNC 2)`, with 7.50 GiB of model weights
of the 24.00 GiB of its logical NeuronCore. The test and the server both
logged a KV cache of 289,376 tokens.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native`, host CPU of the instance | 13 passed, 0 failed, 0 skipped (9.95 s) |
| `test_model_accuracy[1-2048]` | TP 32 / EP 32, LNC 2, BF16, batch 1, model length 2,048, one-step prefill, 2 prompts of 6 and 11 tokens × 16 greedy tokens | PASSED (683.359 s) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (737.106 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/solar_open` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, one 1,460-token prompt (a synthetic ledger of 47 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 512 completion tokens (1,972 of the 2,048 positions), `finish_reason` `length`, 16.8 s |

The integration test took 1421.37 s for both cases, including the HuggingFace
reference (115.05 s on the host CPU, then read from the cache by the second
case). The server log names `solar_open_neuron.model`, the package that the
install adds, as the model module. The long-prompt smoke checks only the
lengths and the finish reason; its completion starts
`' **Detailed Report: Trade Records Summary by Depot**\n\n---\n\n#'`, and its
last 200 characters repeat one line.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0215 at token 6 | 0.0215 at token 6 | 0.0270 at token 6 | 0.0540 at token 6 | 0.1250 at token 2 (within 1 ULP) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0117 at token 8 | 0.0117 at token 8 | 0.0200 at token 0 | 0.0200 at token 0 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0184 at token 6 | 0.0296 at token 6 | 0.0296 at token 6 | 0.0570 at token 6 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0083 at token 8 | 0.0122 at token 13 | 0.0200 at token 0 | 0.0200 at token 0 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token is the generated token (0 is the
first). In `[4-2048]` the per-row maxima are the same in all 4 rows. The two
cases compile different decode graphs, so their errors differ from generated
token 1 on. In `[1-2048]`, prompt 1, the greedy token of Neuron at generated
token 2 is not the argmax of the CPU BF16 reference; the Neuron logits of the
two tokens differ by 0.1250, within 1 BF16 ULP, so the validator accepts it and
continues along the reference tokens.

Both cases pass on the per-prompt two-way check (2/2 prompts). The aggregate
σ-ratio (0.9391 in `[1-2048]`, 0.8810 in `[4-2048]`, ≤ 1.0) would also pass
them; `agg_bc` is FAIL in both (lowest cross-prompt Bhattacharyya coefficient
at token 6: 0.8738 and 0.8948).

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; batch row 0 for `[4-2048]`):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0537 | 0.0226 | 0.42x | 0.0582 | 0.0519 | 0.89x |
| `[1-2048]` | 2/2 | 0.0283 | 0.0237 | 0.84x | 0.0280 | 0.0354 | 1.26x |
| `[4-2048]` | 1/2 | 0.0537 | 0.0248 | 0.46x | 0.0582 | 0.0471 | 0.81x |
| `[4-2048]` | 2/2 | 0.0283 | 0.0237 | 0.84x | 0.0280 | 0.0271 | 0.97x |

The informational FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2
in both cases; the per-token checks are `pp_tok_linf_1.5x` 0/2,
`pp_tok_l2_1.5x` 0/2, `pp_tok_linf_2.0x` 1/2 and `pp_tok_l2_2.0x` 2/2. The test
does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt,
no chat template; one request with all 3 prompts at `max_tokens` 16 returned a
prefix of each output. First 60 characters of each output as a Python string
literal:

| Prompt | Output |
|---|---|
| `The capital of France is` | `` ' Paris." output: ```python\nimport re\n\ndef count_words(senten' `` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10]\nprint(find_missing_number(numbers))  # Outp'` |
| `def fibonacci(n):` | `' if n <= 0: return 0 elif n == 1: return 1 else: return fibo'` |

### Exceptions

- **Parallelism.** Only TP 32 with EP 32 at LNC 2 on one node ran on Neuron
  (TP 2 / EP 2 only in the CPU unit tests). The model refuses TP without
  expert parallelism. LNC 1, multi-node, pipeline and data parallelism are
  untested.
- **Context.** Model lengths other than 2048 are untested, including the YaRN
  range past `original_max_position_embeddings` (65536) up to the 131072
  positions of the config. No Neuron run goes past 1,972 positions; the CPU
  RoPE test checks the YaRN tables up to 131072 positions.
- **Logit coverage.** The logit test covers the first 16 generated tokens of
  two short prompts (6 and 11 tokens) at batch 1 and 4. The long-prompt
  completion is not checked against a reference.
- **Segmented prefill and prefix caching** are untested on Neuron (CPU mode
  covers segmented prefill with a tiny model). The factory refuses chunked
  prefill without segmented prefill.
- **Not supported:** quantization, the FP8 KV cache (the factory rejects
  both), LoRA and speculative decoding.
- **Sampling.** Only greedy on-device sampling with synchronous scheduling
  ran. The checkpoint's `generation_config.json` sets `temperature` 0.8 and
  `top_p` 0.95, and the server logged that they override vLLM's default
  sampling parameters; every smoke request set `temperature` 0.
- **Offline example.** The `LLM(...)` example under Usage was not run as
  written; the integration test uses the same parallelism, length, prefill and
  LNC arguments plus its own registration and the logit arguments.
- **Not run:** dataset evaluation (for example GSM8K or MMLU), Trn3, vLLM
  Neuron versions other than 0.32.0.1.3.0, and checkpoints other than
  `upstage/Solar-Open-100B` at the pinned revision.
