# Qwen2 (Text)

[Qwen2-7B-Instruct](https://huggingface.co/Qwen/Qwen2-7B-Instruct)
(`Qwen2ForCausalLM`) is a dense decoder-only chat model with about 7.6B
parameters: 28 layers, hidden size 3584, grouped-query attention with 28 query
and 4 KV heads of size 128 and a bias on the Q, K and V projections, a SiLU
gated MLP of size 18944, RMSNorm, default RoPE (theta 1,000,000, 32768
positions) and a 152064-entry vocabulary with an untied LM head.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. `src/README.md` describes the
implementation, the kernels it uses and the status of each feature.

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
pip install -e contrib/models/qwen2
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Qwen2ForCausalLM` in every vLLM process (the front end, the engine
core and each Neuron worker), so `vllm serve` and `LLM(...)` find it with no
other setup. vLLM ships its own `Qwen2ForCausalLM`. While this folder is
installed, its Neuron implementation replaces vLLM's class for every
checkpoint with this architecture string, which includes the Qwen2.5
checkpoints. `pip uninstall vllm-neuron-contrib-qwen2` removes it.

The Neuron implementation accepts less than vLLM's class: BF16 checkpoints
only, no quantization, a BF16 KV cache, no sliding window attention, no RoPE
scaling, an untied LM head, and TP sizes that divide the 28 query heads, the 4
KV heads (or a multiple of them), the 18944 MLP columns and the vocabulary (TP
1, 2 and 4). The factory and the model raise a `ValueError` for any other of
these settings (see Example Checkpoints). The implementation has no code for
LoRA or pipeline parallelism.

### Serve with the OpenAI-compatible server

This configuration has the model length, the prefill step, the prefill
bucket and the LNC of the integration test (a 2048-token model length):

```bash
vllm serve Qwen/Qwen2-7B-Instruct \
    --revision f2826a00ceef68f0f2b946d945ecc0477ce4450c \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--tensor-parallel-size 4` with `"logical_nc_config": 1`: each rank holds 7
  of the 28 query heads and 1 of the 4 KV heads. At LNC 1 a `trn2.48xlarge`
  has 128 logical NeuronCores, and TP 4 uses 4 of them (4 physical
  NeuronCores, 12 GiB of HBM per rank). In the validation run each worker
  logs 3.55 GiB of model weights. LNC 1 is the default of vLLM Neuron
  0.32.0.1.3.0; the key sets it explicitly, because a Kubernetes Neuron device
  plugin can set `NEURON_LOGICAL_NC_CONFIG=2`. The environment of the
  validation run had `NEURON_LOGICAL_NC_CONFIG=2`, and the key gave LNC 1.
- `--max-model-len 2048` is the model length of the integration test. It is
  below the 32768 positions of the config, so `VLLM_ALLOW_LONG_MAX_MODEL_LEN`
  is not needed. Model lengths other than 2048 are untested.
- `--max-num-batched-tokens 2048` equals the model length, so every prompt
  prefills in one step, and vLLM Neuron leaves segmented prefill off.
  `num_batched_tokens_buckets: [2048]` compiles one prefill graph, so a
  shorter prompt is padded to 2048 tokens. The decode graphs use the default
  batch buckets of `--max-num-seqs 4`. The factory refuses a
  `--max-num-batched-tokens` below `--max-model-len` without
  `kv_segment_size_buckets`, because a later prefill step would then not read
  the earlier ones.
- `--no-enable-prefix-caching`: prefix caching is on by default in vLLM, and
  vLLM Neuron needs segmented prefill for it. With segmented prefill off, the
  engine refuses to start with prefix caching on.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`:
  synchronous scheduling and greedy sampling on the device, as in the
  integration test. With `all_greedy` the server samples greedily for every
  request.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen2-7B-Instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/qwen2), the plugin
# entry point registers Qwen2ForCausalLM in every vLLM process.
llm = LLM(
    model="Qwen/Qwen2-7B-Instruct",
    revision="f2826a00ceef68f0f2b946d945ecc0477ce4450c",
    tensor_parallel_size=4,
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
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and
register the factory before you construct `LLM(...)`:
`ModelRegistry.register_model("Qwen2ForCausalLM", Qwen2ForCausalLM)` (option 1
in [contrib/README.md](../../README.md), "How do I register a custom model
with vLLM?"). That registration reaches vLLM's engine-core and worker
processes only through the default `fork` start method. With
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 4, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only, on one
`trn2.48xlarge`. Everything outside the tested cell is untested, not known to
be broken.

## Example Checkpoints

- <https://huggingface.co/Qwen/Qwen2-7B-Instruct> at revision
  `f2826a00ceef68f0f2b946d945ecc0477ce4450c`, the revision that the tests and
  the commands above pin (BF16, four safetensors files, about 15 GB, Apache
  2.0 license).

Other `Qwen2ForCausalLM` checkpoints are untested. `Qwen/Qwen2-7B` (the base
model) has the same geometry. The Qwen2.5 checkpoints use the same
architecture string; some of them differ in head counts, vocabulary or tied
embeddings, so check them against the list below. `Qwen/Qwen2-0.5B` and
`Qwen/Qwen2-1.5B` (and their instruct versions) tie the LM head to the
embedding, which the factory refuses. `Qwen2MoeForCausalLM` checkpoints are a
different architecture.

The factory (`src/factory.py`) refuses, with a `ValueError`:

- a checkpoint dtype other than BF16, a `quantization_config`, or a
  `neuron_config` quantization other than `bf16`;
- a `hidden_act` other than `silu`;
- sliding window attention (`use_sliding_window: true`, or a `layer_types`
  entry other than `full_attention`);
- tied word embeddings;
- a RoPE type other than `default`, for example the YaRN `rope_scaling`
  setting for long context;
- a KV cache dtype other than BF16 (`--kv-cache-dtype`);
- a `max_num_batched_tokens` below `max_model_len` without
  `kv_segment_size_buckets`.

The model refuses a TP size that does not divide the 28 query heads, the 4 KV
heads (or a multiple of them), the 18944 MLP columns and the vocabulary.

## Testing

The integration test serves the model through vLLM on Neuron at TP 4 and LNC
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from `QWEN2_CHECKPOINT_PATH` (a
local directory). Without it, it downloads the pinned revision from the
HuggingFace hub (about 15 GB).

```bash
QWEN2_CHECKPOINT_PATH=/path/to/Qwen2-7B-Instruct VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen2/test/integration/test_model.py \
    -v -s --timeout=7200 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]`: batch 1 and batch 4 (each prompt in 4
sequences) at a 2048-token model length. It has two short prompts, defined
in the test file: `"The color of the sky is"` and
`"A short summary of the history of the printing press:"`. Each prompt prefills in one step (`max_num_batched_tokens` 2048,
segmented prefill off).

The test validates the raw logits of 16 decoded tokens per prompt against the
HuggingFace reference (`multi_prompt_logit_validation`, three-way: FP32 HF,
BF16 HF and Neuron) with the template's BF16 tolerance map: top-K bounds 0.03
(K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09 (all), each with an atol of 1e-5.
It asserts only `result.passed`, which is true when every prompt passes the
two-way check against the tolerance map and the argmax bound, or when the
aggregate sigma-ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes.

The model scores 152064 ids, and the tokenizer has 151646 tokens. The test
therefore requests the logits of all 152064 ids (`_full_vocab_generate_fn`),
so that every row has the width of the HF reference.

The test does not need the `pip install`: it registers the factory itself,
from the test process, before it builds the engine. vLLM's engine-core and
worker processes inherit that registration through the default `fork` start
method, so the test stops early when `VLLM_WORKER_MULTIPROC_METHOD` names
another method.

Every contrib folder has a `test_model.py`, so collect one model folder per
pytest invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen2/test/unit/ -v --timeout=1800
```

On vLLM Neuron 0.32.0.1.3.0, in the Deep Learning Container under Usage on
the host CPU of a `trn2.48xlarge` (CPU mode, default `neuron_native`
backend): 57 passed, 0 failed, 0 skipped.

- `test_loading.py`: the plugin entry point and vLLM's model protocol checks,
  the config parse of the pinned `config.json` (and a transformers 5
  `rope_parameters` and `dtype` layout), the factory checks (dtype,
  quantization, activation, sliding window, tied embeddings, RoPE type, KV
  cache dtype, and chunked prefill without segmented prefill), the TP size
  checks (heads, KV heads, MLP columns, vocabulary), the MLP chunk sizes,
  checkpoint mapping coverage against the HF tensor names, the fused Q/K/V
  bias loader and the MLP chunk loader, and a TP 2 and a TP 4 load of a tiny
  random-weight checkpoint through `load_weights`.
- `test_components.py`: RoPE against HF with the real config (positions to
  32767); the prefill attention call of `src/attention.py` (the kernel gets the
  softmax scale and the unscaled Q) and, in the NKI simulator on Q and K with
  large offsets, its error against FP32 at most 1.05x that of BF16 SDPA; and,
  through the NKI kernels in the simulator (`NKI_SIMULATOR=1`), three-way
  checks against HF layer 0 at TP 4 and TP 2 on the tiny checkpoint: the MLP
  (a 256-token prefill and a 4-token decode), attention (a 1024-token
  single-step prefill and 4 decode steps on the same paged KV cache), and a
  segmented-prefill case of 1224 tokens in chunks of 512 (the last chunk
  padded, padding written to the null block as the model runner does), each
  chunk reading the earlier chunks from the KV cache, then 2 decode steps.
  The last test is a prefill step whose slot mapping ends in padding slots
  (-1), which must write the null block and leave the blocks of the sequence
  past its tokens unchanged. The torch fallbacks of the plugin compute
  single-step prefill attention, decode attention and the MLP in BF16, as the
  BF16 HF reference does, so the three-way rule is not a stable check of
  them; `test_tiny_e2e.py` runs them end to end.
- `test_tiny_e2e.py`: the full vLLM offline pipeline at TP 2 on the tiny
  checkpoint (a 37-token prompt, single-step prefill), with the raw logits of
  every vocabulary id checked against HF. It runs once through the NKI
  kernels in the simulator (`NKI_SIMULATOR=1`) and once through the torch
  fallbacks.

The tiny checkpoint has 2 layers, hidden size 1024, 8 query and 4 KV heads of
size 128, random Q/K/V biases, the real MLP size (18944) and a 512-entry
vocabulary, and keeps the default RoPE with theta 1,000,000 and the untied LM
head. At TP 4 it has 1 KV head per rank and the MLP chunks of 2432 and 2304
columns, as Qwen2-7B-Instruct has at TP 4. At TP 2 it has 2 KV heads per rank
and the MLP chunks of 3200, 3200 and 3072 columns, as Qwen2-7B-Instruct has at
TP 2.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_qwen2_src`, so no test needs the repository root on `sys.path` or the
folder installed. `test/qwen2_test_utils.py` holds the shared helpers (the
pinned config, checkpoint resolution, the tiny checkpoint, the HF references
and the component runners). `test/conftest.py` puts the `test/` directory on
`sys.path`, provides the `dist_cleanup` fixture, and shuts down the plugin's
`MPExecutor` worker pool when the session ends.

### Optional: module tests

This folder has no `test/module/` directory. The per-component comparisons
against HF run in CPU mode in `test/unit/test_components.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 4 and LNC 1: the CPU unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [Qwen/Qwen2-7B-Instruct](https://huggingface.co/Qwen/Qwen2-7B-Instruct)
at revision `f2826a00ceef68f0f2b946d945ecc0477ce4450c`, the revision that the
tests pin. The integration test read a local snapshot of that revision
through `QWEN2_CHECKPOINT_PATH`. The server read the Hub id with
`--revision f2826a00ceef68f0f2b946d945ecc0477ce4450c`.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance, and the
environment of the run had `NEURON_LOGICAL_NC_CONFIG=2`. The test and the
server set `"logical_nc_config": 1`, and the plugin logs in both:
`NEURON_LOGICAL_NC_CONFIG is 2, but additional_config.logical_nc_config is 1. The LNC degree is 1. Set only one of the two, or set both to the same value.`
Every worker logs `trn2, LNC 1`, 12.00 GiB of HBM per logical NeuronCore and
3.55 GiB of model weights per rank. TP 4 uses 4 of the 128 logical
NeuronCores of the instance. vLLM logs a KV cache of 248,032 tokens. The
integration test and the server ran with `VLLM_NEURON_BACKEND=neuron_native`,
and pytest with `--timeout=14400`. The first case computed the HuggingFace
references on the host CPU, and the second case read them back from the
golden cache.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, default `neuron_native` backend | 57 passed, 0 failed, 0 skipped (91.64 s) |
| `test_model_accuracy[1-2048]` | TP 4, LNC 1, BF16, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (124.728 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. The aggregate σ-ratio is 1.2024, above 1.0, so the σ-ratio rule does not pass the case; `agg_bc` FAIL. `pp_max_l2_1.5x` 2/2 and `pp_max_linf_1.5x` 0/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (205.058 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence in any row. The aggregate σ-ratio is 1.2024, above 1.0; `agg_bc` FAIL. `pp_max_l2_1.5x` 2/2 and `pp_max_linf_1.5x` 0/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, with `VLLM_NEURON_BACKEND=neuron_native`, after `pip install --no-deps -e contrib/models/qwen2` (the entry point `qwen2_neuron.plugin:register` registers the model) | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,727-token prompt (a synthetic ledger of 55 trade records and a question), `max_tokens` 256, `temperature` 0, `ignore_eos` | passed: 1,727 prompt tokens, 256 completion tokens, `finish_reason` `length`, 3.9 s |

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`' Based on the ledger provided, here is a detailed report sum'`. The
completion then lists entries under a `**Depot in Quito:**` heading and
repeats some of them until the 256-token limit (the request sets
`ignore_eos`); the smoke does not check the content.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0259 at token 15 | 0.0337 at token 13 | 0.0432 at token 13 | 0.0527 at token 13 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0124 at token 1 | 0.0124 at token 1 | 0.0124 at token 1 | 0.0124 at token 1 | none (max 0.0000) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0259 at token 15 | 0.0337 at token 13 | 0.0432 at token 13 | 0.0527 at token 13 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0124 at token 1 | 0.0124 at token 1 | 0.0124 at token 1 | 0.0124 at token 1 | none in any of the 4 rows (max 0.0000) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the per-row maxima are the same in all 4 rows, and
they equal the `[1-2048]` maxima. Before it compares, the validator removes a
constant shift from the logits; the largest shift was 0.147816 (prompt 1) and
0.114914 (prompt 2) in both cases. The FP32 reference continues the prompts
with
`" blue because the Earth's atmosphere scatters sunlight in all directions and blue light is"`
and `' The printing press was invented by Johannes Gutenberg in the mid-15th century'`.

No generated token of either prompt has an argmax divergence in either case:
the Neuron argmax equals the CPU BF16 argmax at every token. The validator
follows the FP32 greedy sequence and prompts again only after the first token
where the Neuron greedy token differs from the FP32 token. The log shows one
generate call per prompt in both cases, so the Neuron greedy tokens equal the
FP32 greedy tokens at all 16 positions of both prompts, in every batch row.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio, the RMS of the Neuron error
against FP32 over the RMS of the CPU BF16 error, is 1.2024 in both cases. It
is above 1.0, so the σ-ratio rule does not pass either case. `agg_bc` is FAIL
in both: the cross-prompt Bhattacharyya coefficient is below 0.99 at 7 of the
16 generated tokens (tokens 7 and 10 to 15; lowest 0.9356, token 13). The test
asserts only `result.passed`; the per-prompt FP32 checks `pp_max_linf_1.5x`
and `pp_max_l2_1.5x`, which the log prints for information, are 0/2 and 2/2
in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are row
0; they equal the `[1-2048]` rows:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0217 (token 1) | 0.0390 (token 13) | 1.80x | 0.0454 (token 1) | 0.0460 (token 1) | 1.01x |
| `[1-2048]` | 2/2 | 0.0115 (token 13) | 0.0183 (token 13) | 1.59x | 0.0273 (token 12) | 0.0285 (token 12) | 1.04x |
| `[4-2048]` | 1/2 | 0.0217 (token 1) | 0.0390 (token 13) | 1.80x | 0.0454 (token 1) | 0.0460 (token 1) | 1.01x |
| `[4-2048]` | 2/2 | 0.0115 (token 13) | 0.0183 (token 13) | 1.59x | 0.0273 (token 12) | 0.0285 (token 12) | 1.04x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. For L2
it holds for both prompts (1.01x and 1.04x). For L-inf it holds for neither
(1.80x and 1.59x), and `pp_max_linf_2.0x` is 2/2.

Token by token, in both cases, the Neuron error is above 1.5 × the CPU BF16
error at tokens 7 and 11 to 14 of prompt 1, in L-inf and in L2, and at tokens
4, 5 and 13 (L-inf) and 5 and 13 (L2) of prompt 2. The largest L-inf ratio is
3.75x (prompt 1, token 7: 0.0193 against 0.0052) and the largest L2 ratio is
2.09x (prompt 2, token 5: 0.0167 against 0.0079). The per-token checks that
the log prints for information are `pp_tok_linf_1.5x` 0/2, `pp_tok_l2_1.5x` 0/2,
`pp_tok_linf_2.0x` 0/2 and `pp_tok_l2_2.0x` 1/2, and the static checks are
`pp_static_0.03` 1/2 and `pp_static_0.05` 2/2. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The smoke
checks that each request returns a non-empty output; it does not compare the
text with a reference. Each request returned 32 completion tokens.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. It is also the largest city in France. Paris is a ma'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 1: \n        return n \n    else: \n        retur'` |

One more request sent all 3 prompts at `max_tokens` 16. For prompts 2 and 3
it returned a prefix of the output above. For prompt 1 it returned
`' Paris. It is the most populous city in the European Union and the second most'`,
which leaves the output above after `' Paris. It is'`. The log does not record
the logits of that request, so it does not show how close the two candidate
tokens were.

### Exceptions

Not tested or not supported:

- TP sizes other than 4 on Neuron (TP 1 and TP 2 run only in the CPU unit
  tests), LNC 2, more than one node, Trn3, and vLLM Neuron versions other than
  0.32.0.1.3.0.
- Accuracy of prompts longer than the two short prompts of the integration
  test (6 and 11 tokens, each with 16 generated tokens). The long-prompt serve
  smoke (one 1,727-token prompt, 256 generated tokens) checks only the token
  counts and the finish reason, not the logits or the text. Model lengths
  other than 2048, up to the 32768 positions of the config, are untested. The
  CPU RoPE test checks the tables to position 32767, but no Neuron run goes
  past 2048 positions.
- Batch sizes other than 1 and 4 in the logit test, and batches that hold
  different prompts: the logit test puts the same prompt in every batch row,
  and the 3-prompt serve request is not compared with a reference.
- Chunked prefill with segmented prefill on Neuron (it runs only in the CPU
  unit tests).
- Quantization (refused), the FP8 KV cache (refused), sliding window
  attention (refused), RoPE scaling (refused), prefix caching, LoRA,
  speculative decoding and pipeline parallelism.
- Non-greedy on-device sampling and asynchronous scheduling.
- The offline `LLM(...)` example under Usage was not run as written. The
  `[4-2048]` case of the integration test builds `LLM(...)` with the same
  parallelism, length, batch and LNC arguments and the same prefill bucket,
  but from a local snapshot of the pinned revision, with its own
  registration, one decode bucket (`num_seqs_buckets: [4]`) and the logit
  arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- Dataset evaluation (for example GSM8K or MMLU), latency and throughput.
- Other checkpoints of the architecture, including `Qwen/Qwen2-7B` and the
  Qwen2.5 checkpoints.
