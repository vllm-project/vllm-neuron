# Contrib Model: Llama-3.3-Nemotron-Super-49B-v1 (Text)

[Llama-3.3-Nemotron-Super-49B-v1](https://huggingface.co/nvidia/Llama-3_3-Nemotron-Super-49B-v1)
is a 49B parameter dense decoder-only language model derived from
Llama-3.3-70B-Instruct by a neural architecture search (architecture
`DeciLMForCausalLM`, `model_type: nemotron-nas`). Each of its 80 layers has its
own geometry, given by `block_configs` in `config.json`: 49 layers have
grouped-query attention with 64 query heads and 8 KV heads (head_dim 128), the
other 31 layers have no attention block, and the SwiGLU MLP width differs from
layer to layer (2816 to 28672). It has hidden size 8192, RMSNorm, RoPE with
Llama-3 scaling and a 128256-id vocabulary with an untied LM head. This folder
serves the checkpoint with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the parallel layout
and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

**Checkpoint license.** The model card names the NVIDIA Open Model License as
the governing terms of the weights, with the Llama 3.3 Community License
Agreement as additional information (the `license` field of the checkpoint is
`other`). Read both before you use the weights. The code in this folder is
Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/nemotron_nas
```

The install adds a `vllm.general_plugins` entry point (`nemotron_nas_neuron`)
that registers `DeciLMForCausalLM` in every vLLM process (the front end, the
engine core and each Neuron worker), so `vllm serve` and `LLM(...)` with
tensor parallelism find it with no other setup. `pip uninstall
vllm-neuron-contrib-nemotron-nas` removes it.

vLLM 0.32.0 registers `DeciLMForCausalLM` itself
(`vllm/model_executor/models/nemotron_nas.py`). While this package is
installed, its registration replaces that entry for the architecture string.
Compared with vLLM's class, this implementation runs BF16 weights only (the
factory rejects quantized checkpoints), supports only full-attention, no-op
attention and dense MLP blocks (it rejects a no-op or linear-replacement MLP
block, a linear-replacement attention block, a sliding window and sink
tokens), takes `input_ids` only (no `inputs_embeds`), and has no LoRA and no
pipeline parallelism.

### Serve with the OpenAI-compatible server

The configuration below runs on one trn2.48xlarge node at TP 8 and LNC 2
(`"logical_nc_config": 2`). At TP 8 the BF16 weights take about 12.5 GB
(11.6 GiB) per rank. At the vLLM Neuron 0.32.0.1.3.0 default of LNC 1 a rank
has 12 GiB of HBM, which leaves almost nothing for the KV cache and the
compiled graphs, so the configuration sets LNC 2: a logical NeuronCore is two
physical NeuronCores with 24 GiB of HBM. A trn2.48xlarge has 64 logical
NeuronCores at LNC 2, and TP 8 uses 8 of them (16 physical NeuronCores).
This is the command of the serve smoke in the validation report:

```bash
NEURON_LOGICAL_NC_CONFIG=2 \
VLLM_ENGINE_READY_TIMEOUT_S=10800 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
vllm serve nvidia/Llama-3_3-Nemotron-Super-49B-v1 \
    --revision 387156d8d6868c19f3472fa607aa9bfc4f662333 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"num_batched_tokens_buckets": [2048]}}'
```

- `--trust-remote-code` is required: the checkpoint config is HuggingFace
  remote code (`configuration_decilm.py`), and transformers has no built-in
  class for `model_type` `nemotron-nas`.
- `--max-model-len 2048` is the model length of the integration test. It is
  below the checkpoint's `max_position_embeddings` (131072), so no
  `VLLM_ALLOW_LONG_MAX_MODEL_LEN` is needed. Model lengths above 2048 are
  untested. The logits are validated only for the two short prompts of the
  integration test; accuracy at longer prompts is untested. The serve smoke
  of the validation report also sends one 1,454-token prompt, with no logit
  or text check.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills every
  prompt in one step with flash attention over the prompt.
  `num_batched_tokens_buckets` `[2048]` keeps prefill to one 2048-token graph.
  The factory refuses a `--max-num-batched-tokens` below `--max-model-len`
  unless `kv_segment_size_buckets` turns on segmented prefill, because a prompt
  would then prefill in more than one step; segmented prefill is not run on
  device.
- Prefix caching and asynchronous scheduling are off in every tested run.
- The first start compiles the 80-layer graphs. In the validation run the
  server's graph extraction, compilation and warmup took 306 s, below vLLM's
  600 s engine start timeout. `VLLM_ENGINE_READY_TIMEOUT_S`,
  `NEURON_LIBTORCH_COMPILATION_TIMEOUT` (600 s per graph by default) and
  `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` (300 s per model execution by
  default) raise those limits as a margin; the validation run set them as
  above. `NEURON_LOGICAL_NC_CONFIG=2` sets the same degree as
  `logical_nc_config`.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "nvidia/Llama-3_3-Nemotron-Super-49B-v1",
        "prompt": "The color of the sky is",
        "max_tokens": 32
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model. Set
`NEURON_LOGICAL_NC_CONFIG=2` in the environment as for `vllm serve`:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="nvidia/Llama-3_3-Nemotron-Super-49B-v1",
    revision="387156d8d6868c19f3472fa607aa9bfc4f662333",
    trust_remote_code=True,
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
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

# Your copy of contrib/models/nemotron_nas/src/, under whatever name you gave it.
from your_package.factory import DeciLMForCausalLM

ModelRegistry.register_model("DeciLMForCausalLM", DeciLMForCausalLM)
```

That registration reaches vLLM's engine-core and worker processes only
because the offline path starts them with the `fork` start method, the default
for a Python script. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a child
re-imports from scratch and resolves vLLM's own `DeciLMForCausalLM` entry; use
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
| Trn2 | Working (TP 8, LNC 2) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only, on one
`trn2.48xlarge` at TP 8 and LNC 2. Everything outside the tested cell is
untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/nvidia/Llama-3_3-Nemotron-Super-49B-v1>, revision
  `387156d8d6868c19f3472fa607aa9bfc4f662333`. The tests pin this revision.

Other `DeciLMForCausalLM` (`model_type: nemotron-nas`) checkpoints were not
tested. The config and the factory reject a non-BF16 checkpoint, a checkpoint
with a `quantization_config`, a `neuron_config` `quantization` other than
`bf16`, a RoPE type other than `default` and `llama3`, an activation other than
SiLU, attention or MLP biases, a `block_configs` list whose length is not the
layer count, and the block features that the implementation does not have
(linear-replacement attention or MLP, a no-op MLP, a sliding window, sink
tokens and sparsity). The model rejects a tensor parallel size that is not a
multiple of the KV head count of every attention layer (it keeps one KV head
on each rank), or that does not split the query heads, the MLP width of every
layer or the vocabulary evenly; for this checkpoint it accepts TP 8, 16, 32
and 64. The factory also rejects a KV cache dtype other than BF16.

## Testing

The tests read the checkpoint from `NEMOTRON_NAS_CHECKPOINT_DIR`, a local copy
of the pinned revision. Without it, the integration test downloads the pinned
revision (about 100 GB) from the HuggingFace hub. The unit tests need no
download: they use the pinned `config.json` (kept in
`test/nemotron_nas_test_utils.py`) and tiny random-weight checkpoints.

Every contrib folder has a `test/integration/test_model.py`, so run one model
folder per pytest invocation, or pass `--import-mode=importlib`.

### Integration test

Serves the model through vLLM on Neuron at TP 8 and LNC 2 on one node, with
the offline `LLM(...)` API, and validates the raw logits of 16 decoded tokens
for 2 short prompts against a reference on the host CPU (an FP32 baseline and
a BF16 pass teacher-forced along the FP32 tokens). transformers has no
built-in class for this architecture, and the checkpoint's modeling code is
written for transformers 4.x, so the reference is `test/decilm_reference.py`,
an independent torch transcription of that modeling code. The test runs two
cases, `[1-2048]` (batch 1) and `[4-2048]` (batch 4, four copies of each
prompt), both at a 2048-token model length; each prompt prefills in one step.
Every attention layer is full causal attention (no sliding window, chunked or
local attention, and no ALiBi), and the Llama-3 RoPE scaling changes the
rotary frequencies for every position, so the test has no long-prompt case.
The tolerance map is the bf16 dense-golden map of the template (argmax bound
1e-5; top-5 0.03, top-50 0.05, top-1000 0.08, all 0.09). The test asserts
`result.passed` of `multi_prompt_logit_validation`: every prompt passes the
two-way check against the tolerance map, or the aggregate σ-ratio is at most
1.0, or the aggregate Bhattacharyya check passes. It needs 8 logical
NeuronCores at LNC 2, which are 16 physical NeuronCores:

```bash
NEURON_LOGICAL_NC_CONFIG=2 \
NEMOTRON_NAS_CHECKPOINT_DIR=/path/to/Llama-3_3-Nemotron-Super-49B-v1 \
    pytest contrib/models/nemotron_nas/test/integration/test_model.py \
    -v -s --timeout=21600
```

A first run computes the references on the host CPU (the FP32 reference holds
about 200 GB of weights in host memory, the BF16 one about 100 GB, one after
the other) and compiles the TP 8 graphs. In the validation run the
references took 144 s, and graph extraction, compilation and warmup took
about 214 s per case. The test raises `VLLM_ENGINE_READY_TIMEOUT_S`,
`NEURON_LIBTORCH_COMPILATION_TIMEOUT` and
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` unless they are already set. Set
`VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the references for later runs.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint download are needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/nemotron_nas/test/unit/ -v -s --timeout=3600
```

- `test_loading.py`: the registration contract (architecture string, vLLM's
  model protocol, `src/plugin.py` and the `pyproject.toml` entry point), the
  config parse of the pinned `config.json` in four forms (dict, JSON file,
  the transformers 5 `rope_parameters` layout, dataclass block configs), the
  factory checks (dtype, quantization, activation, biases, RoPE type, block
  features, chunked prefill without segmented prefill, FP8 KV cache), the
  model built on the meta device at TP 8, 16, 32 and 64 (per-rank shapes, KV
  head replicas, one KV cache per attention layer), the refused TP sizes, the
  weight mapping against the 568 tensors of the checkpoint index, a TP 2 and
  TP 4 CPU load of a tiny random-weight checkpoint checked slice by slice, and
  the pinned revision.
- `test_components.py`: the Llama-3 scaled RoPE tables against the reference
  formula, the padded-prefill KV write (slot -1 goes to the null block), and
  a tiny random-weight 3-layer model (two attention layers with 2 and 1 KV
  heads around a no-op attention layer) compared three-way with the torch
  reference: single-step prefill and decode at TP 2 and TP 4, and a
  segmented (chunked) prefill in 512-token chunks then decode at TP 2.

The CPU run of the validation report, on vLLM Neuron 0.32.0.1.3.0, gives 46
passed, 0 failed, 0 skipped.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_nemotron_nas_src`, so the folder keeps working when it is copied into
an application. `test/nemotron_nas_test_utils.py` holds the pinned config and
the checkpoint helpers, `test/decilm_reference.py` the torch reference, and
`test/conftest.py` puts the `test/` directory on `sys.path` and shuts down the
plugin's `MPExecutor` worker pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 8 and LNC 2: the CPU unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint:
[nvidia/Llama-3_3-Nemotron-Super-49B-v1](https://huggingface.co/nvidia/Llama-3_3-Nemotron-Super-49B-v1)
at revision `387156d8d6868c19f3472fa607aa9bfc4f662333`, the revision that the
tests pin. The integration test read a local snapshot of that revision
through `NEMOTRON_NAS_CHECKPOINT_DIR`. The server read the Hub id with
`--revision 387156d8d6868c19f3472fa607aa9bfc4f662333`.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance. The
environment of the integration test and of the server had
`NEURON_LOGICAL_NC_CONFIG=2`, `VLLM_ENGINE_READY_TIMEOUT_S=10800`,
`NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600` and
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600`, and both set
`"logical_nc_config": 2`. The validation run did not set
`VLLM_NEURON_BACKEND`, and the plugin logs
`Using default optimization level O2 on the Neuron native route`. Every
worker logs `trn2, LNC 2`, 24.00 GiB of HBM per logical NeuronCore,
11.61 GiB of model weights per rank, and 11.62 GiB used with 12.38 GiB free
after the load. TP 8 uses 8 of the 64
logical NeuronCores of the instance at LNC 2 (16 physical NeuronCores). vLLM
logs a KV cache of 283,488 tokens in both integration cases and in the
server. pytest ran the integration test with `--timeout=21600`. The first
case computed the references on the host CPU in 144.29 s, and the second case
read them back from the golden cache. Graph extraction, compilation and
warmup took 213.47 s and 213.61 s in the two cases and 305.99 s in the
server.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, `VLLM_NEURON_BACKEND` not set (the native route is the default) | 46 passed, 0 failed, 0 skipped (17.84 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 2, BF16, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket), 2 prompts of 7 and 12 tokens (with the BOS token) × 16 greedy tokens, on-device greedy sampling | PASSED (450.634 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. The aggregate σ-ratio 0.9793 ≤ 1.0 and `agg_bc` PASS hold as well. `pp_max_l2_1.5x` 2/2 and `pp_max_linf_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (423.282 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence in any row. The aggregate σ-ratio is 1.0143, above 1.0, and `agg_bc` is FAIL, so the two-way check alone passes the case. `pp_max_l2_1.5x` 2/2 and `pp_max_linf_1.5x` 1/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/nemotron_nas` (the entry point `nemotron_nas_neuron.plugin:register` registers the model) | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,454-token prompt (a synthetic ledger of 54 trade records and a question), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,454 prompt tokens, 512 completion tokens, `finish_reason` `length`, 13.4 s |

pytest reports `2 passed` for the integration test in 874.83 s. The
long-prompt smoke prefills its prompt in one step (1,454 tokens are within the
2,048-token prefill bucket) and ends at 1,966 of the 2,048 positions. It
checks the prompt length, the completion length and the finish reason only;
the logit test is the accuracy check. The first 60 characters of its
completion are
`' Below is a detailed report summarizing the ledger by depot,'`. The
completion then has a `### **Depot Summary Report**` heading and numbered
depot sections: the recorded head shows `#### **1. Quito Depot**` and the
recorded tail `#### **4. Tbilisi Depot**`. The smoke does not check the
content.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0071 at token 1 | 0.0072 at token 13 | 0.0076 at token 14 | 0.0085 at token 0 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0062 at token 12 | 0.0064 at token 4 | 0.0073 at token 1 | 0.0077 at token 14 | none (max 0.0000) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0065 at token 13 (row 0) | 0.0065 at token 13 (row 0) | 0.0081 at token 3 (row 0) | 0.0117 at token 3 (row 0) | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0063 at token 11 (row 1) | 0.0065 at token 9 (row 1) | 0.0074 at token 1 (row 0) | 0.0111 at token 14 (row 0) | none in any of the 4 rows (max 0.0000) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the per-row maxima of prompt 1 are the same in all
4 rows. For prompt 2, rows 0, 2 and 3 have the same maxima (K5 0.0060, K50
0.0060, K1000 0.0074, All 0.0111), and row 1 differs (K5 0.0063, K50 0.0065,
K1000 0.0074, All 0.0081). Generated token 0 comes from the prefill and has
the same errors against FP32 in both cases (row 0, table below); the later
tokens come from the decode graph, which `[4-2048]` compiles for 4 rows, and
their maxima differ from those of `[1-2048]`. Before it compares, the
validator removes a constant shift from the logits; the largest shift was
0.027108 and 0.017205 (prompts 1 and 2) in `[1-2048]`, and 0.022731 and
0.028836 in `[4-2048]`. The FP32 reference continues the prompts with
`' blue. The color of the grass is green. The color of the sun is'` and
`' from its invention in the 15th century to the digital age.\nThe printing'`.

No generated token of either prompt has an argmax divergence in either case:
the Neuron greedy token equals the CPU BF16 argmax at every token. The
validator follows the FP32 greedy sequence, and it prompts again only after
the first token where the Neuron greedy token differs from the FP32 token.
For prompt 2 the log shows one generate call in each case, so the Neuron
greedy tokens equal the FP32 greedy tokens at all 16 positions, in every
batch row. For prompt 1 the log shows two generate calls in each case.
vLLM's progress bar gives the input rate and the duration of each call, and
their product is 7 prompt tokens per row for the first call and 9 for the
second. The second call therefore starts after generated tokens 0 and 1, so
the Neuron greedy token differs from the FP32 token `'.'` at generated token
1 of prompt 1. Neuron matches the CPU BF16 argmax at that token, so the CPU
BF16 reference differs from FP32 there as well. The log does not record the
logits of the candidate tokens.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio, the RMS of the Neuron error
against FP32 over the RMS of the CPU BF16 error, is 0.9793 in `[1-2048]`,
which passes the σ-ratio rule as well, and 1.0143 in `[4-2048]`, which does
not. `agg_bc` is PASS in `[1-2048]` (the lowest cross-prompt Bhattacharyya
coefficient is 0.9966, token 2) and FAIL in `[4-2048]`, where generated
token 14 has 0.9854, below 0.99; every other token is above 0.99. The test
asserts only `result.passed`; the per-prompt FP32 checks `pp_max_linf_1.5x`
and `pp_max_l2_1.5x`, which the log prints for information, are 2/2 and 2/2
in `[1-2048]`, and 1/2 and 2/2 in `[4-2048]`.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0075 (token 2) | 0.0067 (token 0) | 0.89x | 0.0146 (token 5) | 0.0145 (token 5) | 0.99x |
| `[1-2048]` | 2/2 | 0.0071 (token 6) | 0.0068 (tokens 6 and 14) | 0.96x | 0.0151 (token 1) | 0.0152 (token 1) | 1.01x |
| `[4-2048]` | 1/2 | 0.0075 (token 2) | 0.0077 (token 3) | 1.03x | 0.0146 (token 5) | 0.0140 (token 5) | 0.96x |
| `[4-2048]` | 2/2 | 0.0071 (token 6) | 0.0126 (token 14) | 1.77x | 0.0151 (token 1) | 0.0163 (token 6) | 1.08x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. In
`[1-2048]` it holds for both prompts in L-inf and in L2. In `[4-2048]` it
holds for both prompts in L2, and in L-inf for prompt 1 only (1.77x for
prompt 2); `pp_max_linf_2.0x` is 2/2.

Token by token, no generated token of `[1-2048]` has a Neuron error above
1.5 × the CPU BF16 error: the largest ratios are 1.35x in L-inf (prompt 1,
tokens 0 and 9) and 1.08x in L2 (prompt 2, token 4). In `[4-2048]`, row 0,
two tokens are above 1.5x: prompt 1, token 9, in L-inf (1.70x: 0.0070
against 0.0041), and prompt 2, token 14, in L-inf (2.28x: 0.0126 against
0.0055) and in L2 (1.51x: 0.0089 against 0.0059). The same token of prompt 2
has 0.0068 (1.24x) in L-inf in `[1-2048]`. The per-token checks that the log
prints for information are `pp_tok_linf_1.5x` 2/2, `pp_tok_l2_1.5x` 2/2,
`pp_tok_linf_2.0x` 2/2 and `pp_tok_l2_2.0x` 2/2 in `[1-2048]`, and 0/2, 1/2,
1/2 and 2/2 in `[4-2048]`. The static checks `pp_static_0.03` and
`pp_static_0.05` are 2/2 in both cases. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The smoke
checks that each request returns a non-empty output; it does not compare the
text with a reference. Each request returned 32 completion tokens.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris, which is also the most populous city in the country.'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' \n    fib_sequence = [0, 1]\n    while len(fib_sequence) < n:'` |

One more request sent all 3 prompts at `max_tokens` 16. It returned a prefix
of each output above.

### Exceptions

Not tested or not supported:

- TP sizes other than 8 on Neuron (TP 16, 32 and 64 are only built on the
  meta device in the CPU unit tests, and TP 2 and TP 4 run there only on a
  tiny random-weight model), LNC 1, more than one node, Trn3, other vLLM
  Neuron and Neuron SDK versions, and other checkpoints of the architecture.
- Accuracy of prompts longer than the two short prompts of the integration
  test (7 and 12 tokens, each with 16 generated tokens).
  The long-prompt serve smoke (one 1,454-token prompt, 512 generated tokens)
  checks only the token counts and the finish reason, not the logits or the
  text. Model lengths above 2048 tokens (the checkpoint allows 131072) are
  untested, including every length past the 8192-token
  `original_max_position_embeddings` of the RoPE scaling. The CPU RoPE test
  checks the scaled tables against the reference formula, but no Neuron run
  goes past 2048 positions.
- Batch sizes other than 1 and 4 in the logit test, and batches that hold
  different prompts: the logit test puts the same prompt in every batch row,
  and the 3-prompt serve request is not compared with a reference.
- Segmented (chunked) prefill on Neuron: it runs only in the CPU unit tests.
- Prefix caching, asynchronous scheduling, non-greedy on-device sampling,
  speculative decoding, LoRA and pipeline parallelism.
- Quantization and the FP8 KV cache: the factory refuses both (BF16 only).
- Not implemented: `inputs_embeds`, multimodal input, and the
  `block_configs` features listed under Example Checkpoints.
- The offline `LLM(...)` example under Usage was not run as written. The
  `[4-2048]` case of the integration test builds `LLM(...)` with the same
  parallelism, length, batch and LNC arguments and the same prefill bucket,
  but from a local snapshot of the pinned revision, with its own
  registration, one decode bucket (`num_seqs_buckets: [4]`) and the logit
  arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`, greedy
  on-device sampling).
- Dataset evaluation (for example GSM8K or MMLU), latency and throughput.
- The integration test packs logits with its own `_full_vocab_generate_fn`
  instead of the plugin's `create_offline_vllm_generate_fn`, because the
  model scores 128256 ids and the tokenizer reports 128000 base tokens; see
  the function's docstring. The comparison and the tolerance map are the
  plugin's.
