# Contrib Model: GLM-4-9B-Chat (Text)

Serve [GLM-4-9B-Chat](https://huggingface.co/zai-org/glm-4-9b-chat-hf) with
vLLM on AWS Trainium2 through the `vllm-neuron` plugin, in BF16 with tensor
parallelism. This folder targets the transformers-format release
(`zai-org/glm-4-9b-chat-hf`, architecture `GlmForCausalLM`): a 9.4B parameter
dense decoder with 40 layers, grouped-query attention (32 query heads, 2 KV
heads) with a QKV bias, and partial interleaved RoPE. The implementation is in
`src/`, and [src/README.md](src/README.md) describes the architecture, the
load-time RoPE permutation and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

**Checkpoint license.** The weights are released under the glm-4-9b License
(the checkpoint's `LICENSE` file), not an open-source license: academic
research use is allowed, commercial use requires registration with the
licensor, and the license adds attribution and use restrictions. The code in
this folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/glm
```

The install adds a `vllm.general_plugins` entry point (`glm_neuron`) that
registers `GlmForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. `pip uninstall vllm-neuron-contrib-glm`
removes it.

vLLM 0.32.0 registers `GlmForCausalLM` itself, through its Transformers
modeling backend. While this package is installed, its registration replaces
that entry. Compared with vLLM's entry, this implementation runs BF16 weights
only, takes `input_ids` only (no `inputs_embeds`), and has no LoRA and no
pipeline parallelism.

### Serve with the OpenAI-compatible server

These are the flags of the tested serve run, on one trn2.48xlarge at TP 8 and
LNC 1 (`"logical_nc_config": 1`, the default of vLLM Neuron 0.32.0.1.3.0, set
explicitly). `--host 127.0.0.1` keeps the server local to the host; it listens
on port 8000.

```bash
vllm serve zai-org/glm-4-9b-chat-hf \
    --revision 8599336fc6c125203efb2360bfaf4c80eef1d1bf \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [1024]}}'
```

- `--max-num-batched-tokens 1024` below `--max-model-len` turns on segmented
  (chunked) prefill: a longer prompt prefills in 1024-token chunks, and each
  chunk attends to the KV cache of the earlier ones. The
  `num_batched_tokens_buckets` entry keeps prefill to one 1024-token graph.
- The first start compiles the 40-layer graphs, which can take longer than
  vLLM's 600 s engine start timeout and the 600 s compile timeout of one
  graph. Raise them with `VLLM_ENGINE_READY_TIMEOUT_S=7200` and
  `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`. The tested run also set
  `NEURON_LOGICAL_NC_CONFIG=1`.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "zai-org/glm-4-9b-chat-hf",
        "prompt": "The color of the sky is",
        "max_tokens": 32
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="zai-org/glm-4-9b-chat-hf",
    revision="8599336fc6c125203efb2360bfaf4c80eef1d1bf",
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=1024,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {"num_batched_tokens_buckets": [1024]},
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

# Your copy of contrib/models/glm/src/, under whatever name you gave it.
from your_package.factory import GlmForCausalLM

ModelRegistry.register_model("GlmForCausalLM", GlmForCausalLM)
```

The registration reaches the engine core and the workers only when they are
forked, the default for a Python script; under
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, use the package install.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 8, LNC 1) | Not tested |

## Example Checkpoints

- <https://huggingface.co/zai-org/glm-4-9b-chat-hf> — the only checkpoint with
  recorded runs. The tests pin revision
  `8599336fc6c125203efb2360bfaf4c80eef1d1bf`.

Other `GlmForCausalLM` (`model_type: glm`) checkpoints, for example the base
model `zai-org/glm-4-9b-hf`, have the same architecture, but none was run. The
factory rejects a non-BF16 or quantized checkpoint, non-default RoPE and an
activation other than SiLU (see `src/README.md`). The `zai-org/glm-4-9b-chat`
release uses remote code (`ChatGLMModel`, `model_type: chatglm`) and is not
this architecture.

## Testing

The tests read the checkpoint from `GLM4_CHECKPOINT_PATH`, a local copy of the
pinned revision. Without it, the integration test downloads the pinned
revision (about 19 GB) from the HuggingFace hub, and the unit tests download
only the metadata files (`config.json`, the weight index and the tokenizer,
about 20 MB).

The integration test serves the model through vLLM on Neuron with the offline
`LLM(...)` API at TP 8 and LNC 1, and validates the raw logits of 16 greedy
tokens for 2 short prompts against a HuggingFace FP32 baseline and a BF16
reference teacher-forced along the FP32 tokens. It runs `[1-2048]` (batch 1)
and `[4-2048]` (batch 4, four copies of each prompt), both at a 2048-token
model length with a 1024-token prefill chunk, and asserts `result.passed` of
`multi_prompt_logit_validation` with the bf16 tolerance map (argmax bound
1e-5; top-5 0.03, top-50 0.05, top-1000 0.08, all 0.09). GLM-4 has full causal
attention on every layer, so the test has no long-prompt case. It needs 8
NeuronCores:

```bash
GLM4_CHECKPOINT_PATH=/path/to/glm-4-9b-chat-hf \
    pytest contrib/models/glm/test/integration/test_model.py \
    -v -s --timeout=7200
```

A first run computes the HuggingFace references on the host CPU (the FP32
model alone takes about 38 GB of host memory) and compiles the TP 8 graphs.
The test raises `VLLM_ENGINE_READY_TIMEOUT_S`,
`NEURON_LIBTORCH_COMPILATION_TIMEOUT` and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`
unless they are already set. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the
references for later runs.

### Unit tests

No Neuron hardware is needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/glm/test/unit/ -v -s --timeout=3600
```

- `test_glm_cpu.py`: the registration contract and entry point, the config
  parse, the factory and TP size checks, RoPE and RMSNorm against HF, a
  compiled rotary graph with no in-place write, the TP 8 QKV and gate/up
  loaders (also for a meta-built model), the weight mapping against the
  checkpoint index, and the padded-prefill KV write and block table.
- `test_glm_cpu.py::test_glm_full_model_load_and_prefill_logits_cpu`, only
  when `GLM4_CHECKPOINT_PATH` is set: a 40-layer TP 8 CPU load of the real
  weights, then prefill logits compared three-way with HF.
- `test_tiny_glm_e2e.py`: the whole vLLM pipeline (load, prefill, decode,
  greedy sampling) at TP 4 on a random-weight 2-layer GLM with the per-rank
  attention layout of the real model at TP 8, against HF.

Without `GLM4_CHECKPOINT_PATH` the CPU run gives 49 passed, 1 skipped.

### Test layout

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name `contrib_glm_src`,
so the folder keeps working when it is copied into an application.
`test/glm_test_utils.py` holds the shared checkpoint helpers, and
`test/conftest.py` puts the `test/` directory on `sys.path` and shuts down the
plugin's `MPExecutor` worker pool at the end of the session. Every contrib
model has a `test/integration/test_model.py`, so run one model folder per
pytest invocation, or pass `--import-mode=importlib`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint revision `8599336fc6c125203efb2360bfaf4c80eef1d1bf`, from a local
snapshot (`GLM4_CHECKPOINT_PATH`) for the tests and by Hub id with `--revision`
for the server. The integration test and the server ran with
`NEURON_LOGICAL_NC_CONFIG=1`, `VLLM_ENGINE_READY_TIMEOUT_S=7200` and
`NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`. Each worker logged `Neuron HBM:
2.25 GiB used, 9.75 GiB free (trn2, LNC 1)`, on 8 of the 128 logical
NeuronCores of the instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` (default `neuron_native` route), `GLM4_CHECKPOINT_PATH` set | 50 passed, 0 failed, 0 skipped (50.48 s), including `test_glm_full_model_load_and_prefill_logits_cpu[8]` (16.30 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, 1,024-token prefill chunk, 2 prompts of 8 and 13 tokens × 16 greedy tokens | PASSED (251.006 s) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (330.503 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/glm` | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, a 1,457-token prompt (a synthetic ledger of 52 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: two prefill chunks, 512 completion tokens (1,969 of the 2,048 positions), `finish_reason` `length`, 6.0 s |

The prompt lengths include the two prefix tokens (`[gMASK]` and `<sop>`) that
the tokenizer adds. The integration test took 582.42 s for both cases; engine
start, mostly graph compilation, took 157.04 s and 132.46 s, and 200.34 s for
the server. The long-prompt smoke checks only the lengths and the finish
reason; its completion starts
`'Report: Summary of Trade Records by Depot\n\nIntroduction:\nThi'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0110 at token 14 | 0.0146 at token 14 | 0.0177 at token 10 | 0.0193 at token 14 | 0.0000 (one divergence, at token 14) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0094 at token 5 | 0.0112 at token 11 | 0.0112 at token 11 | 0.0153 at token 11 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0110 at token 14 | 0.0146 at token 14 | 0.0177 at token 10 | 0.0193 at token 14 | 0.0000 (one divergence, at token 14, in each row) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0094 at token 5 | 0.0112 at token 11 | 0.0112 at token 11 | 0.0153 at token 11 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token, from 0. All 4
batch rows of `[4-2048]` give the same values as `[1-2048]`. At token 14 of
prompt 1 Neuron's greedy token is not the CPU BF16 argmax, but the two tokens
tie in Neuron's BF16 logits (gap 0.0000, within 1 BF16 ULP), and the validator
continues along the FP32 reference tokens.

Both cases pass on the per-prompt two-way check (2/2 prompts). The aggregate
σ-ratio is 1.0745 (> 1.0) and `agg_bc` is FAIL in both: the cross-prompt
Bhattacharyya coefficient is below 0.99 at tokens 6 (0.9830) and 15 (0.9845).

Error against the FP32 reference (max over the 16 generated tokens), the same
in both cases (`[4-2048]`: batch row 0, the only row the log prints):

| Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|
| 1/2 | 0.0154 | 0.0180 | 1.17x | 0.0133 | 0.0141 | 1.06x |
| 2/2 | 0.0107 | 0.0132 | 1.23x | 0.0093 | 0.0103 | 1.11x |

Informational checks, not asserted, both cases: `pp_max_linf_1.5x` 2/2,
`pp_max_l2_1.5x` 2/2, `pp_tok_linf_1.5x` 0/2, `pp_tok_l2_1.5x` 1/2,
`pp_tok_linf_2.0x` 1/2, `pp_tok_l2_2.0x` 2/2. The largest per-token ratios are
2.28x (L-inf) and 1.54x (L2), at token 15 of prompt 1, after the divergence.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output. One request with all 3 prompts at
`max_tokens` 16 returned a prefix of each output.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of France is Paris. The capital of Franc'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `'Here is a simple implementation of the Fibonacci sequence in'` |

### Model configuration

The tested configuration is TP 8 and LNC 1 on one node, BF16, a maximum model
length of 2048 with a 1024-token prefill chunk (segmented prefill, one
`num_batched_tokens_buckets` entry), `--max-num-seqs` 1 or 4, prefix caching
off and async scheduling off.

### Exceptions

- **Not run on Neuron:** TP sizes other than 8 (TP 4 runs only in the CPU unit
  tests, on a tiny random-weight model), LNC 2, Trn3, and vLLM Neuron versions
  other than 0.32.0.1.3.0.
- **Context.** The logits are validated only for the first 16 generated tokens
  of the two short prompts, at batch 1 and 4. A multi-chunk prefill ran only in
  the long-prompt smoke, without a reference comparison. The checkpoint allows
  131072 positions, but no Neuron run goes past 1,969; model lengths other
  than 2048 are untested.
- **Untested paths:** flash-attention prefill (`max_num_batched_tokens >=
  max_model_len`), prefix caching, asynchronous scheduling, non-greedy
  on-device sampling, speculative decoding and the FP8 KV cache.
- **Not implemented:** quantized weights, LoRA, `inputs_embeds`, pipeline
  parallelism and multimodal input.
- **No dataset evaluation** (for example GSM8K or MMLU). The offline
  `LLM(...)` example and the `curl` request under Usage were not run as
  written.
- **Logit packing.** The integration test packs logits with its own
  `_full_vocab_generate_fn` instead of the plugin's
  `create_offline_vllm_generate_fn`, because the model scores 151552 ids and
  the tokenizer has 151329 base tokens. The comparison and the tolerance map
  are the plugin's.
