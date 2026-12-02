# Contrib Model: GLM-4-9B-Chat (Text)

[GLM-4-9B-Chat](https://huggingface.co/zai-org/glm-4-9b-chat-hf) is a 9.4B
parameter dense decoder-only language model: 40 layers, hidden size 4096,
grouped-query attention with 32 query heads and 2 KV heads (head_dim 128) and
a QKV bias, partial interleaved RoPE over half of each head, a SwiGLU MLP of
size 13696, RMSNorm and a 151552-id vocabulary with an untied LM head. This
folder serves the transformers-format release (`zai-org/glm-4-9b-chat-hf`,
architecture `GlmForCausalLM`) with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, in BF16 with tensor parallelism. The implementation is
in `src/`, and [src/README.md](src/README.md) describes the architecture, the
load-time RoPE permutation and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

**Checkpoint license.** The checkpoint is released under the glm-4-9b License
(the `LICENSE` file of the checkpoint), not an open-source license. It allows
academic research use; commercial use requires registration with the
licensor, and the license adds attribution and use restrictions. Read it
before you use the weights. The code in this folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/glm
```

The install adds a `vllm.general_plugins` entry point (`glm_neuron`) that
registers `GlmForCausalLM` in every vLLM process (the front end, the engine
core and each Neuron worker), so `vllm serve` and `LLM(...)` with tensor
parallelism find it with no other setup. `pip uninstall
vllm-neuron-contrib-glm` removes it.

vLLM 0.32.0 registers `GlmForCausalLM` itself and serves it through its
Transformers modeling backend (`TransformersForCausalLM`). While this package
is installed, its registration replaces that entry for the architecture
string. Compared with vLLM's entry, this implementation runs BF16 weights only
(the factory rejects quantized checkpoints), takes `input_ids` only (no
`inputs_embeds`), and has no LoRA and no pipeline parallelism.

### Serve with the OpenAI-compatible server

The configuration below runs on one trn2.48xlarge node at TP 8 and LNC 1
(`"logical_nc_config": 1`, the default of vLLM Neuron 0.32.0.1.3.0, set
explicitly). TP 8 uses 8 of the node's 128 logical NeuronCores; at LNC 1 a
logical NeuronCore is one physical NeuronCore with 12 GiB of HBM, and the
workers of the validation run log 2.25 GiB of model weights per rank. These
are the flags of the serve smoke in the validation report:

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

- `--max-model-len 2048` is the model length of the integration test. It is
  below the checkpoint's `max_position_embeddings` (131072), so no
  `VLLM_ALLOW_LONG_MAX_MODEL_LEN` is needed. Model lengths above 2048 are
  untested. The logits are validated only for the two short prompts of the
  integration test; accuracy at longer prompts is untested.
- `--max-num-batched-tokens 1024` below `--max-model-len` turns on segmented
  (chunked) prefill: a prompt longer than 1024 tokens prefills in 1024-token
  chunks, and each chunk attends to the KV cache of the earlier chunks. The
  prompts of the integration test fit in one chunk; the 1,457-token prompt of
  the long-prompt serve smoke takes two. `num_batched_tokens_buckets`
  `[1024]` keeps prefill to one 1024-token graph.
- Prefix caching and asynchronous scheduling are off in every tested run.
- The first start compiles the 40-layer graphs, which can take longer than
  vLLM's 600 s engine start timeout. Raise it with
  `VLLM_ENGINE_READY_TIMEOUT_S=7200`, and the 600 s compile timeout of one
  graph with `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`. The serve smoke of
  the validation report sets both, and `NEURON_LOGICAL_NC_CONFIG=1` to the
  same degree as `logical_nc_config`.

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

That registration reaches vLLM's engine-core and worker processes only
because the offline path starts them with the `fork` start method, the default
for a Python script. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a child
re-imports from scratch and resolves vLLM's own `GlmForCausalLM` entry; use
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

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/zai-org/glm-4-9b-chat-hf>, revision
  `8599336fc6c125203efb2360bfaf4c80eef1d1bf`. The tests pin this revision.

Other `GlmForCausalLM` (`model_type: glm`) checkpoints, for example the base
model `zai-org/glm-4-9b-hf`, have the same architecture, but none was tested.
The factory rejects a non-BF16 checkpoint, a checkpoint with a
`quantization_config`, a `neuron_config` `quantization` other than `bf16`, a
RoPE type other than the default, an activation other than SiLU and a rotary
dimension that is odd or larger than the head. The model rejects a tensor
parallel size that does not split the query heads, the KV heads, the MLP size
or the vocabulary evenly. The `zai-org/glm-4-9b-chat` release uses remote code
(`ChatGLMModel`, `model_type: chatglm`) and is not this architecture.

## Testing

The tests read the checkpoint from `GLM4_CHECKPOINT_PATH`, a local copy of the
pinned revision. Without it, the integration test downloads the pinned
revision (about 19 GB) from the HuggingFace hub, and the unit tests download
only the metadata files (`config.json`, the weight index and the tokenizer,
about 20 MB).

Every contrib folder has a `test/integration/test_model.py`, so run one model
folder per pytest invocation, or pass `--import-mode=importlib`.

### Integration test

Serves the model through vLLM on Neuron at TP 8 and LNC 1 on one node, with
the offline `LLM(...)` API, and validates the raw logits of 16 decoded tokens
for 2 short prompts against a HuggingFace reference (an
FP32 baseline and a BF16 pass teacher-forced along the FP32 tokens). It runs
two cases, `[1-2048]` (batch 1) and `[4-2048]` (batch 4, four copies of each
prompt), both at a 2048-token model length with a 1024-token prefill chunk;
each prompt prefills in one chunk. GLM-4 has full causal attention on every
layer (no sliding window, chunked or local attention, and no ALiBi), so the
test has no long-prompt case. The tolerance map is the bf16 dense-golden map
of the template (argmax bound 1e-5; top-5 0.03, top-50 0.05, top-1000 0.08,
all 0.09). The test asserts `result.passed` of
`multi_prompt_logit_validation`: every prompt passes the two-way check
against the tolerance map, or the aggregate σ-ratio is at most 1.0, or the
aggregate Bhattacharyya check passes. It needs 8 logical NeuronCores at
LNC 1, which are 8 physical NeuronCores:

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

### Unit tests (CPU mode)

No Neuron hardware is needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/glm/test/unit/ -v -s --timeout=3600
```

- `test_glm_cpu.py`: the registration contract (architecture string, vLLM's
  model protocol, `src/plugin.py` and the `pyproject.toml` entry point), the
  config parse, the factory checks and the tensor parallel size check, the
  RoPE permutation and frequencies and RMSNorm against HF, a compiled rotary
  graph with no in-place write, the TP 8 QKV and gate/up loaders (also for a
  model built on the meta device, with 8 CPU ranks), the weight mapping
  against the checkpoint index, and the padded-prefill KV write (slot -1) and
  segmented-prefill block table.
- `test_glm_cpu.py::test_glm_full_model_load_and_prefill_logits_cpu` runs
  only when `GLM4_CHECKPOINT_PATH` is set: a 40-layer TP 8 CPU load of the
  real weights, then prefill logits compared three-way with HF. It is skipped
  otherwise.
- `test_tiny_glm_e2e.py`: the whole vLLM pipeline (load, prefill, decode,
  greedy sampling) at TP 4 on a random-weight 2-layer GLM with the same
  attention layout per rank as the real model at TP 8, against HF.

On vLLM Neuron 0.32.0.1.3.0 the CPU run gives 49 passed, 1 skipped without
`GLM4_CHECKPOINT_PATH`, and 50 passed with it set (the run in the validation
report).

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_glm_src`, so the folder keeps working when it is copied into an
application. `test/glm_test_utils.py` holds the shared checkpoint helpers, and
`test/conftest.py` puts the `test/` directory on `sys.path` and shuts down the
plugin's `MPExecutor` worker pool at the end of the session.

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

Checkpoint: [zai-org/glm-4-9b-chat-hf](https://huggingface.co/zai-org/glm-4-9b-chat-hf)
at revision `8599336fc6c125203efb2360bfaf4c80eef1d1bf`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `GLM4_CHECKPOINT_PATH`; the server loaded the same revision
by its Hub id with `--revision`.

The integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1`,
`VLLM_ENGINE_READY_TIMEOUT_S=7200` and
`NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400` in the environment, and with
`"logical_nc_config": 1`. Each worker logged `Neuron HBM: 2.25 GiB used,
9.75 GiB free (trn2, LNC 1)`, and the KV cache budget line gives 12.00 GiB of
HBM per logical NeuronCore and 2.25 GiB of model weights per rank. TP 8 uses
8 of the 128 logical NeuronCores of the instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (no `VLLM_NEURON_BACKEND`, so the default `neuron_native` route), with `GLM4_CHECKPOINT_PATH` set | 50 passed, 0 failed, 0 skipped (50.48 s), including the 40-layer TP 8 load `test_glm_full_model_load_and_prefill_logits_cpu[8]` (16.30 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, segmented prefill with a 1,024-token chunk (each prompt prefills in one chunk), 2 prompts of 8 and 13 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (251.006 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound. One argmax divergence (prompt 1, generated token 14) with a Neuron logit gap of 0.0000, within the 1-ULP bound. Aggregate σ-ratio 1.0745 > 1.0 and `agg_bc` FAIL |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (330.503 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound. The same divergence at generated token 14 of prompt 1 in each of the 4 rows, gap 0.0000. Aggregate σ-ratio 1.0745 > 1.0 and `agg_bc` FAIL |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/glm`, which adds the `glm_neuron.plugin:register` entry point to `vllm.general_plugins` | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,457-token prompt (a synthetic ledger of 52 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,457 prompt tokens, so two prefill chunks of at most 1,024 tokens; 512 completion tokens (1,969 of the 2,048 positions), `finish_reason` `length`, 6.0 s |

The prompt lengths count the two prefix tokens (`[gMASK]` and `<sop>`) that
the tokenizer adds. The integration test took 582.42 s for both cases,
including the HuggingFace reference (computed once, in 17.49 s, then read from
the cache) and the engine start of each case, mostly graph compilation
(157.04 s and 132.46 s). The server's engine start took 200.34 s.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`'Report: Summary of Trade Records by Depot\n\nIntroduction:\nThi'`; the
completion lists the records depot by depot, and the 512-token limit cuts it
off in its conclusion.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0110 at token 14 | 0.0146 at token 14 | 0.0177 at token 10 | 0.0193 at token 14 | 0.0000 (one divergence, at token 14) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0094 at token 5 | 0.0112 at token 11 | 0.0112 at token 11 | 0.0153 at token 11 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0110 at token 14 | 0.0146 at token 14 | 0.0177 at token 10 | 0.0193 at token 14 | 0.0000 (one divergence, at token 14, in each row) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0094 at token 5 | 0.0112 at token 11 | 0.0112 at token 11 | 0.0153 at token 11 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed: 16 per prompt in
`[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in `[4-2048]`. In
`[4-2048]` the per-row maxima are the same in all 4 rows, and every value
that the log prints for `[4-2048]` equals the one for `[1-2048]`. Before it
compares, the validator removes a constant shift from the logits; the largest
shift was 0.019687 (prompt 1) and 0.008735 (prompt 2) in both cases. The
FP32 reference continues the prompts with
`' blue because of Rayleigh scattering. Rayleigh scattering is the scattering of electromagnetic radiation'`
and
`'The history of the printing press is a fascinating journey that revolutionized the way information'`.

At generated token 14 of prompt 1 (in every batch row of `[4-2048]` too), the
token that Neuron picked greedily is not the argmax of the CPU BF16
reference. The validator measures the gap between Neuron's logits for the two
tokens: it is 0.0000, so the two tokens tie in Neuron's BF16 logits, and a
gap of up to 1 BF16 ULP passes. The validator then continues along the FP32
reference tokens (teacher forcing), so token 15 is scored on the reference
sequence as well. The log prints the gap but not the two token ids or their
FP32 and CPU BF16 logits.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio is 1.0745 (> 1.0) in both
cases, and `agg_bc` is FAIL in both: the cross-prompt Bhattacharyya
coefficient is below 0.99 at generated tokens 6 (0.9830) and 15 (0.9845). So
both cases passed on the per-prompt check alone. The test asserts only
`result.passed`; the per-prompt FP32 checks `pp_max_linf_1.5x` and
`pp_max_l2_1.5x`, which the log prints for information, are 2/2 in both
cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0154 | 0.0180 | 1.17x | 0.0133 | 0.0141 | 1.06x |
| `[1-2048]` | 2/2 | 0.0107 | 0.0132 | 1.23x | 0.0093 | 0.0103 | 1.11x |
| `[4-2048]` | 1/2 | 0.0154 | 0.0180 | 1.17x | 0.0133 | 0.0141 | 1.06x |
| `[4-2048]` | 2/2 | 0.0107 | 0.0132 | 1.23x | 0.0093 | 0.0103 | 1.11x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.23x.

Token by token, the largest L-inf ratio is 2.28x and the largest L2 ratio is
1.54x, both at prompt 1, token 15 (the token after the divergence); for
prompt 2 they are 1.84x (token 4) and 1.35x (token 6). The values are the
same in both cases. The per-token checks that the log prints for information
are `pp_tok_linf_1.5x` 0/2, `pp_tok_l2_1.5x` 1/2, `pp_tok_linf_2.0x` 1/2 and
`pp_tok_l2_2.0x` 2/2, in both cases. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of France is Paris. The capital of Franc'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `'Here is a simple implementation of the Fibonacci sequence in'` |

The first output repeats `The capital of France is Paris.` twice more and
then comments on the repetition. The third introduces a Python
implementation and starts its code block.

### Exceptions

Not tested or not supported:

- TP sizes other than 8 on Neuron (TP 4 runs only in the CPU unit tests, on a
  tiny random-weight model; the CPU TP size check also accepts 1, 2, 16 and
  32), LNC 2, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- Logit accuracy beyond the first 16 generated tokens of the two short
  prompts (sequences of at most 29 tokens), and batch sizes other than 1 and
  4 in the logit test. A prefill of more than one 1024-token chunk ran only
  in the long-prompt smoke, whose 512-token completion is not checked
  against a reference.
- Model lengths other than 2048. The checkpoint allows 131072 positions, but
  no Neuron run goes past 1,969 positions.
- The flash-attention prefill path (`max_num_batched_tokens >=
  max_model_len`) on Neuron.
- Prefix caching, asynchronous scheduling, non-greedy on-device sampling,
  speculative decoding and the FP8 KV cache.
- Not implemented: quantized weights, LoRA, `inputs_embeds`, pipeline
  parallelism and multimodal input.
- The offline `LLM(...)` example and the `curl` request under Usage were not
  run as written. The integration test builds `LLM(...)` with the same
  parallelism, length, prefill and LNC arguments, but from a local copy of
  the pinned revision, with its own registration, the logit arguments
  (`max_logprobs=-1`, `logprobs_mode="raw_logits"`) and one decode batch
  bucket per case. The serve smoke sent the three prompts above with
  `temperature` 0.
- Dataset evaluation (for example GSM8K or MMLU).
- Other checkpoints of the architecture, including the base model
  `zai-org/glm-4-9b-hf`.
- The integration test packs logits with its own `_full_vocab_generate_fn`
  instead of the plugin's `create_offline_vllm_generate_fn`, because the
  model scores 151552 ids and the tokenizer has 151329 base tokens; see the
  function's docstring. The comparison and the tolerance map are the
  plugin's.
