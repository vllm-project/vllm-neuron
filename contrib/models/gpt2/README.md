# GPT-2 (openai-community/gpt2, Text)

Serve [openai-community/gpt2](https://huggingface.co/openai-community/gpt2)
(architecture `GPT2LMHeadModel`) with vLLM on AWS Trainium through the
`vllm-neuron` plugin. openai-community/gpt2 is the 124M-parameter GPT-2 base
model: 12 layers, hidden size 768, multi-head attention with 12 heads (head
size 64), a non-gated GELU MLP of size 3072, a learned 1,024-position table
and a 50,257-id vocabulary with an LM head tied to the token embedding. It
differs from a Llama-style decoder in these places:

- LayerNorm with a bias in place of RMSNorm (`layer_norm_epsilon` 1e-5).
- Learned absolute position embeddings (`wpe`) in place of RoPE.
- A bias on the fused QKV projection (`c_attn`), the output projection and
  both MLP projections. The weights use the Conv1D `[in, out]` layout.
- A non-gated MLP with the tanh approximation of GELU (`activation_function:
  gelu_new`): `c_proj(gelu(c_fc(x)))`.
- A tied LM head: the checkpoint has no `lm_head.weight`.

The checkpoint stores float32 weights; the implementation casts them to BF16
at load and computes in BF16, with an FP32 residual stream and FP32 logits
(see [src/README.md](src/README.md)). The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the implementation
and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder as a vLLM plugin (Option 3 in
[contrib/README.md](../../README.md)):

```bash
pip install -e contrib/models/gpt2
```

The install adds a `vllm.general_plugins` entry point (`gpt2_neuron`). vLLM
calls it in every process it starts (the API server, the engine core and each
tensor-parallel worker), so `vllm serve` and `LLM(...)` with
`tensor_parallel_size` 2 find the model with no other setup.
`pip uninstall vllm-neuron-contrib-gpt2` removes the registration.

vLLM 0.32.0 ships its own `GPT2LMHeadModel`. The install replaces that entry
with this Neuron implementation, which differs from vLLM's class in these
ways:

- It accepts only a BF16 model dtype (`--dtype bfloat16`), the tanh GELU
  (`gelu_new`, `gelu_pytorch_tanh` or `gelu_fast`), the standard
  `1/sqrt(head_dim)` attention scale and tied embeddings, and rejects other
  variants (see "Example Checkpoints"). It rejects an FP8 KV cache.
- It rejects `max_num_batched_tokens` below `max_model_len` unless segmented
  prefill is on, and a `max_model_len` above the 1,024 positions (see
  "Exceptions").
- It does not support pipeline parallelism, which vLLM's class supports.

### Serve with the OpenAI-compatible server

```bash
VLLM_ENGINE_READY_TIMEOUT_S=3600 \
vllm serve openai-community/gpt2 \
    --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 1024 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 4 \
    --block-size 32 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [1024], "num_seqs_buckets": [1, 4]}}'
```

The setup runs TP 2 at LNC 1 (`"logical_nc_config": 1`, the default of
vLLM Neuron 0.32.0.1.3.0). It uses 2 of the 128 logical NeuronCores of a
trn2.48xlarge (2 physical NeuronCores). In the validation run each worker
logged 0.19 GiB of model weights in the 12.00 GiB of HBM of its logical
NeuronCore. The flag keeps LNC 1 where the environment
sets `NEURON_LOGICAL_NC_CONFIG=2`, for example under the Kubernetes Neuron
device plugin. `--dtype bfloat16` selects the dtype that the factory
requires; the checkpoint config sets no dtype. `--max-model-len` is the
model's 1,024 positions (`n_positions`), the largest length that the factory
accepts, and `--max-num-batched-tokens` equals it, so every prompt prefills in
one step.
The prefill bucket (1,024 tokens) and the two decode batch buckets (1 and 4)
are the shapes of the two integration test cases; each bucket compiles its own
graph. `"all_greedy": true` makes on-device sampling greedy for every
request. The engine compiles its graphs before it reports ready, so the
command raises vLLM's start-up limit (`VLLM_ENGINE_READY_TIMEOUT_S`, 600
seconds by default).

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "openai-community/gpt2",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

GPT-2 is a base model with no chat template, so use the completions endpoint.

### Offline inference with the Python API

With the package installed, `LLM(...)` resolves the architecture by itself:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="openai-community/gpt2",
    revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
    tensor_parallel_size=2,
    dtype="bfloat16",
    max_model_len=1024,
    max_num_batched_tokens=1024,
    max_num_seqs=4,
    block_size=32,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [1024],
            "num_seqs_buckets": [1, 4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, register the factory from your script before you build
the engine (Option 1 in `contrib/README.md`): copy `src/` into your
application and call
`ModelRegistry.register_model("GPT2LMHeadModel", GPT2LMHeadModel)` with the
factory from `src/factory.py`. The engine-core and worker processes inherit
that registration only under the default `fork` start method, so do not set
`VLLM_WORKER_MULTIPROC_METHOD=spawn` on that path. The integration test uses
this option.

The Hub repository holds the weights in several formats (safetensors,
PyTorch pickle, TensorFlow, Flax, TFLite, ONNX and Rust). The model reads only
`model.safetensors` (about 550 MB). To download only what it reads:

```bash
hf download openai-community/gpt2 \
    --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e \
    --include "*.json" "*.txt" "model.safetensors" \
    --local-dir ./gpt2
```

With a Hub id, `--revision` pins the config and the tokenizer, but the
plugin's checkpoint loader reads the weights of a Hub id from the default
branch of the repository. To pin the weights as well, pass the local
directory (`./gpt2`) as the model.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the other
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 2, LNC 1)           | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/openai-community/gpt2> at revision
  `607a30d783dfa663caf39e06633721c8d4cfcd7e`, which the tests pin. The
  checkpoint is licensed MIT and stores float32 weights (one 548 MB
  safetensors file).

Other `GPT2LMHeadModel` checkpoints have the same architecture, but none was
run. The implementation rejects a model dtype other than BF16, an activation
other than the tanh GELU, `scale_attn_by_inverse_layer_idx: true`,
`scale_attn_weights: false`, `add_cross_attention: true`,
`tie_word_embeddings: false`, a hidden size that the head count does not
divide, a `max_model_len` above `n_positions`, and a TP size that does not divide the heads and the MLP size or that
gives an odd head count per rank (the 12 heads of `openai-community/gpt2`
allow TP 1, 2 and 6).

## Testing

Run each command from the repository root. Every contrib folder has a
`test_model.py`, so collect one model folder per pytest invocation (or pass
`--import-mode=importlib`).

The integration test serves the model through vLLM on Neuron and validates its
raw logits against a HuggingFace reference: two short prompts (6 and 11
tokens), 16 generated tokens each, at batch 1 and batch 4, with a 1,024-token
model length (`max_model_len`). The longest validated sequence is 27 tokens;
logit accuracy at longer contexts is untested. It runs TP 2 at LNC 1 on one
trn2.48xlarge. Set `GPT2_CHECKPOINT` to a local copy of the pinned revision,
or let the test download it:

```bash
pytest contrib/models/gpt2/test/integration/test_model.py \
    -v -s --timeout=3600
```

The test asserts `result.passed`: every prompt passes the two-way check
against `TOL_MAP` (the template's BF16 map, atol 1e-5), or the aggregate
σ-ratio is at most 1.0, or the aggregate Bhattacharyya check passes.

### Unit tests (CPU mode)

The unit tests run in CPU mode with no Neuron hardware, in about a minute.
They are 34 tests:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/gpt2/test/unit/ -v --timeout=1800
```

- `test_loading.py` (30 tests): vLLM's model protocol, the plugin entry point
  and its lazy registration, the config parse of the raw config, its path and
  the transformers config, the factory checks (activation, attention scale,
  cross-attention, untied embeddings, model dtype, TP size, model length, KV
  cache dtype and prefill steps), the prefill KV write of a padding slot, the
  checkpoint key coverage, the TP 2 weight shards of layer 0 against the
  checkpoint tensors, the pinned revision of both READMEs, and the token
  counts of the two prompts of the integration test.
- `test_e2e_cpu.py` (4 tests), each through `LLM(...)` at TP 2 and compared
  with HF `GPT2LMHeadModel` (teacher forced, FP32 and BF16): a random-weight
  tiny GPT-2 (4 KV heads per rank, a padded 1,000-id vocabulary) through the
  NKI kernels in the simulator and through the torch fallback; one
  random-weight layer at the shapes of `openai-community/gpt2` through the NKI
  kernels in the simulator, with every torch fallback of the fused kernels
  turned into an error; and the pinned checkpoint with the two integration
  prompts in one batch of 2 through the torch fallback.

The unit tests read the files of the pinned revision; set `GPT2_CHECKPOINT`
to run them offline, or let them download about 550 MB.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_gpt2_src`, so
the folder keeps working when it is copied into an application.
`test/conftest.py` puts `test/` on `sys.path` (for `_local_src` and
`gpt2_test_utils`), registers the `integration` marker, and shuts down the
plugin's worker pool at the end of the session.

### Optional: module tests

This folder has no `test/module/` tests. `test_e2e_cpu.py` runs the full
model on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 2 and LNC 1: the CPU unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 2 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint:
[openai-community/gpt2](https://huggingface.co/openai-community/gpt2) at
revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`, the revision that the
tests pin. The unit tests and the integration test read a local snapshot of
that revision through `GPT2_CHECKPOINT`. The server read the Hub id with
`--revision`; its weights come from the default branch of the Hub repository
(see Usage), which points at the pinned revision.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance. The
integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1` in the
environment and `"logical_nc_config": 1` in `additional_config`. Every
worker logs `trn2, LNC 1`, 12.00 GiB of HBM per logical NeuronCore and
0.19 GiB of model weights per rank. TP 2 uses 2 of the 128 logical
NeuronCores of the instance. vLLM logs a KV cache of 192,928 tokens in both
test cases and in the server. The integration test and the server ran with
`VLLM_NEURON_BACKEND=neuron_native` and `VLLM_ENGINE_READY_TIMEOUT_S=3600`,
and pytest with `--timeout=14400`. The engine start-up, graph compilation
included, took 40.91 s and 40.08 s in the two test cases and 25.68 s in the
server. The first case computed the HuggingFace references (transformers'
`GPT2LMHeadModel` in FP32 and in BF16) on the host CPU (1.84 s), and the
second case read them back from the golden cache.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, default `neuron_native` backend | 34 passed, 0 failed, 0 skipped (62.46 s): 30 in `test_loading.py`, 4 in `test_e2e_cpu.py` |
| `test_model_accuracy[1-1024]` | TP 2, LNC 1, BF16, batch 1, model length 1,024, each prompt prefilled in one step (one 1,024-token prefill bucket, one decode bucket of 1), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (82.186 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, with 5 argmax divergences, each within the 1-ULP bound (prompt 1 at generated tokens 0 and 1, Neuron logit gaps 0.1656 and 0.2709; prompt 2 at tokens 6, 9 and 13, gaps 0.1317, 0.8756 and 0.3345). The aggregate σ-ratio 1.0138 is above 1.0 and `agg_bc` is FAIL, so neither aggregate rule passes the case. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-1024]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (99.846 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, with the same 5 argmax divergences and gaps in each of the 4 rows, each within the 1-ULP bound. The aggregate σ-ratio 1.0138 is above 1.0 and `agg_bc` is FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, with `VLLM_NEURON_BACKEND=neuron_native` and `NEURON_LOGICAL_NC_CONFIG=1`, after `pip install --no-deps -e contrib/models/gpt2` (the entry point `gpt2_neuron.plugin:register` registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 692-token prompt (a synthetic ledger of 26 trade records and a question), `max_tokens` 256, `temperature` 0, `ignore_eos` | passed: 692 prompt tokens, 256 completion tokens, `finish_reason` `length`, 1.3 s |

The long-prompt smoke checks the prompt length, the completion length and
the finish reason only; the logit test is the accuracy check. Its prompt and
completion fill 948 of the 1,024 positions. The completion starts with
`' The ledger is a record of trade records from a network of d'` (first 60
characters). In the first 400 characters of the completion, which the smoke
records, records 1 and 2 of the prompt follow word for word, and record 3
follows with a different item.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-1024]` | 1/2, `The color of the sky is` (6 tokens) | PASSED | 0.0190 at token 13 (`' is'`) | 0.0186 at token 10 (`' of'`) | 0.0187 at token 10 | 0.0189 at token 10 | at token 0 (`' the'`), gap 0.1656, and at token 1 (`' color'`), gap 0.2709 |
| `[1-1024]` | 2/2, `A short summary of the history of the printing press:` (11 tokens) | PASSED | 0.0102 at token 4 (`' press'`) | 0.0112 at token 4 | 0.0111 at token 4 | 0.0125 at token 4 | at token 6 (`' invented'`), gap 0.1317; at token 9 (`'87'`), gap 0.8756; at token 13 (`' inventor'`), gap 0.3345 |
| `[4-1024]` | 1/2, `The color of the sky is` | PASSED | 0.0190 at token 13 | 0.0186 at token 10 | 0.0187 at token 10 | 0.0189 at token 10 | at tokens 0 and 1 in each of the 4 rows, gaps 0.1656 and 0.2709 |
| `[4-1024]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0102 at token 4 | 0.0112 at token 4 | 0.0111 at token 4 | 0.0125 at token 4 | at tokens 6, 9 and 13 in each of the 4 rows, gaps 0.1317, 0.8756 and 0.3345 |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first), and the text in brackets is the FP32 greedy token at that step.
Every generated token of every prompt is within every bound: 16 per prompt
in `[1-1024]` and 64 per prompt (16 in each of 4 batch rows) in `[4-1024]`.
In `[4-1024]` the maxima and the gaps are the same in all 4 rows and the
same as in `[1-1024]`. Before it compares, the validator fits a line to the
Neuron logits against the CPU BF16 logits and subtracts its intercept (the
"constant shift"); the largest intercept was 5.638206 for prompt 1 and
4.885203 for prompt 2, in both cases. The FP32 reference continues the
prompts with `' the color of the sky.\n\nThe color of the sky is the color'`
and `'\n\nThe printing press was invented in 1887 by the German inventor, Hein'`.

The argmax divergence is the gap between the Neuron logits of the Neuron
greedy token and of the CPU BF16 argmax, at a token where the two differ. A
gap of up to 1 BF16 ULP of the larger of those two logits passes
("Acceptable divergence"); the log gives the gap and the bound in ULPs, not
the ULP value. The validator follows the FP32 greedy sequence: after the
first token where the Neuron greedy token differs from the FP32 token, it
prompts again along the FP32 sequence. The log shows one generate call for
every prompt of both cases. So the Neuron greedy tokens equal the FP32
greedy tokens at all 16 positions of both prompts, in every row of
`[4-1024]`, and each of the 5 divergences is a token where the CPU BF16
reference, teacher-forced along the FP32 sequence, has a different argmax
from both the FP32 reference and Neuron. The log does not print the CPU BF16
argmax token at those 5 tokens, or the FP32 and CPU BF16 logits of the two
candidates.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). Neither aggregate rule passes: the aggregate
σ-ratio is 1.0138 in both cases, above the 1.0 bound, and `agg_bc` is FAIL
in both, because the cross-prompt Bhattacharyya coefficient is below 0.99
at all 16 generated tokens (lowest 0.1108 at token 9, highest 0.4699 at
token 14). `agg_linf_1.2x`, `agg_linf_1.5x`, `agg_l2_1.2x` and
`agg_l2_1.5x` are FAIL as well. The test asserts only `result.passed`; the
per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which the
log prints for information, are 2/2 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-1024]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-1024]` | 1/2 | 0.0761 | 0.0748 | 0.98x | 0.1182 | 0.1204 | 1.02x |
| `[1-1024]` | 2/2 | 0.0845 | 0.0755 | 0.89x | 0.1126 | 0.1089 | 0.97x |
| `[4-1024]` | 1/2 | 0.0761 | 0.0748 | 0.98x | 0.1182 | 0.1204 | 1.02x |
| `[4-1024]` | 2/2 | 0.0845 | 0.0755 | 0.89x | 0.1126 | 0.1089 | 0.97x |

All four maxima of prompt 1 are at token 14 and all four of prompt 2 at
token 4. `pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below
1.5 × the CPU BF16 maximum, both taken over every batch row and generated
token. It is 2/2 for L-inf and for L2 in both cases. The largest ratio above
is 1.02x.

Token by token, the largest ratios in both cases are at token 9 of prompt 1:
2.41x for L-inf (CPU BF16 0.0033, Neuron 0.0079) and 4.99x for L2 (CPU BF16
0.0017, Neuron 0.0083). The checks that the log prints for information are
`pp_tok_linf_1.5x` 1/2, `pp_tok_linf_2.0x` 1/2, `pp_tok_l2_1.5x` 0/2,
`pp_tok_l2_2.0x` 0/2, `pp_static_0.03` 0/2 and `pp_static_0.05` 0/2 (Neuron
L-inf maxima 0.0748 and 0.0755), the same in both cases. The test does not
assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The smoke
passes when every output is non-empty, and every request returned 32
completion tokens. It does not compare the text with a reference.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' the capital of the French Republic, and the capital of the '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,'` (the whole output) |
| `def fibonacci(n):` | `'\n\nfor n in range(n):\n\nreturn fibonacci(n)\n\ndef fibonacci(n):'` |

### Exceptions

Not tested or not supported:

- TP 1 and TP 6 (they pass the factory checks; TP 2 is the only setup on
  Neuron and in the CPU end-to-end tests), LNC 2, more than one node, Trn3,
  and vLLM Neuron versions other than 0.32.0.1.3.0.
- Logit accuracy past 27 positions (the 11-token prompt and its 16 decoded
  tokens), and batch sizes other than 1 and 4 on Neuron. The long-prompt
  serve smoke (one 692-token prompt, 256 generated tokens, 948 positions)
  checks only the prompt length, the completion length and the finish
  reason, not the logits. The learned position table has 1,024 rows
  (`n_positions`), so the factory rejects a `max_model_len` above 1,024.
- Chunked and segmented prefill. Every test sets `max_num_batched_tokens` to
  `max_model_len`, so each prompt prefills in one step. The segmented prefill
  path is in the code but untested. Without segmented prefill, the factory
  rejects `max_num_batched_tokens` below `max_model_len`.
- Quantization (BF16 compute from the float32 checkpoint only), the FP8 KV
  cache (refused), prefix caching (every test turns it off), LoRA,
  speculative decoding, prompt embeddings (`inputs_embeds`) and pipeline
  parallelism (not supported).
- Non-greedy on-device sampling and asynchronous scheduling. The integration
  test validates 16 generated tokens per prompt against the HF reference, not
  longer generations.
- The offline `LLM(...)` example under Usage was not run as written. The
  integration test builds `LLM(...)` with the same TP, LNC, model length,
  block size and prefill bucket, but from a local snapshot of the pinned
  revision, with its own registration, one decode bucket per case and the
  logit arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- Dataset evaluation (for example LAMBADA or WikiText perplexity), latency
  and throughput.
- Other checkpoints of the architecture.
