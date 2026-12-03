# GPT-2 (openai-community/gpt2, Text)

Serve [openai-community/gpt2](https://huggingface.co/openai-community/gpt2)
(architecture `GPT2LMHeadModel`, the 124M-parameter GPT-2 base model) with vLLM
on AWS Trainium through the `vllm-neuron` plugin. The checkpoint stores float32
weights; the implementation casts them to BF16 at load and computes in BF16,
with an FP32 residual stream and FP32 logits. The implementation is in `src/`,
and [src/README.md](src/README.md) describes the architecture, the
implementation and the per-feature status.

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
tensor-parallel worker), so `vllm serve` and `LLM(...)` find the model with no
other setup. `pip uninstall vllm-neuron-contrib-gpt2` removes the
registration.

vLLM 0.32.0 ships its own `GPT2LMHeadModel`; the install replaces that entry
with this Neuron implementation. Unlike vLLM's class, it accepts only a BF16
model dtype and the checkpoint variants listed under "Example Checkpoints",
rejects an FP8 KV cache, a `max_model_len` above the 1,024 positions and a
`max_num_batched_tokens` below `max_model_len` (unless segmented prefill is
on), and does not support pipeline parallelism.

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

`"logical_nc_config": 1` keeps LNC 1 (the default of vLLM Neuron
0.32.0.1.3.0) where the environment sets `NEURON_LOGICAL_NC_CONFIG=2`, for
example under the Kubernetes Neuron device plugin; TP 2 then uses 2 of the 128
logical NeuronCores of a trn2.48xlarge. `--dtype bfloat16` is required (the
checkpoint config sets no dtype). `--max-model-len` is the model's 1,024
positions, the largest length the factory accepts, and
`--max-num-batched-tokens` equals it so every prompt prefills in one step. The
buckets are the shapes of the two integration test cases. The engine compiles
its graphs before it reports ready, so the command raises
`VLLM_ENGINE_READY_TIMEOUT_S` (600 seconds by default).

Then send a request. GPT-2 is a base model with no chat template, so use the
completions endpoint:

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

Without the install, copy `src/` into your application and call
`ModelRegistry.register_model("GPT2LMHeadModel", GPT2LMHeadModel)` with the
factory from `src/factory.py` before you build the engine (Option 1 in
`contrib/README.md`). The engine-core and worker processes inherit that
registration only under the default `fork` start method, so do not set
`VLLM_WORKER_MULTIPROC_METHOD=spawn` on that path. The integration test uses
this option.

The model reads only `model.safetensors` (about 550 MB) of the several weight
formats in the Hub repository. With a Hub id, `--revision` pins the config and
the tokenizer, but the plugin's checkpoint loader reads the weights from the
default branch. To pin the weights as well, download the revision and pass the
local directory (`./gpt2`) as the model:

```bash
hf download openai-community/gpt2 \
    --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e \
    --include "*.json" "*.txt" "model.safetensors" \
    --local-dir ./gpt2
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the other
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 2, LNC 1)           | Not tested       |

## Example Checkpoints

- <https://huggingface.co/openai-community/gpt2> at revision
  `607a30d783dfa663caf39e06633721c8d4cfcd7e`, which the tests pin. The
  checkpoint is licensed MIT and stores float32 weights (one 548 MB
  safetensors file).

Other `GPT2LMHeadModel` checkpoints have the same architecture, but none was
run. The implementation rejects a model dtype other than BF16, an activation
other than the tanh GELU (`gelu_new`, `gelu_pytorch_tanh` or `gelu_fast`),
`scale_attn_by_inverse_layer_idx: true`, `scale_attn_weights: false`,
`add_cross_attention: true`, `tie_word_embeddings: false`, a hidden size that
the head count does not divide, a `max_model_len` above `n_positions`, and a
TP size that does not divide the heads and the MLP size or that gives an odd
head count per rank (the 12 heads of `openai-community/gpt2` allow TP 1, 2 and
6).

## Testing

Run each command from the repository root, one model folder per pytest
invocation (every contrib folder has a `test_model.py`), or pass
`--import-mode=importlib`. The tests read the files of the pinned revision;
set `GPT2_CHECKPOINT` to a local copy to run offline, or let them download
about 550 MB.

The integration test serves the model through vLLM on Neuron at TP 2 and
LNC 1 on one trn2.48xlarge and validates its raw logits against a HuggingFace
reference: two prompts (6 and 11 tokens), 16 generated tokens each, at batch 1
and batch 4, with a 1,024-token `max_model_len`. The longest validated
sequence is 27 tokens; logit accuracy at longer contexts is untested.

```bash
pytest contrib/models/gpt2/test/integration/test_model.py \
    -v -s --timeout=3600
```

The test asserts `result.passed`: every prompt passes the two-way check
against `TOL_MAP` (the template's BF16 map, atol 1e-5), or the aggregate
σ-ratio is at most 1.0, or the aggregate Bhattacharyya check passes.

### Unit tests (CPU mode)

The 34 unit tests run in CPU mode with no Neuron hardware, in about a minute:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/gpt2/test/unit/ -v --timeout=1800
```

- `test_loading.py` (30 tests): vLLM's model protocol, the plugin entry point,
  the config parse, the factory checks, the prefill KV write of a padding
  slot, the checkpoint key coverage, the TP 2 weight shards of layer 0, the
  pinned revision in both READMEs, and the token counts of the integration
  prompts.
- `test_e2e_cpu.py` (4 tests): full `LLM(...)` runs at TP 2 compared with HF
  `GPT2LMHeadModel` (teacher forced, FP32 and BF16): a random-weight tiny
  GPT-2 through the NKI kernels in the simulator and through the torch
  fallback, one random-weight layer at the GPT-2 shapes through the NKI
  kernels with every torch fallback turned into an error, and the pinned
  checkpoint with the two integration prompts in one batch of 2 through the
  torch fallback. There are no module tests.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_gpt2_src`, so
the folder keeps working when it is copied into an application.
`test/conftest.py` puts `test/` on `sys.path` (for `_local_src` and
`gpt2_test_utils`), registers the `integration` marker, and shuts down the
plugin's worker pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 2 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `openai-community/gpt2` at revision
`607a30d783dfa663caf39e06633721c8d4cfcd7e`. The tests read a local snapshot
of that revision through `GPT2_CHECKPOINT`. The server read the Hub id with
`--revision`; its weights come from the default branch, which points at the
pinned revision.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance; the
integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1`,
`VLLM_NEURON_BACKEND=neuron_native` and `VLLM_ENGINE_READY_TIMEOUT_S=3600`
(pytest with `--timeout=14400`). Every worker logs `trn2, LNC 1`, 12.00 GiB of
HBM per logical NeuronCore and 0.19 GiB of model weights per rank, and vLLM
logs a KV cache of 192,928 tokens in both test cases and in the server. The
HuggingFace references are transformers' `GPT2LMHeadModel` in FP32 and BF16
on the host CPU.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, default `neuron_native` backend | 34 passed, 0 failed, 0 skipped (62.46 s): 30 in `test_loading.py`, 4 in `test_e2e_cpu.py` |
| `test_model_accuracy[1-1024]` | TP 2, LNC 1, BF16, batch 1, model length 1,024, one 1,024-token prefill bucket, one decode bucket of 1, 2 prompts of 6 and 11 tokens × 16 greedy tokens | PASSED (82.186 s), per-prompt two-way check 2/2 |
| `test_model_accuracy[4-1024]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (99.846 s), per-prompt two-way check 2/2 |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/gpt2` | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server; one 692-token prompt (26 synthetic trade records and a question), `max_tokens` 256, `temperature` 0, `ignore_eos` | passed: 692 prompt tokens, 256 completion tokens, `finish_reason` `length`, 1.3 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-1024]` | 1/2, `The color of the sky is` (6 tokens) | PASSED | 0.0190 at token 13 (`' is'`) | 0.0186 at token 10 (`' of'`) | 0.0187 at token 10 | 0.0189 at token 10 | at token 0 (`' the'`), gap 0.1656, and at token 1 (`' color'`), gap 0.2709 |
| `[1-1024]` | 2/2, `A short summary of the history of the printing press:` (11 tokens) | PASSED | 0.0102 at token 4 (`' press'`) | 0.0112 at token 4 | 0.0111 at token 4 | 0.0125 at token 4 | at token 6 (`' invented'`), gap 0.1317; at token 9 (`'87'`), gap 0.8756; at token 13 (`' inventor'`), gap 0.3345 |
| `[4-1024]` | 1/2, `The color of the sky is` | PASSED | 0.0190 at token 13 | 0.0186 at token 10 | 0.0187 at token 10 | 0.0189 at token 10 | at tokens 0 and 1 in each of the 4 rows, gaps 0.1656 and 0.2709 |
| `[4-1024]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0102 at token 4 | 0.0112 at token 4 | 0.0111 at token 4 | 0.0125 at token 4 | at tokens 6, 9 and 13 in each of the 4 rows, gaps 0.1317, 0.8756 and 0.3345 |

Neuron against the CPU BF16 reference, 16 generated tokens per prompt (token 0
is the first); the text in brackets is the FP32 greedy token at that step.
The Neuron greedy tokens equal the FP32 greedy tokens at all 16 positions of
both prompts, in every row. Each of the 5 divergences is a token where the
CPU BF16 reference, teacher-forced along the FP32 sequence, has a different
argmax from both FP32 and Neuron. The gap is the difference between the
Neuron logits of the Neuron greedy token and of the CPU BF16 argmax; each is
within 1 BF16 ULP of the larger of the two.

Both cases pass on the per-prompt two-way check, not on an aggregate score:
the aggregate σ-ratio is 1.0138 (above 1.0) and `agg_bc` is FAIL (the
cross-prompt Bhattacharyya coefficient is below 0.99 at all 16 generated
tokens, lowest 0.1108 at token 9, highest 0.4699 at token 14).

Error against the FP32 reference, per prompt (max over the 16 generated
tokens). The log prints batch row 0 only; for row 0 the two cases give the
same values:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-1024]`, `[4-1024]` | 1/2 | 0.0761 | 0.0748 | 0.98x | 0.1182 | 0.1204 | 1.02x |
| `[1-1024]`, `[4-1024]` | 2/2 | 0.0845 | 0.0755 | 0.89x | 0.1126 | 0.1089 | 0.97x |

Informational checks, not asserted, the same in both cases:
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` 2/2; `pp_tok_linf_1.5x` and
`pp_tok_linf_2.0x` 1/2; `pp_tok_l2_1.5x`, `pp_tok_l2_2.0x`, `pp_static_0.03`
and `pp_static_0.05` 0/2; `agg_linf_1.2x`, `agg_linf_1.5x`, `agg_l2_1.2x` and
`agg_l2_1.5x` FAIL.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
every request returned 32 completion tokens. One request with all 3 prompts at
`max_tokens` 16 returned a prefix of each output. The smoke checks that each
output is non-empty; it does not compare the text with a reference.

| Prompt | First 60 characters of the output |
|---|---|
| `The capital of France is` | `' the capital of the French Republic, and the capital of the '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,'` (the whole output) |
| `def fibonacci(n):` | `'\n\nfor n in range(n):\n\nreturn fibonacci(n)\n\ndef fibonacci(n):'` |

### Tested configuration

TP 2 at LNC 1 on one trn2.48xlarge, BF16, `max_model_len` 1,024 with
`max_num_batched_tokens` 1,024 (one 1,024-token prefill bucket), batch 1 and
batch 4 (decode buckets 1 and 4), block size 32, on-device greedy sampling,
prefix caching off and async scheduling off.

### Exceptions

- **Untested setups:** TP 1 and TP 6 (they pass the factory checks), LNC 2,
  more than one node, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- **Context and batch:** logit accuracy is validated up to 27 positions (the
  11-token prompt and its 16 decoded tokens) and at batch 1 and 4 only. The
  long-prompt serve smoke fills 948 of the 1,024 positions but checks only the
  token counts and the finish reason. The learned position table has 1,024
  rows, so the factory rejects a `max_model_len` above 1,024.
- **Single-step prefill:** every test sets `max_num_batched_tokens` to
  `max_model_len`. Without segmented prefill the factory rejects a smaller
  `max_num_batched_tokens`; the segmented prefill path is in the code but
  untested.
- **Not supported:** quantized weights (BF16 compute from the float32
  checkpoint only), an FP8 KV cache and pipeline parallelism.
- **Not tested:** prefix caching, LoRA, speculative decoding, prompt
  embeddings (`inputs_embeds`), non-greedy on-device sampling, asynchronous
  scheduling, and generations longer than 16 tokens against the reference.
- **The offline example was not run as written.** The integration test builds
  `LLM(...)` with the same TP, LNC, model length, block size and prefill
  bucket, but from a local snapshot, with its own registration, one decode
  bucket per case and the logit arguments.
- **No dataset evaluation** (for example LAMBADA or WikiText perplexity), and
  no latency or throughput figures.
- **Other checkpoints** of the architecture were not run.
