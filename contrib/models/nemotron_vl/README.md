# Llama-3.1-Nemotron-Nano-VL (nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1, Text)

Serve the text decoder of
[nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1](https://huggingface.co/nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1)
(architecture `Llama_Nemotron_Nano_VL`) with vLLM on AWS Trainium through the
`vllm-neuron` plugin. The checkpoint is a vision-language model: a C-RADIOv2-H
vision tower (`vision_model.`), an MLP projector (`mlp1.`) and a
Llama-3.1-8B language model (`language_model.`). This folder serves the
language model with text input only; it does not load the vision tower or the
projector. The language model has 32 layers, hidden size 4096, grouped-query
attention with 32 query heads and 8 KV heads (head size 128), a SiLU MLP,
llama3 RoPE scaling and a 128,512-id vocabulary with an untied LM head. The
checkpoint stores BF16 weights in one `model.safetensors` file. The
implementation is in `src/`, and [src/README.md](src/README.md) describes the
architecture, the implementation and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder as a vLLM plugin (Option 3 in
[contrib/README.md](../../README.md)):

```bash
pip install -e contrib/models/nemotron_vl
```

The install adds a `vllm.general_plugins` entry point (`nemotron_vl_neuron`)
that vLLM runs in every process it starts, so `vllm serve` and `LLM(...)` find
the model with no other setup. The entry point does two things:

- It registers a local transformers config class for the model type
  `Llama_Nemotron_Nano_VL` (`src/hf_config.py`). The checkpoint names a
  remote-code config class in `auto_map`, and that class loads more remote
  code from a second repository (`nvidia/C-RADIOv2-H`). With the local class,
  vLLM and the tokenizer loader parse `config.json` without remote code, so
  `--trust-remote-code` is not needed.
- It registers the factory of this folder for the architecture
  `Llama_Nemotron_Nano_VL`. vLLM 0.32.0 ships its own class for this
  architecture (`LlamaNemotronVLChatModel`, text and image input); the entry
  point replaces it with this text-only Neuron implementation, so while the
  package is installed vLLM treats the checkpoint as a text generation model
  without multimodal input. `pip uninstall vllm-neuron-contrib-nemotron-vl`
  removes both registrations.

### Serve with the OpenAI-compatible server

```bash
VLLM_ENGINE_READY_TIMEOUT_S=7200 \
vllm serve nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1 \
    --revision 437f4e28b989cc2d9a16b6767cc930cdf48797ff \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

The command runs TP 8 at LNC 1 on 8 of the 128 logical NeuronCores of a
trn2.48xlarge; each rank holds 1.87 GiB of BF16 weights of the 12 GiB of
HBM of its logical NeuronCore. `"logical_nc_config": 1`
(the default) keeps LNC 1 where the environment sets
`NEURON_LOGICAL_NC_CONFIG=2`, for example under the Kubernetes Neuron device
plugin. `--max-num-batched-tokens` equals `--max-model-len`, so every prompt
prefills in one step. The prefill bucket (2,048 tokens) and the decode batch
buckets (1 and 4) are the shapes of the two integration test cases. The
engine compiles each bucket before it reports ready, so the command raises
`VLLM_ENGINE_READY_TIMEOUT_S` (600 seconds by default).

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

The tests use the completions endpoint with raw text prompts; the chat
endpoint and the chat template of the checkpoint are untested.

### Offline inference with the Python API

With the package installed, `LLM(...)` resolves the architecture by itself:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1",
    revision="437f4e28b989cc2d9a16b6767cc930cdf48797ff",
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
            "num_seqs_buckets": [1, 4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application and, before you build
the engine, call
`AutoConfig.register("Llama_Nemotron_Nano_VL", LlamaNemotronNanoVLConfig)`
with the class from `src/hf_config.py` and
`ModelRegistry.register_model("Llama_Nemotron_Nano_VL", LlamaNemotronNanoVLForCausalLM)`
with the factory from `src/factory.py` (Option 1 in `contrib/README.md`; the
integration test does this). The engine-core and worker processes inherit
those registrations only under the default `fork` start method, so do not set
`VLLM_WORKER_MULTIPROC_METHOD=spawn` on that path.

To download only the files that the model reads (the config, the tokenizer
and the 17.4 GB `model.safetensors`; not the remote code or the example
images):

```bash
hf download nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1 \
    --revision 437f4e28b989cc2d9a16b6767cc930cdf48797ff \
    --include "*.json" "model.safetensors" \
    --local-dir ./Llama-3.1-Nemotron-Nano-VL-8B-V1
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the other
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1> at revision
  `437f4e28b989cc2d9a16b6767cc930cdf48797ff`, which the tests pin. The
  checkpoint is governed by the NVIDIA Open Model License Agreement, with the
  Llama 3.1 Community License as additional information ("Built with Llama").

Other checkpoints of the `Llama_Nemotron_Nano_VL` type were not run. The
implementation reads the `llm_config` of the checkpoint and the
`language_model.` tensors. It accepts a BF16 Llama decoder with `hidden_act`
`silu`, no attention or MLP bias, untied embeddings and `default` or `llama3`
RoPE. It rejects quantized and non-BF16 checkpoints, other activations,
biases, tied embeddings, other RoPE types, and a TP size that does not split
the heads and the intermediate size (the 32 query heads and 8 KV heads allow
TP 1, 2, 4, 8, 16 and 32). It also rejects an FP8 KV cache, LoRA, speculative
decoding, decode context parallelism, attention, MLP, embedding and LM-head
data parallelism, and `max_num_batched_tokens` below `max_model_len` without
segmented prefill.

## Testing

Run each command from the repository root. Every contrib folder has a
`test_model.py`, so collect one model folder per pytest invocation (or pass
`--import-mode=importlib`).

The integration test serves the model through vLLM on Neuron at TP 8 and
LNC 1 on one trn2.48xlarge, and validates its raw logits against a HuggingFace
reference (the transformers `LlamaForCausalLM` built from `llm_config` and
loaded with the `language_model.` tensors; FP32 baseline and BF16 reference):
two prompts (7 and 12 tokens), 16 generated tokens each, at batch 1 and
batch 4, with a 2,048-token `max_model_len`. Set `NEMOTRON_VL_CHECKPOINT` to a
local copy of the pinned revision, or let the test download it (about
17.4 GB):

```bash
pytest contrib/models/nemotron_vl/test/integration/test_model.py \
    -v -s --timeout=10800
```

The test asserts `result.passed` with the template's BF16 `TOL_MAP` (atol
1e-5, upper bounds 0.03 / 0.05 / 0.08 / 0.09 for K = 5 / 50 / 1000 / all).

### Unit tests (CPU mode)

The unit tests run in CPU mode with no Neuron hardware and no checkpoint
download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/nemotron_vl/test/unit/ -v --timeout=3600
```

- `test_registration.py` (2 tests): the plugin entry point registers the
  config class and the lazy factory for `Llama_Nemotron_Nano_VL`, the
  `pyproject.toml` entry point, the vLLM model interface of the factory (text
  generation, no multimodal input), and vLLM's `ModelConfig` of a tiny
  checkpoint with the layout of the real one: the architecture resolves to the
  factory, the runner is `generate`, the text config is read, and no remote
  code runs.
- `test_config.py` (3 tests): the pinned `config.json` parses with the class
  of `src/hf_config.py`, with and without `trust_remote_code`, without remote
  code and without the image-path fields; `NemotronVLConfig.from_configs` from
  the parsed config, the raw dict and the file path; and the llama3-scaled
  RoPE tables against the HF `LlamaRotaryEmbedding` up to position 16383.
- `test_factory.py` (28 tests): the factory accepts the pinned config and the
  integration-test engine settings, and rejects quantized and non-BF16
  checkpoints, other activations, biases, tied embeddings, other RoPE types,
  `neuron_config` quantization and component data parallelism, an FP8 KV
  cache, LoRA, speculative decoding, decode context parallelism and a chunked
  prefill without segmented prefill; the per-rank head counts and weight
  shapes at TP 1, 2, 4, 8, 16 and 32, and the error at TP 3, 5 and 6.
- `test_loading.py` (2 tests): a TP 2 CPU load of a random-weight tiny
  checkpoint with `language_model.`, `vision_model.` and `mlp1.` tensors in one
  `model.safetensors`: every parameter loads, every `language_model.` tensor
  is used, no image-path tensor is read, and the shard of each rank equals
  the slices cut from the file; and the prefill KV write of a padding slot
  (`-1`), which goes to the null block.
- `test_tiny_e2e.py` (2 tests): the full vLLM pipeline at TP 2 on the tiny
  checkpoint (1 KV head per rank as in the real model at TP 8), compared with
  the HF reference on every vocabulary id by the three-way rule: one prompt
  with `enforce_eager=True` (Neuron Model Runner V1), and two prompts in one
  batch with compiled graphs (Neuron Model Runner V2, as on device).

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name
`contrib_nemotron_vl_src`, so the folder keeps working when it is copied into
an application. `test/nemotron_vl_test_utils.py` holds the shared constants,
the pinned `config.json`, the tiny checkpoint and the HF reference loader, and
`test/conftest.py` puts `test/` on `sys.path`, registers the `integration`
marker, and shuts down the plugin's worker pool at the end of the session.
There are no `test/module/` tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-05)

Every result in this section comes from one run of the code and tests in this
folder on one `trn2.48xlarge`, at TP 8 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1](https://huggingface.co/nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1)
at revision `437f4e28b989cc2d9a16b6767cc930cdf48797ff`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `NEMOTRON_VL_CHECKPOINT`. The server loaded the Hub id at the
same revision with `--revision`.

The integration test and the server ran with `VLLM_NEURON_BACKEND=neuron_native`,
`NEURON_LOGICAL_NC_CONFIG=1`, `VLLM_ENGINE_READY_TIMEOUT_S=7200`,
`NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400` and
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600` in their environment, and with
`"logical_nc_config": 1`. The workers log
`Neuron HBM: 1.87 GiB used, 10.13 GiB free (trn2, LNC 1)` after the weights
load, and a KV cache budget from 12.00 GiB of HBM per logical NeuronCore and
1.87 GiB of model weights. Neither log has an `[lnc1-fallback]` line. TP 8
uses 8 of the 128 logical NeuronCores of the instance at LNC 1.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance | 37 passed, 0 failed, 0 skipped (32.28 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, each prompt prefilled in one step, 2 prompts of 7 and 12 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (172.916 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound. Prompt 1 diverges at generated token 0 with a gap of 0.0000, within 1 ULP. The aggregate σ-ratio is 0.9697 ≤ 1.0 and `agg_bc` is FAIL. `pp_max_linf_1.5x` 2/2, `pp_max_l2_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (241.334 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound. Prompt 1 diverges at generated token 0 in all 4 rows with a gap of 0.0000, within 1 ULP. The aggregate σ-ratio is 0.9697 ≤ 1.0 and `agg_bc` is FAIL. `pp_max_linf_1.5x` 2/2, `pp_max_l2_1.5x` 2/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, with the environment above, after `pip install --no-deps -e contrib/models/nemotron_vl` (the folder declares no dependencies) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,454-token prompt (a synthetic ledger of 54 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,454 prompt tokens (one prefill step), 512 completion tokens (1,966 of the 2,048 positions), `finish_reason` `length`, 4.7 s |

The integration test took 415.14 s for both cases. The HuggingFace reference
was computed in the first case (20.35 s) and read from the cache in the
second. Each integration case warmed up one prefill graph (the 2,048-token
bucket) and one decode graph (batch 1 or batch 4); the server warmed up the
same prefill graph and the decode graphs for batch 1 and batch 4. The engine
reports a KV cache of 217,024 tokens.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check, and the content of
the completion is not checked. The first 60 characters of the completion are
`' \n\nThe ledger provides a detailed record of trade activities'`; the
completion goes on to summarize the records depot by depot.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0075 at token 1 | 0.0076 at token 12 | 0.0076 at token 12 | 0.0076 at token 12 | at token 0, gap 0.0000 (within the bound) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0067 at token 3 | 0.0078 at token 6 | 0.0097 at token 14 | 0.0105 at token 14 | none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0075 at token 1 | 0.0076 at token 12 | 0.0076 at token 12 | 0.0076 at token 12 | at token 0 in all 4 rows, gap 0.0000 (within the bound) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0067 at token 3 | 0.0078 at token 6 | 0.0097 at token 14 | 0.0105 at token 14 | none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of both prompts is within every bound: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the per-row maxima are the same in all 4 rows and
equal the `[1-2048]` values. Before it compares, the validator removes a
constant shift from the logits; the largest shift was 0.012147 (prompt 1) and
0.013872 (prompt 2) in both cases. The FP32 reference continues the prompts
with `' a deep blue, and the sun is shining brightly. The trees are lush and'`
and `' The printing press was invented by Johannes Gutenberg in 1440. It revolutionized'`.

At generated token 0 of prompt 1, the Neuron greedy token differs from the
argmax of the CPU BF16 reference, and the Neuron logits of the two tokens are
equal (gap 0.0000), so the divergence is within the 1-ULP bound. The top-K
errors at that token are 0.0004 (K5), 0.0042 (K50), 0.0061 (K1000) and 0.0073
(All). The FP32 reference picks `' a'` (id 264) there. The log does not name
the Neuron token or print the FP32 and CPU BF16 logits of the two tokens.
After the divergence the validator continues on the reference tokens.

Both cases passed `result.passed` on the per-prompt two-way check: each prompt
is within every `TOL_MAP` bound, with its argmax divergence within 1 ULP. The
aggregate σ-ratio, 0.9697 ≤ 1.0 in both cases, also passes; `agg_bc` is FAIL
(the cross-prompt Bhattacharyya coefficient is 0.9875 at generated token 11,
under 0.99). The test asserts `result.passed` only.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, at the token in parentheses; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0065 (3 and 6) | 0.0069 (12) | 1.06x | 0.0090 (5) | 0.0091 (5) | 1.01x |
| `[1-2048]` | 2/2 | 0.0092 (0) | 0.0084 (0) | 0.91x | 0.0116 (11) | 0.0097 (5) | 0.84x |
| `[4-2048]` | 1/2 | 0.0065 (3 and 6) | 0.0069 (12) | 1.06x | 0.0090 (5) | 0.0091 (5) | 1.01x |
| `[4-2048]` | 2/2 | 0.0092 (0) | 0.0084 (0) | 0.91x | 0.0116 (11) | 0.0097 (5) | 0.84x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.06x.

Token by token, the largest ratios are 1.31x for L-inf (prompt 1, generated
token 2: CPU BF16 0.0039, Neuron 0.0051) and 1.11x for L2 (prompt 1, token
12: 0.0052 and 0.0058), the same in both cases. The per-token checks that the
log prints for information, `pp_tok_linf_1.5x`, `pp_tok_l2_1.5x`,
`pp_tok_linf_2.0x` and `pp_tok_l2_2.0x`, and the static checks
`pp_static_0.03` and `pp_static_0.05` are 2/2 in both cases. Of the
cross-prompt checks, `agg_l2_1.2x`, `agg_l2_1.5x` and `agg_linf_1.5x` pass,
and `agg_linf_1.2x` fails at generated token 7 (CPU BF16 0.0063, Neuron
0.0080, 1.27x). The test does not assert these checks.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. Paris is famous for its museums and art galleries, f'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 0: \n        return 0\n    elif n == 1: \n       '` |

### Exceptions

- **Image input.** The vision tower, the pixel shuffle and the `mlp1`
  projector are not implemented and their weights are not loaded. With this
  package installed, vLLM serves the checkpoint as a text-only model.
- **Other tensor-parallel sizes.** TP 8 is the only device setup. TP 2 runs
  in the CPU tests only on a tiny checkpoint; TP 1, 4, 16 and 32 are untested.
- **LNC 2, Trn3, more than one node, and other plugin versions** are
  untested.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 7 and 12 tokens with 16 generated tokens (28 positions at most)
  under a 2,048-token `max_model_len`. Logit accuracy for longer sequences, up
  to the 2,048 positions, is untested; the long-prompt serve smoke (1,454
  prompt tokens and 512 generated tokens, 1,966 of the 2,048 positions)
  checks only the prompt and completion lengths, not the output.
- **Context beyond 2,048 tokens.** The text config has
  `max_position_embeddings` 131072 and `config.json` has
  `max_sequence_length` 16384; a `--max-model-len` above 2,048 is untested.
- **Batches.** Batch sizes other than 1 and 4 in the logit test are untested,
  and the logit test puts the same prompt in every batch row. Different
  prompts in one batch run only in the serve smoke request with all three
  prompts, without a reference comparison.
- **The `LLM(...)` example under Usage** is not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length, LNC
  and prefill bucket arguments, but from a local snapshot of the pinned
  revision, with one decode batch bucket per case (1 or 4) and with the logit
  arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- **Chunked and segmented prefill.** Every test sets `max_num_batched_tokens`
  to `max_model_len`, so each prompt prefills in one step. The segmented
  prefill path is in the code but untested. Without segmented prefill, the
  factory rejects `max_num_batched_tokens` below `max_model_len`.
- **Prefix caching** is untested; every test turns it off.
- **Quantization.** BF16 only. The factory rejects quantized checkpoints and
  an FP8 KV cache.
- **Sampling.** The tests use greedy on-device sampling (`"all_greedy":
  true`); non-greedy on-device sampling is untested.
- **The chat endpoint, LoRA, speculative decoding, and dataset evaluation**
  are untested; the factory rejects LoRA and speculative decoding.
- **`inputs_embeds`** is not supported; the model raises a `ValueError`.
