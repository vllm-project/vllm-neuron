# Kanana-1.5-V (text decoder, kanana-1.5-v-3b-instruct)

Serve the text path of `kakaocorp/kanana-1.5-v-3b-instruct` (the Llama text
decoder and its `lm_head`, in BF16) with vLLM on AWS Trainium through the
`vllm-neuron` plugin. The Qwen2-VL vision encoder and the C-Abstractor
projector are not implemented: the model takes text in and gives text out.
The implementation is in `src/`, and `src/README.md` describes the
architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/kanana_v
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
runs in every vLLM process (the front end, the engine core and each Neuron
worker) and registers two things:

- The factory of this folder for `KananaVForConditionalGeneration`, the
  architecture in the checkpoint's `config.json`. vLLM ships its own class for
  this architecture, which takes text and image input. While the package is
  installed, this registration replaces it with the Neuron text decoder, so
  vLLM does not accept image input for the architecture.
- The config class of `src/hf_config.py` for the model type `kanana-1.5-v`,
  with `transformers.AutoConfig`. The checkpoint names its config class
  through `auto_map` (remote code); `AutoConfig` prefers the registered class,
  so `--trust-remote-code` is not needed, and the commands below do not pass
  it. The tokenizer loads from the checkpoint's `tokenizer.json`.

`vllm serve` and `LLM(...)` then find the architecture with no other setup.
The factory does not implement vLLM's multimodal interface, so vLLM serves the
checkpoint as a text model, and the weight loading skips the vision tensors.

The configuration of the tests and of the commands below is tensor
parallelism 4 at LNC 1 on one `trn2.48xlarge`: 4 logical NeuronCores (4
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 32 Q heads and 8 KV heads give each rank 8 Q heads and 2 KV heads. The
workers log 1.40 GiB of BF16 model weights per rank, of the 12 GiB of HBM that
each rank has at LNC 1. The model length is
2048 tokens, and a prompt prefills in one step (`--max-num-batched-tokens`
equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the graphs before the engine reports ready. The
integration test raises these timeouts unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve kakaocorp/kanana-1.5-v-3b-instruct \
    --host 127.0.0.1 --port 8000 \
    --revision 2e00ef13ccec2e99459a8eada18a1bfd05bff44b \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--dtype bfloat16` is the dtype of the checkpoint. The config rejects
  another text dtype.
- `--max-num-batched-tokens` equal to `--max-model-len` prefills a prompt in
  one step. Without segmented prefill (`kv_segment_size_buckets`), the
  factory rejects a smaller token budget.
- `"logical_nc_config": 1` sets LNC 1 explicitly. It is the default of vLLM
  Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer only: the vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the default branch. To
  serve the pinned weights, download that revision and pass its local
  directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "kakaocorp/kanana-1.5-v-3b-instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="kakaocorp/kanana-1.5-v-3b-instruct",
    revision="2e00ef13ccec2e99459a8eada18a1bfd05bff44b",
    dtype="bfloat16",
    tensor_parallel_size=4,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
for output in llm.generate(["The capital of France is"], sampling_params):
    print(output.outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 4, LNC 1)           | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/kakaocorp/kanana-1.5-v-3b-instruct/tree/2e00ef13ccec2e99459a8eada18a1bfd05bff44b>
  — the checkpoint that the tests use, at revision
  `2e00ef13ccec2e99459a8eada18a1bfd05bff44b`, which the tests pin.

License: the model card lists the license as `other` (`license_name:
kanana`) and links to the repository's `LICENSE` file, the Kanana License
Agreement. It is not an open-source license: it restricts use to its use
policy, sets conditions on redistribution, and requires a separate commercial
license to offer the model or derivative works to third parties as a service
(through an API or a cloud platform, as an on-premise or system-integration
deployment, or on a device) or for a provider whose services have more than
10 million monthly active users. Read it before use.

Other Kanana-1.5-V checkpoints are untested. The config and the factory
reject an activation other than SiLU, RoPE scaling, projection bias, a dtype
or quantization other than BF16, an FP8 KV cache, structured outputs, data or
decode context parallelism, and a TP degree that does not shard the heads and
the intermediate size.

## Testing

The integration test builds a vLLM engine with `LLM(...)` at TP 4 and LNC 1
and validates its logits against a HuggingFace reference: `transformers`'
`LlamaForCausalLM` with the checkpoint's `language_model.*` tensors (the
decoder and the untied `lm_head`), which is what the checkpoint's own model
runs on a text-only prompt. It runs two short prompts with 16 generated
tokens each at a 2048-token model length, batch 1 and batch 4, and asserts
`result.passed` of `multi_prompt_logit_validation` (every prompt within the
tolerance map, or the aggregate σ-ratio at most 1.0, or the aggregate
Bhattacharyya check) and, for every prompt, the per-prompt checks
`pp_max_linf_1.5x` and `pp_max_l2_1.5x`: the largest L-inf and L2 errors of the
Neuron logits against FP32 are below 1.5x those of the CPU BF16 reference. It
needs 4 NeuronCores of one `trn2.48xlarge`:

```bash
VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/kanana_v/test/integration/test_model.py \
    -v -s --timeout=10800
```

The test registers the config class and the architecture in its own process,
so it does not need the `pip install`. vLLM's engine core and workers inherit
that registration through the `fork` start method; the test fails early when
`VLLM_WORKER_MULTIPROC_METHOD` is set to anything else.

The tests read the pinned checkpoint from `KANANA_V_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
at the pinned revision otherwise. They load `src/` by file location through
`test/_local_src.py`, so they need no particular working directory. Collect
one contrib model per pytest invocation, or pass `--import-mode=importlib`,
because every contrib model has a `test/integration/test_model.py`.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device:

- `test_registration.py`: the entry point, `register()` (which replaces vLLM's
  class), the config parse without remote code (through `transformers` and
  through vLLM), vLLM's view of the factory as a text generation model, and
  the pinned revision.
- `test_config.py`: the config of the pinned checkpoint in each form, the
  rejected configurations, the TP degrees, the vocabulary padding and the
  factory's checks.
- `test_weight_mapping.py`: the weight mapping against the tensor names and
  shapes of the pinned checkpoint, the attention loaders at TP 1, 2, 4, 8 and
  16, the padded `lm_head` loader and the pad-logit mask.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the 3B text decoder
  geometry and a vocabulary that TP 4 does not divide, on 4 CPU ranks. It
  checks that the weight shards reassemble the checkpoint and that the logits
  match the HF reference (three-way) for a padded prefill, a two-chunk
  segmented prefill and batch-2 decode.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/kanana_v/test/unit -v --timeout=1800
```

### Module tests

This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-05)

Every result in this section comes from one run of the code and tests in this
folder on one `trn2.48xlarge`, at TP 4 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [kakaocorp/kanana-1.5-v-3b-instruct](https://huggingface.co/kakaocorp/kanana-1.5-v-3b-instruct)
at revision `2e00ef13ccec2e99459a8eada18a1bfd05bff44b`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `KANANA_V_CHECKPOINT_DIR`. The server loaded the Hub id with
`--revision`; the default branch of the Hub repository is at the pinned
revision, so the server read the same weights.

The integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1` in
their environment as well as `"logical_nc_config": 1`. The workers log
`Neuron HBM: 1.41 GiB used, 10.59 GiB free (trn2, LNC 1)` after the weights
load, and a KV cache budget from 12.00 GiB of HBM per logical NeuronCore and
1.40 GiB of model weights. Neither log has an `[lnc1-fallback]` line. TP 4
uses 4 of the 128 logical NeuronCores of the instance at LNC 1.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance | 38 passed, 0 failed, 0 skipped (32.49 s) |
| `test_model_accuracy[1-2048]` | TP 4, LNC 1, BF16, batch 1, model length 2,048, each prompt prefilled in one step, 2 prompts of 7 and 12 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (169.461 s) on the aggregate σ-ratio, 0.9214 ≤ 1.0. Two-way check: 1/2 prompts within every `TOL_MAP` bound; prompt 2 is over every bound at generated token 8, where its argmax diverges with a gap of 0.1250, over the 1-ULP bound. `agg_bc` is FAIL. The asserted per-prompt FP32 checks are `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (183.772 s) on the aggregate σ-ratio, 0.9214 ≤ 1.0. Two-way check: 1/2 prompts within every `TOL_MAP` bound; prompt 2 is over every bound at generated token 8 in all 4 rows, where its argmax diverges with a gap of 0.1250, over the 1-ULP bound. `agg_bc` is FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 |
| `vllm serve` smoke | The serve command under Usage, with the timeout variables, after `pip install --no-deps -e contrib/models/kanana_v` (the folder declares no dependencies) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,454-token prompt (a synthetic ledger of 54 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,454 prompt tokens (one prefill step), 512 completion tokens (1,966 of the 2,048 positions), `finish_reason` `length`, 5.3 s |

The integration test took 354.14 s for both cases. The HuggingFace reference
was computed in the first case (54.08 s) and read from the cache in the
second. Each integration case and the server warmed up one prefill graph (the
2,048-token bucket) and one decode graph: batch 1 and batch 4 in the two
integration cases, batch 4 in the server. The engine reports a KV cache of
108,512 tokens.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check, and the content of
the completion is not checked. The first 60 characters of the completion are
`' \n\n**Depot Quito:**\n- Day 126: Weighed 955 units of tea (mud'`; the
completion goes on to restate records of the ledger, depot by depot.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0141 at token 12 | 0.0190 at token 12 | 0.0236 at token 12 | 0.0170 at token 12 | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | FAILED | 0.0546 at token 8 (> 0.03) | 0.0650 at token 8 (> 0.05) | 0.1182 at token 8 (> 0.08) | 0.2051 at token 8 (> 0.09) | at token 8, gap 0.1250 (over the bound) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0141 at token 12 | 0.0190 at token 12 | 0.0236 at token 12 | 0.0170 at token 12 | none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | FAILED | 0.0546 at token 8 (> 0.03) | 0.0650 at token 8 (> 0.05) | 0.1182 at token 8 (> 0.08) | 0.2051 at token 8 (> 0.09) | at token 8 in all 4 rows, gap 0.1250 (over the bound) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of prompt 1 is within every bound: 16 in
`[1-2048]` and 64 (16 in each of 4 batch rows) in `[4-2048]`. In prompt 2,
generated token 8 is the only token outside the bounds, in every batch row.
In `[4-2048]` the per-row maxima are the same in all 4 rows. Before it
compares, the validator removes a constant shift from the logits; the largest
shift was 0.095454 (prompt 1) and 1.598552 (prompt 2) in both cases. The FP32
reference continues the prompts with
`' blue. The sky is blue because of Rayleigh scattering. Rayleigh scattering is'`
and `' The printing press was invented in the 0th century by a Chinese man named'`.

Generated token 8 of prompt 2 is the argmax divergence. There the FP32
reference and Neuron pick the same token, the digit `0` (`the 0th century`),
and the CPU BF16 reference, teacher-forced along the FP32 tokens, has a
different argmax: the CPU BF16 reference flips, not Neuron. The Neuron greedy
tokens of prompt 2 are the FP32 greedy tokens in every batch row: the
validator re-prompts from the first token where the Neuron sequence leaves
the FP32 sequence, and the log has one 16-token generation per prompt and
case. The Neuron logit of `0`
is 0.1250 above the Neuron logit of the CPU BF16 argmax. The divergence bound
is 1 BF16 ULP of the larger of the two Neuron logits; 0.1250 is over it, so
that ULP is at most 0.0625 (logits below 16 in magnitude) and the gap is at
least 2 ULPs. At this token the CPU BF16 reference has its largest error
against FP32 in the run (L-inf 0.1853, L2 0.9170), and the Neuron error is
lower (0.1080 and 0.8445). The log prints the Neuron gap, not the logits of
the two tokens.

Both cases passed `result.passed` on the aggregate σ-ratio, 0.9214 ≤ 1.0 in
both: the per-prompt two-way check passes 1/2 prompts, and `agg_bc` is FAIL.
The test also asserts, for every prompt, the per-prompt FP32 checks
`pp_max_linf_1.5x` and `pp_max_l2_1.5x`; both are 2/2 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, at the token in parentheses; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0215 (2) | 0.0120 (12) | 0.56x | 0.0323 (6) | 0.0306 (6) | 0.95x |
| `[1-2048]` | 2/2 | 0.1853 (8) | 0.1080 (8) | 0.58x | 0.9170 (8) | 0.8445 (8) | 0.92x |
| `[4-2048]` | 1/2 | 0.0215 (2) | 0.0120 (12) | 0.56x | 0.0323 (6) | 0.0306 (6) | 0.95x |
| `[4-2048]` | 2/2 | 0.1853 (8) | 0.1080 (8) | 0.58x | 0.9170 (8) | 0.8445 (8) | 0.92x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 0.95x.

Token by token, the largest ratios are 1.16x for L-inf (prompt 2, generated
token 5: CPU BF16 0.0078, Neuron 0.0091) and 1.30x for L2 (prompt 2, token 2:
0.0064 and 0.0083), the same in both cases. The per-token checks that the log
prints for information, `pp_tok_linf_1.5x`, `pp_tok_l2_1.5x`,
`pp_tok_linf_2.0x` and `pp_tok_l2_2.0x`, are 2/2 in both cases. The static
checks `pp_static_0.03` and `pp_static_0.05` are 1/2 in both cases: the
Neuron L-inf maximum of prompt 2 is 0.1080, and the CPU BF16 reference itself
has 0.1853 there. The test does not assert these checks.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of Germany is Berlin. The capital of Ita'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' # 재귀 함수\n    if n <= 1:\n        return n\n    else:\n        r'` |

The comment in the third output is Korean for "recursive function".

### Exceptions

- **Prompt 2 is over the two-way bounds** at generated token 8, where the
  argmax diverges (gap 0.1250, over 1 ULP) and every top-K error is over its
  bound. Neuron picks the FP32 token there, and the CPU BF16 reference does
  not. The test passes on the aggregate σ-ratio and on the per-prompt FP32
  checks, which it asserts.
- **Image input.** The Qwen2-VL vision encoder and the C-Abstractor projector
  are not implemented. A request with an image is not supported.
- **Other tensor-parallel sizes.** TP 4 is the only device setup. TP 4 also
  runs in the CPU tests; TP 1, 2, 8 and 16 are built only in the loader tests
  and are untested on a device.
- **LNC 2, Trn3, more than one node, and other plugin versions** are
  untested.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 7 and 12 tokens with 16 generated tokens (28 positions at most)
  under a 2,048-token `max_model_len`. Logit accuracy for longer sequences, up
  to the 2,048 positions, is untested; the long-prompt serve smoke (1,454
  prompt tokens and 512 generated tokens, 1,966 of the 2,048 positions)
  checks only the prompt and completion lengths, not the output.
- **Batches.** Batch sizes other than 1 and 4 in the logit test are untested,
  and the logit test puts the same prompt in every batch row. Different
  prompts in one batch run only in the serve smoke request with all three
  prompts, without a reference comparison.
- **The `LLM(...)` example under Usage** is not run as written. The
  `[4-2048]` case of the integration test builds `LLM(...)` with the same
  parallelism, length, batch, LNC and bucket arguments, but from a local
  snapshot of the pinned revision and with the logit arguments
  (`max_logprobs=-1`, `logprobs_mode="raw_logits"`, greedy on-device
  sampling).
- **Context beyond 2,048 tokens.** `max_position_embeddings` is 32,768, and
  every length above 2,048 is untested.
- **Chunked and segmented prefill.** Every device test sets
  `max_num_batched_tokens` to `max_model_len`, so each prompt prefills in one
  step. The segmented prefill path runs only in the CPU test. Without
  segmented prefill, the factory rejects `max_num_batched_tokens` below
  `max_model_len`.
- **Prefix caching** is untested; every test turns it off.
- **Quantization.** BF16 weights only. The factory rejects an FP8 KV cache.
- **Structured outputs** are rejected: the padded vocabulary of the LM head
  has columns that the structured-output mask does not cover.
- **Sampling.** The tests use greedy on-device sampling (`"all_greedy":
  true`); non-greedy on-device sampling is untested.
- **Chat template.** The tests send raw prompts. A chat request through the
  checkpoint's chat template is untested.
- **LoRA, speculative decoding, and dataset evaluation** are untested.
