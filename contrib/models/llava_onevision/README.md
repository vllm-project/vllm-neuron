# LLaVA-OneVision (language model, llava-onevision-qwen2-7b-ov-hf)

This folder serves the language model of LLaVA-OneVision with vLLM on AWS
Trainium through the `vllm-neuron` plugin: the Qwen2 text decoder and the LM
head of `llava-hf/llava-onevision-qwen2-7b-ov-hf`, a
`LlavaOnevisionForConditionalGeneration` checkpoint, in BF16. The decoder has
28 layers, hidden size 3584, grouped-query attention (28 Q heads, 4 KV heads,
head_dim 128) with a bias on Q, K and V, a SiLU gated MLP of size 18944,
RMSNorm, RoPE with theta 1e6, and a 152,128-id vocabulary with an untied LM
head. The SigLIP vision tower and the projector are not implemented: the
model takes text in and gives text out. `src/README.md` describes the
architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/llava_onevision
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `LlavaOnevisionForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup. `pip uninstall vllm-neuron-contrib-llava-onevision`
removes the registration.

vLLM has its own class for `LlavaOnevisionForConditionalGeneration` (its
LLaVA-OneVision model, which takes image and video input). This registration
replaces it for every checkpoint with that architecture while the package is
installed. The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal processor for the model
  and serves the checkpoint as a text model; a request with multimodal data
  fails (`test/unit/test_tiny_e2e.py` checks this with an image). The vision
  tower, projector and `image_newline` tensors of the checkpoint are not
  loaded.
- The engine must run in BF16. The checkpoint stores FP16 weights and its
  `config.json` says `float16`, so pass `--dtype bfloat16`; the factory
  refuses another model dtype. The loader casts each weight to BF16.

The configuration of the tests and of the commands below is tensor
parallelism 4 at LNC 1 on one `trn2.48xlarge`: 4 logical NeuronCores (4
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1, with 12 GiB of HBM per rank. The 28 Q heads and 4 KV heads give each
rank 7 Q heads and 1 KV head; the BF16 weights of the language model are
about 15.2 GB, about 3.8 GB per rank. The model length is 2048 tokens (the
checkpoint's `max_position_embeddings` is 32768), and a prompt prefills in
one step (`--max-num-batched-tokens` equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve llava-hf/llava-onevision-qwen2-7b-ov-hf \
    --host 127.0.0.1 --port 8000 \
    --revision 0d50680527681998e456c7b78950205bedd8a068 \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--dtype bfloat16`: the model runs in BF16 (see above).
- `"logical_nc_config": 1` sets the LNC degree of the tested setup. It is the
  vLLM Neuron 0.32 default, set explicitly here because the environment of a
  Neuron host can set another degree (`NEURON_LOGICAL_NC_CONFIG`).
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on
  (`kv_segment_size_buckets`), because a later chunk would not see the
  earlier ones. Segmented prefill is untested on a device.
- `--no-enable-prefix-caching`: the plugin needs segmented prefill for prefix
  caching.
- `"all_greedy": true` selects greedy on-device sampling, so send
  `temperature` 0. The bucket lists compile one prefill size and one decode
  batch size.
- `--revision` pins the config and the tokenizer of the tested revision.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="llava-hf/llava-onevision-qwen2-7b-ov-hf",
    revision="0d50680527681998e456c7b78950205bedd8a068",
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
            "on_device_sampling_config": {"all_greedy": True},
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
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Working (TP 4, LNC 1)                 | Not tested       |

The code in this folder has run on 0.32.0.1.3.0 only. Everything outside the
tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf/tree/0d50680527681998e456c7b78950205bedd8a068>
  — the checkpoint that the tests use, at revision
  `0d50680527681998e456c7b78950205bedd8a068`, which the tests pin. The model
  card gives the license as Apache 2.0. The checkpoint is a vision-language
  model; this folder serves only its language model with text input.

Other `LlavaOnevisionForConditionalGeneration` checkpoints are untested. The
config and the factory reject a RoPE type other than `default`, an activation
other than SiLU, a sliding window (`use_sliding_window` or a
`sliding_attention` layer), a quantization other than BF16, a model dtype
other than BF16, a TP degree that does not divide the Q heads, the MLP size or
the vocabulary (or that neither divides nor is a multiple of the KV head
count), and a chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `LLAVA_ONEVISION_CHECKPOINT_PATH` (a
local snapshot of the pinned revision) when it is set, and from the
HuggingFace Hub otherwise. The unit tests read only the JSON and tokenizer
files of the pinned revision and the safetensors headers; they download no
weights.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 4
and LNC 1 and validates its logits against the HF reference
(`LlavaOnevisionForConditionalGeneration` with text-only input, which runs its
Qwen2 language model; FP32 baseline and BF16 teacher-forced pass), with two
short prompts (`The color of the sky is` and
`A short summary of the history of the printing press:`) and 16 generated
tokens each at a 2048-token model length, batch 1 and batch 4. It asserts
`result.passed` of `multi_prompt_logit_validation` with the template's BF16
tolerance map (atol 1e-5 on every key; top-5 0.03, top-50 0.05, top-1000
0.08, all 0.09). It needs 4 logical NeuronCores at LNC 1 of one
`trn2.48xlarge`. The test registers the architecture in its own process and
fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/llava_onevision/test/integration/test_model.py \
    -v -s --timeout=10800
```

A first run computes the HuggingFace references on the host CPU (the FP32
model, then the BF16 model) and compiles the graphs.

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not
  a pooling or multimodal model, in place of vLLM's multimodal class).
- `test_config.py`: the text config of the pinned `config.json` from each
  config form, the rejected configurations (also the model dtype and prefill
  chunking checks that `from_configs` runs inside an engine), the TP 4 head
  and MLP layout and the rejected TP degrees, and the pinned revision in the
  tests and this README.
- `test_weight_mapping.py`: the weight mappings and the tensor shapes against
  the safetensors headers of the pinned revision (the 339 language model
  tensors of the 765).
- `test_tiny_model_cpu.py`: a tiny random FP16 checkpoint with the text head
  geometry of the 7B model at TP 4 (head_dim 128, 2 Q heads and 1 KV head per
  rank, 4736 MLP columns per rank) on 4 CPU ranks at LNC 1. It checks that the
  shards of the production `load_weights` put back together give the
  checkpoint, and that the logits match the HF
  `LlavaOnevisionForConditionalGeneration` (FP32 and BF16, three-way) for a
  padded prefill, a two-chunk segmented prefill and batch-2 decode steps.
- `test_tiny_e2e.py`: the whole vLLM pipeline in CPU mode at TP 4 on a tiny
  checkpoint with the geometry above, the 152,128-id vocabulary and the
  pinned tokenizer, and the refusal of a request with image data. It runs the
  integration test's `_full_vocab_generate_fn` on its two prompts (batch 2,
  16 greedy tokens each) and checks the logits against the HF reference,
  teacher-forced along the vLLM tokens: per prompt, the L-inf and L2 errors
  against FP32 are at most 5x and 3x those of the CPU BF16 reference, and the
  greedy tokens are the FP32 argmax wherever the FP32 top-2 margin is clear.
  On these short prompts the sigma-ratio is about 1.2, at the threshold of
  the distribution check, which `test_tiny_model_cpu.py` asserts on longer
  sequences.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/llava_onevision/test/unit -v --timeout=1800
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 4 and LNC 1: the CPU unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [llava-hf/llava-onevision-qwen2-7b-ov-hf](https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf)
at revision `0d50680527681998e456c7b78950205bedd8a068`, the revision that the
tests pin. The unit tests and the integration test read a local snapshot of
that revision through `LLAVA_ONEVISION_CHECKPOINT_PATH`. The server read the
Hub id with `--revision 0d50680527681998e456c7b78950205bedd8a068`.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance. The
integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1` in the
environment and `"logical_nc_config": 1` in `additional_config`. Every worker
logs `trn2, LNC 1`, 12.00 GiB of HBM per logical NeuronCore and 3.62 GiB of
model weights per rank. TP 4 uses 4 of the 128 logical NeuronCores of the
instance. vLLM logs a KV cache of 248,032 tokens. The integration test and
the server ran with `VLLM_NEURON_BACKEND=neuron_native` and the three
timeouts under Usage, and pytest with `--timeout=14400`. The first case
computed the HuggingFace references on the host CPU, and the second case read
them back from the golden cache.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU of the instance | 16 passed, 0 failed, 0 skipped (73.29 s) |
| `test_model_accuracy[1-2048]` | TP 4, LNC 1, BF16, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (155.075 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. The aggregate σ-ratio is 1.1939, above 1.0, so the σ-ratio rule does not pass the case; `agg_bc` FAIL. `pp_max_l2_1.5x` 2/2 and `pp_max_linf_1.5x` 1/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (270.156 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence in any row. The aggregate σ-ratio is 1.1939, above 1.0; `agg_bc` FAIL. `pp_max_l2_1.5x` 2/2 and `pp_max_linf_1.5x` 1/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, with `VLLM_NEURON_BACKEND=neuron_native`, after `pip install --no-deps -e contrib/models/llava_onevision` (the entry point `llava_onevision_neuron.plugin:register` registers the model) | passed (3/3 prompts): 3, 32 and 32 completion tokens |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,447-token prompt (a synthetic ledger of 46 trade records and a question), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens, `finish_reason` `length`, 17.1 s |

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The prompt is plain
text, without the chat template. The first 60 characters of the completion
are `'\nassistant\nThe ledger contains a series of trade records fro'`. The
completion then lists records under a `**Depot in Quito:**` heading and goes
on to the 512-token limit (the request sets `ignore_eos`); the smoke does not
check the content.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0237 at token 6 | 0.0237 at token 6 | 0.0237 at token 6 | 0.0237 at token 6 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0076 at token 9 | 0.0100 at token 3 | 0.0100 at token 3 | 0.0121 at token 11 | none (max 0.0000) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0237 at token 6 | 0.0237 at token 6 | 0.0237 at token 6 | 0.0237 at token 6 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0076 at token 9 | 0.0100 at token 3 | 0.0100 at token 3 | 0.0121 at token 11 | none in any of the 4 rows (max 0.0000) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the per-row maxima are the same in all 4 rows, and
they equal the `[1-2048]` maxima. Before it compares, the validator removes a
constant shift from the logits; the largest shift was 0.101205 (prompt 1) and
0.171662 (prompt 2) in both cases. The FP32 reference continues the prompts
with
`' blue.<|im_end|>\n<|im_start|>assistant\nThe sky is blue.<|im_end|>\n<|im_start|>assistant'`
and `' The printing press was invented by Johannes Gutenberg in the 15th century.'`.

No generated token of either prompt has an argmax divergence in either case:
the Neuron greedy token equals the CPU BF16 argmax at every token. The
validator follows the FP32 greedy sequence and prompts again after the first
token where the Neuron greedy token differs from the FP32 token. The log shows
one generate call for prompt 2 in both cases, so there the Neuron greedy
tokens equal the FP32 tokens at all 16 positions, in every batch row. For
prompt 1 it shows two generate calls in both cases. The input rate of the
second call (0.97 tokens/s over 15.45 s in `[1-2048]`, 1.06 tokens/s over
56.38 s for the 4 rows of `[4-2048]`) gives 15 input tokens per row: the 6
prompt tokens and the first 9 FP32 tokens. So at generated token 8, after
`'The'`, the Neuron greedy token is not the FP32 token `' sky'`, while it
equals the CPU BF16 argmax there: the BF16 reference and Neuron both differ
from FP32 at that token. From token 9 on, the Neuron greedy tokens equal the
FP32 tokens. The log does not record the logits of the two candidate tokens
at token 8.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio, the RMS of the Neuron error
against FP32 over the RMS of the CPU BF16 error, is 1.1939 in both cases. It
is above 1.0, so the σ-ratio rule does not pass either case. `agg_bc` is FAIL
in both: the cross-prompt Bhattacharyya coefficient is below 0.99 at 9 of the
16 generated tokens (tokens 1 to 6, 8, 11 and 15; lowest 0.8963, token 15).
The test asserts only `result.passed`; the per-prompt FP32 checks
`pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which the log prints for
information, are 1/2 and 2/2 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are row
0; they equal the `[1-2048]` rows:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0154 (token 8) | 0.0309 (token 6) | 2.01x | 0.0696 (token 1) | 0.0751 (token 1) | 1.08x |
| `[1-2048]` | 2/2 | 0.0128 (token 0) | 0.0124 (token 0) | 0.97x | 0.0258 (token 13) | 0.0250 (token 13) | 0.97x |
| `[4-2048]` | 1/2 | 0.0154 (token 8) | 0.0309 (token 6) | 2.01x | 0.0696 (token 1) | 0.0751 (token 1) | 1.08x |
| `[4-2048]` | 2/2 | 0.0128 (token 0) | 0.0124 (token 0) | 0.97x | 0.0258 (token 13) | 0.0250 (token 13) | 0.97x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. For L2
it holds for both prompts (1.08x and 0.97x). For L-inf it holds for prompt 2
(0.97x) and not for prompt 1 (2.01x), and `pp_max_linf_2.0x` is also 1/2.

Token by token, in both cases, the Neuron error is above 1.5 × the CPU BF16
error at tokens 4, 5 and 6 (L-inf) and 4 and 11 (L2) of prompt 1, and at
tokens 2, 8 and 9 (L-inf) and 3, 8 and 15 (L2) of prompt 2. The largest L-inf
ratio is 4.30x (prompt 1, token 6: 0.0309 against 0.0072) and the largest L2
ratio is 2.48x (prompt 1, token 4: 0.0292 against 0.0118). The per-token
checks that the log prints for information are `pp_tok_linf_1.5x` 0/2,
`pp_tok_l2_1.5x` 0/2, `pp_tok_linf_2.0x` 1/2 and `pp_tok_l2_2.0x` 0/2, and
the static checks are `pp_static_0.03` 1/2 and `pp_static_0.05` 2/2. The test
does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The smoke
checks that each request returns a non-empty output; it does not compare the
text with a reference.

| Prompt | Completion tokens | Output |
|---|---|---|
| `The capital of France is` | 3 | `' Paris.'` (the whole output) |
| `1, 2, 3, 4, 5,` | 32 | `' 6, 7, 8, 9, 10 11, 12, 13, 14, '` (the whole output) |
| `def fibonacci(n):` | 32 | `' \n    if n <= 0: \n        return 0\n    elif n == 1: \n       '` |

The output of the second prompt has no comma after `10`. The run has no
reference output for these prompts, so it does not show whether the
HuggingFace model gives the same text.

One more request sent all 3 prompts at `max_tokens` 16. For each prompt it
returned the output above or a prefix of it: `' Paris.'`,
`' 6, 7, 8, 9, 10 '` and `' \n    if n <= 0: \n        return 0\n    elif'`.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `LlavaOnevisionForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Qwen2 text decoder and untied LM head, BF16; text input only |
| Parallelism | TP 4 at LNC 1 on one `trn2.48xlarge` (7 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the logit test prompts are 6 and 11 tokens plus 16 generated tokens; the long-prompt serve smoke runs one 1,447-token prompt with 512 generated tokens and checks only the token counts |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/llava_onevision` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--dtype bfloat16`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

Not tested or not supported:

- Image and video input (not implemented: the vision tower and the projector
  are not built).
- TP degrees other than 4 on Neuron (the CPU unit tests run TP 4 only), LNC 2,
  more than one node, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- Accuracy of prompts longer than the two short prompts of the integration
  test (6 and 11 tokens, each with 16 generated tokens). The long-prompt serve
  smoke (one 1,447-token prompt, 512 generated tokens) checks only the token
  counts and the finish reason, not the logits or the text. Model lengths
  above 2048 tokens, up to the 32768 positions of the config, are untested.
- Batch sizes other than 1 and 4 in the logit test, and batches that hold
  different prompts: the logit test puts the same prompt in every batch row,
  and the 3-prompt serve request is not compared with a reference.
- Endpoints other than `/v1/completions`. The chat template of the checkpoint
  and `/v1/chat/completions` are untested.
- Quantization, the FP8 KV cache, prefix caching, segmented (chunked)
  prefill on a device, prompt embeddings, decode context-length buckets, LoRA,
  speculative decoding, pipeline parallelism, non-greedy on-device sampling
  and asynchronous scheduling.
- The offline `LLM(...)` example under Usage was not run as written. The
  `[4-2048]` case of the integration test builds `LLM(...)` with the same
  parallelism, length, batch and LNC arguments and the same buckets, but from
  a local snapshot of the pinned revision, with its own registration and the
  logit arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- Dataset evaluation (for example GSM8K or MMLU), latency and throughput.
- Other `LlavaOnevisionForConditionalGeneration` checkpoints.
