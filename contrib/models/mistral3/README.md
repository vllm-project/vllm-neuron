# Mistral-Small-3.1 (text, Mistral-Small-3.1-24B-Instruct-2503)

This folder serves the text path of Mistral-Small-3.1 with vLLM on AWS
Trainium through the `vllm-neuron` plugin: the text decoder and the `lm_head`
of `mistralai/Mistral-Small-3.1-24B-Instruct-2503`
(`Mistral3ForConditionalGeneration`), in BF16. The decoder is a dense Mistral
decoder with 40 layers, hidden size 5120, GQA attention (32 Q heads, 8 KV
heads, head_dim 128) without bias, a SiLU gated MLP of size 32768, RMSNorm,
unscaled 1D RoPE (theta 1e9), full causal attention on every layer, and a
separate `lm_head` over 131,072 ids. The Pixtral vision tower and the
multimodal projector are not implemented: the model takes text in and gives
text out. `src/README.md` describes the architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/mistral3
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Mistral3ForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `Mistral3ForConditionalGeneration`, which also
takes images. This registration replaces it while the package is installed.
The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal config for the model and
  serves the checkpoint as a text model. vLLM rejects a request with an image
  (`ValueError: Multi-modal processor not available for text-only models`).
- The weight loading reads the text decoder and the `lm_head` from the
  HuggingFace-format shards (`model-0000N-of-00010.safetensors`, listed in
  `model.safetensors.index.json`). It skips the vision tower and the projector
  tensors, and it does not read `consolidated.safetensors`, the second copy of
  the weights in the Mistral format.
- A prompt prefills in one step. The factory refuses segmented prefill, a
  `--max-num-batched-tokens` below `--max-model-len`, and prefix caching,
  because the prefill attention sees only the tokens of its own step.

The configuration of the tests and of the commands below is tensor
parallelism 16 at LNC 1 on one `trn2.48xlarge`: 16 logical NeuronCores (16
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. The 32 Q heads and 8 KV heads give each rank 2 Q heads and 1 KV head
(each KV head is on 2 ranks). Each rank holds 2.79 GiB of BF16 text decoder
and `lm_head` weights (from the worker log) in the 12 GiB of HBM of a logical
NeuronCore at LNC 1. The model length is 2048 tokens, and a prompt prefills
in one step (`--max-num-batched-tokens` equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=10800 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve mistralai/Mistral-Small-3.1-24B-Instruct-2503 \
    --host 127.0.0.1 --port 8000 \
    --revision 6422280d08bb8453a133c022ef110d6fdef41559 \
    --config-format hf --tokenizer-mode hf \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--config-format hf --tokenizer-mode hf` read the HuggingFace config and
  tokenizer. The repository also has the Mistral-format files
  (`params.json`, `tekken.json`, `consolidated.safetensors`); the model
  implements the HuggingFace format.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a smaller value.
- `--no-enable-prefix-caching` is required: the factory rejects prefix
  caching.
- `--max-model-len` up to 131072 (`max_position_embeddings`) is accepted.
  Lengths above 2048 are untested.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--no-async-scheduling` keeps the setup of the integration test.
- `--revision` pins the config and the tokenizer. For a Hub id, the weight
  loading of this folder downloads the index shards at the same revision.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="mistralai/Mistral-Small-3.1-24B-Instruct-2503",
    revision="6422280d08bb8453a133c022ef110d6fdef41559",
    config_format="hf",
    tokenizer_mode="hf",
    dtype="bfloat16",
    tensor_parallel_size=16,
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
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 16, LNC 1)          | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/tree/6422280d08bb8453a133c022ef110d6fdef41559>
  — the checkpoint that the tests use, at revision
  `6422280d08bb8453a133c022ef110d6fdef41559`, which the tests pin. The model
  card lists the license as Apache 2.0.

Other Mistral3 checkpoints are untested. The config and the factory reject a
text config with a sliding window, a RoPE type other than the default, an
activation other than SiLU, a projection bias, a tied `lm_head`, a quantized
checkpoint, a quantization other than BF16, an FP8 or packed FP8 KV cache,
attention, MLP, embedding or LM head data parallelism, decode context
parallelism, speculative decoding, LoRA, a TP degree that does not shard the
heads or the MLP, segmented prefill, a chunked prefill and prefix caching.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `MISTRAL3_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
at the pinned revision otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 16
and LNC 1 from a local snapshot of the pinned revision and validates its
logits against the HF reference (the `transformers`
`Mistral3ForConditionalGeneration` on the host CPU, FP32 and BF16), with two
short prompts and 16 generated tokens each at a 2048-token model length,
batch 1 and batch 4. It asserts `result.passed` of
`multi_prompt_logit_validation`. It needs 16 logical NeuronCores (LNC 1) of
one `trn2.48xlarge`, and about 100 GB of host memory for the FP32 reference. The
test registers the architecture in its own process and fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/mistral3/test/integration/test_model.py \
    -v -s --timeout=18000
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device. It downloads the index,
config and tokenizer files of the pinned revision (no weights) unless
`MISTRAL3_CHECKPOINT_DIR` is set:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, an import-free `src/__init__.py`, and vLLM's view of the
  factory (a text generation model, not a pooling or multimodal model, in
  place of vLLM's own class). It also checks that the tests and the READMEs
  pin the same revision.
- `test_config.py`: the config of the pinned checkpoint (as a dict and as the
  `transformers` config), the rejected configurations, the head split at
  TP 16, and the prefill, KV cache dtype, speculative decoding, LoRA and
  decode context parallel checks of the factory.
- `test_weights.py`: the weight mappings against the index of the pinned
  checkpoint, and the selection of the index shards next to
  `consolidated.safetensors`.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the per-rank head
  geometry of the 24B model at TP 16 (2 Q heads and 1 KV head per rank, each
  KV head on 2 ranks) on 4 CPU ranks (TP 4). It checks that the HF reference
  keeps the separate `lm_head`, that the shards of the production
  `load_weights` put back together give the checkpoint, and that the logits
  of a padded prefill and two decode steps match the HF reference (FP32 and
  BF16, three-way), with the padding writes kept out of the KV cache.
- `test_tiny_e2e_cpu.py`: the same tiny checkpoint served through vLLM on CPU
  at TP 2 with the engine arguments above: two text requests whose raw
  logits match the HF reference, and a rejected request with an image.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/mistral3/test/unit -v --timeout=1800
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 16 and LNC 1: the CPU unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [mistralai/Mistral-Small-3.1-24B-Instruct-2503](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/tree/6422280d08bb8453a133c022ef110d6fdef41559)
at revision `6422280d08bb8453a133c022ef110d6fdef41559`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `MISTRAL3_CHECKPOINT_DIR`; the server loaded the Hub id with
`--revision 6422280d08bb8453a133c022ef110d6fdef41559`.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance. The
integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1`,
`VLLM_NEURON_BACKEND=neuron_native` and the three timeouts under Usage, and
set `"logical_nc_config": 1`. Every worker logs `trn2, LNC 1`, 12.00 GiB of
HBM per logical NeuronCore and 2.79 GiB of model weights per rank. TP 16 uses
16 of the 128 logical NeuronCores of the instance. vLLM logs a KV cache of
173,632 tokens in both integration cases and in the server. No log of the run
has an `[lnc1-fallback]` warning.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` and `VLLM_NEURON_BACKEND=neuron_native` on the host CPU | 35 passed, 0 failed, 0 skipped (123.59 s) |
| `test_model_accuracy[1-2048]` | TP 16, LNC 1, BF16, batch 1, model length 2,048, single-step prefill (`max_num_batched_tokens` 2,048), 2 prompts of 7 and 12 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (233.271 s, with the HuggingFace reference) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, with two argmax divergences within 1 ULP (prompt 2, generated tokens 9 and 13, Δ 0.0000). Aggregate σ-ratio 0.9591 ≤ 1.0; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (297.989 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound; the same two divergences of prompt 2 in each of the 4 rows (8 in all, each Δ 0.0000). Aggregate σ-ratio 0.9591 ≤ 1.0; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/mistral3` (the entry point `mistral3_neuron.plugin:register` registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,444-token prompt (a synthetic ledger of 46 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,444 prompt tokens, 512 completion tokens (1,956 of the 2,048 positions), `finish_reason` `length`, 8.2 s |

The integration test took 532.17 s for both cases. `[1-2048]` computed the
HuggingFace reference (FP32, then BF16) on the host CPU in 37.99 s, and
`[4-2048]` read it from the golden cache. The engine start of each case took
98.90 s and 69.69 s (compilation 97.52 s and 68.27 s), and the server's took
72.64 s (compilation 71.28 s).

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`' Below is a detailed report summarizing the ledger by depot,'`. Under
`### Quito` it lists the three Quito records of the ledger (records 1, 17 and
13), and gives day 13 for record 17, whose day is 32.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0100 at token 12 | 0.0100 at token 12 | 0.0100 at token 12 | 0.0100 at token 12 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0086 at token 9 | 0.0246 at token 12 | 0.0246 at token 12 | 0.0246 at token 12 | 0.0000 at tokens 9 and 13, accepted |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0100 at token 12 | 0.0100 at token 12 | 0.0100 at token 12 | 0.0100 at token 12 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0086 at token 9 | 0.0246 at token 12 | 0.0246 at token 12 | 0.0246 at token 12 | 0.0000 at tokens 9 and 13 in each of the 4 rows, accepted |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token passed: 16 per prompt in `[1-2048]`, and 64 per
prompt (16 in each of 4 batch rows) in `[4-2048]`, where each row has the
maxima above. Before it compares, the validator removes a constant shift from
the logits; the largest shift was 0.035317 (prompt 1) and 0.083280 (prompt 2)
in both cases. The FP32 reference continues the prompts with
`' blue because of a particular type of scattering called Rayleigh scattering. As light from'`
and `' The printing press was invented by Johannes Gutenberg in the 1440'`.

At generated tokens 9 and 13 of prompt 2, the Neuron greedy token is not the
argmax of the CPU BF16 reference. The gap between the Neuron logits of the
two tokens prints as 0.0000, within the 1-ULP bound, so the validator
accepts both tokens (K5 0.0086 and 0.0074, All 0.0086 and 0.0087)
and teacher-forces the reference token. The log prints the gap, not the two
token ids or their FP32 and CPU BF16 logits.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio, 0.9591 ≤ 1.0, also holds, and
`agg_bc` is FAIL. The test asserts only `result.passed`.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; ratio of the two maxima). The log
prints these metrics for batch row 0, and they are the same in both cases:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0088 (token 13) | 0.0084 (token 15) | 0.95x | 0.0216 (token 15) | 0.0236 (token 15) | 1.09x |
| `[1-2048]` | 2/2 | 0.0417 (token 12) | 0.0228 (token 12) | 0.55x | 0.1437 (token 12) | 0.1293 (token 12) | 0.90x |
| `[4-2048]` | 1/2 | 0.0088 (token 13) | 0.0084 (token 15) | 0.95x | 0.0216 (token 15) | 0.0236 (token 15) | 1.09x |
| `[4-2048]` | 2/2 | 0.0417 (token 12) | 0.0228 (token 12) | 0.55x | 0.1437 (token 12) | 0.1293 (token 12) | 0.90x |

`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both cases: the largest
ratio above is 1.09x. Token by token, the Neuron error is 1.5 × the CPU BF16
error or more at three generated tokens, where the CPU BF16 error is small:
L-inf 1.71x at token 11 of prompt 1 (0.0071 against 0.0041), L2 1.59x at
token 0 of prompt 1 (0.0059 against 0.0037) and L-inf 1.54x at token 9 of
prompt 2 (0.0076 against 0.0049). So `pp_tok_linf_1.5x` is 0/2 and
`pp_tok_l2_1.5x` 1/2 in both cases. The other checks that the log prints for
information are `pp_static_0.03` and `pp_static_0.05` 2/2, and, across
prompts, `agg_l2_1.2x`, `agg_l2_1.5x` and `agg_linf_1.2x` FAIL and
`agg_linf_1.5x` PASS. The test asserts none of these checks.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The smoke
checks that each output is non-empty; it does not compare the text with a
reference.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. It is the most populous city in France and the admin'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' # n is the number of terms\n    fib_sequence = [0, 1]\n    wh'` |

One more request sent the 3 prompts at `max_tokens` 16 and returned a prefix
of each output above.

### Exceptions

Not tested or not supported:

- **Image input.** The Pixtral vision tower and the multimodal projector are
  not implemented. vLLM rejects a request with an image.
- **Other parallel layouts.** TP 16 is the only device setup. The CPU tests
  run TP 2 and TP 4 on a tiny checkpoint only. LNC 2, more than one node,
  data parallelism and pipeline parallelism are untested.
- **Trn3 and other plugin versions** are untested.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 7 and 12 tokens with 16 generated tokens (28 positions at most)
  under a 2,048-token `max_model_len`. Logit accuracy for longer sequences, up
  to the 2,048 positions, is untested. The long-prompt serve smoke reaches
  1,956 of the 2,048 positions (1,444 prompt tokens and 512 generated tokens)
  and checks only the token counts and the finish reason, not the output.
- **Context beyond 2,048 tokens.** `max_position_embeddings` is 131,072, and
  every length above 2,048 is untested.
- **Batch sizes.** The logit test runs batch 1 and batch 4, with the same
  prompt in every batch row. The serve smoke sends at most 3 prompts in one
  request.
- **Chunked and segmented prefill, and prefix caching**, are not supported:
  the factory rejects them.
- **Quantization.** BF16 weights only. The factory rejects an FP8 KV cache.
- **Sampling and scheduling.** The logit test uses greedy on-device sampling
  (`"all_greedy": true`), and the serve smoke sends greedy requests;
  non-greedy on-device sampling is untested. Every run sets
  `--no-async-scheduling`; asynchronous scheduling is untested.
- **The offline `LLM(...)` example under Usage** was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, but from a local snapshot of the pinned
  revision, with its own registration, the logit arguments
  (`max_logprobs=-1`, `logprobs_mode="raw_logits"`) and one decode batch
  bucket for each case.
- **Chat template.** The tests send raw prompts. A chat request through the
  checkpoint's chat template is untested.
- **Other checkpoints** of the `Mistral3ForConditionalGeneration`
  architecture are untested.
- **LoRA, speculative decoding, dataset evaluation and performance
  figures** are not supported or untested.
