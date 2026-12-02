# Contrib Model: Gemma3 text (rnj-1-instruct)

[rnj-1-instruct](https://huggingface.co/EssentialAI/rnj-1-instruct) is an
8B-parameter dense decoder with the Gemma 3 text architecture
(`Gemma3ForCausalLM`, `model_type` `gemma3_text`): 32 layers with full
attention in every layer, hidden size 4096, grouped-query attention with
32 query heads and 8 KV heads of size 128, a per-head QK-norm, a GELU-tanh
MLP of size 16384, YaRN RoPE, a final logit soft cap of 30 and a 128256-token
vocabulary with tied embeddings. The checkpoint stores FP32 weights.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. See [src/README.md](src/README.md)
for the architecture, the differences from the plugin's Qwen3 model and the
per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below states
> what the tests cover, and the validation report records their results.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/gemma3
```

The install makes `src/` importable as the `gemma3_neuron` package and adds a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`Gemma3ForCausalLM` in every vLLM process (the API server, the engine core and
each tensor-parallel worker), so `vllm serve` and `LLM(...)` find it with no
other setup. vLLM ships its own `Gemma3ForCausalLM`; this registration
replaces it with the Neuron implementation while the package is installed.
Unlike vLLM's own class, this implementation serves only the BF16 dtype and
only checkpoints with full attention in every layer; the factory rejects
other configurations when it builds the model (see
[Example Checkpoints](#example-checkpoints)).
`pip uninstall vllm-neuron-contrib-gemma3` removes the registration.

Three settings are specific to this model:

- **Serve in BF16.** Pass `--dtype bfloat16`. The checkpoint stores FP32
  weights; the implementation supports only the BF16 served dtype and casts
  each weight when it loads it.
- **Use a TP degree that divides the 32 query heads and the 128256-token
  vocabulary.** The device test uses TP 8 (4 query heads and one KV head on
  each rank).
- **Prefill every prompt in one step, as the tested setup does.** The
  commands below set `--max-num-batched-tokens` equal to `--max-model-len`.
  A smaller token budget splits a long prompt into several prefill steps,
  which needs the plugin's segmented prefill (a budget of 512, 1024, 2048,
  4096 or 8192, or `kv_segment_size_buckets`); that path is not run on
  device, and the factory rejects the other chunked configurations (see
  [src/README.md](src/README.md#prefill-attention)).

### Serve with the OpenAI-compatible server

```bash
vllm serve EssentialAI/rnj-1-instruct \
    --revision 5ef96d7a82b2bff8009192979432c9bc64e870cd \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --block-size 32 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

`--host 127.0.0.1` keeps the server local to the host; it listens on port
8000. This is the configuration of the batch-4 case of the integration test:
a 2048-token model length, one prefill step of up to 2048 tokens per prompt,
and up to 4 sequences in a decode step.

- **LNC.** `"logical_nc_config": 1` selects LNC 1, the default of vLLM Neuron
  0.32.0.1.3.0. It is set explicitly so that a `NEURON_LOGICAL_NC_CONFIG`
  from the environment does not change it (on Kubernetes the Neuron device
  plugin sets 2). At LNC 1, TP 8 uses 8 of the 128 logical NeuronCores of a
  `trn2.48xlarge` (8 physical cores), with 12 GiB of HBM per rank; in the
  device run each worker logged 2.06 GiB of model weights.
- **Prefill.** `--max-num-batched-tokens 2048` equals the model length, so
  every prompt prefills in one step, without segmented prefill.
- **Buckets.** The two bucket lists compile one prefill graph and one decode
  graph instead of a ladder of each.
- **Context.** The logit test validates two short prompts (7 and 12 tokens)
  and 16 generated tokens each at this 2048-token model length. A serve smoke
  with a 1,454-token prompt and 512 generated tokens ran on this command, as
  a generation check without a reference comparison. Logit accuracy for
  longer prompts, and model lengths above 2048 up to the checkpoint's 32768
  positions, are untested.
- **Sampling.** `all_greedy` makes every request greedy; remove it (and
  `--no-async-scheduling`) to serve sampled requests, a path that was not run
  for this model. The checkpoint's `generation_config.json` sets
  `temperature` 0.2, and vLLM uses it as the default temperature of requests
  that do not set one; pass `--generation-config vllm` to keep vLLM's own
  defaults.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "EssentialAI/rnj-1-instruct",
        "prompt": "The color of the sky is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With `pip install -e contrib/models/gemma3` the architecture is registered
# in every vLLM process; no registration call is needed here.
llm = LLM(
    model="EssentialAI/rnj-1-instruct",
    revision="5ef96d7a82b2bff8009192979432c9bc64e870cd",
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    block_size=32,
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
outputs = llm.generate(["The color of the sky is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, register the factory from your script before you build
`LLM(...)` (option 1 in [contrib/README.md](../../README.md)), with `src/`
copied into your application:
`ModelRegistry.register_model("Gemma3ForCausalLM", Gemma3ForCausalLM)`. The
engine core and the TP workers inherit that registration only under the
default `fork` start method, so leave `VLLM_WORKER_MULTIPROC_METHOD` unset.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True`; `test/unit/test_gemma3_tiny_e2e.py` shows a complete
CPU-mode configuration.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 8, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

| Feature | Status |
|---|---|
| FP32 checkpoint, BF16 serving | Supported (other served dtypes are rejected by the factory) |
| Tensor parallelism | TP 8 at LNC 1 (integration test). The decode branch of TP 8 and TP 16 (one KV head per rank) is CPU-tested with a tiny model at TP 2, and the decode branch of TP 1, 2 and 4 (more than one KV head per rank) at TP 1. No test in this folder runs a TP other than 8 on device |
| Context length | 2048-token model length. The integration test validates the logits of the first 16 generated tokens of two short prompts (7 and 12 tokens). The long-prompt serve smoke runs a 1,454-token prompt and 512 generated tokens (1,966 of the 2,048 positions) and checks only the lengths and the finish reason. Logit accuracy for longer prompts, and model lengths above 2048 (the checkpoint has 32768 positions, and its YaRN RoPE an `original_max_position_embeddings` of 8192), are untested |
| Batch size | 1 and 4 (integration test); 3 prompts in one request (serve smoke, `--max-num-seqs 4`) |
| Prefill | Full prefill, one step per prompt (integration test, and the 1,454-token prompt of the serve smoke). Segmented prefill (a token budget below the model length) is CPU-tested only. Chunked prefill without segmented prefill is rejected by the factory |
| Prefix caching | Not validated (every test disables prefix caching) |
| Sliding-window Gemma 3 checkpoints | Not supported (the factory rejects `sliding_attention` layers) |
| Speculative decoding, quantized checkpoints, FP8 KV cache, data parallelism | Not tested |

## Example Checkpoints

- <https://huggingface.co/EssentialAI/rnj-1-instruct> (Apache 2.0) — the
  tests pin revision `5ef96d7a82b2bff8009192979432c9bc64e870cd`.

Other `Gemma3ForCausalLM` text checkpoints are untested. The factory rejects,
when it builds the model:

- a served dtype other than BF16;
- any `sliding_attention` layer. The Google Gemma 3 text checkpoints, for
  example `google/gemma-3-1b-it`, interleave sliding-window layers with
  full-attention layers, so the factory rejects them. rnj-1 has
  `sliding_window_pattern` 1, so all of its layers use full attention, and
  the `sliding_window` of 32768 in its `config.json` applies to no layer;
- an attention logit soft cap (`attn_logit_softcapping`);
- an activation other than `gelu_pytorch_tanh`;
- attention bias;
- `--max-num-batched-tokens` below `--max-model-len` without segmented
  prefill.

## Testing

The integration test serves the model through vLLM at TP 8 and LNC 1 on one
`trn2.48xlarge` and validates its logits against a HuggingFace reference:
batch 1 and batch 4, a 2048-token model length, the two short prompts
defined in the test file, 16 generated tokens per prompt and the template's
tolerance map. The test asserts only `result.passed`, which is true when
every prompt passes the two-way check against the CPU BF16 reference, or the
aggregate σ-ratio is at most 1.0, or the aggregate Bhattacharyya check
passes. The test needs 8 logical NeuronCores, and the HF reference runs the
8B model on the host CPU in FP32 and BF16:

```bash
GEMMA3_CHECKPOINT_PATH=/path/to/rnj-1-instruct \
VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/gemma3/test/integration/test_model.py -v -s --timeout=7200
```

Without `GEMMA3_CHECKPOINT_PATH` the test downloads the pinned revision.

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, and the test fails early when `VLLM_WORKER_MULTIPROC_METHOD`
selects another start method.

Every contrib folder has a `test/integration/test_model.py`, so run the tests
of one model folder per pytest invocation, or pass `--import-mode=importlib`.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_gemma3_src`, so no test needs the repository root on `sys.path`.
`test/conftest.py` puts the `test/` directory on `sys.path`, and shuts down
the plugin's `MPExecutor` worker pool at the end of the session; without that
pytest prints its summary and then does not exit.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint download are needed. The tests read the
pinned `config.json` from `test/gemma3_test_utils.py` and build a tiny
random-weight checkpoint with the rnj-1 layout in a temporary directory:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/gemma3/test/unit/ -v -s --timeout=1800
```

| File | Covers |
|---|---|
| `test_gemma3_config.py` | Plugin entry point and vLLM model protocol, config parse (transformers 5 `rope_parameters`, raw `config.json`, plain dict), factory guards (including chunked prefill without segmented prefill), YaRN RoPE against HF (also when built on the meta device), weight-map coverage against the HF model and a saved checkpoint, TP 4 / TP 8 / TP 16 head split, weight-loader shards and the tied LM head |
| `test_gemma3_components.py` | Gemma RMSNorm (`1 + w`) and the kernel gamma, the scaled embedding, the GELU-tanh MLP through `NF.mlp` three-way against HF (one rank and the sum of 8 TP shards), final soft cap, decoder-layer order, and the segmented-prefill attention branch against the full-prefill branch (a 700-token prompt in two 512-token steps, the second with 512 prior tokens and `-1` padding slots, with the torch reference of the attention kernels), including a check that the padding slots leave the cache blocks of the sequence unchanged |
| `test_gemma3_tiny_e2e.py` | The full vLLM pipeline at TP 2 (one KV head per rank, the decode branch of TP 8) and TP 1 (two KV heads on the rank, the decode branch of TP 1, 2 and 4): registration, FP32-to-BF16 load, prefill, 8 decode steps across a KV block boundary, on-device greedy sampling, full-vocabulary raw logits against HF teacher forcing |

The tiny end-to-end test starts vLLM worker processes, whose message queues
reserve a few hundred MiB of `/dev/shm`. It skips itself when less than
512 MiB is free; run it on a host or in a container with a larger `/dev/shm`
(for example `docker run --shm-size=1g`).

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

Checkpoint: [EssentialAI/rnj-1-instruct](https://huggingface.co/EssentialAI/rnj-1-instruct)
at revision `5ef96d7a82b2bff8009192979432c9bc64e870cd`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`GEMMA3_CHECKPOINT_PATH`; the server loaded the same revision by its Hub id
with `--revision`.

The environment of the run had `NEURON_LOGICAL_NC_CONFIG=2`. The test and the
server both logged `NEURON_LOGICAL_NC_CONFIG is 2, but
additional_config.logical_nc_config is 1. The LNC degree is 1.` and ran at LNC
1, from the `logical_nc_config` key. Each worker logs 12.00 GiB of HBM per
logical NeuronCore and 2.06 GiB of model weights. TP 8 uses 8 of the 128
logical NeuronCores of the instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (the default `neuron_native` route) | 26 passed, 0 failed, 0 skipped (18.63 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, full prefill in one step, 2 prompts of 7 and 12 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (177.223 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Aggregate σ-ratio 1.0645 > 1.0 and `agg_bc` FAIL |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (238.664 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Aggregate σ-ratio 1.0645 > 1.0 and `agg_bc` FAIL |
| `vllm serve` smoke | The serve command under Usage, with `VLLM_NEURON_BACKEND=neuron_native`, after `pip install --no-deps -e contrib/models/gemma3` (the plugin entry point registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,454-token prompt (a synthetic ledger of 54 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,454 prompt tokens, 512 completion tokens (1,966 of the 2,048 positions), `finish_reason` `length`, 9.7 s |

The integration test took 416.78 s for both cases, including the HuggingFace
reference (computed once, in 31.60 s, then read from the cache) and the graph
compilation of each case. The server log names `gemma3_neuron.model` as the
model module, the package that the `pip install` adds.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`' The ledger contains 54 records of trade activities at vario'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0076 at token 7 | 0.0105 at token 11 | 0.0124 at token 1 | 0.0168 at token 2 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0190 at token 15 | 0.0190 at token 15 | 0.0190 at token 15 | 0.0192 at token 13 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0076 at token 7 | 0.0105 at token 11 | 0.0124 at token 1 | 0.0168 at token 2 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0190 at token 15 | 0.0190 at token 15 | 0.0190 at token 15 | 0.0192 at token 13 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed: 16 per prompt in
`[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in `[4-2048]`. In
`[4-2048]` the per-row maxima are the same in all 4 rows, and every value
that the log prints for `[4-2048]` equals the one for `[1-2048]`. Before it
compares, the validator removes a constant shift from the logits; the largest
shift was 0.126438 (prompt 1) and 0.185561 (prompt 2) in both cases. The
FP32 reference continues the prompts with
`' determined by the scattering of light by the atmosphere. The blue color of the sky'`
and `' the printing press was invented in the mid-15th century by johannes'`.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio is 1.0645 (> 1.0) in both
cases, and `agg_bc` is FAIL in both: the cross-prompt Bhattacharyya
coefficient is below 0.99 at generated tokens 11 (0.9843) and 15 (0.9394). So
both cases passed on the per-prompt check alone. The test asserts only
`result.passed`; the per-prompt FP32 checks `pp_max_linf_1.5x` and
`pp_max_l2_1.5x`, which the log prints for information, are 2/2 in both
cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0155 | 0.0163 | 1.05x | 0.0352 | 0.0375 | 1.07x |
| `[1-2048]` | 2/2 | 0.0163 | 0.0179 | 1.10x | 0.0313 | 0.0319 | 1.02x |
| `[4-2048]` | 1/2 | 0.0155 | 0.0163 | 1.05x | 0.0352 | 0.0375 | 1.07x |
| `[4-2048]` | 2/2 | 0.0163 | 0.0179 | 1.10x | 0.0313 | 0.0319 | 1.02x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.10x.

Token by token, the largest L-inf ratio is 1.40x (prompt 1, token 1) and the
largest L2 ratio is 1.68x (prompt 2, token 15), in both cases. The per-token
checks that the log prints for information are `pp_tok_linf_1.5x` 2/2,
`pp_tok_l2_1.5x` 1/2, and `pp_tok_linf_2.0x` and `pp_tok_l2_2.0x` 2/2, in
both cases. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of France is Paris. The capital of Franc'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' #  (1) n = 10;\n    if n <= 0:\n        return 0\n    elif n ='` |

The first output repeats `The capital of France is Paris.` until it reaches
the 32-token limit.

### Exceptions

Not tested or not supported:

- TP sizes other than 8 on Neuron (TP 1 and TP 2 run only in the CPU unit
  tests, with a tiny model; TP 4 and TP 16 are checked only as head splits
  there), LNC 2, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- Logit accuracy beyond the first 16 generated tokens of the two short
  prompts (sequences of at most 28 tokens), model lengths other than 2048,
  and batch sizes other than 1 and 4 in the logit test. The 512-token
  completion of the long-prompt smoke is not checked against a reference. The
  checkpoint allows 32768 positions; the CPU RoPE test checks the YaRN table
  to position 32767, but no Neuron run goes past 1,966 positions, so none
  reaches the 8192 of the YaRN `original_max_position_embeddings`.
- Segmented prefill on Neuron (CPU-tested only). The factory refuses chunked
  prefill without segmented prefill.
- Quantized checkpoints, the FP8 KV cache, prefix caching, LoRA, speculative
  decoding, and pipeline or data parallelism.
- Non-greedy on-device sampling and asynchronous scheduling. The checkpoint's
  `generation_config.json` sets `temperature` 0.2, and the server logged that
  it overrides vLLM's default sampling parameters; every smoke request set
  `temperature` 0.
- The offline `LLM(...)` example under Usage was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, but from a local copy of the pinned revision,
  with its own registration, the logit arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`) and one decode batch bucket per case.
- Dataset evaluation (for example GSM8K or MMLU).
- Other checkpoints of the architecture, including the Google Gemma 3 text
  checkpoints, whose sliding-window layers the factory refuses.
