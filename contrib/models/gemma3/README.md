# Gemma3 (Text)

Serve a Gemma 3 text model
([`EssentialAI/rnj-1-instruct`](https://huggingface.co/EssentialAI/rnj-1-instruct),
`Gemma3ForCausalLM`, `model_type` `gemma3_text`) with vLLM on AWS Trainium2
through the `vllm-neuron` plugin, in BF16 with tensor parallelism. rnj-1 is an
8B-parameter dense decoder with full attention in every layer, 32 query heads
and 8 KV heads, YaRN RoPE, a final logit soft cap and tied embeddings; the
checkpoint stores FP32 weights. The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the differences
from the plugin's Qwen3 model and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/gemma3
```

The install makes `src/` importable as the `gemma3_neuron` package and adds a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`Gemma3ForCausalLM` in every vLLM process, so `vllm serve` and `LLM(...)` find
it with no other setup. vLLM ships its own `Gemma3ForCausalLM`; while the
package is installed, the Neuron implementation replaces it.
`pip uninstall vllm-neuron-contrib-gemma3` removes the registration.

Three settings are specific to this model:

- **`--dtype bfloat16`.** The implementation serves only BF16 and casts each
  FP32 checkpoint weight when it loads it.
- **A TP degree that divides the 32 query heads and the 128256-token
  vocabulary.** The tested degree is TP 8 (4 query heads and one KV head on
  each rank).
- **`--max-num-batched-tokens` equal to `--max-model-len`**, so that every
  prompt prefills in one step. A smaller budget needs the plugin's segmented
  prefill, which is not run on device; the factory rejects chunked prefill
  without it (see [src/README.md](src/README.md#prefill-attention)).

### Serve with the OpenAI-compatible server

This is the command of the tested serve run. `--host 127.0.0.1` keeps the
server local to the host; it listens on port 8000.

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

- `"logical_nc_config": 1` selects LNC 1, the default of vLLM Neuron
  0.32.0.1.3.0, so that a `NEURON_LOGICAL_NC_CONFIG` from the environment
  does not change it (on Kubernetes the Neuron device plugin sets 2).
- The two bucket lists compile one prefill graph and one decode graph instead
  of a ladder of each.
- `all_greedy` makes every request greedy. Remove it (and
  `--no-async-scheduling`) to serve sampled requests, which was not tested.
  The checkpoint's `generation_config.json` sets `temperature` 0.2, which vLLM
  uses for requests that do not set one; pass `--generation-config vllm` to
  keep vLLM's own defaults.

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

With the folder installed, `LLM(...)` finds the architecture without a
`register_model` call:

```python
from vllm import LLM, SamplingParams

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

Without the install, copy `src/` into your application and call
`ModelRegistry.register_model("Gemma3ForCausalLM", Gemma3ForCausalLM)` before
you build `LLM(...)` (option 1 in [contrib/README.md](../../README.md)). The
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

The tested configuration is TP 8 at LNC 1 on one `trn2.48xlarge`, a
2048-token model length with a matching 2048-token batched-token limit,
`--max-num-seqs` 1 or 4 with one bucket per graph, block size 32, prefix
caching off and async scheduling off. [Exceptions](#exceptions) lists what
is untested or unsupported.

## Example Checkpoints

- <https://huggingface.co/EssentialAI/rnj-1-instruct> (Apache 2.0) — the only
  checkpoint with recorded runs. The tests pin revision
  `5ef96d7a82b2bff8009192979432c9bc64e870cd`.

Other `Gemma3ForCausalLM` text checkpoints are untested. The factory rejects a
served dtype other than BF16, any `sliding_attention` layer, an attention
logit soft cap (`attn_logit_softcapping`), an activation other than
`gelu_pytorch_tanh`, attention bias, and `--max-num-batched-tokens` below
`--max-model-len` without segmented prefill. So it rejects the Google Gemma 3
text checkpoints (for example `google/gemma-3-1b-it`), which interleave
sliding-window layers. rnj-1 has `sliding_window_pattern` 1, so the
`sliding_window` of 32768 in its `config.json` applies to no layer.

## Testing

The integration test serves the model through vLLM at TP 8 and LNC 1 and
validates its logits against a HuggingFace reference: batch 1 and batch 4, a
2048-token model length, two short prompts with 16 generated tokens each, and
the template's tolerance map. It needs 8 logical NeuronCores, and the HF
reference runs the 8B model on the host CPU in FP32 and BF16:

```bash
GEMMA3_CHECKPOINT_PATH=/path/to/rnj-1-instruct \
VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/gemma3/test/integration/test_model.py -v -s --timeout=7200
```

Without `GEMMA3_CHECKPOINT_PATH` the test downloads the pinned revision. The
test asserts `result.passed`, which is true when every prompt passes the
two-way check against the CPU BF16 reference, or the aggregate σ-ratio is at
most 1.0, or the aggregate Bhattacharyya check passes.

The integration test does not need the `pip install`: it registers the factory
itself before it builds the engine, and vLLM's engine-core and worker
processes inherit that registration through the default `fork` start method.
The test fails early when `VLLM_WORKER_MULTIPROC_METHOD` selects another start
method. Every contrib folder has a `test/integration/test_model.py`, so run
one model folder per pytest invocation, or pass `--import-mode=importlib`.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_gemma3_src`. `test/conftest.py` puts `test/` on `sys.path` and shuts
down the plugin's `MPExecutor` worker pool at the end of the session; without
that pytest prints its summary and then does not exit.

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
| `test_gemma3_config.py` | Plugin entry point and vLLM model protocol, config parse, factory guards, YaRN RoPE against HF (also on the meta device), weight-map coverage, TP 4 / TP 8 / TP 16 head split, weight-loader shards and the tied LM head |
| `test_gemma3_components.py` | Gemma RMSNorm (`1 + w`), the scaled embedding, the GELU-tanh MLP three-way against HF (one rank and the sum of 8 TP shards), final soft cap, decoder-layer order, and segmented prefill (a 700-token prompt in two 512-token steps, with `-1` padding slots) against full prefill |
| `test_gemma3_tiny_e2e.py` | The full vLLM pipeline at TP 2 (one KV head per rank) and TP 1 (two KV heads on the rank): FP32-to-BF16 load, prefill, 8 decode steps across a KV block boundary, on-device greedy sampling, full-vocabulary raw logits against HF teacher forcing |

The tiny end-to-end test starts vLLM worker processes that reserve a few
hundred MiB of `/dev/shm`. It skips itself when less than 512 MiB is free;
in Docker, raise the limit (for example `docker run --shm-size=1g`).

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `EssentialAI/rnj-1-instruct` at the pinned revision
`5ef96d7a82b2bff8009192979432c9bc64e870cd` (a local snapshot through
`GEMMA3_CHECKPOINT_PATH` for the integration test, the Hub id with
`--revision` for the server). The environment set
`NEURON_LOGICAL_NC_CONFIG=2`; the test and the server both logged that
`additional_config.logical_nc_config` is 1 and ran at LNC 1. Each worker
logged 12.00 GiB of HBM per logical NeuronCore and 2.06 GiB of model weights.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` | 26 passed, 0 skipped (18.63 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, batch 1, max model length 2,048, 2 prompts of 7 and 12 tokens × 16 greedy tokens | PASSED (177.223 s) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (238.664 s) |
| `vllm serve` smoke | The serve command under Usage, with `VLLM_NEURON_BACKEND=neuron_native`, after `pip install --no-deps -e contrib/models/gemma3` (the server log names `gemma3_neuron.model` as the model module) | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, a 1,454-token prompt (a synthetic ledger of 54 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 512 completion tokens (1,966 of the 2,048 positions), `finish_reason` `length`, 9.7 s |

#### Logit validation

Neuron against the CPU BF16 reference; token = generated token (0 is the
first).

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0076 at token 7 | 0.0105 at token 11 | 0.0124 at token 1 | 0.0168 at token 2 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0190 at token 15 | 0.0190 at token 15 | 0.0190 at token 15 | 0.0192 at token 13 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0076 at token 7 | 0.0105 at token 11 | 0.0124 at token 1 | 0.0168 at token 2 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0190 at token 15 | 0.0190 at token 15 | 0.0190 at token 15 | 0.0192 at token 13 | 0.0000 (none) |

Every generated token of every batch row passed, and the per-row maxima of
`[4-2048]` are the same in all 4 rows. Both cases pass on the per-prompt
two-way check (2/2 prompts); the aggregate checks do not pass (σ-ratio
1.0645 > 1.0, and `agg_bc` FAIL: the cross-prompt Bhattacharyya coefficient
is below 0.99 at generated tokens 11 (0.9843) and 15 (0.9394)).

Error against the FP32 reference, max over the 16 generated tokens of batch
row 0 (the same in both cases):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]`, `[4-2048]` | 1/2 | 0.0155 | 0.0163 | 1.05x | 0.0352 | 0.0375 | 1.07x |
| `[1-2048]`, `[4-2048]` | 2/2 | 0.0163 | 0.0179 | 1.10x | 0.0313 | 0.0319 | 1.02x |

The informational per-prompt checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`
(Neuron maximum below 1.5 × the CPU BF16 maximum, over every batch row and
generated token) are 2/2 in both cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
one request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output. First 60 characters of each output, as a Python string literal:

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of France is Paris. The capital of Franc'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' #  (1) n = 10;\n    if n <= 0:\n        return 0\n    elif n ='` |

The long-prompt smoke checks the lengths and the finish reason only; its
completion starts `' The ledger contains 54 records of trade activities at vario'`.

### Exceptions

- **Untested on Neuron:** TP sizes other than 8 (TP 1 and TP 2 run only in
  the CPU unit tests, with a tiny model; TP 4 and TP 16 only as head splits),
  LNC 2, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- **Context.** Logits are validated only for the first 16 generated tokens
  of the two short prompts (sequences of at most 28 tokens), at a 2048-token
  model length and batch sizes 1 and 4; the 512-token completion of the
  long-prompt smoke is not checked against a reference. Model lengths above
  2048 (the checkpoint has 32768 positions) are untested. The CPU RoPE test
  checks the YaRN table to position 32767, but no Neuron run goes past 1,966
  positions, so none reaches the 8192 of the YaRN
  `original_max_position_embeddings`.
- **Segmented prefill** (a token budget below the model length) is CPU-tested
  only. The factory refuses chunked prefill without segmented prefill.
- **Not tested:** quantized checkpoints, the FP8 KV cache, prefix caching,
  LoRA, speculative decoding, pipeline or data parallelism, non-greedy
  on-device sampling (every smoke request set `temperature` 0), asynchronous
  scheduling, and dataset evaluation (for example GSM8K or MMLU).
- **The offline `LLM(...)` example was not run as written.** The integration
  test builds `LLM(...)` with the same parallelism, length, prefill and LNC
  arguments, plus its own registration, the logit arguments and one decode
  batch bucket per case.
- **Sliding-window checkpoints are not supported:** the factory rejects
  `sliding_attention` layers (see [Example Checkpoints](#example-checkpoints)).
