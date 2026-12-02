# Qwen2.5-Omni (thinker text decoder, Qwen2.5-Omni-7B)

This folder serves the text path of Qwen2.5-Omni with vLLM on AWS Trainium
through the `vllm-neuron` plugin: the thinker text decoder and the thinker
`lm_head` of `Qwen/Qwen2.5-Omni-7B`, in BF16. The decoder is a dense Qwen2
decoder with 28 layers, GQA attention (28 Q heads, 4 KV heads, head_dim 128)
with a bias on Q, K and V, a SiLU gated MLP and M-RoPE, which is equal to 1D
RoPE for text input. The vision encoder, the audio encoder, the talker and the
token2wav stages are not implemented: the model takes text in and gives text
out. `src/README.md` describes the architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/qwen2_5_omni
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Qwen2_5OmniModel`, the architecture in the checkpoint's
`config.json`, in every vLLM process: the front end, the engine core and each
Neuron worker. `vllm serve` and `LLM(...)` then find the architecture with no
other setup.

vLLM has its own class for `Qwen2_5OmniModel` (its Qwen2.5-Omni thinker, which
takes image, video and audio input). This registration replaces it while the
package is installed. The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal config for the model and
  serves the checkpoint as a text model.
- The positions are 1D text positions. For text input, the three M-RoPE
  sections get the same position, so the result is the same as M-RoPE.
- The install registers `Qwen2_5OmniModel` only.
  `Qwen2_5OmniForConditionalGeneration`, the other architecture string that
  vLLM maps to its thinker, keeps vLLM's class.

The configuration of the tests and of the commands below is tensor
parallelism 4 at LNC 1 on one `trn2.48xlarge`: 4 logical NeuronCores (4
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 28 Q heads and 4 KV heads give each rank 7 Q heads and 1 KV head. In
the device run, each worker logged 3.55 GiB of BF16 thinker weights of the
12.00 GiB of HBM of its logical NeuronCore.
The model length is 2048 tokens, and a prompt prefills in one step
(`--max-num-batched-tokens` equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve Qwen/Qwen2.5-Omni-7B \
    --host 127.0.0.1 --port 8000 \
    --revision ae9e1690543ffd5c0221dc27f79834d0294cba00 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on
  (`kv_segment_size_buckets`), because a later chunk would not see the
  earlier ones. Segmented prefill is untested on a device.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the Hub's default
  branch (it downloads them without a revision). To serve the weights of the
  pinned revision, download that revision and pass its local directory as the
  model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen2.5-Omni-7B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen2.5-Omni-7B",
    revision="ae9e1690543ffd5c0221dc27f79834d0294cba00",
    tensor_parallel_size=4,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Working (TP 4, LNC 1)                 | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/Qwen/Qwen2.5-Omni-7B/tree/ae9e1690543ffd5c0221dc27f79834d0294cba00>
  — the checkpoint that the tests use, at revision
  `ae9e1690543ffd5c0221dc27f79834d0294cba00`, which the tests pin. The
  checkpoint's `LICENSE` file is the Apache License 2.0 (the model card's
  license field says `other` and names `apache-2.0`).

Other Qwen2.5-Omni checkpoints are untested. The config and the factory reject
tied embeddings (the model loads the separate `thinker.lm_head.weight`), a
sliding window, an activation other than SiLU, a RoPE type other than
`default`, a quantization other than BF16, an `encoder_neuron_config`, a TP
degree that does not divide the heads, the intermediate size or the
vocabulary, and a chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `QWEN2_5_OMNI_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 4
and LNC 1 and validates its logits against the HF reference of the thinker
text model, with two short prompts (6 and 11 tokens) and 16 generated
tokens each at a 2048-token model length, batch 1 and batch 4. It asserts
`result.passed` of `multi_prompt_logit_validation`. It needs 4 NeuronCores of
one `trn2.48xlarge`. The test registers the architecture in its own process
and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/qwen2_5_omni/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not a
  pooling or multimodal model).
- `test_config.py`: the config of the pinned checkpoint from each config form,
  the rejected configurations, the TP head layout and the MLP chunks, and the
  pinned revision in the tests and this README.
- `test_weight_mapping.py`: the weight mappings against the checkpoint index
  of the pinned revision.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the head geometry of
  the 7B model on 4 CPU ranks (TP 4). It checks that the shards of the
  production `load_weights` put back together give the checkpoint, and that the
  logits match the HF thinker text model (FP32 and BF16, three-way) for a
  padded prefill, a two-chunk segmented prefill and batch-2 decode steps.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen2_5_omni/test/unit -v --timeout=1800
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 4 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [Qwen/Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B)
at revision `ae9e1690543ffd5c0221dc27f79834d0294cba00`, the revision that the
tests pin. The tests read a local snapshot of that revision through
`QWEN2_5_OMNI_CHECKPOINT_DIR`. The server got the Hub id with `--revision`,
and its weight loader read the safetensors files of the Hub's default branch,
which is at the same revision.

The integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1` and
the three timeouts under Usage in their environment, and with
`"logical_nc_config": 1` in their configuration. The integration test ran
with `-v -s --timeout=14400`. The workers logged LNC 1, 12.00 GiB of HBM per
logical NeuronCore and 3.55 GiB of model weights per rank. TP 4 uses 4 of the
128 logical NeuronCores of the instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU, the command under Testing | 15 passed, 0 failed, 0 skipped (19.31 s) |
| `test_model_accuracy[1-2048]` | TP 4, LNC 1, BF16, batch 1, model length 2,048, one-step prefill, 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (185.708 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Aggregate σ-ratio 1.7372 > 1.0 and `agg_bc` FAIL. `pp_max_linf_1.5x` 0/2 and `pp_max_l2_1.5x` 1/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (247.464 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Aggregate σ-ratio 1.7372 > 1.0 and `agg_bc` FAIL. `pp_max_linf_1.5x` 0/2 and `pp_max_l2_1.5x` 1/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/qwen2_5_omni` (the plugin entry point registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,447-token prompt (a synthetic ledger of 46 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length`, 8.2 s |

The integration test took 434.05 s for both cases, including the HuggingFace
reference (computed once, in 13.21 s, then read from the cache) and the graph
compilation of each case.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its greedy completion are
`' The ledger above contains a detailed record of trade activi'`. The
completion goes on as a depot-by-depot list of ledger entries; the smoke does
not check its content against the ledger.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0216 at token 2 (`' the'`) | 0.0370 at token 15 (`' violet'`) | 0.0565 at token 2 (`' the'`) | 0.0794 at token 8 (`' of'`) | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0178 at token 14 (`' century'`) | 0.0178 at token 14 (`' century'`) | 0.0178 at token 14 (`' century'`) | 0.0376 at token 4 (`' invented'`) | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0216 at token 2 (`' the'`) | 0.0370 at token 15 (`' violet'`) | 0.0565 at token 2 (`' the'`) | 0.0794 at token 8 (`' of'`) | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0178 at token 14 (`' century'`) | 0.0178 at token 14 (`' century'`) | 0.0178 at token 14 (`' century'`) | 0.0376 at token 4 (`' invented'`) | 0.0000 (none) |

Neuron against the CPU BF16 reference. Token N is the N-th generated token (0
is the first), shown with the token of the FP32 greedy sequence at that step.
The FP32 greedy continuations are
`' blue because the atmosphere scatters shorter wavelengths of light, such as blue and violet'`
and `' The printing press was invented by Johannes Gutenberg in the 15th century.'`.
Every generated token of every prompt passed: 16 per prompt in `[1-2048]`
and 64 per prompt (16 in each of 4 batch rows) in `[4-2048]`. In `[4-2048]`
the per-row maxima are the same in all 4 rows. Before it compares, the
validator removes a constant shift from the logits; the largest shift was
0.599816 and 0.260594 (prompts 1 and 2) in `[1-2048]`, and 0.599815 and
0.260594 in `[4-2048]`.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate criteria do not hold: the σ-ratio is
1.7372 (> 1.0) and `agg_bc` is FAIL in both cases. The test asserts
`result.passed` only. It does not assert `PER_PROMPT_CHECKS`, because both
prompts pass the two-way check.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only; its L-inf and L2 values in `[4-2048]` are the same as in
`[1-2048]`:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0192 | 0.0917 | 4.78x | 0.0323 | 0.0928 | 2.87x |
| `[1-2048]` | 2/2 | 0.0138 | 0.0337 | 2.44x | 0.0480 | 0.0464 | 0.97x |
| `[4-2048]` | 1/2 | 0.0192 | 0.0917 | 4.78x | 0.0323 | 0.0928 | 2.87x |
| `[4-2048]` | 2/2 | 0.0138 | 0.0337 | 2.44x | 0.0480 | 0.0464 | 0.97x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. In both
cases `pp_max_linf_1.5x` is 0/2 and `pp_max_l2_1.5x` is 1/2 (prompt 2 holds).

Token by token, the Neuron L-inf error is 1.5 × the CPU BF16 error or more at
4 of the 16 generated tokens of prompt 1 and 3 of prompt 2, and below 1.5 × at
the others. The largest ratios are at prompt 1, token 2 (`' the'`: 0.0832
against 0.0093, 8.97x) and token 8 (`' of'`: 0.0789 against 0.0083, 9.56x),
where the Bhattacharyya coefficient of the two error distributions is 0.4946
and 0.5206. In prompt 2 the largest L-inf ratio is 4.75x (token 14,
`' century'`). The per-token checks that the log prints for information,
`pp_tok_linf_*` and `pp_tok_l2_*` at 1.5x and 2.0x, are 0/2 in both cases.
The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. Is this statement true or false?\nA. True\nB. The capi'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 1: \n        return n \n    else: \n        retur'` |

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `Qwen2_5OmniModel` (the `architectures` field of the checkpoint) |
| Implementation | Thinker text decoder and thinker `lm_head`, BF16 |
| Parallelism | TP 4 at LNC 1 on one `trn2.48xlarge` (7 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test prompts have 6 and 11 tokens, and the long-prompt serve smoke has 1,447 |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/qwen2_5_omni` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 4 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees (the model also accepts TP 1 and TP 2) and LNC 2 are untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers only the two short prompts (6 and 11 tokens, plus
  16 generated tokens). Longer contexts are untested by the logit test: the
  long-prompt serve smoke checks only the prompt length, the completion
  length and the finish reason of one 1,447-token prompt with 512 generated
  tokens (1,959 positions). A sequence that fills all 2,048 positions and
  model lengths above 2048 tokens are untested. The checkpoint's
  `max_position_embeddings` is 32768.
- The Neuron error against the FP32 reference is not shown to be within
  1.5 × the CPU BF16 error: `pp_max_linf_1.5x` is 0/2, `pp_max_l2_1.5x` is
  1/2 and the aggregate σ-ratio is 1.7372 in both cases (see Logit
  validation). The test passes on the per-prompt two-way check and does not
  assert these.
- The logit test runs with `async_scheduling=False`. The serve command keeps
  vLLM's default asynchronous scheduling, and the serve smokes check its
  outputs only as text.
- Image, video and audio input and speech output are not implemented.
- Only `/v1/completions` is exercised. The chat template of the checkpoint and
  `/v1/chat/completions` are untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, decode context-length buckets, LoRA,
  speculative decoding, non-greedy on-device sampling, and a dataset accuracy
  evaluation.
- The offline `LLM(...)` example in Usage was not run as written. The
  integration test builds its engine with the same TP, LNC, lengths and
  buckets, plus the logit-validation arguments and its own registration.
- Other Qwen2.5-Omni checkpoints are untested.
