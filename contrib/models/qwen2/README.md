# Qwen2 (Text)

Serve [Qwen2-7B-Instruct](https://huggingface.co/Qwen/Qwen2-7B-Instruct)
(`Qwen2ForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. It is a dense decoder-only chat model
with about 7.6B parameters: 28 layers, hidden size 3584, grouped-query
attention with 28 query and 4 KV heads of size 128 and a bias on the Q, K and
V projections, a SiLU gated MLP of size 18944, RMSNorm, default RoPE (theta
1,000,000, 32768 positions) and a 152064-entry vocabulary with an untied LM
head. `src/README.md` describes the implementation, the kernels it uses and
the status of each feature.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install vLLM Neuron 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/qwen2
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Qwen2ForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM ships its own
`Qwen2ForCausalLM`; while this folder is installed, the Neuron implementation
replaces it for every checkpoint with this architecture string, including the
Qwen2.5 checkpoints. `pip uninstall vllm-neuron-contrib-qwen2` removes it.

### Serve with the OpenAI-compatible server

```bash
vllm serve Qwen/Qwen2-7B-Instruct \
    --revision f2826a00ceef68f0f2b946d945ecc0477ce4450c \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048]}}'
```

- `--host 127.0.0.1` keeps the server local; it listens on port 8000.
- TP 4 at LNC 1 puts 7 of the 28 query heads and 1 of the 4 KV heads on each
  rank. LNC 1 is the 0.32.0.1.3.0 default; it is set explicitly because a
  Kubernetes Neuron device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-num-batched-tokens` equals the model length, so every prompt
  prefills in one step into the single 2048-token prefill bucket. Without
  segmented prefill (`kv_segment_size_buckets`) the factory refuses a smaller
  value, and the engine refuses to start with prefix caching on.
- With `all_greedy` the server samples greedily for every request.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen2-7B-Instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen2-7B-Instruct",
    revision="f2826a00ceef68f0f2b946d945ecc0477ce4450c",
    tensor_parallel_size=4,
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
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("Qwen2ForCausalLM", Qwen2ForCausalLM)` before
you construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)).
That registration reaches vLLM's engine-core and worker processes only
through the default `fork` start method; with
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 4, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only, on one
`trn2.48xlarge`. Everything outside the tested cell is untested, not known to
be broken.

## Example Checkpoints

- <https://huggingface.co/Qwen/Qwen2-7B-Instruct> at revision
  `f2826a00ceef68f0f2b946d945ecc0477ce4450c`, the revision that the tests and
  the commands above pin (BF16, four safetensors files, about 15 GB, Apache
  2.0 license).

Other `Qwen2ForCausalLM` checkpoints are untested. `Qwen/Qwen2-7B` (the base
model) has the same geometry. Some Qwen2.5 checkpoints differ in head counts,
vocabulary or tied embeddings. `Qwen/Qwen2-0.5B` and `Qwen/Qwen2-1.5B` (and
their instruct versions) tie the LM head to the embedding, which the factory
refuses. `Qwen2MoeForCausalLM` checkpoints are a different architecture.

The factory (`src/factory.py`) raises a `ValueError` for a non-BF16 checkpoint,
a `quantization_config` or a `neuron_config` quantization other than `bf16`, a
`hidden_act` other than `silu`, sliding window attention
(`use_sliding_window: true` or a `layer_types` entry other than
`full_attention`), tied word embeddings, a RoPE type other than `default` (for
example the YaRN `rope_scaling` setting for long context), a KV cache dtype
other than BF16, and `max_num_batched_tokens` below `max_model_len` without
`kv_segment_size_buckets`. The model refuses a TP size that does not divide
the 28 query heads, the 4 KV heads (or a multiple of them), the 18944 MLP
columns and the vocabulary, which leaves TP 1, 2 and 4. The implementation has
no code for LoRA or pipeline parallelism.

## Testing

The integration test serves the model through vLLM on Neuron at TP 4 and LNC
1 and validates its per-token logits against a HuggingFace reference. It uses
4 NeuronCores of one `trn2.48xlarge`. It reads the checkpoint from
`QWEN2_CHECKPOINT_PATH` (a local directory), or downloads the pinned revision
from the HuggingFace hub (about 15 GB).

```bash
QWEN2_CHECKPOINT_PATH=/path/to/Qwen2-7B-Instruct VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen2/test/integration/test_model.py \
    -v -s --timeout=7200 > /tmp/test_output.txt 2>&1
```

`test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]` run batch 1
and batch 4 (each prompt in 4 sequences) at a 2048-token model length, with
two short prompts (`"The color of the sky is"` and
`"A short summary of the history of the printing press:"`) and 16 decoded
tokens per prompt, each prompt prefilled in one step. The test compares the
raw logits with FP32 and BF16 HuggingFace references using the template's BF16
tolerance map (top-K bounds 0.03, 0.05, 0.08 and 0.09 for K=5, 50, 1000 and
all, each with an atol of 1e-5) and asserts `result.passed`: every prompt
passes the two-way check against the map and the argmax bound, or the
aggregate sigma-ratio is at most 1.0, or the aggregate Bhattacharyya check
passes. The model scores 152064 ids and the tokenizer has 151646 tokens, so
the test requests the logits of all 152064 ids (`_full_vocab_generate_fn`).

The test does not need the `pip install`: it registers the factory itself,
and the engine-core and worker processes inherit that registration through
the default `fork` start method (the test fails early under another
`VLLM_WORKER_MULTIPROC_METHOD`). Collect one contrib folder per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen2/test/unit/ -v --timeout=1800
```

- `test_loading.py`: the plugin entry point and vLLM's model protocol, the
  config parse (including a transformers 5 `rope_parameters` and `dtype`
  layout), every factory check, the TP size checks, the MLP chunk sizes, the
  checkpoint mapping coverage, the Q/K/V bias and MLP chunk loaders, and a TP
  2 and TP 4 load of a tiny random-weight checkpoint.
- `test_components.py`: RoPE against HF to position 32767; the prefill
  attention call of `src/attention.py` (the kernel gets the softmax scale and
  the unscaled Q, and on Q and K with large offsets its error against FP32 is
  at most 1.05x that of BF16 SDPA); three-way checks against HF layer 0 at
  TP 4 and TP 2 of the MLP, attention (a 1024-token prefill and 4 decode
  steps) and a 1224-token segmented prefill in chunks of 512; and the KV write
  of padding slots (-1) to the null block.
- `test_tiny_e2e.py`: the full vLLM offline pipeline at TP 2 on the tiny
  checkpoint, with the raw logits of every vocabulary id checked against HF,
  once through the NKI kernels in the simulator (`NKI_SIMULATOR=1`) and once
  through the torch fallbacks.

The component checks run the NKI kernels in the simulator: the plugin's torch
fallbacks compute single-step prefill attention, decode attention and the MLP
in BF16, as the BF16 HF reference does, so the three-way rule is not a stable
check of them. The tiny checkpoint (2 layers, hidden size 1024, 8 query and 4
KV heads of size 128, random Q/K/V biases, the real MLP size of 18944) gives
each rank the KV heads and MLP chunks of Qwen2-7B-Instruct at TP 4 and TP 2.
This folder has no `test/module/` directory.

The tests load `src/` through `test/_local_src.py` (by file location, as
`contrib_qwen2_src`), so they need neither the repository root on `sys.path`
nor the folder installed. `test/conftest.py` puts `test/` on `sys.path` for
that loader and `test/qwen2_test_utils.py`, and shuts down the plugin's
`MPExecutor` worker pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint `Qwen/Qwen2-7B-Instruct` at revision
`f2826a00ceef68f0f2b946d945ecc0477ce4450c`: a local snapshot through
`QWEN2_CHECKPOINT_PATH` for the integration test, and the Hub id with
`--revision` for the server. The integration test and the server ran with
`VLLM_NEURON_BACKEND=neuron_native`, and pytest with `--timeout=14400`. The
environment had `NEURON_LOGICAL_NC_CONFIG=2`; `"logical_nc_config": 1` set
the LNC degree to 1, and every worker logs `trn2, LNC 1`, 12.00 GiB of HBM per
logical NeuronCore and 3.55 GiB of model weights per rank. TP 4 uses 4 of the
128 logical NeuronCores of the instance. vLLM logs a KV cache of 248,032
tokens.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, default `neuron_native` backend | 57 passed, 0 failed, 0 skipped (91.64 s) |
| `test_model_accuracy[1-2048]` | TP 4, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (124.728 s), 2/2 prompts within every `TOL_MAP` bound |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (205.058 s), 2/2 prompts within every `TOL_MAP` bound |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/qwen2` | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, a 1,727-token prompt (a synthetic ledger of 55 trade records and a question), `max_tokens` 256, `temperature` 0, `ignore_eos` | passed: 1,727 prompt tokens, 256 completion tokens, `finish_reason` `length`, 3.9 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0259 at token 15 | 0.0337 at token 13 | 0.0432 at token 13 | 0.0527 at token 13 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0124 at token 1 | 0.0124 at token 1 | 0.0124 at token 1 | 0.0124 at token 1 | none (max 0.0000) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0259 at token 15 | 0.0337 at token 13 | 0.0432 at token 13 | 0.0527 at token 13 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0124 at token 1 | 0.0124 at token 1 | 0.0124 at token 1 | 0.0124 at token 1 | none in any of the 4 rows (max 0.0000) |

Neuron against the CPU BF16 reference; token is the generated token (0 is the
first), and the per-row maxima are the same in all 4 rows of `[4-2048]`. At
every generated token of both prompts, in every batch row, the Neuron greedy
token equals the CPU BF16 argmax and the FP32 greedy token.

Both cases pass on the per-prompt two-way check, not on the aggregate score:
the aggregate σ-ratio (the RMS of the Neuron error against FP32 over the RMS
of the CPU BF16 error) is 1.2024, above 1.0, in both. `agg_bc` is FAIL in
both: the cross-prompt Bhattacharyya coefficient is below 0.99 at 7 of the 16
generated tokens (tokens 7 and 10 to 15; lowest 0.9356, token 13). The test
asserts only `result.passed`.

Error against the FP32 reference (max over the 16 generated tokens of batch
row 0, with the token where it peaks; `[1-2048]` and `[4-2048]` give the same
values):

| Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|
| 1/2 | 0.0217 (token 1) | 0.0390 (token 13) | 1.80x | 0.0454 (token 1) | 0.0460 (token 1) | 1.01x |
| 2/2 | 0.0115 (token 13) | 0.0183 (token 13) | 1.59x | 0.0273 (token 12) | 0.0285 (token 12) | 1.04x |

The informational per-prompt checks are `pp_max_l2_1.5x` 2/2,
`pp_max_linf_1.5x` 0/2 and `pp_max_linf_2.0x` 2/2 in both cases. Token by
token, the largest Neuron / CPU BF16 ratios are 3.75x in L-inf (prompt 1,
token 7: 0.0193 against 0.0052) and 2.09x in L2 (prompt 2, token 5: 0.0167
against 0.0079).

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The smoke
checks that each output is non-empty; it does not compare the text with a
reference.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. It is also the largest city in France. Paris is a ma'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 1: \n        return n \n    else: \n        retur'` |

One more request with all 3 prompts at `max_tokens` 16 returned a prefix of
the outputs above for prompts 2 and 3. For prompt 1 it returned
`' Paris. It is the most populous city in the European Union and the second most'`,
which differs from the output above after `' Paris. It is'`.

The long-prompt completion starts
`' Based on the ledger provided, here is a detailed report sum'`; that smoke
checks only the token counts and the finish reason.

### Exceptions

- TP sizes other than 4 on Neuron (TP 2 runs only in the CPU unit tests, and
  TP 1 is only built there), LNC 2, more than one node, Trn3, and vLLM Neuron
  versions other than 0.32.0.1.3.0 are untested.
- Logit accuracy is validated only for the two short prompts (6 and 11
  tokens). Model lengths other than 2048, up to the 32768 positions of the
  config, are untested on Neuron; the CPU RoPE test checks the tables to
  position 32767.
- The logit test puts the same prompt in every batch row; batch sizes other
  than 1 and 4, and batches of different prompts, are not compared with a
  reference.
- Chunked prefill with segmented prefill runs only in the CPU unit tests.
- Not supported (the factory refuses them): quantization, the FP8 KV cache,
  sliding window attention and RoPE scaling. The implementation has no code
  for LoRA or pipeline parallelism. Untested: prefix caching, speculative
  decoding, non-greedy on-device sampling and asynchronous scheduling.
- The offline `LLM(...)` example was not run as written; the `[4-2048]`
  integration case builds an equivalent engine from a local snapshot, with its
  own registration, one decode bucket (`num_seqs_buckets: [4]`) and the
  logit-capture arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- Dataset evaluation (for example GSM8K or MMLU), latency and throughput are
  not measured.
- Other checkpoints of the architecture, including `Qwen/Qwen2-7B` and the
  Qwen2.5 checkpoints, are untested.
