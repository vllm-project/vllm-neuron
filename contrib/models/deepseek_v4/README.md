# Contrib Model: DeepSeek-V4-Flash (Text, MoE)

Serve [DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731)
(architecture `DeepseekV4ForCausalLM`, `model_type: deepseek_v4`) with vLLM on
AWS Trainium2 through the `vllm-neuron` plugin. It is a sparse
mixture-of-experts decoder with 284.3B parameters (without its
multi-token-prediction modules): 43 layers, hidden size 4096, 64 query heads
that share one 512-wide K=V head, a 128-token sliding window with compressed
attention entries (CSA and HCA), and 256 routed experts (top 6) plus one
shared expert per layer. The checkpoint stores FP8 and FP4 weights with block
scales; the model dequantizes them to BF16 when it loads them and runs in
BF16 with tensor and expert parallelism on one `trn2.48xlarge`. The
implementation is in `src/`, and [src/README.md](src/README.md) describes the
architecture, the parallel layout and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

The checkpoint is released under the MIT license (`license: mit` on the model
card). The code in this folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/deepseek_v4
```

The install adds a `vllm.general_plugins` entry point (`deepseek_v4_neuron`,
in `src/plugin.py`) that registers `DeepseekV4ForCausalLM` in every vLLM
process, so `vllm serve` and `LLM(...)` with tensor parallelism find it with
no other setup.

vLLM 0.32.0 has its own `DeepseekV4ForCausalLM` class. While this package is
installed, its entry point replaces vLLM's mapping of the architecture with
the Neuron class of this folder. Compared with vLLM's class, this
implementation serves BF16 weights (dequantized at load time), does not run
the Lightning Indexer and therefore accepts at most a 2048-token model length
(see [src/README.md](src/README.md), "Limits"), does not load the
multi-token-prediction modules, and supports neither speculative decoding nor
prefix caching.

### Serve with the OpenAI-compatible server

This is the command of the serve smoke in the validation report: one
trn2.48xlarge, TP 64 at LNC 2 (all 64 logical NeuronCores, 24 GiB of HBM per
rank) with expert parallelism over the same 64 ranks, a 2048-token model
length and up to 4 sequences. The first start compiles the 43-layer graphs,
which can take longer than the default timeouts, so raise them:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=14400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
export VLLM_NEURON_BARRIER_TIMEOUT=14400

vllm serve deepseek-ai/DeepSeek-V4-Flash-0731 \
    --revision 7872f01b1d1fe23eabc4c98b48bffcef5a386062 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 64 \
    --enable-expert-parallel \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --hf-overrides '{"quantization_config": {}}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

Model-specific arguments:

- `"logical_nc_config": 2` sets LNC 2 (the 0.32.0.1.3.0 default is LNC 1). A
  rank holds 10.26 GiB of BF16 weights, which leaves room for the KV cache
  and the graphs in 24 GiB at LNC 2 but not in 12 GiB at LNC 1.
  `NEURON_LOGICAL_NC_CONFIG=2` has the same effect.
- `--tensor-parallel-size 64` gives each rank one of the 64 query heads (the
  largest TP size that vLLM accepts for this head count), and
  `--enable-expert-parallel` places 4 complete experts of the 256 on each rank.
- `--hf-overrides '{"quantization_config": {}}'` hides the FP8 quantization
  config from vLLM, which would otherwise stop with "fp8 quantization is
  currently not supported" on Neuron. The model dequantizes the weights
  itself.
- `--max-model-len 2048` is the longest length that the factory accepts
  (`4 * index_topk`): up to it the Lightning Indexer keeps every compressed
  entry, so this implementation does not run it. The checkpoint config has
  1048576 positions; every longer model length is refused.
- `--no-enable-prefix-caching` is required: the attention finds the request of
  each token from its KV-cache block.
- `--max-num-batched-tokens 2048` prefills each prompt in one step. A prompt
  split over several steps also attends to its earlier chunks (covered by the
  CPU unit tests with 64-token steps).
- `"all_greedy": true` makes every request greedy, as in the integration
  test; other sampling settings are untested. The two bucket lists compile
  one 2048-token prefill graph and one 4-sequence decode graph.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the four timeouts above for the first, compiling run):

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="deepseek-ai/DeepSeek-V4-Flash-0731",
    revision="7872f01b1d1fe23eabc4c98b48bffcef5a386062",
    tensor_parallel_size=64,
    enable_expert_parallel=True,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    hf_overrides={"quantization_config": {}},
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, register the factory with
`ModelRegistry.register_model("DeepseekV4ForCausalLM", <factory class>)`
before you build `LLM(...)` (option 1 in [contrib/README.md](../../README.md)),
as the integration test does. That registration reaches the engine-core and
worker processes only through the default `fork` start method; for `spawn`
and for `vllm serve`, use the package install.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1`. See
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md)
for the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2                   | Working (TP 64 with EP 64, LNC 2) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731> at revision
  `7872f01b1d1fe23eabc4c98b48bffcef5a386062`, the revision that the tests and
  the commands above pin (48 safetensors files, 166.9 GB, FP8 and FP4 weights
  with block scales; 568.7 GB once dequantized to BF16).

Other DeepSeek-V4 checkpoints are untested, among them:

- `deepseek-ai/DeepSeek-V4-Flash-Base`, which has the same shapes but stores
  the routed experts in FP8 (`expert_dtype: fp8`) instead of FP4. The loaders
  in `src/weights.py` select the format from the stored dtype, but no test
  loads this checkpoint.
- `deepseek-ai/DeepSeek-V4-Pro-0813` (61 layers, hidden size 7168, 128 query
  heads, 384 routed experts with intermediate size 3072). Its routed experts
  alone are about 3.1 TB in BF16, more than the 1.5 TiB of HBM of one
  trn2.48xlarge, so this implementation cannot serve it on one node.

The config (`src/config.py`) and the factory (`src/factory.py`) refuse a dtype
other than bfloat16; a compress ratio other than 0, 4 or 128; a TP size that
does not divide the 64 attention heads; data, pipeline or decode context
parallelism; speculative decoding and prefix caching; a `max_model_len` above
`4 * index_topk` (2048 for this checkpoint); and a config without per-layer
compress ratios or with a RoPE type other than `yarn` or `default`.

## Testing

The integration test serves the model at TP 64 with expert parallelism and
LNC 2 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from
`DEEPSEEK_V4_CHECKPOINT_DIR` (a local copy of the pinned revision), or
downloads the pinned revision (about 167 GB):

```bash
DEEPSEEK_V4_CHECKPOINT_DIR=/path/to/DeepSeek-V4-Flash-0731 \
NEURON_LOGICAL_NC_CONFIG=2 \
    pytest contrib/models/deepseek_v4/test/integration/test_model.py \
    -v -s --timeout=36000 > /tmp/test_output.txt 2>&1
```

It has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1, and batch 4 with each prompt in all 4
rows), in the configuration of the serve example with `max_num_seqs` equal to
the batch size. Three prompts run in each case: `"The color of the sky is"`
(6 tokens), a sentence about the human genome (24 tokens), and a log of
weather-station readings built from fixed word lists (2,002 tokens; the test
asserts 1,952 to 2,016). The long prompt crosses the 128-token sliding window
and 15 complete 128-token windows of the HCA layers, which the short prompts
do not reach. The tokenizer adds no BOS token, and the engine gets the token
ids of the tokenizer directly.

The test compares the raw logits of 16 greedy tokens per prompt three ways
(FP32 HF, BF16 HF and Neuron, `multi_prompt_logit_validation`) with the
template's BF16 tolerance map: top-K bounds 0.03 (K=5), 0.05 (K=50), 0.08
(K=1000) and 0.09 (all), each with an atol of 1e-5. It asserts
`result.passed`, which is true when every prompt passes the two-way check
against the tolerance map and the argmax bound, or when the aggregate
σ-ratio is at most 1.0, or when the aggregate Bhattacharyya check passes. It
also asserts `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every prompt: the
largest L-inf and L2 error of the Neuron logits against FP32 stay under 1.5
times those of the CPU BF16 reference for the same prompt.

The reference is the transformers 5.17.0 `DeepseekV4ForCausalLM` with eager
attention. The image has no `accelerate`, which transformers needs to
dequantize this checkpoint format, so `load_hf_reference` in
`test/deepseek_v4_test_utils.py` dequantizes each FP8 and FP4 tensor itself
and copies it into the transformers model under transformers' own checkpoint
conversion names, in FP32 and in BF16; it does not use `src/`. The first run
computes the reference on the host CPU (about 1.1 TB of host memory for the
FP32 model, then about 570 GB for BF16) and caches it in
`VLLM_NEURON_GOLDEN_CACHE_DIR`. The model scores 129,280 ids and
`tokenizer.vocab_size` is 128,000, so the test packs the logits with
`full_vocab_generate_fn` (all 129,280 ids, `ignore_eos`) instead of the
plugin's `create_offline_vllm_generate_fn`.

The test registers the factory itself before it builds the engine, so it does
not need the `pip install`; it stops early when `VLLM_WORKER_MULTIPROC_METHOD`
is set to anything but `fork`. It sets the four timeouts of the serve example
unless they are already set. Every contrib folder has a `test_model.py`, so
collect one model folder per pytest invocation, or pass
`--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint weights. Some tests read the pinned
`config.json` and `model.safetensors.index.json` (about 6 MB) from
`DEEPSEEK_V4_CHECKPOINT_DIR`, or download only these two files:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/deepseek_v4/test/unit/ -v --timeout=1800
```

`test_loading.py` (10 tests) covers the registration contract and the
`pyproject.toml` entry point, the raw, vLLM and transformers forms of the
pinned `config.json`, the config and factory checks above, the TP 64 / EP 64
weight mapping (all 64 ranks built on the meta device; every key of the pinned
index except `mtp.*` loads on some rank, and rank `r` owns experts `4r` to
`4r + 3`), the parameter shapes and the 10.26 GiB of weights of one rank, the
FP8 and FP4 dequantization against an independent decode of the bits, the
tiny-checkpoint quantizers, and the reference loader's renames against every
tensor of the transformers model. `test_components.py` (4 tests) compares the
main and the YaRN compress RoPE and the hash and bias-corrected routing with
transformers, and checks that a KV-cache write with padding slots (-1) only
touches the null block and that the token-to-request map ignores them. `test_tiny_model.py` (3 tests)
serves a 3-layer random-weight checkpoint in the format of the real one (one
sliding, one CSA and one HCA layer; 4 query heads, 8 experts, a 16-token
window) through `LLM()` and compares 12 greedy tokens of two random prompts of
140 and 133 tokens three ways with transformers, against the same tolerance
map. It asserts `result.passed` and each prompt's two-way check, at TP 4 with
EP 4 and on-device greedy sampling (the per-rank layout of TP 64 with EP 64),
at TP 2 with host sampling, and at TP 4 with EP 4 in 64-token steps, so each
prompt prefills in 3 chunks.

The tests load `src/` through `test/_local_src.py` under the module name
`contrib_deepseek_v4_src`, so the folder keeps working when it is copied into
an application. `test/deepseek_v4_test_utils.py` holds the pinned checkpoint,
the reference loader and the tiny-checkpoint writer.

### Optional: module tests

This folder has no `test/module/` directory. The component checks against
transformers run in CPU mode in `test/unit/`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 64, with EP 64 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `deepseek-ai/DeepSeek-V4-Flash-0731` at revision
`7872f01b1d1fe23eabc4c98b48bffcef5a386062`, from a local snapshot
(`DEEPSEEK_V4_CHECKPOINT_DIR`) for the integration test and by Hub id with
`--revision` for the server. The environment also set
`NEURON_LOGICAL_NC_CONFIG=2`. The workers log 24.00 GiB of HBM per logical
NeuronCore and 10.26 GiB of model weights per rank.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU | 17 passed, 0 failed, 0 skipped (116.06 s) |
| `test_model_accuracy[1-2048]` | TP 64 with EP 64, LNC 2, BF16, batch 1, model length 2,048, prompts of 6, 24 and 2,002 tokens × 16 greedy tokens, each prompt prefilled in one step | PASSED (9147.025 s), on the aggregate σ-ratio |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (6962.021 s), on the aggregate σ-ratio |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/deepseek_v4` | Passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server; a 1,837-token prompt (a synthetic ledger of 69 trade records and a request for a report), `max_tokens` 128, `temperature` 0, `ignore_eos` | Passed: 1,837 prompt tokens, 128 completion tokens (1,965 of the 2,048 positions), `finish_reason` `length`, 81.5 s |

The integration test took 16109.95 s for both cases: the HuggingFace
reference on the host CPU (computed once, in 1750.50 s) and an engine start
of 7208.80 s and 6729.23 s, almost all of it graph compilation. The
long-prompt smoke checks lengths and the finish reason only; its completion
starts `' The ledger contains 69 records. The following is a summary '`.

#### Logit validation

Neuron against the CPU BF16 reference, 16 generated tokens per prompt. Token
is the generated token (0 is the first); row is the batch row of `[4-2048]`.

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, sky (6 tokens) | FAILED | 0.0551 at token 4 | 0.0785 at token 4 | 0.0845 at token 5 | 0.0902 at token 6 | 1.0000 at token 4 (over); also 0.3750 at token 1 |
| `[1-2048]` | 2/3, genome (24 tokens) | PASSED | 0.0269 at token 15 | 0.0383 at token 12 | 0.0551 at token 10 | 0.0861 at token 9 | 0.0000 (none) |
| `[1-2048]` | 3/3, weather log (2,002 tokens) | FAILED | 0.1075 at token 10 | 0.1109 at token 3 | 0.1385 at token 7 | 0.1371 at token 6 | 0.1250 at token 2 (within) |
| `[4-2048]` | 1/3, sky | FAILED | 0.0651 at row 2, token 4 | 0.0957 at row 2, token 14 | 0.0957 at row 2, token 14 | 0.0920 at row 0, token 4 | 1.0000 at row 0, token 4 (over); all 4 rows diverge at tokens 1 and 4 |
| `[4-2048]` | 2/3, genome | FAILED | 0.0310 at row 1, token 15 | 0.0447 at row 3, token 12 | 0.0592 at row 2, token 10 | 0.0864 at row 2, token 9 | 0.0000 (rows 0 to 2 pick another token at token 15, tied in the Neuron logits) |
| `[4-2048]` | 3/3, weather log | FAILED | 0.1153 at row 2, token 10 | 0.1321 at row 0, token 7 | 0.1628 at row 0, token 7 | 0.1448 at row 2, token 11 | 0.2500 at row 3, token 2 (over); 0.1250 (within) in rows 0 to 2 |

The divergence value is the gap, in the Neuron logits, between the token
that Neuron picks and the token that the CPU BF16 reference picks. Both
cases pass on the aggregate σ-ratio, 0.6971 (`[1-2048]`) and 0.6914
(`[4-2048]`), each ≤ 1.0. The per-prompt two-way check passes 1/3 prompts
in `[1-2048]` and 0/3 in `[4-2048]`, and `agg_bc` is FAIL in both. At the
two divergent tokens of prompt 1, Neuron is closer to the FP32 reference
than the CPU BF16 reference is: L-inf 0.0091 against 0.0368 at token 1 and
0.0113 against 0.0890 at token 4 (`[1-2048]`).

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; for `[4-2048]` the log prints batch row 0 only, and the asserted
checks take the max over all 4 rows):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.0899 | 0.0488 | 0.54x | 0.0994 | 0.0754 | 0.76x |
| `[1-2048]` | 2/3 | 0.0722 | 0.0308 | 0.43x | 0.0884 | 0.0445 | 0.50x |
| `[1-2048]` | 3/3 | 0.1202 | 0.1012 | 0.84x | 0.2243 | 0.1567 | 0.70x |
| `[4-2048]` | 1/3 | 0.0899 | 0.0474 | 0.53x | 0.0994 | 0.0521 | 0.52x |
| `[4-2048]` | 2/3 | 0.0722 | 0.0268 | 0.37x | 0.0884 | 0.0444 | 0.50x |
| `[4-2048]` | 3/3 | 0.1202 | 0.1042 | 0.87x | 0.2243 | 0.1594 | 0.71x |

The asserted `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 3/3 in both cases,
and so are the informational per-token checks `pp_tok_linf_1.5x` and
`pp_tok_l2_1.5x`.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of Italy is Rome. The capital of Spain i'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `'\\n    if n <= 0:\\n        return 0\\n    elif n == 1:\\n      '` |

The third output has no newline character: it contains the two characters
`\` and `n`, which the literal shows as `\\n`. One request with all three
prompts at `max_tokens` 16 returned a prefix of the single-request output for
prompts 2 and 3, and
`' Paris. The capital of Spain is Madrid. The capital of Italy is Rome.\\'`
for prompt 1.

### Exceptions

- Prompts 1 and 3 are over the two-way top-K bounds in both cases, and
  prompt 2 is over K5 in `[4-2048]` (0.0310 > 0.03). Both cases pass on the
  aggregate σ-ratio and on the asserted per-prompt checks against FP32.
- Only TP 64 with expert parallelism at LNC 2 on one `trn2.48xlarge` ran on
  Neuron. Other TP sizes (TP 4 and TP 2 run only in the CPU unit tests, on a
  tiny checkpoint), TP 64 without expert parallelism, LNC 1, more than one
  node, Trn3 and vLLM Neuron versions other than 0.32.0.1.3.0 are untested.
  TP 128 is refused (vLLM refuses a TP size that does not divide the 64
  heads).
- Model lengths above 2048 are refused, so the YaRN range of the compress
  RoPE past 2048 positions and the Lightning Indexer are not exercised. Logit
  accuracy beyond the first 16 generated tokens of the three prompts is
  untested; the 128-token completion of the long-prompt smoke is not checked
  against a reference.
- Batch sizes other than 1 and 4, and batches that hold different prompts,
  are untested in the logit test, which puts the same prompt in every row.
- Chunked prefill runs only in the CPU unit tests.
- The chat endpoint and the chat template are not exercised. vLLM 0.32.0
  selects its own `deepseek_v4` tokenizer mode for this model type (the
  engine log shows `tokenizer_mode=deepseek_v4`); the integration test feeds
  the token ids of the transformers tokenizer to the engine, and no test
  compares the two encodings of a text prompt.
- The offline `LLM(...)` example was not run as written. The `[4-2048]` case
  builds `LLM(...)` with the same parallelism, length, batch, LNC and sampling
  arguments, but from a local snapshot, with its own registration and the
  logit arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- Refused: prefix caching, speculative decoding and multi-token prediction,
  pipeline, data and decode context parallelism, and prompt embeddings
  (`inputs_embeds`). There is no LoRA code. Untested: quantized serving (the
  weights are dequantized to BF16), the FP8 KV cache, non-greedy sampling,
  sampling without on-device sampling on Neuron, asynchronous scheduling, and
  a dataset accuracy evaluation.
- Other DeepSeek-V4 checkpoints are untested (see "Example Checkpoints").
