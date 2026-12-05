# ZDTaichu5.0 (Text)

Serve the text decoder of
[ZDTaichu5.0-9B](https://huggingface.co/TaichuAI/ZDTaichu5.0-9B)
(`ZDTaichu5_0_ForConditionalGeneration`) with vLLM on AWS Trainium2 through
the `vllm-neuron` plugin, in BF16 with tensor parallelism. The text decoder is
a Qwen3.5 hybrid of 32 layers: every fourth layer is gated full attention, and
the other 24 are gated delta net (GDN) linear attention with a recurrent state
for each request. The checkpoint also has a vision encoder; this
implementation serves text only. The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the caches, the
kernels and the feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/zdtaichu5_0
```

The install adds a `vllm.general_plugins` entry point that registers
`ZDTaichu5_0_ForConditionalGeneration` in every vLLM process, so `vllm serve`
and `LLM(...)` find it with no other setup. vLLM 0.32 has no class for this
architecture.

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 8 at LNC 1 on one `trn2.48xlarge` (8 of
its 128 logical NeuronCores), a 2048-token model length, 512-token KV blocks,
up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
vllm serve TaichuAI/ZDTaichu5.0-9B \
    --host 127.0.0.1 \
    --port 8000 \
    --revision bc125a9819a421755f4dcebe498eb81c139b65a3 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --block-size 512 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the config and the tokenizer. The plugin's checkpoint
  loader downloads the safetensors files of a Hub id from its default branch;
  to pin the weights as well, pass the directory that
  `huggingface_hub.snapshot_download("TaichuAI/ZDTaichu5.0-9B", revision="bc125a9819a421755f4dcebe498eb81c139b65a3")`
  returns as the model.
- `--trust-remote-code` is required: the checkpoint config class
  (`configuration.py` of the checkpoint) is not part of transformers.
- `--dtype bfloat16` is the dtype of the checkpoint; the factory refuses
  another serving dtype.
- `"logical_nc_config": 1` sets LNC 1 explicitly, because a Kubernetes Neuron
  device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`. At TP 8 a rank holds
  2.14 GiB of BF16 weights, well inside the 12 GiB of HBM of a logical
  NeuronCore at LNC 1.
- `--no-enable-prefix-caching` is required, and `--max-num-batched-tokens`
  must be at least `--max-model-len`, so that every prompt is prefilled in
  one step: the factory refuses prefix caching and a smaller batched-token
  limit.
- `--block-size 512` is required ([src/README.md](src/README.md#caches) gives the reason).
- The two bucket lists compile one prefill graph (2048 tokens; shorter
  prompts are padded to it) and one decode graph (batch 4).
- `all_greedy` selects greedy on-device sampling, which the tests use.
- The first start compiles the Neuron graphs. The two environment variables
  raise vLLM's engine startup timeout and the per-graph compile timeout (600 s
  each by default) for a cold compile.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "TaichuAI/ZDTaichu5.0-9B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/zdtaichu5_0), the
# plugin entry point registers ZDTaichu5_0_ForConditionalGeneration in every
# vLLM process.
llm = LLM(
    model="TaichuAI/ZDTaichu5.0-9B",
    revision="bc125a9819a421755f4dcebe498eb81c139b65a3",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    block_size=512,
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
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("ZDTaichu5_0_ForConditionalGeneration", ZDTaichu5_0_ForConditionalGeneration)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). That registration reaches vLLM's
engine-core and worker processes only through the default `fork` start
method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` (see
`test/unit/test_tiny_e2e.py`). `vllm_neuron/envs.py` lists the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 8, LNC 1) | Not tested |

The code in this folder has run on 0.32.0.1.3.0 only, in the Neuron Deep
Learning Container named under Usage: vLLM 0.32.0, transformers 5.17.0, torch
2.13.0, Python 3.14. Everything outside the tested cell is untested, not
known-broken.

## Example Checkpoints

- <https://huggingface.co/TaichuAI/ZDTaichu5.0-9B> at revision
  `bc125a9819a421755f4dcebe498eb81c139b65a3`, the revision the tests pin. The
  model weights are under the NVIDIA Open Model License Agreement (see the
  `LICENSE` and `NOTICE` files of the checkpoint).

No other checkpoint of this architecture was run. The factory refuses a
`quantization_config`, a `neuron_config` quantization other than `bf16`, a
text decoder dtype other than BF16, tied embeddings, an attention bias, a RoPE
type other than `default`, an activation other than SiLU, a serving dtype
other than BF16, a KV cache dtype or a GDN state cache dtype other than the
default, prefix caching, segmented prefill, a batched-token limit below the
model length and speculative decoding. The model refuses a KV block size
that is not a power of two, and a tensor-parallel degree that does not divide
the 16 Q heads, the 16 GDN key heads, the 32 GDN value heads, the MLP size and
the vocabulary, or that is not a divisor or a multiple of the 4 KV heads.

## Testing

### Integration test

The integration test reads the checkpoint from `ZDTAICHU5_0_CHECKPOINT` (a
local directory with the pinned revision), or downloads the JSON, Python and
safetensors files of the pinned revision from the HuggingFace Hub (about
20 GB). It serves the model through vLLM on Neuron at TP 8 and LNC 1 on one
`trn2.48xlarge` with 512-token KV blocks, batch 1 and batch 4 at a 2048-token
model length, and validates the raw logits of 16 decoded tokens for each of
two short prompts against a HuggingFace reference of the text decoder
(`multi_prompt_logit_validation`, FP32 and BF16 HF `Qwen3_5ForCausalLM`
against Neuron) with the template's BF16 tolerance map. Batch 4 runs four
copies of each prompt. Each prompt is prefilled in one step. The test asserts
`result.passed`: every prompt passes the two-way check, or the aggregate
three-way score passes. It also asserts, for every prompt, that the largest
L-inf and L2 errors of the Neuron logits against FP32 are below 1.5x those
of the CPU BF16 reference (`pp_max_linf_1.5x`, `pp_max_l2_1.5x`). Longer
prompts, up to the 2,048-token model length, are untested for accuracy.

```bash
ZDTAICHU5_0_CHECKPOINT=/data/ZDTaichu5.0-9B \
VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    pytest contrib/models/zdtaichu5_0/test/integration/test_model.py \
    -v -s --timeout=10800
```

The test registers the factory itself (it does not need the `pip install`).
The registration reaches the engine processes through the `fork` start
method, so the test fails if `VLLM_WORKER_MULTIPROC_METHOD` selects another
one. The HF reference needs about 40 GB of host memory in FP32.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/zdtaichu5_0/test/unit -v
```

The NKI simulator launches the kernels on the grid of
`NEURON_LOGICAL_NC_CONFIG` (1 when unset).

- `test_loading.py`: the entry point, the `ModelRegistry` entry and the
  hybrid interface; the config parse of the pinned config; the factory
  refusals of the checkpoint config and of the engine settings; the model
  built on the meta device at TP 1, 2, 4, 8 and 16 with the shard shapes of
  every layer, and refused at TP 3 and 32; the cache declaration and binding,
  and the refusal of a 288-token KV block; the decode block-table padding at
  LNC 1 and LNC 2; the checkpoint mappings; the fused attention and GDN
  loaders at TP 2 and 8; and a TP 2 CPU `load_weights` of a tiny random-weight
  checkpoint.
- `test_components.py`: one GDN mixer and one attention layer of the tiny
  checkpoint at TP 1 against the HF layers in FP32 and BF16 (two right-padded
  prefills, then batched decode with a padding row), through the torch paths
  and through the NKI kernels in the NKI simulator.
- `test_tiny_e2e.py`: the tiny checkpoint through `LLM(...)` at TP 2 on Model
  Runner V2 with 256-token KV blocks: one prompt, and two prompts in one
  decode batch, through the NKI kernels in the NKI simulator and through the
  torch paths. The raw logits of every vocabulary id are checked against FP32
  and BF16 HF `Qwen3_5ForCausalLM` references.

This folder has no module tests.

### Test layout

Every test reaches the implementation through `test/_local_src.py`, which
loads `src/` by file location under the module name `contrib_zdtaichu5_0_src`,
so no test needs the repository root on `sys.path` or the folder installed.
`test/zdtaichu_test_utils.py` holds the shared helpers, and
`test/configuration_zdtaichu5_0.py` is the config class of the tiny
checkpoints (the CPU tests load them with `trust_remote_code=True`, as vLLM
loads the real one). `test/conftest.py` puts `test/` on `sys.path`, registers
the `integration` marker, and shuts down the plugin's `MPExecutor` worker pool
when the session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default `prepend` import mode gives
those files the same module name.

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

Checkpoint: [TaichuAI/ZDTaichu5.0-9B](https://huggingface.co/TaichuAI/ZDTaichu5.0-9B)
at revision `bc125a9819a421755f4dcebe498eb81c139b65a3`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`ZDTAICHU5_0_CHECKPOINT`; the unit tests read no checkpoint. The server loaded
the Hub id with `--revision`; the default branch of the Hub repository is at
the pinned revision, so the server read the same weights.

The integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1` in
their environment as well as `"logical_nc_config": 1`. The 8 workers log
`Neuron HBM: 2.14 GiB used, 9.86 GiB free (trn2, LNC 1)` after the weights
load, and a KV cache budget from 12.00 GiB of HBM per logical NeuronCore and
2.14 GiB of model weights. Neither log has an `[lnc1-fallback]` line. TP 8
uses 8 of the 128 logical NeuronCores of the instance at LNC 1.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance | 51 passed, 0 failed, 0 skipped (153.44 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, 512-token KV blocks, each prompt prefilled in one step (one 2,048-token prefill bucket), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (293.802 s) on the aggregate σ-ratio, 0.6654 ≤ 1.0, with the asserted per-prompt FP32 checks `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2. Two-way check: 0/2 prompts within every `TOL_MAP` bound; prompt 1 is over K5 and K50 at generated token 6, prompt 2 over K5 at generated token 7, and no token has an argmax divergence. `agg_bc` is FAIL |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (364.994 s) on the aggregate σ-ratio, 0.6682 ≤ 1.0, with the asserted per-prompt FP32 checks `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2. Two-way check: 0/2 prompts within every `TOL_MAP` bound, at the same tokens in all 4 rows, and no argmax divergence. `agg_bc` is FAIL |
| `vllm serve` smoke | The serve command under Usage, with the timeout variables, after `pip install --no-deps -e contrib/models/zdtaichu5_0` (the folder declares no dependencies). `/v1/completions`, `temperature` 0, `max_tokens` 32 | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,456-token prompt (a synthetic ledger of 45 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,456 prompt tokens (one prefill step), 512 completion tokens (1,968 of the 2,048 positions), `finish_reason` `length`, 12.1 s |

The integration test took 659.69 s for both cases. Both cases read the
HuggingFace reference logits from the golden cache
(`VLLM_NEURON_GOLDEN_CACHE_DIR`), under a key of the pinned revision and the
reference loader (`golden_variant`). Each integration case and the server
warmed up one prefill graph (the 2,048-token bucket) and one decode graph:
batch 1 and batch 4 in the two integration cases, batch 4 in the server. The
graph compilation and warmup took 240.0 s, 250.1 s and 206.9 s. The engine
reports a KV cache of 123,757 tokens, and vLLM pads the GDN state page by
95.42% to the size of the attention page of a 512-token block.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check, and the content of
the completion is not checked. The first 60 characters of the completion are
`' (The answer should be a detailed report that summarizes the'`; the
completion repeats this restatement of the request, after `Answer:`, up to
the 512 tokens.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | FAILED | 0.0950 at token 6 (> 0.03) | 0.0530 at token 6 (> 0.05) | 0.0404 at token 11 | 0.0193 at token 2 | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | FAILED | 0.0321 at token 7 (> 0.03) | 0.0462 at token 7 | 0.0585 at token 7 | 0.0326 at token 7 | none |
| `[4-2048]` | 1/2, `The color of the sky is` | FAILED | 0.0950 at token 6 (> 0.03) | 0.0530 at token 6 (> 0.05) | 0.0404 at token 11 | 0.0193 at token 2 | none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | FAILED | 0.0321 at token 7 (> 0.03) | 0.0462 at token 7 | 0.0585 at token 7 | 0.0326 at token 7 | none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Each prompt has one generated token outside the bounds: token 6 of
prompt 1 (K5 and K50) and token 7 of prompt 2 (K5), in every batch row. In
`[4-2048]` the per-row maxima are the same in all 4 rows. No token of either
prompt has an argmax divergence. Before it compares, the validator removes a
constant shift from the logits; the largest shift was 0.156934 (prompt 1)
and 0.215455 (prompt 2) in both cases.

At both of these tokens the CPU BF16 reference is further from the FP32
reference than Neuron is. At generated token 6 of prompt 1, the L-inf error
against FP32 is 0.0156 for CPU BF16 and 0.0067 for Neuron; at generated
token 7 of prompt 2, it is 0.0222 for CPU BF16 (its largest in the prompt)
and 0.0120 for Neuron.

Both cases passed `result.passed` on the aggregate σ-ratio
(`agg_sigma_ratio` 0.6654 and 0.6682, ≤ 1.0): the per-prompt two-way check
passes 0/2 prompts, and `agg_bc` is FAIL. The test also asserts, for every
prompt, the per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`;
both are 2/2 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, at the token in parentheses; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0161 (9) | 0.0182 (2) | 1.13x | 0.0181 (9) | 0.0145 (9) | 0.80x |
| `[1-2048]` | 2/2 | 0.0222 (7) | 0.0120 (7) | 0.54x | 0.0214 (7) | 0.0105 (14) | 0.49x |
| `[4-2048]` | 1/2 | 0.0161 (9) | 0.0182 (2) | 1.13x | 0.0181 (9) | 0.0145 (9) | 0.80x |
| `[4-2048]` | 2/2 | 0.0222 (7) | 0.0120 (7) | 0.54x | 0.0214 (7) | 0.0105 (14) | 0.49x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.13x
(L-inf, prompt 1).

Token by token, the largest ratios are 2.84x for L-inf and 3.08x for L2, both
at generated token 2 of prompt 1 (CPU BF16 0.0064 and 0.0034, Neuron 0.0182
and 0.0104), in both cases. In prompt 2 they are 1.20x (L-inf, token 12) and
1.34x (L2, token 1) in `[1-2048]`, and 1.28x and 1.63x (both at token 15) in
row 0 of `[4-2048]`. The per-token checks that the log prints for
information are 1/2 for `pp_tok_linf_1.5x`, `pp_tok_linf_2.0x` and
`pp_tok_l2_2.0x` in both cases, and 1/2 (`[1-2048]`) and 0/2 (`[4-2048]`) for
`pp_tok_l2_1.5x`. The static checks `pp_static_0.03` and `pp_static_0.05`
are 2/2 in both cases. Of the cross-prompt checks, `agg_l2_1.5x` passes in
`[1-2048]` only; `agg_linf_1.2x`, `agg_linf_1.5x` and `agg_l2_1.2x` fail in
both cases. The test does not assert these checks.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of France is not London. The capital of '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return 0\n    elif n == 1:\n        re'` |

### Exceptions

- **Both prompts are over the two-way bounds**, each at one generated token
  (prompt 1 at token 6, K5 0.0950 and K50 0.0530; prompt 2 at token 7, K5
  0.0321), with no argmax divergence. The test passes on the aggregate
  σ-ratio and on the per-prompt FP32 checks, which it asserts.
- **Other tensor-parallel sizes.** TP 8 is the only device setup. On CPU,
  TP 1 runs in the component tests and TP 2 in the end-to-end test; TP 4 and
  16 are built only in the loader tests. All of them are untested on a
  device.
- **LNC 2, other KV block sizes, Trn3, more than one node, and other plugin
  versions** are untested. At LNC 2 only the decode block-table padding is
  unit-tested.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 6 and 11 tokens with 16 generated tokens (27 positions at most)
  under a 2,048-token `max_model_len`. Logit accuracy for longer sequences, up
  to the 2,048 positions, is untested; the long-prompt serve smoke (1,456
  prompt tokens and 512 generated tokens, 1,968 of the 2,048 positions)
  checks only the token counts and the finish reason, not the output.
- **Context beyond 2,048 tokens.** The config allows 262,144 positions, and
  every model length other than 2,048 is untested.
- **Batches.** Batch sizes other than 1 and 4 in the logit test are untested,
  and the logit test puts the same prompt in every batch row. On the device,
  different prompts in one batch run only in the serve smoke request with all
  three prompts, without a reference comparison; on CPU, the tiny end-to-end
  test decodes two prompts in one batch.
- **Text only.** Image and video inputs are not supported; the vision encoder
  and the projector of the checkpoint are not loaded.
- **Not supported:** prefix caching, chunked and segmented prefill,
  speculative decoding, quantization, the FP8 KV cache, prompt embeddings (all
  refused), LoRA and data parallelism.
- **Sampling.** The tests use greedy on-device sampling (`"all_greedy":
  true`); non-greedy on-device sampling is untested.
- **Chat template.** The tests send raw prompts. A chat request through the
  checkpoint's chat template is untested.
- **The `LLM(...)` example under Usage** is not run as written. The
  `[4-2048]` case of the integration test builds `LLM(...)` with the same
  parallelism, length, batch, block size, LNC and bucket arguments, but from a
  local snapshot of the pinned revision and with the logit arguments
  (`max_logprobs=-1`, `logprobs_mode="raw_logits"`, `skip_tokenizer_init`).
- **Other checkpoints.** Checkpoints other than `TaichuAI/ZDTaichu5.0-9B` at
  the pinned revision are untested.
- **No dataset evaluation (accuracy-benchmark score) and no performance figures.**
