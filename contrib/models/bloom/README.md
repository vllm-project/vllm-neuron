# Contrib Model: Bloom (bloom-560m, Text)

[bigscience/bloom-560m](https://huggingface.co/bigscience/bloom-560m) is a
559M-parameter multilingual decoder-only language model: 24 layers, hidden
size 1024, multi-head attention with 16 heads, ALiBi position biases instead
of RoPE, LayerNorm with bias (also directly after the word embedding), a
non-gated GELU MLP of size 4096 and a 250,880-id vocabulary with tied
embeddings. The BLOOM models were trained on 2,048-token sequences.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16. The plugin's attention kernels have no bias input, so the
implementation puts ALiBi into pad dims of each attention head, where the
kernels compute it as part of the QK dot product. See
[src/README.md](src/README.md) for the architecture, the ALiBi layout and the
feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

The checkpoint is published under the
[BigScience RAIL License v1.0](https://huggingface.co/spaces/bigscience/license)
(`bigscience-bloom-rail-1.0`), which restricts some uses of the model. Read it
before you use the weights. The code in this folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/bloom
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `BloomForCausalLM` in every vLLM process (the front end, the engine
core and each Neuron worker), so `vllm serve` and `LLM(...)` find it with no
other setup. vLLM ships its own `BloomForCausalLM`; while this folder is
installed, the registration replaces vLLM's class with this implementation.
`pip uninstall vllm-neuron-contrib-bloom` removes the registration.

### Serve with the OpenAI-compatible server

This is the serve command that the serve smoke of the validation report runs:

```bash
vllm serve bigscience/bloom-560m \
    --revision ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 1 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1}'
```

- `--dtype bfloat16`: the checkpoint stores FP16 weights, and the
  implementation computes in BF16.
- `--tensor-parallel-size 1` with `"logical_nc_config": 1`: one logical
  NeuronCore at LNC 1, of the 128 logical NeuronCores that a `trn2.48xlarge`
  has at LNC 1. LNC 1 is the default of vLLM Neuron 0.32.0.1.3.0; the
  explicit value keeps it when the environment presets
  `NEURON_LOGICAL_NC_CONFIG` to another degree (the plugin logs a warning and
  uses the configured degree). In the validation run the worker logged 1.78
  GiB of model weights in the 12.00 GiB of HBM of its logical core.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`: every prompt
  prefills in one step. Without segmented prefill, the prefill path attends
  only to the tokens of its own step, so `src/factory.py` rejects a smaller
  value unless segmented prefill is on.
- `--no-enable-prefix-caching`: prefix caching needs segmented prefill. The
  plugin leaves segmented prefill off when `--max-num-batched-tokens` is not
  smaller than `--max-model-len`, and then refuses to start with prefix
  caching on.

The plugin's weight loader reads `model.safetensors` of a Hub id from the
default branch; `--revision` pins the config and the tokenizer. The pinned
revision was the head of the default branch when this README was written. To
pin the weights as well, download the revision and serve the local directory:

```bash
hf download bigscience/bloom-560m \
    --revision ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971 \
    --include "*.json" "model.safetensors" \
    --local-dir /data/bloom-560m
```

The repository also holds `pytorch_model.bin`, Flax and ONNX copies of the
weights, which are not needed.

`config.json` of this checkpoint has no length field. Without
`--max-model-len`, vLLM logs a warning and assumes 2,048; it also accepts a
larger `--max-model-len` without `VLLM_ALLOW_LONG_MAX_MODEL_LEN`, because it
derives no limit from this config. Only 2,048 was tested: longer lengths are
untested, and `src/factory.py` rejects lengths above 65,536 (the limit of the
exact ALiBi position features). The `bigscience/bloomz-560m` config sets
`seq_length` to 2048, so for that checkpoint a larger `--max-model-len` also
needs `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "bigscience/bloom-560m",
        "prompt": "The capital of France is",
        "max_tokens": 32
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With `pip install -e contrib/models/bloom`, the entry point registers the
# architecture in this process and in the engine and worker processes.
llm = LLM(
    model="bigscience/bloom-560m",
    revision="ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971",
    tensor_parallel_size=1,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    additional_config={"logical_nc_config": 1},
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

The integration test uses these engine arguments, plus its compile buckets and
the logit-validation settings.

Without the install, register the factory from your own script before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)), as
`test/integration/test_model.py` does:

```python
from vllm import ModelRegistry

# Your copy of contrib/models/bloom/src/, under whatever name you gave it.
from your_package.factory import BloomForCausalLM

ModelRegistry.register_model("BloomForCausalLM", BloomForCausalLM)
```

That registration reaches the engine-core and worker processes only because
they are `fork`ed from your process (the default). Because vLLM ships its own
`BloomForCausalLM`, a process that misses it does not report an unknown
architecture: it resolves vLLM's class, which has no `from_configs`, so the
Neuron model runner fails. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn`, and for
`vllm serve`, use the install above.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

The matrix is keyed on the Neuron SDK of the container and the vLLM Neuron
plugin version. The code in this folder targets vLLM Neuron 0.32.0.1.3.0
only. Everything outside the tested cell is untested, not known-broken.

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 1, LNC 1) | Not tested |

| Feature | Status |
|---|---|
| BF16 compute (FP16 checkpoint) | The tested configuration |
| Tensor parallelism | TP 1 is the tested configuration. TP 2 runs in the CPU unit tests only. Other degrees that divide the 16 heads are accepted and not tested |
| Max model length | 2,048 tested. Longer lengths up to 65,536 are accepted and not tested |
| Prefix caching, segmented prefill | Code path present, not tested: disable prefix caching as above |
| Speculative decoding, quantized checkpoints, FP8 KV cache | Not supported or not tested |

## Example Checkpoints

- <https://huggingface.co/bigscience/bloom-560m> at revision
  `ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971`, the checkpoint and revision
  that the tests pin.

Other Bloom checkpoints share the architecture but were not run, for example
`bigscience/bloomz-560m`, which has the same geometry. The factory rejects
configurations that the implementation does not handle: a
`quantization_config`, and a head dimension above 123, because the ALiBi
layout needs 5 free dims of the 128-dim padded head. `bigscience/bloom-7b1`
(32 heads of 128 dims) is therefore rejected.

## Testing

The tests read the checkpoint from `BLOOM_CHECKPOINT_PATH` (a local directory
of the pinned revision, see the download command above). Without it they
download the pinned revision from the Hugging Face Hub. The tests reach the
implementation through `test/_local_src.py`, which loads `src/` by file
location under the module name `contrib_bloom_src`, so they need neither the
install nor the repository root on `sys.path`.

### Integration test

Serves the model through vLLM on Neuron at TP 1 and LNC 1 on one node (one
of the 128 logical NeuronCores of a `trn2.48xlarge` at LNC 1) with the offline
`LLM(...)` API. It validates the raw logits of 16
greedy tokens for each of three prompts against a Hugging Face reference (an
FP32 baseline, and a BF16 pass teacher-forced along the FP32 sequence) with
`multi_prompt_logit_validation`, at batch 1 and batch 4 with a 2,048-token
model length:

```bash
BLOOM_CHECKPOINT_PATH=/data/bloom-560m \
    pytest contrib/models/bloom/test/integration/test_model.py \
    -v -s --timeout=7200
```

`--timeout` comes from the `pytest-timeout` plugin (`pip install
pytest-timeout`); drop it if the plugin is not installed.

- The prompts are two short prompts (6 and 11 tokens) and one long prompt of
  2,016 tokens, built in the test from fixed word lists. With its 16 generated
  tokens, the long prompt reaches position 2,031 of the 2,048-token context.
- The test asserts `result.passed`, and then the per-prompt FP32 checks
  `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every prompt (3/3).
  `result.passed` is true when every prompt passes the two-way check against
  `TOL_MAP`, or when the aggregate sigma ratio is at most 1.0, or when the
  aggregate Bhattacharyya check passes.
- The tolerance map is the template's BF16 dense map: argmax divergence bound
  `1e-5`, top-K logit bounds 0.03 (K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09
  (all).
- The Hugging Face Bloom classes do not support SDPA, so the reference loads
  with eager attention.
- The model scores 250,880 ids, but the tokenizer has 250,680. The test
  requests the logits of every id with `detokenize=False`, because the
  plugin's generic helper sizes each row from the tokenizer, and the tokenizer
  has no string for the 200 padding ids. `ignore_eos=True` decodes all 16
  tokens, as the reference does.

### Optional: unit tests

`test/unit/` runs in CPU mode, with no Neuron hardware:

- `test_config.py` (4 tests): the registration contract (the architecture of
  the pinned `config.json`, the exported factory, vLLM's text-generation
  model protocol, the entry point in `pyproject.toml` and `src/plugin.py`),
  the config parse of the pinned `config.json`, and the configurations that
  the factory rejects (a quantized checkpoint, a head dimension above 123, a
  split prefill without segmented prefill, a model length above 65,536).
- `test_alibi.py` (9 tests): the ALiBi slopes against Hugging Face, the
  augmented attention against the Hugging Face ALiBi attention for one rank
  of TP 1 and of TP 2, the BF16 error of the bias, the position features and
  the prefill QKV column tiles.
- `test_tiny_model.py` (7 tests): on a tiny random checkpoint in the
  published layout, the full `load_weights` path at TP 1 and TP 2 against the
  checkpoint tensors; a 300-token prefill and 4 decode steps against the
  Hugging Face model (FP32 and BF16, three-way) at TP 1, TP 2 and with
  `apply_residual_connection_post_layernorm=True`; and pad slots (-1) in a
  padded prefill and a padded decode batch, which must leave the logits and
  the KV cache of the live sequence unchanged.

`test_config.py` reads `config.json` from `BLOOM_CHECKPOINT_PATH`, or
downloads that one file at the pinned revision.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/bloom/test/unit/ -v
```

The unit tests pass with `NEURON_LOGICAL_NC_CONFIG` unset, `1` or `2`: the
decode steps of `test_tiny_model.py` use a context of 512 cache slots, which
the CPU fallback of the decode attention mask accepts at LNC 1 and LNC 2.

Every contrib folder has a `test/integration/test_model.py`, so collect one
model folder per pytest invocation, or pass `--import-mode=importlib`.

### Optional: module tests

This folder has no module tests. The unit tests compare the attention layout
and the full model with Hugging Face on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code in this folder at
this revision on one `trn2.48xlarge`, at TP 1 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 1 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint: [bigscience/bloom-560m](https://huggingface.co/bigscience/bloom-560m)
at revision `ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`BLOOM_CHECKPOINT_PATH`; the server loaded the same revision by its Hub id with
`--revision`.

The integration test and the server ran with `VLLM_NEURON_BACKEND=neuron_native`
and `NEURON_LOGICAL_NC_CONFIG=1` in the environment, in addition to
`"logical_nc_config": 1`. The worker of each integration case and of the
server logged `Neuron HBM: 1.78 GiB used, 10.22 GiB free (trn2, LNC 1)`, with
1.78 GiB of model weights in the 12.00 GiB of HBM of the logical core, and a KV
cache of 18,080 tokens. TP 1 uses 1 of the 128 logical NeuronCores of the
instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU (the default native route), no Neuron device | 20 passed, 0 failed, 0 skipped (24.07 s) |
| `test_model_accuracy[1-2048]` | TP 1, LNC 1, BF16, batch 1, model length 2,048, single-step prefill (`max_num_batched_tokens` 2,048), 3 prompts (6, 11 and 2,016 tokens) × 16 greedy tokens, on-device greedy sampling | PASSED (147.860 s) on the aggregate σ-ratio 0.7378 ≤ 1.0. Two-way validation 2/3 prompts: the 2,016-token prompt is over K5 and K50 and has an argmax divergence over 1 ULP (below). Asserted `pp_max_linf_1.5x` 3/3 and `pp_max_l2_1.5x` 3/3 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (344.302 s) on the aggregate σ-ratio 0.7504 ≤ 1.0. Two-way validation 2/3 prompts, the same prompt over K5 and K50 and over 1 ULP. Asserted `pp_max_linf_1.5x` 3/3 and `pp_max_l2_1.5x` 3/3 |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/bloom` (the plugin entry point registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,855-token prompt (a synthetic ledger of 73 trade records and a request for a report), `max_tokens` 128, `temperature` 0, `ignore_eos` | passed: 1,855 prompt tokens, 128 completion tokens (1,983 of the 2,048 positions), `finish_reason` `length`, 4.3 s |

The integration test took 493.08 s for both cases, including the HuggingFace
reference (computed once, in 8.65 s, then read from the cache) and the graph
compilation of each case.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. Its first 60
characters are `' The following is a ledger of trade records from a network o'`:
the greedy completion copies the opening of the prompt, the heading, records
1 to 4 and the start of record 5.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0079 at token 9 | 0.0128 at token 9 | 0.0128 at token 9 | 0.0128 at token 9 | 2.0000 at token 3 (within 1 ULP) |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0046 at token 4 | 0.0050 at token 0 | 0.0050 at token 0 | 0.0050 at token 0 | 0.0000 |
| `[1-2048]` | 3/3, 2,016-token ledger | FAILED | 0.0449 (> 0.03) at token 6 | 0.0545 (> 0.05) at token 14 | 0.0545 at token 14 | 0.0849 at token 14 | 14.0000 (> 1 ULP) at token 6 |
| `[4-2048]` | 1/3 | PASSED | 0.0071 at token 9 | 0.0071 at token 9 | 0.0071 at token 9 | 0.0071 at token 9 | 2.0000 at token 3 (within 1 ULP) |
| `[4-2048]` | 2/3 | PASSED | 0.0048 at token 8 | 0.0050 at token 0 | 0.0050 at token 0 | 0.0091 at token 4 | 0.0000 |
| `[4-2048]` | 3/3 | FAILED | 0.0452 (> 0.03) at token 6 | 0.0547 (> 0.05) at token 14 | 0.0547 at token 14 | 0.0849 at token 6 | 14.0000 (> 1 ULP) at token 6 |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). The argmax divergence is the gap between the Neuron logits of the two
competing tokens, against 1 BF16 ULP at their magnitude. In `[4-2048]` every
token result is the same in all 4 batch rows. Before it compares, the validator
removes a constant shift from the logits; the largest shift was 1.287796,
0.183411 and 14.675316 (prompts 1 to 3) in `[1-2048]`, and 0.922353, 0.202140
and 14.758088 in `[4-2048]`.

Neuron's argmax differs from the CPU BF16 reference's at several generated
tokens of every prompt, and the validator then continues along the reference
tokens. On prompts 1 and 2 each of those gaps is within 1 ULP (0.0000 or
2.0000). On prompt 3 four of them are over 1 ULP, in both cases: tokens 6, 7, 11
and 15, with gaps of 14.0000, 4.0000, 6.0000 and 4.0000.

Both cases passed `result.passed` on the aggregate σ-ratio (0.7378 in
`[1-2048]`, 0.7504 in `[4-2048]`, ≤ 1.0), not on the per-prompt two-way check
(2/3 prompts) and not on `agg_bc` (FAIL in both). The test then asserted the
per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which are 3/3 in
both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.0084 | 0.0061 | 0.73x | 0.0046 | 0.0045 | 0.98x |
| `[1-2048]` | 2/3 | 0.0067 | 0.0035 | 0.52x | 0.0030 | 0.0018 | 0.60x |
| `[1-2048]` | 3/3 | 0.1172 | 0.0371 | 0.32x | 0.0607 | 0.0466 | 0.77x |
| `[4-2048]` | 1/3 | 0.0084 | 0.0056 | 0.67x | 0.0046 | 0.0031 | 0.67x |
| `[4-2048]` | 2/3 | 0.0067 | 0.0032 | 0.48x | 0.0030 | 0.0016 | 0.53x |
| `[4-2048]` | 3/3 | 0.1172 | 0.0383 | 0.33x | 0.0607 | 0.0481 | 0.79x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
3/3 for L-inf and for L2 in both cases. The largest ratio above is 0.98x.

Token by token, the largest Neuron / CPU BF16 ratio is 1.13x for L-inf
(`[1-2048]`, prompt 1, token 3) and 1.24x for L2 (`[1-2048]`, prompt 3, token
15). At the four prompt-3 tokens with a divergence over 1 ULP, the Neuron L-inf
error against FP32 is below the CPU BF16 one in both cases: 0.0141 against
0.0972 (token 6), 0.0071 against 0.0390 (token 7), 0.0062 and 0.0064 against
0.0399 (token 11), and 0.0163 against 0.0553 (token 15). The per-prompt and
aggregate checks that the log prints for information, and that the test does
not assert, are `pp_tok_linf_1.5x` and `pp_tok_l2_1.5x` 3/3, `pp_static_0.03`
2/3, `pp_static_0.05` 3/3, `agg_linf_1.2x`, `agg_linf_1.5x` and `agg_l2_1.5x`
PASS, and `agg_l2_1.2x` FAIL, in both cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. Paris is the largest city in France with a populatio'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,'` (the whole output) |
| `def fibonacci(n):` | `'\n    """\n    Returns the fibonacci coefficient for a given n'` |

### Exceptions

Not tested or not supported:

- Tensor parallel degrees other than 1 on Neuron (TP 2 runs only in the CPU
  unit tests), LNC 2, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- Model lengths above 2,048 (the longest sequence is the 2,016 + 16 tokens of
  the integration test), and batch sizes other than 1 and 4 in the logit test.
- The case of an environment that presets `NEURON_LOGICAL_NC_CONFIG` to 2: the
  run set it to 1 as well as `"logical_nc_config": 1`.
- Checkpoints other than `bigscience/bloom-560m`.
- Quantized checkpoints and the FP8 KV cache (not implemented).
- Prefix caching, chunked and segmented prefill (the segmented-attention path
  is in `src/model.py`, not tested).
- LoRA, speculative decoding (the rejection-sampler branch is not exercised),
  and non-greedy on-device sampling.
- The logits of the two competing tokens at the prompt-3 argmax divergences
  are not in the log, so this report gives no FP32, CPU BF16 and Neuron logits
  for them; it gives only the errors against FP32 above.
- The serve outputs and the 128-token completion of the long-prompt smoke are
  not checked against a reference.
- The offline `LLM(...)` example under Usage was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, but from a local copy of the pinned revision,
  with its own registration, the logit arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`) and one decode batch bucket per case.
- Dataset evaluations and performance figures: none are stated.
