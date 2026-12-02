# ERNIE 4.5 MoE (Text)

Serve an ERNIE 4.5 MoE text model (`baidu/ERNIE-4.5-21B-A3B-PT`) with vLLM on
AWS Trainium through the `vllm-neuron` plugin. The implementation is in
`src/`, and `src/README.md` describes the architecture and the per-feature
status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/ernie4_5_moe
```

The install makes `src/` importable as the `ernie4_5_moe_neuron` package and
adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`Ernie4_5_MoeForCausalLM` in every vLLM process. `vllm serve` and `LLM(...)`
then find the architecture with no other setup.

vLLM ships its own `Ernie4_5_MoeForCausalLM` (for GPUs). The install replaces
that entry of vLLM's model registry with the Neuron class in this folder. The
Neuron class differs from vLLM's class in these ways:

- It runs BF16 checkpoints only, with default RoPE only.
- It supports tensor parallelism only: no expert parallelism, no pipeline
  parallelism and no LoRA.
- It rejects `use_bias=True`, a `hidden_act` other than `silu` and quantized
  checkpoints (see Example Checkpoints).
- It does not load the multi-token prediction weights (`mtp_*`) of the
  checkpoint.
- With segmented prefill off, it needs `--max-num-batched-tokens` of at least
  `--max-model-len`, so that each prompt prefills in one step.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. It listens on port 8000, the default. The engine start
compiles the Neuron graphs (161.49 s for the server in the validation run
below). The tested setup raises the engine-start limit (600 s by default) and
the compile limit, to leave room for a slower compile. It also sets the LNC
degree in the environment, with the same value as `logical_nc_config`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600
vllm serve baidu/ERNIE-4.5-21B-A3B-PT \
    --host 127.0.0.1 \
    --revision 87db95487941cb39592ee0abca3b9155a6d19c5c \
    --tensor-parallel-size 4 \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [4096], "num_seqs_buckets": [1, 4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "baidu/ERNIE-4.5-21B-A3B-PT",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `"logical_nc_config": 2` runs the server at LNC 2, 24 GiB of HBM per rank.
  The workers log 10.31 GiB of model weights per rank at TP 4. At the
  0.32.0.1.3.0 default, LNC 1, a rank has 12 GiB of HBM, which would leave
  less than 1.7 GiB for the KV cache and the compiled graphs. LNC 1 is
  untested.
- `--tensor-parallel-size 4` at LNC 2 uses 4 of the 64 logical NeuronCores of
  a `trn2.48xlarge` (8 physical NeuronCores). ERNIE-4.5-21B-A3B has 20 Q heads
  and 4 KV heads, so each rank has 5 Q heads and 1 KV head, and the 1536-wide
  expert MLPs split into 384 columns per rank. Each rank holds all 64 experts.
- `--max-num-batched-tokens 4096` equals `--max-model-len`, so each prompt
  prefills in one step. The logits are validated for two short prompts only
  (see Testing). Accuracy at longer prompts, up to the 4,096-token model
  length, is untested.
- `num_batched_tokens_buckets` `[4096]` and `num_seqs_buckets` `[1, 4]` limit
  the compile to one prefill graph and two decode graphs. A shorter prompt
  pads to the 4,096-token prefill graph.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`
  are the tested settings. `all_greedy` makes every request greedy, whatever
  its `temperature`. Sampled decoding (without `all_greedy`) is untested.
- `--no-enable-prefix-caching`: prefix caching is untested.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="baidu/ERNIE-4.5-21B-A3B-PT",
    revision="87db95487941cb39592ee0abca3b9155a6d19c5c",
    tensor_parallel_size=4,
    dtype="bfloat16",
    max_model_len=4096,
    max_num_batched_tokens=4096,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [4096],
            "num_seqs_buckets": [1, 4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 4, LNC 2) | Not tested |

The code in this folder has run on 0.32.0.1.3.0 only. Everything outside the
tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/baidu/ERNIE-4.5-21B-A3B-PT>, revision
  `87db95487941cb39592ee0abca3b9155a6d19c5c`. The integration test pins this
  revision (set `ERNIE45_MOE_CHECKPOINT_DIR` to a local snapshot of it to skip
  the download). The checkpoint license is Apache 2.0.

Other checkpoints with the `Ernie4_5_MoeForCausalLM` architecture were not
run. The factory rejects a checkpoint that is not BF16, a quantized
checkpoint, and a config with `use_bias=True`, a RoPE type other than
`default`, or a `hidden_act` other than `silu`. The model rejects a
tensor-parallel degree that does not divide the Q heads, the dense and shared
MLP intermediate sizes or the expert intermediate size.

## Testing

Collect one contrib model for each pytest run: every contrib folder has a
`test/integration/test_model.py`, so a run over several folders needs
`--import-mode=importlib`.

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 4 at LNC 2). The HuggingFace reference runs on the host CPU in FP32 and in
BF16. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits between
runs. The test sets `logical_nc_config` to 2 itself; the tested run also set
`NEURON_LOGICAL_NC_CONFIG=2` and the two time limits of the serve command.

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    pytest contrib/models/ernie4_5_moe/test/integration/test_model.py \
    -v -s --timeout=14400
```

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, so the test fails early with an explanation when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-4096]` and
`test_model_accuracy[4-4096]` (batch 1 and batch 4, 4,096-token model length).
Each case validates 16 decoded tokens for two short prompts,
`"The color of the sky is"` and
`"A short summary of the history of the printing press:"`, with the template
tolerance map except K5: K5 0.04, K50 0.05, K1000 0.08, All 0.09, and atol
1e-5 on every key. The test asserts `result.passed`: every prompt passes its
two-way check against the tolerance map, or the aggregate sigma ratio is at
most 1.0, or the aggregate Bhattacharyya check passes. ERNIE 4.5 MoE has full
causal attention with RoPE and no sliding window, ALiBi or chunked attention,
so the test has no long-prompt case. Logit accuracy at longer prompts is
untested.

K5 is 0.04, not the template's 0.03. On trn2 at TP 4 and LNC 2, the largest
K5 error against the CPU BF16 reference, 0.0332 at batch 1 and 0.0388 at
batch 4, is at generated token 1 of the second prompt. At that token the CPU
BF16 reference is itself 0.0391 (L-inf) from FP32, while the Neuron logits are
0.0079 (batch 1) and 0.0083 (batch 4) from FP32. The largest K5 error of the
first prompt is 0.0107 (batch 1) and 0.0104 (batch 4). No token diverges in
argmax, and K50, K1000 and All are within the template bounds, so they keep
the template values. The validation report below has the numbers of the run.

The tokenizer has 100,295 base ids and the model scores 103,424, so the test
requests the logprobs of every model id and builds each row with the model's
width (`_full_vocab_generate_fn`).

### Optional: unit tests

`test/unit/` needs no Neuron hardware, no ERNIE weights and no network access:

- `test_registration_config.py`: the entry point and the registration
  contract, vLLM's `ModelRegistry` resolution, the config of the pinned
  revision (`config.json` is in `test/_ernie_moe_utils.py`), the MoE layer
  rule against the HF decoder, the factory rejections, the prefill chunking
  check, and the revision pin of the integration test.
- `test_weight_loading.py`: the weight mapping against the tensors of a tiny
  checkpoint in the hub layout and at the real geometry, the expert, router
  and Q/K weight transforms, and one MoE layer loaded at TP 4 on CPU ranks.
- `test_reference_math.py`: RMSNorm, the interleaved RoPE, the router and the
  sparse MoE block across 4 TP shards against the HF ERNIE 4.5 MoE modules,
  and the prefill KV write with padding slots (-1).
- `test_tiny_e2e.py`: a random-weight 3-layer checkpoint served through vLLM
  in CPU mode at TP 1 and TP 4 and LNC 2, with single-step and segmented
  prefill, and with the NKI CPU simulator at TP 1, with the logits checked
  against HF in FP32 and BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/ernie4_5_moe/test/unit/ -v
```

On vLLM Neuron 0.32.0.1.3.0, in CPU mode on the host CPU of the
`trn2.48xlarge` of the validation report: 29 passed, 0 failed, 0 skipped.

### Optional: module tests

This folder has no module tests. The unit tests check the components on CPU,
and the integration test checks the assembled model on device.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 4 and LNC 2: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint: [baidu/ERNIE-4.5-21B-A3B-PT](https://huggingface.co/baidu/ERNIE-4.5-21B-A3B-PT)
at revision `87db95487941cb39592ee0abca3b9155a6d19c5c`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`ERNIE45_MOE_CHECKPOINT_DIR`; the server loaded the same revision by its Hub id
with `--revision`.

The test and the server both ran at LNC 2: the workers log `Compiling at
logical NC config 2` and `Neuron HBM: 10.32 GiB used, 13.68 GiB free (trn2,
LNC 2)`, with 24.00 GiB of HBM per logical NeuronCore and 10.31 GiB of model
weights per rank. TP 4 uses 4 of the 64 logical NeuronCores of the instance
(8 physical NeuronCores). No log of the run has an `[lnc1-fallback]` warning,
and the `[1-4096]` case logs the `shard_on_block` spec of the `moe_cte`
kernel.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, in the image (the default `neuron_native` backend) | 29 passed, 0 failed, 0 skipped (151.33 s) |
| `test_model_accuracy[1-4096]` | TP 4, LNC 2, BF16, batch 1, model length 4,096, single-step prefill (`max_num_batched_tokens` 4,096), 2 prompts (6 and 11 tokens) × 16 greedy tokens, on-device greedy sampling, `TOL_MAP` K5 0.04, K50 0.05, K1000 0.08, All 0.09 | PASSED (229.261 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Aggregate σ-ratio 1.0884 > 1.0 and `agg_bc` FAIL, so neither aggregate criterion holds. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-4096]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (252.764 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence in any row. The aggregate σ-ratio 0.7762 ≤ 1.0 holds as well; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/ernie4_5_moe` (the plugin entry point registers the model; the server log names the module `ernie4_5_moe_neuron.model`) | passed (3/3 prompts): 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 3,492-token prompt (a synthetic ledger of 103 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 3,492 prompt tokens, 512 completion tokens (4,004 of the 4,096 positions), `finish_reason` `length`, 7.9 s |

The integration test took 482.92 s for both cases, including the graph
compilation and warmup of each case (173.14 s and 145.53 s in the engine
logs). It read the HuggingFace reference logits from its golden cache
(`VLLM_NEURON_GOLDEN_CACHE_DIR`), whose key covers the model, the dtype, the
prompts, the 16-token output length and the pinned revision (`golden_variant`
`rev_87db95487941`). The server extracted, compiled and warmed up its graphs
(1 prefill bucket of 4,096 tokens and the 2 decode batch buckets, 1 and 4) in
161.49 s.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its greedy completion are
`'\n# Report: Summary of Trade Records by Depot\n\n## Introductio'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.04) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2, `The color of the sky is` | PASSED | 0.0107 at token 4 | 0.0151 at token 11 | 0.0226 at token 4 | 0.0263 at token 14 | 0.0000 (none) |
| `[1-4096]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0332 at token 1 | 0.0332 at token 1 | 0.0332 at token 15 | 0.0382 at token 15 | 0.0000 (none) |
| `[4-4096]` | 1/2, `The color of the sky is` | PASSED | 0.0104 at token 5 | 0.0124 at token 11 | 0.0148 at token 12 | 0.0269 at token 14 | 0.0000 (none) |
| `[4-4096]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0388 at token 1 | 0.0388 at token 1 | 0.0388 at token 1 | 0.0388 at token 1 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed: 16 per prompt in
`[1-4096]` and 64 per prompt (16 in each of 4 batch rows) in `[4-4096]`. In
`[4-4096]` the per-row maxima above are the same in all 4 rows. Before it
compares, the validator removes a constant shift from the logits; the largest
shift was 0.022041 and 0.028077 (prompts 1 and 2) in `[1-4096]`, and 0.024261
and 0.031392 in `[4-4096]`.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). In `[1-4096]` the aggregate σ-ratio is 1.0884, above
1.0, and `agg_bc` is FAIL, so that case passed on the per-prompt two-way check
alone. In `[4-4096]` the aggregate σ-ratio, 0.7762, is also at most 1.0;
`agg_bc` is FAIL. The test asserts `result.passed` only; the per-prompt FP32
checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both cases but are
not asserted.

**K5 bound.** `TOL_MAP` has K5 0.04, looser than the template's 0.03, as the
comment in `TOL_MAP` explains; K50, K1000 and All keep the template values and
atol is 1e-5 on every key. The largest K5 error of prompt 2 is 0.0332
(`[1-4096]`) and 0.0388 (`[4-4096]`, the same in all 4 rows), both at
generated token 1. At that token the CPU BF16 reference is itself 0.0391
(L-inf) and 0.0339 (L2) from FP32, its largest L-inf error on that prompt,
while the Neuron logits are 0.0079 and 0.0083 (L-inf) and 0.0129 and 0.0126
(L2) from FP32, about 0.2x the reference's L-inf error. So most of the K5
difference at that token is the BF16 error of the reference, not of Neuron.
Prompt 1 stays under 0.03 (largest K5 0.0107 and 0.0104), and no K50, K1000
or All maximum is above the template bound. With the template's K5 of 0.03,
prompt 2 would fail its two-way check in both cases, and `[1-4096]` would
fail the test, because neither aggregate criterion holds there.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-4096]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2 | 0.0199 | 0.0246 | 1.24x | 0.0166 | 0.0216 | 1.30x |
| `[1-4096]` | 2/2 | 0.0391 | 0.0324 | 0.83x | 0.0341 | 0.0293 | 0.86x |
| `[4-4096]` | 1/2 | 0.0199 | 0.0252 | 1.27x | 0.0166 | 0.0168 | 1.01x |
| `[4-4096]` | 2/2 | 0.0391 | 0.0118 | 0.30x | 0.0341 | 0.0132 | 0.39x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.30x
(prompt 1 of `[1-4096]`, L2).

At some decode steps the Neuron error against FP32 is more than 2x the CPU
BF16 error, at tokens where the CPU BF16 error is small. In `[1-4096]`: prompt
1 at generated tokens 2, 3, 4, 7 and 14 (L-inf 2.00x to 3.53x; the largest
error is 0.0246 at token 14, against 0.0070 for CPU BF16), and prompt 2 at
token 3 (L-inf 0.0324 against 0.0131, 2.46x; L2 0.0293 against 0.0109,
2.67x) and at tokens 13 and 14 (L2 2.06x and 2.22x). In row 0 of `[4-4096]`:
prompt 1 at tokens 7 and 14 (L-inf 2.15x and 3.61x; 0.0252 at token 14).
These tokens stay within every `TOL_MAP` bound and have no argmax divergence.
The first generated token comes from the prefill graph and has the same
errors in both cases; the later tokens come from the decode graph of each
batch size and differ between the cases (prompt 2, token 3: L-inf 0.0324 at
batch 1 and 0.0072 in row 0 at batch 4). The per-token checks that the log
prints for information are `pp_tok_linf_1.5x` 0/2 in both cases, and
`pp_tok_l2_1.5x` 0/2 in `[1-4096]` and 1/2 in `[4-4096]`. The other checks
that the log prints are `pp_static_0.03` 1/2 in `[1-4096]` and 2/2 in
`[4-4096]`, `pp_static_0.05` 2/2 in both cases, and `agg_l2_1.2x`,
`agg_l2_1.5x`, `agg_linf_1.2x` and `agg_linf_1.5x` FAIL in both cases. The
test asserts none of them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. Paris is known for its iconic landmarks such as the '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return 0\n    elif n == 1:\n        re'` |

### Model configuration

The architecture class is `Ernie4_5_MoeForCausalLM` (`src/factory.py`
validates the config and selects `src/model.py`). The experts run with tensor
parallelism: every rank holds all 64 experts with 1/4 of the expert
intermediate size. There is no expert parallelism. The router weight, the
router logits and the softmax are FP32 in prefill and in decode, and the
router runs the NKI kernel in `src/kernels/ernie45_router_topk.py`.

### Exceptions

Not tested or not supported:

- **Other parallel layouts:** TP degrees other than 4 on Neuron (TP 1 runs
  only in the CPU unit tests), LNC 1 and more than one node are untested.
  Expert parallelism and pipeline parallelism are not implemented.
- **Trn3 and other plugin versions:** untested. The code in this folder has
  run on vLLM Neuron 0.32.0.1.3.0 only. Other Neuron SDK versions are
  untested.
- **Quantization and the FP8 KV cache:** quantized checkpoints are not
  supported (the factory rejects them). The FP8 KV cache is not implemented
  (the KV writes have no FP8 scales) and is untested.
- **Prefix caching, chunked and segmented prefill:** untested on device. Every
  run sets `--max-num-batched-tokens` equal to `--max-model-len`, so each
  prompt prefills in one step. The factory rejects a smaller token budget when
  segmented prefill is off. Segmented prefill runs only in the CPU unit tests.
- **Context:** the runs use a 4,096-token model length; the checkpoint allows
  131,072. The logits are validated for two short prompts (6 and 11 tokens)
  only. Logit accuracy at longer prompts is untested. The long-prompt serve
  smoke reaches 4,004 of the 4,096 positions (3,492 prompt tokens and 512
  generated tokens) and checks only the lengths and the finish reason; its
  output is not compared with a reference. Model lengths above 4,096 are
  untested.
- **Batch sizes:** the logit test runs batch 1 and batch 4 only. The serve
  smoke sends at most 3 prompts in one request, with `--max-num-seqs 4`.
- **Tolerance:** `TOL_MAP` has K5 0.04, looser than the template's 0.03 (see
  Logit validation). K50, K1000, All and the atol of 1e-5 are the template
  values.
- **Sampled (non-greedy) on-device sampling and asynchronous scheduling:**
  untested.
- **Not implemented:** LoRA, speculative decoding, `inputs_embeds` and the
  multi-token prediction (`mtp_*`) weights of the checkpoint.
- **The offline `LLM(...)` example under Usage** was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, but from a local snapshot of the pinned revision,
  with its own registration, the logit arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`, greedy on-device sampling) and one decode
  batch bucket for each case.
- **Other checkpoints** of the `Ernie4_5_MoeForCausalLM` architecture: not
  run.
- **No dataset evaluation and no performance figures.**
- The integration test packs logits with its own `_full_vocab_generate_fn`
  instead of the plugin's `create_offline_vllm_generate_fn`, because the
  model scores 103,424 ids and the tokenizer has 100,295 base ids; see the
  function's docstring. The comparison and the tolerance map are the
  plugin's.
