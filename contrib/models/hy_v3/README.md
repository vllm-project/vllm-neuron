# HY-V3 (Text)

Serve a HY-V3 text model (`tencent/Hy3-preview-Base`) with vLLM on AWS
Trainium through the `vllm-neuron` plugin. The implementation is in `src/`,
and `src/README.md` describes the architecture and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/hy_v3
```

The install makes `src/` importable as the `hy_v3_neuron` package and adds a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`HYV3ForCausalLM` in every vLLM process. `vllm serve` and `LLM(...)` then
find the architecture with no other setup.

vLLM ships its own `HYV3ForCausalLM` (for GPUs). The install replaces that
entry of vLLM's model registry with the Neuron class in this folder. The Neuron
class differs from vLLM's class in these ways:

- It runs BF16 checkpoints only, with default RoPE only.
- It does not build the multi-token prediction layer of the checkpoint, so it
  has no MTP speculative decoding.
- It supports tensor parallelism with expert parallelism: no pipeline
  parallelism and no LoRA.
- It rejects quantized checkpoints, a non-sigmoid router, unnormalized top-k
  weights, tied embeddings, bias terms and more than one shared expert (see
  Example Checkpoints).
- With segmented prefill off, it needs `--max-num-batched-tokens` of at least
  `--max-model-len`, so that each prompt prefills in one step.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. It listens on port 8000, the default. The first start
loads about 598 GB of weights and compiles the Neuron graphs, which takes much
longer than the vLLM default of 600 s for the engine start, so the tested
setup raises the time limits. It also sets the LNC degree in the environment,
with the same value as `logical_nc_config`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=14400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve tencent/Hy3-preview-Base \
    --host 127.0.0.1 \
    --revision 54a62bb00a50195423bffb6b55e91aa28b6a8ce2 \
    --dtype bfloat16 \
    --tensor-parallel-size 64 \
    --enable-expert-parallel \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "tencent/Hy3-preview-Base",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `"logical_nc_config": 2` runs the server at LNC 2. The BF16 weights are
  about 598 GB. In the tested run, each of the 64 ranks logs 8.84 GiB of
  model weights and 24.00 GiB of HBM per logical NeuronCore at LNC 2. At the
  0.32.0.1.3.0 default, LNC 1, each logical NeuronCore has 12 GiB, which
  leaves little room beside the weights, and TP 128 does not divide the 64 Q
  heads. LNC 1 is untested.
- `--tensor-parallel-size 64` at LNC 2 uses all 64 logical NeuronCores of a
  `trn2.48xlarge` (128 physical NeuronCores). Hy3-preview-Base has 64 Q heads
  and 8 KV heads, so each rank has 1 Q head and 1 KV head, and each KV head is
  on 8 ranks.
- `--enable-expert-parallel` shards the 192 routed experts over the TP group
  (EP 64, the default `ep_degree` under EP): each rank holds 3 experts with
  the full expert intermediate size of 1,536. The shared expert and the dense
  layer 0 MLP use tensor parallelism.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. The logits are validated for two short prompts only
  (see Testing). Accuracy at longer prompts, up to the 2,048-token model
  length, is untested, and so is any model length above 2,048 (the
  checkpoint's `max_position_embeddings` is 262,144).
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[4]` limit the
  compile to one prefill graph and one decode graph. A shorter prompt pads to
  the 2,048-token prefill graph.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`
  are the tested settings. `all_greedy` makes every request greedy, whatever
  its `temperature`. Sampled decoding (without `all_greedy`) is untested.
- `--no-enable-prefix-caching`: prefix caching is untested.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="tencent/Hy3-preview-Base",
    revision="54a62bb00a50195423bffb6b55e91aa28b6a8ce2",
    dtype="bfloat16",
    tensor_parallel_size=64,
    enable_expert_parallel=True,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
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

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 64, EP 64, LNC 2) | Not tested |

Everything outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/tencent/Hy3-preview-Base>, revision
  `54a62bb00a50195423bffb6b55e91aa28b6a8ce2`. The integration test pins this
  revision (set `HY_V3_CHECKPOINT_PATH` to a local snapshot of it to skip the
  download). The Hugging Face model page lists the license as `other`, a
  license of the checkpoint owner; read its terms before use.

Other checkpoints with the `HYV3ForCausalLM` architecture were not run. The
factory rejects a checkpoint that is not BF16, a quantized checkpoint, and a
config with `moe_router_use_sigmoid=False`, `route_norm=False`, a
`hidden_act` other than `silu`, `tie_word_embeddings=True`,
`attention_bias=True`, `mlp_bias=True`, `num_shared_experts` other than 1, or
a RoPE type other than `default`. It also rejects a tensor-parallel degree
that does not divide the 64 Q heads, or that neither divides the 8 KV heads
nor is a multiple of them. The model rejects a degree that does not divide the
MLP intermediate sizes, and an expert-parallel degree that does not divide the
192 experts.

## Testing

Collect one contrib model for each pytest run: every contrib folder has a
`test/integration/test_model.py`, so a run over several folders needs
`--import-mode=importlib`.

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 64 with EP 64 at LNC 2). The HuggingFace reference runs on the host CPU in
FP32 and in BF16, one after the other: the FP32 model needs about 1.2 TB of
host memory. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits
between runs. The test sets `logical_nc_config` to 2 itself; the tested run
also set `NEURON_LOGICAL_NC_CONFIG=2` and the time limits of the serve
command.

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=14400 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
    pytest contrib/models/hy_v3/test/integration/test_model.py \
    -v -s --timeout=36000
```

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, so the test fails early with an explanation when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1 and batch 4, 2,048-token model length).
Each case validates 16 decoded tokens for two short prompts with the template
tolerance map (K5 0.03, K50 0.05, K1000 0.08, All 0.09, atol 1e-5). The test
asserts `result.passed`: every prompt passes its two-way check against the
tolerance map, or the aggregate sigma ratio is at most 1.0, or the aggregate
Bhattacharyya check passes. Because `result.passed` can hold on an aggregate
alone, the test then asserts the per-prompt FP32 checks `PER_PROMPT_CHECKS`
(`pp_max_linf_1.5x` and `pp_max_l2_1.5x`) for every prompt: the largest
Neuron error against the FP32 reference is below 1.5 × the largest CPU BF16
error against the FP32 reference, in L-inf and in L2. In the reported run,
`[1-2048]` passed `result.passed` on the aggregate sigma ratio and `[4-2048]`
on the two-way check of every prompt, and both cases are 2/2 on the two
per-prompt FP32 checks (see Validation report). HY-V3 has full causal
attention with RoPE and no sliding window, ALiBi or chunked attention, so the
test has no long-prompt case. Logit accuracy at longer prompts is untested.

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no HY-V3 weights:

- `test_hy_v3_cpu.py`: the entry point and the registration contract, the
  config mapping, the factory rejections, the full 80-layer model at TP 64 with
  EP 64 on the meta device (shapes, KV spec, and weight mappings against the
  checkpoint layout, which a second test checks against a checkpoint that
  transformers saves), the expert weight loaders, the prefill KV write with
  padding slots (-1), and the router against the HF HY-V3 router.
- `test_hy_v3_modules.py`: the MoE block (TP 2, TP 2 with EP 2, and two
  data-parallel replicas with EP 4 or EP 2), the dense MLP (TP 1, 2 and 4) and
  the prefill attention (TP 1, 2 and 4) in the plugin's multi-process
  executor, each against an independent reference of the HF formulas.
- `test_tiny_hy_v3_e2e.py`: a random-weight tiny HY-V3 checkpoint served
  through vLLM in CPU mode at TP 2 with EP 2 and LNC 2 (model build,
  `load_weights`, prefill, decode, sampling), with the logits checked against
  HF in FP32 and BF16, and a check that the factory stops an engine whose
  token budget would split a prompt without segmented prefill.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hy_v3/test/unit/ -v --timeout=1800
```

On the host CPU of a `trn2.48xlarge`, in the vLLM Neuron 0.32.0.1.3.0 image,
the unit tests gave 64 passed, 0 failed, 0 skipped.

### Optional: module tests

This folder has no `test/module/` tests. The unit tests check the components
on CPU, and the integration test checks the assembled model on device.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 64 with EP 64 and LNC 2: the unit
tests, the integration test, then the serve command under Usage with the
requests described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2`) | 64, with EP 64 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [tencent/Hy3-preview-Base](https://huggingface.co/tencent/Hy3-preview-Base)
at revision `54a62bb00a50195423bffb6b55e91aa28b6a8ce2`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`HY_V3_CHECKPOINT_PATH`; the server loaded the same revision by its Hub id with
`--revision`.

The test and the server both ran at LNC 2: the workers log `Compiling at
logical NC config 2`, 24.00 GiB of HBM per logical NeuronCore and 8.84 GiB of
model weights per rank. TP 64 uses all 64 logical NeuronCores of the instance
(128 physical NeuronCores). No log of the run has an `[lnc1-fallback]`
warning.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` and `VLLM_NEURON_BACKEND=neuron_native` on the host CPU | 64 passed, 0 failed, 0 skipped (28.97 s) |
| `test_model_accuracy[1-2048]` | TP 64 with EP 64, LNC 2, BF16, batch 1, model length 2,048, single-step prefill (`max_num_batched_tokens` 2,048), 2 prompts × 16 greedy tokens, on-device greedy sampling | PASSED (3202.240 s, with the HuggingFace reference). `result.passed` holds on the aggregate σ-ratio: 0.8669 ≤ 1.0. The per-prompt two-way check is 1/2: prompt 1 is over K50 (0.0542 > 0.05 at generated token 15), K1000 (0.0998 > 0.08 at token 1) and All (0.1097 > 0.09 at token 1); prompt 2 is within every `TOL_MAP` bound, with one argmax divergence within 1 ULP (generated token 7, Δ 0.0000). `agg_bc` FAIL. The asserted `PER_PROMPT_CHECKS`: `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (2062.210 s). `result.passed` holds on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound; prompt 2 has one argmax divergence within 1 ULP (generated token 7, Δ 0.0000) in all 4 rows. The aggregate σ-ratio, 0.8425 ≤ 1.0, also holds. `agg_bc` FAIL. The asserted `PER_PROMPT_CHECKS`: `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/hy_v3` (the plugin entry point registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,446-token prompt (a synthetic ledger of 53 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,446 prompt tokens, 512 completion tokens (1,958 of the 2,048 positions), `finish_reason` `length`, 28.7 s |

The integration test took 5265.34 s for both cases. The time of `[1-2048]`
includes the HuggingFace reference (FP32, then BF16, on the host CPU), which it
computed in 1212.03 s; `[4-2048]` read the reference from the cache. Each case
also includes its graph compilation and warmup (1889.81 s and 1891.77 s in the
engine logs). The server's graph compilation and warmup took 1785.67 s.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its greedy completion are
`' Here is a detailed report summarizing the ledger above, dep'`. The first
two items that it lists for the Quito depot match records 1 and 13 of the
ledger. The next two give the record number (17 and 49) in place of the day of
the record.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | FAILED | 0.0149 at token 3 | 0.0542 at token 15, over | 0.0998 at token 1, over | 0.1097 at token 1, over | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0190 at token 15 | 0.0477 at token 15 | 0.0549 at token 15 | 0.0573 at token 15 | 0.0000 at token 7, accepted |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0253 at token 14 | 0.0300 at token 14 | 0.0548 at token 1 | 0.0869 at token 1 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0207 at token 15 | 0.0398 at token 15 | 0.0494 at token 15 | 0.0494 at token 15 | 0.0000 at token 7, accepted |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). In `[1-2048]`, generated tokens 1 and 15 of prompt 1 have TopK errors
(token 1: K5 0.0063, K50 0.0279, K1000 0.0998, All 0.1097; token 15: K5
0.0127, K50 0.0542, K1000 0.0542, All 0.0542), and the other 14 tokens of
prompt 1 and all 16 tokens of prompt 2 pass. In `[4-2048]`, all 64 tokens of
each prompt (16 in each of 4 batch rows) pass, and the per-row maxima above
are the same in all 4 rows. Before it compares, the validator removes a
constant shift from the logits; the largest shift was 0.130773 and 0.253199
(prompts 1 and 2) in `[1-2048]`, and 0.270009 and 0.209929 in `[4-2048]`.

At generated token 7 of prompt 2, in both cases (in all 4 batch rows of
`[4-2048]`), the Neuron greedy token differs from the CPU BF16 reference
token. The gap between the Neuron logits of the two tokens prints as Δ
0.0000, within the 1-ULP bound, so the validator accepts the token (K5 0.0046, K50 0.0046, K1000
0.0080, All 0.0080 there in `[1-2048]`, and K5 0.0043, K50 0.0043, K1000
0.0127, All 0.0145 in `[4-2048]`) and teacher-forces the reference token for
the rest of the sequence. The log does not print the two token ids or their
logits.

The largest errors of prompt 1 in `[1-2048]`, All 0.1097 and K1000 0.0998 at
generated token 1, are at the token where the CPU BF16 reference is furthest
from FP32: there its L-inf error against FP32 is 0.1588, and the Neuron error
is 0.1606 (L2 0.1477 and 0.1898). In `[4-2048]` the All maximum of prompt 1,
0.0869, is at the same token, where the Neuron L-inf error against FP32 is
0.1741.

`[1-2048]` passed `result.passed` on the aggregate σ-ratio (0.8669 ≤ 1.0):
its two-way validation is 1/2 prompts and `agg_bc` is FAIL. `[4-2048]` passed
on the per-prompt two-way check (two-way validation 2/2 prompts); its
aggregate σ-ratio, 0.8425, is also ≤ 1.0, and `agg_bc` is FAIL. The per-prompt
FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which the test asserts
after `result.passed` (`PER_PROMPT_CHECKS`), are 2/2 in both cases, so both
cases pass both assertions of the test.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.1588 | 0.1606 | 1.01x | 0.1477 | 0.1898 | 1.29x |
| `[1-2048]` | 2/2 | 0.0690 | 0.0373 | 0.54x | 0.1271 | 0.0689 | 0.54x |
| `[4-2048]` | 1/2 | 0.1588 | 0.1741 | 1.10x | 0.1477 | 0.1834 | 1.24x |
| `[4-2048]` | 2/2 | 0.0690 | 0.0373 | 0.54x | 0.1271 | 0.0703 | 0.55x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.29x.

Token by token, in the printed rows, the Neuron error is 1.5 × the CPU BF16
error or more at one generated token in each case, where the CPU BF16 error
is small: L-inf 1.60x in `[1-2048]` (prompt 2, token 11: CPU BF16 0.0095,
Neuron 0.0152), and L-inf 2.35x and L2 1.87x in `[4-2048]` (prompt 2, token 4:
CPU BF16 L-inf 0.0114, Neuron 0.0268). The largest printed L2 ratio in
`[1-2048]` is 1.42x (prompt 1, token 0). The per-token checks that the log
prints for information are `pp_tok_linf_1.5x` 1/2 in both cases, and
`pp_tok_l2_1.5x` 2/2 in `[1-2048]` and 1/2 in `[4-2048]`. The other
aggregate checks that the log prints are `agg_l2_1.2x` FAIL, and
`agg_l2_1.5x`, `agg_linf_1.2x` and `agg_linf_1.5x` PASS, in both cases. The
test asserts none of these per-token and aggregate checks.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.\nThe capital of France is Paris.\nThe capital of Franc'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

After ` Paris.`, the first output repeats the line `The capital of France is
Paris.` four times, to the end of its 32 tokens.

### Model configuration

The architecture class is `HYV3ForCausalLM` (`src/factory.py` validates the
config and selects `src/model.py`). Layer 0 has a dense MLP, and layers 1 to
79 have a MoE block: a sigmoid router in FP32 with an expert bias that affects
only the expert selection, 192 routed experts (top 8, renormalized weights
scaled by 2.826) and one shared expert. The routed experts use expert
parallelism over the TP group. The checkpoint's multi-token prediction layer
(layer 80) is not loaded.

### Exceptions

Not tested or not supported:

- **Other parallel layouts:** TP degrees other than 64, other EP degrees,
  LNC 1, data parallelism and more than one node are untested on device.
  Other TP and EP degrees, and the data-parallel expert path, run only in the
  CPU unit tests. Pipeline parallelism is not supported.
- **Trn3 and other plugin versions:** untested. The code in this folder has
  run on vLLM Neuron 0.32.0.1.3.0 only.
- **Quantization and the FP8 KV cache:** weight quantization is not supported.
  The FP8 KV cache path is in the code and is untested.
- **Prefix caching, chunked and segmented prefill:** untested. Every run sets
  `--max-num-batched-tokens` equal to `--max-model-len`, so each prompt
  prefills in one step. The factory rejects a smaller token budget when
  segmented prefill is off.
- **Context:** the runs use a 2,048-token model length. The logits are
  validated for two short prompts only. Logit accuracy at longer prompts, up
  to 2,048 tokens, is untested, and so is any model length above 2,048, up to
  the 262,144 tokens of `max_position_embeddings`. The long-prompt serve smoke
  reaches 1,958 of the 2,048 positions (1,446 prompt tokens and 512 generated
  tokens) and checks only the lengths and the finish reason; its output is not
  compared with a reference.
- **Batch sizes:** the logit test runs batch 1 and batch 4 only. The serve
  smoke sends at most 3 prompts in one request, with `--max-num-seqs 4`.
- **Multi-token prediction:** the checkpoint's MTP layer is not built, so MTP
  speculative decoding is not supported.
- **LoRA:** not supported.
- **Other speculative decoding, sampled (non-greedy) on-device sampling and
  asynchronous scheduling:** untested.
- **The offline `LLM(...)` example under Usage** was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, but from a local snapshot of the pinned revision,
  with its own registration, the logit arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`) and one decode batch bucket for each case.
- **Other checkpoints** of the `HYV3ForCausalLM` architecture: not run.
- **No dataset evaluation and no performance figures.**
