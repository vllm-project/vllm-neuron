# OLMoE (Text)

Serve an OLMoE text model (`allenai/OLMoE-1B-7B-0924`) with vLLM on AWS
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
pip install -e contrib/models/olmoe
```

The install makes `src/` importable as the `olmoe_neuron` package and adds a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`OlmoeForCausalLM` in every vLLM process. `vllm serve` and `LLM(...)` then
find the architecture with no other setup.

vLLM ships its own `OlmoeForCausalLM` (for GPUs). The install replaces that
entry of vLLM's model registry with the Neuron class in this folder. The Neuron
class differs from vLLM's class in these ways:

- It runs BF16 checkpoints only, with default RoPE only.
- It supports tensor parallelism only: no pipeline parallelism and no LoRA.
- It rejects `clip_qkv`, `attention_bias`, `norm_topk_prob=True`, tied
  embeddings and quantized checkpoints (see Example Checkpoints).
- With segmented prefill off, it needs `--max-num-batched-tokens` of at least
  `--max-model-len`, so that each prompt prefills in one step.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. It listens on port 8000, the default. The first start
compiles the Neuron graphs, which can take longer than the vLLM default of
600 s for the engine start, so the tested setup raises both time limits. It
also sets the LNC degree in the environment, with the same value as
`logical_nc_config`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
vllm serve allenai/OLMoE-1B-7B-0924 \
    --host 127.0.0.1 \
    --revision 6d84c48581ece794365f2b8e9cfb043c68ade9c5 \
    --tensor-parallel-size 8 \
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
        "model": "allenai/OLMoE-1B-7B-0924",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `"logical_nc_config": 2` runs the server at LNC 2. The BF16 MoE kernels
  (`moe_cte` shard_on_block in prefill and `moe_block_tkg` in decode) need 2
  physical NeuronCores. At the 0.32.0.1.3.0 default, LNC 1, they take their
  PyTorch fallbacks and the log shows `[lnc1-fallback]` warnings. LNC 1 is
  untested.
- `--tensor-parallel-size 8` at LNC 2 uses 8 of the 64 logical NeuronCores of a
  `trn2.48xlarge` (16 physical NeuronCores, 24 GiB of HBM per rank). OLMoE-1B-7B
  has 16 Q heads and 16 KV heads, so each rank has 2 Q heads and 2 KV heads.
  The workers of the tested run log 1.64 GiB of model weights per rank.
- `--max-num-batched-tokens 4096` equals `--max-model-len`, so each prompt
  prefills in one step. 4,096 is `max_position_embeddings` of the checkpoint.
  The logits are validated for the two short prompts only (see
  Testing). Accuracy at longer prompts, up to the 4,096-token model length, is
  untested. The long-prompt serve smoke of the validation report runs one
  3,513-token prompt with 512 generated tokens and checks only the lengths and
  the finish reason.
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
    model="allenai/OLMoE-1B-7B-0924",
    revision="6d84c48581ece794365f2b8e9cfb043c68ade9c5",
    tensor_parallel_size=8,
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
| Trn2 | Working (TP 8, LNC 2) | Not tested |

Everything outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/allenai/OLMoE-1B-7B-0924>, revision
  `6d84c48581ece794365f2b8e9cfb043c68ade9c5`. The integration test pins this
  revision (set `OLMOE_CHECKPOINT_DIR` to a local snapshot of it to skip the
  download). The checkpoint license is Apache 2.0.

Other checkpoints with the `OlmoeForCausalLM` architecture were not run. The
factory rejects a checkpoint that is not BF16, a quantized checkpoint, and a
config with `clip_qkv`, `attention_bias`, `norm_topk_prob=True`,
`tie_word_embeddings=True`, a RoPE type other than `default`, or a
`hidden_act` other than `silu`. The model rejects a tensor-parallel degree that
does not divide the Q heads, the KV heads, the expert intermediate size or the
vocabulary.

## Testing

Collect one contrib model for each pytest run: every contrib folder has a
`test/integration/test_model.py`, so a run over several folders needs
`--import-mode=importlib`.

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 8 at LNC 2). The HuggingFace reference runs on the host CPU in FP32 and in
BF16. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits between
runs. The test sets `logical_nc_config` to 2 itself; the tested run also set
`NEURON_LOGICAL_NC_CONFIG=2` and the two time limits of the serve command.

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    pytest contrib/models/olmoe/test/integration/test_model.py \
    -v -s --timeout=14400
```

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, so the test fails early with an explanation when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-4096]` and
`test_model_accuracy[4-4096]` (batch 1 and batch 4, 4,096-token model length).
Each case validates 16 decoded tokens for two short prompts, of 6 and 11
tokens with the pinned tokenizer, with the template tolerance map (K5 0.03,
K50 0.05, K1000 0.08, All 0.09, atol 1e-5). The test asserts `result.passed`:
every prompt passes its two-way check against the tolerance map, or the
aggregate sigma ratio is at most 1.0, or the aggregate Bhattacharyya check
passes. OLMoE has full causal attention with RoPE and no sliding window, ALiBi
or chunked attention, so the test has no long-prompt case. Logit accuracy at
longer prompts is untested.

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no OLMoE weights:

- `test_olmoe_cpu.py`: the entry point and the registration contract, the
  config mapping, the factory rejections, the model at TP 8 on the meta device
  (shapes, KV spec, and weight mappings against the 3,219 tensors of the
  published checkpoint), the expert, QK-norm and router weight loaders at TP 8,
  the prefill KV write with padding slots (-1), and the router against the HF
  OLMoE router.
- `test_tiny_olmoe_e2e.py`: a random-weight tiny OLMoE checkpoint served
  through vLLM in CPU mode at TP 2 and LNC 2 (model build, `load_weights`,
  prefill, decode with the decode attention mask built for 2 KV heads per
  rank, sampling), with the logits checked against HF in FP32 and BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/olmoe/test/unit/ -v --timeout=1800
```

### Optional: module tests

This folder has no module tests. The unit tests check the components on CPU,
and the integration test checks the assembled model on device.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 8 and LNC 2: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [allenai/OLMoE-1B-7B-0924](https://huggingface.co/allenai/OLMoE-1B-7B-0924)
at revision `6d84c48581ece794365f2b8e9cfb043c68ade9c5`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`OLMOE_CHECKPOINT_DIR`; the server loaded the same revision by its Hub id with
`--revision`.

The test and the server both ran at LNC 2: the workers log `Compiling at
logical NC config 2`, 24.00 GiB of HBM per logical NeuronCore and 1.64 GiB of
model weights per rank. TP 8 uses 8 of the 64 logical NeuronCores of the
instance (16 physical NeuronCores). No log of the run has an `[lnc1-fallback]`
warning.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU (the default native route) | 29 passed, 0 failed, 0 skipped (25.24 s) |
| `test_model_accuracy[1-4096]` | TP 8, LNC 2, BF16, batch 1, model length 4,096, single-step prefill (`max_num_batched_tokens` 4,096), 2 prompts (6 and 11 tokens) × 16 greedy tokens, on-device greedy sampling | PASSED (187.952 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Aggregate σ-ratio 1.1028 > 1.0 and `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-4096]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (186.263 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound; one argmax divergence within 1 ULP (prompt 1, generated token 12, Δ 0.0625, in all 4 rows). Aggregate σ-ratio 1.0654 > 1.0 and `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/olmoe` (the plugin entry point registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 3,513-token prompt (a synthetic ledger of 132 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 3,513 prompt tokens, 512 completion tokens (4,025 of the 4,096 positions), `finish_reason` `length`, 5.4 s |

The integration test took 375.10 s for both cases, including the HuggingFace
reference (computed once, in 15.23 s, then read from the cache) and the graph
compilation and warmup of each case (136.1 s and 104.2 s in the worker logs).

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its greedy completion are
`' The ledger above is a record of the depot by depot. The led'`. Its first
400 characters and its last 200 characters repeat the two sentences
`The depot in Lisbon also had the most amount of goods, with a total of 1,948 units of goods.`
and `The depot in Lisbon also had the most amount of money, with a total of $1,948.`

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2, `The color of the sky is` | PASSED | 0.0091 at token 10 | 0.0245 at token 8 | 0.0311 at token 8 | 0.0758 at token 8 | 0.0000 (none) |
| `[1-4096]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0097 at token 8 | 0.0144 at token 9 | 0.0187 at token 5 | 0.0290 at token 5 | 0.0000 (none) |
| `[4-4096]` | 1/2, `The color of the sky is` | PASSED | 0.0088 at token 11 | 0.0248 at token 8 | 0.0314 at token 8 | 0.0767 at token 8 | 0.0625 at token 12, accepted |
| `[4-4096]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0074 at token 14 | 0.0111 at token 14 | 0.0239 at token 14 | 0.0300 at token 14 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed: 16 per prompt in
`[1-4096]` and 64 per prompt (16 in each of 4 batch rows) in `[4-4096]`. In
`[4-4096]` the per-row maxima above are the same in all 4 rows. Before it
compares, the validator removes a constant shift from the logits; the largest
shift was 0.035570 and 0.017222 (prompts 1 and 2) in `[1-4096]`, and 0.036777
and 0.017277 in `[4-4096]`.

In `[4-4096]`, at generated token 12 of prompt 1, the Neuron greedy token
differs from the CPU BF16 reference token in all 4 batch rows. The gap between
the Neuron logits of the two tokens is 0.0625, within the 1-ULP bound, so the
validator accepts the token (K5 0.0066, K50 0.0066, K1000 0.0081, All 0.0069
there) and teacher-forces the reference token for the rest of the sequence.
The log does not print the two token ids or their logits. In `[1-4096]` the
same prompt has no divergence.

The largest error, All 0.0758 (`[1-4096]`) and 0.0767 (`[4-4096]`) at
generated token 8 of prompt 1, is at the token where the CPU BF16 reference is
furthest from FP32: there its L-inf error against FP32 is 0.0772, and the
Neuron error is 0.0098 (`[1-4096]`) and 0.0096 (`[4-4096]`).

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio is 1.1028 in `[1-4096]` and
1.0654 in `[4-4096]`, both above 1.0, and `agg_bc` is FAIL in both, so neither
aggregate criterion holds. The test asserts `result.passed` only; the
per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both
cases but are not asserted.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-4096]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2 | 0.0772 | 0.0588 | 0.76x | 0.0347 | 0.0353 | 1.02x |
| `[1-4096]` | 2/2 | 0.0358 | 0.0362 | 1.01x | 0.0234 | 0.0254 | 1.09x |
| `[4-4096]` | 1/2 | 0.0772 | 0.0577 | 0.75x | 0.0347 | 0.0346 | 1.00x |
| `[4-4096]` | 2/2 | 0.0358 | 0.0356 | 0.99x | 0.0234 | 0.0237 | 1.01x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.09x.

Token by token, the Neuron error is 1.5 × the CPU BF16 error or more at some
generated tokens where the CPU BF16 error is small. The largest printed ratios
are 3.62x (L-inf) and 3.31x (L2) in `[1-4096]` (prompt 2, token 1: CPU BF16
L-inf 0.0049, Neuron 0.0179), and 4.01x and 3.84x in `[4-4096]` (prompt 2,
token 14: CPU BF16 L-inf 0.0077, Neuron 0.0308). The per-token checks that the
log prints for information are `pp_tok_linf_1.5x` 0/2 in both cases, and
`pp_tok_l2_1.5x` 0/2 in `[1-4096]` and 1/2 in `[4-4096]`. The other aggregate
checks that the log prints are `agg_l2_1.2x`, `agg_l2_1.5x` and
`agg_linf_1.2x` FAIL in both cases, and `agg_linf_1.5x` FAIL in `[1-4096]` and
PASS in `[4-4096]`. The test asserts none of them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.\n\nThe capital of the United States is Washington, D.C'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

### Model configuration

The architecture class is `OlmoeForCausalLM` (`src/factory.py` validates the
config and selects `src/model.py`). The experts run with tensor parallelism:
every rank holds all 64 experts with 1/8 of the expert intermediate size.
There is no expert parallelism. The router weight and the router logits are
FP32 in prefill and in decode.

### Exceptions

Not tested or not supported:

- **Other parallel layouts:** TP degrees other than 8 on Neuron (TP 2 runs
  only in the CPU unit tests), LNC 1 and more than one node are untested.
  Expert parallelism and pipeline parallelism are not supported.
- **Trn3 and other plugin versions:** untested. The code in this folder has
  run on vLLM Neuron 0.32.0.1.3.0 only.
- **Quantization and the FP8 KV cache:** weight quantization is not supported.
  The FP8 KV cache path is in the code and is untested.
- **Prefix caching, chunked and segmented prefill:** untested. Every run sets
  `--max-num-batched-tokens` equal to `--max-model-len`, so each prompt
  prefills in one step. The factory rejects a smaller token budget when
  segmented prefill is off.
- **Context:** the runs use the 4,096-token model length of the checkpoint.
  The logits are validated for two short prompts (6 and 11 tokens) only.
  Logit accuracy at longer prompts, up to 4,096 tokens, is untested. The
  long-prompt serve smoke reaches 4,025 of the 4,096 positions (3,513 prompt
  tokens and 512 generated tokens) and checks only the lengths and the finish
  reason; its output is not compared with a reference. A longer
  `--max-model-len` needs `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` and is untested.
- **Batch sizes:** the logit test runs batch 1 and batch 4 only. The serve
  smoke sends at most 3 prompts in one request, with `--max-num-seqs 4`.
- **LoRA, speculative decoding, sampled (non-greedy) on-device sampling and
  asynchronous scheduling:** untested.
- **The offline `LLM(...)` example under Usage** was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, but from a local snapshot of the pinned revision,
  with its own registration, the logit arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`) and one decode batch bucket for each case.
- **Other checkpoints** of the `OlmoeForCausalLM` architecture: not run.
- **No dataset evaluation and no performance figures.**
