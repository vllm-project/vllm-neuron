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

vLLM ships its own (GPU) `OlmoeForCausalLM`, and the install replaces that
registry entry with the Neuron class. The Neuron class runs BF16 checkpoints
with default RoPE only and supports tensor parallelism only (no pipeline
parallelism, no LoRA); Example Checkpoints lists the configs it rejects. With
segmented prefill off, it needs `--max-num-batched-tokens` of at least
`--max-model-len`, so that each prompt prefills in one step.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host; it listens on port 8000. The first start compiles the
Neuron graphs, which can take longer than vLLM's 600 s engine-start default,
so the tested setup raises both time limits:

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

- `"logical_nc_config": 2`, with the same value in `NEURON_LOGICAL_NC_CONFIG`,
  runs the server at LNC 2. The BF16 MoE kernels (`moe_cte` shard_on_block in
  prefill, `moe_block_tkg` in decode) need 2 physical NeuronCores. At LNC 1,
  the 0.32.0.1.3.0 default, they take their PyTorch fallbacks and the log shows
  `[lnc1-fallback]` warnings. LNC 1 is untested.
- TP 8 at LNC 2 uses 8 of the 64 logical NeuronCores of a `trn2.48xlarge`
  (16 physical NeuronCores); each rank holds 2 of the 16 Q heads and 2 of the
  16 KV heads.
- `--max-num-batched-tokens 4096` equals `--max-model-len`, the checkpoint's
  `max_position_embeddings`, so each prompt prefills in one step. The two
  bucket lists limit the compile to one prefill graph and two decode graphs; a
  shorter prompt pads to the 4,096-token prefill graph.
- `all_greedy` makes every request greedy, whatever its `temperature`.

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

## Example Checkpoints

- <https://huggingface.co/allenai/OLMoE-1B-7B-0924>, revision
  `6d84c48581ece794365f2b8e9cfb043c68ade9c5` (Apache 2.0), the only checkpoint
  with recorded runs. The integration test pins this revision; set
  `OLMOE_CHECKPOINT_DIR` to a local snapshot of it to skip the download.

The factory rejects a checkpoint that is not BF16 or is quantized, and a config
with `clip_qkv`, `attention_bias`, `norm_topk_prob=True`,
`tie_word_embeddings=True`, a RoPE type other than `default`, or a
`hidden_act` other than `silu`. The model rejects a tensor-parallel degree that
does not divide the Q heads, the KV heads, the expert intermediate size or the
vocabulary.

## Testing

The integration test serves the model through vLLM on Neuron and validates its
logits against a HuggingFace reference, computed on the host CPU in FP32 and in
BF16 (set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep it between runs). It needs one
`trn2.48xlarge`. The test sets `logical_nc_config` to 2 itself; the tested run
also set the environment of the serve command:

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    pytest contrib/models/olmoe/test/integration/test_model.py \
    -v -s --timeout=14400
```

The test has two cases, `test_model_accuracy[1-4096]` and
`test_model_accuracy[4-4096]` (batch 1 and batch 4, 4,096-token model length).
Each validates 16 decoded tokens for two short prompts, of 6 and 11 tokens with
the pinned tokenizer, with the template tolerance map (K5 0.03, K50 0.05, K1000
0.08, All 0.09, atol 1e-5). It asserts `result.passed`: every prompt passes its
two-way check, or the aggregate sigma ratio is at most 1.0, or the aggregate
Bhattacharyya check passes. OLMoE has full causal attention with RoPE and no
sliding window, ALiBi or chunked attention, so the test has no long-prompt
case; logit accuracy at longer prompts is untested.

The test does not need the `pip install`: it registers the factory itself, and
vLLM's engine-core and worker processes inherit the registration through the
default `fork` start method (the test fails early under another
`VLLM_WORKER_MULTIPROC_METHOD`). Every contrib folder has a
`test/integration/test_model.py`, so run one model folder per pytest
invocation, or pass `--import-mode=importlib`.

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no OLMoE weights. The folder has no
module tests: the unit tests check the components on CPU, and the integration
test checks the assembled model on device.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/olmoe/test/unit/ -v --timeout=1800
```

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

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

All results come from one run on one `trn2.48xlarge` at TP 8 and LNC 2: the
unit tests, the integration test, then the serve command under Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The checkpoint is `allenai/OLMoE-1B-7B-0924` at the pinned revision: the
integration test read a local snapshot through `OLMOE_CHECKPOINT_DIR`, and the
server loaded it by its Hub id with `--revision`. The workers log `Compiling at
logical NC config 2`, 24.00 GiB of HBM per logical NeuronCore and 1.64 GiB of
model weights per rank. No log has an `[lnc1-fallback]` warning.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` | 29 passed, 0 failed, 0 skipped (25.24 s) |
| `test_model_accuracy[1-4096]` | TP 8, LNC 2, BF16, batch 1, model length 4,096, single-step prefill, 2 prompts (6 and 11 tokens) × 16 greedy tokens | PASSED (187.952 s): 2/2 prompts within every `TOL_MAP` bound, no argmax divergence |
| `test_model_accuracy[4-4096]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (186.263 s): 2/2 prompts within every `TOL_MAP` bound; one argmax divergence within 1 ULP (prompt 1, generated token 12, Δ 0.0625, in all 4 rows) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/olmoe` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, one 3,513-token prompt (a synthetic ledger of 132 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 512 completion tokens (4,025 of the 4,096 positions), `finish_reason` `length`, 5.4 s |

The two cases took 375.10 s together, including the HuggingFace reference
(15.23 s, computed once) and the compilation and warmup of each case (136.1 s
and 104.2 s).

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2, `The color of the sky is` | PASSED | 0.0091 at token 10 | 0.0245 at token 8 | 0.0311 at token 8 | 0.0758 at token 8 | 0.0000 (none) |
| `[1-4096]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0097 at token 8 | 0.0144 at token 9 | 0.0187 at token 5 | 0.0290 at token 5 | 0.0000 (none) |
| `[4-4096]` | 1/2, `The color of the sky is` | PASSED | 0.0088 at token 11 | 0.0248 at token 8 | 0.0314 at token 8 | 0.0767 at token 8 | 0.0625 at token 12, accepted |
| `[4-4096]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0074 at token 14 | 0.0111 at token 14 | 0.0239 at token 14 | 0.0300 at token 14 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token is the generated token (0 is the
first). Every generated token passed, and the per-row maxima of `[4-4096]` are
the same in all 4 rows. At generated token 12 of prompt 1 in `[4-4096]` the
Neuron greedy token differs from the reference token in all 4 rows; the gap
between the Neuron logits of the two tokens is 0.0625, within 1 ULP, so the
validator accepts it (K5 0.0066, K50 0.0066, K1000 0.0081, All 0.0069 there)
and teacher-forces the reference token.

The largest error, All 0.0758 (`[1-4096]`) and 0.0767 (`[4-4096]`) at
generated token 8 of prompt 1, is where the CPU BF16 reference is furthest from
FP32 (L-inf 0.0772); the Neuron error against FP32 there is 0.0098 and 0.0096.

Error against the FP32 reference, max over the 16 generated tokens (the log
prints batch row 0):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2 | 0.0772 | 0.0588 | 0.76x | 0.0347 | 0.0353 | 1.02x |
| `[1-4096]` | 2/2 | 0.0358 | 0.0362 | 1.01x | 0.0234 | 0.0254 | 1.09x |
| `[4-4096]` | 1/2 | 0.0772 | 0.0577 | 0.75x | 0.0347 | 0.0346 | 1.00x |
| `[4-4096]` | 2/2 | 0.0358 | 0.0356 | 0.99x | 0.0234 | 0.0237 | 1.01x |

Both cases pass `result.passed` on the per-prompt two-way check; the aggregate
σ-ratio is 1.1028 (`[1-4096]`) and 1.0654 (`[4-4096]`), above 1.0, and
`agg_bc` is FAIL in both. Informational checks (not asserted), `[1-4096]` /
`[4-4096]`: `pp_max_linf_1.5x` and `pp_max_l2_1.5x` 2/2 / 2/2;
`pp_tok_linf_1.5x` 0/2 / 0/2 and `pp_tok_l2_1.5x` 0/2 / 1/2 (at some tokens
where the CPU BF16 error is small, the Neuron error is 1.5 times it or more);
`agg_l2_1.2x`, `agg_l2_1.5x` and `agg_linf_1.2x` FAIL / FAIL; `agg_linf_1.5x`
FAIL / PASS.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
one request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output. First 60 characters of each output, as a Python string literal:

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.\n\nThe capital of the United States is Washington, D.C'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

The long-prompt smoke checks only the prompt length, the completion length and
the finish reason; its output, which starts
`' The ledger above is a record of the depot by depot. The led'`, is not
compared with a reference.

### Model configuration

The architecture class is `OlmoeForCausalLM` (`src/factory.py` validates the
config and selects `src/model.py`). The experts run with tensor parallelism:
every rank holds all 64 experts with 1/8 of the expert intermediate size.
There is no expert parallelism. The router weight and the router logits are
FP32 in prefill and in decode.

### Exceptions

- **Parallel layouts:** only TP 8 at LNC 2 on one node ran on device. TP 2
  runs only in the CPU unit tests. Other TP degrees, LNC 1 and multi-node are
  untested. Expert parallelism and pipeline parallelism are not supported.
- **Context:** every run used the checkpoint's 4,096-token model length, and
  logits are validated only for the two short prompts (6 and 11 tokens);
  accuracy at longer prompts is untested. The long-prompt serve smoke checks
  only the lengths and the finish reason. A longer `--max-model-len` needs
  `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` and is untested.
- **Batch sizes:** the logit test runs batch 1 and batch 4 only. The serve
  smoke sends at most 3 prompts in one request, with `--max-num-seqs 4`.
- **Quantization:** quantized weights are rejected. The FP8 KV cache path is in
  the code and untested.
- **Untested features:** prefix caching, chunked and segmented prefill,
  non-greedy on-device sampling, asynchronous scheduling, LoRA and speculative
  decoding.
- **Offline example:** the `LLM(...)` example under Usage was not run as
  written. The integration test uses the same parallelism, length, prefill and
  LNC arguments, with its own registration and logit-capture settings.
- **Other checkpoints, Trn3 and other plugin versions:** untested.
- **No dataset evaluation and no performance figures.**
