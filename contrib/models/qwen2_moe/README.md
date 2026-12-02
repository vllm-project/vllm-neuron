# Contrib Model: Qwen1.5-MoE-A2.7B (Text)

[Qwen1.5-MoE-A2.7B](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B) is a
mixture-of-experts decoder-only language model with 14.3B parameters, of which
2.7B are active for each token: 24 layers, hidden size 2048, multi-head
attention with 16 query heads and 16 KV heads (head_dim 128) and a QKV bias,
RoPE (theta 1,000,000), RMSNorm, and a sparse MoE block in every layer. The
MoE block has 60 routed experts (SwiGLU, intermediate size 1408) with a softmax
top-4 router that does not renormalize the top-4 weights, plus one shared
expert (SwiGLU, intermediate size 5632) scaled by a sigmoid gate. The
vocabulary has 151936 ids, with an untied LM head. This folder serves the
checkpoint (architecture `Qwen2MoeForCausalLM`) with vLLM on AWS Trainium2
through the `vllm-neuron` plugin, in BF16 with tensor parallelism. The
implementation is in `src/`, and [src/README.md](src/README.md) describes the
architecture, the kernel paths and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

**Checkpoint license.** The HuggingFace card of the checkpoint gives the
license as `other` and points to the `LICENSE` file of the checkpoint. It is
not an open-source license. Read it before you use the weights. The code in
this folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/qwen2_moe
```

The install adds a `vllm.general_plugins` entry point (`qwen2_moe_neuron`)
that registers `Qwen2MoeForCausalLM` in every vLLM process (the front end, the
engine core and each Neuron worker), so `vllm serve` and `LLM(...)` with tensor
parallelism find it with no other setup. `pip uninstall
vllm-neuron-contrib-qwen2-moe` removes it.

vLLM 0.32.0 registers `Qwen2MoeForCausalLM` itself (its GPU implementation in
`vllm/model_executor/models/qwen2_moe.py`). While this package is installed,
its registration replaces that entry for the architecture string. Compared
with vLLM's class, this implementation runs BF16 weights only (the factory
rejects quantized checkpoints), takes `input_ids` only (no `inputs_embeds`),
has no sliding-window attention (the factory rejects
`use_sliding_window: true`), no expert parallelism, no LoRA, no pipeline
parallelism and no speculative decoding.

### Serve with the OpenAI-compatible server

The configuration below runs on one trn2.48xlarge node at TP 8 and LNC 2
(`"logical_nc_config": 2`; the default of vLLM Neuron 0.32.0.1.3.0 is LNC 1).
At LNC 2 a trn2.48xlarge has 64 logical NeuronCores, each of two physical
NeuronCores with 24 GiB of HBM, so TP 8 uses 8 of the 64 logical NeuronCores
(16 physical NeuronCores). The workers of the validation run log 3.34 GiB of
model weights per rank. LNC 2 is set because the BF16 kernels of the MoE
prefill (`moe_cte`) and of the MoE decode block (`moe_block_tkg`) need two
cores; at LNC 1 the plugin runs a PyTorch fallback for both, and that setup is
untested. These are the flags of the serve smoke in the validation report:

```bash
vllm serve Qwen/Qwen1.5-MoE-A2.7B \
    --revision 1a758c50ecb6350748b9ce0a99d2352fd9fc11c9 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--max-model-len 2048` is the model length of the integration test. It is
  below the checkpoint's `max_position_embeddings` (8192), so no
  `VLLM_ALLOW_LONG_MAX_MODEL_LEN` is needed. Model lengths above 2048 are
  untested. The logits are validated only for the two short prompts of the
  integration test; accuracy at longer prompts is untested.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so a prompt
  prefills in one step. The factory refuses a smaller value unless
  `kv_segment_size_buckets` turns on segmented prefill, because without it the
  prefill attention of a later step would not read the earlier tokens of the
  prompt. Segmented prefill is implemented but untested.
- `num_batched_tokens_buckets` `[2048]` keeps prefill to one 2048-token graph,
  and `num_seqs_buckets` `[4]` keeps decode to one 4-sequence graph.
- Prefix caching and asynchronous scheduling are off in every tested run.
- The first start compiles the 24-layer graphs, which can take longer than
  vLLM's 600 s engine start timeout. Raise it with
  `VLLM_ENGINE_READY_TIMEOUT_S=7200`, and the 600 s compile timeout of one
  graph with `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`. The serve smoke of
  the validation report sets both, and `NEURON_LOGICAL_NC_CONFIG=2` to the
  same degree as `logical_nc_config`.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen1.5-MoE-A2.7B",
        "prompt": "The color of the sky is",
        "max_tokens": 32
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen1.5-MoE-A2.7B",
    revision="1a758c50ecb6350748b9ce0a99d2352fd9fc11c9",
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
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

Without the install, register the factory from your own script before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)), as
`test/integration/test_model.py` does:

```python
from vllm import ModelRegistry

# Your copy of contrib/models/qwen2_moe/src/, under whatever name you gave it.
from your_package.factory import Qwen2MoeForCausalLM

ModelRegistry.register_model("Qwen2MoeForCausalLM", Qwen2MoeForCausalLM)
```

That registration reaches vLLM's engine-core and worker processes only
because the offline path starts them with the `fork` start method, the default
for a Python script. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a child
re-imports from scratch and resolves vLLM's own `Qwen2MoeForCausalLM` entry;
use the package install in that case.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

The matrix is keyed on the Neuron SDK of the container and the vLLM Neuron
plugin version it ran.

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 8, LNC 2) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B>, revision
  `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`. The tests pin this revision.

Other `Qwen2MoeForCausalLM` (`model_type: qwen2_moe`) checkpoints, for example
`Qwen/Qwen1.5-MoE-A2.7B-Chat`, may load, but none was tested. The factory
rejects a non-BF16 checkpoint, a checkpoint with a `quantization_config`, a
`neuron_config` `quantization` other than `bf16`, a layer without a MoE block
(`decoder_sparse_step` other than 1, or a non-empty `mlp_only_layers`),
`use_sliding_window: true`, `qkv_bias: false`, `tie_word_embeddings: true`, an
activation other than SiLU, and a RoPE type other than the default. It also
rejects a tensor parallel size that does not split the attention heads into
an even count per rank, or that does not divide the KV heads, the expert and
shared-expert intermediate sizes and the vocabulary. For this checkpoint it
accepts TP 1, 2, 4 and 8.

## Testing

The tests read the checkpoint from `QWEN2_MOE_CHECKPOINT_PATH`, a local copy
of the pinned revision. Without it, the integration test downloads the pinned
revision (about 28.6 GB) from the HuggingFace hub. The unit tests need no
checkpoint.

Every contrib folder has a `test/integration/test_model.py`, so run one model
folder per pytest invocation, or pass `--import-mode=importlib`.

### Integration test

Serves the model through vLLM on Neuron at TP 8 and LNC 2 on one node, with
the offline `LLM(...)` API, and validates the raw logits of 16 decoded tokens
for 2 short prompts (`"The color of the sky is"` and `"A short summary of the
history of the printing press:"`, 6 and 11 tokens) against a HuggingFace
reference (an FP32 baseline and a BF16 pass teacher-forced along the FP32
tokens). It runs two cases, `[1-2048]` (batch 1) and `[4-2048]` (batch 4, four
copies of each prompt), both at a 2048-token model length with a 2048-token
prefill bucket; each prompt prefills in one step. The checkpoint has full
causal attention on every layer (`use_sliding_window: false`, no chunked or
local attention and no ALiBi), so the test has no long-prompt case. The
tolerance map is the bf16 dense-golden map of the template (atol 1e-5 on every
key; rtol top-5 0.03, top-50 0.05, top-1000 0.08, all 0.09), and the argmax
divergence bound is the validator's default of 1 BF16 ULP. The test asserts
`result.passed` of `multi_prompt_logit_validation`: every prompt passes the
two-way check against the tolerance map, or the aggregate σ-ratio is at most
1.0, or the aggregate Bhattacharyya check passes. It needs 8 logical
NeuronCores at LNC 2, which are 16 physical NeuronCores:

```bash
NEURON_LOGICAL_NC_CONFIG=2 \
QWEN2_MOE_CHECKPOINT_PATH=/path/to/Qwen1.5-MoE-A2.7B \
    pytest contrib/models/qwen2_moe/test/integration/test_model.py \
    -v -s --timeout=10800
```

A first run computes the HuggingFace references on the host CPU (the FP32
model alone takes about 57 GB of host memory) and compiles the TP 8 graphs.
The test raises `VLLM_ENGINE_READY_TIMEOUT_S`,
`NEURON_LIBTORCH_COMPILATION_TIMEOUT` and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`
unless they are already set. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the
references for later runs.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint are needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen2_moe/test/unit/ -v -s --timeout=3600
```

`test_qwen2_moe_cpu.py` covers the registration contract (`src/plugin.py`,
the `pyproject.toml` entry point, the resolution of the architecture
through vLLM's `ModelRegistry`, and the check that vLLM's front end accepts
the factory as a text generation model), the parse of the published `config.json`
and the factory checks, the full 24-layer model built on the meta device for
ranks 0 and 7 of TP 8 (parameter shapes, KV spec, and weight mappings that
cover exactly the 4,659 tensors of the published checkpoint), the expert
loaders (the shards of the 8 ranks of TP 8 rebuild the expert tensors), the
QKV-bias loader (the bias of each rank of TP 8 lines up with its columns of
the fused QKV weight, with 16 and with 4 KV heads), the padded-prefill KV
write (slot -1 goes to the null block), the PyTorch router path against the HF
router and shared-expert gate, and the prefill and decode paths of the sparse
MoE block against HF `Qwen2MoeSparseMoeBlock` at TP 1.

The CPU run on vLLM Neuron 0.32.0.1.3.0 gives 40 passed, 0 failed, 0
skipped.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_qwen2_moe_src`, so the folder keeps working when it is copied into
an application. `test/conftest.py` shuts down the plugin's `MPExecutor`
worker pool at the end of the session.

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

Checkpoint: [Qwen/Qwen1.5-MoE-A2.7B](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B)
at revision `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`QWEN2_MOE_CHECKPOINT_PATH`; the server loaded the same revision by its Hub id
with `--revision`.

The test and the server both ran at LNC 2: the workers log `Compiling at
logical NC config 2`, 24.00 GiB of HBM per logical NeuronCore and 3.34 GiB of
model weights per rank. TP 8 uses 8 of the 64 logical NeuronCores of the
instance (16 physical NeuronCores). No log of the run has an `[lnc1-fallback]`
warning, and each integration case logs the `shard_on_block` spec of the
`moe_cte` kernel.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, in the image (the default native route) | 40 passed, 0 failed, 0 skipped (34.70 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 2, BF16, batch 1, model length 2,048, single-step prefill (`max_num_batched_tokens` 2,048), 2 prompts (6 and 11 tokens) × 16 greedy tokens, on-device greedy sampling | PASSED (257.523 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. The aggregate σ-ratio 0.9749 ≤ 1.0 holds as well; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (358.624 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence in any row. Aggregate σ-ratio 1.0308 > 1.0 and `agg_bc` FAIL, so neither aggregate criterion holds. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/qwen2_moe` (the plugin entry point registers the model) | passed (3/3 prompts): 15, 32 and 32 completion tokens (the first output ends before `max_tokens`). One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output, the whole output for the first prompt |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,447-token prompt (a synthetic ledger of 46 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length`, 7.1 s |

The integration test took 617.04 s for both cases, including the graph
compilation and warmup of each case (178.85 s and 148.62 s in the worker
logs). It read the HuggingFace reference logits from its golden cache
(`VLLM_NEURON_GOLDEN_CACHE_DIR`), whose key covers the model, the dtype, the
prompts, the 16-token output length and the pinned revision (`golden_variant`
`rev_1a758c50ecb6`).

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its greedy completion are
`' The ledger above shows the trade records of a network of de'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0178 at token 7 | 0.0211 at token 7 | 0.0377 at token 7 | 0.0377 at token 7 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0163 at token 8 | 0.0163 at token 8 | 0.0189 at token 8 | 0.0329 at token 8 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0247 at token 7 | 0.0264 at token 10 | 0.0400 at token 7 | 0.0428 at token 7 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0119 at token 8 | 0.0145 at token 8 | 0.0166 at token 8 | 0.0244 at token 8 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed: 16 per prompt in
`[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in `[4-2048]`. In
`[4-2048]` the per-row maxima above are the same in all 4 rows. Before it
compares, the validator removes a constant shift from the logits; the largest
shift was 0.095087 and 0.106353 (prompts 1 and 2) in `[1-2048]`, and 0.095087
and 0.088526 in `[4-2048]`.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). In `[1-2048]` the aggregate σ-ratio, 0.9749, is also
at most 1.0. In `[4-2048]` it is 1.0308, above 1.0, so that case passed on the
per-prompt two-way check alone. `agg_bc` is FAIL in both cases. The test
asserts `result.passed` only; the per-prompt FP32 checks `pp_max_linf_1.5x`
and `pp_max_l2_1.5x` are 2/2 in both cases but are not asserted.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0292 | 0.0386 | 1.32x | 0.0475 | 0.0534 | 1.12x |
| `[1-2048]` | 2/2 | 0.0443 | 0.0248 | 0.56x | 0.1085 | 0.0910 | 0.84x |
| `[4-2048]` | 1/2 | 0.0292 | 0.0425 | 1.46x | 0.0475 | 0.0560 | 1.18x |
| `[4-2048]` | 2/2 | 0.0443 | 0.0287 | 0.65x | 0.1085 | 0.0940 | 0.87x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.46x
(prompt 1 of `[4-2048]`, L-inf).

The largest errors of prompt 1 are at generated tokens 7 and 2, where the CPU
BF16 reference is close to FP32 (L-inf 0.0060 and 0.0089). There the Neuron
L-inf error is 0.0386 and 0.0364 in `[1-2048]` and 0.0425 and 0.0364 in
`[4-2048]`, 4.07x to 7.13x the CPU BF16 error. Those tokens stay within every
`TOL_MAP` bound and have no argmax divergence. The largest error of prompt 2,
at generated token 8, is where the CPU BF16 reference is furthest from FP32
(L-inf 0.0443); the Neuron error there is 0.0248 (`[1-2048]`) and 0.0287
(`[4-2048]`). The per-token checks that the log prints for information are
`pp_tok_linf_1.5x` and `pp_tok_l2_1.5x` 0/2 in `[1-2048]` and 1/2 in
`[4-2048]`. The other checks that the log prints are `pp_static_0.03` 1/2 in
both cases, and `agg_l2_1.2x`, `agg_l2_1.5x`, `agg_linf_1.2x` and
`agg_linf_1.5x` FAIL in both cases. The test asserts none of them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' ______.\nParis\nLondon\nBerlin\nRome\n答案:\nA'` (the whole output, 15 tokens) |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n == 0: \n        return 0\n    elif n == 1: \n       '` |

### Exceptions

Not tested or not supported:

- **Other parallel layouts:** TP degrees other than 8 on Neuron (TP 1 runs
  only in the CPU unit tests of the MoE block), LNC 1 and more than one node
  are untested. Expert parallelism and pipeline parallelism are not
  implemented.
- **Trn3 and other plugin versions:** untested. The code in this folder has
  run on vLLM Neuron 0.32.0.1.3.0 only. Other Neuron SDK versions are
  untested.
- **Quantization and the FP8 KV cache:** quantized weights are not supported
  (the factory rejects them). The FP8 KV cache path is in the code and is
  untested.
- **Prefix caching, chunked and segmented prefill:** untested. Every run sets
  `--max-num-batched-tokens` equal to `--max-model-len`, so each prompt
  prefills in one step. The factory rejects a smaller token budget unless
  `kv_segment_size_buckets` turns on segmented prefill, which is implemented
  but untested.
- **Context:** the runs use a 2,048-token model length; the checkpoint allows
  8,192. The logits are validated for two short prompts (6 and 11 tokens)
  only. Logit accuracy at longer prompts is untested. The long-prompt serve
  smoke reaches 1,959 of the 2,048 positions (1,447 prompt tokens and 512
  generated tokens) and checks only the lengths and the finish reason; its
  output is not compared with a reference. Model lengths above 2,048 are
  untested.
- **Batch sizes:** the logit test runs batch 1 and batch 4 only. The serve
  smoke sends at most 3 prompts in one request, with `--max-num-seqs 4`.
- **Sampled (non-greedy) on-device sampling and asynchronous scheduling:**
  untested.
- **Not implemented:** LoRA, speculative decoding, sliding-window attention
  (the factory rejects `use_sliding_window: true`) and `inputs_embeds`.
- **The offline `LLM(...)` example under Usage** was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, but from a local snapshot of the pinned revision,
  with its own registration, the logit arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`, greedy on-device sampling) and one decode
  batch bucket for each case.
- **Other checkpoints** of the `Qwen2MoeForCausalLM` architecture, for example
  `Qwen/Qwen1.5-MoE-A2.7B-Chat`: not run.
- **No dataset evaluation and no performance figures.**
- The integration test packs logits with its own `_full_vocab_generate_fn`
  instead of the plugin's `create_offline_vllm_generate_fn`, because the
  model scores 151936 ids and the tokenizer has 151643 base tokens; see the
  function's docstring. The comparison and the tolerance map are the
  plugin's.
