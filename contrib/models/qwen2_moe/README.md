# Qwen2-MoE (Text)

Serve a Qwen2-MoE text model (`Qwen/Qwen1.5-MoE-A2.7B`, architecture
`Qwen2MoeForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. Qwen1.5-MoE-A2.7B is a
mixture-of-experts model with 14.3B parameters, 2.7B of them active for each
token: 24 layers, each with multi-head attention (16 query and 16 KV heads,
QKV bias) and a sparse MoE block of 60 SwiGLU experts, routed by a softmax
top-4 router that does not renormalize, plus one shared expert scaled by a
sigmoid gate. The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the kernel paths
and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

**Checkpoint license.** The HuggingFace card of the checkpoint gives the
license as `other` and points to the checkpoint's `LICENSE` file, which is not
an open-source license. Read it before you use the weights. The code in this
folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/qwen2_moe
```

The install adds a `vllm.general_plugins` entry point (`qwen2_moe_neuron`,
`src/plugin.py`) that registers `Qwen2MoeForCausalLM` in every vLLM process, so
`vllm serve` and `LLM(...)` find it with no other setup. Uninstall
`vllm-neuron-contrib-qwen2-moe` to remove it.

vLLM 0.32.0 has its own (GPU) `Qwen2MoeForCausalLM`, and this registration
replaces that entry. Compared with vLLM's class, this implementation runs BF16
weights only, takes `input_ids` only (no `inputs_embeds`), and has no
sliding-window attention, expert parallelism, LoRA, pipeline parallelism or
speculative decoding.

### Serve with the OpenAI-compatible server

The tested configuration runs on one trn2.48xlarge at TP 8 and LNC 2, which
uses 8 of the 64 logical NeuronCores (16 physical NeuronCores). LNC 2 is needed
by the BF16 MoE kernels (`moe_cte` for prefill, `moe_block_tkg` for decode); at
LNC 1, the default of vLLM Neuron 0.32.0.1.3.0, the plugin runs a PyTorch
fallback for both, which is untested. `--host 127.0.0.1` keeps the server on
the loopback interface.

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

- `--max-num-batched-tokens` equal to `--max-model-len` prefills a prompt in
  one step. The factory rejects a smaller value unless
  `kv_segment_size_buckets` turns on segmented prefill, which is implemented
  but untested.
- The two bucket lists keep prefill to one 2048-token graph and decode to one
  4-sequence graph.
- The first start compiles the 24-layer graphs, which can take longer than
  vLLM's 600 s engine start timeout and the 600 s compile timeout of one graph.
  The tested serve run set:

  ```bash
  export VLLM_ENGINE_READY_TIMEOUT_S=7200
  export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
  export NEURON_LOGICAL_NC_CONFIG=2
  ```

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

That registration reaches vLLM's engine-core and worker processes only through
the default `fork` start method. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a
child resolves vLLM's own `Qwen2MoeForCausalLM`; use the package install in
that case.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 8, LNC 2) | Not tested |

## Example Checkpoints

- <https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B>, revision
  `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`. The tests pin this revision.

Other `Qwen2MoeForCausalLM` checkpoints, for example
`Qwen/Qwen1.5-MoE-A2.7B-Chat`, may load, but none was run. The factory rejects
non-BF16 or quantized weights (a `quantization_config`, or a `neuron_config`
`quantization` other than `bf16`), a layer without a MoE block
(`decoder_sparse_step` other than 1, or a non-empty `mlp_only_layers`),
`use_sliding_window: true`, `qkv_bias: false`, `tie_word_embeddings: true`, an
activation other than SiLU, a non-default RoPE type, and a tensor parallel size
that does not give an even number of attention heads per rank or does not
divide the KV heads, the two intermediate sizes and the vocabulary. For this
checkpoint it accepts TP 1, 2, 4 and 8.

## Testing

The integration test serves the model with the offline `LLM(...)` API at TP 8
and LNC 2 and validates the raw logits of 16 greedy tokens for two short
prompts (6 and 11 tokens) against a HuggingFace reference (an FP32 baseline and
a BF16 pass teacher-forced along the FP32 tokens). It runs `[1-2048]` (batch 1)
and `[4-2048]` (batch 4, each prompt in all four rows), both at a 2048-token
model length with single-step prefill, with the template's BF16 tolerance map.
It asserts `result.passed` of `multi_prompt_logit_validation`: every prompt
passes the two-way check against the tolerance map, or the aggregate σ-ratio
is at most 1.0, or the aggregate Bhattacharyya check passes. It needs 8 logical
NeuronCores at LNC 2:

```bash
NEURON_LOGICAL_NC_CONFIG=2 \
QWEN2_MOE_CHECKPOINT_PATH=/path/to/Qwen1.5-MoE-A2.7B \
    pytest contrib/models/qwen2_moe/test/integration/test_model.py \
    -v -s --timeout=10800
```

`QWEN2_MOE_CHECKPOINT_PATH` is a local copy of the pinned revision; without it
the test downloads that revision (about 28.6 GB). A first run computes the
HuggingFace references on the host CPU (the FP32 model alone takes about 57 GB
of host memory); set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep them for later
runs. The test raises `VLLM_ENGINE_READY_TIMEOUT_S`,
`NEURON_LIBTORCH_COMPILATION_TIMEOUT` and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`
unless they are already set.

The test registers the factory itself and fails if
`VLLM_WORKER_MULTIPROC_METHOD` is set to anything other than `fork`. It packs
the logits with its own `_full_vocab_generate_fn`, because the model scores
151936 ids and the tokenizer has 151643 base tokens. Every contrib folder has a
`test/integration/test_model.py`, so run one model folder per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint are needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen2_moe/test/unit/ -v -s --timeout=3600
```

`test_qwen2_moe_cpu.py` covers the registration (`src/plugin.py`, the
`pyproject.toml` entry point, the resolution through vLLM's `ModelRegistry`,
and vLLM's front end accepting the factory as a text generation model), the
parse of the published `config.json` and the factory checks, the full 24-layer
model on the meta device for ranks 0 and 7 of TP 8 (parameter shapes, KV spec,
and weight mappings that cover exactly the 4,659 tensors of the published
checkpoint), the expert and QKV-bias loaders at TP 8, the padded-prefill KV
write (slot -1 goes to the null block), the PyTorch router path against the HF
router and shared-expert gate, and the prefill and decode paths of the sparse
MoE block against HF `Qwen2MoeSparseMoeBlock` at TP 1.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_qwen2_moe_src`, so the folder keeps working when it is copied into an
application. `test/conftest.py` shuts down the plugin's `MPExecutor` worker
pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

All results come from one run on one `trn2.48xlarge`: the unit tests, the
integration test, then the serve command under Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The checkpoint is `Qwen/Qwen1.5-MoE-A2.7B` at revision
`1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`: the integration test read a local
snapshot through `QWEN2_MOE_CHECKPOINT_PATH`, and the server loaded it by its
Hub id with `--revision`. The workers log `Compiling at logical NC config 2`,
24.00 GiB of HBM per logical NeuronCore and 3.34 GiB of model weights per rank.
No log has an `[lnc1-fallback]` warning, and each integration case logs the
`shard_on_block` spec of the `moe_cte` kernel.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` | 40 passed, 0 failed, 0 skipped (34.70 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 2, BF16, batch 1, model length 2,048, single-step prefill, 2 prompts (6 and 11 tokens) × 16 greedy tokens | PASSED (257.523 s): 2/2 prompts within every `TOL_MAP` bound, no argmax divergence |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (358.624 s): 2/2 prompts within every `TOL_MAP` bound, no argmax divergence in any row |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/qwen2_moe` | Passed, 3 of 3 prompts: 15, 32 and 32 completion tokens |
| `vllm serve` long-prompt smoke | The same server, one 1,447-token prompt (a synthetic ledger of 46 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length`, 7.1 s |

The integration test took 617.04 s for both cases, including the graph
compilation and warmup of each case (178.85 s and 148.62 s).

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0178 at token 7 | 0.0211 at token 7 | 0.0377 at token 7 | 0.0377 at token 7 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0163 at token 8 | 0.0163 at token 8 | 0.0189 at token 8 | 0.0329 at token 8 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0247 at token 7 | 0.0264 at token 10 | 0.0400 at token 7 | 0.0428 at token 7 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0119 at token 8 | 0.0145 at token 8 | 0.0166 at token 8 | 0.0244 at token 8 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token is the generated token (0 is the
first). Every generated token passed, in all 4 rows of `[4-2048]`, whose
per-row maxima are the same in all 4 rows.

Both cases pass `result.passed` on the per-prompt two-way check. The aggregate
σ-ratio is 0.9749 in `[1-2048]` and 1.0308 in `[4-2048]`, so `[4-2048]` passes
on the per-prompt check alone; `agg_bc` is FAIL in both cases.

Error against the FP32 reference, max over the 16 generated tokens (the log
prints batch row 0, so the `[4-2048]` rows are row 0):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0292 | 0.0386 | 1.32x | 0.0475 | 0.0534 | 1.12x |
| `[1-2048]` | 2/2 | 0.0443 | 0.0248 | 0.56x | 0.1085 | 0.0910 | 0.84x |
| `[4-2048]` | 1/2 | 0.0292 | 0.0425 | 1.46x | 0.0475 | 0.0560 | 1.18x |
| `[4-2048]` | 2/2 | 0.0443 | 0.0287 | 0.65x | 0.1085 | 0.0940 | 0.87x |

`pp_max_linf_1.5x` and `pp_max_l2_1.5x` (the Neuron maximum below 1.5 × the
CPU BF16 maximum, over every batch row and generated token) are 2/2 in both
cases. The largest Neuron errors of prompt 1, at generated tokens 7 and 2, are
4.07x to 7.13x the CPU BF16 error there (L-inf 0.0060 and 0.0089, close to
FP32); those tokens stay within every `TOL_MAP` bound. Informational checks:
`pp_tok_linf_1.5x` and `pp_tok_l2_1.5x` 0/2 in `[1-2048]` and 1/2 in
`[4-2048]`; `pp_static_0.03` 1/2 in both cases; `agg_l2_1.2x`, `agg_l2_1.5x`,
`agg_linf_1.2x` and `agg_linf_1.5x` FAIL in both cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
one request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output (the whole output for the first prompt). First 60 characters of each
output, as a Python string literal:

| Prompt | Output |
|---|---|
| `The capital of France is` | `' ______.\nParis\nLondon\nBerlin\nRome\n答案:\nA'` (the whole output, 15 tokens) |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n == 0: \n        return 0\n    elif n == 1: \n       '` |

The long-prompt smoke checks only the prompt length, the completion length and
the finish reason; its output, which starts
`' The ledger above shows the trade records of a network of de'`, is not
compared with a reference.

### Exceptions

- **Parallel layouts:** only TP 8 at LNC 2 on one node ran on device. TP 1
  runs only in the CPU unit tests of the MoE block. Other TP sizes, LNC 1 and
  multi-node are untested. Expert parallelism and pipeline parallelism are not
  implemented.
- **Context:** every run used a 2,048-token model length; the checkpoint
  allows 8,192. Logits are validated only for the two short prompts (6 and 11
  tokens); accuracy at longer prompts and model lengths above 2,048 are
  untested.
- **Prefix caching, chunked and segmented prefill:** untested.
- **Batch sizes:** the logit test runs batch 1 and batch 4 only.
- **Quantization:** quantized weights are rejected. The FP8 KV cache path is in
  the code and untested.
- **Sampling and scheduling:** non-greedy on-device sampling and asynchronous
  scheduling are untested.
- **Not implemented:** LoRA, speculative decoding, sliding-window attention
  (rejected) and `inputs_embeds`.
- **Offline example:** the `LLM(...)` example under Usage was not run as
  written. The integration test uses the same parallelism, length, prefill and
  LNC arguments, with its own registration and logit-capture settings.
- **Other checkpoints, Trn3, other SDK and plugin versions:** untested.
- **No dataset evaluation and no performance figures.**
