# Qwen3-MoE (Text)

Serve a Qwen3-MoE text model (`Qwen/Qwen3-30B-A3B`, architecture
`Qwen3MoeForCausalLM`) with vLLM on AWS Trainium through the `vllm-neuron`
plugin, in BF16 with tensor and expert parallelism. Qwen3-30B-A3B is a sparse
mixture-of-experts model with 30.5B parameters, about 3.3B of them active for
each token: 48 layers, each with grouped-query attention (32 query heads, 4 KV
heads, per-head Q/K RMSNorm before the RoPE) and a sparse MoE block of 128
SiLU-gated experts with a softmax top-8 router. The implementation is in
`src/`, and [src/README.md](src/README.md) describes the architecture, the
kernel paths and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

The checkpoint and the code in this folder are licensed under Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/qwen3_moe
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Qwen3MoeForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. Uninstall
`vllm-neuron-contrib-qwen3-moe` to remove it.

vLLM 0.32.0 has its own (GPU) `Qwen3MoeForCausalLM`, and this registration
replaces that entry. Compared with vLLM's class, this implementation runs BF16
weights only, takes `input_ids` only (no `inputs_embeds`), requires
`norm_topk_prob: true`, runs expert parallelism only over the whole
tensor-parallel group, and has no LoRA, pipeline parallelism, data parallelism
or speculative decoding.

### Serve with the OpenAI-compatible server

The tested configuration runs on one trn2.48xlarge at TP 16 with expert
parallelism over the same 16 ranks (8 complete experts per rank) and at LNC 2,
which uses 16 of the 64 logical NeuronCores (32 physical NeuronCores). LNC 2 is
needed by the BF16 MoE kernels (`moe_cte` for prefill, `moe_block_tkg` for
decode); at LNC 1, the default of vLLM Neuron 0.32.0.1.3.0, the plugin runs a
PyTorch fallback for both, which is untested. `--host 127.0.0.1` keeps the
server on the loopback interface.

```bash
vllm serve Qwen/Qwen3-30B-A3B \
    --revision ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --enable-expert-parallel \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- Without `--enable-expert-parallel`, each rank holds all 128 experts with a
  48-column shard of the expert intermediate dimension, below the 128-column
  minimum of the prefill MoE kernel, so prefill runs the PyTorch MoE path and
  the model logs a warning. That layout is untested on device.
- `--max-num-batched-tokens` equal to `--max-model-len` prefills a prompt in
  one step. A smaller value needs segmented prefill (the model runner turns it
  on for a step budget of 512, 1024, 2048, 4096 or 8192 tokens, or with
  `kv_segment_size_buckets`), and the factory rejects it otherwise. Segmented
  prefill is untested on device.
- The two bucket lists keep prefill to one 2048-token graph and decode to one
  4-sequence graph.
- The first start compiles the 48-layer graphs, which can take longer than
  vLLM's 600 s engine start timeout. The tested serve run set:

  ```bash
  export VLLM_ENGINE_READY_TIMEOUT_S=7200
  export NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600
  export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
  export NEURON_LOGICAL_NC_CONFIG=2
  ```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen3-30B-A3B",
        "prompt": "The color of the sky is",
        "max_tokens": 32
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the timeouts above for the first, compiling run):

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-30B-A3B",
    revision="ad44e777bcd18fa416d9da3bd8f70d33ebb85d39",
    tensor_parallel_size=16,
    enable_expert_parallel=True,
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
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)):

```python
from vllm import ModelRegistry

# Your copy of contrib/models/qwen3_moe/src/, under whatever name you gave it.
from your_package.factory import Qwen3MoeForCausalLM

ModelRegistry.register_model("Qwen3MoeForCausalLM", Qwen3MoeForCausalLM)
```

That registration reaches vLLM's engine-core and worker processes only through
the default `fork` start method. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a
child resolves vLLM's own `Qwen3MoeForCausalLM`; use the package install in
that case, and for `vllm serve`.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 16 with EP 16, LNC 2) | Not tested |

## Example Checkpoints

- <https://huggingface.co/Qwen/Qwen3-30B-A3B>, revision
  `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`. The tests pin this revision.

No other checkpoint was run. The factory rejects non-BF16 or quantized weights
(for example `Qwen/Qwen3-30B-A3B-FP8`), dense MLP layers,
`norm_topk_prob: false`, sliding-window attention, an attention bias, tied
embeddings, an activation other than SiLU, a non-default RoPE type, and a
tensor parallel size that does not split the query heads, the KV heads or the
vocabulary. `src/README.md` lists every rejected option.

## Testing

The integration test serves the model with the offline `LLM(...)` API at TP 16
with EP 16 and LNC 2, and validates the raw logits of 16 greedy tokens for two
short prompts against a HuggingFace reference (an FP32 baseline and a BF16 pass
teacher-forced along the FP32 tokens). It runs `[1-2048]` (batch 1) and
`[4-2048]` (batch 4, each prompt in all four rows), both at a 2048-token model
length with single-step prefill. It asserts `result.passed` of
`multi_prompt_logit_validation`. It needs 16 logical NeuronCores at LNC 2:

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_NEURON_BACKEND=neuron_native \
QWEN3_MOE_CHECKPOINT_PATH=/path/to/Qwen3-30B-A3B \
    pytest contrib/models/qwen3_moe/test/integration/test_model.py \
    -v -s --timeout=14400
```

`QWEN3_MOE_CHECKPOINT_PATH` is a local copy of the pinned revision; without it
the test downloads that revision (about 61 GB). A first run computes the
HuggingFace references on the host CPU (the FP32 model alone takes about 122 GB
of host memory); set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep them for later
runs. The test raises the three timeouts under Usage unless they are already
set.

The test registers the factory itself and fails if
`VLLM_WORKER_MULTIPROC_METHOD` is set to anything other than `fork`. It packs
the logits with its own `_full_vocab_generate_fn`, because the model scores
151936 ids and the tokenizer has 151669 tokens. Every contrib folder has a
`test/integration/test_model.py`, so run one model folder per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

The unit tests build tiny random-weight checkpoints and need no Neuron hardware
and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen3_moe/test/unit/ -v -s --timeout=3600
```

- `test_loading.py`: registration, config parse and factory checks, the full
  48-layer model on the meta device at TP 16 with EP 16, the weight mapping
  against a fingerprint of the pinned checkpoint index, the expert loaders,
  and a TP 2 load of a tiny checkpoint with EP 2 and without EP.
- `test_components.py`: the prefill router against the HF
  `Qwen3MoeTopKRouter`, the gate and call arguments of its `router_topk`
  kernel path (with a stub kernel), and the KV writes of padding slots (-1).
- `test_moe_block.py`: the sparse MoE block on 2 ranks, with EP 2 and without
  EP, in prefill and batch-4 decode, compared three-way (FP32 HF, BF16 HF,
  BF16 `src/`) with the HF `Qwen3MoeSparseMoeBlock`.
- `test_tiny_model.py`: the whole model on 2 ranks (prefill and 3 decode
  steps through the paged KV cache) on a 2-layer checkpoint with the per-rank
  head layout of TP 16, compared three-way with the HF `Qwen3MoeForCausalLM`,
  with flash-attention prefill and with segmented prefill in two 128-token
  chunks.

In CPU mode (without `NKI_SIMULATOR=1`) every NKI op runs its PyTorch
fallback, so the unit tests check the model code and the layouts, not the NKI
kernels.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_qwen3_moe_src` and `test/qwen3_moe_test_utils.py` under
`contrib_qwen3_moe_test_utils`, so the folder keeps working when it is copied
into an application. `test/conftest.py` shuts down the plugin's `MPExecutor`
worker pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

All results come from one run on one `trn2.48xlarge`: the unit tests, the
integration test, then the serve command under Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2`) | 16, with EP 16 (`enable_expert_parallel`) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has NKI 0.8.0+44686950052.g5b291982 and libtorch-neuronx-lite
2.13.0.1.0.4452+284c23a0. The checkpoint is `Qwen/Qwen3-30B-A3B` at revision
`ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`: the integration test read a local
snapshot through `QWEN3_MOE_CHECKPOINT_PATH`, and the server loaded it by its
Hub id with `--revision`.

The workers log 24.00 GiB of HBM per logical NeuronCore and 3.61 GiB of model
weights per rank. No log has an `[lnc1-fallback]` warning or the warning that
prefill experts use the PyTorch path, and the torch.compile logs of all 16
ranks guard on `router_topk_jit`, which only the kernel branch of the prefill
router reads, so prefill ran the `router_topk` kernel.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` | 56 passed, 0 failed, 0 skipped (13.02 s) |
| `test_model_accuracy[1-2048]` | TP 16 with EP 16, LNC 2, BF16, batch 1, model length 2,048, single-step prefill, 2 prompts (6 and 11 tokens) × 16 greedy tokens | PASSED (265.215 s): 2/2 prompts within every `TOL_MAP` bound, no argmax divergence |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (281.528 s): 2/2 prompts within every `TOL_MAP` bound, no argmax divergence in any row |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/qwen3_moe` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, one 1,447-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length`, 12.5 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.04) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0250 at token 7 | 0.0313 at token 13 | 0.0327 at token 12 | 0.0340 at token 12 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0341 at token 13 | 0.0396 at token 13 | 0.0396 at token 13 | 0.0396 at token 13 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0250 at token 7 | 0.0313 at token 13 | 0.0327 at token 12 | 0.0340 at token 12 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0341 at token 13 | 0.0396 at token 13 | 0.0396 at token 13 | 0.0396 at token 13 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token is the generated token (0 is the
first). Every generated token passed, in all 4 rows of `[4-2048]`, whose
maxima equal those of `[1-2048]`.

The top-5 bound is 0.04 where the template map has 0.03: at generated token 13
of prompt 2 the top-5 error is 0.0341, and there the CPU BF16 reference is
0.0143 (L-inf) from FP32 and Neuron is 0.0377.

Error against the FP32 reference, max over the 16 generated tokens (the log
prints batch row 0; both cases give the same values):

| Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|
| 1/2 | 0.0402 (token 12) | 0.0236 (token 4) | 0.59x | 0.0802 (token 12) | 0.0538 (token 12) | 0.67x |
| 2/2 | 0.0216 (token 10) | 0.0377 (token 13) | 1.75x | 0.0502 (token 10) | 0.0517 (token 13) | 1.03x |

Both cases pass `result.passed` on the per-prompt two-way check; the aggregate
σ-ratio, 0.9806, is also ≤ 1.0. Informational checks, both cases:
`pp_max_l2_1.5x`, `pp_max_l2_2.0x`, `pp_max_linf_2.0x` and `pp_static_0.05`
2/2; `pp_max_linf_1.5x` (prompt 2 is at 1.75x) and `pp_static_0.03` 1/2;
`pp_tok_linf_1.5x` and `pp_tok_l2_1.5x` 0/2; `agg_bc`, `agg_l2_1.2x`,
`agg_l2_1.5x`, `agg_linf_1.2x` and `agg_linf_1.5x` FAIL.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
one request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output. First 60 characters of each output, as a Python string literal:

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of the United Kingdom is London. The cap'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return 0\n    elif n == 1:\n        re'` |

The long-prompt smoke checks only the prompt length, the completion length and
the finish reason; its output is not compared with a reference.

### Exceptions

- **Parallel layouts:** only TP 16 with EP 16 at LNC 2 on one node ran on
  device. TP 2, with EP 2 and without EP, runs only in the CPU unit tests on
  tiny checkpoints. Other TP sizes, TP 16 without EP, LNC 1 and multi-node are
  untested. Pipeline and data parallelism are not implemented.
- **Context:** every run used a 2,048-token model length; the checkpoint
  allows 40,960. Logits are validated only for the two short prompts (6 and 11
  tokens); accuracy at longer prompts and model lengths above 2,048 are
  untested.
- **Prefix caching and segmented prefill:** untested on device. Segmented
  prefill runs only in the CPU tiny-model test.
- **Batch sizes:** the logit test runs batch 1 and batch 4 only.
- **Quantization:** quantized weights are rejected. The FP8 KV cache path is in
  the code and untested.
- **Sampling and scheduling:** non-greedy on-device sampling and asynchronous
  scheduling are untested.
- **Not implemented:** LoRA, speculative decoding (rejected), sliding-window
  attention (rejected) and `inputs_embeds`.
- **Offline example:** the `LLM(...)` example under Usage was not run as
  written. The integration test uses the same parallelism, length, prefill and
  LNC arguments, with its own registration and logit-capture settings.
- **Other checkpoints, Trn3, other SDK and plugin versions:** untested.
- **No dataset evaluation and no performance figures.**
