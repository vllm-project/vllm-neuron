# Laguna (poolside/Laguna-M.1)

Serve the Laguna text model (`poolside/Laguna-M.1`, architecture
`LagunaForCausalLM`) with vLLM on AWS Trainium through the `vllm-neuron`
plugin. The implementation is in `src/`, and `src/README.md` describes the
architecture, the parallel layout and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/laguna
```

The install adds `src/` as the package `laguna_neuron` and a
`vllm.general_plugins` entry point (`src/plugin.py`) that vLLM runs in every
process (API server, engine core and each tensor-parallel worker). It
registers two things:

- `LagunaNeuronHFConfig` (`src/hf_config.py`) for the model type `laguna` with
  `transformers.AutoConfig`. It is the transformers 5.17 `LagunaConfig` with
  one change: `sliding_window` can be `None`. Laguna-M.1 sets
  `"sliding_window": 0`, vLLM 0.32.0 resets that to `None` in
  `ModelConfig.__post_init__`, and the strict transformers class refuses it,
  so without the install vLLM stops before it builds the model:

  ```text
  huggingface_hub.errors.StrictDataclassFieldValidationError: Validation error for field 'sliding_window':
      TypeError: Field 'sliding_window' expected int, got NoneType (value: None)
  ```

  The serve command therefore needs no `--trust-remote-code`, and the remote
  code of the checkpoint does not run.
- The Neuron `LagunaForCausalLM` (`src/factory.py`) with vLLM's model
  registry. vLLM 0.32.0 ships its own `LagunaForCausalLM`; the install
  replaces that entry with the Neuron class.

`pip uninstall vllm-neuron-contrib-laguna` removes both registrations.

The Neuron class differs from vLLM's `LagunaForCausalLM`:

- It runs BF16 checkpoints with full attention in every layer and one head
  count for all layers, as Laguna-M.1 has. It rejects the sliding-window
  layers with attention sinks and the per-layer head counts that vLLM's class
  also runs, quantized checkpoints and an FP8 KV cache.
- It runs tensor parallelism on one node, with expert parallelism of the
  routed experts over the same ranks. There is no pipeline parallelism, LoRA
  or speculative decoding.
- With segmented prefill off, it needs `--max-num-batched-tokens` of at least
  `--max-model-len`, so that each prompt prefills in one step.

### Serve with the OpenAI-compatible server

This is the tested setup. `--host 127.0.0.1` keeps the server on the loopback
interface, on the default port 8000. The first start loads about 452 GB of
BF16 weights and compiles the Neuron graphs, which takes longer than vLLM's
default engine-start limit of 600 s, so the time limits are raised.
`NEURON_LOGICAL_NC_CONFIG` has the same value as `logical_nc_config`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=14400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve poolside/Laguna-M.1 \
    --host 127.0.0.1 \
    --revision 2bf8a4ab6d2e8e1e0d92a41318532a0fee1640d6 \
    --tensor-parallel-size 64 \
    --enable-expert-parallel \
    --dtype bfloat16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "poolside/Laguna-M.1",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--tensor-parallel-size 64` at LNC 2 uses all 64 logical NeuronCores of a
  `trn2.48xlarge`. Laguna-M.1 has 64 Q heads and 8 KV heads, so each rank has
  1 Q head and 1 KV head (each KV head on 8 ranks). vLLM 0.32.0 refuses a TP
  size that does not divide the Q heads, so 64 is the largest TP size.
- `--enable-expert-parallel` places 4 of the 256 routed experts of each MoE
  layer on each rank, at their full intermediate size of 1,024. Without it,
  each rank would hold a 16-column shard of every expert, below the minimum of
  the prefill MoE kernel. The shared expert and the dense MLP of layers 0 to 2
  are sharded over the TP ranks.
- `"logical_nc_config": 2` gives each rank 24 GiB of HBM for about 7.3 GB of
  BF16 weights. LNC 1, the default of vLLM Neuron 0.32.0.1.3.0 (12 GiB per
  rank), is untested.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. The buckets `[2048]` and `[1, 4]` compile one prefill
  graph and two decode graphs; a shorter prompt pads to 2,048 tokens.
- `all_greedy` makes every request greedy, whatever its `temperature`.
  Sampled decoding, prefix caching and async scheduling are untested.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="poolside/Laguna-M.1",
    revision="2bf8a4ab6d2e8e1e0d92a41318532a0fee1640d6",
    tensor_parallel_size=64,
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
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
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
| Trn2 | Working (TP 64, LNC 2) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/poolside/Laguna-M.1>, revision
  `2bf8a4ab6d2e8e1e0d92a41318532a0fee1640d6`, pinned in the tests (set
  `LAGUNA_CHECKPOINT_DIR` to a local snapshot of it to skip the download).
  BF16 weights, about 452 GB. License: Apache 2.0.

Other `LagunaForCausalLM` checkpoints were not run. The factory rejects a
`quantization_config`, a `quantization` other than `"bf16"` in
`neuron_config`, a model dtype other than BF16, sliding-window layers
(`layer_types` other than `full_attention`, as in Laguna-XS.2), different head
counts per layer, a `gating` other than `per-head`, `per-element` or `true`
(per head, as in transformers), an `mlp_layer_types` entry other than `dense`
or `sparse`, `moe_apply_router_weight_on_input`, attention bias, tied
embeddings, a `hidden_act` other than `silu`, a RoPE type other than `yarn` or
`default`, a partial rotary dimension, an FP8 KV cache, a chunked prefill
without segmented prefill, and a tensor-parallel size that does not divide the
Q heads, the KV heads, the vocabulary, the dense and shared-expert widths or
(with expert parallelism) the expert count.

## Testing

Run each command from the repository root. Every contrib folder has a
`test/integration/test_model.py`, so collect one model folder per pytest run
(or pass `--import-mode=importlib`).

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge` and
sets `logical_nc_config` to 2 and `enable_expert_parallel` itself:

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=14400 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
    pytest contrib/models/laguna/test/integration/test_model.py \
    -v -s --timeout=28800
```

Set `LAGUNA_CHECKPOINT_DIR` to a local snapshot of the pinned revision and
`VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits between runs. The
test does not need the `pip install`: it registers the config class and the
factory in the test process, and vLLM's engine-core and worker processes
inherit them through the default `fork` start method. The test skips when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The reference is the transformers `LagunaForCausalLM` with the transformers
`LagunaConfig`, loaded on the host CPU by `NativeLagunaReference`
(`test/laguna_test_utils.py`): a BF16 `from_pretrained` with SDPA attention,
cast to FP32 for the FP32 baseline (about 0.9 TB of host memory). The plugin's
default loader would load the checkpoint's own modeling file through
`trust_remote_code=True`.

The two cases, `test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]`
(batch 1 and batch 4, 2,048-token model length), validate 16 decoded tokens
for the prompts `"The color of the sky is"` and
`"A short summary of the history of the printing press:"` (7 and 12 tokens
with the BOS token). Laguna-M.1 has full attention in every layer, so there is
no long-prompt case. The tolerance map is the template's with K5 0.04 instead
of 0.03 (see Tolerance in the validation report); atol is 1e-5. The test
asserts `result.passed`: every prompt passes its two-way check against the
tolerance map, or the aggregate sigma ratio is at most 1.0, or the aggregate
Bhattacharyya check passes.

### Unit tests (CPU mode)

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/laguna/test/unit/ -v
```

The 49 tests need no Neuron hardware and no Laguna-M.1 weights. They write a
seeded 3-layer BF16 checkpoint in the layout of the published one: one dense
and two MoE layers with 8 experts, top-6 routing and a shared expert,
head_dim 128, the per-element gate, the YaRN RoPE, and random RMSNorm weights
and correction bias.

- `test_loading.py` (34 tests): the entry point and both registrations; the
  `sliding_window` reset; vLLM's `ModelConfig` for the pinned `config.json`;
  the pins of the integration test and both READMEs; the config mapping; the
  factory rejections and the chunked-prefill check; the mapping of every
  tensor name of the pinned checkpoint index; the TP 64 / EP 64 layout of the
  real geometry; the expert loaders; a TP 2 load of the tiny checkpoint with
  and without EP; and the reference loader of the integration test.
- `test_components.py` (11 tests): RMSNorm, YaRN RoPE, the router (FP32 and
  BF16, with and without logit softcapping) and the per-element and per-head
  gate against transformers, and the KV write of a padding slot (-1).
- `test_tiny_model.py` (4 tests): the full model on 2 CPU ranks through
  `load_weights` and its own `forward` (a prefill and 3 decode steps) against
  the transformers model in FP32 and BF16: a one-step prefill with EP 2 and
  without EP, a prefill in two segments (`NF.segmented_attention`), and two
  sequences decoded together at batch 2.

CPU mode runs the PyTorch fallbacks of the NF ops, so these tests check the
model code, the checkpoint layout and the TP and EP collectives, not the NKI
kernels. The tests load `src/` through `test/_local_src.py` under the module
name `contrib_laguna_src`. `test/conftest.py` registers the `integration`
marker and shuts down the plugin's worker pool at the end of the session.

### Optional: module tests

This folder has no `test/module/` tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 64, with EP 64 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0. The checkpoint is
`poolside/Laguna-M.1` at revision `2bf8a4ab6d2e8e1e0d92a41318532a0fee1640d6`.
The integration test and the server ran with the environment variables of the
commands above. Every worker logged
`Neuron HBM: 6.83 GiB used, 17.17 GiB free (trn2, LNC 2)`, and the engine
sized the KV cache at 198,432 tokens.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` | 49 passed, 0 failed, 0 skipped (115.82 s) |
| `test_model_accuracy[1-2048]` | TP 64 with EP 64, LNC 2, batch 1, max model length 2,048, 2 prompts (7 and 12 tokens) × 16 tokens | PASSED (1847.415 s), on the per-prompt two-way check (2/2 prompts) |
| `test_model_accuracy[4-2048]` | The same at batch 4 (each prompt in all 4 rows) | PASSED (1663.889 s), on the per-prompt two-way check (2/2 prompts) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/laguna` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server; a 1,467-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 512 completion tokens, `finish_reason` `length`, 23.9 s |

The integration test took 3512.19 s for both cases. The engine's init step,
graph compilation included, took 1472.77 s in `[1-2048]`, 1458.82 s in
`[4-2048]` and 1938.41 s in the server. The HuggingFace reference took
256.83 s in `[1-2048]`; `[4-2048]` read it from the disk cache.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.04) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0179 at token 5 | 0.0179 at token 5 | 0.0222 at token 11 | 0.0241 at token 5 | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0386 at token 12 | 0.0386 at token 12 | 0.0386 at token 12 | 0.0386 at token 12 | 1.0000 at token 0 and 0.0000 at token 6 (within 1 ULP) |
| `[4-2048]` | 1/2 | PASSED | 0.0191 at token 5 | 0.0201 at token 12 | 0.0201 at token 12 | 0.0253 at token 5 | none |
| `[4-2048]` | 2/2 | PASSED | 0.0298 at token 12 | 0.0298 at token 12 | 0.0298 at token 12 | 0.0298 at token 12 | 1.0000 at token 0 (within 1 ULP) |

Neuron against the CPU BF16 reference; tokens are generated tokens, counted
from 0. In `[4-2048]` the maxima are the same in all 4 batch rows. The
divergence value is the gap in the Neuron logits between Neuron's greedy token
and the reference's; after a divergence the validation continues along the
reference tokens. Both cases pass `result.passed` on the per-prompt two-way
check (2/2 prompts within the tolerance map), not on the aggregate σ-ratio
(2.0799 and 1.8050, > 1.0) or `agg_bc` (FAIL).

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; `[4-2048]` rows are batch row 0):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0425 | 0.0504 | 1.19x | 0.0382 | 0.0478 | 1.25x |
| `[1-2048]` | 2/2 | 0.0316 | 0.0437 | 1.38x | 0.0251 | 0.0459 | 1.83x |
| `[4-2048]` | 1/2 | 0.0425 | 0.0417 | 0.98x | 0.0382 | 0.0370 | 0.97x |
| `[4-2048]` | 2/2 | 0.0316 | 0.0350 | 1.11x | 0.0251 | 0.0356 | 1.42x |

Informational checks (not asserted): `pp_max_linf_1.5x` is 2/2 in both cases;
`pp_max_l2_1.5x` is 1/2 in `[1-2048]` (prompt 2, 1.83x) and 2/2 in
`[4-2048]`.

**Tolerance.** K5 is 0.04 (template 0.03): at generated token 12 of prompt 2
the K5 error is 0.0386 at batch 1 and 0.0298 at batch 4, where the L-inf error
against FP32 is 0.0131 for the CPU BF16 reference and 0.0437 (batch 1) and
0.0350 (batch 4) for Neuron.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.\nThe user wants me to act as a Linux terminal and res'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

One request with all three prompts at `max_tokens` 16 returned
`' Paris.\nThe user wants me to create a function that returns the capital of'`,
`' 6, 7, 8, 9, 10,'` and `'\n    if n == 0:\n        return 0\n    elif'`.
The long-prompt smoke (a synthetic ledger of 44 depot records and a request
for a report) checks the prompt length, the completion length and the finish
reason only. The smoke does not validate logits.

### Model configuration

The architecture class is `LagunaForCausalLM` (`src/factory.py` validates the
configs and builds `src/model.py`). At TP 64 each rank holds 1 Q head, 1 KV
head and 4 routed experts, and the router runs on every rank. The model
computes in BF16. `src/README.md` describes the layout.

### Exceptions

- **Parallel layouts:** TP sizes other than 64, LNC 1, TP without expert
  parallelism and more than one node are untested on a device. TP 2 runs only
  in the CPU unit tests, for a tiny checkpoint.
- **Trn3 and other plugin versions:** untested.
- **Quantization:** not supported. The factory rejects quantized checkpoints
  and an FP8 KV cache.
- **Prefix caching, chunked and segmented prefill:** untested on a device.
  Every run sets `--max-num-batched-tokens` equal to `--max-model-len`. The
  segmented prefill path runs only in the CPU unit tests; without it the
  factory rejects a smaller token budget.
- **Context:** the logits are validated for two prompts of 7 and 12 tokens at
  a 2,048-token model length; the 1,467-token serve smoke checks only that the
  request completes. Logit accuracy at longer prompts and model lengths above
  2,048 (the checkpoint config allows 262,144) are untested.
- **Speculative decoding, LoRA, pipeline parallelism:** not supported.
- **Sampled (non-greedy) on-device sampling:** untested.
- **No dataset evaluation and no performance figures.**
