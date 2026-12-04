# GraniteMoe (granite-3.0-1b-a400m-base, Text)

Serve [granite-3.0-1b-a400m-base](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base)
(`GraniteMoeForCausalLM`, `model_type` `granitemoe`) with vLLM on AWS
Trainium2 through the `vllm-neuron` plugin, in BF16 with tensor parallelism.
The model is a 24-layer mixture-of-experts decoder with 32 experts (top-8)
per layer, grouped-query attention with 16 query and 8 KV heads, fixed
multipliers on the embeddings, attention scores, residual branches and
logits, and a 49152-entry vocabulary with tied embeddings. The checkpoint
stores FP32 weights (about 5.5 GB). [src/README.md](src/README.md) describes
the architecture, the kernel paths and the status of each feature.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/granitemoe
```

The install makes `src/` importable as the `granitemoe_neuron` package and
adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`GraniteMoeForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM ships its own
`GraniteMoeForCausalLM`; while this folder is installed, the entry point
replaces it with the Neuron implementation
(`pip uninstall vllm-neuron-contrib-granitemoe` removes it). The Neuron class
serves only BF16, keeps every expert on every rank (no expert or data
parallelism), and does not accept prompt embeddings.

### Serve with the OpenAI-compatible server

These flags match the batch-4 case of the integration test. `--host
127.0.0.1` keeps the server local to the host; it listens on port 8000.

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
vllm serve ibm-granite/granite-3.0-1b-a400m-base \
    --revision d91cbed802d85eb1b32374623331f6ab2b37403a \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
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
        "model": "ibm-granite/granite-3.0-1b-a400m-base",
        "prompt": "The color of the sky is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--dtype bfloat16`: the checkpoint stores FP32 weights and its
  `config.json` has no `torch_dtype`; the weight load casts each tensor to
  BF16 (the router weight stays FP32). The factory rejects another model
  dtype.
- `"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2` select LNC 2. At
  the 0.32.0.1.3.0 default of LNC 1 the BF16 prefill MoE kernel (`moe_cte`
  with `shard_on_block`) takes its PyTorch fallback, because it needs 2
  physical cores for each logical core.
- `--tensor-parallel-size 4` puts 4 query heads, 2 KV heads and 128 of the
  512 expert channels on each rank, and uses 4 of the 64 logical NeuronCores
  of a `trn2.48xlarge` (8 physical cores), with 24 GiB of HBM per rank.
- `--max-num-batched-tokens` equal to `--max-model-len` prefills every prompt
  in one step. A smaller budget needs segmented prefill, which is untested
  (see [src/README.md](src/README.md#prefill-attention)).
- The bucket lists compile one prefill graph and one decode graph.
  `all_greedy` makes every request greedy; sampled requests (without it and
  `--no-async-scheduling`) are untested.
- The timeouts raise vLLM's engine start and graph compile limits above their
  600-second defaults for the first start, which compiles every graph.

### Offline inference with the Python API

```python
import os

# Set the LNC degree before vLLM Neuron is imported.
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

from vllm import LLM, SamplingParams

# With `pip install -e contrib/models/granitemoe` the architecture is
# registered in every vLLM process; no registration call is needed here.
llm = LLM(
    model="ibm-granite/granite-3.0-1b-a400m-base",
    revision="d91cbed802d85eb1b32374623331f6ab2b37403a",
    tensor_parallel_size=4,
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
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The color of the sky is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application and register the
factory from your script before you build `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)):
`ModelRegistry.register_model("GraniteMoeForCausalLM", GraniteMoeForCausalLM)`.
The engine core and the TP workers inherit that registration only under the
default `fork` start method, so leave `VLLM_WORKER_MULTIPROC_METHOD` unset.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True`; `test/unit/test_tiny_e2e.py` shows a complete CPU-mode
configuration.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 4, LNC 2) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only; everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base>
  (Apache 2.0), revision `d91cbed802d85eb1b32374623331f6ab2b37403a`. The
  tests pin this revision.

Other `GraniteMoeForCausalLM` checkpoints were not run. When it builds the
model, the factory rejects an activation other than `silu`, attention bias,
RoPE scaling (any `rope_type` other than `default`), a quantized checkpoint
(`quantization_config`), a `neuron_config` quantization other than `bf16`, a
checkpoint dtype other than BF16 or FP32, a model dtype other than BF16,
`attention_dp_size` or `mlp_dp_size` above 1, expert or data parallelism, an
FP8 KV cache, and `--max-num-batched-tokens` below `--max-model-len` without
segmented prefill. The model also rejects a TP degree that does not divide
the 16 query heads, the 512 expert channels or the 49152-entry vocabulary, or
that neither divides nor is a multiple of the 8 KV heads.

## Testing

The integration test serves the model through vLLM at TP 4 and LNC 2 on one
`trn2.48xlarge` and validates its logits against a HuggingFace reference that
runs on the host CPU in FP32 and BF16: batch 1 and batch 4 at a 2048-token
model length, two one-sentence prompts, 16 generated tokens per prompt and
the template's tolerance map. The test asserts `result.passed`, which is true
when every prompt passes the two-way check against the CPU BF16 reference, or
the aggregate σ-ratio is at most 1.0, or the aggregate Bhattacharyya check
passes.

```bash
GRANITEMOE_CHECKPOINT_DIR=/path/to/granite-3.0-1b-a400m-base \
NEURON_LOGICAL_NC_CONFIG=2 \
VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/granitemoe/test/integration/test_model.py -v -s --timeout=10800
```

Without `GRANITEMOE_CHECKPOINT_DIR` the test downloads the pinned revision.
It does not need the `pip install`: it registers the factory itself before it
builds the engine, and vLLM's engine-core and worker processes inherit that
registration through the default `fork` start method. The test fails early
when `VLLM_WORKER_MULTIPROC_METHOD` selects another start method.

Every contrib folder has a `test/integration/test_model.py`, so run the tests
of one model folder per pytest invocation, or pass `--import-mode=importlib`.

The tests load `src/` by file location through `test/_local_src.py` (module
name `contrib_granitemoe_src`), so none needs the repository root on
`sys.path`. `test/conftest.py` puts `test/` on `sys.path` and shuts down the
plugin's `MPExecutor` worker pool at the end of the session, without which
pytest does not exit.

### Optional: unit tests

No Neuron hardware and no checkpoint download are needed. The tests read the
pinned `config.json` and tensor names from `test/granitemoe_test_utils.py`
and build tiny random-weight checkpoints (2 layers, 8 experts, top-2, the
attention geometry of the real checkpoint; and one layer with its MoE
geometry) in a temporary directory:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/granitemoe/test/unit/ -v -s --timeout=1800
```

The suite has 67 tests:

- `test_loading.py` (43): the entry point and vLLM model protocol, the
  config parse, the factory rejections, the TP 1 / 2 / 4 / 8 split and the
  refused TP degrees, the weight-map coverage against the pinned tensor names
  and an HF `save_pretrained` checkpoint (tied and untied), and a full
  `load_weights` at TP 1.
- `test_components.py` (21): the router and its kernel gate, the expert
  loaders at TP 1, 2 and 4, the MoE block in prefill and decode at the MoE
  geometry of the real checkpoint, and one attention layer (a prefill with
  `-1` padding slots, then 2 decode steps, with 8, 2 and 1 KV heads per rank)
  against the HF modules.
- `test_tiny_e2e.py` (3): the full vLLM pipeline at TP 4, 2 and 1, from
  registration to on-device greedy sampling, with full-vocabulary raw logits
  against HF teacher forcing.

This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-04)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `ibm-granite/granite-3.0-1b-a400m-base` at the pinned revision
`d91cbed802d85eb1b32374623331f6ab2b37403a`. Each rank holds 0.65 GiB of
weights of the 24 GiB of HBM of a logical NeuronCore at LNC 2.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU | 67 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 4, LNC 2, BF16, batch 1, model length 2,048, single-step prefill; prompts of 6 and 11 tokens, 16 greedy tokens each | PASSED (139.0 s) on the per-prompt two-way check, 2/2 prompts |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (142.1 s) on the per-prompt two-way check, 2/2 prompts |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,448-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 512 completion tokens (1,960 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0137 at token 3 | 0.0296 at token 6 | 0.0379 at token 6 | 0.0379 at token 6 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0135 at token 5 | 0.0229 at token 13 | 0.0229 at token 13 | 0.0265 at token 13 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0139 at token 10 | 0.0304 at token 6 | 0.0388 at token 6 | 0.0388 at token 6 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0123 at token 14 | 0.0195 at token 13 | 0.0268 at token 6 | 0.0268 at token 6 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token 0 is the first generated token,
and the 4 rows of `[4-2048]` have the same maxima. Both cases passed on the
per-prompt two-way check: 2/2 prompts within `TOL_MAP`, with no argmax
divergence. The aggregate σ-ratio, 1.1028 (`[1-2048]`) and 1.1322
(`[4-2048]`), is above 1.0, and `agg_bc` is FAIL in both cases, so neither
aggregate criterion passed. `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in
both cases; the test does not assert them.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens of batch row 0):

| Case | Prompt | CPU BF16 L∞ | Neuron L∞ | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0313 | 0.0356 | 1.14x | 0.0476 | 0.0498 | 1.05x |
| `[1-2048]` | 2/2 | 0.0189 | 0.0216 | 1.14x | 0.0241 | 0.0253 | 1.05x |
| `[4-2048]` | 1/2 | 0.0313 | 0.0320 | 1.02x | 0.0476 | 0.0493 | 1.04x |
| `[4-2048]` | 2/2 | 0.0189 | 0.0265 | 1.40x | 0.0241 | 0.0256 | 1.06x |

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per raw
prompt; the first 60 characters of each output:

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris.\n\nThe capital of France is Paris.\n\nThe capital of Fra'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return 0\n    elif n == 1:\n        re'` |

The long-prompt smoke checks the lengths and the finish reason only; its
completion starts `'\n\n| Depot | Date | Units |\n| --- | --- | --- |\n| Quito | 126'`.

### Model configuration

The tested configuration is TP 4 at LNC 2 on one `trn2.48xlarge`, BF16, a
maximum model length of 2,048 with a matching batched-token limit (each
prompt prefills in one step), one 2,048-token prefill bucket, a decode bucket
equal to `--max-num-seqs` (1 or 4), greedy on-device sampling, and prefix
caching and async scheduling off.

### Exceptions

- **Parallelism:** only TP 4 at LNC 2 on one node ran on device (TP 1 and 2 in
  the CPU unit tests, TP 8 for the shard shapes only); other TP degrees, LNC 1
  and multi-node are untested.
- **Context:** logits are validated for two short prompts (6 and 11 tokens) at
  a 2,048-token model length. The 1,448-token serve smoke checks only the
  lengths and the finish reason. Logit accuracy of longer prompts, and model
  lengths above 2048 (up to the checkpoint's 4096 positions), are untested.
- **Untested:** prefix caching, segmented prefill, LoRA, non-greedy sampling,
  asynchronous scheduling, structured outputs, speculative decoding, pipeline
  parallelism, and logit validation at batch sizes other than 1 and 4.
- **Rejected by the factory:** quantized checkpoints, the FP8 KV cache, a model
  dtype other than BF16, attention or MLP data parallelism, expert and data
  parallelism, chunked prefill without segmented prefill.
- **Not supported:** prompt embeddings (the model raises for `inputs_embeds`).
- **Not covered:** Trn3, other Neuron SDK and plugin versions, other checkpoints,
  dataset evaluation, performance, and the offline `LLM(...)` and `curl`
  examples as written.
