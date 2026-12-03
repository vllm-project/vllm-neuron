# GraniteMoeShared (moe-7b-1b-active-shared-experts, Text)

Serve [moe-7b-1b-active-shared-experts](https://huggingface.co/ibm-research/moe-7b-1b-active-shared-experts)
(`GraniteMoeSharedForCausalLM`, `model_type` `granitemoeshared`) with vLLM on
AWS Trainium2 through the `vllm-neuron` plugin, in BF16 with tensor
parallelism. The model is a 40-layer mixture-of-experts decoder with 62
routed experts (top-6) and one shared expert per layer, grouped-query
attention with 12 query and 4 KV heads, fixed multipliers on the embeddings,
attention scores, residual branches and logits, and a 50257-entry vocabulary
with tied embeddings. The checkpoint stores FP32 weights (about 25.5 GB).
[src/README.md](src/README.md) describes the architecture, the kernel paths
and the status of each feature.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/granitemoeshared
```

The install makes `src/` importable as the `granitemoeshared_neuron` package
and adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`GraniteMoeSharedForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM ships its own
`GraniteMoeSharedForCausalLM`; while this folder is installed, the entry point
replaces it with the Neuron implementation
(`pip uninstall vllm-neuron-contrib-granitemoeshared` removes it). The Neuron
class serves only BF16 and does not support structured outputs, prompt
embeddings or speculative decoding.

### Serve with the OpenAI-compatible server

These are the flags of the tested serve run, which match the batch-4 case of
the integration test. `--host 127.0.0.1` keeps the server local to the host;
it listens on port 8000.

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
vllm serve ibm-research/moe-7b-1b-active-shared-experts \
    --revision 6194d7218c3e792b939b535f5640f9c32be9b442 \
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
        "model": "ibm-research/moe-7b-1b-active-shared-experts",
        "prompt": "The color of the sky is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--dtype bfloat16`: the checkpoint stores FP32 weights and its
  `config.json` has no `torch_dtype`; the weight load casts each tensor to
  BF16.
- `"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2` select LNC 2. At
  the 0.32.0.1.3.0 default of LNC 1 the BF16 MoE kernels (`moe_cte` in
  prefill, `moe_block_tkg` in decode) take their PyTorch fallbacks, because
  they need 2 physical cores for each logical core.
- `--tensor-parallel-size 4` puts 3 query heads and one KV head on each rank
  and uses 4 of the 64 logical NeuronCores of a `trn2.48xlarge` (8 physical
  cores), with 24 GiB of HBM per rank.
- `--max-num-batched-tokens` equal to `--max-model-len` prefills every prompt
  in one step. A smaller budget needs segmented prefill, which is untested
  (see [src/README.md](src/README.md#prefill-attention)).
- The bucket lists compile one prefill graph and one decode graph.
  `all_greedy` makes every request greedy; sampled requests (without it and
  `--no-async-scheduling`) are untested.
- The timeouts raise vLLM's engine start and graph compile limits above their
  600-second defaults for the first start, which compiles the 40 MoE layers.

### Offline inference with the Python API

```python
import os

# Set the LNC degree before vLLM Neuron is imported.
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

from vllm import LLM, SamplingParams

# With `pip install -e contrib/models/granitemoeshared` the architecture is
# registered in every vLLM process; no registration call is needed here.
llm = LLM(
    model="ibm-research/moe-7b-1b-active-shared-experts",
    revision="6194d7218c3e792b939b535f5640f9c32be9b442",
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
`ModelRegistry.register_model("GraniteMoeSharedForCausalLM", GraniteMoeSharedForCausalLM)`.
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

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only.

## Example Checkpoints

- <https://huggingface.co/ibm-research/moe-7b-1b-active-shared-experts>
  (Apache 2.0), revision `6194d7218c3e792b939b535f5640f9c32be9b442`, the only
  checkpoint with recorded runs. The tests pin this revision.

Other `GraniteMoeSharedForCausalLM` checkpoints were not run. When it builds
the model, the factory rejects an activation other than `silu`, attention
bias, RoPE scaling (any `rope_type` other than `default`), a model without a
shared expert (`shared_intermediate_size` 0), a quantized checkpoint
(`quantization_config`), a `neuron_config` quantization other than `bf16`, a
checkpoint dtype other than BF16 or FP32, structured outputs,
`attention_dp_size` or `mlp_dp_size` above 1, an FP8 KV cache, and
`--max-num-batched-tokens` below `--max-model-len` without segmented prefill.
The model also rejects a TP degree that does not divide the 12 query heads,
the routed and shared intermediate sizes, or that neither divides nor is a
multiple of the 4 KV heads.

## Testing

The integration test serves the model through vLLM at TP 4 and LNC 2 on one
`trn2.48xlarge` and validates its logits against a HuggingFace reference that
runs on the host CPU in FP32 and BF16: batch 1 and batch 4 at a 2048-token
model length, two one-sentence prompts, 16 generated tokens per prompt and
the template's tolerance map. The test asserts `result.passed`, which is true
when every prompt passes the two-way check against the CPU BF16 reference, or
the aggregate σ-ratio is at most 1.0, or the aggregate Bhattacharyya check
passes. The tokenizer has 49152 tokens and the model scores 50257 ids, so the
test reads the vLLM logits of all 50257 ids at each step
(`_full_vocab_generate_fn`).

```bash
GRANITEMOESHARED_CHECKPOINT_DIR=/path/to/moe-7b-1b-active-shared-experts \
NEURON_LOGICAL_NC_CONFIG=2 \
VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/granitemoeshared/test/integration/test_model.py -v -s --timeout=14400
```

Without `GRANITEMOESHARED_CHECKPOINT_DIR` the test downloads the pinned
revision. It does not need the `pip install`: it registers the factory itself
before it builds the engine, and vLLM's engine-core and worker processes
inherit that registration through the default `fork` start method. The test
fails early when `VLLM_WORKER_MULTIPROC_METHOD` selects another start method.

Every contrib folder has a `test/integration/test_model.py`, so run the tests
of one model folder per pytest invocation, or pass `--import-mode=importlib`.

The tests load `src/` by file location through `test/_local_src.py` (module
name `contrib_granitemoeshared_src`), so none needs the repository root on
`sys.path`. `test/conftest.py` puts `test/` on `sys.path` and shuts down the
plugin's `MPExecutor` worker pool at the end of the session, without which
pytest does not exit.

### Optional: unit tests

No Neuron hardware and no checkpoint download are needed. The tests read the
pinned `config.json` and tensor names from
`test/granitemoeshared_test_utils.py` and build a tiny random-weight
checkpoint (2 layers, 8 routed experts, top-2, the attention geometry of the
real checkpoint) in a temporary directory:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/granitemoeshared/test/unit/ -v -s --timeout=1800
```

- `test_loading.py`: the entry point and vLLM model protocol, the config
  parse, the factory rejections, the TP 1 / 2 / 4 split and the refused TP
  degrees, and the weight-map coverage against the pinned tensor names and an
  HF `save_pretrained` checkpoint (tied and untied).
- `test_components.py`: the router, the expert loaders at TP 1, 2 and 4, the
  MoE block in prefill and decode and one attention layer (a prefill with `-1`
  padding slots, then 2 decode steps, with 4 and with 1 KV head per rank)
  against the HF modules, and the padded LM head.
- `test_tiny_e2e.py`: the full vLLM pipeline at TP 4, 2 and 1, from
  registration to on-device greedy sampling, with full-vocabulary raw logits
  against HF teacher forcing.

This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

One run of this folder on one `trn2.48xlarge` at TP 4 and LNC 2: the unit
tests, the integration test, then the serve command under Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `ibm-research/moe-7b-1b-active-shared-experts` at revision
`6194d7218c3e792b939b535f5640f9c32be9b442` (a local snapshot for the
integration test, the Hub id with `--revision` for the server). The workers
log `Compiling at logical NC config 2`, 24.00 GiB of HBM per logical
NeuronCore and 3.01 GiB of model weights per rank. No log has an
`[lnc1-fallback]` warning, and the prefill trace logs the `moe_cte` kernel
with its `shard_on_block` implementation.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU (`VLLM_NEURON_BACKEND` unset, so the default native route) | 66 passed, 0 failed, 0 skipped (19.10 s) |
| `test_model_accuracy[1-2048]` | TP 4, LNC 2, BF16, batch 1, model length 2,048, single-step prefill, 2 prompts (6 and 11 tokens) × 16 greedy tokens, logits of all 50,257 vocabulary ids | PASSED (176.528 s) |
| `test_model_accuracy[4-2048]` | The same at batch 4 (each prompt in all 4 rows) | PASSED (191.051 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/granitemoeshared` | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server: one 1,448-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 512 completion tokens (1,960 of the 2,048 positions), `finish_reason` `length`, 8.1 s |

The integration test took 368.51 s for both cases, including the HuggingFace
reference (computed once, in 14.98 s, then read from the cache) and the graph
compilation and warmup of each case (117.6 s and 100.2 s). It ran before the
`pip install`, with its own registration. The server logged 101.2 s of
compilation. The greedy completion of the long-prompt smoke starts
`'\n\nThe ledger provided is a record of trade activities betwee'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0180 at token 3 | 0.0185 at token 9 | 0.0328 at token 1 | 0.0376 at token 3 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0117 at token 12 | 0.0172 at token 4 | 0.0193 at token 1 | 0.0249 at token 1 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0177 at token 3 | 0.0216 at token 3 | 0.0307 at token 1 | 0.0383 at token 10 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0144 at token 9 | 0.0175 at token 4 | 0.0192 at token 1 | 0.0248 at token 1 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed, and in `[4-2048]` the
maxima above are the same in all 4 rows. Both cases pass `result.passed` on
the per-prompt two-way check. The aggregate σ-ratio, 0.9618 in `[1-2048]` and
0.9622 in `[4-2048]`, is also at most 1.0; `agg_bc` is FAIL in both.

Error against the FP32 reference (batch row 0, max over the 16 generated
tokens):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0452 | 0.0369 | 0.82x | 0.0762 | 0.0705 | 0.93x |
| `[1-2048]` | 2/2 | 0.0278 | 0.0260 | 0.94x | 0.0713 | 0.0732 | 1.03x |
| `[4-2048]` | 1/2 | 0.0452 | 0.0374 | 0.83x | 0.0762 | 0.0698 | 0.92x |
| `[4-2048]` | 2/2 | 0.0278 | 0.0227 | 0.82x | 0.0713 | 0.0492 | 0.69x |

`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both cases. Per token, the
Neuron error is 1.5 × the CPU BF16 error or more at some tokens where the CPU
BF16 error is small (largest: 2.94x, L-inf, prompt 1, token 1 of `[1-2048]`,
CPU BF16 0.0110, Neuron 0.0323), so `pp_tok_linf_1.5x` is 0/2 in both cases
and `pp_tok_l2_1.5x` is 1/2 in `[1-2048]` and 0/2 in `[4-2048]`. Of the other
aggregate checks, `agg_l2_1.2x`, `agg_l2_1.5x` and `agg_linf_1.2x` FAIL in
both cases, and `agg_linf_1.5x` passes in `[1-2048]` only. The test asserts
none of these.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt:

| Prompt | Start of the completion (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris.\n\nThe capital of France is Paris.\n\nThe capital of Fra'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return "Input should be a positive i'` |

One request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output.

### Model configuration

The tested configuration is TP 4 at LNC 2 on one `trn2.48xlarge`, BF16, a
maximum model length of 2,048 with a matching batched-token limit (each
prompt prefills in one step), one 2,048-token prefill bucket, a decode bucket
equal to `--max-num-seqs` (1 or 4), greedy on-device sampling, and prefix
caching and async scheduling off.

### Exceptions

- **Untested parallelism.** TP degrees other than 4 on Neuron (TP 1 and 2 run
  only in the CPU unit tests, on a tiny model), LNC 1 and more than one node.
  The model has no expert-parallel or pipeline-parallel layout (every rank
  holds all 62 experts), and the factory rejects attention or MLP data
  parallelism.
- **Context.** Logits are validated only for the first 16 generated tokens
  after the two one-sentence prompts (6 and 11 tokens); logit accuracy at
  longer prompts is untested. The long-prompt serve smoke checks the token
  counts and the finish reason, not the logits or the text. Model lengths
  above 2048, up to the checkpoint's 4096 positions, are untested.
- **Batching.** The logit test runs batch 1 and batch 4 only; the serve smoke
  sends at most 3 prompts in one request.
- **Offline example.** The `LLM(...)` example under Usage was not run as
  written; the integration test builds `LLM(...)` with the same parallelism,
  length, prefill and LNC arguments plus its logit arguments.
- **Not supported:** quantized checkpoints and the FP8 KV cache (the factory
  rejects them), speculative decoding, structured outputs and prompt
  embeddings.
- **Not tested:** prefix caching, segmented prefill, LoRA, non-greedy
  on-device sampling, asynchronous scheduling, a dataset accuracy evaluation,
  performance figures, Trn3, other vLLM Neuron versions and other checkpoints.
