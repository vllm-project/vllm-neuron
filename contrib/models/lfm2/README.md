# LFM2 (Text)

Serve [LFM2-1.2B](https://huggingface.co/LiquidAI/LFM2-1.2B)
(`Lfm2ForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. LFM2 is a hybrid decoder: 10 of its
16 layers are gated short-convolution layers (a depthwise causal convolution
with 3 taps) and 6 are grouped-query attention layers. The implementation is
in `src/`, and [src/README.md](src/README.md) describes the architecture, the
kernels and the feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/lfm2
```

The install adds a `vllm.general_plugins` entry point that registers
`Lfm2ForCausalLM` in every vLLM process, so `vllm serve` and `LLM(...)` find
it with no other setup. vLLM ships its own `Lfm2ForCausalLM`; while this
folder is installed, the entry point replaces vLLM's class for that
architecture, and `pip uninstall vllm-neuron-contrib-lfm2` removes the
replacement.

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 2 at LNC 1 on one `trn2.48xlarge` (2 of
its 128 logical NeuronCores), a 2048-token model length, up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
vllm serve LiquidAI/LFM2-1.2B \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 40f3da0d0164913923aee9462c23077868b816a3 \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --block-size 32 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the config and the tokenizer. The plugin's checkpoint
  loader downloads the safetensors files of a Hub id from its default branch;
  to pin the weights as well, pass the directory that
  `huggingface_hub.snapshot_download("LiquidAI/LFM2-1.2B", revision="40f3da0d0164913923aee9462c23077868b816a3")`
  returns as the model.
- `"logical_nc_config": 1` sets LNC 1 explicitly, because a Kubernetes Neuron
  device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-num-batched-tokens` equals the model length, so every prompt is
  prefilled in one step. Without segmented prefill
  (`kv_segment_size_buckets`), the factory refuses a smaller value and refuses
  prefix caching, so `--no-enable-prefix-caching` is required here.
- `--block-size 32` applies to the attention KV cache and to the conv state
  cache, which share one block table.
- The two bucket lists compile one prefill graph (2048 tokens; shorter
  prompts are padded to it) and one decode graph (batch 4). Prefill is
  sequence-parallel, so the prefill bucket must be a multiple of the TP degree.
- `all_greedy` selects greedy on-device sampling, which the tests use.
- The first start compiles the Neuron graphs. The two environment variables
  raise vLLM's engine startup timeout and the per-graph compile timeout (600 s
  each by default) for a cold compile.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "LiquidAI/LFM2-1.2B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/lfm2), the
# plugin entry point registers Lfm2ForCausalLM in every vLLM process.
llm = LLM(
    model="LiquidAI/LFM2-1.2B",
    revision="40f3da0d0164913923aee9462c23077868b816a3",
    dtype="bfloat16",
    tensor_parallel_size=2,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    block_size=32,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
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

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("Lfm2ForCausalLM", Lfm2ForCausalLM)` before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)). That
registration reaches vLLM's engine-core and worker processes only through the
default `fork` start method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`,
install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). `vllm_neuron/envs.py`
lists the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 2, LNC 1) | Not tested |

Tested in the 0.32.0.1.3.0 Neuron Deep Learning Container named under Usage,
as shipped: vLLM 0.32.0, transformers 5.17.0, torch 2.13.0, Python 3.14.

## Example Checkpoints

- <https://huggingface.co/LiquidAI/LFM2-1.2B> at revision
  `40f3da0d0164913923aee9462c23077868b816a3`, the revision the tests pin.

**License.** The checkpoint is published under the LFM Open License v1.0
(`license: other`, `license_name: lfm1.0` on the Hub), not under Apache 2.0.
Read its terms, including its commercial-use conditions, before you use the
weights. The code in this folder is Apache 2.0.

No other `Lfm2ForCausalLM` checkpoint was run. The factory refuses a dtype
other than bfloat16, a `quantization_config`, a `neuron_config` quantization
other than `bf16`, `conv_bias=True`, a RoPE type other than `default`, a layer
type other than `conv` and `full_attention`, and a KV cache dtype other than
BF16. The model refuses a tensor-parallel degree that does not divide the 32
query heads, the 2,048 conv channels, the 8,192 MLP columns and the
vocabulary, or that is neither a multiple nor a divisor of the 8 KV heads.

## Testing

### Integration test

The integration test reads the checkpoint from `LFM2_1_2B_CHECKPOINT` (a
local directory with the pinned revision), or downloads the JSON and
safetensors files of the pinned revision from the HuggingFace Hub (about
2.3 GB). It serves the model through vLLM on Neuron at TP 2 and LNC 1 on one
`trn2.48xlarge`, batch 1 and batch 4 at a 2048-token model length, and
validates the raw logits of 16 decoded tokens for each of two short prompts
against a HuggingFace reference (`multi_prompt_logit_validation`, FP32 and
BF16 HF against Neuron) with the template's BF16 tolerance map. Batch 4 runs
four copies of each prompt. Each prompt is prefilled in one step. The test
asserts `result.passed`: every prompt passes the two-way check, or the
aggregate three-way score passes. Longer prompts, up to the 2,048-token model
length, are untested for accuracy.

```bash
LFM2_1_2B_CHECKPOINT=/data/lfm2-1.2b \
VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    pytest contrib/models/lfm2/test/integration/test_model.py \
    -v -s --timeout=7200
```

The test registers the factory itself (it does not need the `pip install`).
The registration reaches the engine processes through the `fork` start
method, so the test fails if `VLLM_WORKER_MULTIPROC_METHOD` selects another
one.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/lfm2/test/unit -v
```

- `test_loading.py`: the entry point and the `ModelRegistry` entry; the config
  parse of the pinned `config.json`; the factory refusals; the model built on
  the meta device at TP 1, 2, 4, 8 and 16 with the shard shapes of every
  layer, and refused at TP 3 and 64; the KV cache declaration; the checkpoint
  mappings; the `in_proj` and conv weight loaders at TP 1, 2 and 4; and a TP 2
  CPU `load_weights` of a tiny random-weight checkpoint.
- `test_tiny_e2e.py`: a tiny random-weight LFM2 checkpoint through `LLM(...)`
  at TP 2 with `enforce_eager=True`: a 37-token prompt prefilled in one step,
  and a 514-token prompt prefilled in two steps with segmented prefill, each
  through the NKI kernels in the simulator and through the torch fallbacks.
  The raw logits of every vocabulary id are checked against FP32 and BF16 HF
  `Lfm2ForCausalLM` references.

This folder has no module tests.

### Test layout

Every test reaches the implementation through `test/_local_src.py`, which
loads `src/` by file location under the module name `contrib_lfm2_src`, so no
test needs the repository root on `sys.path` or the folder installed.
`test/lfm2_test_utils.py` holds the shared helpers. `test/conftest.py` puts
`test/` on `sys.path`, registers the `integration` marker, and shuts down the
plugin's `MPExecutor` worker pool when the session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default `prepend` import mode gives
those files the same module name.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

One run on one `trn2.48xlarge` at TP 2 and LNC 1: the CPU unit tests, the
integration test, then the serve command under Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1` and `NEURON_LOGICAL_NC_CONFIG=1`) | 2 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [LiquidAI/LFM2-1.2B](https://huggingface.co/LiquidAI/LFM2-1.2B)
at revision `40f3da0d0164913923aee9462c23077868b816a3`. The integration test
read a local snapshot of that revision through `LFM2_1_2B_CHECKPOINT`; the
server loaded the Hub id with `--revision`, and the default branch held the
pinned revision.

Every worker logs `trn2, LNC 1`, 12.00 GiB of HBM per logical NeuronCore and
1.22 GiB of model weights per rank, and vLLM logs a KV cache of 133,568
tokens. The integration test and the server ran with
`NEURON_LOGICAL_NC_CONFIG=1 VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`,
and pytest with `--timeout=14400`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, default `neuron_native` backend | 39 passed, 0 failed, 0 skipped (25.25 s) |
| `test_model_accuracy[1-2048]` | TP 2, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts of 7 and 12 tokens × 16 greedy tokens | PASSED (106.469 s) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (125.016 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/lfm2` | Passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server: one 1,471-token prompt (a synthetic ledger of 51 trade records and a question), `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 1,471 prompt tokens, 512 completion tokens, `finish_reason` `length`, 5.3 s |

The long-prompt smoke checks the token counts and the finish reason only. The
first 60 characters of its completion are
`' This ledger provides a comprehensive record of trade activi'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0113 at token 3 | 0.0157 at token 0 | 0.0157 at token 0 | 0.0157 at token 0 | at token 1, gap 0.0000 |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0084 at token 10 | 0.0113 at token 1 | 0.0113 at token 1 | 0.0162 at token 2 | at token 13, gap 0.0000 |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0113 at token 3 | 0.0157 at token 0 | 0.0157 at token 0 | 0.0157 at token 0 | at token 1 in all 4 rows, gap 0.0000 |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0088 at token 6 | 0.0114 at token 2 | 0.0114 at token 2 | 0.0153 at token 2 | at token 13 in all 4 rows, gap 0.0000 |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). In `[4-2048]` the per-row maxima are the same in all 4 rows. Each
prompt has one argmax divergence against the CPU BF16 argmax, a tie in the
Neuron logits of the two tokens (gap 0.0000, within the 1-ULP bound).

Both cases pass on the per-prompt two-way check (2/2 prompts). The aggregate
σ-ratio is 0.8659 (`[1-2048]`) and 0.8743 (`[4-2048]`), also ≤ 1.0; `agg_bc`
is FAIL in both (the cross-prompt Bhattacharyya coefficient is below 0.99 at
6 generated tokens in `[1-2048]` and at 4 in `[4-2048]`, lowest 0.9754 at
token 3 in both).

Error against the FP32 reference, per prompt (maximum over the 16 generated
tokens). The log prints these metrics for batch row 0 only:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0138 | 0.0126 | 0.91x | 0.0162 | 0.0125 | 0.77x |
| `[1-2048]` | 2/2 | 0.0156 | 0.0154 | 0.99x | 0.0165 | 0.0169 | 1.02x |
| `[4-2048]` | 1/2 | 0.0138 | 0.0126 | 0.91x | 0.0162 | 0.0125 | 0.77x |
| `[4-2048]` | 2/2 | 0.0156 | 0.0164 | 1.05x | 0.0165 | 0.0165 | 1.00x |

Informational checks, not asserted: `pp_max_linf_1.5x` and `pp_max_l2_1.5x`
(the Neuron maximum below 1.5 × the CPU BF16 maximum) are 2/2 in both cases,
and so are the per-token checks `pp_tok_linf_1.5x`, `pp_tok_l2_1.5x`,
`pp_tok_linf_2.0x` and `pp_tok_l2_2.0x`. Token by token, the largest L-inf
ratio is 1.15x (prompt 1, token 2) in `[1-2048]` and 1.17x (prompt 2, token
13) in `[4-2048]`; the largest L2 ratio is 1.11x (prompt 1, token 2) and 1.15x
(prompt 2, token 4).

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. One request
with all 3 prompts at `max_tokens` 16 returned a prefix of each output.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris, but the largest city by population is actually Marse'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `'  \n    if n <= 0:  \n        return 0  \n    elif n == 1:  \n  '` |

### Exceptions

- Tensor-parallel degrees other than 2, LNC 2, and more than one node. The
  CPU unit tests build the model at TP 1, 4, 8 and 16 and check the weight
  loaders at TP 1 and 4; no device run covers them.
- Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- Logit accuracy beyond the two short prompts and their 16 decoded tokens:
  longer prompts, up to the 2,048-token model length, are untested for
  accuracy. The long-prompt serve smoke checks the token counts, not the
  logits.
- Segmented (chunked) prefill on device: it runs only in the CPU unit tests.
  Prefix caching, which needs it, is off in every tested configuration.
- Model lengths other than 2048 (the config allows 128,000 positions).
- The offline `LLM(...)` example under Usage was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length, block
  size, LNC and bucket arguments, from a local copy of the pinned revision and
  with its own registration and logit arguments.
- Sampled (non-greedy) on-device sampling.
- Quantization, the FP8 KV cache, LoRA, speculative decoding, data
  parallelism and prompt embeddings.
- Checkpoints other than `LiquidAI/LFM2-1.2B` at the pinned revision.
- Dataset evaluation (for example GSM8K), latency and throughput.
