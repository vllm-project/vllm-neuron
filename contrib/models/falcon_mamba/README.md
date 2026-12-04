# FalconMamba (Text)

Serve [falcon-mamba-7b](https://huggingface.co/tiiuae/falcon-mamba-7b)
(`FalconMambaForCausalLM`) with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, in BF16 with tensor parallelism. FalconMamba is a
Mamba-1 selective state space model: each of its 64 layers is a gated mixer
with a causal depthwise convolution, weightless RMSNorms on the time step, `B`
and `C`, and a selective scan, and it has no attention. The implementation is
in `src/`, and [src/README.md](src/README.md) describes the architecture, the
state layout, the kernel, the numerics and the feature status.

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
pip install -e contrib/models/falcon_mamba
```

The install adds a `vllm.general_plugins` entry point that registers
`FalconMambaForCausalLM` in every vLLM process, so `vllm serve` and `LLM(...)`
find it with no other setup. vLLM maps `FalconMambaForCausalLM` to its own
`MambaForCausalLM` class; while this folder is installed, the entry point
replaces vLLM's class for that architecture, and
`pip uninstall vllm-neuron-contrib-falcon-mamba` removes the replacement.
vLLM's class declares the model attention-free and keeps its state in vLLM's
Mamba state cache. This implementation instead keeps the state of each request
in the first block of an ordinary paged cache (see
[src/README.md](src/README.md)), which is why it needs 32-token blocks and
cannot use prefix caching.

The checkpoint is released under the TII Falcon-Mamba License 2.0
(`license: other` on the Hub, terms at
<https://falconllm.tii.ae/falcon-mamba-7b-terms-and-conditions.html>). Read
the license before you use the weights.

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 8 at LNC 1 on one `trn2.48xlarge` (8 of
its 128 logical NeuronCores), a 2048-token model length, up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=10800 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
vllm serve tiiuae/falcon-mamba-7b \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 080ad94b3619e2c2d0afa59bafdc6113465b7006 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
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
  `huggingface_hub.snapshot_download("tiiuae/falcon-mamba-7b", revision="080ad94b3619e2c2d0afa59bafdc6113465b7006")`
  returns as the model.
- `--dtype bfloat16` is the dtype of the checkpoint; the factory refuses a
  serving dtype other than BF16.
- `"logical_nc_config": 1` sets LNC 1 explicitly, because a Kubernetes Neuron
  device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`. At TP 8 a rank holds
  about 1.8 GB of the 14.5 GB of BF16 weights.
- `--block-size 32` is the block of the state layout (also the Neuron
  default); the factory refuses another block size.
- `--no-enable-prefix-caching` is required: the factory refuses prefix
  caching.
- `--max-num-batched-tokens` equals the model length, so every prompt is
  prefilled in one step, as in the tests.
- The two bucket lists compile one prefill graph (2048 tokens; shorter
  prompts are padded to it) and one decode graph (batch 4).
- `all_greedy` selects greedy on-device sampling, which the tests use.
- The first start compiles the Neuron graphs. The two environment variables
  raise vLLM's engine startup timeout and the per-graph compile timeout (600 s
  each by default) for a cold compile.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "tiiuae/falcon-mamba-7b",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/falcon_mamba), the
# plugin entry point registers FalconMambaForCausalLM in every vLLM process.
llm = LLM(
    model="tiiuae/falcon-mamba-7b",
    revision="080ad94b3619e2c2d0afa59bafdc6113465b7006",
    dtype="bfloat16",
    tensor_parallel_size=8,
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
`ModelRegistry.register_model("FalconMambaForCausalLM", FalconMambaForCausalLM)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). That registration reaches vLLM's
engine-core and worker processes only through the default `fork` start
method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` (see
`test/unit/test_tiny_e2e.py`). `vllm_neuron/envs.py` lists the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 8, LNC 1) | Not tested |

The code in this folder has run on 0.32.0.1.3.0 only, in the Neuron Deep
Learning Container named under Usage: vLLM 0.32.0, transformers 5.17.0, torch
2.13.0, Python 3.14. Everything outside the tested cell is untested, not
known-broken.

## Example Checkpoints

- <https://huggingface.co/tiiuae/falcon-mamba-7b> at revision
  `080ad94b3619e2c2d0afa59bafdc6113465b7006`, the revision the tests pin
  (TII Falcon-Mamba License 2.0).

No other `FalconMambaForCausalLM` checkpoint was run. The factory refuses
`use_bias=True`, a `hidden_act` other than `silu`, a `quantization_config`, a
`neuron_config` quantization other than `bf16`, a serving dtype other than
BF16, a block size other than 32, a KV cache dtype other than BF16, prefix
caching and speculative decoding. The model refuses a tensor-parallel degree
that does not divide the 8,192 mixer channels and the vocabulary of 65,024.

## Testing

### Integration test

The integration test reads the checkpoint from `FALCON_MAMBA_7B_CHECKPOINT` (a
local directory with the pinned revision), or downloads the JSON and
safetensors files of the pinned revision from the HuggingFace Hub (about
14.5 GB). It serves the model through vLLM on Neuron at TP 8 and LNC 1 on one
`trn2.48xlarge`, batch 1 and batch 4 at a 2048-token model length, and
validates the raw logits of 16 decoded tokens for each of two short prompts
against a HuggingFace reference (`multi_prompt_logit_validation`, FP32 and
BF16 HF against Neuron) with the template's BF16 tolerance map. Batch 4 runs
four copies of each prompt. Each prompt is prefilled in one step. The test
asserts `result.passed`: every prompt passes the two-way check, or the
aggregate three-way score passes. Longer prompts, up to the 2,048-token model
length, are untested for accuracy.

```bash
FALCON_MAMBA_7B_CHECKPOINT=/data/falcon-mamba-7b \
VLLM_ENGINE_READY_TIMEOUT_S=10800 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    pytest contrib/models/falcon_mamba/test/integration/test_model.py \
    -v -s --timeout=10800
```

The test registers the factory itself (it does not need the `pip install`).
The registration reaches the engine processes through the `fork` start
method, so the test fails if `VLLM_WORKER_MULTIPROC_METHOD` selects another
one. The HF references run on the host CPU: the FP32 reference needs about
29 GB of host memory.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/falcon_mamba/test/unit -v
```

- `test_loading.py` (36 tests): the entry point and the `ModelRegistry`
  entry; the config parse of the pinned `config.json`; the factory refusals
  of the checkpoint config and of the engine settings; the model built on the
  meta device at TP 1, 2, 4, 8 and 16 with the shard shapes of every layer,
  and refused at TP 127 and 1024; the state cache declaration and binding;
  the checkpoint mappings (untied and tied, and against the 643 tensor names
  of the checkpoint index); the `in_proj` and `A` loaders; and a TP 2 CPU
  `load_weights` of a tiny random-weight checkpoint.
- `test_state_cache.py` (9 tests): the state layout in the paged cache: the
  head count, the FP32 round trip through the BF16 K and V blocks, the state
  block of padding rows, and whole-block writes.
- `test_components.py` (6 tests): one mixer at TP 2 against the HF
  `FalconMambaMixer` through its cache (two right-padded prefills, then
  batched decode with a padding row), a chunked prefill against one prefill,
  the linear scan NKI kernel in the NKI simulator, and the decay and softplus
  against FP64.
- `test_tiny_e2e.py` (5 tests): a tiny random-weight BF16 FalconMamba
  checkpoint through `LLM(...)` at TP 2: one prompt, two prompts in one decode
  batch (on Model Runner V1 through the NKI kernel in the simulator and
  through the torch loop, and on Model Runner V2 compiled), and a 150-token
  prompt prefilled in three steps. The raw logits of every vocabulary id are
  checked against FP32 and BF16 HF `FalconMambaForCausalLM` references.

This folder has no module tests.

### Test layout

Every test reaches the implementation through `test/_local_src.py`, which
loads `src/` by file location under the module name
`contrib_falcon_mamba_src`, so no test needs the repository root on
`sys.path` or the folder installed. `test/falcon_mamba_test_utils.py` holds
the shared helpers. `test/conftest.py` puts `test/` on `sys.path`, registers
the `integration` marker, and shuts down the plugin's `MPExecutor` worker pool
when the session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default `prepend` import mode gives
those files the same module name.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-04)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [tiiuae/falcon-mamba-7b](https://huggingface.co/tiiuae/falcon-mamba-7b)
at revision `080ad94b3619e2c2d0afa59bafdc6113465b7006`, a local snapshot
through `FALCON_MAMBA_7B_CHECKPOINT` for the integration test and the Hub id
with `--revision` for the server. Every engine ran on the V2 Neuron model
runner.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, no checkpoint | 56 passed, 0 failed, 0 skipped (36 `test_loading.py`, 9 `test_state_cache.py`, 6 `test_components.py`, 5 `test_tiny_e2e.py`) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts of 6 and 11 tokens × 16 greedy tokens | PASSED in 603.8 s, on the per-prompt two-way check (2/2 prompts within the bounds) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED in 1,085.6 s, on the per-prompt two-way check (2/2 prompts within the bounds in all 4 rows) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/falcon_mamba`, `/v1/completions`, `temperature` 0, `max_tokens` 32 | Passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server: one 1,450-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 1,450 prompt tokens in one prefill step, 512 completion tokens (1,962 of the 2,048 positions), `finish_reason` `length`, 151.0 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0044 at token 3 | 0.0057 at token 8 | 0.0057 at token 8 | 0.0058 at token 13 | 0.5000 at token 15 |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0069 at token 7 | 0.0075 at token 2 | 0.0075 at token 2 | 0.0075 at token 2 | 0.5000 at token 6 |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0081 at token 7 (row 3) | 0.0081 at token 7 (row 3) | 0.0081 at token 7 (row 3) | 0.0081 at token 7 (row 3) | 0.5000 at token 15 in all 4 rows |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0076 at token 2 (row 0) | 0.0081 at token 7 (row 0) | 0.0081 at token 7 (row 0) | 0.0081 at token 7 (row 0) | 0.0000 at token 2 in all 4 rows; 0.5000 at token 6 in rows 0 and 3 |

Neuron against the CPU BF16 reference over the 16 generated tokens of each
prompt (token 0 is the first; the `[4-2048]` maxima are over the 4 rows). Both
cases pass on the per-prompt two-way check: 2/2 prompts within every bound.
They do not pass on the aggregate score: the aggregate σ-ratio is 1.0496
(`[1-2048]`) and 1.0153 (`[4-2048]`), above 1.0, and `agg_bc` is FAIL in
both; `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both. At each
divergence Neuron picks a different token than the CPU BF16 reference, and
Neuron's logits for the two tokens differ by 0.5000, or are equal (0.0000), so
the gap is within one BF16 ULP; the validation then continues along the
reference tokens.

Error against the FP32 reference, max over the 16 generated tokens (the
`[4-2048]` rows are batch row 0):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0070 | 0.0058 | 0.83x | 0.0055 | 0.0044 | 0.80x |
| `[1-2048]` | 2/2 | 0.0044 | 0.0046 | 1.05x | 0.0024 | 0.0027 | 1.13x |
| `[4-2048]` | 1/2 | 0.0070 | 0.0052 | 0.74x | 0.0055 | 0.0031 | 0.56x |
| `[4-2048]` | 2/2 | 0.0044 | 0.0046 | 1.05x | 0.0024 | 0.0031 | 1.29x |

#### Serve smoke

| Prompt | `/v1/completions`, `temperature` 0, `max_tokens` 32: first 60 characters |
|---|---|
| `The capital of France is` | `' Paris.\nThe capital of Germany is Berlin.\nThe capital of Ita'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

A batched request of the three prompts (`max_tokens` 16) returned a prefix of
the same three texts. The long-prompt smoke checks the token counts and the
finish reason only; its greedy completion starts
`'The given ledger records the trade activities of 52 depots o'`.

### Exceptions

- **Device:** TP 8, LNC 1, one `trn2.48xlarge` only. Other TP degrees (built
  on the meta device at TP 1, 2, 4 and 16 and run at TP 2 in the CPU unit
  tests), LNC 2, more than one node, Trn3 and vLLM Neuron versions other than
  0.32.0.1.3.0 are untested.
- **Context:** logits are checked on two short prompts (6 and 11 tokens) × 16
  generated tokens at model length 2,048, batch 1 and batch 4. Longer prompts
  are untested for accuracy (the long-prompt smoke checks no logits), and so
  are other model lengths and batch sizes.
- **Not supported:** prefix caching, speculative decoding, quantization, the
  FP8 KV cache, prompt embeddings (all refused), LoRA and data parallelism.
- **Untested on Neuron:** chunked prefill (CPU unit tests only), non-greedy
  on-device sampling and async scheduling (off in every run).
- **Also untested:** checkpoints other than `tiiuae/falcon-mamba-7b` at the
  pinned revision, and the offline `LLM(...)` example as written.
- **No dataset evaluation (accuracy-benchmark score) and no performance figures.**
