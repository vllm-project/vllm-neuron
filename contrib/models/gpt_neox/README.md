# GPT-NeoX (EleutherAI/gpt-neox-20b, Text)

Serve [EleutherAI/gpt-neox-20b](https://huggingface.co/EleutherAI/gpt-neox-20b)
(architecture `GPTNeoXForCausalLM`) with vLLM on AWS Trainium through the
`vllm-neuron` plugin. gpt-neox-20b is a 20B-parameter dense decoder-only base
model. Compared with a Llama-style decoder it uses LayerNorm with a bias, a
bias on every projection, partial RoPE (the first quarter of each 96-dim
head), a parallel residual and a non-gated tanh-GELU MLP. The checkpoint
stores float16 weights; the implementation computes in BF16. The
implementation is in `src/`, and [src/README.md](src/README.md) describes the
architecture, the implementation and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder as a vLLM plugin (Option 3 in
[contrib/README.md](../../README.md)):

```bash
pip install -e contrib/models/gpt_neox
```

The install adds a `vllm.general_plugins` entry point (`gpt_neox_neuron`)
that vLLM runs in every process it starts, so `vllm serve` and `LLM(...)` find
the model with no other setup. vLLM 0.32.0 maps `GPTNeoXForCausalLM` to its
Transformers modeling backend; the entry point replaces that entry with this
Neuron implementation, and `pip uninstall vllm-neuron-contrib-gpt-neox`
removes the registration. Unlike the Transformers backend, this
implementation rejects some checkpoint variants and engine settings (see
"Example Checkpoints" and "Exceptions").

### Serve with the OpenAI-compatible server

```bash
VLLM_ENGINE_READY_TIMEOUT_S=7200 \
vllm serve EleutherAI/gpt-neox-20b \
    --revision c292233c833e336628618a88a648727eb3dff0a7 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --block-size 32 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

The command runs TP 8 at LNC 1 on 8 of the 128 logical NeuronCores of a
trn2.48xlarge. `"logical_nc_config": 1` (the default) keeps LNC 1 where the
environment sets `NEURON_LOGICAL_NC_CONFIG=2`, for example under the
Kubernetes Neuron device plugin. `--max-num-batched-tokens` equals
`--max-model-len`, so every prompt prefills in one step. The prefill bucket
(2,048 tokens) and the decode batch buckets (1 and 4) are the shapes of the
two integration test cases. The engine compiles each bucket before it reports
ready, so the command raises `VLLM_ENGINE_READY_TIMEOUT_S` (600 seconds by
default).

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "EleutherAI/gpt-neox-20b",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

gpt-neox-20b is a base model, not a chat model, so use the completions
endpoint.

### Offline inference with the Python API

With the package installed, `LLM(...)` resolves the architecture by itself:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="EleutherAI/gpt-neox-20b",
    revision="c292233c833e336628618a88a648727eb3dff0a7",
    tensor_parallel_size=8,
    dtype="bfloat16",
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
            "num_seqs_buckets": [1, 4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application and call
`ModelRegistry.register_model("GPTNeoXForCausalLM", GPTNeoXForCausalLM)` with
the factory from `src/factory.py` before you build the engine (Option 1 in
`contrib/README.md`; the integration test does this). The engine-core and
worker processes inherit that registration only under the default `fork`
start method, so do not set `VLLM_WORKER_MULTIPROC_METHOD=spawn` on that path.

The Hub repository holds the weights twice, as safetensors files and as
`pytorch_model*.bin` files (about 41 GB each). The model reads only the
safetensors files. To download only what it reads:

```bash
hf download EleutherAI/gpt-neox-20b \
    --revision c292233c833e336628618a88a648727eb3dff0a7 \
    --include "*.json" "*.txt" "*.safetensors" \
    --local-dir ./gpt-neox-20b
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the other
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

Everything outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/EleutherAI/gpt-neox-20b> at revision
  `c292233c833e336628618a88a648727eb3dff0a7`, which the tests pin. The
  checkpoint is licensed Apache 2.0 and stores float16 weights (about 41 GB
  of safetensors files).

Other `GPTNeoXForCausalLM` checkpoints have the same architecture, but none
was run. The implementation accepts a float16 or bfloat16 checkpoint with the
parallel residual, the attention bias, untied embeddings, default RoPE and a
tanh GELU (`gelu_fast`, `gelu_new` or `gelu_pytorch_tanh`). It rejects other
variants, a head size that is odd, that does not divide the hidden size or
that is larger than 128, and a TP size that does not divide the heads, the
intermediate size and the vocabulary (the 64 heads of
`EleutherAI/gpt-neox-20b` allow TP 1, 2, 4, 8, 16, 32 and 64).

## Testing

Run each command from the repository root. Every contrib folder has a
`test_model.py`, so collect one model folder per pytest invocation (or pass
`--import-mode=importlib`).

The integration test serves the model through vLLM on Neuron at TP 8 and
LNC 1 on one trn2.48xlarge, and validates its raw logits against a HuggingFace
reference: two prompts (6 and 11 tokens), 16 generated tokens each, at batch 1
and batch 4, with a 2,048-token `max_model_len`. Set `GPT_NEOX_20B_CHECKPOINT`
to a local copy of the pinned revision, or let the test download it (about
41 GB):

```bash
pytest contrib/models/gpt_neox/test/integration/test_model.py \
    -v -s --timeout=10800
```

The test asserts `result.passed` with the template's BF16 `TOL_MAP` (atol
1e-5). Because `result.passed` can pass on an aggregate score alone, it then
asserts `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every prompt: the largest
Neuron error against the FP32 reference is below 1.5 × the largest CPU BF16
error against FP32, in L-inf and in L2.

### Unit tests (CPU mode)

The unit tests run in CPU mode with no Neuron hardware:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/gpt_neox/test/unit/ -v --timeout=1800
```

- `test_loading.py` (22 tests): vLLM's model protocol, the plugin entry point,
  the config parse, the factory checks, the prefill KV write of a padding
  slot, the checkpoint key coverage, the TP 8 weight-loader shapes, the pinned
  revision in this README and the token counts of the integration prompts.
- `test_components.py` (10 tests): the partial-RoPE QKV layout at TP 1 and
  TP 2 and one decoder layer (prefill and 8 decode steps) against HF, the FP32
  decode reduction, and the arguments given to the plugin's fused kernels.
- `test_tiny_e2e.py` (2 tests): a random-weight tiny GPT-NeoX (head size 96,
  rotary fraction 0.25) served through `LLM(...)` at TP 2, through the NKI
  kernels in the simulator and through the torch fallback, against HF.

The unit tests read the config, the tokenizer files and the safetensors
headers of the pinned revision, never the weights; set
`GPT_NEOX_20B_CHECKPOINT` to run them offline.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_gpt_neox_src`,
so the folder keeps working when it is copied into an application.
`test/conftest.py` puts `test/` on `sys.path`, registers the `integration`
marker, and shuts down the plugin's worker pool at the end of the session.
There are no `test/module/` tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `EleutherAI/gpt-neox-20b` at the pinned revision
`c292233c833e336628618a88a648727eb3dff0a7`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, no Neuron device | 34 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, single-step prefill, 2 prompts (6 and 11 tokens) × 16 greedy tokens | PASSED, two-way validation 1/2 prompts |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, two-way validation 1/2 prompts |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,465-token prompt (a synthetic ledger of 54 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,465 prompt tokens, 512 completion tokens (1,977 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]`, `[4-2048]` | 1/2, `The color of the sky is` | FAILED | 0.0457 (> 0.03) at token 3 | 0.0457 at token 3 | 0.0592 at token 3 | 0.0906 (> 0.09) at token 3 | 0.0000 (no divergence) |
| `[1-2048]`, `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0164 at token 7 | 0.0228 at token 7 | 0.0304 at token 12 | 0.0311 at token 15 | 0.5000 at token 3 (within 1 ULP) |

Both cases, and all 4 batch rows of `[4-2048]`, give the same values, and both
passed on the aggregate `agg_sigma_ratio` (0.7227, against 1.0) together with
the asserted `pp_max_linf_1.5x` and `pp_max_l2_1.5x` (2/2 in both), not on the
per-prompt two-way check (1/2 prompts); `agg_bc` failed in both. Prompt 1 is
over K5 and All only at generated token 3 (0 is the first), where the CPU BF16
reference is 0.1058 (L-inf) and 0.0636 (L2) from FP32 and Neuron is 0.0382 and
0.0250. Prompt 2's argmax differs from the reference's at generated tokens 3
and 15, with gaps of 0.5000 and 0.0000 between the two competing Neuron
logits, within 1 BF16 ULP.

Error against the FP32 reference, max over the 16 generated tokens of batch
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]`, `[4-2048]` | 1/2 | 0.1058 (token 3) | 0.0457 (token 13) | 0.43x | 0.0636 (token 3) | 0.0300 (token 13) | 0.47x |
| `[1-2048]`, `[4-2048]` | 2/2 | 0.0355 (token 10) | 0.0310 (token 10) | 0.87x | 0.0196 (token 10) | 0.0155 (token 7) | 0.79x |

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris.\n\nThe capital of France is Paris.\n\nThe capital of Fra'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

The long-prompt completion starts
`'\n\nRecord 1: On day 126, the depot in Quito weighed 955 units'`.

### Exceptions

- **Prompt 1 is over the two-way K5 and All bounds** at generated token 3 in
  both cases; both cases pass on the aggregate σ-ratio.
- **Not tested on device:** TP degrees other than 8 (TP 2 runs only in the CPU
  unit tests), LNC 2 (or a preset `NEURON_LOGICAL_NC_CONFIG=2`), Trn3, and
  vLLM Neuron versions other than 0.32.0.1.3.0.
- **Context length:** logit accuracy is validated up to 27 positions (11 + 16)
  only. A `--max-model-len` above 2,048 (`max_position_embeddings`) needs
  `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` and is untested.
- **Not tested:** logit-test batch sizes other than 1 and 4, prefix caching,
  chunked and segmented prefill, speculative decoding and non-greedy sampling.
- **Not supported:** quantized weights, `inputs_embeds` and vLLM's LoRA
  interface. The factory rejects an FP8 KV cache, and `max_num_batched_tokens`
  below `max_model_len` without segmented prefill.
- **No dataset evaluation and no performance figures.** The serve outputs are
  not checked against a reference, and the offline `LLM(...)` example under
  Usage was not run as written.
