# GPT-NeoX (EleutherAI/gpt-neox-20b, Text)

Serve [EleutherAI/gpt-neox-20b](https://huggingface.co/EleutherAI/gpt-neox-20b)
(architecture `GPTNeoXForCausalLM`) with vLLM on AWS Trainium through the
`vllm-neuron` plugin. gpt-neox-20b is a 20B-parameter dense decoder-only base
model: 44 layers, hidden size 6144, multi-head attention with 64 heads (head
size 96), a non-gated GELU MLP of size 24576 and a 50,432-id vocabulary with an
untied LM head. It differs from a Llama-style decoder in these places:

- LayerNorm with a bias in place of RMSNorm (`layer_norm_eps` 1e-5).
- A bias on the fused QKV projection, the output projection and both MLP
  projections.
- Partial RoPE: RoPE (base 10000) rotates only the first quarter of each head
  (`rotary_pct` 0.25, rotary dimension 24).
- A parallel residual: `x + attn(ln1(x)) + mlp(ln2(x))`.
- A non-gated MLP with the tanh approximation of GELU (`hidden_act:
  gelu_fast`): `dense_4h_to_h(gelu(dense_h_to_4h(x)))`.

The checkpoint stores float16 weights; the implementation computes in BF16.
The implementation is in `src/`, and [src/README.md](src/README.md) describes
the architecture, the implementation and the per-feature status.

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

The install adds a `vllm.general_plugins` entry point (`gpt_neox_neuron`).
vLLM calls it in every process it starts (the API server, the engine core and
each tensor-parallel worker), so `vllm serve` and `LLM(...)` with
`tensor_parallel_size` 8 find the model with no other setup.
`pip uninstall vllm-neuron-contrib-gpt-neox` removes the registration.

vLLM 0.32.0 maps `GPTNeoXForCausalLM` to its Transformers modeling backend
(`TransformersForCausalLM`). The install replaces that entry with this Neuron
implementation, which differs from the Transformers backend in these ways:

- It accepts a float16 or bfloat16 checkpoint with the parallel residual, the
  attention bias, untied embeddings, default RoPE and a tanh GELU (`gelu_fast`,
  `gelu_new` or `gelu_pytorch_tanh`), and rejects other variants. It rejects
  an FP8 KV cache.
- It rejects `max_num_batched_tokens` below `max_model_len` unless segmented
  prefill is on (see "Exceptions").
- It does not accept `inputs_embeds`, and it does not implement vLLM's LoRA
  interface.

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

The setup runs TP 8 at LNC 1 (`"logical_nc_config": 1`, the default of
vLLM Neuron 0.32.0.1.3.0). It uses 8 of the 128 logical NeuronCores of a
trn2.48xlarge (one Trainium2 chip), and each rank holds about 5.7 GB of BF16
weights (with the head padding from 96 to 128 dims) in its 12 GiB of HBM. The flag keeps LNC 1 where the environment
sets `NEURON_LOGICAL_NC_CONFIG=2`, for example under the Kubernetes Neuron
device plugin. `--max-num-batched-tokens` equals `--max-model-len`, so every
prompt prefills in one step. The prefill bucket (2,048 tokens) and the two
decode batch buckets (1 and 4) are the shapes of the two integration test
cases; each bucket compiles its own graph. `"all_greedy": true` makes
on-device sampling greedy for every request. The engine compiles its graphs
before it reports ready, so the command raises vLLM's start-up limit
(`VLLM_ENGINE_READY_TIMEOUT_S`, 600 seconds by default).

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

Without the install, register the factory from your script before you build
the engine (Option 1 in `contrib/README.md`): copy `src/` into your
application and call
`ModelRegistry.register_model("GPTNeoXForCausalLM", GPTNeoXForCausalLM)` with
the factory from `src/factory.py`. The engine-core and worker processes
inherit that registration only under the default `fork` start method, so do
not set `VLLM_WORKER_MULTIPROC_METHOD=spawn` on that path. The integration
test uses this option.

The Hub repository holds the weights twice, as 46 safetensors files and as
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
| Trn2                   | Device results pending (TP 8, LNC 1) | Not tested  |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/EleutherAI/gpt-neox-20b> at revision
  `c292233c833e336628618a88a648727eb3dff0a7`, which the tests pin. The
  checkpoint is licensed Apache 2.0 and stores float16 weights (about 41 GB
  of safetensors files).

Other `GPTNeoXForCausalLM` checkpoints have the same architecture, but none
was run. The implementation rejects a
checkpoint dtype other than float16 or bfloat16, `use_parallel_residual:
false`, an activation other than the tanh GELU, `attention_bias: false`, tied
embeddings, a RoPE type other than the default, a head size that is odd, that
does not divide the hidden size or that is larger than 128, and a TP size that
does not divide the heads, the intermediate size and the vocabulary (the 64
heads of `EleutherAI/gpt-neox-20b` allow TP 1, 2, 4, 8, 16, 32 and 64).

## Testing

Run each command from the repository root. Every contrib folder has a
`test_model.py`, so collect one model folder per pytest invocation (or pass
`--import-mode=importlib`).

The integration test serves the model through vLLM on Neuron and validates its
raw logits against a HuggingFace reference: two short prompts (6 and 11
tokens), 16 generated tokens each, at batch 1 and batch 4, with a 2,048-token
model length (`max_model_len`). The longest validated sequence is 27 tokens;
logit accuracy at longer contexts is untested. It runs TP 8 at LNC 1 on one
trn2.48xlarge. Set `GPT_NEOX_20B_CHECKPOINT` to a local copy of the pinned
revision, or let the test download it (about 41 GB):

```bash
pytest contrib/models/gpt_neox/test/integration/test_model.py \
    -v -s --timeout=10800
```

The test asserts `result.passed`: every prompt passes the two-way check
against `TOL_MAP` (the template's BF16 map, atol 1e-5), or the aggregate
σ-ratio is at most 1.0, or the aggregate Bhattacharyya check passes.

### Unit tests (CPU mode)

The unit tests run in CPU mode with no Neuron hardware, in about a minute.
They are 34 tests:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/gpt_neox/test/unit/ -v --timeout=1800
```

- `test_loading.py` (22 tests): vLLM's model protocol, the plugin entry point,
  the config parse of the raw and the transformers config, the factory checks
  (including the prefill-step, KV cache dtype and TP-size checks), the prefill
  KV write of a padding slot, the checkpoint key coverage, the TP 8
  weight-loader shapes on the first and the last rank, the pinned revision of
  this README, and the token counts of the two prompts of the integration
  test.
- `test_components.py` (10 tests): the partial-RoPE QKV layout against HF at
  TP 1 and TP 2, one decoder layer (prefill and 8 decode steps) against HF,
  the FP32 decode reduction, and the arguments that the decode attention and
  the MLP give the plugin's fused kernels.
- `test_tiny_e2e.py` (2 tests): a random-weight tiny GPT-NeoX (head size 96,
  rotary fraction 0.25, 4 KV heads per rank) served through `LLM(...)` at
  TP 2, through the NKI kernels in the simulator and through the torch
  fallback, compared with HF `GPTNeoXForCausalLM`.

The unit tests never download the weights. They fetch the config and tokenizer
files of the pinned revision and read the checkpoint's safetensors headers;
set `GPT_NEOX_20B_CHECKPOINT` to run them offline.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_gpt_neox_src`,
so the folder keeps working when it is copied into an application.
`test/conftest.py` puts `test/` on `sys.path` (for `_local_src` and
`gpt_neox_test_utils`), registers the `integration` marker, and shuts down the
plugin's worker pool at the end of the session.

### Optional: module tests

This folder has no `test/module/` tests. `test_components.py` compares the
QKV layout and a decoder layer with HF on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC
(`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`)
on one `trn2.48xlarge` at LNC 1 and TP 8.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending: the three prompts `The capital of France is`,
`1, 2, 3, 4, 5,` and `def fibonacci(n):` at `max_tokens` 32 and `temperature`
0, and one long-prompt request (a 1,472-token prompt, `max_tokens` 512) that
checks the prompt and completion lengths only.

### Exceptions

- **Other tensor-parallel sizes.** TP 8 is the only device setup. TP 2 runs
  in the CPU tests only; the other TP sizes are untested. At TP 4 and below,
  a rank holds more than 4,096 MLP intermediate columns, which the prefill MLP
  kernel does not accept with a bias, so the prefill MLP would run on the
  plugin's PyTorch fallback.
- **LNC 2, Trn3, and other plugin versions** are untested.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 6 and 11 tokens with 16 generated tokens (27 positions at most)
  under a 2,048-token `max_model_len`. Logit accuracy for longer sequences, up
  to the 2,048 positions, is untested; the long-prompt serve smoke checks only
  the prompt and completion lengths, not the output.
- **Context beyond 2,048 tokens.** `max_position_embeddings` is 2,048. A
  larger `--max-model-len` needs `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`, and it is
  untested.
- **Chunked and segmented prefill.** Every test sets `max_num_batched_tokens`
  to `max_model_len`, so each prompt prefills in one step. The segmented
  prefill path is in the code but untested. Without segmented prefill, the
  factory rejects `max_num_batched_tokens` below `max_model_len`.
- **Prefix caching** is untested; every test turns it off.
- **Quantization.** BF16 compute from the float16 checkpoint only. The
  factory rejects an FP8 KV cache.
- **Sampling.** The tests use greedy on-device sampling (`"all_greedy":
  true`); non-greedy on-device sampling is untested.
- **LoRA, speculative decoding, and dataset evaluation** are untested.
