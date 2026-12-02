# GPT-2 (openai-community/gpt2, Text)

Serve [openai-community/gpt2](https://huggingface.co/openai-community/gpt2)
(architecture `GPT2LMHeadModel`) with vLLM on AWS Trainium through the
`vllm-neuron` plugin. openai-community/gpt2 is the 124M-parameter GPT-2 base
model: 12 layers, hidden size 768, multi-head attention with 12 heads (head
size 64), a non-gated GELU MLP of size 3072, a learned 1,024-position table
and a 50,257-id vocabulary with an LM head tied to the token embedding. It
differs from a Llama-style decoder in these places:

- LayerNorm with a bias in place of RMSNorm (`layer_norm_epsilon` 1e-5).
- Learned absolute position embeddings (`wpe`) in place of RoPE.
- A bias on the fused QKV projection (`c_attn`), the output projection and
  both MLP projections. The weights use the Conv1D `[in, out]` layout.
- A non-gated MLP with the tanh approximation of GELU (`activation_function:
  gelu_new`): `c_proj(gelu(c_fc(x)))`.
- A tied LM head: the checkpoint has no `lm_head.weight`.

The checkpoint stores float32 weights; the implementation casts them to BF16
at load and computes in BF16, with an FP32 residual stream and FP32 logits
(see [src/README.md](src/README.md)). The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the implementation
and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder as a vLLM plugin (Option 3 in
[contrib/README.md](../../README.md)):

```bash
pip install -e contrib/models/gpt2
```

The install adds a `vllm.general_plugins` entry point (`gpt2_neuron`). vLLM
calls it in every process it starts (the API server, the engine core and each
tensor-parallel worker), so `vllm serve` and `LLM(...)` with
`tensor_parallel_size` 2 find the model with no other setup.
`pip uninstall vllm-neuron-contrib-gpt2` removes the registration.

vLLM 0.32.0 ships its own `GPT2LMHeadModel`. The install replaces that entry
with this Neuron implementation, which differs from vLLM's class in these
ways:

- It accepts only a BF16 model dtype (`--dtype bfloat16`), the tanh GELU
  (`gelu_new`, `gelu_pytorch_tanh` or `gelu_fast`), the standard
  `1/sqrt(head_dim)` attention scale and tied embeddings, and rejects other
  variants (see "Example Checkpoints"). It rejects an FP8 KV cache.
- It rejects `max_num_batched_tokens` below `max_model_len` unless segmented
  prefill is on, and a `max_model_len` above the 1,024 positions (see
  "Exceptions").
- It does not support pipeline parallelism, which vLLM's class supports.

### Serve with the OpenAI-compatible server

```bash
VLLM_ENGINE_READY_TIMEOUT_S=3600 \
vllm serve openai-community/gpt2 \
    --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 1024 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 4 \
    --block-size 32 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [1024], "num_seqs_buckets": [1, 4]}}'
```

The setup runs TP 2 at LNC 1 (`"logical_nc_config": 1`, the default of
vLLM Neuron 0.32.0.1.3.0). It uses 2 of the 128 logical NeuronCores of a
trn2.48xlarge (2 physical NeuronCores), and each rank holds about 0.2 GB of
BF16 weights in its 12 GiB of HBM. The flag keeps LNC 1 where the environment
sets `NEURON_LOGICAL_NC_CONFIG=2`, for example under the Kubernetes Neuron
device plugin. `--dtype bfloat16` selects the dtype that the factory
requires; the checkpoint config sets no dtype. `--max-model-len` is the
model's 1,024 positions (`n_positions`), the largest length that the factory
accepts, and `--max-num-batched-tokens` equals it, so every prompt prefills in
one step.
The prefill bucket (1,024 tokens) and the two decode batch buckets (1 and 4)
are the shapes of the two integration test cases; each bucket compiles its own
graph. `"all_greedy": true` makes on-device sampling greedy for every
request. The engine compiles its graphs before it reports ready, so the
command raises vLLM's start-up limit (`VLLM_ENGINE_READY_TIMEOUT_S`, 600
seconds by default).

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "openai-community/gpt2",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

GPT-2 is a base model with no chat template, so use the completions endpoint.

### Offline inference with the Python API

With the package installed, `LLM(...)` resolves the architecture by itself:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="openai-community/gpt2",
    revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
    tensor_parallel_size=2,
    dtype="bfloat16",
    max_model_len=1024,
    max_num_batched_tokens=1024,
    max_num_seqs=4,
    block_size=32,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [1024],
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
`ModelRegistry.register_model("GPT2LMHeadModel", GPT2LMHeadModel)` with the
factory from `src/factory.py`. The engine-core and worker processes inherit
that registration only under the default `fork` start method, so do not set
`VLLM_WORKER_MULTIPROC_METHOD=spawn` on that path. The integration test uses
this option.

The Hub repository holds the weights in several formats (safetensors,
PyTorch pickle, TensorFlow, Flax, TFLite, ONNX and Rust). The model reads only
`model.safetensors` (about 550 MB). To download only what it reads:

```bash
hf download openai-community/gpt2 \
    --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e \
    --include "*.json" "*.txt" "model.safetensors" \
    --local-dir ./gpt2
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the other
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Device results pending (TP 2, LNC 1) | Not tested  |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/openai-community/gpt2> at revision
  `607a30d783dfa663caf39e06633721c8d4cfcd7e`, which the tests pin. The
  checkpoint is licensed MIT and stores float32 weights (one 548 MB
  safetensors file).

Other `GPT2LMHeadModel` checkpoints have the same architecture, but none was
run. The implementation rejects a model dtype other than BF16, an activation
other than the tanh GELU, `scale_attn_by_inverse_layer_idx: true`,
`scale_attn_weights: false`, `add_cross_attention: true`,
`tie_word_embeddings: false`, a hidden size that the head count does not
divide, a `max_model_len` above `n_positions`, and a TP size that does not divide the heads and the MLP size or that
gives an odd head count per rank (the 12 heads of `openai-community/gpt2`
allow TP 1, 2 and 6).

## Testing

Run each command from the repository root. Every contrib folder has a
`test_model.py`, so collect one model folder per pytest invocation (or pass
`--import-mode=importlib`).

The integration test serves the model through vLLM on Neuron and validates its
raw logits against a HuggingFace reference: two short prompts (6 and 11
tokens), 16 generated tokens each, at batch 1 and batch 4, with a 1,024-token
model length (`max_model_len`). The longest validated sequence is 27 tokens;
logit accuracy at longer contexts is untested. It runs TP 2 at LNC 1 on one
trn2.48xlarge. Set `GPT2_CHECKPOINT` to a local copy of the pinned revision,
or let the test download it:

```bash
pytest contrib/models/gpt2/test/integration/test_model.py \
    -v -s --timeout=3600
```

The test asserts `result.passed`: every prompt passes the two-way check
against `TOL_MAP` (the template's BF16 map, atol 1e-5), or the aggregate
σ-ratio is at most 1.0, or the aggregate Bhattacharyya check passes.

### Unit tests (CPU mode)

The unit tests run in CPU mode with no Neuron hardware, in about a minute.
They are 34 tests:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/gpt2/test/unit/ -v --timeout=1800
```

- `test_loading.py` (30 tests): vLLM's model protocol, the plugin entry point
  and its lazy registration, the config parse of the raw config, its path and
  the transformers config, the factory checks (activation, attention scale,
  cross-attention, untied embeddings, model dtype, TP size, model length, KV
  cache dtype and prefill steps), the prefill KV write of a padding slot, the
  checkpoint key coverage, the TP 2 weight shards of layer 0 against the
  checkpoint tensors, the pinned revision of both READMEs, and the token
  counts of the two prompts of the integration test.
- `test_e2e_cpu.py` (4 tests), each through `LLM(...)` at TP 2 and compared
  with HF `GPT2LMHeadModel` (teacher forced, FP32 and BF16): a random-weight
  tiny GPT-2 (4 KV heads per rank, a padded 1,000-id vocabulary) through the
  NKI kernels in the simulator and through the torch fallback; one
  random-weight layer at the shapes of `openai-community/gpt2` through the NKI
  kernels in the simulator, with every torch fallback of the fused kernels
  turned into an error; and the pinned checkpoint with the two integration
  prompts in one batch of 2 through the torch fallback.

The unit tests read the files of the pinned revision; set `GPT2_CHECKPOINT`
to run them offline, or let them download about 550 MB.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_gpt2_src`, so
the folder keeps working when it is copied into an application.
`test/conftest.py` puts `test/` on `sys.path` (for `_local_src` and
`gpt2_test_utils`), registers the `integration` marker, and shuts down the
plugin's worker pool at the end of the session.

### Optional: module tests

This folder has no `test/module/` tests. `test_e2e_cpu.py` runs the full
model on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC
(`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`)
on one `trn2.48xlarge` at LNC 1 and TP 2.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending: the three prompts `The capital of France is`,
`1, 2, 3, 4, 5,` and `def fibonacci(n):` at `max_tokens` 32 and `temperature`
0, and one long-prompt request (a prompt of up to 704 tokens, `max_tokens`
256) that checks the prompt and completion lengths only.

### Exceptions

- **Other tensor-parallel sizes.** TP 2 is the only device setup and the only
  setup of the CPU end-to-end tests. TP 1 and TP 6 pass the factory checks but
  are untested.
- **LNC 2, Trn3, and other plugin versions** are untested.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 6 and 11 tokens with 16 generated tokens (27 positions at most)
  under a 1,024-token `max_model_len`. Logit accuracy for longer sequences, up
  to the 1,024 positions, is untested; the long-prompt serve smoke checks only
  the prompt and completion lengths, not the output.
- **Context beyond 1,024 tokens.** The learned position table has 1,024 rows
  (`n_positions`), so the factory rejects a `max_model_len` above 1,024.
- **Chunked and segmented prefill.** Every test sets `max_num_batched_tokens`
  to `max_model_len`, so each prompt prefills in one step. The segmented
  prefill path is in the code but untested. Without segmented prefill, the
  factory rejects `max_num_batched_tokens` below `max_model_len`.
- **Prefix caching** is untested; every test turns it off.
- **Quantization.** BF16 compute from the float32 checkpoint only. The
  factory rejects an FP8 KV cache.
- **Sampling.** The tests use greedy on-device sampling (`"all_greedy":
  true`); non-greedy on-device sampling is untested.
- **Prompt embeddings (`inputs_embeds`), LoRA, speculative decoding, and
  dataset evaluation** are untested.
