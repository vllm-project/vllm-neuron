# OLMo (Text)

Serve the original OLMo text model (`allenai/OLMo-1B-hf`, architecture
`OlmoForCausalLM`) with vLLM on AWS Trainium through the `vllm-neuron` plugin.
This is the first OLMo release in the transformers format, not OLMo 2 (see
`contrib/models/olmo2` for that, a separate architecture). The implementation
is in `src/`, and `src/README.md` describes the architecture and the
per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder as a vLLM plugin (Option 3 in
[contrib/README.md](../../README.md)):

```bash
pip install -e contrib/models/olmo
```

The install adds a `vllm.general_plugins` entry point (`olmo_neuron`). vLLM
calls it in every process it starts (the API server, the engine core and each
tensor-parallel worker), so `vllm serve` and `LLM(...)` with
`tensor_parallel_size` 8 find the model with no other setup.
`pip uninstall vllm-neuron-contrib-olmo` removes the registration.

vLLM 0.32.0 maps `OlmoForCausalLM` to its Transformers modeling backend
(`TransformersForCausalLM`). The install replaces that entry with this Neuron
implementation, which differs from the Transformers backend in these ways:

- It rejects a checkpoint that sets `clip_qkv`, an attention bias, or a RoPE
  type other than the default, and it rejects an FP8 KV cache.
- It rejects `max_num_batched_tokens` below `max_model_len` unless segmented
  prefill is on (see "Exceptions").
- It does not accept `inputs_embeds`, and it does not implement vLLM's LoRA
  interface.

### Serve with the OpenAI-compatible server

```bash
vllm serve allenai/OLMo-1B-hf \
    --revision aee7752d9c08ee4775e9b0091426d8410e8f6a89 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --block-size 32 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}}}'
```

The setup runs TP 8 at LNC 1 (`"logical_nc_config": 1`, the default of
vLLM Neuron 0.32.0.1.3.0). It uses 8 of the 128 logical NeuronCores of a
trn2.48xlarge (one Trainium2 chip). The flag keeps LNC 1 where the
environment sets `NEURON_LOGICAL_NC_CONFIG=2`, for example under the
Kubernetes Neuron device plugin. `--max-num-batched-tokens` equals
`--max-model-len`, so every prompt prefills in one step.
`"all_greedy": true` makes on-device sampling greedy for every request.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "allenai/OLMo-1B-hf",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

With the package installed, `LLM(...)` resolves the architecture by itself:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="allenai/OLMo-1B-hf",
    revision="aee7752d9c08ee4775e9b0091426d8410e8f6a89",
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
        "neuron_config": {"on_device_sampling_config": {"all_greedy": True}},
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
`ModelRegistry.register_model("OlmoForCausalLM", OlmoForCausalLM)` with the
factory from `src/factory.py`. The engine-core and worker processes inherit
that registration only under the default `fork` start method, so do not set
`VLLM_WORKER_MULTIPROC_METHOD=spawn` on that path. The integration test uses
this option.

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

- <https://huggingface.co/allenai/OLMo-1B-hf> at revision
  `aee7752d9c08ee4775e9b0091426d8410e8f6a89`, which the tests pin. The
  checkpoint is licensed Apache 2.0 and stores FP32 weights (about 4.7 GB).

Other `OlmoForCausalLM` checkpoints have the same architecture, but none was
run. The implementation rejects a checkpoint that sets `clip_qkv`, an
attention bias or a RoPE type other than the default, a checkpoint dtype other
than FP32 or BF16, and a TP size that does not give an even number of
attention heads per rank (the 16 heads of `allenai/OLMo-1B-hf` allow TP 1, 2,
4 and 8).

## Testing

Run each command from the repository root. Every contrib folder has a
`test_model.py`, so collect one model folder per pytest invocation (or pass
`--import-mode=importlib`).

The integration test serves the model through vLLM on Neuron and validates its
raw logits against a HuggingFace reference: two short prompts (6 and 11
tokens), 16 generated tokens each, at batch 1 and batch 4, with a 2,048-token
model length (`max_model_len`). The longest validated sequence is 27 tokens;
logit accuracy at longer contexts is untested. It runs TP 8 at LNC 1 on one
trn2.48xlarge.
Set `OLMO_CHECKPOINT_PATH` to a local copy of the pinned revision, or let the
test download it:

```bash
pytest contrib/models/olmo/test/integration/test_model.py \
    -v -s --timeout=7200
```

The test asserts `result.passed` and, for every prompt, the per-prompt checks
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` against the FP32 reference.

`TOL_MAP` is the template's BF16 dense-golden map with one bound changed: K5
is 0.04 instead of 0.03, the K5 bound of `contrib/models/ernie4_5`. K50
(0.05), K1000 (0.08), All (0.09) and the 1e-5 argmax (divergence) bound of
every key are the template's. One generated token is numerically sensitive in
BF16: token 12 (counting from 0) of the second prompt. There the CPU BF16
reference is itself 0.0606 (L∞) and 0.0634 (L2) from FP32, against 0.0035 to
0.0089 (L∞) at the other 15 tokens of that prompt, and Neuron is 0.0793 and
0.0823 (1.31x and 1.30x, inside the 1.5x per-prompt checks). On trn2 at TP 8
and LNC 1 the K5 error at that token is 0.0330 at batch 1 and at batch 4; the
largest K5 error of the first prompt is 0.0089.

### Unit tests (CPU mode)

The unit tests run in CPU mode with no Neuron hardware, in under a minute.
They are 18 tests:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/olmo/test/unit/ -v --timeout=1800
```

- `test_loading.py` (12 tests): vLLM's model protocol, the plugin entry point,
  the config parse, the factory checks (including the prefill-step and KV
  cache dtype checks), the TP-size checks, the prefill KV write of a padding
  slot, the checkpoint mapping coverage, the TP 8 weight-loader shards, the
  pinned revision of this README, and the token counts of the two prompts of
  the integration test.
- `test_components.py` (4 tests): the non-parametric LayerNorm and RoPE
  against HF, including a bit-exact check of the RoPE rotation on BF16 q/k.
- `test_tiny_e2e.py` (2 tests): a random-weight tiny OLMo (FP32 checkpoint,
  tied embeddings, 4 KV heads per rank) served through `LLM(...)` at TP 2,
  through the NKI kernels in the simulator and through the torch fallback,
  compared with HF `OlmoForCausalLM`.

The unit tests never download the weights. They fetch the config and tokenizer
JSON files of the pinned revision and read the checkpoint's safetensors
header; set `OLMO_CHECKPOINT_PATH` to run them offline.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_olmo_src`, so the
folder keeps working when it is copied into an application. `test/conftest.py`
puts `test/` on `sys.path` (for `_local_src` and `olmo_test_utils`), registers
the `integration` marker, and shuts down the plugin's worker pool at the end of
the session.

### Optional: module tests

This folder has no `test/module/` tests. `test_components.py` compares the
LayerNorm and RoPE with HF on CPU.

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
  in the CPU tests only; TP 1 and TP 4 are untested.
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
- **Quantization.** BF16 weights only. The factory rejects an FP8 KV cache.
- **Sampling.** The tests use greedy on-device sampling (`"all_greedy":
  true`); non-greedy on-device sampling is untested.
- **LoRA, speculative decoding, and dataset evaluation** are untested.
