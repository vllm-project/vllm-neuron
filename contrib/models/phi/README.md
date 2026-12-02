# Contrib Model: Phi (Text)

[Phi-2](https://huggingface.co/microsoft/phi-2) is a 2.7B-parameter dense
decoder-only base model: 32 layers, hidden size 2560, multi-head attention
with 32 query and 32 KV heads of size 80, an MLP of size 10240 and a
51200-entry vocabulary with an untied LM head. It differs from a Llama-style
decoder in these places:

- One LayerNorm with a weight and a bias (`layer_norm_eps` 1e-5) in each
  layer, and a parallel residual: `h = x + attn(ln(x)) + mlp(ln(x))`.
- Partial RoPE: only the first 40% of each head (32 of 80 channels,
  `partial_rotary_factor` 0.4, theta 10000) is rotated.
- The MLP is not gated: `fc2(gelu_tanh(fc1(x)))`.
- Every projection has a bias: q/k/v, dense, fc1, fc2 and the LM head.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. The implementation under `src/` uses
the plugin's shared operators and NKI kernels: the QKV projection, flash
attention for prefill, the O projection, the fused decode attention kernel
(QKV, partial RoPE, attention, O projection and the KV cache update) and the
fused MLP kernel. `src/README.md` describes the implementation, the
partial-RoPE layout and the status of each feature.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/phi
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `PhiForCausalLM` in every vLLM process: the API server, the engine
core and each tensor-parallel worker. So `vllm serve` and `LLM(...)` find it
with no other setup. vLLM ships its own `PhiForCausalLM`; while this package is
installed, the entry point replaces that registry entry with the Neuron class
in `src/`. `pip uninstall vllm-neuron-contrib-phi` removes the registration.

The Neuron class differs from vLLM's class in what it accepts: its factory
refuses the configurations listed under
[Example Checkpoints](#example-checkpoints), and it always computes in BF16.

### Serve with the OpenAI-compatible server

```bash
vllm serve microsoft/phi-2 \
    --revision 810d367871c1d460086d9f82db8696f2e0a0fcd0 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

`--host 127.0.0.1` keeps the server on the local machine. The prefill bucket
(2,048 tokens) and the two decode batch buckets (1 and 4) are the shapes of
the two integration test cases; each bucket compiles its own graph.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "microsoft/phi-2",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Phi-2 is a base model, not a chat model, so use the completions endpoint.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder pip-installed, the plugin entry point has already
# registered PhiForCausalLM.
llm = LLM(
    model="microsoft/phi-2",
    revision="810d367871c1d460086d9f82db8696f2e0a0fcd0",
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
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
`ModelRegistry.register_model("PhiForCausalLM", <the factory class>)` before
you construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)).
That registration reaches the engine core and the workers only because the
offline path forks them; under `VLLM_WORKER_MULTIPROC_METHOD=spawn` they
resolve vLLM's own class instead. `test/integration/test_model.py` uses this
option.

Configuration notes:

- **Dtype.** The checkpoint stores float16 weights. The implementation
  computes in BF16, and the loader casts each weight from float16 to BF16 (a
  dtype cast, not a quantization). Pass `--dtype bfloat16`.
- **Context length.** `max_position_embeddings` is 2,048, and the commands
  above and the integration test configure that model length. The logit
  validation runs prompts of 6 and 11 tokens, and the device run adds one
  `vllm serve` request with a prompt of about 1,472 tokens and 512 completion
  tokens, which checks the lengths and the finish reason only. Longer prompts
  are untested (see [Exceptions](#exceptions)). A `--max-model-len` above
  2,048 needs `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`, and is untested.
- **Prefill steps.** Without segmented prefill, a prefill step attends only to
  its own tokens. The factory therefore refuses a `--max-num-batched-tokens`
  below `--max-model-len` unless segmented prefill is on (a supported step
  budget, or `kv_segment_size_buckets` in `neuron_config`). The commands above
  prefill every prompt in one step.
- **Tensor parallelism.** 32 query heads, 32 KV heads and 10,240 MLP
  channels: the tensor-parallel size must divide 32 and 10,240. Prefill is
  sequence-parallel, so a prefill bucket must be a multiple of the
  tensor-parallel size and larger than it. Only TP 8 runs on device in the
  tests (4 query heads and 4 KV heads on each rank).
- **LNC and cores.** The commands set `"logical_nc_config": 1`, the default of
  vLLM Neuron 0.32.0.1.3.0, explicitly. At LNC 1 a trn2.48xlarge has 128
  logical NeuronCores; TP 8 uses 8 of them (8 physical NeuronCores), each with
  12 GiB of HBM. The BF16 weights take about 5.2 GiB in total, about 0.7 GiB
  on each rank. On Kubernetes, read "LNC on Kubernetes" in
  `docs/guides/features-guide.md` before you set the degree.
- **Startup time.** The first start compiles the Neuron graphs. vLLM waits
  `VLLM_ENGINE_READY_TIMEOUT_S` seconds (600 by default) for the engine core
  to start, and the Neuron backend gives one graph compile
  `NEURON_LIBTORCH_COMPILATION_TIMEOUT` seconds (600 by default). Raise them
  if a cold compile takes longer; the test command below sets 7200 and 2400.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1`; the tiny
end-to-end unit test does exactly that. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | TP 8, LNC 1: device results pending, see [Validation report](#validation-report) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/microsoft/phi-2> at revision
  `810d367871c1d460086d9f82db8696f2e0a0fcd0`, which the tests pin. The
  checkpoint is under the MIT license.

Other checkpoints with the `PhiForCausalLM` architecture, for example
`microsoft/phi-1_5`, are untested.

The factory refuses: a quantized checkpoint, `qk_layernorm`, tied
embeddings, a `hidden_act` other than `gelu_new` or `gelu_pytorch_tanh`, a
KV head count that differs from the query head count, a RoPE type other than
`default`, a rotary dimension that is not a positive even number up to the
head size, an FP8 KV cache, and a prompt that can take more than one prefill
step without segmented prefill.

## Testing

The tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_phi_src`.
Nothing in the tests needs the repository root on `sys.path` or this package
installed. `test/phi_test_utils.py` holds the shared constants, the checkpoint
helpers and the tiny random-weight checkpoints, and `test/conftest.py` puts
`test/` on `sys.path` and provides the `dist_cleanup` and worker-pool cleanup
fixtures. Every contrib folder has a `test_model.py`, so run the tests of one
model per pytest invocation, or pass `--import-mode=importlib`.

The checkpoint is about 5.6 GB (float16). The integration test reads it from
`PHI_CHECKPOINT_PATH`, a local copy of the pinned revision:

```bash
hf download microsoft/phi-2 \
    --revision 810d367871c1d460086d9f82db8696f2e0a0fcd0 \
    --local-dir /data/phi-2
export PHI_CHECKPOINT_PATH=/data/phi-2
```

### Integration test

`test/integration/test_model.py` serves the model through the offline
`LLM(...)` API on one node at TP 8 and LNC 1, and runs two cases,
`test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]` (batch 1 and
batch 4, model length 2,048). Each case validates the raw logits of two
prompts (`The color of the sky is` and `A short summary of the history of the
printing press:`), 16 decode tokens each, against a HuggingFace golden
reference (three-way: Neuron, CPU BF16 and CPU FP32). The tolerance map has
the strict `1e-5` argmax bound and top-K logit bounds of 0.03 (K=5), 0.05
(K=50), 0.08 (K=1000) and 0.09 (all). The test asserts `result.passed`,
which passes when every prompt is within these bounds, or on the aggregate
`agg_sigma_ratio` (at most 1.0) or `agg_bc`. It also asserts
`PER_PROMPT_CHECKS`: `pp_max_linf_1.5x` and `pp_max_l2_1.5x` must be 2/2,
so for each prompt the largest Neuron error against FP32 (L-inf and L2) is
below 1.5 times the largest error of the CPU BF16 reference. The
model scores 51,200 ids and the tokenizer has 50,295 tokens (`vocab_size`
50,257 without the added tokens), so the test requests the logits of all
51,200 ids itself. It needs 8 NeuronCores.
Without `PHI_CHECKPOINT_PATH` it downloads the pinned revision. The HF
references of the two prompts run on the host CPU first.

```bash
NEURON_LOGICAL_NC_CONFIG=1 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
pytest contrib/models/phi/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware and no checkpoint download:

- `test_config.py` (18 tests): the registration contract and the plugin
  entry point, the config parse of the pinned `config.json` and of the
  transformers 5 `rope_parameters` form, the factory checks (checkpoint and
  engine settings), and the checkpoint mapping coverage against the HF
  tensor names.
- `test_components.py` (22 tests): the head-channel permutation and
  the partial RoPE against HF, the decode RoPE table width, the QKV and bias
  loaders (also under a `meta` default device), the LM head bias load, a
  padding slot (`-1`) in the KV cache write, LayerNorm, the MLP at TP 2
  against torch, the order of the bias and residual adds of the decoder
  layer in BF16 (prefill and decode), and the decode kernel call (its
  inputs, with the kernel reported as available).
- `test_tiny_e2e.py` (1 test): the full vLLM offline pipeline at TP 2 on a
  random-weight float16 checkpoint with head_dim 80 and rotary_dim 32, two
  prompts decoded together, with the raw logits of every vocabulary id
  checked against the FP32 HF model.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/phi/test/unit/ -v --timeout=1800
```

Result on the host CPU in the vLLM Neuron 0.32.0.1.3.0 environment:
41 passed, 0 failed, 0 skipped.

### Optional: module tests

This folder has no module tests. The unit tests check the components in
isolation on CPU, and the integration test validates the assembled model on
device.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending. This report is filled in from a run of the shipped
tests at this revision on one `trn2.48xlarge`, at TP 8 and LNC 1.

#### Environment

Device results pending.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending.

### Exceptions

- **Tensor-parallel sizes.** Only TP 8 (at LNC 1) runs on device. TP 2 runs
  only in the CPU unit tests. Other sizes are untested.
- **Context.** The logit validation covers prompts of 6 and 11 tokens plus 16
  decode tokens at a 2,048-token model length. The `vllm serve` long-prompt
  smoke (a prompt of about 1,472 tokens and 512 completion tokens) checks the
  lengths and the finish reason, not the logits. Longer prompts, up to
  `max_position_embeddings` 2,048, are untested.
- **Prefill.** Chunked prefill with segmented prefill
  (`NF.segmented_attention`) is in the code, but no test runs it.
- **Decode kernel on CPU.** In CPU mode the decode attention runs in torch
  (`PhiAttention._forward_decode_torch`); the fused decode kernel runs only on
  device.
- **Untested or not supported.** Trn3; other plugin and SDK versions;
  quantized checkpoints and the FP8 KV cache (the factory refuses both);
  prefix caching; LoRA (not implemented); speculative decoding (present in
  the code, not run); non-greedy on-device sampling; data parallelism;
  multi-node serving; dataset evaluation; other `PhiForCausalLM`
  checkpoints.
