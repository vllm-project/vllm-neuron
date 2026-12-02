# Contrib Model: StableLM (Text)

[StableLM-3B-4E1T](https://huggingface.co/stabilityai/stablelm-3b-4e1t) is a
2.8B-parameter dense decoder-only base model: 32 layers, hidden size 2560,
multi-head attention with 32 query and 32 KV heads of size 80, a SwiGLU MLP of
size 6912 and a 50304-entry vocabulary with an untied LM head. It differs from
a Llama-style decoder in two places:

- LayerNorm with a weight and a bias (`layer_norm_eps` 1e-5) in place of
  RMSNorm.
- Partial RoPE: only the first 25% of each head (20 of 80 channels,
  `partial_rotary_factor` 0.25, theta 10000) is rotated.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. The implementation under `src/` uses
the plugin's shared operators and NKI kernels: the QKV projection, flash
attention for prefill, the O projection, the fused decode attention kernel
(QKV, partial RoPE, attention and O projection) and the fused MLP kernel.
`src/README.md` describes the implementation, the partial-RoPE layout and the
status of each feature.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/stablelm
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `StableLmForCausalLM` in every vLLM process: the API server, the
engine core and each tensor-parallel worker. So `vllm serve` and `LLM(...)`
find it with no other setup. vLLM ships its own `StableLmForCausalLM`; while
this package is installed, the entry point replaces that registry entry with
the Neuron class in `src/`. `pip uninstall vllm-neuron-contrib-stablelm`
removes the registration.

The Neuron class differs from vLLM's class in what it accepts: its factory
refuses `use_qkv_bias`, which vLLM's class reads, and the other configurations
listed under [Example Checkpoints](#example-checkpoints).

### Serve with the OpenAI-compatible server

```bash
vllm serve stabilityai/stablelm-3b-4e1t \
    --revision fa4a6a92fca83c3b4223a3c9bf792887090ebfba \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 1 \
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
        "model": "stabilityai/stablelm-3b-4e1t",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

StableLM-3B-4E1T is a base model, not a chat model, so use the completions
endpoint.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder pip-installed, the plugin entry point has already
# registered StableLmForCausalLM.
llm = LLM(
    model="stabilityai/stablelm-3b-4e1t",
    revision="fa4a6a92fca83c3b4223a3c9bf792887090ebfba",
    tensor_parallel_size=1,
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
`ModelRegistry.register_model("StableLmForCausalLM", <the factory class>)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). That registration reaches the engine
core and the workers only because the offline path forks them; under
`VLLM_WORKER_MULTIPROC_METHOD=spawn` they resolve vLLM's own class instead.
`test/integration/test_model.py` uses this option.

Configuration notes:

- **Dtype.** The checkpoint stores BF16 weights, and the implementation
  computes in BF16. The factory refuses a checkpoint dtype other than BF16.
- **Context length.** `max_position_embeddings` is 4,096. The commands above
  and the integration test configure a 2,048-token model length. The logit
  validation runs prompts of 24 and 29 tokens, and the device run adds one
  `vllm serve` request with a prompt of about 1,728 tokens and 256 completion
  tokens, which checks the lengths and the finish reason only. Model lengths
  above 2,048 tokens are untested (see [Exceptions](#exceptions)).
- **Prefill steps.** Without segmented prefill, a prefill step attends only to
  its own tokens. The factory therefore refuses a `--max-num-batched-tokens`
  below `--max-model-len` unless segmented prefill is on (a supported step
  budget, or `kv_segment_size_buckets` in `neuron_config`). The commands above
  prefill every prompt in one step.
- **Tensor parallelism.** 32 query heads, 32 KV heads and 6,912 MLP columns:
  the tensor-parallel size must divide 32 and 6,912. Only TP 1 runs on device
  in the tests.
- **LNC and cores.** The commands set `"logical_nc_config": 1`, the default of
  vLLM Neuron 0.32.0.1.3.0, explicitly. At LNC 1 a trn2.48xlarge has 128
  logical NeuronCores; TP 1 uses 1 of them (1 physical NeuronCore), with
  12 GiB of HBM. The BF16 weights take about 5.2 GiB. On Kubernetes, read
  "LNC on Kubernetes" in `docs/guides/features-guide.md` before you set the
  degree.
- **Startup time.** The first start compiles the Neuron graphs. vLLM waits
  `VLLM_ENGINE_READY_TIMEOUT_S` seconds (600 by default) for the engine core
  to start, and the Neuron backend gives one graph compile
  `NEURON_LIBTORCH_COMPILATION_TIMEOUT` seconds (600 by default). Raise them
  if a cold compile takes longer; the test command below sets 7200 and 2400.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1`; the tiny
end-to-end unit tests do exactly that. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | TP 1, LNC 1: device results pending, see [Validation report](#validation-report) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/stabilityai/stablelm-3b-4e1t> at revision
  `fa4a6a92fca83c3b4223a3c9bf792887090ebfba`, which the tests pin. The
  checkpoint is under the CC BY-SA 4.0 license.

`stabilityai/stablelm-zephyr-3b` has the same architecture fields
(`partial_rotary_factor` 0.25, no QKV bias, no QK LayerNorm, sequential
residual, BF16), but it is untested. It has its own license; read its model
card. The StableLM 2 checkpoints are not supported: the 1.6B models set
`use_qkv_bias` and store FP16 weights, and the 12B model sets `qk_layernorm`
and `use_parallel_residual`.

The factory refuses: a checkpoint dtype other than BF16, a quantized
checkpoint, `use_qkv_bias`, `qk_layernorm`, `use_parallel_residual`, tied
embeddings, a `hidden_act` other than `silu`, a RoPE type other than
`default`, a rotary dimension that is not a positive even number up to the
head size, an FP8 KV cache, and a prompt that can take more than one prefill
step without segmented prefill.

## Testing

The tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_stablelm_src`.
Nothing in the tests needs the repository root on `sys.path` or this package
installed. `test/stablelm_test_utils.py` holds the shared constants, the
checkpoint helpers, the tiny random-weight checkpoints and the HF references,
and `test/conftest.py` puts `test/` on `sys.path` and provides the
`dist_cleanup` and worker-pool cleanup fixtures. Every contrib folder has a
`test_model.py`, so run the tests of one model per pytest invocation, or pass
`--import-mode=importlib`.

The checkpoint is about 5.6 GB (BF16). The integration test reads it from
`STABLELM_CHECKPOINT_PATH`, a local copy of the pinned revision:

```bash
hf download stabilityai/stablelm-3b-4e1t \
    --revision fa4a6a92fca83c3b4223a3c9bf792887090ebfba \
    --local-dir /data/stablelm-3b-4e1t
export STABLELM_CHECKPOINT_PATH=/data/stablelm-3b-4e1t
```

### Integration test

`test/integration/test_model.py` serves the model through the offline
`LLM(...)` API on one node at TP 1 and LNC 1, and runs two cases,
`test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]` (batch 1 and
batch 4, model length 2,048). Each case validates the raw logits of two
prompts (`The color of the sky is` and `A short summary of the history of the
printing press:`), 16 decode tokens each, against a HuggingFace golden reference
(three-way: Neuron, CPU BF16 and CPU FP32). The tolerance map has the strict
`1e-5` argmax bound and top-K logit bounds of 0.03 (K=5), 0.05 (K=50), 0.08
(K=1000) and 0.09 (all). The test asserts `result.passed`, and then that both
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` hold for every prompt. The model
scores 50,304 ids and the tokenizer has 50,277 tokens, so the test requests
the logits of all 50,304 ids itself and maps the ids without a token string to
`""`. It needs 1 NeuronCore. Without `STABLELM_CHECKPOINT_PATH` it downloads
the pinned revision. The HF references of the two prompts run on the host CPU
first.

```bash
NEURON_LOGICAL_NC_CONFIG=1 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
pytest contrib/models/stablelm/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware and no checkpoint download:

- `test_loading.py` (10 tests): the registration contract and the plugin
  entry point, the config parse of the pinned `config.json`, the factory
  checks, the engine checks (FP8 KV cache, prefill steps without segmented
  prefill), the checkpoint mapping coverage against the HF tensor names, the
  QKV loader with the rotary channel permutation, the prefill kernel chunks at
  TP 1 and TP 2, padding slots (`-1`) in the prefill and decode KV writes, and
  a TP 2 load of a tiny random-weight checkpoint through `load_weights`.
- `test_components.py` (10 tests): partial RoPE and LayerNorm against HF,
  then attention prefill, attention prefill to decode and the MLP (prefill and
  decode) against HF (three-way), on a checkpoint with the widths of the real
  model at TP 1 and on a small checkpoint at TP 2.
- `test_tiny_e2e.py` (3 tests): the full vLLM offline pipeline on
  random-weight checkpoints, with the raw logits of every vocabulary id checked
  against HF: the widths of the real model at TP 1, a small checkpoint at
  TP 2, and a 700-token prompt prefilled in two 512-token steps with segmented
  prefill.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/stablelm/test/unit/ -v --timeout=1800
```

Result on the host CPU in the vLLM Neuron 0.32.0.1.3.0 environment: 23 passed,
0 failed, 0 skipped.

### Optional: module tests

This folder has no module tests. The unit tests compare the attention and the
MLP in isolation on CPU, and the integration test validates the assembled
model on device.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending. This report is filled in from a run of the shipped
tests at this revision on one `trn2.48xlarge`, at TP 1 and LNC 1.

#### Environment

Device results pending.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending.

### Exceptions

- **Tensor-parallel sizes.** Only TP 1 (at LNC 1) runs on device. TP 2 runs
  only in the CPU unit tests. Other sizes are untested.
- **Context.** The logit validation covers prompts of 24 and 29 tokens plus
  16 decode tokens at a 2,048-token model length. The `vllm serve`
  long-prompt smoke (a prompt of about 1,728 tokens and 256 completion tokens)
  checks the lengths and the finish reason, not the logits. Model lengths
  above 2,048 tokens (up to `max_position_embeddings` 4,096) are untested.
- **Prefill.** Chunked prefill with segmented prefill runs only in the CPU
  tiny end-to-end test. No device run covers it.
- **Untested or not supported.** Trn3; other plugin and SDK versions;
  quantized checkpoints and the FP8 KV cache (the factory refuses both);
  prefix caching; LoRA (not implemented); speculative decoding (present in
  the code, not run); non-greedy on-device sampling; data parallelism;
  multi-node serving; dataset evaluation; `stabilityai/stablelm-zephyr-3b`.
