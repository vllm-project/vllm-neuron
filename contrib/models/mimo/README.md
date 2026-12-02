# Contrib Model: MiMo-7B-RL (Text)

[MiMo-7B-RL](https://huggingface.co/XiaomiMiMo/MiMo-7B-RL) is a 7B parameter
dense decoder-only reasoning language model with a Qwen2 decoder stack: 36
layers, hidden size 4096, grouped-query attention with 32 query heads and 8 KV
heads (head_dim 128) and a QKV bias, full causal attention on every layer,
RoPE with theta 640000, a SwiGLU MLP of size 11008, RMSNorm and a 151680-id
vocabulary with an untied LM head. The checkpoint also has one multi-token
prediction (MTP) layer, which the HF forward does not call and this folder
does not load. This folder serves the checkpoint (architecture
`MiMoForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. The implementation is in `src/`,
and [src/README.md](src/README.md) describes the architecture, the
parallelism and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

The checkpoint is released under the MIT license. The code in this folder is
Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/mimo
```

The install adds a `vllm.general_plugins` entry point (`mimo_neuron`) that
registers `MiMoForCausalLM` in every vLLM process (the front end, the engine
core and each Neuron worker), so `vllm serve` and `LLM(...)` with tensor
parallelism find it with no other setup. `pip uninstall
vllm-neuron-contrib-mimo` removes it.

vLLM 0.32.0 registers `MiMoForCausalLM` itself
(`vllm/model_executor/models/mimo.py`, a `Qwen2ForCausalLM` that also skips
the MTP tensors). While this package is installed, its registration replaces
that entry for the architecture string. Compared with vLLM's class, this
implementation runs BF16 weights only (the factory rejects quantized
checkpoints and an FP8 KV cache), takes `input_ids` only (no
`inputs_embeds`), and has no LoRA, no pipeline parallelism and no MTP
speculative decoding.

### Serve with the OpenAI-compatible server

The configuration below runs on one trn2.48xlarge node at TP 8 and LNC 1
(`"logical_nc_config": 1`, the default of vLLM Neuron 0.32.0.1.3.0, set
explicitly). TP 8 uses 8 of the node's 128 logical NeuronCores; at LNC 1 a
logical NeuronCore is one physical NeuronCore with 12 GiB of HBM, and the
BF16 weights take about 2.0 GB per rank. These are the flags of the serve
smoke in the validation report:

```bash
vllm serve XiaomiMiMo/MiMo-7B-RL \
    --revision 732bc55e9159c2f11dd049a700af0a3dbf916668 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048]}}'
```

- `--trust-remote-code` is needed because the checkpoint's `config.json` has
  `model_type` `mimo`, which transformers does not define. vLLM then reads
  the config through the checkpoint's `configuration_mimo.py` (a
  `Qwen2Config` subclass).
- `--max-model-len 2048` is the model length of the integration test. It is
  below the checkpoint's `max_position_embeddings` (32768), so no
  `VLLM_ALLOW_LONG_MAX_MODEL_LEN` is needed. Model lengths above 2048 are
  untested. The logits are validated only for the two short prompts of the
  integration test (6 and 11 tokens); accuracy at longer prompts is
  untested.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so every prompt
  prefills in one step with flash attention. `num_batched_tokens_buckets`
  `[2048]` keeps prefill to one 2048-token graph. The factory refuses a
  `--max-num-batched-tokens` below `--max-model-len` unless segmented prefill
  (`kv_segment_size_buckets`) is on; that setup is untested on device.
- Prefix caching and asynchronous scheduling are off in every tested run.
- The first start compiles the 36-layer graphs, which can take longer than
  vLLM's 600 s engine start timeout. Raise it with
  `VLLM_ENGINE_READY_TIMEOUT_S=7200`, and the 600 s compile timeout of one
  graph with `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`. The serve smoke of
  the validation report sets both, and `NEURON_LOGICAL_NC_CONFIG=1` to the
  same degree as `logical_nc_config`.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "XiaomiMiMo/MiMo-7B-RL",
        "prompt": "The color of the sky is",
        "max_tokens": 32
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="XiaomiMiMo/MiMo-7B-RL",
    revision="732bc55e9159c2f11dd049a700af0a3dbf916668",
    trust_remote_code=True,
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {"num_batched_tokens_buckets": [2048]},
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The color of the sky is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, register the factory from your own script before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)), as
`test/integration/test_model.py` does:

```python
from vllm import ModelRegistry

# Your copy of contrib/models/mimo/src/, under whatever name you gave it.
from your_package.factory import MiMoForCausalLM

ModelRegistry.register_model("MiMoForCausalLM", MiMoForCausalLM)
```

That registration reaches vLLM's engine-core and worker processes only
because the offline path starts them with the `fork` start method, the default
for a Python script. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a child
re-imports from scratch and resolves vLLM's own `MiMoForCausalLM` entry; use
the package install in that case.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

The matrix is keyed on the Neuron SDK of the container and the vLLM Neuron
plugin version it ran.

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Device results pending (TP 8, LNC 1) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/XiaomiMiMo/MiMo-7B-RL>, revision
  `732bc55e9159c2f11dd049a700af0a3dbf916668`. The tests pin this revision.

Other `MiMoForCausalLM` checkpoints, for example `XiaomiMiMo/MiMo-7B-Base`,
have the same architecture, but none was tested. The factory rejects a
non-BF16 checkpoint, a checkpoint with a `quantization_config`, a
`neuron_config` `quantization` other than `bf16`, a config without the
attention bias, a sliding window, a RoPE type other than the default, an
activation other than SiLU, and an FP8 KV cache. The model rejects a tensor
parallel size that is not a multiple of the 8 KV heads, or that does not
split the query heads, the MLP size or the vocabulary evenly (TP 8, 16 and 32
pass these checks).

## Testing

The tests read the checkpoint from `MIMO_7B_RL_CHECKPOINT`, a local copy of
the pinned revision. Without it, the integration test downloads the pinned
revision (about 15.7 GB) from the HuggingFace hub. The unit tests need no
download.

Every contrib folder has a `test/integration/test_model.py`, so run one model
folder per pytest invocation, or pass `--import-mode=importlib`.

### Integration test

Serves the model through vLLM on Neuron at TP 8 and LNC 1 on one node, with
the offline `LLM(...)` API, and validates the raw logits of 16 decoded tokens
for 2 short prompts (6 and 11 tokens) against a HuggingFace reference (an
FP32 baseline and a BF16 pass teacher-forced along the FP32 tokens). The
reference is the `Qwen2ForCausalLM` built into transformers with the
checkpoint's weights, because the checkpoint's remote `MiMoForCausalLM` is
that class plus the MTP layers, which its forward does not call. It runs two
cases, `[1-2048]` (batch 1) and `[4-2048]` (batch 4, four copies of each
prompt), both at a 2048-token model length with a 2048-token prefill step;
each prompt prefills in one step. MiMo-7B-RL has full causal attention on
every layer (no sliding window, chunked or local attention, and no ALiBi), so
the test has no long-prompt case. The tolerance map is the bf16 dense-golden
map of the template (argmax bound 1e-5; top-5 0.03, top-50 0.05, top-1000
0.08, all 0.09). The test asserts `result.passed` of
`multi_prompt_logit_validation`: every prompt passes the two-way check
against the tolerance map, or the aggregate σ-ratio is at most 1.0, or the
aggregate Bhattacharyya check passes. It needs 8 logical NeuronCores at
LNC 1, which are 8 physical NeuronCores:

```bash
MIMO_7B_RL_CHECKPOINT=/path/to/MiMo-7B-RL \
    pytest contrib/models/mimo/test/integration/test_model.py \
    -v -s --timeout=7200
```

A first run computes the HuggingFace references on the host CPU (the FP32
model alone takes about 31 GB of host memory) and compiles the TP 8 graphs.
The test raises `VLLM_ENGINE_READY_TIMEOUT_S`,
`NEURON_LIBTORCH_COMPILATION_TIMEOUT` and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`
unless they are already set. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the
references for later runs.

### Unit tests (CPU mode)

No Neuron hardware is needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/mimo/test/unit/ -v -s --timeout=3600
```

- `test_loading.py`: the registration contract (architecture string, vLLM's
  model protocol, `src/plugin.py` and the `pyproject.toml` entry point), the
  config parse, the factory checks (unsupported configs, chunked prefill
  without segmented prefill, the KV cache dtype), the TP size checks, the
  weight mapping against the checkpoint's tensor names (the MTP tensors stay
  unmapped), the fused QKV bias loader, and a TP 2 and TP 4 load of a tiny
  random-weight checkpoint through `load_weights`.
- `test_components.py`: RoPE and RMSNorm against HF; the MLP (torch
  fallbacks) and the attention at TP 2 and TP 4, three-way against the HF
  Qwen2 modules on a tiny random-weight checkpoint: a 1024-token flash
  prefill with 4 decode steps through the NKI kernels in the simulator, and a
  1224-token segmented prefill in 512-token chunks with 2 decode steps,
  through the simulator and through the torch fallbacks; and the
  padded-prefill KV write (slot -1 goes to the null block).
- `test_tiny_e2e.py`: the whole vLLM pipeline (load, prefill, decode, greedy
  sampling, raw logits) at TP 2 on a random-weight 2-layer MiMo with the same
  attention layout per rank as the real model at TP 8, against HF, through
  the NKI simulator and through the torch fallbacks.

The CPU run on vLLM Neuron 0.32.0.1.3.0 gives 50 passed, 0 failed, 0
skipped.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_mimo_src`, so the folder keeps working when it is copied into an
application. `test/mimo_test_utils.py` holds the shared checkpoint, reference
and CPU-rank helpers, and `test/conftest.py` puts the `test/` directory on
`sys.path` and shuts down the plugin's `MPExecutor` worker pool at the end of
the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending. This section will record the environment (image,
instance, LNC, TP and versions), the results of the unit tests, of
`test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]`, the
per-prompt logit tables and the criterion that passed each case, and two
serve smokes with the command under Usage: three short `/v1/completions`
prompts (`max_tokens` 32, `temperature` 0), and one prompt of 1,280 to 1,472
tokens with 512 generated tokens, which prefills in one 2048-token step. The
long-prompt smoke checks that the request completes; its output is not
compared with a reference.

### Exceptions

- Untested: tensor parallel sizes other than 8 on device, LNC 2, Trn3, other
  vLLM Neuron and Neuron SDK versions, and other checkpoints of the
  architecture.
- Untested: logit accuracy for prompts longer than the two short prompts of
  the integration test (6 and 11 tokens); model lengths above 2048 tokens
  (the checkpoint allows 32768); and segmented (chunked) prefill on device.
- Untested: prefix caching, asynchronous scheduling, non-greedy on-device
  sampling, speculative decoding and dataset evaluation.
- Not implemented: the MTP layer and MTP speculative decoding, quantized
  weights, the FP8 KV cache, LoRA, `inputs_embeds`, pipeline parallelism and
  multimodal input.
- The integration test packs logits with its own `_full_vocab_generate_fn`
  instead of the plugin's `create_offline_vllm_generate_fn`, because the
  model scores 151680 ids and the tokenizer has 151643 base tokens; see the
  function's docstring. The comparison and the tolerance map are the
  plugin's.
