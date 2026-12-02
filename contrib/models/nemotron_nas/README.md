# Contrib Model: Llama-3.3-Nemotron-Super-49B-v1 (Text)

[Llama-3.3-Nemotron-Super-49B-v1](https://huggingface.co/nvidia/Llama-3_3-Nemotron-Super-49B-v1)
is a 49B parameter dense decoder-only language model derived from
Llama-3.3-70B-Instruct by a neural architecture search (architecture
`DeciLMForCausalLM`, `model_type: nemotron-nas`). Each of its 80 layers has its
own geometry, given by `block_configs` in `config.json`: 49 layers have
grouped-query attention with 64 query heads and 8 KV heads (head_dim 128), the
other 31 layers have no attention block, and the SwiGLU MLP width differs from
layer to layer (2816 to 28672). It has hidden size 8192, RMSNorm, RoPE with
Llama-3 scaling and a 128256-id vocabulary with an untied LM head. This folder
serves the checkpoint with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the parallel layout
and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

**Checkpoint license.** The model card names the NVIDIA Open Model License as
the governing terms of the weights, with the Llama 3.3 Community License
Agreement as additional information (the `license` field of the checkpoint is
`other`). Read both before you use the weights. The code in this folder is
Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/nemotron_nas
```

The install adds a `vllm.general_plugins` entry point (`nemotron_nas_neuron`)
that registers `DeciLMForCausalLM` in every vLLM process (the front end, the
engine core and each Neuron worker), so `vllm serve` and `LLM(...)` with
tensor parallelism find it with no other setup. `pip uninstall
vllm-neuron-contrib-nemotron-nas` removes it.

vLLM 0.32.0 registers `DeciLMForCausalLM` itself
(`vllm/model_executor/models/nemotron_nas.py`). While this package is
installed, its registration replaces that entry for the architecture string.
Compared with vLLM's class, this implementation runs BF16 weights only (the
factory rejects quantized checkpoints), supports only full-attention, no-op
attention and dense MLP blocks (it rejects a no-op or linear-replacement MLP
block, a linear-replacement attention block, a sliding window and sink
tokens), takes `input_ids` only (no `inputs_embeds`), and has no LoRA and no
pipeline parallelism.

### Serve with the OpenAI-compatible server

The configuration below runs on one trn2.48xlarge node at TP 8 and LNC 2
(`"logical_nc_config": 2`). At TP 8 the BF16 weights take about 12.5 GB
(11.6 GiB) per rank. At the vLLM Neuron 0.32.0.1.3.0 default of LNC 1 a rank
has 12 GiB of HBM, which leaves almost nothing for the KV cache and the
compiled graphs, so the configuration sets LNC 2: a logical NeuronCore is two
physical NeuronCores with 24 GiB of HBM. A trn2.48xlarge has 64 logical
NeuronCores at LNC 2, and TP 8 uses 8 of them (16 physical NeuronCores).
These are the flags of the serve smoke in the validation report:

```bash
NEURON_LOGICAL_NC_CONFIG=2 \
VLLM_ENGINE_READY_TIMEOUT_S=10800 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
vllm serve nvidia/Llama-3_3-Nemotron-Super-49B-v1 \
    --revision 387156d8d6868c19f3472fa607aa9bfc4f662333 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"num_batched_tokens_buckets": [2048]}}'
```

- `--trust-remote-code` is required: the checkpoint config is HuggingFace
  remote code (`configuration_decilm.py`), and transformers has no built-in
  class for `model_type` `nemotron-nas`.
- `--max-model-len 2048` is the model length of the integration test. It is
  below the checkpoint's `max_position_embeddings` (131072), so no
  `VLLM_ALLOW_LONG_MAX_MODEL_LEN` is needed. Model lengths above 2048 are
  untested. The logits are validated only for the two short prompts of the
  integration test; accuracy at longer prompts is untested.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills every
  prompt in one step with flash attention over the prompt.
  `num_batched_tokens_buckets` `[2048]` keeps prefill to one 2048-token graph.
  The factory refuses a `--max-num-batched-tokens` below `--max-model-len`
  unless `kv_segment_size_buckets` turns on segmented prefill, because a prompt
  would then prefill in more than one step; segmented prefill is not run on
  device.
- Prefix caching and asynchronous scheduling are off in every tested run.
- The first start compiles the 80-layer graphs, which can take longer than
  vLLM's 600 s engine start timeout and the 600 s compile timeout of one
  graph. `VLLM_ENGINE_READY_TIMEOUT_S` and
  `NEURON_LIBTORCH_COMPILATION_TIMEOUT` raise them, and
  `NEURON_LOGICAL_NC_CONFIG=2` sets the same degree as `logical_nc_config`.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "nvidia/Llama-3_3-Nemotron-Super-49B-v1",
        "prompt": "The color of the sky is",
        "max_tokens": 32
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model. Set
`NEURON_LOGICAL_NC_CONFIG=2` in the environment as for `vllm serve`:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="nvidia/Llama-3_3-Nemotron-Super-49B-v1",
    revision="387156d8d6868c19f3472fa607aa9bfc4f662333",
    trust_remote_code=True,
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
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

# Your copy of contrib/models/nemotron_nas/src/, under whatever name you gave it.
from your_package.factory import DeciLMForCausalLM

ModelRegistry.register_model("DeciLMForCausalLM", DeciLMForCausalLM)
```

That registration reaches vLLM's engine-core and worker processes only
because the offline path starts them with the `fork` start method, the default
for a Python script. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a child
re-imports from scratch and resolves vLLM's own `DeciLMForCausalLM` entry; use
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
| Trn2 | Device results pending (TP 8, LNC 2) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/nvidia/Llama-3_3-Nemotron-Super-49B-v1>, revision
  `387156d8d6868c19f3472fa607aa9bfc4f662333`. The tests pin this revision.

Other `DeciLMForCausalLM` (`model_type: nemotron-nas`) checkpoints were not
tested. The config and the factory reject a non-BF16 checkpoint, a checkpoint
with a `quantization_config`, a `neuron_config` `quantization` other than
`bf16`, a RoPE type other than `default` and `llama3`, an activation other than
SiLU, attention or MLP biases, a `block_configs` list whose length is not the
layer count, and the block features that the implementation does not have
(linear-replacement attention or MLP, a no-op MLP, a sliding window, sink
tokens and sparsity). The model rejects a tensor parallel size that is not a
multiple of the KV head count of every attention layer (it keeps one KV head
on each rank), or that does not split the query heads, the MLP width of every
layer or the vocabulary evenly; for this checkpoint it accepts TP 8, 16, 32
and 64. The factory also rejects a KV cache dtype other than BF16.

## Testing

The tests read the checkpoint from `NEMOTRON_NAS_CHECKPOINT_DIR`, a local copy
of the pinned revision. Without it, the integration test downloads the pinned
revision (about 100 GB) from the HuggingFace hub. The unit tests need no
download: they use the pinned `config.json` (kept in
`test/nemotron_nas_test_utils.py`) and tiny random-weight checkpoints.

Every contrib folder has a `test/integration/test_model.py`, so run one model
folder per pytest invocation, or pass `--import-mode=importlib`.

### Integration test

Serves the model through vLLM on Neuron at TP 8 and LNC 2 on one node, with
the offline `LLM(...)` API, and validates the raw logits of 16 decoded tokens
for 2 short prompts against a reference on the host CPU (an FP32 baseline and
a BF16 pass teacher-forced along the FP32 tokens). transformers has no
built-in class for this architecture, and the checkpoint's modeling code is
written for transformers 4.x, so the reference is `test/decilm_reference.py`,
an independent torch transcription of that modeling code. The test runs two
cases, `[1-2048]` (batch 1) and `[4-2048]` (batch 4, four copies of each
prompt), both at a 2048-token model length; each prompt prefills in one step.
Every attention layer is full causal attention (no sliding window, chunked or
local attention, and no ALiBi), and the Llama-3 RoPE scaling changes the
rotary frequencies for every position, so the test has no long-prompt case.
The tolerance map is the bf16 dense-golden map of the template (argmax bound
1e-5; top-5 0.03, top-50 0.05, top-1000 0.08, all 0.09). The test asserts
`result.passed` of `multi_prompt_logit_validation`: every prompt passes the
two-way check against the tolerance map, or the aggregate σ-ratio is at most
1.0, or the aggregate Bhattacharyya check passes. It needs 8 logical
NeuronCores at LNC 2, which are 16 physical NeuronCores:

```bash
NEURON_LOGICAL_NC_CONFIG=2 \
NEMOTRON_NAS_CHECKPOINT_DIR=/path/to/Llama-3_3-Nemotron-Super-49B-v1 \
    pytest contrib/models/nemotron_nas/test/integration/test_model.py \
    -v -s --timeout=21600
```

A first run computes the references on the host CPU (the FP32 reference holds
about 200 GB of weights in host memory, the BF16 one about 100 GB, one after
the other) and compiles the TP 8 graphs. The test raises
`VLLM_ENGINE_READY_TIMEOUT_S`, `NEURON_LIBTORCH_COMPILATION_TIMEOUT` and
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` unless they are already set. Set
`VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the references for later runs.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint download are needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/nemotron_nas/test/unit/ -v -s --timeout=3600
```

- `test_loading.py`: the registration contract (architecture string, vLLM's
  model protocol, `src/plugin.py` and the `pyproject.toml` entry point), the
  config parse of the pinned `config.json` in four forms (dict, JSON file,
  the transformers 5 `rope_parameters` layout, dataclass block configs), the
  factory checks (dtype, quantization, activation, biases, RoPE type, block
  features, chunked prefill without segmented prefill, FP8 KV cache), the
  model built on the meta device at TP 8, 16, 32 and 64 (per-rank shapes, KV
  head replicas, one KV cache per attention layer), the refused TP sizes, the
  weight mapping against the 568 tensors of the checkpoint index, a TP 2 and
  TP 4 CPU load of a tiny random-weight checkpoint checked slice by slice, and
  the pinned revision.
- `test_components.py`: the Llama-3 scaled RoPE tables against the reference
  formula, the padded-prefill KV write (slot -1 goes to the null block), and
  a tiny random-weight 3-layer model (two attention layers with 2 and 1 KV
  heads around a no-op attention layer) compared three-way with the torch
  reference: single-step prefill and decode at TP 2 and TP 4, and a
  segmented (chunked) prefill in 512-token chunks then decode at TP 2.

The CPU run on vLLM Neuron 0.32.0.1.3.0 gives 46 passed.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_nemotron_nas_src`, so the folder keeps working when it is copied into
an application. `test/nemotron_nas_test_utils.py` holds the pinned config and
the checkpoint helpers, `test/decilm_reference.py` the torch reference, and
`test/conftest.py` puts the `test/` directory on `sys.path` and shuts down the
plugin's `MPExecutor` worker pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending. This section will record the environment (image,
instance, LNC, TP and versions), the results of the unit tests, of
`test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]`, the
per-prompt logit tables and the criterion that passed each case, and two
serve smokes with the command under Usage: three short `/v1/completions`
prompts (`max_tokens` 32, `temperature` 0), and one prompt of 1,280 to 1,472
tokens with 512 generated tokens, which prefills in one step. The long-prompt
smoke checks that the request completes; its output is not compared with a
reference.

### Exceptions

- Untested: tensor parallel sizes other than 8 on device, LNC 1, Trn3, other
  vLLM Neuron and Neuron SDK versions, and other checkpoints of the
  architecture.
- Untested: logit accuracy for prompts longer than the two short prompts of
  the integration test; model lengths above 2048 tokens (the checkpoint allows
  131072), including every length past the 8192-token
  `original_max_position_embeddings` of the RoPE scaling; and segmented
  (chunked) prefill on device.
- Untested: prefix caching, asynchronous scheduling, non-greedy on-device
  sampling, speculative decoding, the FP8 KV cache and dataset evaluation.
- Not implemented: quantized weights, LoRA, `inputs_embeds`, pipeline
  parallelism, multimodal input, and the `block_configs` features listed
  under Example Checkpoints.
- The integration test packs logits with its own `_full_vocab_generate_fn`
  instead of the plugin's `create_offline_vllm_generate_fn`, because the
  model scores 128256 ids and the tokenizer reports 128000 base tokens; see
  the function's docstring. The comparison and the tolerance map are the
  plugin's.
