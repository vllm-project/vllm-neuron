# Contrib Model: GLM-4-9B-Chat (Text)

[GLM-4-9B-Chat](https://huggingface.co/zai-org/glm-4-9b-chat-hf) is a 9.4B
parameter dense decoder-only language model: 40 layers, hidden size 4096,
grouped-query attention with 32 query heads and 2 KV heads (head_dim 128) and
a QKV bias, partial interleaved RoPE over half of each head, a SwiGLU MLP of
size 13696, RMSNorm and a 151552-id vocabulary with an untied LM head. This
folder serves the transformers-format release (`zai-org/glm-4-9b-chat-hf`,
architecture `GlmForCausalLM`) with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, in BF16 with tensor parallelism. The implementation is
in `src/`, and [src/README.md](src/README.md) describes the architecture, the
load-time RoPE permutation and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

**Checkpoint license.** The checkpoint is released under the glm-4-9b License
(the `LICENSE` file of the checkpoint), not an open-source license. It allows
academic research use; commercial use requires registration with the
licensor, and the license adds attribution and use restrictions. Read it
before you use the weights. The code in this folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/glm
```

The install adds a `vllm.general_plugins` entry point (`glm_neuron`) that
registers `GlmForCausalLM` in every vLLM process (the front end, the engine
core and each Neuron worker), so `vllm serve` and `LLM(...)` with tensor
parallelism find it with no other setup. `pip uninstall
vllm-neuron-contrib-glm` removes it.

vLLM 0.32.0 registers `GlmForCausalLM` itself and serves it through its
Transformers modeling backend (`TransformersForCausalLM`). While this package
is installed, its registration replaces that entry for the architecture
string. Compared with vLLM's entry, this implementation runs BF16 weights only
(the factory rejects quantized checkpoints), takes `input_ids` only (no
`inputs_embeds`), and has no LoRA and no pipeline parallelism.

### Serve with the OpenAI-compatible server

The configuration below runs on one trn2.48xlarge node at TP 8 and LNC 1
(`"logical_nc_config": 1`, the default of vLLM Neuron 0.32.0.1.3.0, set
explicitly). TP 8 uses 8 of the node's 128 logical NeuronCores; at LNC 1 a
logical NeuronCore is one physical NeuronCore with 12 GiB of HBM, and the
BF16 weights take about 2.4 GB per rank. These are the flags of the serve
smoke in the validation report:

```bash
vllm serve zai-org/glm-4-9b-chat-hf \
    --revision 8599336fc6c125203efb2360bfaf4c80eef1d1bf \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [1024]}}'
```

- `--max-model-len 2048` is the model length of the integration test. It is
  below the checkpoint's `max_position_embeddings` (131072), so no
  `VLLM_ALLOW_LONG_MAX_MODEL_LEN` is needed. Model lengths above 2048 are
  untested. The logits are validated only for the two short prompts of the
  integration test (31 and 26 tokens); accuracy at longer prompts is
  untested.
- `--max-num-batched-tokens 1024` below `--max-model-len` turns on segmented
  (chunked) prefill: a prompt longer than 1024 tokens prefills in 1024-token
  chunks, and each chunk attends to the KV cache of the earlier chunks. The
  prompts of the integration test fit in one chunk. `num_batched_tokens_buckets`
  `[1024]` keeps prefill to one 1024-token graph.
- Prefix caching and asynchronous scheduling are off in every tested run.
- The first start compiles the 40-layer graphs, which can take longer than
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
        "model": "zai-org/glm-4-9b-chat-hf",
        "prompt": "The color of the sky is",
        "max_tokens": 32
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="zai-org/glm-4-9b-chat-hf",
    revision="8599336fc6c125203efb2360bfaf4c80eef1d1bf",
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=1024,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {"num_batched_tokens_buckets": [1024]},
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

# Your copy of contrib/models/glm/src/, under whatever name you gave it.
from your_package.factory import GlmForCausalLM

ModelRegistry.register_model("GlmForCausalLM", GlmForCausalLM)
```

That registration reaches vLLM's engine-core and worker processes only
because the offline path starts them with the `fork` start method, the default
for a Python script. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a child
re-imports from scratch and resolves vLLM's own `GlmForCausalLM` entry; use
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

- <https://huggingface.co/zai-org/glm-4-9b-chat-hf>, revision
  `8599336fc6c125203efb2360bfaf4c80eef1d1bf`. The tests pin this revision.

Other `GlmForCausalLM` (`model_type: glm`) checkpoints, for example the base
model `zai-org/glm-4-9b-hf`, have the same architecture, but none was tested.
The factory rejects a non-BF16 checkpoint, a checkpoint with a
`quantization_config`, a `neuron_config` `quantization` other than `bf16`, a
RoPE type other than the default, an activation other than SiLU and a rotary
dimension that is odd or larger than the head. The model rejects a tensor
parallel size that does not split the query heads, the KV heads, the MLP size
or the vocabulary evenly. The `zai-org/glm-4-9b-chat` release uses remote code
(`ChatGLMModel`, `model_type: chatglm`) and is not this architecture.

## Testing

The tests read the checkpoint from `GLM4_CHECKPOINT_PATH`, a local copy of the
pinned revision. Without it, the integration test downloads the pinned
revision (about 19 GB) from the HuggingFace hub, and the unit tests download
only the metadata files (`config.json`, the weight index and the tokenizer,
about 20 MB).

Every contrib folder has a `test/integration/test_model.py`, so run one model
folder per pytest invocation, or pass `--import-mode=importlib`.

### Integration test

Serves the model through vLLM on Neuron at TP 8 and LNC 1 on one node, with
the offline `LLM(...)` API, and validates the raw logits of 16 decoded tokens
for 2 short prompts (31 and 26 tokens) against a HuggingFace reference (an
FP32 baseline and a BF16 pass teacher-forced along the FP32 tokens). It runs
two cases, `[1-2048]` (batch 1) and `[4-2048]` (batch 4, four copies of each
prompt), both at a 2048-token model length with a 1024-token prefill chunk;
each prompt prefills in one chunk. GLM-4 has full causal attention on every
layer (no sliding window, chunked or local attention, and no ALiBi), so the
test has no long-prompt case. The tolerance map is the bf16 dense-golden map
of the template (argmax bound 1e-5; top-5 0.03, top-50 0.05, top-1000 0.08,
all 0.09). The test asserts `result.passed` of
`multi_prompt_logit_validation`: every prompt passes the two-way check
against the tolerance map, or the aggregate σ-ratio is at most 1.0, or the
aggregate Bhattacharyya check passes. It needs 8 logical NeuronCores at
LNC 1, which are 8 physical NeuronCores:

```bash
GLM4_CHECKPOINT_PATH=/path/to/glm-4-9b-chat-hf \
    pytest contrib/models/glm/test/integration/test_model.py \
    -v -s --timeout=7200
```

A first run computes the HuggingFace references on the host CPU (the FP32
model alone takes about 38 GB of host memory) and compiles the TP 8 graphs.
The test raises `VLLM_ENGINE_READY_TIMEOUT_S`,
`NEURON_LIBTORCH_COMPILATION_TIMEOUT` and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`
unless they are already set. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the
references for later runs.

### Unit tests (CPU mode)

No Neuron hardware is needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/glm/test/unit/ -v -s --timeout=3600
```

- `test_glm_cpu.py`: the registration contract (architecture string, vLLM's
  model protocol, `src/plugin.py` and the `pyproject.toml` entry point), the
  config parse, the factory checks and the tensor parallel size check, the
  RoPE permutation and frequencies and RMSNorm against HF, a compiled rotary
  graph with no in-place write, the TP 8 QKV and gate/up loaders (also for a
  model built on the meta device, with 8 CPU ranks), the weight mapping
  against the checkpoint index, and the padded-prefill KV write (slot -1) and
  segmented-prefill block table.
- `test_glm_cpu.py::test_glm_full_model_load_and_prefill_logits_cpu` runs
  only when `GLM4_CHECKPOINT_PATH` is set: a 40-layer TP 8 CPU load of the
  real weights, then prefill logits compared three-way with HF. It is skipped
  otherwise.
- `test_tiny_glm_e2e.py`: the whole vLLM pipeline (load, prefill, decode,
  greedy sampling) at TP 4 on a random-weight 2-layer GLM with the same
  attention layout per rank as the real model at TP 8, against HF.

Without `GLM4_CHECKPOINT_PATH`, the CPU run on vLLM Neuron 0.32.0.1.3.0 gives
49 passed, 1 skipped.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_glm_src`, so the folder keeps working when it is copied into an
application. `test/glm_test_utils.py` holds the shared checkpoint helpers, and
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
tokens with 512 generated tokens, which prefills in two 1024-token chunks.
The long-prompt smoke checks that the request completes; its output is not
compared with a reference.

### Exceptions

- Untested: tensor parallel sizes other than 8 on device, LNC 2, Trn3, other
  vLLM Neuron and Neuron SDK versions, and other checkpoints of the
  architecture.
- Untested: logit accuracy for prompts longer than the two short prompts of
  the integration test (31 and 26 tokens), including any prompt that
  prefills in more than one 1024-token chunk; model lengths above 2048 tokens
  (the checkpoint allows 131072); and the flash-attention prefill path
  (`max_num_batched_tokens >= max_model_len`).
- Untested: prefix caching, asynchronous scheduling, non-greedy on-device
  sampling, speculative decoding, the FP8 KV cache and dataset evaluation.
- Not implemented: quantized weights, LoRA, `inputs_embeds`, pipeline
  parallelism and multimodal input.
- The integration test packs logits with its own `_full_vocab_generate_fn`
  instead of the plugin's `create_offline_vllm_generate_fn`, because the
  model scores 151552 ids and the tokenizer has 151329 base tokens; see the
  function's docstring. The comparison and the tolerance map are the
  plugin's.
