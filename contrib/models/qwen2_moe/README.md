# Contrib Model: Qwen1.5-MoE-A2.7B (Text)

[Qwen1.5-MoE-A2.7B](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B) is a
mixture-of-experts decoder-only language model with 14.3B parameters, of which
2.7B are active for each token: 24 layers, hidden size 2048, multi-head
attention with 16 query heads and 16 KV heads (head_dim 128) and a QKV bias,
RoPE (theta 1,000,000), RMSNorm, and a sparse MoE block in every layer. The
MoE block has 60 routed experts (SwiGLU, intermediate size 1408) with a softmax
top-4 router that does not renormalize the top-4 weights, plus one shared
expert (SwiGLU, intermediate size 5632) scaled by a sigmoid gate. The
vocabulary has 151936 ids, with an untied LM head. This folder serves the
checkpoint (architecture `Qwen2MoeForCausalLM`) with vLLM on AWS Trainium2
through the `vllm-neuron` plugin, in BF16 with tensor parallelism. The
implementation is in `src/`, and [src/README.md](src/README.md) describes the
architecture, the kernel paths and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

**Checkpoint license.** The HuggingFace card of the checkpoint gives the
license as `other` and points to the `LICENSE` file of the checkpoint. It is
not an open-source license. Read it before you use the weights. The code in
this folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/qwen2_moe
```

The install adds a `vllm.general_plugins` entry point (`qwen2_moe_neuron`)
that registers `Qwen2MoeForCausalLM` in every vLLM process (the front end, the
engine core and each Neuron worker), so `vllm serve` and `LLM(...)` with tensor
parallelism find it with no other setup. `pip uninstall
vllm-neuron-contrib-qwen2-moe` removes it.

vLLM 0.32.0 registers `Qwen2MoeForCausalLM` itself (its GPU implementation in
`vllm/model_executor/models/qwen2_moe.py`). While this package is installed,
its registration replaces that entry for the architecture string. Compared
with vLLM's class, this implementation runs BF16 weights only (the factory
rejects quantized checkpoints), takes `input_ids` only (no `inputs_embeds`),
has no sliding-window attention (the factory rejects
`use_sliding_window: true`), no expert parallelism, no LoRA, no pipeline
parallelism and no speculative decoding.

### Serve with the OpenAI-compatible server

The configuration below runs on one trn2.48xlarge node at TP 8 and LNC 2
(`"logical_nc_config": 2`; the default of vLLM Neuron 0.32.0.1.3.0 is LNC 1).
At LNC 2 a trn2.48xlarge has 64 logical NeuronCores, each of two physical
NeuronCores with 24 GiB of HBM, so TP 8 uses 8 of the 64 logical NeuronCores
(16 physical NeuronCores). The BF16 weights take about 3.6 GB per rank. LNC 2
is set because the BF16 kernels of the MoE prefill (`moe_cte`) and of the MoE
decode block (`moe_block_tkg`) need two cores; at LNC 1 the plugin runs a
PyTorch fallback for both, and that setup is untested. These are the flags of
the serve smoke in the validation report:

```bash
vllm serve Qwen/Qwen1.5-MoE-A2.7B \
    --revision 1a758c50ecb6350748b9ce0a99d2352fd9fc11c9 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--max-model-len 2048` is the model length of the integration test. It is
  below the checkpoint's `max_position_embeddings` (8192), so no
  `VLLM_ALLOW_LONG_MAX_MODEL_LEN` is needed. Model lengths above 2048 are
  untested. The logits are validated only for the two short prompts of the
  integration test; accuracy at longer prompts is untested.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so a prompt
  prefills in one step. The factory refuses a smaller value unless
  `kv_segment_size_buckets` turns on segmented prefill, because without it the
  prefill attention of a later step would not read the earlier tokens of the
  prompt. Segmented prefill is implemented but untested.
- `num_batched_tokens_buckets` `[2048]` keeps prefill to one 2048-token graph,
  and `num_seqs_buckets` `[4]` keeps decode to one 4-sequence graph.
- Prefix caching and asynchronous scheduling are off in every tested run.
- The first start compiles the 24-layer graphs, which can take longer than
  vLLM's 600 s engine start timeout. Raise it with
  `VLLM_ENGINE_READY_TIMEOUT_S=7200`, and the 600 s compile timeout of one
  graph with `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`. The serve smoke of
  the validation report sets both, and `NEURON_LOGICAL_NC_CONFIG=2` to the
  same degree as `logical_nc_config`.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen1.5-MoE-A2.7B",
        "prompt": "The color of the sky is",
        "max_tokens": 32
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen1.5-MoE-A2.7B",
    revision="1a758c50ecb6350748b9ce0a99d2352fd9fc11c9",
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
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

# Your copy of contrib/models/qwen2_moe/src/, under whatever name you gave it.
from your_package.factory import Qwen2MoeForCausalLM

ModelRegistry.register_model("Qwen2MoeForCausalLM", Qwen2MoeForCausalLM)
```

That registration reaches vLLM's engine-core and worker processes only
because the offline path starts them with the `fork` start method, the default
for a Python script. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a child
re-imports from scratch and resolves vLLM's own `Qwen2MoeForCausalLM` entry;
use the package install in that case.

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

- <https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B>, revision
  `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`. The tests pin this revision.

Other `Qwen2MoeForCausalLM` (`model_type: qwen2_moe`) checkpoints, for example
`Qwen/Qwen1.5-MoE-A2.7B-Chat`, may load, but none was tested. The factory
rejects a non-BF16 checkpoint, a checkpoint with a `quantization_config`, a
`neuron_config` `quantization` other than `bf16`, a layer without a MoE block
(`decoder_sparse_step` other than 1, or a non-empty `mlp_only_layers`),
`use_sliding_window: true`, `qkv_bias: false`, `tie_word_embeddings: true`, an
activation other than SiLU, and a RoPE type other than the default. It also
rejects a tensor parallel size that does not split the attention heads into
an even count per rank, or that does not divide the KV heads, the expert and
shared-expert intermediate sizes and the vocabulary. For this checkpoint it
accepts TP 1, 2, 4 and 8.

## Testing

The tests read the checkpoint from `QWEN2_MOE_CHECKPOINT_PATH`, a local copy
of the pinned revision. Without it, the integration test downloads the pinned
revision (about 28.6 GB) from the HuggingFace hub. The unit tests need no
checkpoint.

Every contrib folder has a `test/integration/test_model.py`, so run one model
folder per pytest invocation, or pass `--import-mode=importlib`.

### Integration test

Serves the model through vLLM on Neuron at TP 8 and LNC 2 on one node, with
the offline `LLM(...)` API, and validates the raw logits of 16 decoded tokens
for 2 short prompts (`"The color of the sky is"` and `"A short summary of the
history of the printing press:"`) against a HuggingFace reference (an FP32
baseline and a BF16 pass teacher-forced along the FP32 tokens). It runs two
cases, `[1-2048]` (batch 1) and `[4-2048]` (batch 4, four copies of each
prompt), both at a 2048-token model length with a 2048-token prefill bucket;
each prompt prefills in one step. The checkpoint has full causal attention on
every layer (`use_sliding_window: false`, no chunked or local attention and
no ALiBi), so the test has no long-prompt case. The tolerance map is the bf16
dense-golden map of the template (argmax bound 1e-5; top-5 0.03, top-50 0.05,
top-1000 0.08, all 0.09). The test asserts `result.passed` of
`multi_prompt_logit_validation`: every prompt passes the two-way check
against the tolerance map, or the aggregate σ-ratio is at most 1.0, or the
aggregate Bhattacharyya check passes. It needs 8 logical NeuronCores at
LNC 2, which are 16 physical NeuronCores:

```bash
NEURON_LOGICAL_NC_CONFIG=2 \
QWEN2_MOE_CHECKPOINT_PATH=/path/to/Qwen1.5-MoE-A2.7B \
    pytest contrib/models/qwen2_moe/test/integration/test_model.py \
    -v -s --timeout=10800
```

A first run computes the HuggingFace references on the host CPU (the FP32
model alone takes about 57 GB of host memory) and compiles the TP 8 graphs.
The test raises `VLLM_ENGINE_READY_TIMEOUT_S`,
`NEURON_LIBTORCH_COMPILATION_TIMEOUT` and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`
unless they are already set. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the
references for later runs.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint are needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen2_moe/test/unit/ -v -s --timeout=3600
```

`test_qwen2_moe_cpu.py` covers the registration contract (`src/plugin.py`,
the `pyproject.toml` entry point, the resolution of the architecture
through vLLM's `ModelRegistry`, and the check that vLLM's front end accepts
the factory as a text generation model), the parse of the published `config.json`
and the factory checks, the full 24-layer model built on the meta device for
each of the 8 TP ranks (parameter shapes, KV spec, and weight mappings that
cover exactly the 4,659 tensors of the published checkpoint), the expert and
QKV-bias loaders (the shards of all ranks rebuild the checkpoint tensors), the
padded-prefill KV write (slot -1 goes to the null block), the PyTorch router
path against the HF router and shared-expert gate, and the prefill and decode
paths of the sparse MoE block against HF `Qwen2MoeSparseMoeBlock` at TP 1.

The CPU run on vLLM Neuron 0.32.0.1.3.0 gives 40 passed, 0 failed, 0
skipped.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_qwen2_moe_src`, so the folder keeps working when it is copied into
an application. `test/conftest.py` shuts down the plugin's `MPExecutor`
worker pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending. This section will record the environment (image,
instance, LNC, TP and versions), the results of the unit tests, of
`test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]`, the
per-prompt logit tables and the criterion that passed each case, and two
serve smokes with the command under Usage: three short `/v1/completions`
prompts (`max_tokens` 32, `temperature` 0), and one prompt of up to 1,472
tokens with 512 generated tokens, which prefills in one step. The
long-prompt smoke checks that the request completes; its output is not
compared with a reference.

### Exceptions

- Untested: tensor parallel sizes other than 8 on device, LNC 1, Trn3, other
  vLLM Neuron and Neuron SDK versions, and other checkpoints of the
  architecture.
- Untested: logit accuracy for prompts longer than the two short prompts of
  the integration test, and model lengths above 2048 tokens (the checkpoint
  allows 8192).
- Untested: segmented (chunked) prefill (`kv_segment_size_buckets`), prefix
  caching, asynchronous scheduling, non-greedy on-device sampling, the FP8 KV
  cache and dataset evaluation.
- Not implemented: quantized weights, expert parallelism, sliding-window
  attention, LoRA, speculative decoding, `inputs_embeds` and pipeline
  parallelism.
- The integration test packs logits with its own `_full_vocab_generate_fn`
  instead of the plugin's `create_offline_vllm_generate_fn`, because the
  model scores 151936 ids and the tokenizer has 151643 base tokens; see the
  function's docstring. The comparison and the tolerance map are the
  plugin's.
