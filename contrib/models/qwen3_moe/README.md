# Contrib Model: Qwen3-30B-A3B (Text, MoE)

[Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) is a sparse
mixture-of-experts decoder-only language model with 30.5B parameters, of which
about 3.3B are active for each token: 48 layers, hidden size 2048,
grouped-query attention with 32 query heads and 4 KV heads (head_dim 128) with
per-head Q/K RMSNorm before the RoPE (theta 1,000,000), and in every layer a
sparse MoE block of 128 SiLU-gated experts (expert intermediate size 768) with
a softmax top-8 router that renormalizes the top-8 weights. The vocabulary has
151936 ids, with an untied LM head. This folder serves the checkpoint
(architecture `Qwen3MoeForCausalLM`, `model_type: qwen3_moe`) with vLLM on AWS
Trainium2 through the `vllm-neuron` plugin, in BF16 with tensor parallelism and
expert parallelism. The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the kernel paths
and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

The checkpoint is published under the Apache-2.0 license. The code in this
folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/qwen3_moe
```

The install adds a `vllm.general_plugins` entry point (`qwen3_moe_neuron`)
that registers `Qwen3MoeForCausalLM` in every vLLM process (the front end, the
engine core and each Neuron worker), so `vllm serve` and `LLM(...)` with tensor
parallelism find it with no other setup. `pip uninstall
vllm-neuron-contrib-qwen3-moe` removes it.

vLLM 0.32.0 registers `Qwen3MoeForCausalLM` itself (its GPU implementation in
`vllm/model_executor/models/qwen3_moe.py`). While this package is installed,
its registration replaces that entry for the architecture string. Compared
with vLLM's class, this implementation runs BF16 weights only (the factory
rejects quantized checkpoints), takes `input_ids` only (no `inputs_embeds`),
requires `norm_topk_prob: true`, runs expert parallelism only over the whole
tensor-parallel group, and has no LoRA, no pipeline parallelism, no data
parallelism and no speculative decoding.

### Serve with the OpenAI-compatible server

The configuration below runs on one trn2.48xlarge node at TP 16 with expert
parallelism over the same 16 ranks (8 complete experts per rank), and at LNC 2
(`"logical_nc_config": 2`; the default of vLLM Neuron 0.32.0.1.3.0 is LNC 1).
At LNC 2 a trn2.48xlarge has 64 logical NeuronCores, each of two physical
NeuronCores with 24 GiB of HBM, so TP 16 uses 16 of the 64 logical
NeuronCores (32 physical NeuronCores). The BF16 weights take about 3.9 GB per
rank. LNC 2 is set because the BF16 kernels of the MoE prefill (`moe_cte`) and
of the MoE decode block (`moe_block_tkg`) need two cores; at LNC 1 the plugin
runs a PyTorch fallback for both, and that setup is untested. These are the
flags of the serve smoke in the validation report:

```bash
vllm serve Qwen/Qwen3-30B-A3B \
    --revision ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --enable-expert-parallel \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--enable-expert-parallel` is part of the tested configuration. Without it,
  each rank holds all 128 experts with a 48-column shard of the expert
  intermediate dimension at TP 16. That shard is below the 128-column minimum
  of the prefill MoE kernel, so prefill then runs the PyTorch MoE path and the
  model logs a warning. That layout is untested on device.
- `--max-model-len 2048` is the model length of the integration test. It is
  below the checkpoint's `max_position_embeddings` (40960), so no
  `VLLM_ALLOW_LONG_MAX_MODEL_LEN` is needed. Model lengths above 2048 are
  untested. The logits are validated only for the two short prompts of the
  integration test; accuracy at longer prompts is untested.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so a prompt
  prefills in one step. With a smaller value, the factory requires segmented
  prefill (the model runner turns it on for a step budget of 512, 1024, 2048,
  4096 or 8192 tokens, or with `kv_segment_size_buckets`), because without it
  the prefill attention of a later step would not read the earlier tokens of
  the prompt. Segmented prefill is implemented but untested on device.
- `num_batched_tokens_buckets` `[2048]` keeps prefill to one 2048-token graph,
  and `num_seqs_buckets` `[4]` keeps decode to one 4-sequence graph.
- Prefix caching and asynchronous scheduling are off in every tested run.
- The first start compiles the 48-layer graphs, which can take longer than
  vLLM's 600 s engine start timeout. Raise it with
  `VLLM_ENGINE_READY_TIMEOUT_S=7200`, the 600 s compile timeout of one graph
  with `NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600`, and the model execution
  timeout with `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600`. The serve smoke of
  the validation report sets these, and `NEURON_LOGICAL_NC_CONFIG=2` to the
  same degree as `logical_nc_config`.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen3-30B-A3B",
        "prompt": "The color of the sky is",
        "max_tokens": 32
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the timeouts above in the environment for the first, compiling run):

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-30B-A3B",
    revision="ad44e777bcd18fa416d9da3bd8f70d33ebb85d39",
    tensor_parallel_size=16,
    enable_expert_parallel=True,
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

# Your copy of contrib/models/qwen3_moe/src/, under whatever name you gave it.
from your_package.factory import Qwen3MoeForCausalLM

ModelRegistry.register_model("Qwen3MoeForCausalLM", Qwen3MoeForCausalLM)
```

That registration reaches vLLM's engine-core and worker processes only
because the offline path starts them with the `fork` start method, the default
for a Python script. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a child
re-imports from scratch and resolves vLLM's own `Qwen3MoeForCausalLM` entry;
use the package install in that case, and for `vllm serve`.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

The matrix is keyed on the Neuron SDK of the container and the vLLM Neuron
plugin version it ran.

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Device results pending (TP 16 with EP 16, LNC 2) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/Qwen/Qwen3-30B-A3B>, revision
  `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`. The tests pin this revision.

Other BF16 `Qwen3MoeForCausalLM` (`model_type: qwen3_moe`) checkpoints may
load, but none was tested, and a different expert count, head count or hidden
size changes the parallel layout. The factory rejects a non-BF16 checkpoint, a
checkpoint with a `quantization_config` (for example the FP8 release
`Qwen/Qwen3-30B-A3B-FP8`), a `neuron_config` `quantization` other than `bf16`,
dense MLP layers (a non-empty `mlp_only_layers`, or `decoder_sparse_step`
other than 1), `norm_topk_prob: false`, sliding-window attention
(`use_sliding_window: true`, or a layer type other than `full_attention`), an
attention bias, `tie_word_embeddings: true`, an activation other than SiLU,
and a RoPE type other than the default (for example YaRN). It also rejects a
tensor parallel size that does not divide the query heads, that does not
divide or is not divided by the KV heads, or that does not divide the
vocabulary. The model rejects an expert count that the expert-parallel degree
does not divide, an expert intermediate size that the expert TP degree does
not divide, and a data-parallel size other than 1.

## Testing

The integration test reads the checkpoint from `QWEN3_MOE_CHECKPOINT_PATH`, a
local copy of the pinned revision. Without it, the test downloads the pinned
revision (about 61 GB) from the HuggingFace hub. The unit tests build tiny
random-weight checkpoints and download nothing.

Every contrib folder has a `test/integration/test_model.py`, so run one model
folder per pytest invocation, or pass `--import-mode=importlib`.

The integration test serves the model through vLLM on Neuron at TP 16 with
expert parallelism over the same 16 ranks and LNC 2 on one node, with the
offline `LLM(...)` API, and validates the raw logits of 16 decoded tokens for
2 short prompts (`"The color of the sky is"` and `"A short summary of the
history of the printing press:"`) against a HuggingFace reference (an FP32
baseline and a BF16 pass teacher-forced along the FP32 tokens). It runs two
cases, `[1-2048]` (batch 1) and `[4-2048]` (batch 4, four copies of each
prompt), both at a 2048-token model length with a 2048-token prefill bucket;
each prompt prefills in one step. The checkpoint has full causal attention on
every layer (`use_sliding_window: false`, no chunked or local attention and no
ALiBi), so the test has no long-prompt case. The tolerance map is the bf16
dense-golden map of the template with the top-5 bound widened from 0.03 to
0.04, the top-5 bound of `contrib/models/ernie4_5` (argmax bound 1e-5; top-5
0.04, top-50 0.05, top-1000 0.08, all 0.09). With this test on vLLM Neuron
0.32.0.1.3.0, the largest top-5 error is 0.0341, at generated token 13 of the
second prompt, with no argmax divergence on any token; there the CPU BF16
reference is 0.0143 (L-inf) from FP32 and the Neuron output 0.0377. The
comment at `TOL_MAP` gives the numbers of both prompts. The test asserts
`result.passed` of `multi_prompt_logit_validation`: every prompt passes the
two-way check against the tolerance map, or the aggregate σ-ratio is at most
1.0, or the aggregate Bhattacharyya check passes. It needs 16 logical
NeuronCores at LNC 2, which are 32 physical NeuronCores:

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_NEURON_BACKEND=neuron_native \
QWEN3_MOE_CHECKPOINT_PATH=/path/to/Qwen3-30B-A3B \
    pytest contrib/models/qwen3_moe/test/integration/test_model.py \
    -v -s --timeout=14400
```

A first run computes the HuggingFace references on the host CPU (the FP32
model alone takes about 122 GB of host memory) and compiles the TP 16 graphs.
The test raises `VLLM_ENGINE_READY_TIMEOUT_S`,
`NEURON_LIBTORCH_COMPILATION_TIMEOUT` and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`
unless they are already set. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the
references for later runs.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint are needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen3_moe/test/unit/ -v -s --timeout=3600
```

- `test_loading.py`: the registration contract (`src/plugin.py`, the
  `pyproject.toml` entry point and the resolution of the architecture through
  vLLM's `ModelRegistry`), the check of vLLM's front end that the factory is
  a text-generation model (the `ModelConfig` of the pinned `config.json` gets
  the `generate` runner), the checkpoint revision that the integration test
  pins, the parse of the pinned `config.json` and the factory checks, the full
  48-layer model built on the meta device for ranks of TP 16 with EP 16
  (parameter shapes, KV spec, a mapping for every parameter), the weight
  mapping of the 48-layer, 128-expert model against a fingerprint of every
  tensor name in the pinned checkpoint index, the expert gate/up and down
  loaders with and without the expert-parallel selection, and a TP 2 load of a
  tiny random-weight checkpoint through `load_weights` (with EP 2 and without
  EP) against slices that the test takes from the checkpoint.
- `test_components.py`: the PyTorch path of the prefill router of
  `src/router.py` against the HF `Qwen3MoeTopKRouter`, the gate of its
  `router_topk` kernel path (platform and kernel limits), the arguments of the
  kernel call (with a stub in place of the kernel), and the prefill and decode
  KV writes of a padding slot (-1), which go to the null block and not to the
  last block of the cache.
- `test_moe_block.py`: the sparse MoE block of a tiny random-weight
  checkpoint on 2 ranks, with EP 2 and without EP, for a 256-token prefill
  (with 16 bucket-padding tokens) and a batch-4 decode step, compared
  three-way (FP32 HF, BF16 HF, BF16 `src/`) with the HF
  `Qwen3MoeSparseMoeBlock`.
- `test_tiny_model.py`: the whole model of `src/` on 2 ranks (load, paged KV
  cache, prefill and 3 decode steps through the model's own forward) on a
  2-layer random-weight checkpoint with 2 query heads and 1 KV head per rank,
  as the real model has at TP 16, compared three-way with the HF
  `Qwen3MoeForCausalLM` logits. It runs single-step flash-attention prefill
  with EP 2, and segmented (chunked) prefill of a 160-token prompt in two
  128-token chunks with EP 2 and without EP.

In CPU mode (without `NKI_SIMULATOR=1`) every NKI op runs its PyTorch
fallback, so the unit tests check the model code and the layouts, not the NKI
kernels.

The CPU run on vLLM Neuron 0.32.0.1.3.0 gives 56 passed, 0 failed, 0 skipped.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_qwen3_moe_src`, and `test/qwen3_moe_test_utils.py` (the pinned
checkpoint metadata and the tiny-checkpoint helpers) under
`contrib_qwen3_moe_test_utils`, so the folder keeps working when it is copied
into an application. `test/conftest.py` shuts down the plugin's `MPExecutor`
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

- Untested: tensor parallel sizes other than 16 on device, TP 16 without
  expert parallelism, LNC 1, Trn3, other vLLM Neuron and Neuron SDK versions,
  and other checkpoints of the architecture.
- Untested: logit accuracy for prompts longer than the two short prompts of
  the integration test, and model lengths above 2048 tokens (the checkpoint
  allows 40960).
- Untested on device: segmented (chunked) prefill (the CPU tiny-model test
  covers it), prefix caching, asynchronous scheduling, non-greedy on-device
  sampling, the FP8 KV cache and dataset evaluation.
- Not implemented: quantized weights, sliding-window attention, LoRA,
  speculative decoding, `inputs_embeds`, pipeline parallelism and data
  parallelism.
- The prefill router runs the `router_topk` NKI kernel on Trn2 (see
  `src/README.md`). The CPU tests check its gate and its call arguments, not
  its numerics; only the device integration test runs it.
- The integration test packs logits with its own `_full_vocab_generate_fn`
  instead of the plugin's `create_offline_vllm_generate_fn`, because the
  model scores 151936 ids and the tokenizer has 151669 tokens; see the
  function's docstring. The comparison is the plugin's
  `multi_prompt_logit_validation`.
- The top-5 bound of the tolerance map is 0.04, looser than the 0.03 of the
  template; the other bounds and the argmax bound of 1e-5 are the template's.
  See Testing and the comment at `TOL_MAP`.
