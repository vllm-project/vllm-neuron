# Glm4MoeLite (GLM-4.7-Flash)

Serve the GLM-4.7-Flash text model (`zai-org/GLM-4.7-Flash`, architecture
`Glm4MoeLiteForCausalLM`) with vLLM on AWS Trainium through the
`vllm-neuron` plugin. The implementation is in `src/`, and `src/README.md`
describes the architecture and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/glm4_moe_lite
```

The install makes `src/` importable as the `glm4_moe_lite_neuron` package and
adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`Glm4MoeLiteForCausalLM` in every vLLM process. `vllm serve` and `LLM(...)`
then find the architecture with no other setup.

vLLM ships its own `Glm4MoeLiteForCausalLM` class. The install replaces that
entry of vLLM's model registry with the Neuron class in this folder. The
Neuron class differs from vLLM's class in these ways:

- It keeps an expanded K/V cache (one K and one V head of 256 for each of the
  20 query heads), where vLLM's class keeps the compressed MLA latent. So it
  needs `VLLM_MLA_DISABLE=1`, which makes vLLM size the KV cache from the
  K/V heads. The factory stops an engine that sizes the cache for the latent.
- It runs the BF16 checkpoint only, with the default RoPE, and rejects
  quantized checkpoints.
- It supports tensor parallelism only: no pipeline parallelism, no expert
  parallelism and no LoRA.
- It does not load the multi-token prediction (MTP) layer of the checkpoint,
  so speculative decoding with vLLM's `Glm4MoeLiteMTPModel` draft is not
  supported.
- It needs `--max-num-batched-tokens` of at least `--max-model-len`, so that
  each prompt prefills in one step, and it does not support segmented
  prefill or prefix caching.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. It listens on port 8000, the default. The first start
compiles the Neuron graphs of 47 layers, which can take longer than the vLLM
defaults of 600 s for the engine start and 300 s for one model execution, so
the tested setup raises the time limits. It also sets `VLLM_MLA_DISABLE=1`
and the LNC degree in the environment, with the same value as
`logical_nc_config`, and the `neuron_native` backend (the default):

```bash
export VLLM_NEURON_BACKEND=neuron_native
export VLLM_MLA_DISABLE=1
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
vllm serve zai-org/GLM-4.7-Flash \
    --host 127.0.0.1 \
    --revision 7dd20894a642a0aa287e9827cb1a1f7f91386b67 \
    --tensor-parallel-size 4 \
    --dtype bfloat16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "zai-org/GLM-4.7-Flash",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--tensor-parallel-size 4` at LNC 2 uses 4 of the 64 logical NeuronCores
  of a `trn2.48xlarge` (8 physical NeuronCores, 24 GiB of HBM per rank). The
  20 heads give 5 heads on each rank, and the 64 experts are on every rank
  with the expert intermediate size of 1,536 split into 384 per rank. The
  BF16 weights take about 15 GB per rank. The model builds only at TP 1, 2
  and 4, the degrees that divide the 20 heads and the 1,536-wide experts.
- `"logical_nc_config": 2` runs the server at LNC 2. At the 0.32.0.1.3.0
  default, LNC 1, a rank has 12 GiB of HBM, less than the weights of a rank
  at TP 4. LNC 1 is untested.
- `VLLM_MLA_DISABLE=1` is required (see above).
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. The logits are validated for two short prompts (see
  Testing). Accuracy at longer prompts, up to the 2,048-token model length,
  is untested. The checkpoint's `max_position_embeddings` is 202,752; model
  lengths above 2,048 are untested.
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[4]` limit
  the compile to one prefill graph and one decode graph. A shorter prompt
  pads to the 2,048-token prefill graph, and a single request runs in the
  batch-4 decode graph.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`
  are the tested settings. `all_greedy` makes every request greedy, whatever
  its `temperature`. Sampled decoding (without `all_greedy`) is untested.
- `--no-enable-prefix-caching`: vLLM Neuron 0.32.0.1.3.0 refuses prefix
  caching without segmented prefill, which this model does not support.

### Offline inference with the Python API

```python
import os

# Size the KV cache from the K/V heads, not from the MLA latent.
os.environ["VLLM_MLA_DISABLE"] = "1"

from vllm import LLM, SamplingParams

llm = LLM(
    model="zai-org/GLM-4.7-Flash",
    revision="7dd20894a642a0aa287e9827cb1a1f7f91386b67",
    tensor_parallel_size=4,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 4, LNC 2) | Not tested |

The Trn2 cell is the configuration of the integration test; its device
results are pending (see the validation report). Everything outside the
tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/zai-org/GLM-4.7-Flash>, revision
  `7dd20894a642a0aa287e9827cb1a1f7f91386b67`. The integration test pins this
  revision (set `GLM4_MOE_LITE_CHECKPOINT_PATH` to a local snapshot of it to
  skip the download). The checkpoint license is MIT.

Other checkpoints with the `Glm4MoeLiteForCausalLM` architecture were not
run. The factory rejects a checkpoint that is not BF16, a quantized
checkpoint, and a config with `q_lora_rank` unset, `attention_bias=True`, a
RoPE type other than `default`, `n_group` different from `topk_group`, a
`topk_method` other than `noaux_tc`, or a `hidden_act` other than `silu`. The
config rejects an `mlp_layer_types` list that is not dense layers followed by
sparse layers. The model rejects a tensor-parallel degree that does not
divide the heads, the vocabulary or the MLP and expert intermediate sizes, and
a Q/K head dimension that differs from the V head dimension.

## Testing

Collect one contrib model for each pytest run: every contrib folder has a
`test/integration/test_model.py`, so a run over several folders needs
`--import-mode=importlib`.

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 4 at LNC 2). The HuggingFace reference (the transformers
`Glm4MoeLiteForCausalLM`) runs on the host CPU in FP32 and in BF16. Set
`VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits between runs, and
`GLM4_MOE_LITE_CHECKPOINT_PATH` to a local snapshot of the pinned revision.
The test sets `VLLM_MLA_DISABLE=1` and `logical_nc_config` 2 itself; set
`NEURON_LOGICAL_NC_CONFIG=2` and the time limits of the serve command as well:

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 \
    pytest contrib/models/glm4_moe_lite/test/integration/test_model.py \
    -v -s --timeout=14400
```

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, so the test fails early with an explanation when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1 and batch 4, 2,048-token model
length). Each case validates 16 decoded tokens for two short prompts,
`"The color of the sky is"` and
`"A short summary of the history of the printing press:"`, with the template
tolerance map (K5 0.03, K50 0.05, K1000 0.08, All 0.09, atol 1e-5). The test
asserts `result.passed`: every prompt passes its two-way check against the
tolerance map, or the aggregate sigma ratio is at most 1.0, or the aggregate
Bhattacharyya check passes. The model has no sliding window, chunked
attention or position-dependent bias, so the test has no long-prompt case.
Logit accuracy at prompts longer than the two short prompts is untested.

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no GLM-4.7-Flash weights:

- `test_loading.py` (34 tests): the entry point and the registration
  contract, the config mapping (from a dict, a file and a transformers
  config), the factory and engine-setting rejections, the 47-layer model at
  TP 4 on the meta device (shapes, KV spec, and weight mappings against the
  tensor names of the published checkpoint layout, 9,491 tensors without the
  MTP layer), the attention, expert
  and router weight loaders, and the RoPE row permutation and RoPE tables
  against transformers.
- `test_components.py` (22 tests): the MLA attention (prefill, then decode
  steps on the paged KV cache), the MoE block in prefill and decode, the
  dense MLP and the `noaux_tc` routing against the transformers modules; the
  KV write with a padding slot (-1); the kernel gates; and the decode
  attention, router logits and d-tiled `attention_cte` kernels on the NKI CPU
  simulator at the LNC 1 and LNC 2 launch grids, against their PyTorch paths.
- `test_tiny_e2e.py` (6 tests): a random-weight tiny checkpoint (two layers,
  256-dim MLA heads, 8 experts that every token selects) loaded through the
  factory and
  `load_weights` at TP 2 with `MPExecutor` (prefill and decode logits against
  transformers); served through vLLM in CPU mode at TP 2 and LNC 2 at batch 1
  and batch 2, once with the PyTorch paths and once with the NKI kernels on
  the simulator, with the logits checked against transformers in FP32 and
  BF16; and the factory stopping an engine that would split a prompt.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/glm4_moe_lite/test/unit/ -v --timeout=1800
```

The NKI CPU simulator checks that the kernel calls of the model run and give
the values of their PyTorch paths on CPU. It does not measure device
numerics or performance.

### Optional: module tests

This folder has no module tests. The unit tests check the components on CPU,
and the integration test checks the assembled model on device.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

CPU unit tests: 62 passed, 0 failed, in CPU mode in the
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`
image.

Device results pending.

#### Environment

Device results pending.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending.

### Model configuration

The architecture class is `Glm4MoeLiteForCausalLM` (`src/factory.py`
validates the config and the engine settings and selects `src/model.py`).
The attention shards the 20 heads over the 4 ranks, 5 each, with an expanded
K/V cache of 5 heads of 256 on each rank. The MoE layers keep all 64 experts
on every rank and split the expert intermediate size. The router computes its
logits in FP32. The prefill attention runs the nkilib `attention_cte` kernel
with a 256-dim head, and the decode attention runs the
`block_kv_decode_attention` kernel in `src/kernels/`.

### Exceptions

- **Other parallel layouts:** TP degrees other than 4, LNC 1, expert
  parallelism, pipeline and data parallelism, and more than one node are
  untested on Neuron. TP 1 and TP 2 run only in the CPU unit tests.
- **Trn3 and other plugin versions:** untested. The code in this folder is
  for vLLM Neuron 0.32.0.1.3.0.
- **Quantization and the FP8 KV cache:** weight quantization is not
  supported. The FP8 KV cache is untested.
- **Prefix caching, chunked and segmented prefill:** not supported. Every
  run sets `--max-num-batched-tokens` equal to `--max-model-len`, so each
  prompt prefills in one step.
- **Context:** the runs use a 2,048-token model length. The logits are
  validated for two short prompts only. Logit accuracy at longer prompts, up
  to 2,048 tokens, is untested, and so are model lengths above 2,048, up to
  the 202,752-token `max_position_embeddings` of the checkpoint.
- **MTP, speculative decoding, LoRA, sampled (non-greedy) on-device
  sampling:** not supported (MTP, LoRA) or untested.
- **No dataset evaluation and no performance figures.**
