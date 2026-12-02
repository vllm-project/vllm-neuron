# HY-V3 (Text)

Serve a HY-V3 text model (`tencent/Hy3-preview-Base`) with vLLM on AWS
Trainium through the `vllm-neuron` plugin. The implementation is in `src/`,
and `src/README.md` describes the architecture and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/hy_v3
```

The install makes `src/` importable as the `hy_v3_neuron` package and adds a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`HYV3ForCausalLM` in every vLLM process. `vllm serve` and `LLM(...)` then
find the architecture with no other setup.

vLLM ships its own `HYV3ForCausalLM` (for GPUs). The install replaces that
entry of vLLM's model registry with the Neuron class in this folder. The Neuron
class differs from vLLM's class in these ways:

- It runs BF16 checkpoints only, with default RoPE only.
- It does not build the multi-token prediction layer of the checkpoint, so it
  has no MTP speculative decoding.
- It supports tensor parallelism with expert parallelism: no pipeline
  parallelism and no LoRA.
- It rejects quantized checkpoints, a non-sigmoid router, unnormalized top-k
  weights, tied embeddings, bias terms and more than one shared expert (see
  Example Checkpoints).
- With segmented prefill off, it needs `--max-num-batched-tokens` of at least
  `--max-model-len`, so that each prompt prefills in one step.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. It listens on port 8000, the default. The first start
loads about 598 GB of weights and compiles the Neuron graphs, which takes much
longer than the vLLM default of 600 s for the engine start, so the tested
setup raises the time limits. It also sets the LNC degree in the environment,
with the same value as `logical_nc_config`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=14400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve tencent/Hy3-preview-Base \
    --host 127.0.0.1 \
    --revision 54a62bb00a50195423bffb6b55e91aa28b6a8ce2 \
    --dtype bfloat16 \
    --tensor-parallel-size 64 \
    --enable-expert-parallel \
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
        "model": "tencent/Hy3-preview-Base",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `"logical_nc_config": 2` runs the server at LNC 2. The BF16 weights are
  about 598 GB, about 9.3 GB for each of the 64 ranks. At LNC 2 each rank has
  24 GiB of HBM. At the 0.32.0.1.3.0 default, LNC 1, each logical NeuronCore
  has 12 GiB, which leaves little room beside the weights, and TP 128 does not
  divide the 64 Q heads. LNC 1 is untested.
- `--tensor-parallel-size 64` at LNC 2 uses all 64 logical NeuronCores of a
  `trn2.48xlarge` (128 physical NeuronCores). Hy3-preview-Base has 64 Q heads
  and 8 KV heads, so each rank has 1 Q head and 1 KV head, and each KV head is
  on 8 ranks.
- `--enable-expert-parallel` shards the 192 routed experts over the TP group
  (EP 64, the default `ep_degree` under EP): each rank holds 3 experts with
  the full expert intermediate size of 1,536. The shared expert and the dense
  layer 0 MLP use tensor parallelism.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. The logits are validated for two short prompts only
  (see Testing). Accuracy at longer prompts, up to the 2,048-token model
  length, is untested, and so is any model length above 2,048 (the
  checkpoint's `max_position_embeddings` is 262,144).
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[4]` limit the
  compile to one prefill graph and one decode graph. A shorter prompt pads to
  the 2,048-token prefill graph.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`
  are the tested settings. `all_greedy` makes every request greedy, whatever
  its `temperature`. Sampled decoding (without `all_greedy`) is untested.
- `--no-enable-prefix-caching`: prefix caching is untested.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="tencent/Hy3-preview-Base",
    revision="54a62bb00a50195423bffb6b55e91aa28b6a8ce2",
    dtype="bfloat16",
    tensor_parallel_size=64,
    enable_expert_parallel=True,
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
| Trn2 | Working (TP 64, EP 64, LNC 2) | Not tested |

Everything outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/tencent/Hy3-preview-Base>, revision
  `54a62bb00a50195423bffb6b55e91aa28b6a8ce2`. The integration test pins this
  revision (set `HY_V3_CHECKPOINT_PATH` to a local snapshot of it to skip the
  download). The Hugging Face model page lists the license as `other`, a
  license of the checkpoint owner; read its terms before use.

Other checkpoints with the `HYV3ForCausalLM` architecture were not run. The
factory rejects a checkpoint that is not BF16, a quantized checkpoint, and a
config with `moe_router_use_sigmoid=False`, `route_norm=False`, a
`hidden_act` other than `silu`, `tie_word_embeddings=True`,
`attention_bias=True`, `mlp_bias=True`, `num_shared_experts` other than 1, or
a RoPE type other than `default`. It also rejects a tensor-parallel degree
that does not divide the 64 Q heads, or that neither divides the 8 KV heads
nor is a multiple of them. The model rejects a degree that does not divide the
MLP intermediate sizes, and an expert-parallel degree that does not divide the
192 experts.

## Testing

Collect one contrib model for each pytest run: every contrib folder has a
`test/integration/test_model.py`, so a run over several folders needs
`--import-mode=importlib`.

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 64 with EP 64 at LNC 2). The HuggingFace reference runs on the host CPU in
FP32 and in BF16, one after the other: the FP32 model needs about 1.2 TB of
host memory. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits
between runs. The test sets `logical_nc_config` to 2 itself; the tested run
also set `NEURON_LOGICAL_NC_CONFIG=2` and the time limits of the serve
command.

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=14400 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
    pytest contrib/models/hy_v3/test/integration/test_model.py \
    -v -s --timeout=36000
```

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, so the test fails early with an explanation when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1 and batch 4, 2,048-token model length).
Each case validates 16 decoded tokens for two short prompts with the template
tolerance map (K5 0.03, K50 0.05, K1000 0.08, All 0.09, atol 1e-5). The test
asserts `result.passed`: every prompt passes its two-way check against the
tolerance map, or the aggregate sigma ratio is at most 1.0, or the aggregate
Bhattacharyya check passes. HY-V3 has full causal attention with RoPE and no
sliding window, ALiBi or chunked attention, so the test has no long-prompt
case. Logit accuracy at longer prompts is untested.

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no HY-V3 weights:

- `test_hy_v3_cpu.py`: the entry point and the registration contract, the
  config mapping, the factory rejections, the full 80-layer model at TP 64 with
  EP 64 on the meta device (shapes, KV spec, and weight mappings against the
  checkpoint layout, which a second test checks against a checkpoint that
  transformers saves), the expert weight loaders, the prefill KV write with
  padding slots (-1), and the router against the HF HY-V3 router.
- `test_hy_v3_modules.py`: the MoE block (TP 2, TP 2 with EP 2, and two
  data-parallel replicas with EP 4 or EP 2), the dense MLP (TP 1, 2 and 4) and
  the prefill attention (TP 1, 2 and 4) in the plugin's multi-process
  executor, each against an independent reference of the HF formulas.
- `test_tiny_hy_v3_e2e.py`: a random-weight tiny HY-V3 checkpoint served
  through vLLM in CPU mode at TP 2 with EP 2 and LNC 2 (model build,
  `load_weights`, prefill, decode, sampling), with the logits checked against
  HF in FP32 and BF16, and a check that the factory stops an engine whose
  token budget would split a prompt without segmented prefill.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hy_v3/test/unit/ -v --timeout=1800
```

On CPU with vLLM Neuron 0.32.0.1.3.0, the unit tests give 64 passed, 0
failed, 0 skipped.

### Optional: module tests

This folder has no `test/module/` tests. The unit tests check the components
on CPU, and the integration test checks the assembled model on device.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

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

The architecture class is `HYV3ForCausalLM` (`src/factory.py` validates the
config and selects `src/model.py`). Layer 0 has a dense MLP, and layers 1 to
79 have a MoE block: a sigmoid router in FP32 with an expert bias that affects
only the expert selection, 192 routed experts (top 8, renormalized weights
scaled by 2.826) and one shared expert. The routed experts use expert
parallelism over the TP group. The checkpoint's multi-token prediction layer
(layer 80) is not loaded.

### Exceptions

- **Other parallel layouts:** TP degrees other than 64, other EP degrees,
  LNC 1, data parallelism and more than one node are untested on device.
  The data-parallel expert path is in the code and runs only in the CPU unit
  tests.
- **Trn3 and other plugin versions:** untested. The code in this folder is for
  vLLM Neuron 0.32.0.1.3.0.
- **Quantization and the FP8 KV cache:** weight quantization is not supported.
  The FP8 KV cache path is in the code and is untested.
- **Prefix caching, chunked and segmented prefill:** untested. Every run sets
  `--max-num-batched-tokens` equal to `--max-model-len`, so each prompt
  prefills in one step. The factory rejects a smaller token budget when
  segmented prefill is off.
- **Context:** the runs use a 2,048-token model length. The logits are
  validated for two short prompts only. Logit accuracy at longer prompts, up
  to 2,048 tokens, is untested, and so is any model length above 2,048, up to
  the 262,144 tokens of `max_position_embeddings`.
- **Multi-token prediction:** the checkpoint's MTP layer is not built, so MTP
  speculative decoding is not supported.
- **LoRA, speculative decoding, sampled (non-greedy) on-device sampling:**
  untested.
- **No dataset evaluation and no performance figures.**
