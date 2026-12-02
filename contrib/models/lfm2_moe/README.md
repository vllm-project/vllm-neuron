# LFM2-MoE (Text)

Serve an LFM2-MoE text model (`LiquidAI/LFM2-8B-A1B`) with vLLM on AWS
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
pip install -e contrib/models/lfm2_moe
```

The install makes `src/` importable as the `lfm2_moe_neuron` package and adds a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`Lfm2MoeForCausalLM` in every vLLM process. `vllm serve` and `LLM(...)` then
find the architecture with no other setup.

vLLM ships its own `Lfm2MoeForCausalLM` (for GPUs). The install replaces that
entry of vLLM's model registry with the Neuron class in this folder. The Neuron
class differs from vLLM's class in these ways:

- vLLM's class declares the `IsHybrid` interface and keeps the ShortConv state
  in a separate state cache. The Neuron class does not declare it: vLLM treats
  the model as an attention model, and each ShortConv layer keeps the `B * x`
  values of its tokens in normal KV-cache blocks (see `src/README.md`).
- It runs BF16 checkpoints with default RoPE only, and rejects quantized
  checkpoints and `conv_bias=True` (see Example Checkpoints).
- It supports tensor parallelism with expert parallelism: no pipeline
  parallelism, no LoRA and no speculative decoding (the ShortConv decode takes
  one token for each sequence).
- With segmented prefill off, it needs `--max-num-batched-tokens` of at least
  `--max-model-len`, so that each prompt prefills in one step.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. It listens on port 8000, the default. The first start
compiles the Neuron graphs, which can take longer than the vLLM default of
600 s for the engine start, so the tested setup raises both time limits. It
also sets the LNC degree in the environment, with the same value as
`logical_nc_config`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
vllm serve LiquidAI/LFM2-8B-A1B \
    --host 127.0.0.1 \
    --revision 7ed1404fdf502a5446c1b67d4fe1533158d6f2ad \
    --tensor-parallel-size 16 \
    --enable-expert-parallel \
    --dtype bfloat16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "LiquidAI/LFM2-8B-A1B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--tensor-parallel-size 16` with `--enable-expert-parallel` at LNC 2 uses 16
  of the 64 logical NeuronCores of a `trn2.48xlarge` (32 physical NeuronCores,
  24 GiB of HBM per rank). LFM2-8B-A1B has 32 Q heads and 8 KV heads of 64, so
  each rank has 2 Q heads and 1 KV head (each KV head is on 2 ranks), and 2 of
  the 32 routed experts (EP 16). The weights take about 1.1 GB per rank. At
  TP 16 the ShortConv channel shard is 128, so the conv state of a token (one
  head of 64 in the K half and one in the V half) has the page size of an
  attention layer.
- `"logical_nc_config": 2` runs the server at LNC 2. The BF16 `moe_cte`
  shard_on_block kernel of the MoE prefill needs 2 physical NeuronCores. At the
  0.32.0.1.3.0 default, LNC 1, it takes its PyTorch fallback and the log shows
  an `[lnc1-fallback]` warning. LNC 1 is untested.
- `--enable-expert-parallel` keeps the full expert intermediate size (1,792)
  on each rank. Without it, every rank holds all 32 experts with an
  intermediate shard of 112. That layout is untested.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. The logits are validated for the two short prompts
  only (see Testing). Accuracy at longer prompts, up to the 2,048-token model
  length, is untested. The checkpoint's `max_position_embeddings` is 128,000;
  model lengths above 2,048 are untested.
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[1, 4]` limit
  the compile to one prefill graph and two decode graphs. A shorter prompt
  pads to the 2,048-token prefill graph.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`
  are the tested settings. `all_greedy` makes every request greedy, whatever
  its `temperature`. Sampled decoding (without `all_greedy`) is untested.
- `--no-enable-prefix-caching`: prefix caching is untested.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="LiquidAI/LFM2-8B-A1B",
    revision="7ed1404fdf502a5446c1b67d4fe1533158d6f2ad",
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

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 16, EP 16, LNC 2) | Not tested |

The code in this folder has run on 0.32.0.1.3.0 only. Everything outside the
tested cell is untested, not known-broken. The Trn2 cell is the target of the
device run; its results are pending (see Validation report).

## Example Checkpoints

- <https://huggingface.co/LiquidAI/LFM2-8B-A1B>, revision
  `7ed1404fdf502a5446c1b67d4fe1533158d6f2ad`. The integration test pins this
  revision (set `LFM2_MOE_CHECKPOINT_DIR` to a local snapshot of it to skip the
  download).
- License: the checkpoint is released under the LFM Open License v1.0
  (`license_name: lfm1.0` on the model card), not under Apache 2.0. Read the
  `LICENSE` file of the checkpoint before you use it.

Other checkpoints with the `Lfm2MoeForCausalLM` architecture were not run. The
factory rejects a checkpoint that is not BF16, a quantized checkpoint (a
`quantization_config`, or `quantization` other than `None` or `"bf16"`), a
RoPE type other than `default`, a layer type other than `conv` and
`full_attention`, and `conv_bias=True`. The model rejects a tensor-parallel
degree that does not give one KV head per rank (a degree that is not a
multiple of the 8 KV heads), or that does not divide the Q heads, the hidden
size or the vocabulary. With `--enable-expert-parallel`, the expert count (32)
must divide by the EP degree.

## Testing

Collect one contrib model for each pytest run: every contrib folder has a
`test/integration/test_model.py`, so a run over several folders needs
`--import-mode=importlib`.

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 16 with EP 16 at LNC 2). The HuggingFace reference runs on the host CPU in
FP32 and in BF16. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference
logits between runs. The test sets `logical_nc_config` to 2 itself; the target
run also sets `NEURON_LOGICAL_NC_CONFIG=2` and the two time limits of the serve
command.

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    pytest contrib/models/lfm2_moe/test/integration/test_model.py \
    -v -s --timeout=14400
```

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, so the test fails early with an explanation when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1 and batch 4, 2,048-token model length).
Each case validates 16 decoded tokens for the two short prompts
`"The color of the sky is"` and
`"A short summary of the history of the printing press:"`, with the template
tolerance map (K5 0.03, K50 0.05, K1000 0.08, All 0.09, atol 1e-5). The test
asserts `result.passed`: every prompt passes its two-way check against the
tolerance map, or the aggregate sigma ratio is at most 1.0, or the aggregate
Bhattacharyya check passes. LFM2-MoE has full causal attention with RoPE and a
3-tap causal convolution, and no sliding window, ALiBi or chunked attention,
so the test has no long-prompt case. Logit accuracy at longer prompts is
untested.

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no LFM2-MoE weights. On the host CPU
the suite gives 65 passed, 0 failed:

- `test_lfm2_moe_cpu.py` (37 tests): the entry point and the registration
  contract, the config mapping, the factory rejections and the prefill
  chunking check, the full model at TP 16 with EP 16 on the meta device for
  each of the 16 ranks (shapes, KV spec, and weight mappings against the 2,302
  tensors of the published checkpoint, with each expert tensor on one EP
  rank), the ShortConv, attention, dense MLP and expert weight loaders against
  the HF math, a model build that leaves the nkilib attention and QKV modules
  unchanged, one attention decode step (batch 1 and 4) against float64 math
  with the cache writes, and the decode block-table padding.
- `test_short_conv_cpu.py` (14 tests): the ShortConv entry points against a
  float64 reference, the conv-state write and read through the paged cache
  with padding slots (-1), a chunked prefill and decode that resume the conv
  state, and the mixer against the HF `Lfm2MoeShortConv`.
- `test_router_cpu.py` (3 tests): the sigmoid router with the routing-only
  expert bias, the expert combine over the EP ranks, and the MoE math against
  the HF `Lfm2MoeSparseMoeBlock`.
- `test_kernels_simulator.py` (8 tests): in the NKI CPU simulator at LNC 2,
  the ShortConv prefill and decode kernels against their torch reference; the
  attention decode step (batch 1 and 4) on the `NF.qkv_proj` kernel and the
  `NF.attention_decode` megakernel against its torch path and float64 math;
  and the megakernel's own QK-norm, which rejects a head size of 64.
- `test_tiny_lfm2_moe_e2e.py` (3 tests): a random-weight tiny LFM2-MoE
  checkpoint served through vLLM in CPU mode at TP 2 with EP 2 and LNC 2
  (model build, `load_weights`, prefill, decode, sampling), with the logits
  checked against HF in FP32 and BF16; a 600-token prompt that prefills in two
  segmented-prefill steps with the same check; and the factory rejection of a
  prompt split without segmented prefill.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/lfm2_moe/test/unit/ -v --timeout=1800
```

### Optional: module tests

This folder has no module tests. The unit tests check the components on CPU
and the kernels in the NKI simulator, and the integration test checks the
assembled model on device.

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

The architecture class is `Lfm2MoeForCausalLM` (`src/factory.py` validates the
config and selects `src/model.py`). The 18 ShortConv layers and the 6 attention
layers shard their channels and heads over TP 16. The routed experts use
expert parallelism: each rank holds 2 of the 32 experts with the full
intermediate size. The router weight is BF16, and the routing-only expert bias
stays FP32, as in the checkpoint.

### Exceptions

- **Other parallel layouts:** TP degrees other than 16, TP without expert
  parallelism, LNC 1 and more than one node are untested.
- **Trn3 and other plugin versions:** untested. The code in this folder is for
  vLLM Neuron 0.32.0.1.3.0.
- **Quantization and the FP8 KV cache:** weight quantization is not supported.
  An FP8 KV cache is untested.
- **Prefix caching:** untested.
- **Chunked and segmented prefill:** untested on device. Every device run sets
  `--max-num-batched-tokens` equal to `--max-model-len`, so each prompt
  prefills in one step. Segmented prefill runs only in the tiny CPU unit test.
  With segmented prefill off, the factory rejects a smaller token budget.
- **Context:** the runs use a 2,048-token model length. The logits are
  validated for two short prompts only. Logit accuracy at longer prompts, up
  to 2,048 tokens, is untested, and so is any model length above 2,048 (the
  checkpoint allows 128,000).
- **LoRA, speculative decoding, sampled (non-greedy) on-device sampling:**
  untested. The ShortConv decode rejects more than one token for each
  sequence, so speculative decoding does not run.
- **No dataset evaluation and no performance figures.**
