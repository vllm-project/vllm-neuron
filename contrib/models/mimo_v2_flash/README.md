# MiMo-V2-Flash (XiaomiMiMo/MiMo-V2-Flash)

Serve the MiMo-V2-Flash text model (`XiaomiMiMo/MiMo-V2-Flash`, architecture
`MiMoV2FlashForCausalLM`) with vLLM on AWS Trainium through the `vllm-neuron`
plugin. The implementation is in `src/`, and `src/README.md` describes the
architecture, the head layout, the parallel layout and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/mimo_v2_flash
```

The install makes `src/` importable as the `mimo_v2_flash_neuron` package and
adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`MiMoV2FlashForCausalLM` in every vLLM process (the API server, the engine
core and each tensor-parallel worker). `vllm serve` and `LLM(...)` then find
the architecture with no other setup.
`pip uninstall vllm-neuron-contrib-mimo-v2-flash` removes the registration.

vLLM 0.32.0 ships its own `MiMoV2FlashForCausalLM`. The install replaces that
entry of vLLM's model registry with the Neuron class in this folder, which
differs from vLLM's class in these ways:

- It converts the FP8 checkpoint weights to BF16 at load time and computes in
  BF16 (`--dtype bfloat16`). It does not set up vLLM FP8 quantization, so the
  serve command clears `quantization_config` with `--hf-overrides`.
- It implements tensor parallelism on one node, with the experts split over
  the same ranks. There is no LoRA, no speculative decoding and no decode
  context parallelism, and the multi-token prediction modules of the
  checkpoint are not used.
- It rejects an FP8 KV cache and a config that it cannot run (see Example
  Checkpoints).
- With segmented prefill off, it needs `--max-num-batched-tokens` of at least
  `--max-model-len`, so that each prompt prefills in one step.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. It listens on port 8000, the default. The first start
loads about 313 GB of FP8 weights and compiles the Neuron graphs, which takes
longer than the vLLM default of 600 s for the engine start, so the tested
setup raises the time limits. It also sets the LNC degree in the environment,
with the same value as `logical_nc_config`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=14400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve XiaomiMiMo/MiMo-V2-Flash \
    --host 127.0.0.1 \
    --revision 7bcd25152243a37043045e8196144c8b65e11494 \
    --tensor-parallel-size 64 \
    --dtype bfloat16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --hf-overrides '{"quantization_config": {}}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "XiaomiMiMo/MiMo-V2-Flash",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--revision`: each worker reads the weights from the snapshot of this
  revision in the Hugging Face cache and downloads the checkpoint files that
  are not in the cache yet. A local snapshot directory in place of the Hub id
  is read as given.
- `--tensor-parallel-size 64` at LNC 2 uses all 64 logical NeuronCores of a
  `trn2.48xlarge` (128 physical NeuronCores). MiMo-V2-Flash has 64 Q heads, 4
  KV heads in its 9 full-attention layers and 8 KV heads in its 39
  sliding-window layers. TP 64 gives each rank 1 Q head and 1 KV head (each
  full-layer KV head is on 16 ranks, each sliding-layer KV head on 8 ranks)
  and 4 of the 256 experts of each MoE layer.
- `"logical_nc_config": 2` runs the server at LNC 2, so that each rank has
  24 GiB of HBM. The BF16 weights (without the multi-token prediction modules)
  take about 618 GB, about 9.9 GB per rank. LNC 1, the default of vLLM Neuron
  0.32.0.1.3.0, is untested.
- `--hf-overrides '{"quantization_config": {}}'`: the checkpoint config
  declares the `fp8` quantization method with 128 x 128 block scales. The
  model converts the weights to BF16 at load time and does not use vLLM FP8
  quantization. vLLM Neuron 0.32.0.1.3.0 does not list `fp8` among its
  quantization methods, and the factory also rejects a config that still
  declares a quantization method.
- `--dtype bfloat16`: the model computes in BF16. The router logits and the
  router correction bias use FP32, as in the transformers model.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. The logits are validated for two short prompts and one
  prompt of 300 to 400 tokens that crosses the 128-token sliding window (see
  Testing). Logit accuracy at longer prompts, up to the 2,048-token model
  length, is untested, and so is any model length above 2,048 (the checkpoint
  config allows 262,144).
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[1, 4]` limit
  the compile to one prefill graph and two decode graphs. A shorter prompt pads
  to the 2,048-token prefill graph.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`
  are the tested settings. `all_greedy` makes every request greedy, whatever
  its `temperature`. Sampled decoding (without `all_greedy`) is untested.
- `--no-enable-prefix-caching`: prefix caching is untested.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="XiaomiMiMo/MiMo-V2-Flash",
    revision="7bcd25152243a37043045e8196144c8b65e11494",
    tensor_parallel_size=64,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    hf_overrides={"quantization_config": {}},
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
| Trn2 | Device results pending (TP 64, LNC 2) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash>, revision
  `7bcd25152243a37043045e8196144c8b65e11494`. The tests pin this revision (set
  `MIMO_V2_FLASH_CHECKPOINT_DIR` to a local snapshot of it to skip the
  download). The checkpoint stores FP8 e4m3 weights with 128 x 128 block
  scales, about 313 GB. The Hub lists its license as MIT.

Other checkpoints with the `MiMoV2FlashForCausalLM` architecture were not run.
The factory rejects a `quantization_config` that the serve override does not
clear, a `quantization` other than `"bf16"` in `neuron_config`, and a config
with tied embeddings, a `hidden_act` other than `silu`, attention bias, a
router other than sigmoid, group-limited routing (`n_group` or `topk_group`
above 1), a shared expert, no sinks in the sliding layers or sinks in the full
layers, a RoPE type other than `default`, a `head_dim` of 128 or less, or a
different rotary dimension in the full and the sliding layers. It also rejects
a model dtype other than BF16, an FP8 KV cache, decode context parallelism,
speculative decoding, a chunked prefill without segmented prefill, and a
tensor-parallel degree other than 8, 16, 32 or 64. The loaders need the FP8
block layout of the published checkpoint (`weight` and `weight_scale_inv` for
each FP8 weight, a continuous or per-chunk grid of 128-row blocks).

## Testing

Run each command from the repository root. Every contrib folder has a
`test/integration/test_model.py`, so collect one model folder for each pytest
run (or pass `--import-mode=importlib`).

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 64 at LNC 2). The HuggingFace reference (the transformers
`MiMoV2FlashForCausalLM` with eager attention, which applies the sinks) runs
on the host CPU: it loads the checkpoint one time in FP32, which needs about
1.24 TB of host memory, and casts that copy to BF16 for the second pass. The
transformers FP8 loader needs `accelerate`, which the vLLM Neuron image does
not install, and it derives the block height from the shape of the scale
grid, which gives 96-row blocks for the full-layer `k_proj` (its grid has
128 + 64 rows for each head). So the test loads the checkpoint without its
`quantization_config` and applies each `weight_scale_inv` over the grid of its
weight (`load_hf_fp8_reference` in `test/mimo_v2_flash_test_utils.py`). Set
`VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits between runs, and
`MIMO_V2_FLASH_CHECKPOINT_DIR` to a local snapshot of the pinned revision. The
test sets `logical_nc_config` to 2 and passes the `--hf-overrides` value of
the serve command itself; the tested run also sets
`NEURON_LOGICAL_NC_CONFIG=2` and the time limits of the serve command.

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=14400 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
    pytest contrib/models/mimo_v2_flash/test/integration/test_model.py \
    -v -s --timeout=28800
```

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, so the test skips with an explanation when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1 and batch 4, 2,048-token model length).
Each case validates 16 decoded tokens for three prompts: the two short prompts
`"The color of the sky is"` and
`"A short summary of the history of the printing press:"`, and one prose
prompt of 300 to 400 tokens (`LONG_PROMPT`; the test checks its token count).
39 of the 48 layers use a 128-token sliding window, which the short prompts do
not reach; the long prompt crosses it in the prefill and in every decode step.
The test uses the template tolerance map (K5 0.03, K50 0.05, K1000 0.08,
All 0.09, atol 1e-5) and asserts `result.passed`: every prompt passes its
two-way check against the tolerance map, or the aggregate sigma ratio is at
most 1.0, or the aggregate Bhattacharyya check passes. It also asserts the
per-prompt checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for all three
prompts: for each prompt, the largest L-inf and L2 error of the Neuron logits
against FP32 is at most 1.5x the largest error of the CPU BF16 reference for
the same prompt. Logit accuracy at prompts above 400 tokens is untested.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware and no MiMo-V2-Flash weights. The tests
write a seeded 3-layer FP8 checkpoint in the layout of the published one (a
full-attention dense layer and two sliding-window MoE layers, head_dim 192
with 64 rotary channels, the per-chunk scale grid of the full-layer `k_proj`,
and an 8-token window). There are 55 tests; on vLLM Neuron
0.32.0.1.3.0 the run gives 55 passed, 0 failed, 0 skipped:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/mimo_v2_flash/test/unit/ -v
```

- `test_loading.py` (38 tests): the plugin entry point and the
  registration contract, the replacement of vLLM's own registry entry, the
  pins of the integration test and both READMEs, the config mapping of the
  published `config.json` (remote-code keys and the transformers config), the
  TP 64 head, KV head and expert layout, the factory and engine rejections,
  the FP8 block dequant against the transformers `Fp8Dequantize` (bit for
  bit), the per-chunk scale grid, the FP8 reference loader of the integration
  test in FP32 and BF16 (bit for bit), the per-rank QKV slots, O, sink,
  MLP, expert, embedding and LM head shards at TP 1 and TP 4, and the load
  from a local directory and from a Hub id at the engine's `--revision`
  (with the Hub download replaced by the tiny checkpoint).
- `test_components.py` (14 tests): the head slot layout and the
  slot RoPE against the transformers partial RoPE, the RMSNorm (bit for bit),
  the router, the attention of a full and a sliding layer (prefill and decode
  through the paged cache, and a prefill in two segments), the decode row
  groups, the KV write of a padding slot (-1), the decode table padding, and
  the MoE block in prefill and decode, each compared with the transformers
  modules.
- `test_tiny_e2e.py` (3 tests): the tiny FP8 checkpoint through the
  model at TP 1 in FP32 against the transformers model; TP 4 on four threads
  against TP 1; and the same checkpoint through vLLM's `LLM(...)` at TP 4
  with the `quantization_config` override (model build, `load_weights`,
  prefill, decode, greedy on-device sampling, raw logits), checked against
  the transformers model in FP32 and BF16.

CPU mode runs the PyTorch fallbacks of the NF ops, so the unit tests check the
model code, the checkpoint layout and the TP collectives, not the NKI kernels.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name
`contrib_mimo_v2_flash_src`, so the folder keeps working when it is copied
into an application. `test/conftest.py` puts `test/` on `sys.path` (for
`_local_src` and `mimo_v2_flash_test_utils`), registers the `integration`
marker, and shuts down the plugin's worker pool at the end of the session.

### Optional: module tests

This folder has no `test/module/` tests. `test_components.py` checks the
attention and MoE blocks against the transformers modules on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC on one
`trn2.48xlarge` at LNC 2 and TP 64.

#### Results

| Test | Configuration | Result |
|---|---|---|
| `test/unit/` | Host CPU, `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native` | 55 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 64, LNC 2, batch 1, model length 2,048 | Device results pending |
| `test_model_accuracy[4-2048]` | TP 64, LNC 2, batch 4, model length 2,048 | Device results pending |

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending. The smoke serves the model with the command in
Usage and sends the three prompts `The capital of France is`,
`1, 2, 3, 4, 5,` and `def fibonacci(n):` to `/v1/completions` with
`temperature` 0 and `max_tokens` 32, then one prompt of about 1,470 tokens
with `max_tokens` 512. The smoke checks that the server answers; it does not
validate logits.

### Model configuration

The architecture class is `MiMoV2FlashForCausalLM` (`src/factory.py` validates
the configs and builds `src/model.py`). Attention runs with tensor
parallelism, one Q head and one KV head per rank at TP 64, with each head in
a 256-channel slot in which one rotate-half RoPE computes the 64-channel
partial RoPE of the checkpoint (`src/README.md`, "Head slot layout"). The
experts run with expert parallelism over the same 64 ranks (4 experts each),
and the router runs on every rank in FP32. The FP8 weights become BF16 at
load time, with the block scales applied in FP32. The model computes in BF16.

### Exceptions

- **Other parallel layouts:** TP 8, 16 and 32, LNC 1 and more than one node
  are untested. TP 4 runs in the CPU unit tests only, for a tiny checkpoint.
- **Trn3 and other plugin versions:** untested.
- **Quantization:** the model does not run FP8 matrix operations; it converts
  the FP8 weights to BF16. The FP8 KV cache is not supported; the factory
  rejects it.
- **Prefix caching, chunked and segmented prefill:** untested on a device.
  Every run sets `--max-num-batched-tokens` equal to `--max-model-len`, so each
  prompt prefills in one step. The segmented prefill path runs in the CPU unit
  tests only. The factory rejects a smaller token budget when segmented
  prefill is off.
- **Context:** the runs use a 2,048-token model length. The logits are
  validated for two short prompts and one prompt of 300 to 400 tokens. Logit
  accuracy at longer prompts, up to 2,048 tokens, is untested, and model
  lengths above 2,048 (up to the 262,144 of the checkpoint config) are
  untested.
- **Speculative decoding and the multi-token prediction modules:** not
  supported; the factory rejects speculative decoding.
- **LoRA, sampled (non-greedy) on-device sampling:** untested.
- **No dataset evaluation and no performance figures.**
