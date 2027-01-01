# MiMo-V2-Flash (Text)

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
`MiMoV2FlashForCausalLM` in every vLLM process. `vllm serve` and `LLM(...)`
then find the architecture with no other setup.

vLLM 0.32.0 ships its own `MiMoV2FlashForCausalLM`. While this package is
installed, the entry point replaces that registry entry with the Neuron class;
`pip uninstall vllm-neuron-contrib-mimo-v2-flash` removes the registration.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host; it listens on port 8000. The first start loads about 313 GB
of FP8 weights and compiles the Neuron graphs, which takes longer than the
600 s vLLM default for the engine start, so the tested setup raises the time
limits. It also sets the LNC degree in the environment to the value of
`logical_nc_config`:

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
  revision in the Hugging Face cache and downloads the files that are not
  cached yet. A local snapshot directory in place of the Hub id is read as
  given.
- `--tensor-parallel-size 64` with `"logical_nc_config": 2` uses all 64
  logical NeuronCores of a `trn2.48xlarge` (128 physical NeuronCores) and gives
  each rank 24 GiB of HBM. MiMo-V2-Flash has 64 Q heads, 4 KV heads in its 9
  full-attention layers and 8 KV heads in its 39 sliding-window layers, so
  each rank holds 1 Q head, 1 KV head (each full-layer KV head is on 16 ranks,
  each sliding-layer KV head on 8 ranks) and 4 of the 256 experts of each MoE
  layer. The BF16 weights (without the multi-token prediction modules) take
  about 618 GB, about 9.9 GB per rank. LNC 1, the default of vLLM Neuron
  0.32.0.1.3.0, is untested.
- `--hf-overrides '{"quantization_config": {}}'` is required. The checkpoint
  config declares the `fp8` method with 128 x 128 block scales, which vLLM
  Neuron 0.32.0.1.3.0 does not list among its quantization methods. The model
  converts the weights to BF16 at load time itself, and the factory rejects a
  config that still declares a quantization method.
- `--dtype bfloat16`: the model computes in BF16. The router logits and the
  router correction bias use FP32, as in the transformers model.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. Without segmented prefill, the factory requires
  `--max-num-batched-tokens` of at least `--max-model-len`.
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[1, 4]` limit
  the compile to one prefill graph and two decode graphs. A shorter prompt pads
  to the 2,048-token prefill graph.
- `on_device_sampling_config` with `all_greedy`, `--no-async-scheduling` and
  `--no-enable-prefix-caching` are the tested settings. `all_greedy` makes
  every request greedy, whatever its `temperature`.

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

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only.

## Example Checkpoints

- <https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash>, revision
  `7bcd25152243a37043045e8196144c8b65e11494`. The tests pin this revision (set
  `MIMO_V2_FLASH_CHECKPOINT_DIR` to a local snapshot of it to skip the
  download). The checkpoint stores FP8 e4m3 weights with 128 x 128 block
  scales, about 313 GB. The Hub lists its license as MIT.

No other `MiMoV2FlashForCausalLM` checkpoint was run. The factory rejects a
`quantization_config` that the serve override does not clear, a
`quantization` other than `"bf16"` in `neuron_config`, and a config with tied
embeddings, a `hidden_act` other than `silu`, attention bias, a router other
than sigmoid, group-limited routing (`n_group` or `topk_group` above 1), a
shared expert, no sinks in the sliding layers or sinks in the full layers, a
RoPE type other than `default`, a `head_dim` of 128 or less, or a different
rotary dimension in the full and the sliding layers. It also rejects a model
dtype other than BF16, an FP8 KV cache, decode context parallelism,
speculative decoding, a chunked prefill without segmented prefill, and a
tensor-parallel degree other than 8, 16, 32 or 64. The loaders need the FP8
block layout of the published checkpoint (`weight` and `weight_scale_inv` for
each FP8 weight, a continuous or per-chunk grid of 128-row blocks).

## Testing

Run each command from the repository root, with one model folder for each
pytest run (every contrib folder has a `test/integration/test_model.py`), or
pass `--import-mode=importlib`.

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 64 at LNC 2) and the environment of the serve command:

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=14400 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
    pytest contrib/models/mimo_v2_flash/test/integration/test_model.py \
    -v -s --timeout=28800
```

The test sets `logical_nc_config` to 2 and the `quantization_config` override
itself. It does not need the `pip install`: it registers the factory from the
test process before it builds the engine, and vLLM's engine-core and worker
processes inherit that registration through the default `fork` start method.
The test skips with an explanation when `VLLM_WORKER_MULTIPROC_METHOD` is set
to another method.

The HuggingFace reference is the transformers `MiMoV2FlashForCausalLM` with
eager attention (which applies the sinks) on the host CPU. It loads the
checkpoint one time in FP32, which needs about 1.24 TB of host memory, and
casts that copy to BF16 for the second pass. `load_hf_fp8_reference` in
`test/mimo_v2_flash_test_utils.py` applies each `weight_scale_inv` over the
grid of its weight in place of the transformers FP8 loader, which needs
`accelerate` (not in the vLLM Neuron image) and derives 96-row blocks for the
full-layer `k_proj` (whose grid has 128 + 64 rows for each head). Set
`VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits between runs, and
`MIMO_V2_FLASH_CHECKPOINT_DIR` to a local snapshot of the pinned revision.

The two cases, `test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]`
(batch 1 and batch 4, 2,048-token model length), validate 16 decoded tokens
for three prompts: `"The color of the sky is"`,
`"A short summary of the history of the printing press:"` and a prose prompt
of 300 to 400 tokens (`LONG_PROMPT`; the test checks its token count). 39 of
the 48 layers use a 128-token sliding window, which only the long prompt
crosses. The test uses the template tolerance map (K5 0.03, K50 0.05, K1000
0.08, All 0.09, atol 1e-5) and asserts `result.passed`. Because
`result.passed` also accepts a case on its aggregate sigma ratio or
Bhattacharyya score, the test also asserts `pp_max_linf_1.5x` and
`pp_max_l2_1.5x` for all three prompts: the largest L-inf and L2 error of the
Neuron logits against FP32 is at most 1.5x that of the CPU BF16 reference for
the same prompt.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware and no MiMo-V2-Flash weights. The tests
write a seeded 3-layer FP8 checkpoint in the layout of the published one (a
full-attention dense layer and two sliding-window MoE layers, head_dim 192
with 64 rotary channels, the per-chunk scale grid of the full-layer `k_proj`,
and an 8-token window). All 55 tests pass on vLLM Neuron 0.32.0.1.3.0:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/mimo_v2_flash/test/unit/ -v
```

- `test_loading.py` (38 tests): the plugin entry point, the registration and
  the replacement of vLLM's own entry, the revision pins, the config mapping
  of the published `config.json`, the TP 64 head, KV head and expert layout,
  the factory and engine rejections, the FP8 block dequant and the FP8
  reference loader against transformers (bit for bit), the per-rank shards at
  TP 1 and TP 4, and the load from a local directory and from a Hub id at the
  engine's `--revision`.
- `test_components.py` (14 tests): the head slot layout and the slot RoPE, the
  RMSNorm, the router, the attention of a full and a sliding layer (prefill,
  decode through the paged cache, and a prefill in two segments), the decode
  row groups and table padding, the KV write of a padding slot, and the MoE
  block in prefill and decode, each against the transformers modules.
- `test_tiny_e2e.py` (3 tests): the model at TP 1 in FP32 against the
  transformers model, TP 4 on four threads against TP 1, and vLLM's
  `LLM(...)` at TP 4 with the `quantization_config` override, checked against
  the transformers model in FP32 and BF16.

CPU mode runs the PyTorch fallbacks of the NF ops, so the unit tests check the
model code, the checkpoint layout and the TP collectives, not the NKI kernels.
This folder has no `test/module/` tests.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name
`contrib_mimo_v2_flash_src`, so the folder keeps working when it is copied
into an application. `test/conftest.py` puts `test/` on `sys.path` (for
`_local_src` and `mimo_v2_flash_test_utils`), registers the `integration`
marker, and shuts down the plugin's worker pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

The device run uses the vLLM Neuron 0.32.0.1.3.0 DLC on one `trn2.48xlarge`
at LNC 2 and TP 64.

#### Results

| Test | Configuration | Result |
|---|---|---|
| `test/unit/` | Host CPU, `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native` | 55 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 64, LNC 2, batch 1, model length 2,048 | Device results pending |
| `test_model_accuracy[4-2048]` | TP 64, LNC 2, batch 4, model length 2,048 | Device results pending |
| `vllm serve` smoke | The command under Usage | Device results pending |

The per-prompt logit tables are pending with the device results. The serve
smoke sends `The capital of France is`, `1, 2, 3, 4, 5,` and
`def fibonacci(n):` to `/v1/completions` with `temperature` 0 and
`max_tokens` 32, then one prompt of about 1,470 tokens with `max_tokens` 512.
It checks that the server answers; it does not validate logits.

### Model configuration

The architecture class is `MiMoV2FlashForCausalLM` (`src/factory.py` validates
the configs and builds `src/model.py`). Attention runs with tensor
parallelism; each head sits in a 256-channel slot in which one rotate-half
RoPE computes the 64-channel partial RoPE of the checkpoint (`src/README.md`,
"Head slot layout"). The experts run with expert parallelism over the same 64
ranks, and the router runs on every rank in FP32. The FP8 weights become BF16
at load time, with the block scales applied in FP32.

### Exceptions

- **Other parallel layouts:** TP 8, 16 and 32, LNC 1 and more than one node
  are untested. TP 4 runs in the CPU unit tests only, for a tiny checkpoint.
- **Trn3 and other plugin versions:** untested.
- **Quantization:** the model does not run FP8 matrix operations; it converts
  the FP8 weights to BF16. The factory rejects an FP8 KV cache.
- **Prefix caching, chunked and segmented prefill:** untested on a device.
  Segmented prefill runs in the CPU unit tests only, and without it the
  factory rejects a token budget below the model length.
- **Context:** the runs use a 2,048-token model length. Logit accuracy at
  prompts above 400 tokens and at model lengths above 2,048 (up to the
  262,144 of the checkpoint config) is untested.
- **Not supported:** speculative decoding, the multi-token prediction modules
  of the checkpoint, LoRA and decode context parallelism.
- **Sampled (non-greedy) on-device sampling:** untested.
- **No dataset evaluation and no performance figures.**
