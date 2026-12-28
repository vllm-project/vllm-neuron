# MiMo-V2 (Text)

Serve the text decoder of MiMo-V2 checkpoints (architecture
`MiMoV2ForCausalLM`, tested with `XiaomiMiMo/MiMo-V2.6-Flash-RL`) with vLLM on
AWS Trainium through the `vllm-neuron` plugin. The implementation is in
`src/`, and `src/README.md` describes the architecture, the checkpoint
formats, the head layout, the parallel layout and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/mimo_v2
```

The install makes `src/` importable as the `mimo_v2_neuron` package and adds
a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`MiMoV2ForCausalLM` in every vLLM process. `vllm serve` and `LLM(...)` then
find the architecture with no other setup.

vLLM 0.32.0 ships its own `MiMoV2ForCausalLM`. While this package is
installed, the entry point replaces that registry entry with the Neuron class;
`pip uninstall vllm-neuron-contrib-mimo-v2` removes the registration. The
differences from vLLM's class:

- Text input only. The checkpoint config has a `vision_config` and an
  `audio_config`; the model does not load the vision tower, the audio encoder
  or the multi-token prediction modules.
- The FP8 and MXFP4 weights are converted to BF16 at load time, and the model
  computes in BF16 with a BF16 KV cache.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host; it listens on port 8000. The first start loads about 178 GB
of FP8 and MXFP4 weights and compiles the Neuron graphs, which takes longer
than the 600 s vLLM default for the engine start, so the tested setup raises
the time limits. It also sets the LNC degree in the environment to the value
of `logical_nc_config`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=14400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve XiaomiMiMo/MiMo-V2.6-Flash-RL \
    --host 127.0.0.1 \
    --revision 9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92 \
    --trust-remote-code \
    --tensor-parallel-size 64 \
    --dtype bfloat16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --hf-overrides '{"quantization_config": {}, "vision_config": null, "audio_config": null}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "XiaomiMiMo/MiMo-V2.6-Flash-RL",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--revision`: each worker reads the weights from the snapshot of this
  revision in the Hugging Face cache and downloads the shards with text
  decoder tensors that are not cached yet. A local snapshot directory in place
  of the Hub id is read as given.
- `--trust-remote-code`: the configuration class of `model_type` `mimo_v2`
  is remote code of the checkpoint (`configuration_mimo_v2.py`); transformers
  5.17 does not ship one. The tokenizer is the transformers `Qwen2Tokenizer`.
- `--tensor-parallel-size 64` with `"logical_nc_config": 2` uses all 64
  logical NeuronCores of a `trn2.48xlarge` (128 physical NeuronCores) and gives
  each rank 24 GiB of HBM. The checkpoint has 64 Q heads, 4 KV heads in its 9
  full-attention layers and 8 KV heads in its 39 sliding-window layers, so
  each rank holds 1 Q head, 1 KV head (each full-layer KV head is on 16 ranks,
  each sliding-layer KV head on 8 ranks) and 4 of the 256 experts of each MoE
  layer. The BF16 weights of the text decoder take about 618 GB, about 9.9 GB
  per rank. LNC 1, the default of vLLM Neuron 0.32.0.1.3.0, is untested.
- `--hf-overrides '{"quantization_config": {}, "vision_config": null,
  "audio_config": null}'` is required. The checkpoint config declares the
  `fp8` method (128 x 128 block scales, MXFP4 experts), which vLLM Neuron
  0.32.0.1.3.0 does not list among its quantization methods; the model
  converts the weights to BF16 at load time itself, and the factory rejects a
  config that still declares a quantization method. With a `vision_config`,
  vLLM 0.32.0 replaces the architecture of a `mimo_v2` config with
  `MiMoV2OmniForCausalLM` (`MimoV2ModelArchConfigConvertor` in
  `vllm/transformers_utils/model_arch_config_convertor.py`), its own
  multimodal class, which this package does not replace; clearing
  `vision_config` and `audio_config` keeps `MiMoV2ForCausalLM`.
- `--dtype bfloat16`: the model computes in BF16. The router logits and the
  router correction bias use FP32.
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
    model="XiaomiMiMo/MiMo-V2.6-Flash-RL",
    revision="9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92",
    trust_remote_code=True,
    tensor_parallel_size=64,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    hf_overrides={
        "quantization_config": {},
        "vision_config": None,
        "audio_config": None,
    },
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

- <https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL>, revision
  `9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92`. The tests pin this revision (set
  `MIMO_V2_CHECKPOINT_DIR` to a local snapshot of it to skip the download).
  The checkpoint stores FP8 e4m3 weights with 128 x 128 block scales and MXFP4
  experts, about 178 GB. The Hub lists its license as MIT.

Untested checkpoints of the same architecture:

- `XiaomiMiMo/MiMo-V2.6-Pro-RL` and the other Pro checkpoints (70 layers, 384
  experts, about 1.0T parameters): the BF16 weights (about 2 TB) do not fit in
  the 1.5 TiB of HBM of one `trn2.48xlarge`, and this folder has no
  multi-node setup.
- `XiaomiMiMo/MiMo-V2.6-Flash-MOPD`, `XiaomiMiMo/MiMo-V2.5` and
  `XiaomiMiMo/MiMo-V2.5-Base` (the 48-layer geometry of the tested
  checkpoint). MiMo-V2.5 stores FP8 experts (`store_dtype` `fp8`), which the
  loader reads through its FP8 path; this runs in the CPU unit tests only.

The factory rejects a `quantization_config` that the serve override does not
clear, a `quantization` other than `"bf16"` in `neuron_config`, and a config
with the split q/k/v layout (`attention_projection_layout` other than
`fused_qkv`), tied embeddings, a `hidden_act` other than `silu`, attention
bias, a router other than sigmoid, group-limited routing (`n_group` or
`topk_group` above 1), a shared expert, no sinks in the sliding layers or
sinks in the full layers, a RoPE type other than `default`, a `head_dim` of
128 or less, or a different rotary dimension in the full and the sliding
layers. It also rejects a model dtype other than BF16, an FP8 KV cache, decode
context parallelism, speculative decoding, a chunked prefill without
segmented prefill, and a tensor-parallel degree other than 8, 16, 32 or 64.

## Testing

Run each command from the repository root, with one model folder for each
pytest run (every contrib folder has a `test/integration/test_model.py`), or
pass `--import-mode=importlib`.

The integration test serves the model through vLLM on Neuron and validates
its logits against a CPU reference. It needs one `trn2.48xlarge` (TP 64 at
LNC 2) and the environment of the serve command:

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=14400 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
    pytest contrib/models/mimo_v2/test/integration/test_model.py \
    -v -s --timeout=28800
```

The test sets `logical_nc_config` to 2, `trust_remote_code` and the
overrides of the serve command itself. It does not need the `pip install`: it
registers the factory from the test process before it builds the engine, and
vLLM's engine-core and worker processes inherit that registration through the
default `fork` start method. The test skips with an explanation when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The reference is `MiMoV2Reference` in `test/mimo_v2_test_utils.py`, a torch
transcription of the text decoder of the checkpoint's `modeling_mimo_v2.py`
with eager attention (which applies the sinks), on the host CPU. The
transformers FP8 loader cannot read this checkpoint: it needs `accelerate`
(not in the vLLM Neuron image), it sizes each `weight_scale_inv` as one
continuous grid of 128-row blocks (106 rows for the 13,568-row full-layer
`qkv_proj`, which stores 108), and it has no path for the MXFP4 experts
(`store_dtype` `mxfp4`). The reference reads the FP8 weights as
`fp8.float() * scale`, the MXFP4 weights from their bit fields, and splits the
fused `qkv_proj` into its Q, K and V heads. It loads the checkpoint one time
in FP32 (about 630 GB of host memory; the MXFP4 experts are exact in BF16
storage) and casts that copy to BF16 for the second pass.
`test_reference_matches_transformers` checks the transcription against the
transformers `MiMoV2FlashForCausalLM`, which has the same text decoder. Set
`VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits between runs, and
`MIMO_V2_CHECKPOINT_DIR` to a local snapshot of the pinned revision.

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

`test/unit/` needs no Neuron hardware and no MiMo-V2 weights. The tests write
a seeded 3-layer checkpoint in the layout of the published one (a
full-attention dense layer and two sliding-window MoE layers, head_dim 192
with 64 rotary channels, a fused FP8 `qkv_proj` in 2 chunks with the
per-chunk scale grid in the full layer, MXFP4 experts, and an 8-token
window). All 66 tests pass on vLLM Neuron 0.32.0.1.3.0:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/mimo_v2/test/unit/ -v
```

- `test_loading.py` (47 tests): the plugin entry point, the
  registration and the replacement of vLLM's own entry, vLLM's switch to
  `MiMoV2OmniForCausalLM` for a config with a `vision_config` and the
  override that keeps `MiMoV2ForCausalLM`, the revision pins,
  the config mapping of the published `config.json`, the TP 64 head, KV head
  and expert layout, the factory and engine rejections, the multimodal
  `from_configs` signature, the FP8 block dequant against transformers and
  the MXFP4 dequant against the E2M1 bit fields and the plugin's gpt-oss
  helper (bit for bit), the fused `qkv_proj` rows of each rank, the reference
  weights, the per-rank shards at TP 1 and TP 4 with MXFP4 and with FP8
  experts, and the load from a local directory and from a Hub id at the
  engine's `--revision`.
- `test_components.py` (14 tests): the head slot layout and the
  slot RoPE, the RMSNorm, the router, the attention of a full and a sliding
  layer (prefill, decode through the paged cache, and a prefill in two
  segments), the decode row groups and table padding, the KV write of a
  padding slot, and the MoE block in prefill and decode, each against the
  transformers MiMo-V2-Flash modules.
- `test_tiny_e2e.py` (5 tests): the reference transcription against
  the transformers model in FP32 (one forward and through its KV cache) and
  its BF16 pass, the model at TP 1 in FP32 against the reference, TP 4 on
  four threads against TP 1, and vLLM's `LLM(...)` at TP 4 with a config that
  has the vision and audio sections and the overrides of the serve command,
  checked against the reference in FP32 and BF16.

CPU mode runs the PyTorch fallbacks of the NF ops, so the unit tests check the
model code, the checkpoint layout and the TP collectives, not the NKI kernels.
This folder has no `test/module/` tests.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_mimo_v2_src`,
so the folder keeps working when it is copied into an application.
`test/conftest.py` puts `test/` on `sys.path` (for `_local_src` and
`mimo_v2_test_utils`), registers the `integration` marker, and shuts down the
plugin's worker pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

The device run uses the vLLM Neuron 0.32.0.1.3.0 DLC on one `trn2.48xlarge`
at LNC 2 and TP 64.

#### Results

| Test | Configuration | Result |
|---|---|---|
| `test/unit/` | Host CPU, `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native` | 66 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 64, LNC 2, batch 1, model length 2,048 | Device results pending |
| `test_model_accuracy[4-2048]` | TP 64, LNC 2, batch 4, model length 2,048 | Device results pending |
| `vllm serve` smoke | The command under Usage | Device results pending |

The per-prompt logit tables are pending with the device results. The serve
smoke sends `The capital of France is`, `1, 2, 3, 4, 5,` and
`def fibonacci(n):` to `/v1/completions` with `temperature` 0 and
`max_tokens` 32, then one prompt of about 1,470 tokens with `max_tokens` 512.
It checks that the server answers; it does not validate logits.

### Model configuration

The architecture class is `MiMoV2ForCausalLM` (`src/factory.py` validates the
configs and builds `src/model.py`). Attention runs with tensor parallelism;
each head sits in a 256-channel slot in which one rotate-half RoPE computes
the 64-channel partial RoPE of the checkpoint (`src/README.md`, "Head slot
layout"). The experts run with expert parallelism over the same 64 ranks, and
the router runs on every rank in FP32. The FP8 and MXFP4 weights become BF16
at load time, with the FP8 block scales applied in FP32.

### Exceptions

- **Other checkpoints:** the Pro checkpoints of this architecture need more
  than one node and are untested; the other 48-layer checkpoints are
  untested on a device (see Example Checkpoints).
- **Modalities:** image, video and audio input are not supported; the model
  is the text decoder only.
- **Other parallel layouts:** TP 8, 16 and 32, LNC 1 and more than one node
  are untested. TP 4 runs in the CPU unit tests only, for a tiny checkpoint.
- **Trn3 and other plugin versions:** untested.
- **Quantization:** the model does not run FP8 or MXFP4 matrix operations; it
  converts the weights to BF16. The factory rejects an FP8 KV cache.
- **Prefix caching, chunked and segmented prefill:** untested on a device.
  Segmented prefill runs in the CPU unit tests only, and without it the
  factory rejects a token budget below the model length.
- **Context:** the runs use a 2,048-token model length. Logit accuracy at
  prompts above 400 tokens and at model lengths above 2,048 (up to the
  1,048,576 of the checkpoint config) is untested.
- **Not supported:** speculative decoding, the multi-token prediction modules
  of the checkpoint, LoRA and decode context parallelism.
- **Sampled (non-greedy) on-device sampling:** untested.
- **No dataset evaluation and no performance figures.**
