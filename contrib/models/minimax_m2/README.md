# MiniMax-M2 (MiniMax-M2.5)

Serve the MiniMax-M2.5 text model (`MiniMaxAI/MiniMax-M2.5`, architecture
`MiniMaxM2ForCausalLM`) with vLLM on AWS Trainium through the `vllm-neuron`
plugin. The implementation is in `src/`, and `src/README.md` describes the
architecture, the parallel layout and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/minimax_m2
```

The install makes `src/` importable as the `minimax_m2_neuron` package and
adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`MiniMaxM2ForCausalLM` in every vLLM process (the API server, the engine core
and each tensor-parallel worker). `vllm serve` and `LLM(...)` then find the
architecture with no other setup. `pip uninstall vllm-neuron-contrib-minimax-m2`
removes the registration.

vLLM 0.32.0 ships its own `MiniMaxM2ForCausalLM`. The install replaces that
entry of vLLM's model registry with the Neuron class in this folder, which
differs from vLLM's class in these ways:

- It converts the FP8 checkpoint weights to BF16 at load time and computes in
  BF16 (`--dtype bfloat16`). It does not set up vLLM FP8 quantization, so the
  serve command clears `quantization_config` with `--hf-overrides`.
- It implements tensor parallelism with padded Q heads, and the experts split
  over the same ranks. TP 64 needs the padded head count in `--hf-overrides`
  (see below). There is no LoRA, no speculative decoding, no decode context
  parallelism, and the multi-token prediction modules of the checkpoint are not
  used.
- It rejects an FP8 KV cache and a config that it cannot run (see Example
  Checkpoints).
- With segmented prefill off, it needs `--max-num-batched-tokens` of at least
  `--max-model-len`, so that each prompt prefills in one step.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. It listens on port 8000, the default. The first start
compiles the Neuron graphs, which takes longer than the vLLM default of 600 s
for the engine start, so the tested setup raises the time limits. It also sets
the LNC degree in the environment, with the same value as `logical_nc_config`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200
vllm serve MiniMaxAI/MiniMax-M2.5 \
    --host 127.0.0.1 \
    --revision 36f171c15db66576b4b40a4011eb77fe9ac770c2 \
    --tensor-parallel-size 64 \
    --dtype bfloat16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --hf-overrides '{"quantization_config": {}, "num_attention_heads": 64, "unpadded_num_attention_heads": 48}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "MiniMaxAI/MiniMax-M2.5",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--tensor-parallel-size 64` at LNC 2 uses all 64 logical NeuronCores of a
  `trn2.48xlarge` (128 physical NeuronCores). MiniMax-M2.5 has 48 Q heads and
  8 KV heads. The model pads the 6 Q heads of each KV group to 8 slots (64
  slots), so each rank has 1 Q slot (a real head or a zero head) and 1 KV head,
  and each KV head is on 8 ranks. Each rank holds 4 of the 256 experts.
- `"logical_nc_config": 2` runs the server at LNC 2, so that each rank has
  24 GiB of HBM. The BF16 weights take about 457 GB, about 7.2 GB per rank.
  LNC 1, the default of vLLM Neuron 0.32.0.1.3.0, is untested.
- `--hf-overrides`:
  - `"num_attention_heads": 64, "unpadded_num_attention_heads": 48`: vLLM
    requires that the head count divides by the TP size, and without the
    override vLLM 0.32.0 stops with `Total number of attention heads (48) must
    be divisible by tensor parallel size (64).` The override gives vLLM the
    padded slot count, and the model reads the real head count from
    `unpadded_num_attention_heads` (see `src/README.md`).
  - `"quantization_config": {}`: the checkpoint stores FP8 weights with
    128 x 128 block scales. The model converts them to BF16 at load time and
    does not use vLLM FP8 quantization.
- `--dtype bfloat16`: the model computes in BF16. The router weight and its
  correction bias stay in FP32.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. The logits are validated for two short prompts only
  (see Testing). Logit accuracy at longer prompts, up to the 2,048-token model
  length, is untested, and so is any model length above 2,048 (the checkpoint
  config allows 196,608).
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
    model="MiniMaxAI/MiniMax-M2.5",
    revision="36f171c15db66576b4b40a4011eb77fe9ac770c2",
    tensor_parallel_size=64,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    hf_overrides={
        "quantization_config": {},
        "num_attention_heads": 64,
        "unpadded_num_attention_heads": 48,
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

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/MiniMaxAI/MiniMax-M2.5>, revision
  `36f171c15db66576b4b40a4011eb77fe9ac770c2`. The tests pin this revision (set
  `MINIMAX_M2_CHECKPOINT_DIR` to a local snapshot of it to skip the download).
  The checkpoint stores FP8 e4m3 weights with 128 x 128 block scales, about
  230 GB. Its license is not a standard open-source license (the Hub lists it
  as `other`); read the license file of the checkpoint before you use it.

Other checkpoints with the `MiniMaxM2ForCausalLM` architecture were not run.
The factory rejects a `quantization_config` that the serve override does not
clear, a `quantization` other than `"bf16"` in `neuron_config`, and a config
with tied embeddings, a `hidden_act` other than `silu`, a router other than
sigmoid or without the correction bias, a shared expert, a QK norm other than
the full-width one, attention bias, a sliding window, a layer that is not full
attention, a RoPE type other than `default`, or a `head_dim` that is not a
multiple of 128. It also rejects a model dtype other than BF16, an FP8 KV
cache, decode context parallelism, speculative decoding and a
tensor-parallel degree other than 8, 16, 32 or 64. The loaders need the FP8
block layout of the published checkpoint (`weight` and `weight_scale_inv` for
each linear weight).

## Testing

Run each command from the repository root. Every contrib folder has a
`test/integration/test_model.py`, so collect one model folder for each pytest
run (or pass `--import-mode=importlib`).

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 64 at LNC 2). The HuggingFace reference (the transformers
`MiniMaxM2ForCausalLM`) runs on the host CPU: it loads the checkpoint one time
in FP32, which needs about 920 GB of host memory, and casts that copy to BF16
for the second pass. The transformers FP8 loader needs `accelerate`, which the
vLLM Neuron image does not install, so the test loads the checkpoint without
its `quantization_config` and applies each `weight_scale_inv` with the
transformers `Fp8Dequantize` operation (`load_hf_fp8_reference` in
`test/minimax_m2_test_utils.py`), which gives the same weights. Set
`VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits between runs, and
`MINIMAX_M2_CHECKPOINT_DIR` to a local snapshot of the pinned revision. The
test sets `logical_nc_config` to 2 and passes the `--hf-overrides` values of
the serve command itself; the tested run also sets `NEURON_LOGICAL_NC_CONFIG=2`
and the time limits of the serve command.

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 \
    pytest contrib/models/minimax_m2/test/integration/test_model.py \
    -v -s --timeout=21600
```

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, so the test skips with an explanation when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1 and batch 4, 2,048-token model length).
Each case validates 16 decoded tokens for the two short prompts
`"The color of the sky is"` and
`"A short summary of the history of the printing press:"`, with the template
tolerance map (K5 0.03, K50 0.05, K1000 0.08, All 0.09, atol 1e-5). The test
asserts `result.passed`: every prompt passes its two-way check against the
tolerance map, or the aggregate sigma ratio is at most 1.0, or the aggregate
Bhattacharyya check passes. MiniMax-M2.5 has full causal attention with RoPE
in every layer and no sliding window, ALiBi or chunked attention, so the test
has no long-prompt case. Logit accuracy at longer prompts is untested.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware and no MiniMax-M2.5 weights. The tests
write a seeded tiny FP8 checkpoint in the layout of the published one. There
are 42 tests; on vLLM Neuron 0.32.0.1.3.0 the run gives 42 passed, 0 failed,
0 skipped:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/minimax_m2/test/unit/ -v --timeout=1800
```

- `test_loading.py` (31 tests): the plugin entry point and the
  registration contract, the replacement of vLLM's own registry entry, the
  pins of the integration test and both READMEs, the config mapping of the
  published `config.json` (including the `rotary_dim` and
  `partial_rotary_factor` forms and the padded head count override), the
  TP 64 head, KV head and expert layout, the factory and engine rejections,
  the weight mappings of all 64 ranks, the FP8 block dequant against the
  transformers `Fp8Dequantize` (bit for bit), the FP8 reference loader of the
  integration test against the dequantized copy in FP32 and BF16 (bit for
  bit), and the per-rank QKV, O, Q norm and expert shards at TP 2 and TP 4.
- `test_components.py` (9 tests): the router, the sharded Q
  norm, the partial RoPE, the attention (prefill path and paged-cache path)
  and the MoE block at TP 4 on thread ranks, each compared with the module of
  the transformers `MiniMaxM2ForCausalLM`; the KV write of a padding slot
  (-1); and the kernel predicates.
- `test_tiny_e2e.py` (2 tests): the tiny FP8 checkpoint through
  vLLM's `LLM(...)` at TP 4 with the padded head count override (model build,
  `load_weights`, prefill, decode, greedy on-device sampling, raw logits),
  checked against the transformers model in FP32 and BF16; and the same engine
  without the head count override, which vLLM refuses.

CPU mode runs the PyTorch fallbacks of the kernels, so the unit tests check
the model code, the checkpoint layout and the TP collectives, not the NKI
kernels (the router kernel of `src/kernels/` runs only on a device).

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_minimax_m2_src`,
so the folder keeps working when it is copied into an application.
`test/conftest.py` puts `test/` on `sys.path` (for `_local_src` and
`minimax_m2_test_utils`), registers the `integration` marker, and shuts down
the plugin's worker pool at the end of the session.

### Optional: module tests

This folder has no `test/module/` tests. `test_components.py` checks the
attention and MoE blocks against the transformers modules on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC
(`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`)
on one `trn2.48xlarge` at LNC 2 and TP 64.

#### Results

| Test | Configuration | Result |
|---|---|---|
| `test/unit/` | Host CPU, `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native` | 42 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 64, LNC 2, batch 1, model length 2,048 | Device results pending |
| `test_model_accuracy[4-2048]` | TP 64, LNC 2, batch 4, model length 2,048 | Device results pending |

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending. The smoke serves the model with the command in
Usage and sends the three prompts `The capital of France is`,
`1, 2, 3, 4, 5,` and `def fibonacci(n):` to `/v1/completions` with
`temperature` 0 and `max_tokens` 32, then one prompt of about 1,470 tokens
with `max_tokens` 512.

### Model configuration

The architecture class is `MiniMaxM2ForCausalLM` (`src/factory.py` validates
the configs and selects `src/model.py`). Attention runs with tensor
parallelism over padded Q heads: 64 slots for the 48 Q heads, one slot and
one KV head per rank at TP 64. The experts run with expert parallelism over
the same 64 ranks (4 experts each), and the router runs on every rank in FP32
with the NKI router kernel of `src/kernels/`. The FP8 weights become BF16 at
load time, with the block scales applied in FP32. The partial sums of the MoE
outputs are added in FP32 and rounded one time to BF16.

### Exceptions

- **Other parallel layouts:** TP 8, 16 and 32, LNC 1 and more than one node
  are untested. TP 2 and TP 4 run in the CPU unit tests only, for a tiny
  checkpoint.
- **Trn3 and other plugin versions:** untested.
- **Quantization:** the model does not run FP8 matrix operations; it converts
  the FP8 weights to BF16. The FP8 KV cache is not supported; the factory
  rejects it.
- **Prefix caching, chunked and segmented prefill:** untested. Every run sets
  `--max-num-batched-tokens` equal to `--max-model-len`, so each prompt
  prefills in one step. The segmented prefill path is in the code but
  untested. The factory rejects a smaller token budget when segmented prefill
  is off.
- **Context:** the runs use a 2,048-token model length. The logits are
  validated for two short prompts only. Logit accuracy at longer prompts, up
  to 2,048 tokens, is untested, and model lengths above 2,048 (up to the
  196,608 of the checkpoint config) are untested.
- **Speculative decoding and the multi-token prediction modules:** not
  supported; the factory rejects speculative decoding.
- **LoRA, sampled (non-greedy) on-device sampling:** untested.
- **No dataset evaluation and no performance figures.**
