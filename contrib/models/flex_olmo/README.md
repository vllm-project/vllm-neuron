# FlexOlmo (Text)

Serve a FlexOlmo text model (`allenai/FlexOlmo-7x7B-1T`, architecture
`FlexOlmoForCausalLM`) with vLLM on AWS Trainium through the `vllm-neuron`
plugin. The implementation is in `src/`, and `src/README.md` describes the
architecture and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/flex_olmo
```

The install makes `src/` importable as the `flex_olmo_neuron` package and adds
a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`FlexOlmoForCausalLM` in every vLLM process (the API server, the engine core
and each tensor-parallel worker). `vllm serve` and `LLM(...)` then find the
architecture with no other setup. `pip uninstall vllm-neuron-contrib-flex-olmo`
removes the registration.

vLLM 0.32.0 maps `FlexOlmoForCausalLM` to its Transformers modeling backend
(`TransformersMoEForCausalLM`). The install replaces that entry of vLLM's model
registry with the Neuron class in this folder, which differs from the
Transformers backend in these ways:

- It computes in BF16 only (`--dtype bfloat16`), with default RoPE only.
- It implements tensor parallelism only. There is no expert parallelism (the
  expert count, 7, is prime), and no LoRA. It raises an error for speculative
  decoding.
- It rejects a quantized checkpoint, an FP8 KV cache, `attention_bias=True`,
  tied embeddings, a `hidden_act` other than `silu`, and a top-k smaller than
  the expert count without `norm_topk_prob` (see Example Checkpoints).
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
vllm serve allenai/FlexOlmo-7x7B-1T \
    --host 127.0.0.1 \
    --revision 0dabfa2e5fd7d8c4bec7e3d3b1a05608255fb096 \
    --tensor-parallel-size 8 \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [4096], "num_seqs_buckets": [1, 4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "allenai/FlexOlmo-7x7B-1T",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `"logical_nc_config": 2` runs the server at LNC 2, so that each rank has
  24 GiB of HBM. The BF16 weights take about 8.5 GB per rank at TP 8. LNC 1,
  the default of vLLM Neuron 0.32.0.1.3.0, is untested.
- `--tensor-parallel-size 8` at LNC 2 uses 8 of the 64 logical NeuronCores of a
  `trn2.48xlarge` (16 physical NeuronCores). FlexOlmo-7x7B-1T has 32 Q heads
  and 32 KV heads, so each rank has 4 Q heads and 4 KV heads.
- `--dtype bfloat16`: the checkpoint stores FP32 weights, and the model
  computes in BF16.
- `--max-num-batched-tokens 4096` equals `--max-model-len`, so each prompt
  prefills in one step. 4,096 is `max_position_embeddings` of the checkpoint.
  The logits are validated for prompts of 29 and 24 tokens only (see
  Testing). Logit accuracy at longer prompts, up to the 4,096-token model
  length, is untested.
- `num_batched_tokens_buckets` `[4096]` and `num_seqs_buckets` `[1, 4]` limit
  the compile to one prefill graph and two decode graphs. A shorter prompt
  pads to the 4,096-token prefill graph.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`
  are the tested settings. `all_greedy` makes every request greedy, whatever
  its `temperature`. Sampled decoding (without `all_greedy`) is untested.
- `--no-enable-prefix-caching`: prefix caching is untested.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="allenai/FlexOlmo-7x7B-1T",
    revision="0dabfa2e5fd7d8c4bec7e3d3b1a05608255fb096",
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=4096,
    max_num_batched_tokens=4096,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [4096],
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
| Trn2 | Device results pending (TP 8, LNC 2) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/allenai/FlexOlmo-7x7B-1T>, revision
  `0dabfa2e5fd7d8c4bec7e3d3b1a05608255fb096`. The tests pin this revision (set
  `FLEX_OLMO_CHECKPOINT_DIR` to a local snapshot of it to skip the download).
  The checkpoint is licensed Apache 2.0 and stores FP32 weights (27
  safetensors files, about 133 GB).

Other checkpoints with the `FlexOlmoForCausalLM` architecture were not run.
The factory rejects a quantized checkpoint, a `quantization` other than
`"bf16"` in `neuron_config`, and a config with `attention_bias=True`,
`tie_word_embeddings=True`, a RoPE type other than `default`, a `hidden_act`
other than `silu`, or `num_experts_per_tok` below `num_experts` with
`norm_topk_prob=False`. It also rejects a model dtype other than BF16, an FP8
KV cache, and a tensor-parallel degree other than 1, 2, 4, 8 or 16.

## Testing

Run each command from the repository root. Every contrib folder has a
`test/integration/test_model.py`, so collect one model folder for each pytest
run (or pass `--import-mode=importlib`).

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 8 at LNC 2). The HuggingFace reference runs on the host CPU in FP32 and in
BF16. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits between
runs, and `FLEX_OLMO_CHECKPOINT_DIR` to a local snapshot of the pinned
revision. The test sets `logical_nc_config` to 2 itself; the tested run also
sets `NEURON_LOGICAL_NC_CONFIG=2` and the two time limits of the serve
command.

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    pytest contrib/models/flex_olmo/test/integration/test_model.py \
    -v -s --timeout=14400
```

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, so the test skips with an explanation when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-4096]` and
`test_model_accuracy[4-4096]` (batch 1 and batch 4, 4,096-token model length).
Each case validates 16 decoded tokens for two short prompts, of 29 and 24
tokens with the pinned tokenizer, with the template tolerance map (K5 0.03,
K50 0.05, K1000 0.08, All 0.09, atol 1e-5). The test asserts `result.passed`:
every prompt passes its two-way check against the tolerance map, or the
aggregate sigma ratio is at most 1.0, or the aggregate Bhattacharyya check
passes. FlexOlmo has full causal attention with RoPE and no sliding window,
ALiBi or chunked attention, so the test has no long-prompt case. Logit
accuracy at longer prompts is untested.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware and no FlexOlmo weights. The tests are
53 tests:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/flex_olmo/test/unit/ -v --timeout=1800
```

- `test_loading.py` (47 tests): the plugin entry point and the
  registration contract, the replacement of vLLM's own registry entry, the
  config mapping (including the transformers 5 `rope_parameters` layout and
  the engine dtype), the factory rejections and the TP-size checks, the weight
  mappings against the 963 tensors of the published checkpoint, the
  per-rank weight-loader shards with the zero pad of the expert intermediate
  size, the prefill KV write with padding slots (-1), the router kernel
  predicate, the decode K/V reshape, the FP32 sums of the TP partial outputs,
  and the pins of the integration test and this README.
- `test_components.py` (4 tests): one decoder layer (prefill and
  decode) and a small two-layer model, at TP 2 on `MPExecutor` CPU ranks,
  compared three ways with the HF FlexOlmo modules in FP32 and BF16. Two
  geometries run, with 1 and with 2 KV heads per rank.
- `test_tiny_e2e.py` (2 tests): a random-weight tiny FlexOlmo checkpoint
  (FP32, served in BF16) through vLLM's `LLM(...)` at TP 2 (model build,
  `load_weights`, prefill, decode, greedy on-device sampling, raw logits),
  checked against HF `FlexOlmoForCausalLM` in FP32 and BF16; and an engine
  build with a token budget below the model length and no segmented prefill,
  which the factory stops.

CPU mode runs the PyTorch fallbacks of the kernels, so the unit tests check
the model code, the checkpoint layout and the TP collectives, not the NKI
kernels.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_flex_olmo_src`,
so the folder keeps working when it is copied into an application.
`test/conftest.py` puts `test/` on `sys.path` (for `_local_src` and
`flex_olmo_test_utils`), registers the `integration` marker, and shuts down
the plugin's worker pool at the end of the session.

### Optional: module tests

This folder has no `test/module/` tests. `test_components.py` checks the
decoder layer and a small model against HF on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC
(`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`)
on one `trn2.48xlarge` at LNC 2 and TP 8.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending. The smoke serves the model with the command in
Usage and sends the three prompts `The capital of France is`,
`1, 2, 3, 4, 5,` and `def fibonacci(n):` to `/v1/completions` with
`temperature` 0 and `max_tokens` 32, then one prompt of about 3,500 tokens
with `max_tokens` 512.

### Model configuration

The architecture class is `FlexOlmoForCausalLM` (`src/factory.py` validates
the config and selects `src/model.py`). The experts run with tensor
parallelism: every rank holds all 7 experts with 1/8 of the expert
intermediate size (1,376, zero-padded to 1,408). There is no expert
parallelism. The router weight stays in FP32, as the checkpoint stores it, and
the router computes in FP32. The tensor-parallel partial sums of the attention
and MoE outputs are added in FP32 and rounded one time to BF16.

### Exceptions

- **Other parallel layouts:** TP degrees other than 8, LNC 1, expert
  parallelism and more than one node are untested. TP 2 runs in the CPU unit
  tests only.
- **Trn3 and other plugin versions:** untested.
- **Quantization and the FP8 KV cache:** not supported. The factory rejects
  both.
- **Prefix caching, chunked and segmented prefill:** untested. Every run sets
  `--max-num-batched-tokens` equal to `--max-model-len`, so each prompt
  prefills in one step. The segmented prefill path is in the code but
  untested. The factory rejects a smaller token budget when segmented prefill
  is off.
- **Context:** the runs use the 4,096-token model length of the checkpoint.
  The logits are validated for two prompts of 29 and 24 tokens only. Logit
  accuracy at longer prompts, up to 4,096 tokens, is untested. A longer
  `--max-model-len` needs `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` and is untested.
- **Speculative decoding:** not supported; the model raises an error.
- **LoRA, sampled (non-greedy) on-device sampling:** untested.
- **No dataset evaluation and no performance figures.**
