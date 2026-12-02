# Mellum (Text)

Serve a Mellum text model (`JetBrains/Mellum2.1-12B-A2.5B-Thinking`) with
vLLM on AWS Trainium through the `vllm-neuron` plugin. The implementation is
in `src/`, and `src/README.md` describes the architecture and the
per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/mellum
```

The install makes `src/` importable as the `mellum_neuron` package and adds a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`MellumForCausalLM` in every vLLM process. `vllm serve` and `LLM(...)` then
find the architecture with no other setup.

vLLM maps `MellumForCausalLM` to its Transformers backend
(`TransformersMoEForCausalLM`). The install replaces that entry of vLLM's
model registry with the Neuron class in this folder. The Neuron class differs
from vLLM's class in these ways:

- It runs BF16 checkpoints only, with the `default` and `yarn` RoPE types
  only.
- It supports tensor parallelism with expert parallelism over the same ranks:
  no pipeline parallelism, no expert parallelism across data-parallel
  replicas, and no LoRA.
- It rejects tied embeddings, `attention_bias`, a `hidden_act` other than
  `silu`, `norm_topk_prob=False`, `use_sliding_window=False`, layer types
  other than `sliding_attention` and `full_attention`, dense MLP layers, and
  quantized checkpoints (see Example Checkpoints).
- With segmented prefill off, it needs `--max-num-batched-tokens` of at least
  `--max-model-len`, so that each prompt prefills in one step.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. It listens on port 8000, the default. The first start
compiles the Neuron graphs of 28 MoE layers, which can take longer than the
vLLM defaults of 600 s for the engine start and 300 s for one model
execution, so the tested setup raises the time limits. It also sets the LNC
degree in the environment, with the same value as `logical_nc_config`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
vllm serve JetBrains/Mellum2.1-12B-A2.5B-Thinking \
    --host 127.0.0.1 \
    --revision 92ddae9fc7665e9f801d141d2e5a6b2caf2460c4 \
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
        "model": "JetBrains/Mellum2.1-12B-A2.5B-Thinking",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--tensor-parallel-size 16` at LNC 2 uses 16 of the 64 logical NeuronCores
  of a `trn2.48xlarge` (32 physical NeuronCores, 24 GiB of HBM per rank).
  Mellum has 32 Q heads and 4 KV heads, so each rank has 2 Q heads and 1 KV
  head, and each KV head is replicated on 4 ranks. The BF16 weights take
  about 1.6 GB per rank.
- `--enable-expert-parallel` splits the 64 experts over the 16 ranks, 4
  complete experts per rank. Without it, the code splits the expert
  intermediate size over the ranks instead; that layout is untested.
- `"logical_nc_config": 2` runs the server at LNC 2. The blockwise MoE
  prefill kernel (`moe_cte` shard_on_block) needs 2 physical NeuronCores. At
  the 0.32.0.1.3.0 default, LNC 1, it takes its PyTorch fallback and the log
  shows `[lnc1-fallback]` warnings. LNC 1 is untested.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. The logits are validated for two short prompts and
  one prompt of 1,408 to 1,472 tokens (see Testing). Accuracy at longer
  prompts, up to the 2,048-token model length, is untested. The checkpoint's
  `max_position_embeddings` is 131,072; model lengths above 2,048 are
  untested.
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
    model="JetBrains/Mellum2.1-12B-A2.5B-Thinking",
    revision="92ddae9fc7665e9f801d141d2e5a6b2caf2460c4",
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
| Trn2 | Working (TP 16 with EP 16, LNC 2) | Not tested |

The Trn2 cell is the configuration of the integration test; its device
results are pending (see the validation report). Everything outside the
tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking>, revision
  `92ddae9fc7665e9f801d141d2e5a6b2caf2460c4`. The integration test pins this
  revision (set `MELLUM_CHECKPOINT_PATH` to a local snapshot of it to skip
  the download). The checkpoint license is Apache 2.0.

Other checkpoints with the `MellumForCausalLM` architecture were not run. The
factory rejects a checkpoint that is not BF16, a quantized checkpoint, and a
config with `tie_word_embeddings=True`, `attention_bias=True`, a `hidden_act`
other than `silu`, `norm_topk_prob=False`, `use_sliding_window=False`, a
layer type other than `sliding_attention` or `full_attention`, a dense MLP
layer, or a RoPE type other than `default` and `yarn`. The model rejects a
tensor-parallel degree that does not divide the Q heads or the vocabulary,
and an expert-parallel degree that does not divide the 64 experts.

## Testing

Collect one contrib model for each pytest run: every contrib folder has a
`test/integration/test_model.py`, so a run over several folders needs
`--import-mode=importlib`.

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 16 with EP 16 at LNC 2). The HuggingFace reference (the transformers
`MellumForCausalLM`) runs on the host CPU in FP32 and in BF16. Set
`VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits between runs, and
`MELLUM_CHECKPOINT_PATH` to a local snapshot of the pinned revision. The test
sets `logical_nc_config` to 2 itself; set `NEURON_LOGICAL_NC_CONFIG=2` and the
time limits of the serve command as well:

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 \
    pytest contrib/models/mellum/test/integration/test_model.py \
    -v -s --timeout=14400
```

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, so the test fails early with an explanation when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1 and batch 4, 2,048-token model
length). Each case validates 16 decoded tokens for three prompts with the
template tolerance map (K5 0.03, K50 0.05, K1000 0.08, All 0.09, atol 1e-5):
two short prompts of one sentence each, and one prompt of 1,408 to 1,472
tokens. 21 of the 28 layers attend to a 1,024-token sliding window, so the
long prompt crosses the window in prefill and in every decode step; the
short prompts do not reach it. The test asserts `result.passed`: every prompt
passes its two-way check against the tolerance map, or the aggregate sigma
ratio is at most 1.0, or the aggregate Bhattacharyya check passes. Logit
accuracy at prompts longer than 1,472 tokens is untested.

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no Mellum weights:

- `test_loading.py`: the entry point and the registration contract, the
  config mapping, the factory rejections, the model at TP 16 with EP 16 on
  the meta device (shapes, KV spec, and weight mappings against the 5,631
  tensors of the published checkpoint), and the QKV, output projection and
  expert weight loaders.
- `test_components.py`: RoPE (YaRN and default) against the transformers
  rotary embedding, the exact FP32 decode router, the MoE block in prefill
  and decode, and the sliding-window prefill attention against the
  transformers modules, the prefill KV write with padding slots (-1), and
  the helpers of the decode path.
- `test_tiny_e2e.py`: a random-weight tiny Mellum checkpoint (a 32-token
  window) served through vLLM in CPU mode at TP 2 with EP 2 and LNC 2, with
  prompts of 100 and 70 tokens at batch 1 and batch 2 (model build,
  `load_weights`, prefill and decode past the window, sampling), with the
  logits checked against transformers in FP32 and BF16; and the factory
  stopping an engine that would split a prompt without segmented prefill.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/mellum/test/unit/ -v --timeout=1800
```

CPU mode runs the PyTorch paths of the kernels, so the unit tests check the
model code and the weight layout, not the NKI kernels.

### Optional: module tests

This folder has no module tests. The unit tests check the components on CPU,
and the integration test checks the assembled model on device.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

CPU unit tests: 48 passed, 0 failed, in CPU mode in the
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

The architecture class is `MellumForCausalLM` (`src/factory.py` validates the
config and selects `src/model.py`). The attention shards the Q heads over the
16 ranks and replicates each KV head on 4 ranks. The experts run with expert
parallelism: each rank holds 4 complete experts of the 64. The prefill router
computes in FP32, and the decode router computes the RMSNorm, the router
logits and the top-8 selection in FP32. The tensor-parallel partial sums of
the attention output projection and of the MoE output are added in FP32,
then rounded one time to BF16.

### Exceptions

- **Other parallel layouts:** TP degrees other than 16, LNC 1, the experts
  without expert parallelism, data parallelism and more than one node are
  untested.
- **Trn3 and other plugin versions:** untested. The code in this folder is for
  vLLM Neuron 0.32.0.1.3.0.
- **Quantization and the FP8 KV cache:** weight quantization is not supported.
  The FP8 KV cache path is in the code and is untested.
- **Prefix caching, chunked and segmented prefill:** untested. Every run sets
  `--max-num-batched-tokens` equal to `--max-model-len`, so each prompt
  prefills in one step. The factory rejects a smaller token budget when
  segmented prefill is off.
- **Context:** the runs use a 2,048-token model length. The logits are
  validated for two short prompts and one prompt of 1,408 to 1,472 tokens.
  Logit accuracy at longer prompts, up to 2,048 tokens, is untested, and so
  are model lengths above 2,048, up to the 131,072-token
  `max_position_embeddings` of the checkpoint.
- **LoRA, speculative decoding, sampled (non-greedy) on-device sampling:**
  untested.
- **No dataset evaluation and no performance figures.**
