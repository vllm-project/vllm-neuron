# Glm4Moe (GLM-4.5-Air, Text)

[GLM-4.5-Air](https://huggingface.co/zai-org/GLM-4.5-Air)
(`Glm4MoeForCausalLM`) is a mixture-of-experts decoder-only model with about
106B parameters, about 12B of them active for each token. It has 46 layers (a
dense first layer, then 45 MoE layers with 128 routed experts, top-8 sigmoid
routing and one shared expert), hidden size 4096, grouped-query attention
with 96 query and 8 KV heads of size 128 with a QKV bias, a partial RoPE over
half of each head (theta 1,000,000, 131,072 positions in the config),
RMSNorm and a 151,552-entry vocabulary with an untied LM head.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism on one `trn2.48xlarge`.
`src/README.md` describes the implementation and the status of each feature.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install vLLM Neuron 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/glm4_moe
```

The install makes `src/` importable as the `glm4_moe_neuron` package and adds
a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`Glm4MoeForCausalLM` in every vLLM process (the front end, the engine core
and each Neuron worker). `vllm serve` and `LLM(...)` then find the
architecture with no other setup. `pip uninstall vllm-neuron-contrib-glm4-moe`
removes it.

vLLM 0.32.0 ships its own `Glm4MoeForCausalLM` class. The install replaces
that entry of vLLM's model registry with the Neuron class in this folder for
every checkpoint with this architecture string. The Neuron class differs from
vLLM's class in these ways:

- It runs BF16 checkpoints without QK-norm only. The factory rejects a
  quantized or non-BF16 checkpoint and a config with `use_qk_norm: true`,
  which GLM-4.5, GLM-4.6 and GLM-4.7 set (see Example Checkpoints).
- It supports tensor parallelism only, at TP 8, 16 or 32 for GLM-4.5-Air: no
  expert parallelism outside the TP group, no pipeline or data parallelism,
  and no LoRA.
- It does not load the multi-token prediction (MTP) layer of the checkpoint,
  so speculative decoding with vLLM's `Glm4MoeMTPModel` draft is not
  supported.
- It needs `--max-num-batched-tokens` of at least `--max-model-len`, so that
  each prompt prefills in one step, unless segmented prefill is on
  (`kv_segment_size_buckets`), which is untested on Neuron.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. It listens on port 8000, the default. The first start
compiles the Neuron graphs of 46 layers, which can take longer than the vLLM
defaults for the engine start and for one model execution, so the tested
setup raises the time limits. It also sets the LNC degree in the environment,
with the same value as `logical_nc_config`, and the `neuron_native` backend
(the default):

```bash
export VLLM_NEURON_BACKEND=neuron_native
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
vllm serve zai-org/GLM-4.5-Air \
    --host 127.0.0.1 \
    --revision a24ceef6ce4f3536971efe9b778bdaa1bab18daa \
    --tensor-parallel-size 32 \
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
        "model": "zai-org/GLM-4.5-Air",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--tensor-parallel-size 32` at LNC 2 uses 32 of the 64 logical NeuronCores
  of a `trn2.48xlarge` (64 physical NeuronCores, 24 GiB of HBM per rank). The
  model pads the 12 Q heads of each KV group to 16 slots (128 slots for the 96
  heads), so each rank holds 4 Q slots and 1 KV head, and each KV head is on
  4 ranks. Each rank holds 4 of the 128 routed experts, 1/32 of the shared
  expert, and 7.03 GB (6.55 GiB) of BF16 weights (a CPU unit test computes
  this on the meta device).
- The model builds only at TP 8, 16 and 32 for GLM-4.5-Air: a TP size must be
  a multiple of the 8 KV heads, divide the 128 padded slots, the 96 heads (vLLM
  checks this before it builds the model, so TP 64 and TP 128 fail there),
  the 128 experts, the expert intermediate size 1,408 and the vocabulary.
- `"logical_nc_config": 2` runs the server at LNC 2. At the 0.32.0.1.3.0
  default, LNC 1, a rank has 12 GiB of HBM; LNC 1 is untested.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. The logits are validated for two short prompts (see
  Testing). Accuracy at longer prompts, up to the 2,048-token model length,
  is untested. The checkpoint's `max_position_embeddings` is 131,072; model
  lengths above 2,048 are untested.
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[4]` limit
  the compile to one prefill graph and one decode graph. A shorter prompt
  pads to the 2,048-token prefill graph, and a single request runs in the
  batch-4 decode graph.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`
  are the tested settings. `all_greedy` makes every request greedy, whatever
  its `temperature`. Sampled decoding (without `all_greedy`) is untested.
- `--no-enable-prefix-caching`: vLLM Neuron 0.32.0.1.3.0 refuses prefix
  caching without segmented prefill ("Automatic Prefix Caching (APC) requires
  segmented prefill to be enabled"), and the serve command does not turn
  segmented prefill on.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="zai-org/GLM-4.5-Air",
    revision="a24ceef6ce4f3536971efe9b778bdaa1bab18daa",
    tensor_parallel_size=32,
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

Set `NEURON_LOGICAL_NC_CONFIG=2` and the time limits of the serve command in
the environment as well. To iterate without Neuron hardware, run in CPU mode
by setting `VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | TP 32, LNC 2 (device results pending) | Not tested |

The Trn2 cell is the configuration of the integration test and the serve
command; its device results are pending (see the validation report). The code
in this folder has run on 0.32.0.1.3.0 only, in the CPU unit tests.
Everything outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/zai-org/GLM-4.5-Air>, revision
  `a24ceef6ce4f3536971efe9b778bdaa1bab18daa`. The integration test pins this
  revision (set `GLM4_MOE_CHECKPOINT_DIR` to a local snapshot of it to skip
  the download). The checkpoint license is MIT.

Other checkpoints with the `Glm4MoeForCausalLM` architecture were not run.
`zai-org/GLM-4.5`, `zai-org/GLM-4.6` and `zai-org/GLM-4.7` (92 layers, 160
experts) set `use_qk_norm: true`, which the factory rejects. The factory also
rejects a quantized checkpoint (a `quantization_config`, or a `quantization`
other than `bf16` in `neuron_config`), a checkpoint that is not BF16, and a
config with `attention_bias: false`, `tie_word_embeddings: true`, a
`hidden_act` other than `silu`, `n_group` or `topk_group` other than 1, a RoPE
type other than `default`, or more than 16 Q heads per KV head. It rejects a
tensor-parallel size that does not meet the rules under Usage, and a
`--max-num-batched-tokens` below `--max-model-len` without segmented prefill.

## Testing

Collect one contrib model for each pytest run: every contrib folder has a
`test/integration/test_model.py`, so a run over several folders needs
`--import-mode=importlib`.

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 32 at LNC 2). The HuggingFace reference (the transformers
`Glm4MoeForCausalLM`) runs on the host CPU in FP32 and in BF16; the FP32 model
needs about 430 GB of host memory. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep
the reference logits between runs, and `GLM4_MOE_CHECKPOINT_DIR` to a local
snapshot of the pinned revision. The test sets `logical_nc_config` 2 itself;
set `NEURON_LOGICAL_NC_CONFIG=2` and the time limits of the serve command as
well:

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 \
    pytest contrib/models/glm4_moe/test/integration/test_model.py \
    -v -s --timeout=21600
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
tolerance map (K5 0.03, K50 0.05, K1000 0.08, All 0.09, atol 1e-5). The
model scores 151,552 ids, more than the tokenizer reports, so the test
requests the logprobs of every id and packs them into rows of the model's
width. The test asserts `result.passed`: every prompt passes its two-way check
against the tolerance map, or the aggregate sigma ratio is at most 1.0, or the
aggregate Bhattacharyya check passes. The model has no sliding window,
chunked attention or position-dependent bias, so the test has no long-prompt
case. Logit accuracy at prompts longer than the two short prompts is
untested.

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no GLM-4.5-Air weights:

- `test_loading.py` (36 tests): the entry point and the registration
  contract, the config mapping (from a dict, a file and a transformers
  config), the factory rejections (GLM-4.7, quantized and non-BF16
  checkpoints, unsupported configs, TP sizes and prefill settings), and the
  46-layer model of one rank at TP 32 on the meta device (shapes, KV spec,
  weights per rank, and weight mappings that cover the 17,925 tensor names of
  the published checkpoint at the pinned revision without the MTP layer).
- `test_components.py` (29 tests): the padded head layout at TP 8,
  16 and 32, the partial-RoPE permutation and tables, the FP32 TP sums, and
  the attention (also on a paged cache with NaN in the unwritten slots and
  padding slots of -1), the dense MLP, the router and the MoE block against
  the transformers modules on a tiny configuration, summed over 2 to 32 TP
  ranks; and the load-time weight check.
- `test_tiny_e2e.py` (1 test): a random-weight tiny checkpoint in the
  published layout (two layers, 12 Q heads per KV head, 16 experts) served
  through vLLM in CPU mode at TP 8 at batch 2, with the logits of every
  vocabulary id checked against transformers in FP32 and BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/glm4_moe/test/unit/ -v
```

On a host CPU without Neuron devices, in the vLLM Neuron 0.32.0.1.3.0 image
(Python 3.14, vLLM 0.32.0, transformers 5.17.0), the unit tests give 66
passed, 0 failed, 0 skipped. The device run of the unit tests is pending.

### Optional: module tests

This folder has no module tests. The unit tests check the components on CPU,
and the integration test checks the assembled model on device.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `Glm4MoeForCausalLM` (the `architectures` field of the checkpoint) |
| Implementation | BF16, torch attention, router and MoE block; the module layout follows the plugin's Qwen3 model |
| Parallelism | TP 32 at LNC 2 on one `trn2.48xlarge`: 4 Q slots (96 heads padded to 128) and 1 KV head, 4 of the 128 routed experts and 7.03 GB of weights per rank |
| Context length | `--max-model-len 2048`; the integration test prompts have 6 and 11 tokens, plus 16 generated tokens; longer contexts are untested |
| Prefill | One step per prompt (segmented prefill off), sequence parallel |
| Sampling | Greedy on-device sampling (`all_greedy`) |
| Registration | `pip install -e contrib/models/glm4_moe` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--tensor-parallel-size 32`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 32 at LNC 2 on one `trn2.48xlarge` is the tested setup. TP 8 and
  TP 16 on Neuron, LNC 1, expert parallelism outside the TP group, pipeline
  and data parallelism, and more than one node are untested. TP 8 runs end to
  end only in the CPU unit tests, on a tiny random-weight model.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Accuracy of prompts longer than the two short prompts of the integration
  test (6 and 11 tokens, each with 16 generated tokens) is untested. The
  device run also sends one prompt of at most 1,472 tokens with `max_tokens`
  512 to the server (results pending); that smoke checks only the token
  counts and the finish reason, not the logits or the text. Model lengths
  other than 2,048, up to the 131,072 positions of the config, are untested.
- Batch sizes other than 1 and 4 in the logit test, and batches that hold
  different prompts, are untested on Neuron: the logit test puts the same
  prompt in every batch row.
- Chunked prefill with segmented prefill runs only in the CPU unit tests, at
  the attention-module level, not on Neuron.
- The offline `LLM(...)` example under Usage was not run as written. The
  `[4-2048]` case of the integration test builds `LLM(...)` with the same
  parallelism, length, batch and LNC arguments and the same buckets, but from
  a local snapshot of the pinned revision, with its own registration and the
  logit arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- Chat-template prompts and the chat endpoint are not exercised by any test.
- Not tested or not supported: quantization (refused), the FP8 KV cache,
  prefix caching, LoRA, the MTP layer and speculative decoding, non-greedy
  on-device sampling, asynchronous scheduling, and a dataset accuracy
  evaluation.
- Other `Glm4MoeForCausalLM` checkpoints are untested.
