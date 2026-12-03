# DeepSeek-V3 (ByteDance-Seed/academic-ds-9B, Text)

This folder serves the DeepSeek-V3 architecture (`DeepseekV3ForCausalLM`) with
vLLM on AWS Trainium2 through the `vllm-neuron` plugin, in BF16 with tensor
and expert parallelism on one `trn2.48xlarge`. The validated checkpoint is
[ByteDance-Seed/academic-ds-9B](https://huggingface.co/ByteDance-Seed/academic-ds-9B),
a 9.4B-parameter (18.7 GB in BF16) model of this architecture: 16 layers,
hidden size 2048, multi-head latent attention (MLA) with 16 heads, a query
LoRA of rank 1024, a 512-wide compressed KV latent and a 64-wide rotary key
part, YaRN RoPE (factor 40), and in layers 1 to 15 a MoE block with 64 routed
SiLU experts (8 per token from the 4 best of 8 expert groups, sigmoid
`noaux_tc` router) plus 2 shared experts. Layer 0 has a dense MLP. It has
RMSNorm and a 129,280-entry vocabulary with an untied LM head.

`src/README.md` describes the implementation, the kernels it uses and the
status of each feature.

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
pip install -e contrib/models/deepseek_v3
```

The install makes `src/` importable as the `deepseek_v3_neuron` package and
adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`DeepseekV3ForCausalLM`, the architecture in the checkpoint's `config.json`,
in every vLLM process (the front end, the engine core and each Neuron worker),
so `vllm serve` and `LLM(...)` find the model with no other setup.

vLLM 0.32.0 ships its own `DeepseekV3ForCausalLM`. While this folder is
installed, its entry point replaces vLLM's class with the Neuron
implementation. Compared with vLLM's class, this one loads BF16 weights only
(no FP8 or other quantized checkpoints), does not load the multi-token
prediction layers (no speculative decoding), and keeps the latent KV cache in
BF16. `pip uninstall vllm-neuron-contrib-deepseek-v3` removes the
replacement.

### Serve with the OpenAI-compatible server

This is the tested configuration: TP 16 at LNC 1 on one `trn2.48xlarge`, a
2048-token model length, prefill in steps of 1024 tokens, up to 4 sequences.

```bash
VLLM_NEURON_BACKEND=neuron_native VLLM_ENGINE_READY_TIMEOUT_S=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
vllm serve ByteDance-Seed/academic-ds-9B \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 2a205727f616995ad4aba57806f8e2d0d2f28743 \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [1024], "kv_segment_size_buckets": [1024], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the checkpoint. `load_weights` downloads the safetensors
  files of the same revision that vLLM uses for the config and tokenizer.
- `"logical_nc_config": 1` runs at LNC 1 (12 GiB of HBM per rank) whatever
  `NEURON_LOGICAL_NC_CONFIG` the environment holds.
- `--tensor-parallel-size 16` gives each rank 1 of the 16 attention heads and
  4 of the 64 routed experts of each MoE layer, on 16 of the 128 logical
  NeuronCores of the instance at LNC 1.
- `--max-num-batched-tokens 1024` with `"kv_segment_size_buckets": [1024]`
  prefills in steps of up to 1024 tokens with segmented prefill, where each
  step reads the earlier steps from the paged KV cache. Without segmented
  prefill the factory requires `--max-num-batched-tokens` of at least
  `--max-model-len`.
- `num_batched_tokens_buckets` and `num_seqs_buckets` compile one prefill
  graph (1024 tokens) and one decode graph (batch 4).
- The timeout variables raise the defaults (600, 300 and 600 seconds) to give
  the first graph compilation time.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "ByteDance-Seed/academic-ds-9B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="ByteDance-Seed/academic-ds-9B",
    revision="2a205727f616995ad4aba57806f8e2d0d2f28743",
    dtype="bfloat16",
    tensor_parallel_size=16,
    max_model_len=2048,
    max_num_batched_tokens=1024,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [1024],
            "kv_segment_size_buckets": [1024],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("DeepseekV3ForCausalLM", DeepseekV3ForCausalLM)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). That registration reaches the engine
processes only through the default `fork` start method; with
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Device results pending (TP 16, LNC 1) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/ByteDance-Seed/academic-ds-9B> at revision
  `2a205727f616995ad4aba57806f8e2d0d2f28743`, the revision that the tests and
  the commands above pin (BF16, 4 safetensors files, Apache-2.0 license).

Other `DeepseekV3ForCausalLM` checkpoints are untested:

- `deepseek-ai/DeepSeek-V3` and `deepseek-ai/DeepSeek-V3-0324` (671B
  parameters): untested. Their published weights are FP8 (e4m3) with 128×128
  block scales, declared in a `quantization_config`, which the factory
  rejects; a BF16 copy of their weights is untested as well.
- `moonshotai/Moonlight-16B-A3B` and other checkpoints with a direct query
  projection (`q_lora_rank` null), default RoPE and one expert group:
  untested on device. The CPU unit tests cover these code paths with a tiny
  random-weight model.

The config (`src/config.py`) and the factory (`src/factory.py`) reject:

- a checkpoint dtype other than BF16 and a `quantization_config`;
- a RoPE type other than `default` or `yarn`;
- a router other than `noaux_tc` with `sigmoid` scores, an `n_group` that does
  not split the routed experts into groups of at least 2, a `topk_group`
  outside `[1, n_group]`, a `num_experts_per_tok` above the experts of
  `topk_group` groups, and `moe_layer_freq` other than 1;
- a `hidden_act` other than `silu`, `attention_bias`, and
  `tie_word_embeddings`;
- a KV cache dtype other than `auto` or `bfloat16`, and a
  `max_num_batched_tokens` below `max_model_len` without
  `kv_segment_size_buckets`.

The model raises `ValueError` when the TP size does not divide the attention
heads, the routed experts, the MLP sizes or the vocabulary.

## Testing

The device tests read the checkpoint from `DEEPSEEK_V3_CHECKPOINT_PATH` (a
local directory), or download the pinned revision from the HuggingFace Hub
(about 19 GB). The CPU unit tests need no checkpoint.

### Integration test

The test serves the model through vLLM on Neuron at TP 16 and LNC 1, batch 1
and batch 4 at a 2048-token model length, with segmented prefill in
1024-token steps. Two prompts of 24 and 11 tokens are decoded for 16 tokens
each, and the raw logits are compared with a HuggingFace reference
(`multi_prompt_logit_validation`, three-way: FP32 HF, BF16 HF, Neuron) with
the template's BF16 tolerance map. The HF reference is the
`DeepseekV3ForCausalLM` class of transformers with the checkpoint's weights,
because the checkpoint's remote modeling code does not import with
transformers 5.17.0. The test asserts `result.passed`.

The prompts are the genome sentence and the printing-press prompt. The
template's `The color of the sky is` is not used: with this checkpoint its
CPU BF16 reference is off FP32 at decoded token 1 (FP32 top-2 gap 0.098, the
two BF16 logits tie). With transformers 5.17.0 the checkpoint's tokenizer
adds no BOS token, in the test and in `vllm serve` alike.

The tokenizer reports 128,000 ids (128,815 with its added tokens) and the
model scores 129,280, so the test packs the vLLM logprobs into rows of 129,280
ids, the width of the HF reference rows.

```bash
DEEPSEEK_V3_CHECKPOINT_PATH=/data/academic-ds-9B \
VLLM_NEURON_BACKEND=neuron_native VLLM_ENGINE_READY_TIMEOUT_S=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    pytest contrib/models/deepseek_v3/test/integration/test_model.py \
    -v -s --timeout=14400
```

The test registers the factory itself, so it does not need the `pip install`.
The registration reaches the engine processes through the `fork` start
method; the test stops if `VLLM_WORKER_MULTIPROC_METHOD` selects another one.

### Unit tests

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/deepseek_v3/test/unit -v
```

- `test_registration.py`: the plugin entry point and registration, the
  config parse of the pinned `config.json` and of a direct-`q_proj` config,
  the factory and engine checks, the revision of the weight files, and the
  RoPE tables, the cos/sin scale and the softmax scale against the
  transformers modules.
- `test_loading.py`: the checkpoint mappings of the full-size model at TP 16
  on the meta device against the tensor list of the pinned revision, and
  `load_weights` on tiny checkpoints at TP 4 (query LoRA and direct
  `q_proj`), every shard against the HF layout.
- `test_components.py`: on a tiny checkpoint with the router geometry of the
  pinned checkpoint (8 of 64 experts from 4 of 8 groups) at TP 4, the router
  and the MoE block against the HF modules.
- `test_tiny_model.py`: tiny random-weight checkpoints at TP 4 on CPU ranks
  (query LoRA with YaRN RoPE, and direct `q_proj` with default RoPE), full
  prefill and segmented prefill followed by 16 decode steps, three-way
  against FP32 and BF16 HF references, and the padding-slot cache write.
- `test_tiny_e2e.py`: a tiny checkpoint (query LoRA, default RoPE) through
  the vLLM offline pipeline (`LLM(...)`, TP 4, CPU mode): prompts of 700 and
  200 tokens decoded together with 512-token segmented prefill steps,
  three-way against HF references.

The tiny checkpoints of `test_tiny_model.py` and `test_tiny_e2e.py` route
every token to all 8 routed experts, so a BF16 rounding difference cannot
change the expert choice; `test_components.py` checks the choice. The
checkpoint of `test_tiny_e2e.py` uses default RoPE because in CPU mode the
plugin's PyTorch attention path rounds the scaled scores to BF16 before the
softmax, and with the YaRN softmax scale and random weights that gives a
larger error over its 8 compared tokens than the HF BF16 reference, which
keeps the scores in fp32.

### Test layout

This folder has no module tests. The test directories reach the
implementation through `test/_local_src.py`, which loads `src/` by file
location under the module name `contrib_deepseek_v3_src`, so no test needs the
repository root on `sys.path` or the folder installed.
`test/deepseek_v3_test_utils.py` holds the shared helpers (the pinned
checkpoint, the HF reference loader, the tiny checkpoints and the CPU
harnesses), and `test/conftest.py` shuts down the plugin's `MPExecutor`
worker pool when the session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default import mode derives the
module name from the file name.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending. The serve smoke sends the three prompts
`The capital of France is`, `1, 2, 3, 4, 5,` and `def fibonacci(n):` to
`/v1/completions` (`temperature` 0, `max_tokens` 32), and one 1,472-token
prompt with `max_tokens` 512.

### Exceptions

- **Other checkpoints:** only `ByteDance-Seed/academic-ds-9B` runs on device.
  `deepseek-ai/DeepSeek-V3` and `deepseek-ai/DeepSeek-V3-0324` are untested,
  and their FP8 weights are not supported.
- **Layouts and versions:** only TP 16 at LNC 1 on one Trn2 node is the tested
  setup. Other TP degrees (TP 4 runs only in the CPU unit tests), LNC 2,
  multiple nodes, Trn3, and other Neuron SDK and plugin versions are untested.
- **Context and prefill:** logits are validated for two short prompts, each in
  one prefill step; multi-step segmented prefill runs on device only in the
  long-prompt smoke. Model lengths above 2,048, and so the positions past the
  4,096 of `original_max_position_embeddings`, are untested.
- **Untested features:** prefix caching, non-greedy on-device sampling,
  asynchronous scheduling, batch sizes other than 1 and 4, and the `LLM(...)`
  example under Usage as written.
- **Not implemented:** quantization, the FP8 KV cache, LoRA, speculative
  decoding with the multi-token prediction layers, and prompt embeddings.
- **No dataset evaluation and no latency or throughput figures.**
