# HunYuan-MoE-V1 (Hunyuan-A13B-Instruct, Text)

[Hunyuan-A13B-Instruct](https://huggingface.co/tencent/Hunyuan-A13B-Instruct)
(`HunYuanMoEV1ForCausalLM`) is a mixture-of-experts decoder-only chat model
with about 80B parameters, of which about 13B are active for each token: 32
layers, hidden size 4096, grouped-query attention with 32 query and 8 KV heads
of size 128 and a per-head QK-norm that runs after RoPE, dynamic NTK-alpha
RoPE (theta 10,000, alpha 1,000, 32768 positions), and in every layer 64
routed SiLU experts (top 8, softmax router with an FP32 weight) plus one
shared SiLU MLP, all with intermediate size 3072. It has RMSNorm and a
128,167-entry vocabulary with the LM head tied to the embedding.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor and expert parallelism on one `trn2.48xlarge`.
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
pip install -e contrib/models/hunyuan_v1_moe
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
runs in every vLLM process (the front end, the engine core and each Neuron
worker), so `vllm serve` and `LLM(...)` find the model with no other setup. It
registers two things:

- `HunYuanMoEV1ForCausalLM`. vLLM 0.32.0 maps this architecture string to its
  Transformers backend (`TransformersMoEForCausalLM`). While this folder is
  installed, the Neuron implementation replaces that mapping for every
  checkpoint with this architecture string.
- The `hunyuan_v1_moe` tokenizer mode (`src/tokenizer.py`), which adds the
  checkpoint's BOS token to plain-text prompts (see "Prompt format" below).
  vLLM uses it only when `--tokenizer-mode hunyuan_v1_moe` (or
  `tokenizer_mode=` in `LLM(...)`) selects it.

`pip uninstall vllm-neuron-contrib-hunyuan-v1-moe` removes both.

The Neuron implementation accepts less than vLLM's Transformers backend: BF16
checkpoints only, no quantization, no cross-layer attention (`use_cla`) or MLA
(`use_mla`), the QK-norm on, the shared MLP on (`use_mixed_mlp_moe`) with one
shared MLP per layer, no attention or MLP bias, the `default` or the `dynamic`
(NTK-alpha) RoPE type, one value for every layer in the per-layer config
lists, a model length up to the 32768 positions of the config, and TP sizes
that give an even number of query heads and one KV head per rank (TP 8 or 16
for this checkpoint). The config and the factory raise an error for any other
of these settings (see Example Checkpoints). The factory refuses data and
pipeline parallelism, the model raises an error for speculative decoding, and
the implementation has no code for LoRA.

### Serve with the OpenAI-compatible server

This configuration has the parallelism, the model length, the prefill step,
the prefill bucket and the LNC of the integration test (a 2048-token model
length):

```bash
vllm serve tencent/Hunyuan-A13B-Instruct \
    --revision 290ddb9a56ed23c2c83a1c8081533e58925df952 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --enable-expert-parallel \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --generation-config vllm \
    --tokenizer-mode hunyuan_v1_moe \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--tensor-parallel-size 16` with `"logical_nc_config": 2`: each rank holds 2
  of the 32 query heads and 1 of the 8 KV heads (each KV head on 2 ranks). At
  LNC 2 a `trn2.48xlarge` has 64 logical NeuronCores, and TP 16 uses 16 of
  them (32 physical NeuronCores, 24 GiB of HBM per rank). The BF16 weights are
  about 10.2 GB per rank. vLLM Neuron 0.32.0.1.3.0 defaults to LNC 1, where a
  rank has 12 GiB of HBM; this folder runs at LNC 2, so that each rank has
  24 GiB for the weights, the KV cache and the kernel buffers, and LNC 1 is
  untested. Also set `NEURON_LOGICAL_NC_CONFIG=2` in the environment of the
  server, as the test command under Testing does, so the environment and the
  key agree.
- `--enable-expert-parallel` shards the 64 experts of each layer over the 16
  ranks: each rank holds 4 experts with the full intermediate size.
- `--max-model-len 2048` is the model length of the integration test. It is
  below the 32768 positions of the config, so `VLLM_ALLOW_LONG_MAX_MODEL_LEN`
  is not needed. Model lengths other than 2048 are untested. The factory
  refuses a model length above 32768, because the HuggingFace dynamic RoPE
  changes its frequencies above it and this implementation does not.
- `--max-num-batched-tokens 2048` equals the model length, so every prompt
  prefills in one step, and vLLM Neuron leaves segmented prefill off.
  `num_batched_tokens_buckets: [2048]` compiles one prefill graph, so a
  shorter prompt is padded to 2048 tokens. The decode graphs use the default
  batch buckets of `--max-num-seqs 4`. The factory refuses a
  `--max-num-batched-tokens` below `--max-model-len` without
  `kv_segment_size_buckets`, because a later prefill step would then not read
  the earlier ones.
- `--no-enable-prefix-caching`: prefix caching is on by default in vLLM, and
  vLLM Neuron needs segmented prefill for it. With segmented prefill off, the
  engine refuses to start with prefix caching on.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`:
  synchronous scheduling and greedy sampling on the device, as in the
  integration test. With `all_greedy` the server samples greedily for every
  request.
- `--generation-config vllm` keeps the checkpoint's `generation_config.json`
  (temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.05) out of the
  request defaults, as the integration test does.
- `--tokenizer-mode hunyuan_v1_moe` adds the BOS token to plain-text prompts
  (next section).

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "tencent/Hunyuan-A13B-Instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

#### Prompt format

Hunyuan-A13B-Instruct starts a sequence with `<|startoftext|>`, the BOS token
of its tokenizer (id 127958), and its chat template opens every user turn
with it. The checkpoint's tokenizer never adds the BOS token itself, so with
vLLM's default tokenizer mode a plain-text `/v1/completions` prompt reaches
the model without it.

The `hunyuan_v1_moe` tokenizer mode loads the same tokenizer with
`add_bos_token=True`, so every prompt that vLLM tokenizes with special tokens
starts with `<|startoftext|>`: `/v1/completions` and `/tokenize` requests
(their `add_special_tokens` defaults to true in vLLM 0.32.0) and
`LLM.generate` on text. Chat requests are unchanged, because vLLM tokenizes
the rendered chat template without special tokens (`add_special_tokens`
defaults to false for `/v1/chat/completions`) and the template already holds
the marker. Without the tokenizer mode, write the marker into a completion
prompt yourself: `"prompt": "<|startoftext|>The capital of France is"`.

For questions and instructions, use `/v1/chat/completions`, which applies the
checkpoint's chat template. No test of this folder exercises the chat
endpoint.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/hunyuan_v1_moe),
# the plugin entry point registers HunYuanMoEV1ForCausalLM and the
# hunyuan_v1_moe tokenizer mode in every vLLM process. Run with
# NEURON_LOGICAL_NC_CONFIG=2 in the environment.
llm = LLM(
    model="tencent/Hunyuan-A13B-Instruct",
    revision="290ddb9a56ed23c2c83a1c8081533e58925df952",
    tokenizer_mode="hunyuan_v1_moe",
    tensor_parallel_size=16,
    enable_expert_parallel=True,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    generation_config="vllm",
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and
register the factory and the tokenizer mode before you construct `LLM(...)`
(option 1 in [contrib/README.md](../../README.md), "How do I register a
custom model with vLLM?"):

```python
from vllm import ModelRegistry

# Your copy of contrib/models/hunyuan_v1_moe/src/, under the name you gave it.
from your_package.factory import HunYuanMoEV1ForCausalLM
from your_package.tokenizer import register_tokenizer_mode

ModelRegistry.register_model("HunYuanMoEV1ForCausalLM", HunYuanMoEV1ForCausalLM)
register_tokenizer_mode()  # for tokenizer_mode="hunyuan_v1_moe"
```

That registration reaches vLLM's engine-core and worker processes only through
the default `fork` start method. With `VLLM_WORKER_MULTIPROC_METHOD=spawn`,
install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_hunyuan_moe_e2e.py`). The
`VLLM_NEURON_*` environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)                   | 2.33 and earlier |
| ---------------------- | ------------------------------------------------- | ---------------- |
| Trn3                   | Not tested                                        | Not tested       |
| Trn2                   | Device results pending (TP 16 with EP 16, LNC 2)  | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/tencent/Hunyuan-A13B-Instruct> at revision
  `290ddb9a56ed23c2c83a1c8081533e58925df952`, the revision that the tests and
  the commands above pin (BF16 with an FP32 router weight, 33 safetensors
  files, 160.8 GB). The checkpoint is under the Tencent Hunyuan Community
  License Agreement, not an open-source license: it does not apply in the
  European Union, the United Kingdom or South Korea, it requires a separate
  license from Tencent for a licensee with more than 100 million monthly
  active users, and it includes an acceptable use policy. Read the `LICENSE`
  file of the checkpoint before you use it.

Other `HunYuanMoEV1ForCausalLM` checkpoints are untested, among them
`tencent/Hunyuan-A13B-Pretrain` (the base model of this checkpoint) and the
quantized releases of the family. Check them against the list below.

The config (`src/config.py`) and the factory (`src/factory.py`) refuse:

- a checkpoint dtype other than BF16, a `quantization_config`, or a
  `quantization` in `neuron_config` other than `bf16`;
- cross-layer attention (`use_cla: true`) or MLA (`use_mla: true`);
- a checkpoint without the QK-norm (`use_qk_norm: false`) or without the
  shared MLP (`use_mixed_mlp_moe: false`), or with more than one shared MLP;
- a bias on the attention or the MLP projections (`attention_bias`,
  `mlp_bias`);
- per-layer lists (`moe_topk`, `moe_intermediate_size`, `num_shared_expert`)
  with different values for different layers, or with an entry count other
  than the layer count;
- a RoPE type other than `default` or `dynamic`, or a `dynamic` RoPE without
  an `alpha` value;
- a TP size that gives an odd number of query heads per rank, or more than one
  KV head per rank, or that does not divide the experts (with expert
  parallelism) or the expert and shared-MLP intermediate sizes;
- an explicit `ep_degree` other than the TP size, data parallelism and
  pipeline parallelism;
- a `max_model_len` above the 32768 positions of the config;
- a `max_num_batched_tokens` below `max_model_len` without
  `kv_segment_size_buckets`.

## Testing

The integration test serves the model through vLLM on Neuron at TP 16 with
expert parallelism and LNC 2 on one `trn2.48xlarge` and validates its
per-token logits against a HuggingFace reference. It reads the checkpoint
from `HUNYUAN_A13B_CHECKPOINT_PATH` (a local snapshot of the pinned revision,
the directory itself or its `files/` subdirectory). Without it, it downloads
the pinned revision from the HuggingFace hub (about 161 GB). The reference
runs the `transformers` model on the host CPU, first in FP32 (about 322 GB of
host memory) and then in BF16.

```bash
HUNYUAN_A13B_CHECKPOINT_PATH=/path/to/Hunyuan-A13B-Instruct \
NEURON_LOGICAL_NC_CONFIG=2 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hunyuan_v1_moe/test/integration/test_model.py \
    -v -s --timeout=21600 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]`: batch 1 and batch 4 (each prompt in 4
sequences) at a 2048-token model length. It has two single-sentence prompts,
defined in the test file: `"The human genome contains approximately three
billion base pairs of DNA, ..."` and `"The Sahara is the largest hot desert in
the world, ..."`. The comment above `PROMPTS` in the test says why it does not
use the sky and printing press prompts of the olmo2 and phi3 folders. The
reference tokenizer is loaded with `add_bos_token=True`, so both prompts start
with `<|startoftext|>` (25 and 28 tokens), the token ids that the
`hunyuan_v1_moe` tokenizer mode gives a `/v1/completions` request. The engine
gets these token ids directly, so the test does not run the tokenizer mode
itself; the CPU unit tests do. Each prompt prefills in one step
(`max_num_batched_tokens` 2048, segmented prefill off).

The test validates the raw logits of 16 decoded tokens per prompt against the
HuggingFace reference (`multi_prompt_logit_validation`, three-way: FP32 HF,
BF16 HF and Neuron) with the template's BF16 tolerance map: top-K bounds 0.03
(K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09 (all), each with an atol of 1e-5.
It asserts only `result.passed`, which is true when every prompt passes the
two-way check against the tolerance map and the argmax bound, or when the
aggregate sigma-ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes.

The reference is the `HunYuanMoEV1ForCausalLM` class built into transformers
5.17.0 (`_builtin_hunyuan_loader`). The checkpoint's `config.json` also names
remote modeling code (`auto_map`) written for transformers 4.41, which the
plugin's default reference loader would select with `trust_remote_code=True`.

The model scores 128,167 ids, and the tokenizer has 127,957 base tokens
(128,166 with the added tokens). The test therefore requests the logits of
all 128,167 ids (`_full_vocab_generate_fn`), so that every row has the width
of the HF reference, and it turns detokenization off, because id 128166 has
no token in the tokenizer.

The test does not need the `pip install`: it registers the factory itself,
from the test process, before it builds the engine. vLLM's engine-core and
worker processes inherit that registration through the default `fork` start
method, so the test stops early when `VLLM_WORKER_MULTIPROC_METHOD` names
another method.

Every contrib folder has a `test_model.py`, so collect one model folder per
pytest invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint weights:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hunyuan_v1_moe/test/unit/ -v --timeout=1800
```

On vLLM Neuron 0.32.0.1.3.0, in the Deep Learning Container under Usage on a
host CPU: 74 passed, 0 failed, 0 skipped.

- `test_factory.py`: the registration contract (the factory that `src/`
  exports passes vLLM's model-protocol checks, and the `pyproject.toml` entry
  point registers it), the `hunyuan_v1_moe` tokenizer mode (the plugin
  registers it with vLLM's tokenizer and renderer registries, and it adds the
  BOS token only when special tokens are requested), the factory checks of
  the list above, the prefill chunking and model length checks, the parse of
  the checkpoint's `config.json` (as a file, as a dict and through the
  transformers 5 config class), and the shipped RoPE helper that `src/`
  imports.
- `test_components.py`: the NTK-alpha RoPE against the HuggingFace rotary
  embedding at the checkpoint config (positions to 32767), the RMSNorm
  against the HuggingFace RMSNorm in BF16 (bit-exact), the expert weight
  loaders (expert-parallel and TP-sharded layouts, and TP shards that sum to
  the full expert), the checkpoint mappings against the keys that the
  transformers class writes and their count at the checkpoint config (6530,
  the tensor count of the checkpoint index), the vocabulary padding and the
  pad-logit mask, the paged KV write (each head to its slot, padding slots of
  -1 to the null block), and the shipped KV-cache helper that `src/` imports.
- `test_tiny_hunyuan_moe_e2e.py`: writes a 2-layer random-weight checkpoint
  with the transformers class (8 experts, top 2, an FP32 router weight and an
  odd vocabulary of 257) and runs the full vLLM offline pipeline on CPU with
  the NKI simulator on (`NKI_SIMULATOR=1`): at TP 2 with expert parallelism
  and at TP 2 without it, a 24-token prompt and 8 greedy tokens, with the
  logits of every generated token within 0.05 of the HF FP32 model (the
  largest absolute error divided by the largest absolute HF logit); at TP 2
  with expert parallelism a 900-token prompt prefilled in two 512-token steps
  through segmented attention, and the same prompt in one step, each with the
  logits of 2 generated tokens within the same bound; and a text prompt
  through `tokenizer_mode="hunyuan_v1_moe"`, which reaches the engine with the
  BOS token first.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_hunyuan_v1_moe_src`, so no test needs the repository root on
`sys.path` or the folder installed. `test/hunyuan_moe_test_utils.py` holds the
shared helpers (the pinned revision, a copy of the fields of the checkpoint's
`config.json`, checkpoint resolution, the tiny config and the tiny
tokenizer). `test/conftest.py` puts the `test/` directory on `sys.path`,
provides the `dist_cleanup` fixture, and shuts down the plugin's `MPExecutor`
worker pool when the session ends.

### Optional: module tests

This folder has no `test/module/` directory.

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
| Architecture class | `HunYuanMoEV1ForCausalLM` (the `architectures` field of the checkpoint) |
| Implementation | MoE decoder, BF16 with an FP32 router, adapted from the plugin's Qwen3 attention and BF16 GPT-OSS MoE block |
| Parallelism | TP 16 with expert parallelism (EP 16) at LNC 2 on one `trn2.48xlarge`: 2 Q heads, 1 KV head and 4 of the 64 experts per rank, 16 of the 64 logical NeuronCores |
| Context length | `--max-model-len 2048`; the integration test prompts have 25 and 28 tokens (with the BOS token), plus 16 generated tokens; longer contexts are untested |
| Prefill | One step per prompt (segmented prefill off) |
| Sampling | Greedy on-device sampling (`all_greedy`) |
| Tokenizer | `--tokenizer-mode hunyuan_v1_moe` (adds the BOS token to plain-text prompts) |
| Registration | `pip install -e contrib/models/hunyuan_v1_moe` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--tensor-parallel-size 16`, `--enable-expert-parallel`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--generation-config vllm`, `--tokenizer-mode hunyuan_v1_moe`, and `logical_nc_config`, `on_device_sampling_config` and `num_batched_tokens_buckets` in `--additional-config` |

### Exceptions

- Only TP 16 with expert parallelism at LNC 2 on one `trn2.48xlarge` is the
  tested setup. Other TP sizes (TP 2 runs only in the CPU unit tests), TP 16
  without expert parallelism, LNC 1 and more than one node are untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Accuracy of prompts longer than the two prompts of the integration test
  (25 and 28 tokens, each with 16 generated tokens) is untested. Model
  lengths other than 2048, up to the 32768 positions of the config, are
  untested. The CPU RoPE test checks the tables to position 32767, but no
  Neuron run goes past 2048 positions.
- Batch sizes other than 1 and 4 in the logit test, and batches that hold
  different prompts, are untested: the logit test puts the same prompt in
  every batch row.
- Chunked prefill with segmented prefill runs only in the CPU unit tests, not
  on Neuron.
- The tokenizer mode runs only in the CPU unit tests; the integration test
  feeds the token ids that it produces. The chat endpoint and the chat
  template are not exercised by any test.
- The offline `LLM(...)` example under Usage was not run as written. The
  `[4-2048]` case of the integration test builds `LLM(...)` with the same
  parallelism, length, batch and LNC arguments and the same prefill bucket,
  but from a local snapshot of the pinned revision, with its own
  registration, one decode bucket (`num_seqs_buckets: [4]`) and the logit
  arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- Not tested: quantization (a quantized or non-BF16 checkpoint is refused),
  the FP8 KV cache, prefix caching, LoRA, speculative decoding (the model
  raises an error), pipeline and data parallelism (refused), prompt embeddings
  (`inputs_embeds`), non-greedy on-device sampling, sampling without
  on-device sampling, asynchronous scheduling, and a dataset accuracy
  evaluation.
- Other `HunYuanMoEV1ForCausalLM` checkpoints are untested.
