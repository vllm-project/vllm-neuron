# HunYuan-MoE-V1 (Hunyuan-A13B-Instruct, Text)

Serve [Hunyuan-A13B-Instruct](https://huggingface.co/tencent/Hunyuan-A13B-Instruct)
(`HunYuanMoEV1ForCausalLM`) with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, in BF16 with tensor and expert parallelism on one
`trn2.48xlarge`. It is a mixture-of-experts decoder-only chat model with about
80B parameters, of which about 13B are active for each token: 32 layers, GQA
with 32 query and 8 KV heads and a per-head QK-norm after RoPE, dynamic
NTK-alpha RoPE, and in every layer 64 routed SiLU experts (top 8, softmax
router with an FP32 weight) plus one shared SiLU MLP. The implementation is in
`src/`, and `src/README.md` describes the architecture, the kernels it uses
and the status of each feature.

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
runs in every vLLM process, so `vllm serve` and `LLM(...)` find the model with
no other setup. It registers two things:

- `HunYuanMoEV1ForCausalLM`. vLLM 0.32.0 maps this architecture string to its
  Transformers backend (`TransformersMoEForCausalLM`); while this folder is
  installed, the Neuron implementation replaces that mapping.
- The `hunyuan_v1_moe` tokenizer mode (`src/tokenizer.py`), which adds the
  checkpoint's BOS token to plain-text prompts (see "Prompt format" below).
  vLLM uses it only when `--tokenizer-mode hunyuan_v1_moe` selects it.

`pip uninstall vllm-neuron-contrib-hunyuan-v1-moe` removes both.

### Serve with the OpenAI-compatible server

This command has the parallelism, model length, prefill bucket and LNC of the
integration test:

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

- `--host 127.0.0.1` keeps the server local to the host; it listens on port
  8000.
- `--tensor-parallel-size 16` with `"logical_nc_config": 2` puts 2 of the 32
  query heads and 1 of the 8 KV heads on each rank, on 16 of the 64 logical
  NeuronCores, with 24 GiB of HBM per rank for about 10.2 GB of BF16 weights.
  At LNC 1, the vLLM Neuron 0.32.0.1.3.0 default, a rank has 12 GiB; LNC 1 is
  untested. Also set `NEURON_LOGICAL_NC_CONFIG=2` in the server's
  environment, as the test command under Testing does.
- `--enable-expert-parallel` puts 4 of the 64 experts of each layer on each
  rank, with the full intermediate size.
- `--max-model-len 2048` is the tested model length. The factory refuses a
  model length above the 32768 positions of the config, where the HuggingFace
  dynamic RoPE changes its frequencies and this implementation does not.
- `--max-num-batched-tokens 2048` equals the model length, so every prompt
  prefills in one step and segmented prefill stays off.
  `num_batched_tokens_buckets: [2048]` compiles one prefill graph. Without
  `kv_segment_size_buckets`, the factory refuses a `--max-num-batched-tokens`
  below `--max-model-len`, because a later prefill step would not read the
  earlier ones.
- `--no-enable-prefix-caching`: vLLM Neuron needs segmented prefill for prefix
  caching, so with segmented prefill off the engine refuses to start with
  prefix caching on.
- `--no-async-scheduling` and `all_greedy`: synchronous scheduling and greedy
  on-device sampling for every request, as in the integration test.
- `--generation-config vllm` keeps the checkpoint's `generation_config.json`
  (temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.05) out of the
  request defaults.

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
with it. The checkpoint's tokenizer never adds it to plain text, so with
vLLM's default tokenizer mode a `/v1/completions` prompt reaches the model
without it.

The `hunyuan_v1_moe` tokenizer mode loads the same tokenizer with
`add_bos_token=True`, so `/v1/completions`, `/tokenize` and `LLM.generate` on
text start with `<|startoftext|>`. Chat requests are unchanged: vLLM
tokenizes the rendered chat template without special tokens, and the template
already holds the marker. Without the tokenizer mode, write the marker into a
completion prompt yourself: `"prompt": "<|startoftext|>The capital of France is"`.

For questions and instructions, use `/v1/chat/completions`, which applies the
checkpoint's chat template. No test of this folder exercises it.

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
(option 1 in [contrib/README.md](../../README.md)):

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

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only.

## Example Checkpoints

- <https://huggingface.co/tencent/Hunyuan-A13B-Instruct> at revision
  `290ddb9a56ed23c2c83a1c8081533e58925df952`, which the tests and the commands
  above pin (BF16 with an FP32 router weight, 33 safetensors files, 160.8 GB).
  The checkpoint is under the Tencent Hunyuan Community License Agreement, not
  an open-source license: it does not apply in the European Union, the United
  Kingdom or South Korea, a licensee with more than 100 million monthly active
  users needs a separate license from Tencent, and it includes an acceptable
  use policy. Read the checkpoint's `LICENSE` file before you use it.

Other `HunYuanMoEV1ForCausalLM` checkpoints, such as
`tencent/Hunyuan-A13B-Pretrain` and the quantized releases of the family, are
untested. The config (`src/config.py`) and the factory (`src/factory.py`)
refuse:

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
  parallelism) or the expert and shared-MLP intermediate sizes (TP 8 and 16
  pass for this checkpoint);
- an explicit `ep_degree` other than the TP size, data parallelism and
  pipeline parallelism;
- a `max_model_len` above 32768;
- a `max_num_batched_tokens` below `max_model_len` without
  `kv_segment_size_buckets`.

The model raises an error for speculative decoding, and the implementation
has no LoRA support.

## Testing

The integration test serves the model through vLLM on Neuron at TP 16 with
expert parallelism and LNC 2 on one `trn2.48xlarge` and validates its
per-token logits against a HuggingFace reference. It reads the checkpoint
from `HUNYUAN_A13B_CHECKPOINT_PATH` (a local snapshot of the pinned revision,
the directory itself or its `files/` subdirectory); without it, it downloads
the pinned revision from the HuggingFace hub (about 161 GB). The reference
runs on the host CPU, first in FP32 (about 322 GB of host memory) and then in
BF16.

```bash
HUNYUAN_A13B_CHECKPOINT_PATH=/path/to/Hunyuan-A13B-Instruct \
NEURON_LOGICAL_NC_CONFIG=2 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hunyuan_v1_moe/test/integration/test_model.py \
    -v -s --timeout=21600 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1 and batch 4 at a 2048-token model
length; batch 4 runs each prompt in all 4 rows), and two single-sentence
prompts defined in the test file: `"The human genome contains approximately
three billion base pairs of DNA, ..."` and `"The Sahara is the largest hot
desert in the world, ..."`. The reference tokenizer adds the BOS token, so
the prompts are 25 and 28 tokens, the ids that the `hunyuan_v1_moe` tokenizer
mode gives a completion request. Each prompt prefills in one step.

The test validates the raw logits of 16 decoded tokens per prompt against the
HuggingFace FP32 and BF16 references (`multi_prompt_logit_validation`) with
the template's BF16 tolerance map and asserts `result.passed`: every prompt
within the tolerance map and the argmax bound, or an aggregate sigma-ratio of
at most 1.0, or a passing aggregate Bhattacharyya check. The reference is the
`HunYuanMoEV1ForCausalLM` class built into transformers 5.17.0, not the
remote modeling code (written for transformers 4.41) that the checkpoint's
`config.json` names.

The model scores 128,167 ids and the tokenizer has 128,166 entries, so the
test requests the logits of all 128,167 ids (`_full_vocab_generate_fn`) and
turns detokenization off, because id 128166 has no token in the tokenizer.

The test does not need the `pip install`: it registers the factory itself
before it builds the engine, and vLLM's engine-core and worker processes
inherit that registration through the default `fork` start method. The test
stops early when `VLLM_WORKER_MULTIPROC_METHOD` names another method.

Every contrib folder has a `test_model.py`, so collect one model folder per
pytest invocation, or pass `--import-mode=importlib`.

### Optional: unit tests

No Neuron hardware and no checkpoint weights are needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hunyuan_v1_moe/test/unit/ -v --timeout=1800
```

On vLLM Neuron 0.32.0.1.3.0, in the Deep Learning Container under Usage on a
host CPU: 74 passed, 0 failed, 0 skipped.

- `test_factory.py`: the registration contract and the plugin entry point,
  the tokenizer mode, the factory checks listed above, the prefill chunking
  and model length checks, and the parse of the checkpoint's `config.json`
  (as a file, as a dict and through the transformers 5 config class).
- `test_components.py`: the NTK-alpha RoPE against the HuggingFace rotary
  embedding (positions to 32767), the RMSNorm against the HuggingFace RMSNorm
  in BF16 (bit-exact), the expert weight loaders (expert-parallel and
  TP-sharded layouts), the checkpoint mappings against the keys that the
  transformers class writes (6530 at the checkpoint config, the tensor count
  of the checkpoint index), the vocabulary padding and pad-logit mask, and
  the paged KV write.
- `test_tiny_hunyuan_moe_e2e.py`: a 2-layer random-weight checkpoint (8
  experts, top 2, an FP32 router weight, a 257-entry vocabulary) through the
  full vLLM offline pipeline on CPU with the NKI simulator, at TP 2 with and
  without expert parallelism, with the logits of every generated token within
  0.05 of the HF FP32 model (largest absolute error over largest absolute HF
  logit). It includes a 900-token prompt prefilled in two 512-token steps
  through segmented attention, compared with a one-step prefill, and a text
  prompt through the tokenizer mode.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_hunyuan_v1_moe_src`. `test/hunyuan_moe_test_utils.py` holds the
shared helpers (the pinned revision, a copy of the checkpoint's `config.json`
fields, checkpoint resolution, the tiny config and the tiny tokenizer).
`test/conftest.py` puts the `test/` directory on `sys.path`, provides the
`dist_cleanup` fixture, and shuts down the plugin's `MPExecutor` worker pool
when the session ends. This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending: environment, integration results, logit validation
and serve smoke on `trn2.48xlarge`. The CPU unit tests are under Testing.

### Model configuration

The architecture class is `HunYuanMoEV1ForCausalLM` (`src/factory.py`
validates the config and builds `src/model.py`, a BF16 MoE decoder with an
FP32 router, adapted from the plugin's Qwen3 attention and BF16 GPT-OSS MoE
block). The tested configuration is TP 16 with expert parallelism (EP 16) at
LNC 2 on one `trn2.48xlarge`: 2 Q heads, 1 KV head and 4 of the 64 experts per
rank. The serving configuration is a 2048-token model length with a matching
batched-token limit and prefill bucket (one prefill step per prompt,
segmented prefill off), `--max-num-seqs` 1 or 4, prefix caching and async
scheduling off, greedy on-device sampling (`all_greedy`),
`--generation-config vllm` and the `hunyuan_v1_moe` tokenizer mode. The model
registers through the `vllm.general_plugins` entry point, not
`vllm_neuron/model/registry.py`.

### Exceptions

- **One tested setup.** TP 16 with expert parallelism at LNC 2 on one
  `trn2.48xlarge` with vLLM Neuron 0.32.0.1.3.0. TP 2 runs only in the CPU
  unit tests; TP 8, TP 16 without expert parallelism, LNC 1, more than one
  node and Trn3 are untested.
- **Short prompts only.** Accuracy is validated on two prompts of 25 and 28
  tokens with 16 generated tokens each, with the same prompt in every batch
  row. Model lengths other than 2048, up to the 32768 positions of the
  config, are untested on Neuron; the CPU RoPE test checks the tables to
  position 32767.
- **CPU-only paths.** Chunked prefill with segmented prefill and the
  tokenizer mode run only in the CPU unit tests; the integration test feeds
  the token ids that the mode produces.
- **Chat endpoint not tested.** No test exercises the chat template.
- **Offline example not run as written.** The `[4-2048]` integration case
  builds `LLM(...)` with the same parallelism, length, batch, LNC and prefill
  bucket arguments, from a local snapshot of the pinned revision, plus its
  own registration, one decode bucket (`num_seqs_buckets: [4]`) and the logit
  arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- **Not tested:** quantization (a quantized or non-BF16 checkpoint is
  refused), the FP8 KV cache, prefix caching, LoRA, speculative decoding (the
  model raises an error), pipeline and data parallelism (refused), prompt
  embeddings (`inputs_embeds`), non-greedy on-device sampling, sampling
  without on-device sampling, asynchronous scheduling, and a dataset accuracy
  evaluation.
- **No other checkpoint.** Other `HunYuanMoEV1ForCausalLM` checkpoints are
  untested.
