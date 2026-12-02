# HunYuan Dense V1 (Hunyuan-7B-Instruct, Text)

[Hunyuan-7B-Instruct](https://huggingface.co/tencent/Hunyuan-7B-Instruct)
(`HunYuanDenseV1ForCausalLM`) is a dense decoder-only chat model with about
7.5B parameters: 32 layers, hidden size 4096, grouped-query attention with 32
query and 8 KV heads of size 128 and a per-head QK-norm that runs after RoPE,
dynamic NTK-alpha RoPE (theta 10,000, alpha 1,000, 32768 positions), a SiLU
gated MLP of size 14336, RMSNorm and a 128,167-entry vocabulary with the LM
head tied to the embedding.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. `src/README.md` describes the
implementation, the kernels it uses and the status of each feature.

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
pip install -e contrib/models/hunyuan_v1_dense
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
runs in every vLLM process (the front end, the engine core and each Neuron
worker), so `vllm serve` and `LLM(...)` find the model with no other setup. It
registers two things:

- `HunYuanDenseV1ForCausalLM`. vLLM 0.32.0 maps this architecture string to
  its Transformers backend. While this folder is installed, the Neuron
  implementation replaces that mapping for every checkpoint with this
  architecture string.
- The `hunyuan_v1_dense` tokenizer mode (`src/tokenizer.py`), which adds the
  checkpoint's BOS token to plain-text prompts (see "Prompt format" below).
  vLLM uses it only when `--tokenizer-mode hunyuan_v1_dense` (or
  `tokenizer_mode=` in `LLM(...)`) selects it.

`pip uninstall vllm-neuron-contrib-hunyuan-v1-dense` removes both.

The Neuron implementation accepts less than vLLM's Transformers backend: BF16
checkpoints only, no cross-layer attention (`use_cla`), the QK-norm on, no
attention or MLP bias, the `default` or the `dynamic` (NTK-alpha) RoPE type,
no `inputs_embeds`, and TP sizes that divide the 32 query heads, the 8 KV
heads (or a multiple of them) and the 14336 MLP columns. The factory and the
model raise a `ValueError` for any other of these settings (see Example
Checkpoints). The implementation has no code for LoRA or pipeline
parallelism.

### Serve with the OpenAI-compatible server

This configuration has the model length, the prefill step, the prefill
bucket and the LNC of the integration test (a 2048-token model length):

```bash
vllm serve tencent/Hunyuan-7B-Instruct \
    --revision 6fd6ecb05e76589bc43b79f49e3619445c6b4593 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --tokenizer-mode hunyuan_v1_dense \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--tensor-parallel-size 8` with `"logical_nc_config": 1`: each rank holds 4
  of the 32 query heads and 1 of the 8 KV heads. At LNC 1 a `trn2.48xlarge`
  has 128 logical NeuronCores, and TP 8 uses 8 of them (8 physical
  NeuronCores, 12 GiB of HBM per rank). The BF16 weights are about 2 GB per
  rank. LNC 1 is the default of vLLM Neuron 0.32.0.1.3.0; the key sets it
  explicitly, because a Kubernetes Neuron device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-model-len 2048` is the model length of the integration test. It is
  below the 32768 positions of the config, so `VLLM_ALLOW_LONG_MAX_MODEL_LEN`
  is not needed. Model lengths other than 2048 are untested.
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
  request. The server reads the checkpoint's `generation_config.json`
  (temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.05) as request
  defaults; the greedy on-device sampler uses none of them.
- `--tokenizer-mode hunyuan_v1_dense` adds the BOS token to plain-text
  prompts (next section).

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "tencent/Hunyuan-7B-Instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

#### Prompt format

Hunyuan-7B-Instruct starts a sequence with `<|startoftext|>`, the BOS token of
its tokenizer (id 127958), and its chat template opens every user turn with
it. The checkpoint's tokenizer never adds the BOS token itself, so with vLLM's
default tokenizer mode a plain-text `/v1/completions` prompt reaches the model
without it. On such a prompt the checkpoint tends to repeat one token or a
short string.

The `hunyuan_v1_dense` tokenizer mode loads the same tokenizer with
`add_bos_token=True`, so every prompt that vLLM tokenizes with special tokens
starts with `<|startoftext|>`: `/v1/completions` and `/tokenize` requests
(their `add_special_tokens` defaults to true in vLLM 0.32.0) and
`LLM.generate` on text. Chat requests are unchanged, because vLLM tokenizes
the rendered chat template without special tokens (`add_special_tokens`
defaults to false for `/v1/chat/completions`) and the template already holds
the marker. Without the tokenizer mode, write the marker into a completion
prompt yourself: `"prompt": "<|startoftext|>The capital of France is"`.

For questions and instructions, use the chat endpoint, which applies the chat
template. The model can reason before it answers, so leave room in
`max_tokens`:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "tencent/Hunyuan-7B-Instruct",
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
        "max_tokens": 256
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/hunyuan_v1_dense),
# the plugin entry point registers HunYuanDenseV1ForCausalLM and the
# hunyuan_v1_dense tokenizer mode in every vLLM process.
llm = LLM(
    model="tencent/Hunyuan-7B-Instruct",
    revision="6fd6ecb05e76589bc43b79f49e3619445c6b4593",
    tokenizer_mode="hunyuan_v1_dense",
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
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

# Your copy of contrib/models/hunyuan_v1_dense/src/, under the name you gave it.
from your_package.factory import HunYuanDenseV1ForCausalLM
from your_package.tokenizer import register_tokenizer_mode

ModelRegistry.register_model("HunYuanDenseV1ForCausalLM", HunYuanDenseV1ForCausalLM)
register_tokenizer_mode()  # for tokenizer_mode="hunyuan_v1_dense"
```

That registration reaches vLLM's engine-core and worker processes only through
the default `fork` start method. With `VLLM_WORKER_MULTIPROC_METHOD=spawn`,
install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_hunyuan_e2e.py`). The
`VLLM_NEURON_*` environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)      | 2.33 and earlier |
| ---------------------- | ------------------------------------ | ---------------- |
| Trn3                   | Not tested                           | Not tested       |
| Trn2                   | Device results pending (TP 8, LNC 1) | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/tencent/Hunyuan-7B-Instruct> at revision
  `6fd6ecb05e76589bc43b79f49e3619445c6b4593`, the revision that the tests and
  the commands above pin (BF16, four safetensors files, about 15 GB). The
  checkpoint is under the Tencent Hunyuan Community License Agreement, not an
  open-source license: it does not apply in the European Union, the United
  Kingdom or South Korea, it requires a separate license from Tencent for a
  licensee with more than 100 million monthly active users, and it includes an
  acceptable use policy. Read the `LICENSE` file of the checkpoint before you
  use it.

Other `HunYuanDenseV1ForCausalLM` checkpoints are untested, among them
`tencent/Hunyuan-7B-Pretrain` (the base model of this checkpoint) and the
other sizes of the family. Check them against the list below.

The factory (`src/factory.py`) refuses, with a `ValueError`:

- a checkpoint dtype other than BF16;
- cross-layer attention (`use_cla: true`);
- a checkpoint without the QK-norm (`use_qk_norm: false`);
- a bias on the attention or the MLP projections (`attention_bias`,
  `mlp_bias`);
- a RoPE type other than `default` or `dynamic`, or a `dynamic` RoPE without
  an `alpha` value;
- a `max_num_batched_tokens` below `max_model_len` without
  `kv_segment_size_buckets`.

The model refuses a TP size that does not divide the 32 query heads, the 8 KV
heads (or a multiple of them) and the 14336 MLP columns, and it refuses
`inputs_embeds`.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from
`HUNYUAN_7B_CHECKPOINT_PATH` (a local snapshot of the pinned revision, the
directory itself or its `files/` subdirectory). Without it, it downloads the
pinned revision from the HuggingFace hub (about 15 GB).

```bash
HUNYUAN_7B_CHECKPOINT_PATH=/path/to/Hunyuan-7B-Instruct VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hunyuan_v1_dense/test/integration/test_model.py \
    -v -s --timeout=14400 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]`: batch 1 and batch 4 (each prompt in 4
sequences) at a 2048-token model length. It has two short prompts, defined in
the test file: `"The color of the sky is"` and
`"A short summary of the history of the printing press:"`. The reference
tokenizer is loaded with `add_bos_token=True`, so both prompts start with
`<|startoftext|>` (7 and 12 tokens), the token ids that the
`hunyuan_v1_dense` tokenizer mode gives a `/v1/completions` request. The
engine gets these token ids directly, so the test does not run the tokenizer
mode itself; the CPU unit tests do. Each prompt prefills in one step
(`max_num_batched_tokens` 2048, segmented prefill off).

The test validates the raw logits of 16 decoded tokens per prompt against the
HuggingFace reference (`multi_prompt_logit_validation`, three-way: FP32 HF,
BF16 HF and Neuron) with the template's BF16 tolerance map: top-K bounds 0.03
(K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09 (all), each with an atol of 1e-5.
It asserts only `result.passed`, which is true when every prompt passes the
two-way check against the tolerance map and the argmax bound, or when the
aggregate sigma-ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes.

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

No Neuron hardware:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hunyuan_v1_dense/test/unit/ -v --timeout=1800
```

On vLLM Neuron 0.32.0.1.3.0, in the Deep Learning Container under Usage on a
host CPU without `HUNYUAN_7B_CHECKPOINT_PATH`: 48 passed, 0 failed, 2 skipped
(the two full-checkpoint loading cases of `test_loading.py`).

- `test_factory.py` (no checkpoint): the registration contract (the factory
  that `src/` exports passes vLLM's model-protocol checks, and the
  `pyproject.toml` entry point registers it), the `hunyuan_v1_dense`
  tokenizer mode (the plugin registers it with vLLM's tokenizer and renderer
  registries, and it adds the BOS token only when special tokens are
  requested), the factory checks of the list above, the prefill chunking
  check, the config parse of both RoPE layouts (`rope_scaling` and the
  transformers 5 `rope_parameters`), the NTK-alpha RoPE against the
  HuggingFace rotary embedding (positions to 32767), the vocabulary padding
  and the pad-logit mask, the paged KV write (each head to its slot, padding
  slots of -1 to the null block), the shipped KV-cache and RoPE helpers that
  `src/` imports, and the checkpoint mappings.
- `test_tiny_hunyuan_e2e.py` (no checkpoint): writes a 2-layer random-weight
  checkpoint with an odd vocabulary (257) and runs the full vLLM offline
  pipeline on CPU with the NKI simulator on (`NKI_SIMULATOR=1`): at TP 2 and
  TP 1 with 8 greedy tokens; at TP 2 a 900-token prompt prefilled in two
  512-token steps through segmented attention, and the same prompt in one
  step, each with the logits of the first generated token within 0.05 of the
  HF FP32 model (the largest absolute error divided by the largest absolute
  HF logit); and at TP 2 a text prompt through
  `tokenizer_mode="hunyuan_v1_dense"`, which reaches the engine with the BOS
  token first.
- `test_loading.py`: the transport of the load report from the workers, and
  (with `HUNYUAN_7B_CHECKPOINT_PATH`, skipped otherwise) a load of all 32
  layers of the real checkpoint at TP 1 and TP 8 on CPU, which compares the
  embedding, LM-head, norm, QKV, O and MLP shards of every rank with the
  safetensors files.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_hunyuan_v1_dense_src`, so no test needs the repository root on
`sys.path` or the folder installed. `test/hunyuan_test_utils.py` holds the
shared helpers (the pinned revision, checkpoint resolution and the tiny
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
| Architecture class | `HunYuanDenseV1ForCausalLM` (the `architectures` field of the checkpoint) |
| Implementation | Dense decoder, BF16, adapted from the plugin's Qwen3 model |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (4 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test prompts have 7 and 12 tokens (with the BOS token), plus 16 generated tokens; longer contexts are untested |
| Prefill | One step per prompt (segmented prefill off) |
| Sampling | Greedy on-device sampling (`all_greedy`) |
| Tokenizer | `--tokenizer-mode hunyuan_v1_dense` (adds the BOS token to plain-text prompts) |
| Registration | `pip install -e contrib/models/hunyuan_v1_dense` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, `--tokenizer-mode hunyuan_v1_dense`, and `logical_nc_config`, `on_device_sampling_config` and `num_batched_tokens_buckets` in `--additional-config` |

### Exceptions

- Only TP 8 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  sizes (TP 1 and TP 2 run only in the CPU unit tests), LNC 2 and more than
  one node are untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Accuracy of prompts longer than the two short prompts of the integration
  test (7 and 12 tokens, each with 16 generated tokens) is untested. Model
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
  registration, one decode bucket (`num_seqs_buckets: [4]`), the logit
  arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`) and
  `generation_config="vllm"`.
- Not tested: quantization (a non-BF16 checkpoint is refused), the FP8 KV
  cache, prefix caching, LoRA, speculative decoding, pipeline parallelism,
  non-greedy on-device sampling, sampling without on-device sampling,
  asynchronous scheduling, and a dataset accuracy evaluation.
- Other `HunYuanDenseV1ForCausalLM` checkpoints are untested.
