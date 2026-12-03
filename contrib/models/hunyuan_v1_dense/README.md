# HunYuan Dense V1 (Hunyuan-7B-Instruct, Text)

Serve [Hunyuan-7B-Instruct](https://huggingface.co/tencent/Hunyuan-7B-Instruct)
(`HunYuanDenseV1ForCausalLM`), a dense decoder-only chat model with about 7.5B
parameters, with vLLM on AWS Trainium2 through the `vllm-neuron` plugin, in
BF16 with tensor parallelism. The implementation is in `src/`, and
`src/README.md` describes the architecture, the kernels it uses and the status
of each feature.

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
runs in every vLLM process, so `vllm serve` and `LLM(...)` find the model with
no other setup. It registers two things:

- `HunYuanDenseV1ForCausalLM`. vLLM 0.32.0 maps this architecture string to
  its Transformers backend; while this folder is installed, the Neuron
  implementation replaces that mapping.
- The `hunyuan_v1_dense` tokenizer mode (`src/tokenizer.py`), which adds the
  checkpoint's BOS token to plain-text prompts (see "Prompt format" below).

`pip uninstall vllm-neuron-contrib-hunyuan-v1-dense` removes both.

### Serve with the OpenAI-compatible server

These are the flags of the tested serve run:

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

- `--host 127.0.0.1` keeps the server local to the host, on port 8000.
- `--tensor-parallel-size 8` with `"logical_nc_config": 1` puts 4 of the 32
  query heads and 1 of the 8 KV heads on each rank. LNC 1 is the default of
  vLLM Neuron 0.32.0.1.3.0; the key sets it explicitly because a Kubernetes
  Neuron device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.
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
its tokenizer (id 127958), and its chat template puts it there. The
checkpoint's tokenizer never adds it to plain text, so with vLLM's default
tokenizer mode a `/v1/completions` prompt reaches the model without it.

The `hunyuan_v1_dense` tokenizer mode loads the same tokenizer with
`add_bos_token=True`, so `/v1/completions`, `/tokenize` and `LLM.generate` on
text start with `<|startoftext|>`. Chat requests are unchanged: vLLM
tokenizes the rendered chat template without special tokens, and the template
already holds the marker. Without the tokenizer mode, write the marker into a
completion prompt yourself: `"prompt": "<|startoftext|>The capital of France is"`.

For questions and instructions, use the chat endpoint. The model can reason
before it answers, so leave room in `max_tokens`:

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
(option 1 in [contrib/README.md](../../README.md)):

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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

## Example Checkpoints

- <https://huggingface.co/tencent/Hunyuan-7B-Instruct> at revision
  `6fd6ecb05e76589bc43b79f49e3619445c6b4593`, which the tests and the commands
  above pin (BF16, about 15 GB). The checkpoint is under the Tencent Hunyuan
  Community License Agreement, not an open-source license: it does not apply
  in the European Union, the United Kingdom or South Korea, and a licensee
  with more than 100 million monthly active users needs a separate license
  from Tencent, and it includes an acceptable use policy. Read the
  checkpoint's `LICENSE` file before you use it.

Other `HunYuanDenseV1ForCausalLM` checkpoints, such as
`tencent/Hunyuan-7B-Pretrain` and the other sizes of the family, are untested.
The factory (`src/factory.py`) refuses, with a `ValueError`:

- a checkpoint dtype other than BF16;
- cross-layer attention (`use_cla: true`);
- a checkpoint without the QK-norm (`use_qk_norm: false`);
- a bias on the attention or the MLP projections (`attention_bias`,
  `mlp_bias`);
- a RoPE type other than `default` or `dynamic`, or a `dynamic` RoPE without
  an `alpha` value.

The model refuses a TP size that does not divide the 32 query heads, the 8 KV
heads (or a multiple of them) and the 14336 MLP columns, and it refuses
`inputs_embeds`.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 on one `trn2.48xlarge`. It reads the checkpoint from
`HUNYUAN_7B_CHECKPOINT_PATH` (a local snapshot of the pinned revision, the
directory itself or its `files/` subdirectory); without it, it downloads the
pinned revision from the HuggingFace hub.

```bash
HUNYUAN_7B_CHECKPOINT_PATH=/path/to/Hunyuan-7B-Instruct VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hunyuan_v1_dense/test/integration/test_model.py \
    -v -s --timeout=14400 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1 and batch 4, each prompt in all 4 rows,
at a 2048-token model length), and two prompts, `"The color of the sky is"`
and `"A short summary of the history of the printing press:"` (7 and 12 tokens
with the BOS token that the `hunyuan_v1_dense` tokenizer mode adds). It
validates the raw logits of 16 decoded tokens per prompt against the
HuggingFace FP32 and BF16 references (`multi_prompt_logit_validation`) with
the template's BF16 tolerance map and asserts `result.passed`.

The model scores 128,167 ids and the tokenizer has 128,166 entries, so the
test requests the logits of all 128,167 ids (`_full_vocab_generate_fn`) and
turns detokenization off, because id 128166 has no token in the tokenizer.

The test does not need the `pip install`: it registers the factory itself,
which reaches vLLM's processes only through `fork`, so it stops early when
`VLLM_WORKER_MULTIPROC_METHOD` names another method.

Every contrib folder has a `test_model.py`, so collect one model folder per
pytest invocation, or pass `--import-mode=importlib`.

### Optional: unit tests

No Neuron hardware is needed. Without `HUNYUAN_7B_CHECKPOINT_PATH`, the two
full-checkpoint loading cases skip.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hunyuan_v1_dense/test/unit/ -v --timeout=1800
```

- `test_factory.py`: the registration contract and the plugin entry point,
  the tokenizer mode, the factory checks listed above, the config parse of
  both RoPE layouts, the NTK-alpha RoPE against the HuggingFace rotary
  embedding (positions to 32767), the vocabulary padding and pad-logit mask,
  the paged KV write and the checkpoint mappings.
- `test_tiny_hunyuan_e2e.py`: a 2-layer random-weight checkpoint (257-entry
  vocabulary) through vLLM's offline pipeline on CPU with the NKI simulator,
  at TP 2 and TP 1, including a 900-token prompt prefilled in two 512-token
  steps through segmented attention (compared with a one-step prefill and the
  HuggingFace FP32 model) and a text prompt through the tokenizer mode.
- `test_loading.py`: all 32 layers of the real checkpoint loaded at TP 1 and
  TP 8 on CPU, with every rank's shards compared with the safetensors files.

The tests load `src/` by file location through `test/_local_src.py` (module
name `contrib_hunyuan_v1_dense_src`). `test/hunyuan_test_utils.py` holds the
pinned revision, checkpoint resolution and the tiny tokenizer, and
`test/conftest.py` the `sys.path` setup and the shared fixtures. This folder
has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `tencent/Hunyuan-7B-Instruct` at revision
`6fd6ecb05e76589bc43b79f49e3619445c6b4593`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `HUNYUAN_7B_CHECKPOINT_PATH` set | 50 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, batch 1, model length 2,048, 2 prompts × 16 generated tokens | PASSED (per-prompt: 2/2 prompts) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (per-prompt: 2/2 prompts) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/hunyuan_v1_dense` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, `/v1/completions` with a 1,728-token prompt (one prefill step), `max_tokens` 256, `temperature` 0, `ignore_eos` | Passed: 1,728 prompt tokens, 256 completion tokens (1,984 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0072 at token 6 | 0.0142 at token 3 | 0.0203 at token 4 | 0.0209 at token 4 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0104 at token 9 | 0.0119 at token 7 | 0.0143 at token 2 | 0.0163 at token 7 | 0.0625 (one divergence, at token 3) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0131 at token 6 | 0.0149 at token 2 | 0.0162 at token 3 | 0.0195 at token 3 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0132 at token 2 | 0.0132 at token 2 | 0.0159 at token 7 | 0.0155 at token 2 | 0.0625 at token 3 and 0.0000 at token 9, in each of the 4 rows |

Against the CPU BF16 reference (token is the generated token, from 0), both
cases pass on the per-prompt two-way check (2/2 prompts); the aggregate
σ-ratio is 0.9320 (`[1-2048]`) and 0.9544 (`[4-2048]`) against 1.0,
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2, and `agg_bc` is FAIL in both.
At generated token 3 of prompt 2, Neuron's greedy token is not the CPU BF16
argmax: the gap in Neuron's logits is 0.0625, within 1 BF16 ULP, and in
`[1-2048]` the Neuron token there is the FP32 token.

#### Serve smoke

| Prompt (`/v1/completions`, `temperature` 0, `max_tokens` 32) | First 60 characters of the completion |
|---|---|
| `The capital of France is` | `' Paris,ink. The capital of France is Paris,ink. The capital '` |
| `1, 2, 3, 4, 5,` | `' ink>\nOkay, the user provided the numbers 1, 2, 3, 4, 5. I n'` |
| `def fibonacci(n):` | `' \n   ink>\nOkay, I need to write aink the fibonacci function.'` |

The long-prompt smoke checks only the token counts and the finish reason.

### Model configuration

The architecture class is `HunYuanDenseV1ForCausalLM` (`src/factory.py`
validates the config and builds `src/model.py`, a dense BF16 decoder adapted
from the plugin's Qwen3 model). Every Neuron run used TP 8 at LNC 1 (4 Q heads
and 1 KV head per rank), batch 1 or 4, and the serving settings under Usage: a
2048-token model length with one prefill step per prompt, prefix caching and
async scheduling off, `all_greedy` sampling and the `hunyuan_v1_dense`
tokenizer mode.

### Exceptions

- **Untested setups:** TP other than 8 on Neuron (TP 1 and 2 run only in the
  CPU unit tests), LNC 2, more than one node, Trn3, other vLLM Neuron versions.
- **Lengths:** logits are validated only on prompts of 7 and 12 tokens; model
  lengths other than 2048, up to the config's 32768 positions, are untested.
- **Not supported:** quantization (the factory refuses a non-BF16 checkpoint),
  LoRA and pipeline parallelism.
- **Not tested:** the FP8 KV cache, prefix caching, chunked or segmented prefill
  (CPU tests only), speculative decoding, async scheduling, non-greedy sampling.
- **`ink` fragments:** the tokenizer splits `<think>` into `<th`, `ink`, `>` (ids
  14023, 771, 29); transformers, the only reference, also generates token 771.
- **Not run:** `/v1/chat/completions`, other checkpoints, the `LLM(...)` example
  as written, and a dataset accuracy evaluation.
