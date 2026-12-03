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

- `--host 127.0.0.1` keeps the server local to the host; it listens on port
  8000.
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
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from
`HUNYUAN_7B_CHECKPOINT_PATH` (a local snapshot of the pinned revision, the
directory itself or its `files/` subdirectory); without it, it downloads the
pinned revision from the HuggingFace hub.

```bash
HUNYUAN_7B_CHECKPOINT_PATH=/path/to/Hunyuan-7B-Instruct VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hunyuan_v1_dense/test/integration/test_model.py \
    -v -s --timeout=14400 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1 and batch 4 at a 2048-token model
length; batch 4 runs each prompt in all 4 rows), and two prompts:
`"The color of the sky is"` and
`"A short summary of the history of the printing press:"`. The reference
tokenizer adds the BOS token, so the prompts are 7 and 12 tokens, the ids that
the `hunyuan_v1_dense` tokenizer mode gives a completion request. The test
validates the raw logits of 16 decoded tokens per prompt against the
HuggingFace FP32 and BF16 references (`multi_prompt_logit_validation`) with
the template's BF16 tolerance map and asserts `result.passed`.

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
- `test_tiny_hunyuan_e2e.py`: a 2-layer random-weight checkpoint with a
  257-entry vocabulary through the full vLLM offline pipeline on CPU with the
  NKI simulator, at TP 2 and TP 1. It includes a 900-token prompt prefilled in
  two 512-token steps through segmented attention, compared with a one-step
  prefill and the HuggingFace FP32 model, and a text prompt through the
  tokenizer mode.
- `test_loading.py`: a load of all 32 layers of the real checkpoint at TP 1
  and TP 8 on CPU, which compares every rank's shards with the safetensors
  files.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_hunyuan_v1_dense_src`. `test/hunyuan_test_utils.py` holds the shared
helpers (the pinned revision, checkpoint resolution and the tiny tokenizer).
`test/conftest.py` puts the `test/` directory on `sys.path`, provides the
`dist_cleanup` fixture, and shuts down the plugin's `MPExecutor` worker pool
when the session ends. This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `tencent/Hunyuan-7B-Instruct` at revision
`6fd6ecb05e76589bc43b79f49e3619445c6b4593`. The instance environment had
`NEURON_LOGICAL_NC_CONFIG=2`; `"logical_nc_config": 1` overrode it, and every
worker logs LNC 1, 12.00 GiB of HBM per logical NeuronCore and 1.87 GiB of
model weights per rank. vLLM reports a KV cache of 217,024 tokens.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `HUNYUAN_7B_CHECKPOINT_PATH` set | 50 passed, 0 failed, 0 skipped (114.43 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, batch 1, model length 2,048 | PASSED (114.767 s) |
| `test_model_accuracy[4-2048]` | TP 8, LNC 1, batch 4, model length 2,048 | PASSED (122.281 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/hunyuan_v1_dense` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, `/v1/completions` with a 1,728-token prompt, `max_tokens` 256, `temperature` 0, `ignore_eos` | Passed: 1,728 prompt tokens, 256 completion tokens, `finish_reason` `length`, 2.9 s |

The long-prompt smoke checks only the token counts and the finish reason. The
prompt prefills in one step, and prompt and completion fill 1,984 of the
2,048 positions.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0072 at token 6 | 0.0142 at token 3 | 0.0203 at token 4 | 0.0209 at token 4 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0104 at token 9 | 0.0119 at token 7 | 0.0143 at token 2 | 0.0163 at token 7 | 0.0625 (one divergence, at token 3) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0131 at token 6 | 0.0149 at token 2 | 0.0162 at token 3 | 0.0195 at token 3 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0132 at token 2 | 0.0132 at token 2 | 0.0159 at token 7 | 0.0155 at token 2 | 0.0625 at token 3 and 0.0000 at token 9, in each of the 4 rows |

Neuron against the CPU BF16 reference, 16 generated tokens per prompt (token
0 is the first). Both cases pass on the per-prompt check: 2/2 prompts within
every bound. At generated token 3 of prompt 2, Neuron's greedy token is not
the CPU BF16 argmax; the gap in Neuron's logits is 0.0625, within 1 BF16 ULP,
and in `[1-2048]` the Neuron token there is the FP32 token. In `[4-2048]`
prompt 2 also diverges at token 9, where the two tokens tie (gap 0.0000), and
the validator re-prompts it along the FP32 tokens.

The aggregate σ-ratio is 0.9320 in `[1-2048]` and 0.9544 in `[4-2048]`
(≤ 1.0). `agg_bc` is FAIL in both (lowest cross-prompt Bhattacharyya
coefficient 0.9384 and 0.9445, at generated token 1); the test does not assert
it.

Error against the FP32 reference, max over the 16 generated tokens (batch row
0 for `[4-2048]`):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0156 (token 3) | 0.0131 (token 5) | 0.84x | 0.0108 (token 15) | 0.0093 (token 15) | 0.86x |
| `[1-2048]` | 2/2 | 0.0126 (token 3) | 0.0120 (token 14) | 0.95x | 0.0106 (token 3) | 0.0102 (token 14) | 0.96x |
| `[4-2048]` | 1/2 | 0.0156 (token 3) | 0.0187 (token 2) | 1.20x | 0.0108 (token 15) | 0.0132 (token 2) | 1.22x |
| `[4-2048]` | 2/2 | 0.0126 (token 3) | 0.0131 (token 14) | 1.04x | 0.0106 (token 3) | 0.0099 (token 5) | 0.93x |

`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both cases. Per token, the
one value above 1.5x the CPU BF16 error is token 2 of prompt 1 in `[4-2048]`:
4.00x in L-inf (0.0187 against 0.0047) and 3.02x in L2 (0.0132 against
0.0044). The informational per-token checks are therefore 1/2 in
`[4-2048]` at 1.5x and 2.0x (2/2 in `[1-2048]`), and `agg_linf_1.2x`,
`agg_linf_1.5x`, `agg_l2_1.2x` and `agg_l2_1.5x` are FAIL in `[4-2048]` and
PASS in `[1-2048]`. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt.
The server counted 6, 15 and 5 prompt tokens, which include the BOS token that
the tokenizer mode adds. A batched request with all three prompts at
`max_tokens` 16 returned a prefix of the same text for each.

| Prompt | Start of the completion (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris,ink. The capital of France is Paris,ink. The capital '` |
| `1, 2, 3, 4, 5,` | `' ink>\nOkay, the user provided the numbers 1, 2, 3, 4, 5. I n'` |
| `def fibonacci(n):` | `' \n   ink>\nOkay, I need to write aink the fibonacci function.'` |

The `ink` fragments come from the model's reasoning tag: the checkpoint's
tokenizer splits `<think>` into `<th`, `ink` and `>` (ids 14023, 771 and 29).
The CPU FP32 HuggingFace reference (transformers 5.17.0) also generates token
771 for both logit-test prompts (`' blue.ink.ink()_()_()_()_()_()'`), so the
fragment is not specific to Neuron.

### Model configuration

The architecture class is `HunYuanDenseV1ForCausalLM` (`src/factory.py`
validates the config and builds `src/model.py`, a dense BF16 decoder adapted
from the plugin's Qwen3 model). Every Neuron run used TP 8 at LNC 1, with 4
Q heads and 1 KV head per rank. The tested serving configuration is a
2048-token model length with a matching batched-token limit (one prefill step
per prompt, segmented prefill off), `--max-num-seqs` 1 or 4, prefix caching
and async scheduling off, greedy on-device sampling (`all_greedy`) and the
`hunyuan_v1_dense` tokenizer mode.

### Exceptions

- **One tested setup.** TP 8 at LNC 1 on one `trn2.48xlarge` with vLLM Neuron
  0.32.0.1.3.0. TP 1 and TP 2 run only in the CPU unit tests; other TP sizes,
  LNC 2, more than one node and Trn3 are untested.
- **Short prompts only.** Accuracy is validated on two prompts of 7 and 12
  tokens with 16 generated tokens each, with the same prompt in every batch
  row. The long-prompt smoke does not check the logits or the text. Model
  lengths other than 2048, up to the 32768 positions of the config, are
  untested on Neuron.
- **CPU-only paths.** Chunked prefill with segmented prefill runs only in the
  CPU unit tests.
- **Chat endpoint not tested.** No test exercises the chat template.
- **One reference implementation.** The logit test compares Neuron with the
  transformers implementation only; both produce the `ink` fragment described
  under Serve smoke.
- **Offline example not run as written.** The `[4-2048]` integration case
  builds `LLM(...)` with the same parallelism, length, batch, LNC and prefill
  bucket arguments, plus its logit-capture settings and its own registration.
- **Not tested:** quantization (a non-BF16 checkpoint is refused), the FP8 KV
  cache, prefix caching, LoRA, speculative decoding, pipeline parallelism,
  non-greedy sampling, sampling without on-device sampling, asynchronous
  scheduling, and a dataset accuracy evaluation.
