# Contrib Model: Qwen3.8-Flash-Next and Qwen4-35B-A3B (qwen4_exp)

This folder serves two checkpoints of one architecture with vLLM on AWS Trainium through the `vllm-neuron` plugin:

| Checkpoint | `model_type` | Architecture |
|---|---|---|
| `Qwen/Qwen3.8-Flash-Next-FP8` | `qwen4_exp` | `Qwen4ExpForConditionalGeneration` |
| `Qwen/Qwen4-35B-A3B-FP8` | `qwen4_moe` | `Qwen4MoeForConditionalGeneration` |

The package serves the text path of each checkpoint. The MTP draft model of both checkpoints is `Qwen4ExpMTP`.

> **Note:** Contrib models are community contributions. They can have less testing or less performance
> optimization than the officially-supported models under `vllm_neuron/model/`. The compatibility matrix
> below records what was tested.

## Model description

Both checkpoints are hybrid-attention Mixture-of-Experts models with the same structure. Only the sizes are
different. The package reads every size from the checkpoint config, so one model implementation serves both.

| Property | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| Layers | 48 = 12 x (3 gated DeltaNet layers + 1 gated full-attention layer) | 40 = 10 x (3 + 1) |
| Hidden size | 2,560 | 2,048 |
| Gated DeltaNet | 16 key heads, 48 value heads, head dim 128 | 16 key heads, 32 value heads, head dim 128 |
| Gated full attention | 24 query heads, 2 KV heads, head dim 256 | 16 query heads, 2 KV heads, head dim 256 |
| MoE | 512 routed experts (top 10) and a shared expert | 256 routed experts (top 8) and a shared expert |
| Residual | 4-stream hyper-connection residual | 4-stream hyper-connection residual |
| Per-layer embedding (PLE) | Hashed n-gram embeddings with a short convolution | The same |
| MTP | 1 MTP layer (the speculative-decoding draft) | 1 MTP layer |
| Vocabulary | 248,320 | 248,320 |

The gated DeltaNet layers use a conv kernel of 4 and a sigmoid output gate. The full-attention layers use partial
RoPE (25 % of the head dim), a sigmoid output gate and a block indexer. The shared expert has a sigmoid gate.

The block indexer selects 4-token blocks of context. With a context of at most 2,051 tokens, the selection is the
full causal window. Thus, at `max_model_len` 2,048 the model runs exact dense causal attention.

The recurrent states (DeltaNet, convolution and n-gram states) are not paged KV. They are pages of the vLLM hybrid
(mamba) state cache, one set for each request. The package runs on Model Runner V2.

The image and video inputs of the checkpoints are not supported. The package does not load the vision tower.

The file `src/qwen4_exp_neuron/MODEL_CARD.md` describes the module structure.

## Usage

### Install

Install `vllm-neuron` in your Neuron environment. See the top-level `README.md` for the installation steps. Then
install this package from the repository root:

```bash
pip install -e contrib/models/qwen4_exp
```

The package has a `vllm.general_plugins` entry point. vLLM calls it in each process, so the architectures are
registered for `vllm serve` and for the offline `LLM(...)` API. You do not need a `ModelRegistry.register_model`
call.

At registration, the package checks the vllm-neuron objects that it changes (see
[Runtime changes to vllm-neuron](#runtime-changes-to-vllm-neuron-that-this-package-applies)). If an object is
missing or has a different signature, the registration stops with a `RuntimeError` that names the object and the
expected vllm-neuron version (0.32.0.1.4.0).

### Primary configuration

The primary configuration of both checkpoints is TP=8 on Trn2, with MTP (2 draft tokens):

| Setting | Value |
|---|---|
| `--tensor-parallel-size` | 8 |
| `--max-model-len` | 2,048 |
| `--max-num-batched-tokens` | 2,048 |
| `--max-num-seqs` | 8 |
| `--speculative-config` | `{"method": "mtp", "num_speculative_tokens": 2}` |
| Scheduling | `--async-scheduling` |
| Prefix caching | Off (`--no-enable-prefix-caching`) |
| Prefill buckets | `num_batched_tokens_buckets` [128, 256, 512, 1024, 2048] |
| `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION` | 0.07 (the KV cache share of free HBM, see [Known limits](#known-limits)) |
| `NEURON_RT_IO_RING_CACHE_SIZE` | 4 |
| `VLLM_NEURON_SHM_READER_BUSY_LOOP_S` | 0.02 |

The model needs no model-specific environment variables in this configuration.

Use only the prefill buckets of this table (or a subset of them). Other bucket sizes, for example 1,536 or 1,792
tokens, are not supported: the blockwise MoE mapping of vllm-neuron does not compile for them (measured with
vllm-neuron 0.32.0.1.3.0).

### Serve Qwen3.8-Flash-Next with the OpenAI-compatible server

```bash
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.07
export NEURON_RT_IO_RING_CACHE_SIZE=4
export VLLM_NEURON_SHM_READER_BUSY_LOOP_S=0.02

vllm serve Qwen/Qwen3.8-Flash-Next-FP8 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 8 \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}' \
    --async-scheduling \
    --no-enable-prefix-caching \
    --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [128, 256, 512, 1024, 2048]}}'
```

The first start compiles every graph. This takes a long time. Later starts use the compile cache.

Then send a request:

```bash
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen3.8-Flash-Next-FP8",
        "prompt": "Q: What is the capital of France?\n\nA: <think>\n\n</think>\n\n",
        "max_tokens": 32,
        "temperature": 0
    }'
```

The checkpoint is a thinking model. The completions API does not apply the chat template. To disable thinking, put
a closed think block at the end of the prompt, as in the example. The chat completions API applies the chat
template of the checkpoint.

### Offline inference with the Python API

Set the three environment variables of the serve example before you start Python.

```python
from vllm import LLM, SamplingParams

# The package entry point registers the architecture. No register call is necessary.
llm = LLM(
    model="Qwen/Qwen3.8-Flash-Next-FP8",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=8,
    speculative_config={"method": "mtp", "num_speculative_tokens": 2},
    async_scheduling=True,
    enable_prefix_caching=False,
    additional_config={"neuron_config": {"num_batched_tokens_buckets": [128, 256, 512, 1024, 2048]}},
)

prompt = "Q: What is the capital of France?\n\nA: <think>\n\n</think>\n\n"
sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate([prompt], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

### Serve Qwen4-35B-A3B

Use the primary configuration and the same three environment variables, with two more options:

- `--trust-remote-code`: the tokenizer of the checkpoint (`Qwen4Tokenizer`) is remote code.
- `--chat-template <checkpoint>/tokenizer-compat/chat_template.jinja`: vLLM's chat endpoint needs a chat template.
  The `Qwen4Tokenizer` does not use the template text: it renders the chat itself. The option only lets the chat
  endpoint start.

```bash
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir /models/Qwen4-35B-A3B-FP8

vllm serve /models/Qwen4-35B-A3B-FP8 \
    --trust-remote-code \
    --chat-template /models/Qwen4-35B-A3B-FP8/tokenizer-compat/chat_template.jinja \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 8 \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}' \
    --async-scheduling \
    --no-enable-prefix-caching \
    --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [128, 256, 512, 1024, 2048]}}'
```

Always set `--max-model-len`. The config has `max_position_embeddings` 1,048,576.

To disable thinking, use the chat completions API and send `"chat_template_kwargs": {"enable_thinking": false}`.
The tokenizer then adds the system turn "Reasoning effort is set to off." and an empty think block:

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "/models/Qwen4-35B-A3B-FP8",
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
        "chat_template_kwargs": {"enable_thinking": false},
        "max_tokens": 32,
        "temperature": 0
    }'
```

Do not use a think block in a completions prompt for this checkpoint. The text gives the think tokens, but the
prompt is not in the format that the model was trained on (no chat turns and no reasoning-effort system turn).

## Tested scope

| Item | Scope |
|---|---|
| Tensor parallelism | TP=8 only. TP=16 and TP=32 are not supported in this version. TP=4 is not supported. |
| Context | `max_model_len` 2,048 (primary). Long context: Qwen3.8-Flash-Next only, see [Long context](#long-context). |
| Speculative decoding | MTP with 2 draft tokens, or no speculative decoding. |
| Prefix caching | Qwen3.8-Flash-Next: tested (see [Accuracy](#accuracy)). Qwen4-35B-A3B: not tested. |
| Checkpoints | The FP8 checkpoints of the table above. |

## Long context

Qwen3.8-Flash-Next was tested at TP=8 with `max_model_len` 49,152, without MTP. Above `max_model_len` 2,051, the
block indexer selection is active, and the model uses its sparse attention forms. The package has four opt-in
environment variables for long context:

| Variable | Effect |
|---|---|
| `QWEN4_EXP_PREFILL_CTX_V2=1` | Prefill context buckets, for `max_model_len` above 32,768. A prefill step reads the attention block table at the width of the smallest context bucket that holds its positions, not at the full `max_model_len` width. |
| `QWEN4_EXP_PREFILL_CTX_BUCKETS` | The bucket list of that feature (comma-separated, default `2048,8192,32768`). |
| `QWEN4_EXP_QSA_DENSE_SHORT=1` | A dense form of the sparse attention for short prefill windows. |
| `QWEN4_EXP_MTP_IDX_IN_TARGET=1` | The MTP draft's indexer cache in one KV cache group (with MTP only). |

The tested long-context configuration:

```bash
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.12
export NEURON_RT_IO_RING_CACHE_SIZE=4
export VLLM_NEURON_SHM_READER_BUSY_LOOP_S=0.02
export QWEN4_EXP_PREFILL_CTX_V2=1
export QWEN4_EXP_PREFILL_CTX_BUCKETS=2048
export QWEN4_EXP_QSA_DENSE_SHORT=1

vllm serve Qwen/Qwen3.8-Flash-Next-FP8 \
    --tensor-parallel-size 8 \
    --max-model-len 49152 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 4 \
    --async-scheduling \
    --no-enable-prefix-caching \
    --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [1024], "decode_context_length_buckets": [2048]}}'
```

## Runtime changes to vllm-neuron that this package applies

A contrib model must not change files outside its folder. Thus, the package changes some vllm-neuron and vLLM
objects at runtime. All of these changes are in `src/qwen4_exp_neuron/platform_compat.py`. Each one has a docstring
that tells what it changes and why. Before it changes an object, the package checks that the object exists and that
a wrapped function has the parameters that the wrapper uses. These changes would belong in vllm-neuron (or vLLM)
itself. When vllm-neuron has them, the package can remove its runtime changes.

| # | Target | What the package changes | Why the model needs it |
|---|---|---|---|
| 1 | `vllm_neuron.model.registry.get_models` | Adds the model classes. | The worker registers `get_models()` again after the plugins run. Other contrib models do the same. |
| 2 | `NeuronPlatform.supported_quantization` | Adds `"fp8"`. | The checkpoints have `quant_method: "fp8"` (128 x 128 block scales), and the platform rejects it. The model reads the FP8 tensors itself. vLLM's `Fp8Config` builds no layers. |
| 3 | `vllm_neuron.model.kv_cache.KeyOnlyAttentionSpec.merge` | Raises `AssertionError` for a set of specs that has a recurrent spec. | vLLM catches `AssertionError` when it tests if a set of KV cache specs is uniform. The original raises `AttributeError` for a recurrent spec. Long context only (the indexer caches). |
| 4 | `neuron_model_runner_v2._KV_CACHE_COPY_MAX_BUCKET` | At most 16 pages in each page-copy graph (default 64). | Prefix caching. The state pages of this model are 256 / 512 KB. A page-copy graph of more pages does not fit in SBUF. |
| 5 | `NeuronCachePageCopy._copy_rows`, `NeuronModelRunnerV2._kv_cache_page_copy_kernel` | Copies the pages through the recurrent-state row kernels (rows of at most 8 KB), and builds the row-kernel shims before graph capture. | Prefix caching. The original page copy does not compile for 256 / 512 KB pages (SBUF allocation out of bounds). |
| 6 | `NeuronModelRunnerV2._load_draft_model` | Sets the MTP draft hidden-state count from the model. | The V2 runner sets one draft hidden state for an MTP draft. The draft of this model reads the 4 hyper-connection streams. Without this change, MTP does not run. |
| 7 | `NeuronModelRunnerV2` (`_assemble_model_input`, `warmup_prefill`, `extract_prefill_graphs`, `_capture_draft_model_input`), `neuron_model_runner_v2.build_kernel_block_rows`, `NeuronWorker` (4 trace-job methods) | Prefill context buckets. | Long context only (opt-in `QWEN4_EXP_PREFILL_CTX_V2=1`). Without it, each prefill step at a large `max_model_len` reads the full-width block table. The package checks these objects at registration only when the opt-in is set. |
| 8 | `vllm.config.speculative.SpeculativeConfig.hf_config_override` | Converts a `qwen4_moe` config to the MTP draft config, as vLLM does for `qwen4_exp`. | Qwen4-35B-A3B MTP. |
| 9 | `vllm.model_executor.models.config.MODELS_CONFIG_MAP`, `vllm.config.engram._NGRAM_LAYER_FIELDS` | Gives the `Qwen4Moe*` names the entries of the `Qwen4Exp*` names. | Qwen4-35B-A3B: the mamba state dtype, the M-RoPE removal for a text-only run, and the n-gram layer field. |

Change 5 uses four private names of `vllm_neuron.functional.recurrent_state` (`_can_use_row_kernel`, `_READ_SHIMS`,
`_WRITE_SHIMS`, `_build_row_shim`). The file `src/qwen4_exp_neuron/state_layout.py` has copies of other private
helpers of that module (the page layout and the launch grid of the row kernels), so the model does not import them.

## Compatibility Matrix

The tests used a trn2.48xlarge instance: Neuron SDK 2.34.1 with vllm-neuron 0.32.0.1.4.0 (vLLM 0.32.0,
transformers 5.19.0), and Neuron SDK 2.34 with vllm-neuron 0.32.0.1.3.0 (vLLM 0.32.0, transformers 5.17.0).

| Instance / SDK version | 2.34.1     | 2.34       | 2.33 and earlier |
| ---------------------- | ---------- | ---------- | ---------------- |
| Trn3                   | Not tested | Not tested | Not tested       |
| Trn2                   | Working    | Working    | Not tested       |

## Example Checkpoints

- <https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8> (tested). The routed experts and the n-gram table are FP8
  with 128 x 128 block scales. The other weights are BF16. The model reads the FP8 tensors itself. Do not set a
  `quantization` option.
- <https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8> (tested). The same FP8 format.
- <https://huggingface.co/Qwen/Qwen3.8-Flash-Next> (BF16). The weight loader reads BF16 checkpoints, but this
  checkpoint was not tested with this package.

## Accuracy

GSM8K chain of thought, 4-shot, greedy decoding, the full test set (1,319 questions), FP8 checkpoints, Neuron SDK
2.34, vllm-neuron 0.32.0.1.3.0, trn2.48xlarge, TP=8. On Neuron SDK 2.34.1 (vllm-neuron 0.32.0.1.4.0), the integration
test (the first 200 questions, strict match) gives 192 / 200 for Qwen3.8-Flash-Next and 175 / 200 for Qwen4-35B-A3B.
The full test set was not run again on 2.34.1.

Qwen3.8-Flash-Next: thinking is disabled with a closed think block in the prompt (completions API).

| Configuration | Strict match | Flexible match |
|---|---|---|
| Primary configuration (MTP 2) | 0.9287 | 0.9340 |
| With prefix caching | 0.9325 | 0.9363 |
| Long context (`max_model_len` 49,152, no MTP) | 0.9325 | 0.9363 |

Qwen4-35B-A3B: the 4 examples and the question are chat turns, with thinking off (`enable_thinking=false`).

| Configuration | Strict match | Flexible match |
|---|---|---|
| Primary configuration (MTP 2) | 0.8506 | 0.9393 |

The strict score of Qwen4-35B-A3B is lower because the model often ends with "The answer is $460.". The strict
pattern does not accept the `$` sign. The flexible score is the better measure of its accuracy.

## Performance

Measured on trn2.48xlarge (Neuron SDK 2.34, vllm-neuron 0.32.0.1.3.0) with the primary configuration (TP=8, MTP
with 2 draft tokens, the 5 prefill buckets), FP8 checkpoints. B is the number of requests in one batch.

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| Decode step (one MTP verify step), B=1 | 29-31 ms | 23.5 ms |
| Decode step, B=2 | 30-35 ms | 24.3 ms |
| Decode step, B=4 | 37-40 ms | 30.1 ms |
| Decode step, B=8 | 50-54 ms | 43.2 ms |
| TTFT, 30-token prompt, B=1 | 0.20 s | 0.087 s |

One decode step can give up to 3 tokens for each request (1 token and 2 draft tokens). The MTP acceptance of
Qwen4-35B-A3B in the GSM8K run was 82 % of the draft tokens.

A check on Neuron SDK 2.34.1 (vllm-neuron 0.32.0.1.4.0) with the same configuration, one request (B=1) with 256
output tokens: a decode step of 27.7 ms (Qwen3.8-Flash-Next) and 19.9 ms (Qwen4-35B-A3B), and a TTFT of 0.17 s and
0.086 s (27- and 41-token prompts). Here the decode step is the time after the first token divided by the number of
verify steps (the increase of the server metric `vllm:spec_decode_num_drafts_total`). The other numbers of this
section were not measured again on 2.34.1.

Serving benchmark (`vllm bench serve`, random prompts of 1,024 tokens, 512 output tokens, one TP=8 replica,
`--max-num-seqs` 8), output token throughput:

| Concurrency | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| 8 | About 200 tok/s | 307.8 tok/s |
| 16 | About 210 tok/s | 327.1 tok/s |

With Qwen3.8-Flash-Next at the KV cache share 0.07, the KV cache holds 8 concurrent requests of 2,048 tokens. At
concurrency 16, the other requests wait in the queue (both checkpoints, `--max-num-seqs` 8). The prompts are random
tokens. The MTP acceptance on random tokens can be different from the acceptance on real text.

## Known limits

| Limit | Detail |
|---|---|
| Tensor parallelism | TP=8 only in this version (see [Tested scope](#tested-scope)). |
| Prefill buckets | Use the buckets of the primary configuration. Other sizes (for example 1,536 or 1,792 tokens) do not compile. |
| KV cache size | The per-request recurrent states use the vLLM hybrid KV cache manager. With Qwen3.8-Flash-Next at TP=8, the KV cache share 0.07 holds about 17,950 tokens (8 x 2,048). A larger share does not leave sufficient device HBM, and the server runs out of memory. |
| Prefix caching | Qwen3.8-Flash-Next only. It uses the align mode, and it adds page-copy graphs to the compilation. The primary configuration turns it off. |
| Host memory | At TP=8, the n-gram embedding table stays in host memory. Each worker maps the table files of the checkpoint read-only. Keep the checkpoint on a local volume, and keep host memory free for the page cache. |
| Text only | The vision weights of the checkpoints are not served. |
| Long context | Qwen3.8-Flash-Next at TP=8 only, with the opt-in environment variables (see [Long context](#long-context)). |
| Qwen4-35B-A3B chat text | With vLLM's default detokenizer settings, the reply text can have spaces around special tokens such as `<think>`. |
| vllm-neuron version | The runtime changes are written for vllm-neuron 0.32.0.1.4.0 (also tested with 0.32.0.1.3.0). With another version, the registration can stop with a `RuntimeError`. |

## Testing

The integration test serves each FP8 checkpoint through vLLM on Neuron at TP=8 with MTP (2 draft tokens), with the
primary configuration. For each checkpoint it has 4 tests: a factual answer, greedy determinism, row independence
in a batch, and GSM8K accuracy (the first 200 test questions). Run the two checkpoints in separate commands:

```bash
pip install -e contrib/models/qwen4_exp
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.07
export NEURON_RT_IO_RING_CACHE_SIZE=4
export VLLM_NEURON_SHM_READER_BUSY_LOOP_S=0.02

hf download Qwen/Qwen3.8-Flash-Next-FP8 --local-dir /models/Qwen3.8-Flash-Next-FP8
QWEN38_MODEL_PATH=/models/Qwen3.8-Flash-Next-FP8 \
    pytest contrib/models/qwen4_exp/test/integration/test_model.py -v -s --timeout=21600 -k "not TestQwen4MoE"

hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir /models/Qwen4-35B-A3B-FP8
QWEN4_MODEL_PATH=/models/Qwen4-35B-A3B-FP8 \
    pytest contrib/models/qwen4_exp/test/integration/test_model.py -v -s --timeout=21600 -k TestQwen4MoE
```

The timeout includes the first compilation of every graph. The GSM8K tests read the test split from
`QWEN38_GSM8K_JSONL`. If you do not set this variable, the tests download the `test.jsonl` file of
<https://github.com/openai/grade-school-math>. `QWEN38_GSM8K_N` sets the number of questions (default 200). The
Qwen4-35B-A3B tests run only when `QWEN4_MODEL_PATH` is set.

| Checkpoint | GSM8K gate (first 200 questions, strict match) | Result on trn2.48xlarge (TP=8) |
|---|---|---|
| Qwen3.8-Flash-Next-FP8 | 0.90 | The 4 tests pass. GSM8K gives 190 / 200. |
| Qwen4-35B-A3B-FP8 | 0.80 | The 4 tests pass. GSM8K gives 171 / 200. |
