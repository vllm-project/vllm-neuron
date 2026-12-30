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

The file `src/qwen4_exp_neuron/MODEL_CARD.md` describes the module structure and every switch of the package.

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

Use only the prefill buckets of this table (or a subset of them). For a prefill bucket of T < 2,048 tokens with T / 16
not a power of two (for example 1,536 or 1,792), the blockwise MoE mapping of vllm-neuron is wrong
([vllm-neuron#338](https://github.com/vllm-project/vllm-neuron/issues/338)): the graph fails while it is traced, or
the MoE output is wrong without an error, depending on the model. The package refuses such a bucket when the model
loads, with a `ValueError` that names it. This also applies to `--max-num-batched-tokens`, which is the last default
bucket.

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
| Tensor parallelism | TP=8 and TP=32 (both checkpoints; TP=32 with the configurations of [TP=32](#tp32)). Other TP sizes were not tested with this version. |
| Context | `max_model_len` 2,048 (primary). Long context: both checkpoints at TP=8 (see [Long context](#long-context)) and at TP=32 (see [TP=32](#tp32)). |
| Speculative decoding | MTP with 2 draft tokens (primary configuration, and Qwen4-35B-A3B at long context) or 3 draft tokens (Qwen3.8-Flash-Next at long context). Without speculative decoding: Qwen3.8-Flash-Next with the earlier version of the package (Neuron SDK 2.34, see [Accuracy](#accuracy)). |
| Prefix caching | Qwen3.8-Flash-Next: tested (see [Accuracy](#accuracy) and [Long context](#long-context)). Qwen4-35B-A3B: tested only in its long-context configurations (see [Long context](#qwen4-35b-a3b) and [Qwen4-35B-A3B at TP=32](#qwen4-35b-a3b-at-tp32)). |
| Checkpoints | The FP8 checkpoints of the table above. |

## Long context

Above `max_model_len` 2,051, the block indexer selection is active, and the model uses its sparse attention forms.
The long-context features of the package are on by default for both checkpoints, so the configurations below set no
package variable (the variables are in [MODEL_CARD.md](src/qwen4_exp_neuron/MODEL_CARD.md#long-context-variables)).
For `max_model_len` above 32,768, a prefill step reads the attention block table at the width of the smallest prefill
context bucket that holds its positions, not at the full `max_model_len` width. `QWEN4_EXP_PREFILL_CTX_BUCKETS` sets
these buckets (comma-separated, default `8192,20480`).

### Qwen3.8-Flash-Next

Qwen3.8-Flash-Next was tested at TP=8 with `max_model_len` 49,152 and MTP (3 draft tokens):

```bash
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.142
export NEURON_RT_IO_RING_CACHE_SIZE=16
export VLLM_NEURON_SHM_READER_BUSY_LOOP_S=0.02

vllm serve Qwen/Qwen3.8-Flash-Next-FP8 \
    --tensor-parallel-size 8 \
    --max-model-len 49152 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 1 \
    --gpu-memory-utilization 0.92 \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
    --async-scheduling \
    --enable-prefix-caching \
    --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [1024], "decode_context_length_buckets": [8192, 20480]}}'
```

The KV cache then holds 49,834 tokens, one request of 49,152 tokens. This configuration uses almost all of the
device HBM of a TP=8 rank (24 GiB): the weights take 16.89 GiB per rank (the package frees the second copy of the
weights that it keeps in [in, out] layout for the decode kernels when no served step reads the original), and the KV
cache takes 3.13 GiB. A larger KV cache share, or a larger `--gpu-memory-utilization`, leaves too little HBM for the
compiled graphs, and the first decode warm-up fails with `Allocation Failure`.

A decode context above 20,480 tokens runs the graphs of the full `max_model_len` width. The third bucket of the TP=32
configuration, `"decode_context_length_buckets": [8192, 20480, 32768]`, also fits at TP=8 (tested with 2 draft
tokens). It adds graphs to compile and did not change the measured decode step.

Measured on trn2.48xlarge (Neuron SDK 2.34.1, vllm-neuron 0.32.0.1.4.0) with this configuration, one request at a
time, 200 output tokens. "From the prefix cache" sends the same prompt again.

| Prompt tokens | 1,024 | 8,192 | 16,384 | 32,768 | 48,000 |
|---|---|---|---|---|---|
| TTFT, cold (s) | 0.23 | 1.59 | 3.21 | 7.17 | 11.00 |
| TTFT, from the prefix cache (s) | 0.23 | 0.25 | 0.26 | 0.31 | 0.33 |
| Decode step (one MTP verify step, ms) | 32.5 | 33.9 | 33.7 | 35.1 | 35.3 |

Each decode step gives the accepted draft tokens and one more token. On three kinds of text (the vllm-neuron
documentation and Python source, C4 web documents, and trl-lib/Capybara chat conversations), a step gave 2.92, 2.82
and 2.72 tokens on average, and the TPOT was 11.7, 12.1 and 12.4 ms (mean of 12 requests of 200 tokens each, at B=1, 2
and 4).

### Qwen4-35B-A3B

Qwen4-35B-A3B was tested at TP=8 with `max_model_len` 49,152, two concurrent requests and MTP (2 draft tokens):

```bash
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.24
export NEURON_RT_IO_RING_CACHE_SIZE=16
export VLLM_NEURON_SHM_READER_BUSY_LOOP_S=0.02

vllm serve /models/Qwen4-35B-A3B-FP8 \
    --trust-remote-code \
    --chat-template /models/Qwen4-35B-A3B-FP8/tokenizer-compat/chat_template.jinja \
    --tensor-parallel-size 8 \
    --max-model-len 49152 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 2 \
    --block-size 512 \
    --gpu-memory-utilization 0.92 \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}' \
    --async-scheduling \
    --enable-prefix-caching \
    --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [1024], "decode_context_length_buckets": [8192, 20480, 32768]}}'
```

The n-gram embedding table is on the device (see [PLE table placement](#ple-table-placement)), and the weights take
7.65 GiB per rank. The KV cache then holds 101,549 tokens (2.07 requests of 49,152 tokens). With a KV cache share of
0.23 or less it holds fewer than two requests, and the server runs one request at a time. The first start compiled
for 2.5 hours.

`--block-size 512`: without the option, vLLM sets the attention block size of this checkpoint from the size of the
recurrent states, 384 tokens in this configuration (Qwen3.8-Flash-Next gets 512 tokens without the option). The decode
context buckets (8,192, 20,480 and 32,768 tokens) are multiples of 512, and with a block size that does not divide
them, some of the speed-ups of this package are not used.

Measured on trn2.48xlarge (Neuron SDK 2.34.1, vllm-neuron 0.32.0.1.4.0) with this configuration, one request at a
time, 200 output tokens:

| Prompt tokens | 1,024 | 8,192 | 16,384 | 32,768 | 48,000 |
|---|---|---|---|---|---|
| TTFT, cold (s) | 0.14 | 0.80 | 1.69 | 3.97 | 6.30 |
| TTFT, from the prefix cache (s) | 0.11 | 0.16 | 0.14 | 0.18 | 0.19 |
| Decode step (one MTP verify step, ms) | 28.5 | 29.5 | 29.5 | 31.5 | 31.7 |

With two concurrent requests of 8,192 tokens, the decode step was 34.9 ms. The long-context integration tests passed
(`QWEN4_LONG=1`: needles in prompts of 3,735 to 44,253 tokens, cold and from the prefix cache, and two needles in one
batch), and the first 200 GSM8K questions gave 177 / 200, as in the primary configuration (the full test set: see
[Accuracy](#accuracy)).

## TP=32

Qwen3.8-Flash-Next was also tested at TP=32 with `max_model_len` 49,152, two concurrent requests, MTP (3 draft
tokens) and expert parallelism. The 24 attention heads do not divide by 32. The package passes vLLM's
head-count check for these architectures (change 10 of
[Runtime changes](#runtime-changes-to-vllm-neuron-that-this-package-applies)), and the model splits attention over
its own groups of 8 ranks. At TP=32 the n-gram embedding table is on the device. The long-context features of
[Long context](#long-context) are on by default, as at TP=8.

The tested TP=32 configuration (on logical cores 32 to 63 of trn2.48xlarge, `NEURON_VISIBLE_DEVICES=32-63`):

```bash
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.28
export NEURON_RT_IO_RING_CACHE_SIZE=4
export VLLM_NEURON_SHM_READER_BUSY_LOOP_S=0.02
export NEURON_LIBTORCH_PARALLEL_COMPILE_WORKERS=16
export NEURON_LIBTORCH_PARALLEL_TRACE_WORKERS=2

vllm serve Qwen/Qwen3.8-Flash-Next-FP8 \
    --tensor-parallel-size 32 \
    --enable-expert-parallel \
    --max-model-len 49152 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 2 \
    --gpu-memory-utilization 0.92 \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
    --async-scheduling \
    --enable-prefix-caching \
    --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [1024], "decode_context_length_buckets": [8192, 20480, 32768], "ep_degree": 4}}'
```

The KV cache then holds 98,304 tokens, two requests of 49,152 tokens. The weights take 8.67 GiB per rank. vllm-neuron
runs at most (KV cache tokens / `max_model_len`) requests at a time. With `--gpu-memory-utilization` 0.90 the KV cache
holds 96,256 tokens, and the server runs one request at a time (its log has the warning "Effective concurrency will
be capped at 1"). The two `NEURON_LIBTORCH_PARALLEL_*` variables limit the parallel compile and trace workers. They
keep the host memory of the first compilation within the 2 TB of trn2.48xlarge. The first start compiled for 2.9
hours.

Measured on trn2.48xlarge (Neuron SDK 2.34.1, vllm-neuron 0.32.0.1.4.0) with this configuration, one request at a
time, 200 output tokens. "From the prefix cache" sends the same prompt again.

| Prompt tokens | 1,024 | 8,192 | 16,384 | 32,768 | 48,000 |
|---|---|---|---|---|---|
| TTFT, cold (s) | 0.16 | 1.11 | 2.26 | 5.20 | 8.16 |
| TTFT, from the prefix cache (s) | 0.18 | 0.20 | 0.19 | 0.25 | 0.28 |
| Decode step (one MTP verify step, ms) | 25.2 | 25.8 | 25.8 | 27.2 | 27.3 |

With two concurrent requests of 8,192 tokens, the decode step was 33.7 ms. The first 200 GSM8K questions (the prompts
and the strict match of the integration test, sent to the server) gave 191 / 200 at TP=32 (the full test set: see
[Accuracy](#accuracy)).

### Qwen4-35B-A3B at TP=32

Qwen4-35B-A3B was tested at TP=32 with the server options above, except MTP with 2 draft tokens and the IO ring cache
16, and with the options of [Serve Qwen4-35B-A3B](#serve-qwen4-35b-a3b) and `--block-size 512` (see
[Qwen4-35B-A3B](#qwen4-35b-a3b) at TP=8). Its 16 attention heads do not divide by 32 either, and the same change 10
applies.

```bash
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.28
export NEURON_RT_IO_RING_CACHE_SIZE=16
export VLLM_NEURON_SHM_READER_BUSY_LOOP_S=0.02
export NEURON_LIBTORCH_PARALLEL_COMPILE_WORKERS=16
export NEURON_LIBTORCH_PARALLEL_TRACE_WORKERS=2

vllm serve /models/Qwen4-35B-A3B-FP8 \
    --trust-remote-code \
    --chat-template /models/Qwen4-35B-A3B-FP8/tokenizer-compat/chat_template.jinja \
    --tensor-parallel-size 32 \
    --enable-expert-parallel \
    --max-model-len 49152 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 2 \
    --block-size 512 \
    --gpu-memory-utilization 0.92 \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}' \
    --async-scheduling \
    --enable-prefix-caching \
    --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [1024], "decode_context_length_buckets": [8192, 20480, 32768], "ep_degree": 4}}'
```

The weights take 3.44 GiB per rank, and the KV cache holds 118,474 tokens (2.41 requests of 49,152 tokens). The
first start compiled for 2.3 hours.

Measured as above (one request at a time, 200 output tokens):

| Prompt tokens | 1,024 | 8,192 | 16,384 | 32,768 | 48,000 |
|---|---|---|---|---|---|
| TTFT, cold (s) | 0.13 | 0.71 | 1.50 | 3.56 | 5.63 |
| TTFT, from the prefix cache (s) | 0.13 | 0.15 | 0.14 | 0.18 | 0.19 |
| Decode step (one MTP verify step, ms) | 27.8 | 28.4 | 28.5 | 29.3 | 29.3 |

With two concurrent requests of 8,192 tokens, the decode step was 33.5 ms. The first 200 GSM8K questions (the
chat-turn prompts and the strict match of the integration test, sent to the server) gave 172 / 200 at TP=32 (177 / 200
at TP=8 in the primary configuration; the full test set: see [Accuracy](#accuracy)).

## Switches

The speed-ups of the package are on by default for both checkpoints. Each has its own off switch,
`QWEN4_EXP_<NAME>=0`, read when the package is imported. Each process logs one line
`QWEN4_EXP_LEVERS pid=<pid> <name>=on|off ...` with the state of every switch.

| Area | Switches (`QWEN4_EXP_` + the name) |
|---|---|
| Sparse attention (QSA): prefill, decode and MTP verify | `QSA_PREFILL_V2`, `QSA_SELECT_WIDTH`, `QSA_DECODE_V2`, `QSA_DECODE_TKG`, `QSA_DECODE_MULTI`, `QSA_VERIFY_TKG`, `POOLED_KEYS`, `FAST_TOPK`, `ZERO_KV` |
| MTP | `MTP_WARMUP_BLOCKS`, `MTP_PREFILL_READ`, `STATE_PAGES_V2` |
| Prefill | `GDN_CKPT`, `MOE_PREFILL`, `HC_FEATURE_SPLIT`, `PREFILL_SP`, `PREFILL_WIO`, `WIO_FREE` |

The QSA switches matter only above 2,051 tokens of context, and the MTP switches only with MTP.
[MODEL_CARD.md](src/qwen4_exp_neuron/MODEL_CARD.md#switches) describes each switch and the switches that need
another one. `QWEN4_EXP_PLE_DEVICE`, `QWEN4_EXP_GUARD_FILTER` and `QWEN4_EXP_EP_PLACE` are in the next sections.

## PLE table placement

| Variable | Effect |
|---|---|
| `QWEN4_EXP_PLE_DEVICE` | Where the n-gram embedding (PLE) table goes at TP=8. `auto` (default): on the device when its share per rank is at most 2.5 GiB, else in host memory. `1`: on the device. `0`: in host memory. At TP=32 the table is always on the device. |

On the device, the table is row-sharded over the TP ranks, as at TP=32. In host memory, each step reads the table
rows on the host, and the device waits for them. With the FP8 checkpoints at TP=8, the Qwen4-35B-A3B table takes
2.38 GiB per rank and goes on the device, which makes a decode step 6 to 7 ms (16 to 20 %) shorter. The
Qwen3.8-Flash-Next table takes 5.96 GiB per rank, which does not fit, so it stays in host memory. The log has one line
`ple_device: PLE n-gram table on the ...` with the placement and the size per rank.

## Guard filter (host PLE table)

| Variable | Effect |
|---|---|
| `QWEN4_EXP_GUARD_FILTER` | On by default; `=0` turns it off. Drops the torch.compile guards on the model's own modules, parameters and buffers when the PLE table is on the host. |

When the PLE table is in host memory (by default, Qwen3.8-Flash-Next at TP=8; see
[PLE table placement](#ple-table-placement)), its row read breaks the decode graph. The step after the break
therefore starts with a Dynamo guard check, which walks every module and parameter of the model while the device
waits. The model's state does not change after loading, so the package drops those guards and keeps the guards on the
inputs, the step metadata and the global state. On Qwen3.8-Flash-Next at TP=8 with MTP, this makes a decode step
2.75 ms faster (36.6 to 33.8 ms) with the same greedy outputs. If `VLLM_NEURON_PRECOMPILE_GUARD_FILTER` is set to a
filter, that filter is used instead.

## Expert placement

Each TP rank holds E / TP of the routed experts of a layer. In a decode or MTP verify step the MoE output is
all-reduced right after the kernel, so the rank with the most routed experts sets the time of the layer. By default
the package loads the experts in a placement that spreads the experts that are often routed together over different
ranks. `QWEN4_EXP_EP_PLACE` selects the placement:

| Value | Placement |
|---|---|
| unset or `1` | The shipped table for the model and the TP size (chosen at load time). Without a table for the configuration, the experts load in the original order, and the log has one line `ep_place: no table for L=.. E=.. R=..`. |
| `0` | The original order (expert e on rank e / (E / TP)). |
| `<path>.npz:<key>` | The given table: rank of each expert, integer, shape [layers, experts]. |

The tables are in `src/qwen4_exp_neuron/placements/`: TP=8 and TP=32 for both checkpoints. The loader checks the
placement against the checkpoint (the expert names, the router rows, and one FP8 scale row per projection of each
loaded expert) and raises RuntimeError on a mismatch. The log has one line with the table file and its md5. The
placement changes only which expert goes into which slot of the weight tensors and the order of the router rows, so
the compiled graphs and the compile cache are the same with or without it.

In the long-context configurations, the placement makes a decode step 0.1 to 0.5 ms (about 1 %) shorter for
Qwen4-35B-A3B at TP=8 and 0.1 to 0.3 ms at TP=32, and 0.20 to 0.42 ms shorter for Qwen3.8-Flash-Next at TP=8. The
experts are summed on other ranks, so the rounding changes: on the full GSM8K, paired with and without the
placement, no difference is significant (Qwen3.8-Flash-Next at TP=8: 1,223 and 1,227 of 1,319, McNemar p = 0.608).

The tables were made with the scripts in `tools/ep_place/`, from routing censuses on four public corpora: the
vllm-neuron documentation and the `vllm_neuron` Python source, 2,000 C4 web documents (the C4 sample that torchtitan
ships as `tests/assets/c4_test`), and trl-lib/Capybara chat conversations in the model's chat template. The census
runs the FP8 checkpoint on CPU and saves the router's top-k experts of each token in each layer. The trainer cuts
the tokens into windows of T tokens (one MTP verify step: T = draft tokens + 1; the Qwen3.8-Flash-Next tables use
T = 4, the Qwen4-35B-A3B tables T = 3). It then minimizes, for each layer, the mean decode MoE kernel time at the
largest number of routed experts on one rank (`tools/ep_place/kernel_cost.json`, measured on trn2), plus small
balance terms. The search swaps experts between ranks, from the original order, and reports held-out chunks of every
corpus. To make a table (here Qwen4-35B-A3B at TP=8):

```bash
python tools/ep_place/extract_text.py --c4 <torchtitan>/tests/assets/c4_test/data.json \
    --chat <trl-lib/Capybara>/data/train-00000-of-00001.parquet --out text
for c in docs:8 code:4 c4:6 chat:6; do
    python tools/ep_place/route_census.py --model /models/Qwen4-35B-A3B-FP8 --trust-remote-code \
        --corpus ${c%:*} --chunks ${c#*:} --text-dir text --source-tree <vllm-neuron checkout> --out route_${c%:*}.pt
done
python tools/ep_place/place.py --ranks 8 --tokens 3 --experts 256 --cost tools/ep_place/kernel_cost.json \
    --out ep_L40_E256_R8.npz docs=route_docs.pt code=route_code.pt c4=route_c4.pt chat=route_chat.pt
```

Pass the result as `QWEN4_EXP_EP_PLACE=ep_L40_E256_R8.npz:ep_g`, or put it in `placements/` (the file name gives
layers, experts and ranks). The census needs about 70 GiB of host memory for Qwen3.8-Flash-Next and about 31 GiB for
Qwen4-35B-A3B.

## Runtime changes to vllm-neuron that this package applies

A contrib model must not change files outside its folder. Thus, the package changes some vllm-neuron and vLLM objects
at runtime. Changes 1 to 10 are in `src/qwen4_exp_neuron/platform_compat.py`. Changes 11 to 13 are levers, each in its
own module of `src/qwen4_exp_neuron/` (`guard_filter.py`, `mtp_prefill_read.py`, `mtp_warmup_blocks.py`) with its own
switch. Change 14 is a check, in `bucket_check.py`. Each change has a docstring that tells what it changes and why.
Before `platform_compat.py` changes an object, it checks that the object exists and that a wrapped function has the
parameters that the wrapper uses. These changes would belong in vllm-neuron (or vLLM) itself. When vllm-neuron has
them, the package can remove its runtime changes.

| # | Target | What the package changes | Why the model needs it |
|---|---|---|---|
| 1 | `vllm_neuron.model.registry.get_models` | Adds the model classes. | The worker registers `get_models()` again after the plugins run. Other contrib models do the same. |
| 2 | `NeuronPlatform.supported_quantization` | Adds `"fp8"`. | The checkpoints have `quant_method: "fp8"` (128 x 128 block scales), and the platform rejects it. The model reads the FP8 tensors itself. vLLM's `Fp8Config` builds no layers. |
| 3 | `vllm_neuron.model.kv_cache.KeyOnlyAttentionSpec.merge` | Raises `AssertionError` for a set of specs that has a recurrent spec. | vLLM catches `AssertionError` when it tests if a set of KV cache specs is uniform. The original raises `AttributeError` for a recurrent spec. Long context only (the indexer caches). |
| 4 | `neuron_model_runner_v2._KV_CACHE_COPY_MAX_BUCKET` | At most 16 pages in each page-copy graph (default 64). | Prefix caching. The state pages of this model are 256 / 512 KB. A page-copy graph of more pages does not fit in SBUF. |
| 5 | `NeuronCachePageCopy._copy_rows`, `NeuronModelRunnerV2._kv_cache_page_copy_kernel` | Copies the pages through the recurrent-state row kernels (rows of at most 8 KB), and builds the row-kernel shims before graph capture. | Prefix caching. The original page copy does not compile for 256 / 512 KB pages (SBUF allocation out of bounds). |
| 6 | `NeuronModelRunnerV2._load_draft_model` | Sets the MTP draft hidden-state count from the model. | The V2 runner sets one draft hidden state for an MTP draft. The draft of this model reads the 4 hyper-connection streams. Without this change, MTP does not run. |
| 7 | `NeuronModelRunnerV2` (`_assemble_model_input`, `warmup_prefill`, `extract_prefill_graphs`, `_capture_draft_model_input`), `neuron_model_runner_v2.build_kernel_block_rows`, `NeuronWorker` (4 trace-job methods) | Prefill context buckets. | Long context only (on by default; `QWEN4_EXP_PREFILL_CTX_V2=0` turns it off). Without it, each prefill step at a large `max_model_len` reads the full-width block table. The package checks these objects at registration only when it is on. |
| 8 | `vllm.config.speculative.SpeculativeConfig.hf_config_override` | Converts a `qwen4_moe` config to the MTP draft config, as vLLM does for `qwen4_exp`. | Qwen4-35B-A3B MTP. |
| 9 | `vllm.model_executor.models.config.MODELS_CONFIG_MAP`, `vllm.config.engram._NGRAM_LAYER_FIELDS` | Gives the `Qwen4Moe*` names the entries of the `Qwen4Exp*` names. | Qwen4-35B-A3B: the mamba state dtype, the M-RoPE removal for a text-only run, and the n-gram layer field. |
| 10 | `vllm.config.model.ModelConfig.verify_with_parallel_config` | For these architectures, when the attention heads do not divide by the TP size, the check sees the head count padded up to a multiple of the TP size. | TP=32. The model splits attention over its own groups of 8 ranks and checks that split itself. vLLM requires the heads to divide by the TP size. |
| 11 | `vllm_neuron.envs.get_precompile_guard_filter_fn` | Returns a filter that drops the guards on the model's own modules, parameters and buffers when a loaded model has its PLE table in host memory. Otherwise it returns what the original returns. (`guard_filter.py`; `QWEN4_EXP_GUARD_FILTER=0` turns it off, and a filter set in `VLLM_NEURON_PRECOMPILE_GUARD_FILTER` is used instead.) | The decode step after the host table read starts with a guard check that walks every module and parameter of the model while the device waits. See [Guard filter](#guard-filter-host-ple-table). |
| 12 | `vllm_neuron.vllm.worker.v2.spec_decode.verify_adapter.with_recurrent_read_page` | A prefill step keeps the recurrent read fields (read page, read-valid, cold) that the host computed. The verify step calls the original. (`mtp_prefill_read.py`; `QWEN4_EXP_MTP_PREFILL_READ=0` turns it off.) | MTP. With MTP, the original replaces those fields in the prefill graph too. For a prefill row the host values are correct, and the device-derived read tensors become dead code. |
| 13 | `NeuronModelRunnerV2.warmup_prefill`, `NeuronModelRunnerV2._build_prefill_synthetic_inputs` | The prefill warm-up request gets its own block IDs, as the runner already does for the decode warm-up. (`mtp_warmup_blocks.py`; `QWEN4_EXP_MTP_WARMUP_BLOCKS=0` turns it off.) | MTP. The warm-up request holds no blocks, so the draft steps after the chunk are padding rows, and the warm-up of the draft graph faults (`NRT_EXEC_OOB`). |
| 14 | `NeuronModelRunnerV2.load_model` | For these architectures, raises `ValueError` before the model loads when a prefill bucket is one that the blockwise MoE mapping of vllm-neuron gets wrong (`bucket_check.py`). When the installed `build_blockwise_mapping` no longer has the two lines of the issue, the check is off, and the log has one line. | [vllm-neuron#338](https://github.com/vllm-project/vllm-neuron/issues/338): such a bucket fails while the graph is traced, or gives a wrong MoE output without an error. |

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

GSM8K chain of thought, 4-shot, greedy decoding, the full test set (1,319 questions), FP8 checkpoints,
trn2.48xlarge, TP=8 unless the row says TP=32. Neuron SDK 2.34 is vllm-neuron 0.32.0.1.3.0, and 2.34.1 is vllm-neuron
0.32.0.1.4.0. The 2.34.1 rows are this version of the package, with the prompts of the integration test sent to the
server; the flexible match is the flexible-extract filter of the lm-evaluation-harness `gsm8k_cot` task. On 2.34.1 the
integration test (the first 200 questions, strict match) gives 189 / 200 for Qwen3.8-Flash-Next (190 / 200 at long
context) and 177 / 200 for Qwen4-35B-A3B (also 177 / 200 at long context).

Qwen3.8-Flash-Next: thinking is disabled with a closed think block in the prompt (completions API).

| Configuration | Neuron SDK | Strict match | Flexible match |
|---|---|---|---|
| Primary configuration (MTP 2) | 2.34 | 0.9287 | 0.9340 |
| With prefix caching | 2.34 | 0.9325 | 0.9363 |
| Long context (`max_model_len` 49,152, no MTP) | 2.34 | 0.9325 | 0.9363 |
| Long context, the configuration of [Long context](#long-context) (MTP 3) | 2.34.1 | 0.9272 | 0.9340 |
| TP=32, the configuration of [TP=32](#tp32) (MTP 3) | 2.34.1 | 0.9280 | 0.9333 |

Qwen4-35B-A3B: the 4 examples and the question are chat turns, with thinking off (`enable_thinking=false`).

| Configuration | Neuron SDK | Strict match | Flexible match |
|---|---|---|---|
| Primary configuration (MTP 2) | 2.34 | 0.8506 | 0.9393 |
| Long context, the configuration of [Long context](#qwen4-35b-a3b) (MTP 2) | 2.34.1 | 0.8567 | 0.9409 |
| TP=32, the configuration of [Qwen4-35B-A3B at TP=32](#qwen4-35b-a3b-at-tp32) (MTP 2) | 2.34.1 | 0.8408 | 0.9371 |

The strict score of Qwen4-35B-A3B is lower because the model often ends with "The answer is $460.". The strict
pattern does not accept the `$` sign. The flexible score is the better measure of its accuracy.

## Performance

Measured on trn2.48xlarge (Neuron SDK 2.34.1, vllm-neuron 0.32.0.1.4.0) with the primary configuration (TP=8, MTP
with 2 draft tokens, the 5 prefill buckets), FP8 checkpoints, every switch of the package at its default. B is the
number of requests in one batch. Each request has 256 output tokens. The decode step is the time after the last first
token, divided by the verify steps of the batch (the increase of the server metric
`vllm:spec_decode_num_drafts_total`, divided by B); the median of 3 runs. The prompt is "Q: Explain how a compiler
turns a high-level program into machine code, step by step." (completions API; for Qwen3.8-Flash-Next with a closed
think block).

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| Decode step (one MTP verify step), B=1 | 25.2 ms | 15.8 ms |
| Decode step, B=2 | 29.5 ms | 19.3 ms |
| Decode step, B=4 | 35.3 ms | 25.7 ms |
| Decode step, B=8 | 49.1 ms | 36.6 ms |
| Tokens for each decode step and request, B=1 | 2.44 | 2.31 |
| TTFT, B=1 (27- and 22-token prompts) | 0.14 s | 0.076 s |

One decode step can give up to 3 tokens for each request (the accepted draft tokens and one more token).

Serving benchmark (`vllm bench serve`, random prompts of 1,024 tokens, 512 output tokens with `--ignore-eos`, 64
prompts, one TP=8 replica, `--max-num-seqs` 8), output token throughput:

| Concurrency | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| 8 | 234.2 tok/s | 385.8 tok/s |
| 16 | 248.0 tok/s | 400.6 tok/s |

With Qwen3.8-Flash-Next at the KV cache share 0.07, the KV cache holds 8 concurrent requests of 2,048 tokens. At
concurrency 16, the other requests wait in the queue (both checkpoints, `--max-num-seqs` 8). The prompts are random
tokens. The MTP acceptance on random tokens can be different from the acceptance on real text.

The earlier version of this package (Neuron SDK 2.34, vllm-neuron 0.32.0.1.3.0) gave a decode step at B=1 of 29 to
31 ms (Qwen3.8-Flash-Next) and 23.5 ms (Qwen4-35B-A3B), and about 200 / 210 tok/s and 307.8 / 327.1 tok/s in the
benchmark above. For the long-context configuration, see [Long context](#long-context).

### TP=8 and TP=32

The primary configuration (TP=8, `max_model_len` 2,048) is not comparable with TP=32. The long-context configurations
at TP=8 ([Long context](#long-context)) and the configurations of [TP=32](#tp32) have the same `max_model_len`
(49,152), the same number of draft tokens for each checkpoint (3 for Qwen3.8-Flash-Next, 2 for Qwen4-35B-A3B) and the
same measurement (one request at a time, 200 output tokens). The values below are from the tables of these sections:

| | Qwen3.8-Flash-Next TP=8 | Qwen3.8-Flash-Next TP=32 | Qwen4-35B-A3B TP=8 | Qwen4-35B-A3B TP=32 |
|---|---|---|---|---|
| Logical cores (of 64 on trn2.48xlarge) | 8 | 32 | 8 | 32 |
| Decode step, prompt of 1,024 tokens | 32.5 ms | 25.2 ms | 28.5 ms | 27.8 ms |
| Decode step, prompt of 48,000 tokens | 35.3 ms | 27.3 ms | 31.7 ms | 29.3 ms |
| Decode step, two requests of 8,192 tokens | (one request at a time) | 33.7 ms | 34.9 ms | 33.5 ms |
| TTFT cold, prompt of 8,192 tokens | 1.59 s | 1.11 s | 0.80 s | 0.71 s |
| TTFT cold, prompt of 48,000 tokens | 11.00 s | 8.16 s | 6.30 s | 5.63 s |
| KV cache | 49,834 tokens | 98,304 tokens | 101,549 tokens | 118,474 tokens |
| Requests of 49,152 tokens at a time | 1 | 2 | 2 | 2 |

The other settings that differ: the KV cache share, expert parallelism (`ep_degree` 4 at TP=32), and for
Qwen3.8-Flash-Next `--max-num-seqs` (1 at TP=8, 2 at TP=32), the IO ring cache (16 at TP=8, 4 at TP=32) and the third
decode context bucket (TP=32 only; at TP=8 it did not change the measured decode step).

## Known limits

| Limit | Detail |
|---|---|
| Tensor parallelism | TP=8 and TP=32 (see [Tested scope](#tested-scope)). |
| Prefill buckets | A prefill bucket of T < 2,048 tokens with T / 16 not a power of two (for example 1,536 or 1,792) is refused when the model loads ([vllm-neuron#338](https://github.com/vllm-project/vllm-neuron/issues/338)). Use 128, 256, 512, 1,024 or 2,048 tokens, or a multiple of 2,048. |
| KV cache size | The per-request recurrent states use the vLLM hybrid KV cache manager. With Qwen3.8-Flash-Next in the primary configuration, the KV cache share 0.07 holds about 17,950 tokens, enough for 8 requests of 2,048 tokens. The shares 0.10 (25,780 tokens) and 0.14 (36,020 tokens) also serve GSM8K and 64 requests at concurrency 8 with this version. The long-context configurations use larger shares with `--gpu-memory-utilization` 0.92 (see [Long context](#long-context)). |
| Prefix caching | Qwen3.8-Flash-Next, and Qwen4-35B-A3B in its long-context configurations (see [Long context](#qwen4-35b-a3b) and [Qwen4-35B-A3B at TP=32](#qwen4-35b-a3b-at-tp32)). It uses the align mode, and it adds page-copy graphs to the compilation. The primary configuration turns it off. |
| Host memory | At TP=8, the n-gram embedding table stays in host memory only when it does not fit on the device (Qwen3.8-Flash-Next; Qwen4-35B-A3B has it on the device, see [PLE table placement](#ple-table-placement)). Then each worker maps the table files of the checkpoint read-only. Keep the checkpoint on a local volume, and keep host memory free for the page cache. |
| Text only | The vision weights of the checkpoints are not served. |
| Long context | Both checkpoints at TP=8 and TP=32, in the configurations of [Long context](#long-context) and [TP=32](#tp32). |
| Qwen4-35B-A3B chat text | With vLLM's default detokenizer settings, the reply text can have spaces around special tokens such as `<think>`. |
| vllm-neuron version | The runtime changes are written for vllm-neuron 0.32.0.1.4.0 (also tested with 0.32.0.1.3.0). With another version, the registration can stop with a `RuntimeError`. |

## Testing

The integration test serves each FP8 checkpoint through vLLM on Neuron at TP=8 with MTP (2 draft tokens), with the
primary configuration. For each checkpoint it has 4 tests: a factual answer, greedy determinism, row independence
in a batch, and GSM8K accuracy (the first 200 test questions). The row-independence test compares each row of a batch
of 4 different prompts with the same row of a batch of 4 copies. The rows must be equal, or differ first at a token
where the two best tokens are within 1 nat (the MoE layers round differently with other rows in the batch). With
`QWEN38_LONG=1`, the Qwen3.8-Flash-Next command also serves the [long-context configuration](#long-context) in a second
engine and runs needle tests (a code in 2,000 to 24,000 words of text, cold and from the prefix cache) and GSM8K on
it. With `QWEN4_LONG=1`, the Qwen4-35B-A3B command does the same with the
[Qwen4-35B-A3B long-context configuration](#qwen4-35b-a3b) (the needles in chat turns), and also sends two needles in
one batch. Run the two checkpoints in separate commands:

```bash
pip install -e contrib/models/qwen4_exp
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.07
export NEURON_RT_IO_RING_CACHE_SIZE=4
export VLLM_NEURON_SHM_READER_BUSY_LOOP_S=0.02

hf download Qwen/Qwen3.8-Flash-Next-FP8 --local-dir /models/Qwen3.8-Flash-Next-FP8
QWEN38_MODEL_PATH=/models/Qwen3.8-Flash-Next-FP8 \
    pytest contrib/models/qwen4_exp/test/integration/test_model.py -v -s --timeout=21600 -k "not TestQwen4MoE"
# with the long-context tests (a second engine and compilation)
QWEN38_LONG=1 QWEN38_MODEL_PATH=/models/Qwen3.8-Flash-Next-FP8 \
    pytest contrib/models/qwen4_exp/test/integration/test_model.py -v -s --timeout=30000 -k "not TestQwen4MoE"

hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir /models/Qwen4-35B-A3B-FP8
QWEN4_MODEL_PATH=/models/Qwen4-35B-A3B-FP8 \
    pytest contrib/models/qwen4_exp/test/integration/test_model.py -v -s --timeout=21600 -k TestQwen4MoE
# the long-context tests (a second engine and compilation)
QWEN4_LONG=1 QWEN4_MODEL_PATH=/models/Qwen4-35B-A3B-FP8 \
    pytest contrib/models/qwen4_exp/test/integration/test_model.py -v -s --timeout=30000 -k TestQwen4LongContext
```

The timeout includes the first compilation of every graph. The GSM8K tests read the test split from
`QWEN38_GSM8K_JSONL`. If you do not set this variable, the tests download the `test.jsonl` file of
<https://github.com/openai/grade-school-math>. `QWEN38_GSM8K_N` sets the number of questions (default 200). The
Qwen4-35B-A3B tests run only when `QWEN4_MODEL_PATH` is set.

| Checkpoint | GSM8K gate (first 200 questions, strict match) | Result on trn2.48xlarge (TP=8, Neuron SDK 2.34.1) |
|---|---|---|
| Qwen3.8-Flash-Next-FP8 | 0.90 | The 4 tests pass. GSM8K gives 189 / 200. With `QWEN38_LONG=1`: the 4 needle tests pass, and GSM8K gives 190 / 200 (9 tests, 1 h 55 min with the first compilation). |
| Qwen4-35B-A3B-FP8 | 0.80 | The 4 tests pass. GSM8K gives 177 / 200. With `QWEN4_LONG=1`: the 4 needle tests (3,735 to 44,253 prompt tokens) and the two-request test pass, and GSM8K gives 177 / 200 (6 tests, 52 min with the graphs already in the compile cache). |
