# Contrib Model: Gemma 4 31B, E2B, E4B, 26B-A4B and Gemma 3 (text)

This folder serves two Google model families from **one model definition**:

- Gemma 4 (`Gemma4ForConditionalGeneration`, `Gemma4ForCausalLM`), text decoder:
  - [gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it), dense;
  - [gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) and [gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it):
    KV sharing across the last layers, per-layer input embeddings, and on E2B a double-width MLP on the KV-shared layers
    (see [Gemma 4 E2B / E4B](#gemma-4-e2b--e4b));
  - [gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it): 128 routed experts (top-8) next to a dense MLP on
    every layer (see [Gemma 4 26B-A4B](#gemma-4-26b-a4b-mixture-of-experts)).
- Google Gemma 3 text checkpoints (`Gemma3ForConditionalGeneration`): gemma-3-4b-it, gemma-3-12b-it and gemma-3-27b-it are
  tested on Trainium2. gemma-3-1b-it is published as `Gemma3ForCausalLM`; it can run here with
  `--hf-overrides '{"architectures": ["Gemma3ForConditionalGeneration"]}'` (see [Gemma 3 (text)](#gemma-3-text)).

All of them are tested on Trainium2 (`trn2.3xlarge`, TP=4); Gemma 4 31B, E2B, E4B, 26B-A4B and Gemma 3 12B also on Trainium3
(one device of a `trn3-dev1.48xlarge`, TP=4). See the [compatibility matrix](#compatibility-matrix).

`Gemma3ForCausalLM` is **not** registered by this package. That architecture (for example rnj-1) stays with
[contrib/models/gemma3](../gemma3/README.md), and both packages can be installed together.

Gemma 4 31B is a dense decoder that repeats five sliding-window layers and one
global layer (60 layers, hidden size 5376, 32 query heads, vocabulary 262144). Sliding layers use head_dim 256 with 16 KV heads
and a 1024-token window. Global layers use head_dim 512 with 4 KV heads, no V projection (V = K), and partial RoPE. The model also
uses Q/K/V RMS norms, a per-layer scalar, four norms per layer, GeGLU, scaled embeddings, tied embeddings, and final logit
softcapping. The E-variants and 26B-A4B use the same layer skeleton with smaller dimensions, a 512 (E) or 1024 (26B-A4B)
token window and the additions described in [src/README.md](src/README.md). Gemma 3 has the same layer skeleton (5:1
sliding/full, four norms, GeGLU, QK norms) with different per-layer parameters; the differences are listed in
[src/README.md](src/README.md#gemma-3-on-the-same-definition).

This folder serves the text decoder in BF16 with vLLM on AWS Trainium through the `vllm-neuron` plugin, on one `trn2.3xlarge`
(one Trainium2 chip, TP=4) or one Trainium3 device (TP=4). Vision and audio towers are not implemented; their checkpoint tensors
are not loaded.

> **Note:** Contrib models are community contributions and may have limited testing or performance optimization compared to the
> officially-supported models under `vllm_neuron/model/`. The compatibility matrix below records exactly what was tested.

## Attribution

The model code is adapted from Gemma 4 work by Armin Agha-Ebrahim
([`arminagha1234-aws`](https://github.com/arminagha1234-aws)). Changes in this folder include the single-chip TP=4
configuration, the vLLM Neuron 0.29 model interface, the paged KV-cache handling described in [src/README.md](src/README.md),
and the tests.

Later additions, on top of that work and without changing its structure:

- vLLM Neuron 0.32.0.1.3.0 (Neuron SDK 2.34) validation and serving recipes (KV sizing, decode context buckets, up to 8
  sequences per step).
- NKI decode attention for the head_dim 256 layers (on by default) and, optionally, the head_dim 512 global layers
  (`src/kernels/`, with vendored, patched nki-library copies; provenance in [src/kernels/README.md](src/kernels/README.md)).
- Google Gemma 3 text checkpoints on the same definition (`src/config.py` per-layer geometry, `src/torch_ops.py`).
- A decode profile at 1 and 8 sequences, and the CPU, simulator and integration tests listed under [Testing](#testing).
- Gemma 4 E2B and E4B: KV sharing across the last layers, per-layer input embeddings (PLE) and the double-width MLP of E2B
  (`src/config.py`, `src/model.py`), tested on Trn2 and Trn3.
- Gemma 4 26B-A4B: the mixture-of-experts block (`src/moe.py`): float32 router, decode through the plugin's `moe_tkg`, prefill
  through a vendored nki-library `moe_cte` copy with a GELU-tanh gate (`src/kernels/nkilib_moe_gelu/`), and a PyTorch path;
  tested on Trn2 and Trn3.
- Gemma 4 26B-A4B: an opt-in selective decode MoE NKI kernel (`src/kernels/moe_sel_decode.py`, `GEMMA4_MOE_DECODE=sel`). Its
  static slot loop with out-of-range-skipped expert DMAs follows the pattern of TrnRT (RunanywhereAI/trnrt, Apache-2.0); the
  code is written for these GeGLU experts (provenance in [src/kernels/README.md](src/kernels/README.md)).
- NKI prefill attention for every model (`src/kernels/prefill_attention.py`, on by default): nki-library `attention_cte` at head_dim
  128, 256 and 512, with the sliding-window layers reading only the trailing window of the prompt's earlier chunks. **The approach is
  Armin Agha-Ebrahim's**: calling the installed `attention_cte` kernel at head_dim 256 and 512, and windowing the prior of the
  sliding layers for long prompts. It is implemented here on this folder's paged-cache layout (see
  [Prefill attention](#prefill-attention-environment-flags)), together with the larger prefill buckets in
  [Prompt-length recipes](#prompt-length-recipes-gemma-4-31b).
- TP=16 / TP=32 prefill: the fused QKV prefill projection on by default at TP >= 8 (**his design**), the KV-cache kernels split
  across the two cores of a logical core, and the nki-library 2.31 CTE MLP kernel for TP=32 (**his choice**), vendored unmodified
  in `src/kernels/nkilib_mlp_cte_231/` (`GEMMA4_MLP_CTE231`, provenance in [src/kernels/README.md](src/kernels/README.md)).

Armin Agha-Ebrahim has given permission to use his code and designs in this folder. Code taken from or modelled on his work
keeps this credit.

## Usage

Use a Neuron environment with `vllm-neuron` 0.32.0.1.3.0, for example the vLLM virtual environment of the Neuron Deep Learning AMI
for SDK 2.34:

```bash
source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/activate
```

The original configuration was tested with `vllm-neuron` 0.29.0.1.2.0 on the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.29.0.1.2.0-neuronx-py314-sdk2.33.0-ubuntu26.04` (see the compatibility
matrix). Then install this model.
The install adds a `vllm.general_plugins` entry point that registers Gemma 4 and Gemma 3 in every vLLM process:

```bash
pip install -e contrib/models/gemma4
```

The tested configurations run at logical NeuronCore config 2 on an instance without EFA. vLLM Neuron 0.32 defaults to logical
NeuronCore config 1, so set it explicitly:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_SKIP_EFA_AFFINITY=1
```

> Do not upgrade `huggingface_hub` in the DLAMI environment: version 2.x breaks the installed transformers 5.17 (which needs
> `huggingface_hub < 2.0`).

### Serve with the OpenAI-compatible server (minimal configuration)

The original configuration. It runs unchanged on vLLM Neuron 0.29 and 0.32 and needs no environment variables beyond the two
above:

```bash
vllm serve google/gemma-4-31B-it \
    --served-model-name gemma4 \
    --tensor-parallel-size 4 \
    --max-model-len 12288 \
    --max-num-seqs 4 \
    --max-num-batched-tokens 512 \
    --gpu-memory-utilization 0.70 \
    --enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{
        "neuron_config": {
            "num_batched_tokens_buckets": [512],
            "num_seqs_buckets": [1, 4],
            "enable_structured_outputs": true,
            "on_device_sampling_config": {"all_greedy": true}
        }
    }'
```

Engine start, including compilation, on a `trn2.3xlarge` (engine initialization time in the vLLM log): on vLLM Neuron 0.32, 530 s
with a cold cache (610 s with `GEMMA4_D256_DECODE=0`), 181 to 191 s on a warm restart (see [Faster restarts](#faster-restarts)).
On vLLM Neuron 0.29 it took 323 s with `--max-num-seqs 1` and `"num_seqs_buckets": [1]`, and 460 to 467 s with the configuration
above. The settings:

- **`--tensor-parallel-size 4`**: the BF16 weights are about 62 GB. At TP=2 that is 31 GB per rank, which is more than the 24 GB
  of HBM of one logical core (96 GB over 4 cores at LNC=2). Other TP degrees were not tried.
- **`--max-num-batched-tokens 512` and `num_batched_tokens_buckets: [512]`**: prompts are prefilled in 512-token segments.
- **`--max-num-seqs 4` and `num_seqs_buckets: [1, 4]`**: up to four sequences per decode step, with one decode graph for a single
  sequence and one for four. For more throughput, see [Throughput configuration](#throughput-configuration-gemma-4-31b).
- **`--no-async-scheduling` and `enable_structured_outputs`**: with asynchronous scheduling on, a JSON-schema request returned
  HTTP 500 on vLLM Neuron 0.29. Asynchronous scheduling was not re-tested on 0.32.
- **`all_greedy`**: on-device greedy sampling.

Then send a request:

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "gemma4",
        "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
        "max_tokens": 16
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="google/gemma-4-31B-it",
    tensor_parallel_size=4,
    max_model_len=12288,
    max_num_seqs=4,
    max_num_batched_tokens=512,
    gpu_memory_utilization=0.70,
    enable_prefix_caching=True,
    async_scheduling=False,
    additional_config={
        "neuron_config": {
            "num_batched_tokens_buckets": [512],
            "num_seqs_buckets": [1, 4],
            "on_device_sampling_config": {"all_greedy": True},
        }
    },
)
out = llm.chat(
    [[{"role": "user", "content": "What is the capital of France?"}]],
    SamplingParams(temperature=0.0, max_tokens=32),
)
print(out[0].outputs[0].text)
```

### Throughput configuration (Gemma 4 31B)

The recommended configuration for aggregate throughput: up to 8 sequences per decode step, a larger KV cache, and decode
context buckets. Measured results are under [Performance](#performance).

```bash
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.10
vllm serve google/gemma-4-31B-it \
    --served-model-name gemma4 \
    --tensor-parallel-size 4 \
    --max-model-len 12288 \
    --max-num-seqs 8 \
    --max-num-batched-tokens 512 \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{
        "neuron_config": {
            "num_batched_tokens_buckets": [512],
            "num_seqs_buckets": [1, 4, 8],
            "decode_context_length_buckets": [2048, 4096, 8192],
            "enable_structured_outputs": true,
            "on_device_sampling_config": {"all_greedy": true}
        }
    }'
```

- **`decode_context_length_buckets`** (a stock `neuron_config` option): without it, the global layers read the full
  `--max-model-len` block table on every decode step (192 blocks of 64 tokens at 12,288), whatever the live context. The option
  compiles extra decode graphs for shorter tables and picks the smallest one that holds the context. At 8 sequences and 1k-token
  prompts it cut TPOT from 103 ms to 65 ms. The extra graphs raise the cold compile from about 9 minutes to **1,502 s**; a warm
  restart took 190 s.
- **KV cache size.** vLLM Neuron 0.32 sizes the KV cache from `--gpu-memory-utilization` (gmu) and
  `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION`, an upper bound on the share of HBM given to the KV cache. With cap 0.10 and gmu 0.90
  the cache holds 49,742 tokens (log line "Maximum concurrency 4.05x" at 12,288 tokens). See
  [KV-cache limits](#kv-cache-limits-hbm-ceiling) for why larger caps fail.
- **Admission.** The plugin admits at most floor(KV tokens / `--max-model-len`) requests at a time, whatever `--max-num-seqs`
  says. Here that is floor(49,742 / 12,288) = **4**: with 8 clients, 4 run and 4 wait (the server log shows
  `Running: 4 reqs, Waiting: 4`), which is why TTFT at 8 clients is long in the tables below. To run 8 sequences at once with this
  KV size, lower `--max-model-len` (for example 6144 gives floor(49,742 / 6,144) = 8; computed from the formula, not measured).

### KV-cache limits (HBM ceiling)

The startup memory probe does **not** reserve the scratch space and DMA rings that each compiled graph needs at run time. A KV cache
that fits at startup can therefore fail on a later decode step with `Failed to schedule neff execution. status=4 Allocation
Failure`. More compiled graphs (more `num_seqs_buckets` or `decode_context_length_buckets`) need more of this headroom. Measured on
a `trn2.3xlarge` (TP=4, LNC=2, `--max-model-len 12288`, head_dim 256 NKI decode on):

| `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION` | gmu | Context buckets | KV per core | KV tokens (max concurrency) | Result |
|---|---|---|---|---|---|
| 0.30 (default) | 0.70 | no | 1.80 GiB | 41,363 (3.37x) | works, `--max-num-seqs 4` |
| **0.10** | **0.90** | **[2048, 4096, 8192]** | not recorded | **49,742 (4.05x)** | **works, `--max-num-seqs 8`** (recommended) |
| 0.15 | 0.90 | [2048, 4096, 8192] | 3.24 GiB | 74,627 (6.07x) | 1 sequence works; `Allocation Failure` during batch-4 decode |
| 0.15 | 0.90 | no | 3.24 GiB | 74,627 (6.07x) | works, `--max-num-seqs 8` (also with 16 queued clients) |
| 0.23 | 0.90 | no | 4.97 GiB | 114,416 (9.31x) | 1 and 4 sequences work; `Allocation Failure` during batch-8 decode |
| 0.90 | 0.90 | no | 6.60 GiB | 151,926 (12.36x) | `Allocation Failure` on the first decode with real requests |

At the failures, the device memory log showed 22.5 to 23.4 GiB of the 24 GiB per logical core in use (tensors, shared scratchpad,
DMA rings).

### Global-layer KV: decode context parallelism and K-only cache (Gemma 4 31B, TP >= 8)

The 31B has 4 KV heads on its 10 global layers (head_dim 512). At TP=8 each global KV head is held by 2 ranks, at TP=16 by 4,
at TP=32 by 8, and by default every one of them stores the whole sequence. At long contexts that replicated cache is most of the
KV memory and most of the decode reads. Two options (`src/global_dcp.py`) remove the duplication; the sliding-window layers are
not changed.

- **Decode context parallelism (DCP)**, `GEMMA4_GLOBAL_DCP`, on by default (`auto`). The D ranks that hold the same global KV head
  (consecutive TP ranks, D = TP / 4) each store a different 1/D of the sequence's global K/V. Prefill writes only the rows a rank
  owns; on a later chunk the earlier tokens are all-gathered over the D ranks. Decode all-gathers Q over the D ranks, each rank
  attends over its own rows, and the partial outputs are merged exactly with their log-sum-exp, then reduce-scattered back to the
  heads of each rank. Collectives use a process group of the D ranks (`GEMMA4_GLOBAL_DCP_GROUP=tp` uses the TP group instead,
  same result, more bytes).
- **K-only cache**, `GEMMA4_KONLY_KV=1`, opt-in. On the K=V global layers, K before RoPE is exactly the k_norm weight times
  V (both norms normalize the same projection), so the cache stores V only and decode rebuilds K from it (the weight is folded into
  Q on the dimensions RoPE leaves unchanged; only the 128 rotated dimensions of K are built). It halves the global cache again.
  On trn2 the extra decode work cost about what the extra KV gained, so it is off by default.
- **How the runner sees it.** Nothing in vLLM Neuron changes and `--decode-context-parallel-size` is not used. The global layers
  declare a narrower KV row (`head_size` 512 / D, / 2 more with K-only), and vLLM's hybrid KV-cache manager gives their KV group
  a block that many times larger at the same page size (the log line `KV cache block_size resolved: ... per_group=[..., 64]` at
  TP=8). The KV budget therefore holds more tokens, and `Maximum concurrency` in the log goes up.
- Applies to Gemma 4 global layers with K=V (31B; 26B-A4B only with `GEMMA4_GLOBAL_DCP_MOE=1`, not validated on hardware) at
  one global KV head per rank and a BF16 KV cache. TP=4 (one rank per head): `auto` gives D=1, the stock path. The opt-in
  head_dim 512 NKI decode kernel (`GEMMA4_D512_DECODE=1`) is not used on these layers (it reads the full, pre-rotated cache).

Measured on a `trn2.48xlarge` (BF16, LNC=2, gmu 0.90, async scheduling, `--max-num-batched-tokens 4096`, buckets `[4096]`,
prefix caching off; every server passed the serving check [`check_serving.py`](test/integration/check_serving.py) 7/7, and no `Allocation Failure` under load). Throughput is the
plateau of `vllm bench serve` (random chat prompts, 128 output tokens, concurrency doubled until it stops rising):

| TP (devices) | `--max-model-len` | KV cap | Option | Max concurrency (log) | 15872/128 tok/s | 4000/128 tok/s |
|---|---|---|---|---|---|---|
| 8 (2) | 16384 | 0.95 | off (`GEMMA4_GLOBAL_DCP=0`) | 11.76 | 45.6 | 110.3 |
| 8 (2) | 16384 | 0.95 | DCP (default) | 13.53 | **48.8** | **131.6** |
| 8 (2) | 16384 | 0.95 | DCP + K-only | 14.63 | 47.9 | 127.3 |
| 8 (2) | 65536 | 0.50 | off | 5.07 | 27.8 | - |
| 8 (2) | 65536 | 0.50 | DCP (default) | 7.17 | **32.7** | - |
| 8 (2) | 65536 | 0.50 | DCP + K-only | 9.04 | 31.8 | - |
| 16 (4) | 16384 | 0.70 | off | 20.03 | 79.9 | 183.7 |
| 16 (4) | 16384 | 0.70 | DCP (default) | 29.13 | **91.1** | **234.9** |
| 16 (4) | 65536 | 0.70 | off | 8.93 | 44.9 | - |
| 16 (4) | 65536 | 0.70 | DCP (default) | 20.07 | **65.9** | - |
| 32 (8) | 16384 | 0.70 | off | 20.03 | 101.5 | 198.3 |
| 32 (8) | 16384 | 0.70 | DCP (default) | 31.50 | **124.4** | **348.6** |
| 8 (2) | 8192 (`--max-num-batched-tokens 8192`, buckets [4096, 8192]; "off" from an earlier run of the same configuration) | 0.60 | off / DCP | 13.78 / 15.03 | - | 140.4 / **153.8** |

Time to first token at one request (TP=8) is unchanged within 5 %: 0.45 / 0.90 / 1.95 / 6.49 / 15.0 s at 4K / 8K / 16K / 32K / 63K
tokens with DCP, against 0.45 / 0.90 / 1.98 / 6.78 / 15.8 s without.

| Variable | Default | Effect |
|---|---|---|
| `GEMMA4_GLOBAL_DCP` | `auto` | `auto`: D = TP / global KV heads (31B: 2 at TP=8, 4 at TP=16, 8 at TP=32; 1 = off at TP=4). An integer D that divides that number uses a smaller group. `0`: off (every replica stores the whole sequence). |
| `GEMMA4_KONLY_KV` | `0` | `1`: K-only cache on the K=V global layers (with or without DCP). |
| `GEMMA4_KONLY_FOLD` | `1` | K-only decode: `1` folds the k_norm weight into Q and builds only the RoPE dimensions of K; `0` builds the whole K (slower). |
| `GEMMA4_GLOBAL_DCP_GROUP` | `dcp` | `dcp`: collectives over a process group of the D ranks; `tp`: over the TP group. |
| `GEMMA4_GLOBAL_DCP_MOE` | `0` | `1`: also apply DCP / K-only to 26B-A4B (2 global KV heads); not validated on hardware. |

Changing these changes the compiled graphs; use a fresh `VLLM_CACHE_ROOT`.

### Gemma 4 E2B / E4B

The tested configuration (both models; replace the checkpoint name). The checkpoints also carry vision and audio towers, which
are not loaded, so turn multimodal inputs off:

```bash
vllm serve google/gemma-4-E4B-it \
    --served-model-name gemma4 \
    --tensor-parallel-size 4 \
    --max-model-len 8192 \
    --max-num-seqs 4 \
    --max-num-batched-tokens 512 \
    --gpu-memory-utilization 0.70 \
    --enable-prefix-caching \
    --no-async-scheduling \
    --limit-mm-per-prompt '{"image":0,"audio":0}' \
    --additional-config '{
        "neuron_config": {
            "num_batched_tokens_buckets": [512],
            "num_seqs_buckets": [1, 4],
            "on_device_sampling_config": {"all_greedy": true}
        }
    }'
```

- Default flags: the head_dim 256 sliding-window layers decode through the NKI kernel (window 512, on the runner's 640-token
  frame); the head_dim 512 global layers stay on PyTorch.
- Only the layers that compute K/V get a KV cache (E4B 24 of 42, E2B 15 of 35), so the cache is large for the HBM it takes:
  495,916 tokens for E4B at gmu 0.70 on a `trn2.3xlarge` ("Maximum concurrency 60.5x" at 8,192 tokens).
- The KV heads are replicated to fill TP=4 (E4B x2, E2B x4, on both layer types); each rank holds 1 KV head per layer.
- Time from `vllm serve` to a ready server with a cold cache on a `trn2.3xlarge`: E4B 320 s (471 s with `GEMMA4_D256_DECODE=0`),
  E2B 251 s.

### Gemma 4 26B-A4B (mixture of experts)

The same flags with `--gpu-memory-utilization 0.80`:

```bash
vllm serve google/gemma-4-26B-A4B-it \
    --served-model-name gemma4 \
    --tensor-parallel-size 4 \
    --max-model-len 8192 \
    --max-num-seqs 4 \
    --max-num-batched-tokens 512 \
    --gpu-memory-utilization 0.80 \
    --enable-prefix-caching \
    --no-async-scheduling \
    --limit-mm-per-prompt '{"image":0,"audio":0}' \
    --additional-config '{
        "neuron_config": {
            "num_batched_tokens_buckets": [512],
            "num_seqs_buckets": [1, 4],
            "on_device_sampling_config": {"all_greedy": true}
        }
    }'
```

- `NEURON_LOGICAL_NC_CONFIG=2` is required here: the MoE prefill kernel runs at LNC=2 only (at LNC=1 prefill takes the slow
  PyTorch expert path and logs a warning).
- Default paths: decode experts through the plugin's `moe_tkg` (GELU-tanh, only the routed experts up to 15 tokens per step),
  prefill experts through the vendored GELU-tanh `moe_cte` kernel, sliding-window decode attention through the NKI kernel. The
  startup log prints one line, for example `Gemma 4 MoE: 128 experts, top-8, I 176 per rank (padded 176), H 2816 (padded 3072);
  prefill=auto decode=auto router=fp32`; no `runs on the torch path` warning should follow.
- Weights per rank at TP=4 are about 13 GiB (experts 11.6 GiB with H padded to 3072). The KV cache holds 462,921 tokens on
  Trn3 at gmu 0.80.
- Time from `vllm serve` to a ready server with a cold cache on a `trn2.3xlarge`: 380 s (701 to 731 s with every MoE and
  attention path on PyTorch).

### NKI decode attention (environment flags)

Decode attention of the head_dim 256 layers runs through an NKI kernel by default; the head_dim 512 global layers of Gemma 4 stay
on PyTorch by default. Prefill attention: see [Prefill attention](#prefill-attention-environment-flags). These environment variables are read once when the model is
built, so set them before `vllm serve` or `LLM(...)`. Each flag accepts `1`/`true`/`yes`/`on` or `0`/`false`/`no`/`off`; the
**Default** column matches the `os.environ.get(...)` default in `src/model.py`.

| Variable | Default | Effect |
|---|---|---|
| `GEMMA4_D256_DECODE` | `1` | `1`: head_dim 256 layers run decode attention through `src/kernels/swa_decode.py`. Gemma 4: the 50 sliding-window layers. Gemma 3: every head_dim 256 layer (sliding and full attention; see `GEMMA4_D256_GLOBAL`). `0`: the PyTorch path of the original contrib. |
| `GEMMA4_D256_KERNEL` | `gemma4` | Kernel behind `GEMMA4_D256_DECODE`. `gemma4`: `nkilib.models.gemma4.attention.attention_tkg` from the installed nki-library 2.34. `vendored`: the patched copy in `src/kernels/nkilib_d256/`. If the installed nki-library has no `nkilib.models.gemma4`, `vendored` is used. |
| `GEMMA4_D256_PKV` | `auto` | Partitioned K load of the `gemma4` kernel. `auto`: on when the kernel's own rule recommends it (4 or more folded batches per core); `0` / `1`: force off / on. |
| `GEMMA4_SWA_KT` | `1` | Sliding-window layers: `1` loads K with one indirect DMA transpose per chunk of blocks wherever the partitioned K load runs (`src/kernels/nkilib_g4_kt/`; 4 or more folded batches per core, i.e. 4 or more sequences at TP=8), replacing the per-position PE transposes and PSUM copies; `all` also turns the partitioned load on in every bucket that allows it; `0`: the installed kernel. Cache layout unchanged. On Trn2 (31B, TP=8, 1024-token prompts, 8k max model length) decode ITL at 13 sequences 37.62 -> 36.32 ms, at 32 sequences 58.51 -> 53.21 ms; TP=4 at 13 sequences 79.87 -> 75.66 ms; the kernel's share of the step at 13 sequences fell from 11.5 to 8.3 ms. See [Accuracy](#accuracy) for the checks. |
| `GEMMA4_D256_GLOBAL` | `1` | Gemma 3 only, with `GEMMA4_D256_DECODE=1`. `1`: the full-attention (head_dim 256) layers also use the kernel, on the full or context-bucketed table. `0`: they stay on PyTorch. No effect on Gemma 4 (its global layers are head_dim 512). |
| `GEMMA4_D512_DECODE` | `0` | Gemma 4 only, opt-in. `1`: the 10 head_dim 512 global layers run decode attention through the same kernel module (no window, partitioned K load off). It lowered TPOT at 4k-token prompts and raised it at 1k-token prompts (see [Performance](#performance)), so it is a long-context option. Independent of `GEMMA4_D256_DECODE`. Needs `nkilib.models.gemma4`; without it the flag logs a warning and stays off. |
| `GEMMA4_D512_SHARD` | `sprior` | LNC=2 sharding of the global-layer kernel. `sprior`: the kernel's stock rule; small batches split the context across the two physical cores and combine the softmax. `batch`: even folded batches are split by batch instead (odd batches still split the context). Only `sprior` was run on hardware. |
| `GEMMA4_D512_MAX_TOKENS` | `16` | Decode steps with more than this many tokens (sequences x tokens per step) keep the global layers on PyTorch, to stay inside the kernel's on-chip memory estimate. |

The engine logs one line per process for the active path, for example
`Gemma 4: sliding-window decode attention uses the NKI kernel (gemma4); GEMMA4_D256_DECODE=0 selects the PyTorch path`,
`Gemma 4: head_dim 512 global decode attention uses the NKI kernel (shard=sprior)`, or
`GEMMA4_D256_DECODE=0: head_dim 256 decode attention runs on the PyTorch path`.

Steps that the kernels do not cover fall back to PyTorch automatically: an FP8 KV cache, more than 128 decode tokens per step,
more than 7 tokens per sequence per step (speculative decoding), CPU mode without the NKI simulator, and any bucket whose DMA
descriptors would exceed the 64 KiB hardware limit (logged once as `decode attention kernel refused, PyTorch fallback`).

> **The compile cache does not key on these flags or on kernel source.** When you change a flag, point `VLLM_CACHE_ROOT` at a new
> directory (or clear the old one), otherwise the engine may load graphs compiled for the other setting.

### Prefill attention (environment flags)

Prefill (prompt) attention of every model (Gemma 4 31B, E2B, E4B, 26B-A4B; Gemma 3 1B, 4B, 12B, 27B) runs through nki-library `attention_cte` by default (`src/kernels/prefill_attention.py`,
Armin Agha-Ebrahim's approach, see [Attribution](#attribution)). The installed nki-library 2.34 kernel takes
head_dim up to 512; the plugin's `NF.flash_attention` wrapper stops at 128, so the model calls the kernel directly, the same way
the wrapper does, and needs no plugin patch. The kernel handles GQA, the causal mask and the 1024-token sliding window itself.

- **Single-shot prefill** (the whole prompt in one step, `--max-num-batched-tokens` >= the prompt): the chunk's Q, K and V only.
- **Segmented prefill** (a later chunk of a longer prompt): the earlier tokens are read back from the paged KV cache and passed as
  the kernel's prior, with the valid length as a runtime tensor. Sliding-window layers read only `ceil(window / block) + 1` blocks
  (33 blocks of 32 tokens for the 1024-token window), starting at the block of the first token inside the window, so a chunk at
  token 60,000 reads about 1,100 tokens on 50 of the 60 layers of 31B. The global layers read the whole block table. Every column
  that is not a live block of the request (unallocated, the null block, or a sliding block vLLM already freed) is pointed at a live
  block before the gather; those positions are masked anyway, but reading other requests' rows there changed a greedy token on
  26B-A4B when other requests were decoding (see [Gemma 4 26B-A4B accuracy](#gemma-4-26b-a4b-accuracy)).
- KV-shared layers (E2B / E4B) attend over their source layer's K/V, and on a later chunk over the source layer's cache. Gemma 3's
  softmax scale (`query_pre_attn_scalar ** -0.5`) is folded into Q. Gemma 3 27B (head_dim 128) takes the same path, not the
  plugin's head_dim 128 wrapper, so every checkpoint has one prefill path.
- V-norm, QK-norm, RoPE and the cache write are unchanged; decode is unchanged.
- The KV-cache write and gather kernels (`src/kv_write.py`, prefill and decode) split their 128-row tiles across the two cores
  of a logical core at LNC=2; before, both cores moved every row (the same bytes twice). This cut the cache write of a
  16k-token prefill from 1.0 ms to 0.55 ms per layer at TP=32.

| Variable | Default | Effect |
|---|---|---|
| `GEMMA4_PREFILL_KERNEL` | `1` | `1`: prefill attention through `attention_cte` for every model (validated on Trn2 for Gemma 4 31B, E2B, E4B, 26B-A4B and Gemma 3 1B / 4B / 12B / 27B). `all` is accepted as a synonym (the earlier opt-in spelling). `0`: the PyTorch prefill of earlier versions (dense fp32 attention single-shot; `NF.segmented_attention`'s PyTorch path, which reads the whole padded table, for later chunks). |
| `GEMMA4_PREFILL_GLOBAL_SEG` | `1` | Full-attention (global) layers on a later chunk of a segmented prefill: `1` runs nki-library `attention_segmented_cte` over the gathered sequence, so a chunk computes over the tokens cached so far (runtime trip count) instead of the whole block table. `0`: `attention_cte` with the whole block table as the prior, whose work is set by the static prior width (`--max-model-len`) on every chunk. The installed nki-library 2.34 `attention_segmented_cte` gives wrong rows (no error) at head_dim 512 for a chunk longer than 2560 tokens (every row from 2048 on: it runs only the first 2048-key flash-attention section of the chunk), so the model calls a fixed copy (`src/kernels/nkilib_segcte/`, see [src/kernels/README.md](src/kernels/README.md#segmented-global-prefill-nkilib_segcte)), one call per chunk. TTFT and accuracy: "Segmented global prefill" under [Performance](#gemma-4-31b-vllm-neuron-032-sdk-234) and [Accuracy](#accuracy). |
| `GEMMA4_PREFILL_SEG_KERNEL` | `vendored` | Kernel of the `GEMMA4_PREFILL_GLOBAL_SEG` path. `vendored`: the fixed copy, one call per chunk up to its SBUF limit (head_dim 512: 6144 queries per call, 8192 for one folded head at LNC=2, e.g. TP=32), longer chunks in equal query slices (TP=16 with 8192-token chunks: 2 x 4096; single-shot that chunk fails to compile with `NCC_INLA001`). `stock`: the installed nki-library kernel, one call per 2048-query slice (slice `s` sees `cached + s` prior tokens), which keeps it inside its correct range; same result and TTFT within 1 %. Also the fallback when the copy cannot be imported. |
| `GEMMA4_SWA_PREFILL_KERNEL` | `vendored` | Sliding-window layers' prefill attention. `vendored`: a patched copy of the nki-library 2.34 `attention_cte` (`src/kernels/nkilib_swa_cte/`, see [src/kernels/README.md](src/kernels/README.md#sliding-window-prefill-nkilib_swa_cte-gemma4_swa_prefill_kernel)) that does per-section work only where the sliding window reaches and skips prior tiles the window cannot see; the kernel is 12-45 % faster, TTFT 1-6 % lower (Performance). `stock`: the installed kernel. The copy before `5c68928` lost rows of every chunk after the first at window 512 (E2B, E4B, Gemma 3 1B: needle checks failed from 3k tokens); fixed there, see [src/kernels/README.md](src/kernels/README.md#sliding-window-prefill-nkilib_swa_cte-gemma4_swa_prefill_kernel). Full-attention layers are not affected. |
| `GEMMA4_PREFILL_SWA_WINDOW` | `1` | `1`: sliding layers read only the trailing window of the prior. `0`: they read the whole block table (same result, more data). |
| `GEMMA4_PREFILL_QKV` | `auto` | Gemma 4 31B only (the other checkpoints keep the PyTorch projections). Prefill QKV projection through the plugin's `NF.qkv_proj` (matmul, QK RMS-norm and RoPE fused; V-norm stays in PyTorch) on layers whose fused width fits the kernel (sliding layers at TP=4, every layer at TP >= 8). `auto`: on at TP >= 8 (faster there; TP=8 together with the KV split: TTFT 4K/16K 0.449/1.975 s vs 0.462/2.034 s), off below (4 % slower at TP=4). `1` / `0` force it. See [Performance](#performance). |
| `GEMMA4_PREFILL_OPROJ` | `0` | Gemma 4 31B only. `1`: prefill output projection through `NF.o_proj` (the wrapper keeps PyTorch where the kernel does not apply). Opt-in; see [Performance](#performance). |
| `GEMMA4_MLP_CTE231` | `auto` | Prefill MLP through the vendored nki-library 2.31 CTE MLP kernel (`src/kernels/mlp_cte_231.py`) instead of the plugin's `NF.mlp` (nki-library 2.34). `auto`: dense Gemma 4 layers (not 26B-A4B, not the KV-sharing E2B / E4B, not Gemma 3) with a per-rank MLP width of at most 672 (31B at TP=32), where it is 5 % faster per layer; at TP=16 (width 1344) it is slower, so off. `1`: every Gemma 4 layer (not Gemma 3) that fits one kernel call; `0`: off. |
| `GEMMA4_KV_LNC_SPLIT` | `auto` | KV-cache write / gather kernels (`src/kv_write.py`, prefill and decode, every model): at LNC=2 split the 128-row tiles across the two cores of a logical core. `auto`: on at TP >= 8 for every model (at TP=8 decode TPOT at 8 sequences 47.4 vs 52.0 ms), and at TP=4 for Gemma 4 31B (one `trn2.3xlarge`, off / on / off / on on one instance: TTFT 3,996 / 8,000 / 15,995 tokens 0.800 / 1.612 / 3.306 s off, 0.775 / 1.562 / 3.211 s on, -3 %; decode ITL p50 at 4 sequences 45.0 -> 42.9 ms; greedy tokens identical on the 11 gate prompts). Off for the other checkpoints at TP=4 (not measured there). `1` / `0` force it. An earlier TP=4 run on a shared instance had measured the split slower (1.001 vs 0.934 s at 4K); the single-tenant A/B above replaces it. |
| `GEMMA4_KV_DMA_BUFS` | `2` | Row tiles in flight per core in the KV-cache write / gather kernels (2-4). |
| `GEMMA4_GATHER_SPREAD` | `0` | Decode KV gather of the PyTorch global-layer path (and the PyTorch decode fallback): `1` points the unallocated block-table entries at distinct cache blocks instead of all at block 0. The gathered rows of those entries are masked, so the result is unchanged. Measured on Trn2 (31B, TP=8, DCP on): no throughput change (157.6 vs 156.6 tok/s at 13 sequences, 175.8 vs 175.9 at 28; greedy rows unchanged), so it stays off. |

Not covered (PyTorch prefill is used): an FP8 KV cache on a segmented chunk, and a segmented step that holds more than one
request (the kernel takes one prior length; vLLM Neuron prefills one request per step by default).

### Prompt-length recipes (Gemma 4 31B)

With the prefill kernel, larger prefill buckets pay off. Recipes measured with prefix caching off and asynchronous scheduling
(`--async-scheduling`); one sequence (`--max-num-seqs 1`, `num_seqs_buckets: [1]`) unless the row says otherwise. Serving recipes
for several sequences at TP=16 / TP=32 are under [Performance](#gemma-4-31b-vllm-neuron-032-sdk-234):

| Tier | `--max-model-len` | `--max-num-batched-tokens` | `num_batched_tokens_buckets` | KV cap (`VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION`) | Notes |
|---|---|---|---|---|---|
| Short prompts, TP=4 (1 `trn2.3xlarge`) | 16384 | 4096 | `[1024, 2048, 4096]` | 0.15 | One sequence. The small buckets take the last part of a chunked prompt (below). `[4096, 8192]` at cap 0.20 also works and is no faster; a 16384 bucket does not fit 24 GB per core (`NCC_EOOM001`) |
| Several sequences, TP=4 | 8192 | 2048 | `[2048]` | 0.22 | `--max-num-seqs 8`, `num_seqs_buckets` [1, 4, 8], gmu 0.90; 4 sequences admitted |
| Short prompts, TP=16 / TP=32 (`trn2.48xlarge`) | 16384 | 16384 | `[4096, 8192, 16384]` | 0.10 | One graph per bucket; a prompt runs in one step |
| Long prompts, TP=16 | 63488 | 8192 | `[2048, 4096, 6144, 8192]` | 0.10 | Also set `NEURON_RT_DBG_INTRA_RDH_CHANNEL_BUFFER_SIZE=704643072`. `[2048, 8192]` is the smaller option (two graphs, same TTFT when the prompt or its last chunk is under 2048 or close to 8192 tokens) |
| Long prompts, TP=32 | 65536 | 16384 | `[2048, 4096, 6144, 8192, 12288, 16384]` | 0.10 | Also `"kv_segment_size_buckets": [8192]` in `neuron_config` (16384 is not a supported segment size) and the RDH variable above. `[2048, 8192, 16384]` is the smaller option |
| Long prompts, TP=4 | 63488 | 4096 | `[1024, 2048, 4096]` | 0.22 | A single 8192 bucket compiles but fails to load (`status=4 Allocation Failure`); the small buckets load |

**Remainder buckets for chunked prompts.** A prompt longer than `--max-num-batched-tokens` is prefilled in chunks of that size,
and the last, partial chunk runs in the smallest bucket that holds it. With a single bucket the last chunk pays for a full one:
at TP=4 with `[4096]` a 4,152-token prompt costs two 4096 graphs, the same as an 8,000-token prompt. Adding small buckets fixes
that. Time to first token (chat endpoint, one client, streaming, 8 output tokens, 5 warm-up and 30 measured requests, 20 on the
TP=4 long tier; prompt tokens as counted by the server, chat template included; TTFT p50 in seconds; every
column on one instance; a repeat of each single-bucket arm on the same instance agreed within 1 % (2 % at 62,990 tokens); every server `check_serving.py` 7/7, also with a prompt whose
last chunk lands in the small bucket):

| Prompt tokens | TP=4 `[4096]` | TP=4 `[1024, 2048, 4096]` | TP=16 `[8192]` | TP=16 `[2048, 8192]` | TP=32 `[8192]` | TP=32 MNBT 16384 `[2048, 8192, 16384]` |
|---:|---:|---:|---:|---:|---:|---:|
| 3,996 | 0.799 | 0.800 | 0.531 | 0.533 | 0.410 | 0.413 |
| 4,152 | 1.603 | **1.037** | 0.532 | 0.533 | 0.411 | 0.415 |
| 5,998 | 1.606 | **1.226** | | | | |
| 8,000 | 1.609 | 1.609 | 0.543 | 0.546 | 0.425 | 0.427 |
| 8,299 | 2.435 | **1.855** | 1.075 | **0.707** | 0.819 | **0.778** |
| 15,995 | 3.336 | 3.342 | 1.099 | 1.102 | 0.842 | **0.806** |
| 16,489 | 4.313 (long tier) | **3.667** (long tier) | 1.672 | **1.275** | 1.253 | **0.950** |
| 31,998 | 7.714 (long tier) | 7.738 (long tier) | 2.357 | 2.330 | 1.729 | **1.644** |
| 32,999 | 9.084 (long tier) | **8.167** (long tier) | 3.032 | **2.524** | 2.175 | **1.799** |
| 62,990 | 20.05 (long tier) | 19.34 (long tier) | 5.881 | 5.785 | 3.656 | **3.487** |

TP=4 rows up to 15,995 tokens are the short tier, the others the long tier (both tiers: the same TTFT at 15,995 within 1 %).
At TP=4 a 2048 bucket matters for remainders above 1024 (5,998 tokens: `[1024, 4096]` 1.607 s, `[1024, 2048, 4096]` 1.226 s).
At TP=32, `--max-num-batched-tokens 16384` (16384-token chunks, KV segment 8192) is 3-5 % faster on every chunked prompt; with
the 2048 bucket on top it is the fastest configuration in every row. At TP=16 `[2048, 4096, 8192]` measured the same as
`[2048, 8192]` at the lengths of this table except 3,996 tokens (0.297 s: the prompt runs single-shot in the 4096 graph); the
intermediate-bucket table below covers the lengths in between. Prompts that end exactly on a chunk boundary (8,000, 31,998) do not change. Greedy outputs: the extra graphs change
which graph a short prompt or the last chunk runs in, so tokens can differ at near-ties (Accuracy).

**Intermediate buckets on the TP=16 / TP=32 long tiers.** The 2048 bucket covers last chunks up to 2048 tokens; prompts (or
last chunks) of 3-7K tokens still ran in the 8192 graph, and at TP=32 those of 9-15K in the 16384 graph. Intermediate buckets
fix that. Same harness, one `trn2.48xlarge`, the long-tier settings above, TTFT p50 in seconds (prompt tokens as counted by the
server, chat template included):

| Prompt tokens | TP=16 `[2048, 8192]` | TP=16 `[2048, 4096, 6144, 8192]` | TP=32 `[2048, 8192, 16384]` | TP=32 `[2048, 4096, 6144, 8192, 12288, 16384]` |
|---:|---:|---:|---:|---:|
| 3,996 | 0.530 | **0.293** | 0.412 | **0.240** |
| 5,998 | 0.538 | **0.416** | 0.420 | **0.335** |
| 8,000 | 0.543 | 0.541 | 0.425 | 0.421 |
| 11,991 | 1.088 | **0.839** | 0.794 | **0.623** |
| 15,995 | 1.098 | 1.100 | 0.804 | 0.801 |
| 19,999 | 1.675 | **1.410** | 1.228 | **1.042** |
| 31,998 | 2.312 | 2.326 | 1.646 | 1.643 |
| 62,990 | 5.597 | 5.460 | 3.488 | 3.482 |

Every server `check_serving.py` 7/7 (also with a prompt whose last chunk lands in a small bucket); KV capacity unchanged (TP=16
123,576 tokens, TP=32 81,792). The extra graphs add compile and warm-up time with a cold cache (TP=16 791 s vs 641 s to ready, TP=32 1,001 s vs 691 s).
HF BF16 chat gate (11 prompts x 48 positions, both servers of each pair in the same job): TP=16 522/528 (max margin 0.75) vs
523/528 (0.50); TP=32 523/528 (0.50) vs 523/528 (0.50), greedy tokens identical on 11/11 prompts at TP=32 and on 5/11 at TP=16
(the others part at near-ties, as with the 2048 bucket above).

**Serving several sequences: size `--max-model-len` and the prefill buckets to the traffic.** The plugin admits at most
floor(KV tokens / `--max-model-len`) sequences, and every prompt runs in the smallest prefill bucket that holds it. Both are set by
the serving configuration, not by the model code. **Size the buckets to the prompt as the server counts it, chat template
included:** a 1,024-token user message is 1,037 tokens through the Gemma 4 chat template, so a `[1024, 4096]` server runs it in
the 4096 graph. Measured on a `trn2.48xlarge` (vLLM Neuron 0.32.0.1.3.0, TP=8 = 2 devices, KV cap 0.60, gmu 0.90, DCP on,
`--max-model-len 4352`, `--max-num-seqs 28`, 28 sequences admitted; 128 output tokens, concurrency doubled until the output rate
stops rising; peak output tok/s):

| Prefill buckets | Chat endpoint, 1,024-token message (1,037 prompt tokens) | Chat endpoint, 4,000-token message (4,013 tokens) | `/v1/completions`, 1,024 random token ids |
|---|---:|---:|---:|
| `[1024, 4096]` | 179 | 179 | **361** |
| **`[1152, 4096]`** | **342** (repeat 343; 346 at 256 clients) | 189 | 342 |
| `[1280, 4096]` | 336 | | 337 |

For chat traffic of about 1k tokens use `[1152, 4096]` (TTFT p50 at one client 0.167 s against 0.455 s); for raw-token
completions of exactly 1,024 tokens `[1024, 4096]` is 5 % faster. KV cap 0.70 with `--max-num-seqs 32` (30 admitted) measured
341-347 tok/s, the same as 28 sequences. The 4,000-token column is in the 4096 graph for every configuration; the two values
(179 / 189) are two servers on different devices of the same instance; the `[1024, 4096]` server measured 189 / 188 at chat 1k / 4k
in an earlier run on another instance, so the 4k difference is device-to-device spread, not the bucket.

Earlier measurement of the same approach, all on `/v1/completions` with random token-id prompts of exactly 1,024 or 4,000 tokens
(the prompt fits the 1024 bucket; not the chat endpoint), peak output tok/s:

| Configuration (TP=8, 2 devices, KV cap 0.60, gmu 0.90, DCP on) | KV tokens / sequences admitted | 1024 / 128 | 4000 / 128 |
|---|---|---:|---:|
| `--max-model-len 8192`, buckets `[4096, 8192]`, `--max-num-seqs 13` (earlier recipe) | 123,100 / 13 | 156.6 | 154.8 |
| `--max-model-len 5120`, buckets `[4096]`, `--max-num-batched-tokens 4096`, `--max-num-seqs 24` | 122,839 / 23 | 168.5 | 167.3 |
| `--max-model-len 4352`, buckets `[4096]`, `--max-num-seqs 28` | 122,717 / 28 | 175.9 | 175.7 |
| `--max-model-len 5120`, buckets `[1024, 4096]`, `--max-num-seqs 24` | 23 | 320.9 | 168.4 |
| `--max-model-len 4352`, buckets `[1024, 4096]`, `--max-num-seqs 28` | 28 | 354.0 | 173.6 |
| `--max-model-len 8192`, buckets `[1024, 4096, 8192]`, `--max-num-seqs 13` | 13 | 262.0 | 154.9 |

With a 1,024-token bucket, a 1,024-token prompt takes its own graph instead of the 4096 one (TTFT p50 at 4 clients 1.12 -> 0.38 s); 4k
prompts are unchanged. The same pattern holds at the other sizes (same raw-token client): TP=16 (4 devices, KV cap 0.70) `--max-model-len 5120`,
buckets `[1024, 4096]`, `--max-num-seqs 32`, `num_seqs_buckets` [1, 8, 16, 24, 32]: **566.6 / 314.2** tok/s (the
`--max-model-len 8192` recipe below: 281.6 / 277.6); TP=4 (1 device, KV cap 0.22) `--max-model-len 5120`, buckets `[1024, 2048]`:
**83.2 / 57.4** (`--max-model-len 8192`, `[2048]`: 65.9 / 52.5). For chat traffic, raise the small bucket above the templated
prompt length as in the TP=8 table above (not re-measured at TP=16 / TP=4). Eight TP=8 servers with the `[1024, 4096]` / 4352 configuration on
the 16 devices of one `trn2.48xlarge`, measured at the same time (raw-token client): 2,825 tok/s at 1024 / 128 and 1,410 at 4000 / 128 (176.5 and 88.1
per device, the same as one server alone). Prompt plus output must fit `--max-model-len` (4352 holds a 4,000-token prompt with up
to 352 output tokens); keep a larger-`--max-model-len` server for longer requests. Changing the prefill buckets changes the batch
composition of the compiled graphs, so greedy outputs differ from the earlier recipe at near-ties: 105 of 208 rows diverge
somewhere in 128 tokens (control: 1), and at the first divergence Hugging Face FP32 rates the two tokens within 0.36 nats in 23 of
24 rows checked (max 0.56) and prefers neither side (16 / 8). The chat-template gate against Hugging Face BF16 gives 332/336 on the
7 gate prompts that fit 4,352 tokens (the earlier recipe: 330/336 on the same prompts).

Gemma 4 26B-A4B (TP=4, 1 device, KV cap 0.30) with the same approach: `--max-model-len 8192`, `--max-num-seqs 24`,
`num_seqs_buckets` [1, 4, 8, 16, 24] gives 182.8 / 141.2 tok/s against 150.9 / 120.6 for the 16384 / 8-sequence recipe (greedy rows
unchanged, 2/208 against 0/208 for the control; chat gate 419/432, the same as before).

Compile time grows with each bucket (about 1.5 to 3 minutes per prefill graph at TP=4). Check the KV line in the vLLM log
(`Maximum concurrency for ... tokens per request`) after a cap change.

Example, long prompts on one `trn2.3xlarge` (62,990-token prompt: 19.3 s to first token):

```bash
export NEURON_LOGICAL_NC_CONFIG=2 NEURON_SKIP_EFA_AFFINITY=1 VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.22
vllm serve google/gemma-4-31B-it --served-model-name gemma4 --tensor-parallel-size 4 \
    --max-model-len 63488 --max-num-seqs 1 --max-num-batched-tokens 4096 \
    --no-enable-prefix-caching --async-scheduling --limit-mm-per-prompt '{"image":0,"audio":0}' \
    --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [1024, 2048, 4096], "num_seqs_buckets": [1],
                          "on_device_sampling_config": {"all_greedy": true}}}'
```

Example, short prompts on 4 devices of a `trn2.48xlarge` (16k-token prompt: 1.12 s):

```bash
export NEURON_LOGICAL_NC_CONFIG=2 NEURON_SKIP_EFA_AFFINITY=1 VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.10
export NEURON_VISIBLE_DEVICES=0-15   # 16 logical cores = 4 Trainium2 devices
vllm serve google/gemma-4-31B-it --served-model-name gemma4 --tensor-parallel-size 16 \
    --max-model-len 16384 --max-num-seqs 1 --max-num-batched-tokens 16384 \
    --no-enable-prefix-caching --async-scheduling --limit-mm-per-prompt '{"image":0,"audio":0}' \
    --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [4096, 8192, 16384], "num_seqs_buckets": [1],
                          "on_device_sampling_config": {"all_greedy": true}}}'
```

### Mixture-of-experts paths (Gemma 4 26B-A4B, environment flags)

Read once when the model is built (`src/moe.py`); an unknown value stops the build with an error. The defaults are the tested
configuration. The same cache note applies: use a fresh `VLLM_CACHE_ROOT` when you change one.

| Variable | Default | Effect |
|---|---|---|
| `GEMMA4_MOE_PREFILL` | `auto` | Prefill experts. `auto` / `cte`: the vendored GELU-tanh `moe_cte` kernel where it applies (LNC=2, BF16), else PyTorch with a one-time warning. `tkg`: the plugin's `moe_tkg` with every expert on every token (correct, about 16x the expert compute of `cte` at top-8 of 128; a fallback if `moe_cte` does not compile). `torch`: PyTorch, every expert on every token (debugging only: 5.2 tok/s at 1 client, see [Performance](#performance)). |
| `GEMMA4_MOE_DECODE` | `auto` | Decode experts. `auto` / `tkg`: `moe_tkg` where it applies (BF16), else PyTorch with a one-time warning. `torch`: PyTorch, every expert. `sel` (opt-in): `src/kernels/moe_sel_decode.py`, only the routed experts at every decode batch up to 128 tokens (each expert read once per step), else as `auto`; see [Performance](#selective-decode-moe-kernel-gemma4_moe_decodesel). |
| `GEMMA4_MOE_SELECTIVE_THRESHOLD` | `1.0` | Decode runs only the routed experts while tokens x top-k / experts is below this value (up to 15 tokens per step at 1.0), every expert above it. |
| `GEMMA4_MOE_ROUTER` | `fp32` | `fp32`: router in float32 (the router weights are BF16 in the checkpoint, so they are held exactly). `hf`: round the intermediates to BF16 as transformers does in a BF16 model. Only `fp32` was run on hardware. |
| `GEMMA4_MOE_HIDDEN_TILE` | `512` | H padding of the expert weights. `512`: 2816 -> 3072, which the prefill kernel needs (it reads whole 512-column tiles). `128`: no padding (8 % fewer expert bytes), but prefill can then not use `moe_cte`. Not run on hardware. |
| `GEMMA4_MOE_BLOCK_SIZE` | `0` | Tokens per expert block of the prefill kernel. `0`: 128 up to 1024 tokens, 256 above. |
| `GEMMA4_MOE_CTE_ACC` | `fp32` | Sum of a token's routed-expert outputs in the prefill kernel. `fp32`: float32 running sum, cast to BF16 once per rank before the TP reduction (passes the strict accuracy gate, same throughput). `bf16`: the stock kernel's BF16 running sum (one rounding per expert); debugging / comparison only. |

The router, the dense MLP and the expert outputs of each layer are combined as transformers does; see
[src/README.md](src/README.md#gemma-4-26b-a4b-mixture-of-experts).

### Faster restarts

Compiled graphs are cached under `VLLM_CACHE_ROOT`. To also reuse the traced and compiled PyTorch artifacts on restart, set:

```bash
export TORCH_CACHING_PRECOMPILE=1
export TORCHINDUCTOR_AUTOGRAD_CACHE=1
```

Measured engine start of Gemma 4 on a `trn2.3xlarge` with vLLM Neuron 0.32:

| Configuration | Cold cache | Warm restart (both variables set) |
|---|---|---|
| Minimal configuration | 530 s (610 s with `GEMMA4_D256_DECODE=0`) | 181 to 191 s |
| Throughput configuration (3 decode context buckets) | 1,502 s | 190 s |

## Compatibility Matrix

| Model / instance | SDK 2.34 (vLLM Neuron 0.32.0.1.3.0): what was tested | SDK 2.33 (vLLM Neuron 0.29.0.1.2.0) | 2.32 and earlier |
| ---------------- | ----------------------------------- | ------------------------------- | ---------------- |
| Gemma 4 31B, Trn2 (`trn2.3xlarge`, TP=4, LNC=2) | Working: integration tests pass at `ade7f76` with the current defaults (`test_model.py`); HF argmax gate and serving check with the prefill kernel | Working (original contrib, PyTorch attention; not re-tested with the later changes) | Not tested |
| Gemma 4 31B, Trn2 (`trn2.48xlarge`, TP=16 / TP=32, LNC=2) | Working: integration tests pass at `ade7f76` with the current defaults (`test_model.py`, `GEMMA4_TEST_TP=16` and `32`: DCP, fused QKV, KV split, and at TP=32 the 2.31 MLP on); serving check up to 63k-token prompts | Not tested | Not tested |
| Gemma 4 E4B, Trn2 (`trn2.3xlarge`, TP=4, LNC=2) | Working: integration tests pass at `ade7f76` with the current defaults (`test_model.py`); HF argmax gate and serving check with the prefill kernel | Not supported | Not supported |
| Gemma 4 E2B, Trn2 (`trn2.3xlarge`, TP=4, LNC=2) | Working: integration tests pass at `ade7f76` with the current defaults (`test_model.py`); HF argmax gate and serving check with the prefill kernel | Not supported | Not supported |
| Gemma 4 26B-A4B, Trn2 (`trn2.3xlarge`, TP=4, LNC=2) | Working: integration tests pass at `ade7f76` with the current defaults and with `GEMMA4_MOE_DECODE=sel` (`test_model_gemma4_moe.py`); strict HF gate on chat-templated prompts with the prefill kernel, see [Accuracy](#gemma-4-26b-a4b-accuracy) | Not supported | Not supported |
| Gemma 3 12B, Trn2 (`trn2.3xlarge`, TP=4, LNC=2) | Working: integration tests pass at `ade7f76` with the current defaults (`test_model_gemma3.py`); HF argmax gate and serving check with the prefill kernel | Not tested | Not tested |
| Gemma 3 4B, Trn2 (`trn2.3xlarge`, TP=4, LNC=2) | Working: HF argmax gate and serving check with the prefill kernel at `840c579` (no integration file; the later sliding-window prefill and decode default changes were not re-run on this checkpoint; Gemma 3 12B runs the same head_dim 256 path in its integration file at `ade7f76`) | Not tested | Not tested |
| Gemma 3 27B (head_dim 128), Trn2 (`trn2.3xlarge`, TP=4, LNC=2) | Working: as Gemma 3 4B (prefill kernel at head_dim 128; decode in PyTorch) | Not tested | Not tested |
| Gemma 3 1B (`--hf-overrides`), Trn2 (`trn2.3xlarge`, TP=4, LNC=2) | Working: as Gemma 3 4B (decode MLP uses a traceable PyTorch GELU: hidden size 1152 is outside the NKI MLP kernel tiling); serving check 7/7 at 3k to 16k tokens with the window-512 fix (`5351b9c`) | Not tested | Not tested |
| Gemma 4 31B, Trn3 (`trn3-dev1.48xlarge`, one device, TP=4, LNC=2) | Working: integration tests pass at `f0d2893` (12-22, before the later prefill / decode default changes; SDK 2.34 DLC) (`test_model.py`); the HF argmax gate on Trn3 predates the prefill kernel (PyTorch prefill, code of #304) | Not tested | Not tested |
| Gemma 4 E4B, Trn3 (`trn3-dev1.48xlarge`, one device, TP=4, LNC=2) | Working: integration tests pass at `f0d2893` (12-22, before the later prefill / decode default changes; SDK 2.34 DLC) (`test_model.py`); HF argmax gate predates the prefill kernel (PyTorch prefill, code at `241688b`) | Not supported | Not supported |
| Gemma 4 E2B, Trn3 (`trn3-dev1.48xlarge`, one device, TP=4, LNC=2) | Working: integration tests pass at `f0d2893` (12-22, before the later prefill / decode default changes; SDK 2.34 DLC) (`test_model.py`); HF argmax gate predates the prefill kernel (PyTorch prefill, code at `241688b`) | Not supported | Not supported |
| Gemma 4 26B-A4B, Trn3 (`trn3-dev1.48xlarge`, one device, TP=4, LNC=2) | Working: integration tests pass at `f0d2893` (12-22, before the later prefill / decode default changes; SDK 2.34 DLC) (`test_model_gemma4_moe.py`, including the 12 recorded greedy tokens); teacher-forced gate predates the prefill kernel and the float32 expert sum (PyTorch prefill, code at `241688b`); strict gate run on Trn2 | Not supported | Not supported |
| Gemma 3 12B, Trn3 (`trn3-dev1.48xlarge`, one device, TP=4, LNC=2) | Working: integration tests pass at `f0d2893` (12-22, before the later prefill / decode default changes; SDK 2.34 DLC) (`test_model_gemma3.py`); HF argmax gate predates the prefill kernel (PyTorch prefill, code of #304) | Not tested | Not tested |

"Current defaults" means the defaults of this PR head: prefill attention through `attention_cte` (`GEMMA4_PREFILL_KERNEL=1`)
with the vendored sliding-window copy (`GEMMA4_SWA_PREFILL_KERNEL=vendored`, including the window-512 fix) and the segmented
global-layer path (`GEMMA4_PREFILL_GLOBAL_SEG=1`), head_dim 256 NKI decode attention with the DMA-transpose K load
(`GEMMA4_D256_DECODE=1`, `GEMMA4_SWA_KT=1`), the MoE kernels with the float32 expert sum on 26B-A4B, the LNC-split KV kernels
(`auto`: 31B at TP >= 4, every model at TP >= 8), and at TP >= 8 the fused prefill QKV and global-layer DCP (`auto`; at TP=4
fused QKV is off and DCP is D=1, the stock path). `ade7f76` is the commit the integration tests ran at; later commits of this
PR change only this README. The integration-test commands and durations are under [Integration tests](#integration-tests-trn2).

SDK 2.34: tested in the vLLM virtual environment of the Neuron Deep Learning AMI for SDK 2.34 as shipped (vLLM 0.32.0, vLLM Neuron
0.32.0.1.3.0, torch 2.13.0, transformers 5.17.0, nki 0.8.0 with nki-library 2.34), with only this folder installed. The original
Gemma 4 configuration ran unchanged on 0.32; no code change was needed to move from 0.29.

Trn3: one device of a `trn3-dev1.48xlarge` (Trn3 UltraServer), 4 logical cores at LNC=2, TP=4, on the Neuron DLC for SDK 2.34
(`pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`: vLLM Neuron 0.32.0.1.3.0, neuronx-cc
2.29.16866.0, nki 0.8.0, transformers 5.17.0), with only this folder installed. The kernels compiled and ran on Trn3 unchanged. At `f0d2893`
all three integration files passed there as one pytest session (see [Integration tests](#integration-tests-trn2)); the
sliding-window prefill copy, the segmented global prefill, the DMA-transpose K load and the TP=4 KV split became defaults after
that and were not run on Trn3. The HF argmax gates and the timings on Trn3 were measured before the prefill kernel.

E2B, E4B and 26B-A4B need the KV sharing, per-layer embedding and MoE code added after the SDK 2.33 release of this folder, and
the MoE prefill kernel needs nki-library 2.34; they are not supported on 2.33.

SDK 2.33: tested on the Neuron DLC `pytorch-inference-vllm-neuronx:0.29.0.1.2.0-neuronx-py314-sdk2.33.0-ubuntu26.04` as shipped
(vLLM 0.29.0, vLLM Neuron 0.29.0.1.2.0, transformers 5.17.0), with only this folder installed, before the NKI decode kernels and
Gemma 3 support were added, so with PyTorch attention for prefill and decode. The kernels use nki-library 2.34 and were not
tested on 0.29; on that release, set `GEMMA4_D256_DECODE=0 GEMMA4_PREFILL_KERNEL=0` to run the configuration that was tested
(the TP >= 8 options did not exist then; only TP=4 was tested).

| Feature | Status |
|---|---|
| Text generation, chunked (segmented) prefill | ✅ |
| Strict JSON output (structured outputs) | ✅ with synchronous scheduling (HTTP 500 with asynchronous scheduling on 0.29; not re-tested on 0.32) |
| Prefix caching | ✅ (the prefill-kernel timings were measured with prefix caching off) |
| BF16 | ✅ |
| Tensor parallelism | ✅ TP=4; Gemma 4 31B also TP=16 and TP=32 on `trn2.48xlarge` (E2B / E4B / 26B-A4B also checked at TP=2 / TP=4 on CPU) |
| NKI prefill attention (`GEMMA4_PREFILL_KERNEL`, default on) | ✅ every model on 0.32, Trn2: Gemma 4 31B at TP=4 / 16 / 32, single-shot and segmented, prompts up to 63k tokens; E2B, E4B, 26B-A4B and Gemma 3 1B / 4B / 12B / 27B at TP=4, prompts up to 8k tokens (2048-token chunks); Trn3: integration tests of every file pass at `f0d2893`, accuracy gates not re-run |
| Several sequences per server (`--max-num-seqs` 4) | ✅ outputs identical to single-request decoding (0.29) |
| `--max-num-seqs` 8 | ✅ on 0.32 with the [throughput configuration](#throughput-configuration-gemma-4-31b) |
| NKI decode attention, head_dim 256 layers (`GEMMA4_D256_DECODE`, default on) | ✅ Gemma 4 31B, E2B, E4B, 26B-A4B and Gemma 3 4B / 12B on 0.32 (Trn2; Gemma 4 31B, E2B, E4B, 26B-A4B and Gemma 3 12B also on Trn3); Hugging Face argmax agreement equal to the PyTorch path (see Accuracy) |
| NKI decode attention, head_dim 512 global layers (`GEMMA4_D512_DECODE=1`, default off) | ✅ Gemma 4 on 0.32 (compiles and serves; faster only at long contexts) |
| Decode context buckets (`decode_context_length_buckets`) | ✅ Gemma 4 on 0.32 |
| Gemma 3 text checkpoints | ✅ gemma-3-4b-it, gemma-3-12b-it, gemma-3-27b-it on 0.32 |
| Gemma 4 KV sharing, per-layer input embeddings, double-width MLP (E2B, E4B) | ✅ on 0.32 (Trn2 and Trn3) |
| Gemma 4 MoE (26B-A4B): `moe_tkg` decode, vendored GELU-tanh `moe_cte` prefill | ✅ on 0.32 (Trn2 and Trn3) |
| FP8 KV cache | ❌ the plugin rejects `--kv-cache-dtype fp8` with prefix caching because segmented prefill cannot read a non-packed FP8 cache, and the packed layout is not implemented for this model |
| FP8 weights (compressed-tensors checkpoints) | ❌ not implemented; see the TODO below |
| Vision and audio inputs | ❌ |

## Accuracy

**Method.** Greedy tokens from the full model on Neuron are compared with the Hugging Face reference (transformers 5.17, CPU, BF16
weights, FP32 logits), teacher-forced on the Neuron-generated sequence. At each position the margin is the reference's best logit
minus its logit for the Neuron token; margin 0 means the Neuron token is the reference's argmax.

**vLLM Neuron 0.32 (SDK 2.34).** 9 prompts of 17 to 7,060 tokens (most of them longer than the 1024-token sliding window), sent 3
at a time so that decode runs at an odd batch; the first 48 (Gemma 4 31B) or 64 (Gemma 3) generated tokens of each are checked.

| Model | Configuration | Argmax agreement | Max margin (logits) |
|---|---|---|---|
| Gemma 4 31B | minimal configuration, PyTorch attention (`GEMMA4_D256_DECODE=0`) | 427/432 | 0.875 |
| Gemma 4 31B | head_dim 256 NKI decode + `decode_context_length_buckets` [2048, 4096, 8192] | 426/432 | 0.875 |
| Gemma 3 12B | Gemma 3 configuration, PyTorch attention (`GEMMA4_D256_DECODE=0`) | 576/576 | 0.000 |
| Gemma 3 12B | Gemma 3 configuration, head_dim 256 NKI decode (default) | 576/576 | 0.000 |
| Gemma 3 4B | Gemma 3 configuration, head_dim 256 NKI decode (default) | 574/576 | 0.25 |
| Gemma 3 27B | Gemma 3 configuration (head_dim 128: PyTorch attention) | 574/576 | 0.25 |
| Gemma 3 1B | Gemma 3 configuration with `--hf-overrides`, head_dim 256 NKI decode (default) | 571/576 | 0.25 |

The Gemma 3 1B, 4B and 27B disagreements are near-ties (margin 0.25 or less).

**Prefill attention kernel (Gemma 4 31B).** Same reference (32 threads), with the 9 prompts in the model's chat template (the gate
used for 26B-A4B, below; 26 to 7,067 prompt tokens), first 48 tokens, minimal configuration (512-token prefill chunks, so every
prompt above 512 tokens runs the segmented kernel path with the windowed prior):

| Configuration | HF BF16 | HF FP32 |
|---|---|---|
| prefill kernel on (default) | 425/432, max margin 0.50 | 425/432, max margin 0.37 |
| `GEMMA4_PREFILL_KERNEL=0` (PyTorch prefill, the previous default) | 426/432, max margin 0.50 | 426/432, max margin 0.21 |
| prefill kernel + `GEMMA4_PREFILL_QKV=1` | 426/432, max margin 0.25 | |
| current defaults (at TP=4 the KV split and QKV fusion are off; vendored 2.31 MLP code present, not used at TP=4), re-run | 427/432, max margin 0.50 | 426/432, max margin 0.205 |
| + `GEMMA4_KV_LNC_SPLIT=1` | 427/432, max margin 0.50 | 426/432, max margin 0.205 |

**Sliding-window prefill kernel (`GEMMA4_SWA_PREFILL_KERNEL=vendored`, default).** Same chat-template gate, HF BF16 (32
threads), servers of the TTFT runs above: TP=4 short tier vendored 426/432, max margin 0.25, stock 426/432, max margin 0.25,
and the two servers' greedy tokens are identical on 9/9 prompts; TP=16 long tier vendored 427/432, max margin 0.50; TP=32 long
tier vendored 429/432, max margin 0.50 (tokens identical to stock on 9/9). Every mismatch is a near-tie.

**Segmented global prefill (`GEMMA4_PREFILL_GLOBAL_SEG=1` with the fixed copy, default).** Same chat-template gate, HF BF16
(32 threads), TP=4 servers of the TTFT runs (4096-token chunks, so the 3,547- and 7,067-token prompts run the global segmented
path): `--max-model-len 63488` 428/432, max margin 0.50; `--max-model-len 16384` 430/432, max margin 0.25. Every mismatch is a
near-tie. `check_serving.py` 7/7 on every server. With the stock kernel called once per 4096-token chunk (no slicing) the same
gate gave 418/432 with a 30-logit margin, which is why the model does not call the installed kernel that way.

The two default arms generate identical tokens on 6 of 9 prompts; the other 3 part at near-ties (positions 6, 22 and 37). The
long-context gate of the timing runs (needle at 5 / 50 / 95 % of 16k- and 63k-token prompts) passed on every server, TP=4 to 32.

**Remainder prefill buckets and the KV split at TP=4.** Same chat-template gate, HF BF16, 32 threads, every server of one
comparison scored in the same job on one host, with two extra prompts (4,412 and 8,506 tokens) whose last chunk runs in a small
bucket (11 prompts x 48 = 528 positions). TP=4: `[4096]` 526/528 (max margin 0.125), `[1024, 4096]` and `[1024, 2048, 4096]`
526/528 (0.25), long tier `[4096]` and `[1024, 2048, 4096]` both 523/528 (0.50); KV split off / on 526/528 each, greedy tokens
identical on 11/11 prompts. TP=16 long tier `[8192]` 526/528 (0.25), `[2048, 8192]` 522/528 (0.75), `[2048, 4096, 8192]` 522/528
(0.50); TP=32 `[8192]` 524/528, `[2048, 8192]` 523/528, `--max-num-batched-tokens 16384` `[8192, 16384]` 524/528 and
`[2048, 8192, 16384]` 523/528 (all 0.50). TP=8 (`--max-model-len 4352`, 7 prompts that fit, 336 positions): `[1024, 4096]`
331/336 (0.75), `[1152, 4096]` 333/336 (0.50). The extra graphs change the graph that short prompts and last chunks run in, so
some prompts part at near-ties (6 to 11 of 11 identical against the single-bucket server); every mismatch has a margin of 0.75 or
less, and the two remainder-bucket prompts score 47-48 of 48 on every server.

**Global-layer decode context parallelism (Gemma 4 31B, `GEMMA4_GLOBAL_DCP=auto`).** Same chat-template gate, HF BF16, on a
`trn2.48xlarge`: TP=8 (`--max-model-len 8192`, buckets [4096, 8192], 13 sequences) **425/432, max margin 0.375** (the same
configuration without DCP: 426/432, max margin 0.375); TP=16 (`--max-model-len 16384`, 4096-token chunks) **426/432, max
margin 0.25**. Against the run without DCP, 6 of 9 prompts generate identical tokens; the others part at near-ties. The
serving check ([`check_serving.py`](test/integration/check_serving.py), 7/7), including the 16k- and 63k-token needle prompts, passed on all 21 DCP, K-only and baseline servers of the
measurement that started (TP=8, 16 and 32).

**DMA-transpose K load (Gemma 4 31B, `GEMMA4_SWA_KT=1`).** TP=8 on a `trn2.48xlarge` (`--max-model-len 8192`, buckets
[4096, 8192], 13 sequences, DCP on). Same chat-template gate, HF BF16: `GEMMA4_SWA_KT=0` 426/432, `GEMMA4_SWA_KT=1` **426/432**,
max margin 0.50 for both. The same 9 prompts decoded inside a 32-sequence decode step (29 other long requests running): 428/432
for both settings. Greedy rows of 104 chat prompts (128 tokens, 13 concurrent) match the `GEMMA4_SWA_KT=0` server on 207 of 208
rows (the `0` server against itself: 206 of 208). Standalone kernel runs on Trn2 give the same output as the stock kernel bit for
bit at 13, 24 and 32 sequences. Inside the served decode graph the 32-sequence bucket rounds differently (about 45 % of 104 rows
part from the `GEMMA4_SWA_KT=0` rows within 128 tokens, at tokens where the two candidates are close); against Hugging Face FP32
teacher-forcing on those rows the two settings are equally close (mean |logprob difference| 0.0068 with `1`, 0.0071 with `0`).
The serving check passed 7/7 on every server.

**Prefill attention kernel, the other models** (Trn2, TP=4, `--max-model-len 16384`, `--max-num-batched-tokens 2048`, buckets
[512, 2048], `--max-num-seqs 8`). Same chat-template gate (9 prompts, 23 to 7,067 tokens, so prompts above 2,048 tokens run the
segmented path), Hugging Face BF16 on 32 threads, kernel on and off measured in the same session; every server also passed the
serving check ([`check_serving.py`](test/integration/check_serving.py): capital, arithmetic, a needle at 5 / 50 / 95 % of the
prompt) 7/7:

| Model | Prefill kernel on (default) | `GEMMA4_PREFILL_KERNEL=0` |
|---|---|---|
| Gemma 4 E2B | 430/432, max margin 0.125 | 430/432, max margin 0.125 |
| Gemma 4 E4B | 430/432, max margin 0.125 | 430/432, max margin 0.50 |
| Gemma 4 26B-A4B | 426/432, max margin 0.875 (HF FP32: 428/432, max 0.72) | 420/432, max margin 0.75 (HF FP32: 421/432, max 0.23) |
| Gemma 3 1B | 431/432, max margin 0.25 | 432/432 |
| Gemma 3 4B | 431/432, max margin 0.25 | 428/432, max margin 0.25 |
| Gemma 3 12B | 430/432, max margin 0.25 | 431/432, max margin 0.25 |
| Gemma 3 27B | 432/432 | 432/432 |

**The gathered prior must hold only live blocks (26B-A4B).** Before the fix described under
[Prefill attention](#prefill-attention-environment-flags), 26B-A4B with the kernel scored 423-424/432 with one 4-logit miss: the
3,545-token prompt (prefilled as 2,048 + 1,497 tokens) gave " hyd" where Hugging Face (BF16 and FP32) gives " **", on three
fresh servers. The same prompt sent alone gave " **"; it flipped only when another request was decoding while its second chunk
ran, and teacher-forced single requests always agreed with Hugging Face. With the kernel on the sliding layers only, or with the
kernel off on segmented chunks, it never flipped, which leaves the global layers' segmented path. The global layers gather the
whole block table, and the unallocated columns pointed at the null block, which the padding rows of the concurrent decode steps
write. Those rows are beyond `prior_used_len` and masked, yet they changed the result; pointing every column that is not a live
block of the request at a live block removed the flip (" **" in every concurrency case, gate below). With 512-token chunks the
flip did not occur (428/432, max 0.75, before the fix). Gemma 4 31B with the fix and 2048-token chunks (`--max-model-len 8192`, KV cap 0.22): 425/432, max margin 0.75, and " **" in
every concurrency case of the same probe.

**Trn3** (`trn3-dev1.48xlarge`, one device, TP=4, LNC=2), same method and prompts:

| Model | Configuration | Argmax agreement |
|---|---|---|
| Gemma 4 31B | PyTorch attention (`GEMMA4_D256_DECODE=0`) | 427/432 |
| Gemma 4 31B | head_dim 256 NKI decode (default) | 427/432 |
| Gemma 3 12B | PyTorch attention (`GEMMA4_D256_DECODE=0`) | 576/576 |
| Gemma 3 12B | head_dim 256 NKI decode (default) | 573/576 |

For Gemma 4 the disagreements are near-ties of the BF16 model, not an effect of the kernel: both arms disagree at the same places
(prompt 0 position 2, margin 0.875; prompt 1 position 8, 0.375; prompt 5, 0.5; prompt 6, 0.125 to 0.25). The kernel arm has one
extra near-tie (prompt 2 position 44, margin 0.125). The kernel computes softmax probabilities in BF16 where the PyTorch path uses
FP32.

A longer token comparison of the two Gemma 4 paths (256 greedy tokens per prompt, same 9 prompts) gave 4 of 9 identical sequences.
In the other 5, the first different token (positions 18 to 167) was a near-tie: teacher-forced on the shared prefix, the
log-probability gap between the two candidates was 0.013 to 0.293 nats, and 2 of the 5 favoured the kernel's token.

**vLLM Neuron 0.29 (SDK 2.33), original contrib, PyTorch attention.** Across 72 generated tokens on three prompts, every Neuron
token was the reference's argmax (margin 0.000). This smaller set (24 tokens each) is easier than the 0.32 set above.

| Prompt tokens | Covers | Argmax agreement |
|---|---|---|
| 5 | basic path | 24/24 |
| 881 | crosses one 512-token prefill segment | 24/24 |
| 2372 | crosses the 1024-token sliding window and several segments | 24/24 |

### Gemma 4 E2B / E4B accuracy

Same method and the same 9 prompts (up to 7,060 tokens, so the prompts cross several 512-token prefill segments and the
512-token window, which exercises the KV-shared layers' reads of the segmented cache), first 64 generated tokens each. Gate:
argmax agreement at the level of the 31B, every disagreement a near-tie.

| Model | Instance | Configuration | Argmax agreement | Max margin (logits) |
|---|---|---|---|---|
| Gemma 4 E4B | Trn2 | PyTorch attention (`GEMMA4_D256_DECODE=0`) | 569/576 | 0.625 |
| Gemma 4 E4B | Trn2 | head_dim 256 NKI decode (default) | 571/576 | 0.625 |
| Gemma 4 E2B | Trn2 | head_dim 256 NKI decode (default) | 574/576 | 0.188 |
| Gemma 4 E4B | Trn3 | head_dim 256 NKI decode (default) | 570/576 | 0.625 |
| Gemma 4 E2B | Trn3 | head_dim 256 NKI decode (default) | 571/576 | 0.312 |

### Gemma 4 26B-A4B accuracy

**Gate.** The method above (Neuron greedy tokens teacher-forced through Hugging Face, argmax agreement, every disagreement a
near-tie), with the 9 prompts of the same topics and lengths (23 to 7,067 tokens) **wrapped in the model's chat template**, 48
greedy tokens each. Pass: at least about 426/432 and a max margin of about 1 logit or less, the level of the 31B.

| Configuration (Trn2) | HF BF16, 32 threads | HF BF16, 8 threads | HF FP32 | Result |
|---|---|---|---|---|
| **default** (`moe_cte` prefill with a float32 expert sum, `moe_tkg` decode, head_dim 256 NKI decode) | **427/432, max 0.50** | **426/432, max 1.25** | **424/432, max 0.33** | pass |
| default with `GEMMA4_MOE_CTE_ACC=bf16` (expert sum rounded to BF16 after every expert) | 416/432, max 1.94 | 421/432, max 1.38 | 423/432, max 0.79 | fails on count |
| every MoE and attention path on PyTorch (debugging) | 419/432, max 2.00 | 422/432, max 1.00 | 417/432, max 1.39 | fails on count |

`GEMMA4_MOE_DECODE=sel` against the default, the same 9 prompts and method, measured on another setup (one device of a
`trn2.48xlarge` at `c41ae72` with this kernel, the configuration of [Gemma 4 26B-A4B](#gemma-4-26b-a4b-mixture-of-experts),
Hugging Face scored on that instance's host CPUs with transformers 5.17, 32 threads):

| Configuration (Trn2, `c41ae72`, other setup) | HF BF16, 32 threads | HF FP32 |
|---|---|---|
| default | 417/432, max 1.44 | 427/432, max 0.96 |
| default with `GEMMA4_SWA_KT=0` (greedy tokens identical to the default, 9/9) | 417/432, max 1.44 | 427/432, max 0.96 |
| `sel` | 419/432, max 1.13 | 424/432, max 0.59 |
| `sel`, second server (`--max-num-seqs 32`, `num_seqs_buckets` [1, 4, 8, 16, 32]) | 421/432, max 1.13 | 424/432, max 1.24 |

On that setup the default path scores 417/432 BF16 instead of the 427/432 of the table above, with the same code paths and
every mismatch a near-tie (<= 1.44); the Hugging Face BF16 reference depends on the host (it already moves with the
thread count above). `sel` is within the spread of the default there: BF16 419 / 421 against 417, FP32 424 against 427,
all margins <= 1.24. Two `sel` servers already differ on all 9 greedy dumps (from position 13 to 190). `sel` stays opt-in.

The float32 sum over a token's 8 routed experts in the prefill kernel (`src/kernels/README.md`) is what closes the gap: with a
BF16 running sum, each token's sum is rounded once per expert, and over 30 layers that moves the output enough to flip
near-ties. It beats the PyTorch expert path as well, whose expert outputs are summed in BF16. It costs no measurable throughput
(see [Performance](#performance)), so it is the default and `GEMMA4_MOE_CTE_ACC=bf16` is kept only as a debugging / comparison
switch.

**Why chat-templated prompts.** 26B-A4B is instruction-tuned. On the raw completion prompts of the other models
("Question: ... Answer:", no chat template) it falls into repetition loops, where many candidate tokens have nearly the same
score; there a tiny difference sends the two greedy streams down different paths, and the later positions are scored on
diverged text. On those prompts the BF16 reference is not reproducible either: scoring the same Neuron output with Hugging Face
BF16 on 32, 16 and 8 CPU threads gives 426, 419 and 414 of 432 (max 1.1, 9.3 and 8.0 logits) for the all-PyTorch path, and
Hugging Face BF16's own greedy output, scored by the same gate, gets only 409/432 (max 13.7) on 32 threads and 409/432 against
Hugging Face FP32. For the default configuration the raw prompts give 419, 423 and 420 of 432 (32 / 16 / 8 threads; 417, 421 and 414 with
`GEMMA4_MOE_CTE_ACC=bf16`) and 427/432 against Hugging Face FP32, with large maxima in the repetition loops. With the chat
template the outputs are ordinary answers and no position has a large margin.

**Secondary diagnostic: teacher-forced on the Hugging Face FP32 greedy output.** Hugging Face FP32 generates 48 greedy tokens
per raw prompt (394 tokens; one prompt stops at end-of-sequence after 10) and Neuron is fed the same prefix, so both sides always
see the same text. Measured with the BF16 expert sum (before the float32 sum became the default): Trn2 381/394 (max 2.98),
Trn3 388/394 (max 4.11), Hugging Face BF16 384/394 (max 7.94). Repeated greedy requests give identical tokens on the default
configuration.

**Prefill bucket padding.** The runner pads a prefill step to its 512-token bucket with token 0 at the position of the last real
token, so a 20-token prompt carries about 490 identical padding rows. Those rows must not be routed: `moe.py` marks a row as
padding when its position repeats the previous row's (`torch_ops.prefill_padding_mask`) and gives it zero routing weights before
the expert mapping of the `moe_cte` path, as the plugin's own MoE models do with their padding mask. Without that, the
default configuration's greedy output was not deterministic on Trn2 (identical requests returned different first tokens). `test_moe_model_cpu.py::test_bucket_padding_rows_take_no_expert` checks it.

## Performance

All numbers in this section are from one `trn2.3xlarge` (one Trainium2 chip, TP=4, LNC=2, BF16), except the Trn3 subsection;
greedy decoding, synchronous scheduling, `vllm bench serve` with random prompts (no prefix reuse) and one run per cell. `c` is the number of concurrent clients,
tokens/s is the aggregate output throughput, and TPOT is the time per output token after the first one.

### Gemma 4 31B, vLLM Neuron 0.32 (SDK 2.34)

**Prefill attention kernel (`GEMMA4_PREFILL_KERNEL=1`, default), time to first token at one client.** Chat endpoint, streaming,
8 output tokens, 5 warm-up and 30 measured requests per cell, prefix caching off, asynchronous scheduling, one sequence. Every
server passed the serving check ([`check_serving.py`](test/integration/check_serving.py): health, model listed, capital of
France, 2 + 2, a needle at 5 / 50 / 95 % of the context) 7/7. TP=4 is one `trn2.3xlarge`; TP=16 and TP=32 are 4 and 8 Trainium2 devices of a
`trn2.48xlarge` (LNC=2). "Before" is the same folder without the prefill kernel (PyTorch prefill attention), measured the same way
with the largest buckets that compiled.

| Prompt (tokens) | TP=4 (1 device) | before | TP=16 (4 devices) | before | TP=32 (8 devices) | before |
|---|---:|---:|---:|---:|---:|---:|
| 4,000 | 0.904 s | 2.84 s | 0.291 s | 0.360 s | 0.233 s | 0.271 s |
| 8,000 | 1.79 s | 5.67 s | 0.551 s | 0.878 s | 0.424 s | 0.576 s |
| 16,000 | 3.58 s | 11.3 s | 1.12 s | 2.73 s | 0.839 s | 1.57 s |
| 32,000 | 10.9 s | 108 s | 2.93 s | 27.8 s | 2.17 s | 14.3 s |
| 63,000 | 22.6 s | 213 s | 5.84 s | 53.9 s | 4.34 s | 28.6 s |

Configurations ([Prompt-length recipes](#prompt-length-recipes-gemma-4-31b)): TP=4 `--max-model-len 16384`, buckets `[4096]`
(16k and below) and `--max-model-len 63488`, buckets `[4096]`, KV cap 0.22 (32k and 63k; a single 8192 bucket compiles but fails
to load, `status=4 Allocation Failure`); TP=16 / TP=32 the short tier up to 16k and the long tier above.

**Segmented global prefill (`GEMMA4_PREFILL_GLOBAL_SEG=1`, default).** Same method (chat, 8 output tokens, 5 warm-up and 30
measured requests, TTFT p50 in seconds), one `trn2.3xlarge` (TP=4), all three arms on the same instance. "Before" is
`GEMMA4_PREFILL_GLOBAL_SEG=0`; "sliced" is the stock kernel per 2048-query slice (`GEMMA4_PREFILL_SEG_KERNEL=stock`); "default" is
the fixed copy, one call per chunk. Every server passed `check_serving.py` 7/7.

| Configuration | Prompt | before (`=0`) | sliced (stock kernel) | **default (fixed copy)** |
|---|---|---:|---:|---:|
| `--max-model-len 63488`, buckets [4096], KV cap 0.22 | 16,000 | 4.972 | 3.463 | **3.451** |
| | 32,000 | 11.718 | 8.452 | **8.464** |
| | 63,000 | 24.334 | 20.530 | **20.543** |
| `--max-model-len 16384`, buckets [4096], KV cap 0.15 | 4,000 | 0.905 | 0.825 | **0.820** |
| | 8,000 | 1.809 | 1.662 | **1.650** |
| | 16,000 | 3.797 | 3.499 | **3.508** |

The 32,000-token series drifts upward over the 30 runs on every arm (median of the first 6 runs: before 9.97, sliced 7.47,
default 7.44 s). The fixed copy and the sliced call are equal in TTFT (within 1 %); the copy lets the kernel be called once per
chunk, as designed.

TP=16 and TP=32 (4 and 8 Trainium2 devices of one `trn2.48xlarge`, LNC=2, long tier: `--max-model-len` 63488 / 65536, buckets
[8192], KV cap 0.10), measured with the sliced call (stock kernel), which has the same TTFT as the default above:

| Prompt | TP=16 before (`=0`) | TP=16 `=1` (sliced) | TP=32 before (`=0`) | TP=32 `=1` (sliced) |
|---|---:|---:|---:|---:|
| 16,000 | 1.454 | **1.147** | 1.052 | **0.892** |
| 32,000 | 2.881 | **2.413** | 2.108 | **1.854** |
| 63,000 | 5.763 | **5.332** | 4.197 | **4.014** |

The gain is largest at 16-32K: with `=0` every chunk's global layers compute over the whole 63-65K table; with `=1` a chunk
pays only for the tokens cached so far. At 63K the last chunks attend most of the table either way.

**Sliding-window prefill kernel (`GEMMA4_SWA_PREFILL_KERNEL=vendored`, default).** Same method (chat, 8 output tokens, 5
warm-up and 30 measured requests, TTFT p50 in seconds), `stock` = the installed nki-library kernel, all other settings default.
TP=4 on one `trn2.3xlarge` (lanes in the order stock, vendored, vendored, stock); TP=16 / TP=32 on one `trn2.48xlarge`, LNC=2,
long tier (`--max-model-len` 63488 / 65536, buckets [8192], KV cap 0.10). Every server passed `check_serving.py` 7/7, and
`verify_kernels.py` found the copy in every vendored NEFF and not in the stock ones.

| Configuration | Prompt | stock | **vendored** | change |
|---|---|---:|---:|---:|
| TP=4, `--max-model-len 16384`, buckets [4096], KV cap 0.15 | 4,000 | 0.820 | **0.801** | -2.3 % |
| | 8,000 | 1.652 | **1.614** | -2.3 % |
| | 16,000 | 3.432 | **3.373** | -1.7 % |
| TP=4, `--max-model-len 63488`, buckets [4096], KV cap 0.22 | 16,000 | 3.456 | **3.381** | -2.2 % |
| | 32,000 | 8.496 | **8.276** | -2.6 % |
| | 63,000 | 20.537 | **20.224** | -1.5 % |
| TP=16, long tier | 16,000 | 1.125 | **1.096** | -2.6 % |
| | 32,000 | 2.404 | **2.314** | -3.7 % |
| | 63,000 | 5.991 | **5.640** | -5.9 % |
| TP=32, long tier | 16,000 | 0.857 | **0.846** | -1.3 % |
| | 32,000 | 1.758 | **1.729** | -1.6 % |
| | 63,000 | 3.751 | **3.663** | -2.3 % |

The kernel itself is 12-45 % faster ([src/kernels/README.md](src/kernels/README.md#sliding-window-prefill-nkilib_swa_cte-gemma4_swa_prefill_kernel));
sliding-window attention is a small share of the prefill, so TTFT moves by 1-6 %. At TP=16 the global segmented path calls
the fixed copy in 2 x 4096-query slices per 8192-token chunk (its SBUF limit, see `GEMMA4_PREFILL_SEG_KERNEL`); with the
stock kernel's 4 x 2048 slices the same server is 1.116 / 2.377 / 5.793 s.

**KV split at TP=4 (`GEMMA4_KV_LNC_SPLIT`, now on for 31B at TP=4).** One `trn2.3xlarge`, lanes off / on / off / on (fresh
compile cache per setting), short tier (`--max-model-len 16384`, buckets [4096], KV cap 0.15), same TTFT method (chat, 8 output
tokens, 5 + 30 requests, p50 s; prompt tokens as counted by the server):

| Prompt tokens | split off | split on | change |
|---:|---:|---:|---:|
| 3,996 | 0.800 / 0.800 | **0.774 / 0.775** | -3.2 % |
| 8,000 | 1.612 / 1.612 | **1.561 / 1.563** | -3.1 % |
| 15,995 | 3.305 / 3.307 | **3.213 / 3.209** | -2.9 % |

Long tier (`--max-model-len 63488`, [4096], cap 0.22, 20 requests): 15,995 tokens 3.345 -> 3.228 s (-3.5 %); 31,998 tokens
7.052 -> 7.233 s, a series that drifts over the run on every configuration (minimum 7.04 -> 6.90 s). Decode (TP=4,
`--max-model-len 8192`, [2048], `--max-num-seqs 8`, chat 1,037-token prompts, 256 output tokens, off / on / on / off): ITL p50
at 1 client 34.39 / 34.41 -> 33.88 / 33.89 ms, at 4 clients 45.03 / 45.01 -> 42.90 / 42.89 ms. Greedy tokens of the 11-prompt
chat gate are identical with and without the split.

**Serving throughput with the prefill kernel** (`vllm bench serve`, random prompts, chat endpoint, 128 output tokens, concurrency
doubled until the output rate stops rising; KV cap 0.40, `--max-num-seqs 32`, gmu 0.90; per device = divided by the Trainium2 devices):

| Shape | Config | Peak output tok/s (per device) | TTFT p99 at c=8 (queueing included) | TPOT p50 at c=1 | before (peak per device) |
|---|---|---:|---:|---:|---:|
| 1024 / 128 | TP=16, `--max-model-len 8192`, buckets [4096, 8192] | 188 (47.0) | 2.2 s | 16.5 ms | 42.4 |
| 4000 / 128 | same | 189 (47.3) | 2.2 s | 16.5 ms | 42.6 |
| 15872 / 128 | TP=16, `--max-model-len 16384`, buckets [4096, 8192, 16384] | 67.8 (16.9) | 14.2 s | 18.1 ms | 9.2 |
| 1024 / 128 | TP=32, `--max-model-len 8192`, buckets [4096, 8192] | 215 (26.9) | 1.7 s | 13.9 ms | 25.0 |
| 1024 / 128 | TP=4, `--max-model-len 8192`, buckets [2048], KV cap 0.22, `--max-num-seqs 8` | 66.8 (66.8) | 9.5 s | 34.8 ms | 49.8 |
| 4000 / 128 | same | 54.4 (54.4) | 12.9 s | 34.8 ms | 30.1 |
| 15872 / 128 | TP=4, `--max-model-len 16384`, buckets [2048], KV cap 0.22, `--max-num-seqs 4` | 22.0 (22.0) | 41.9 s | 36.0 ms | 8.8 |

TP=16 and TP=32 rows: KV cap 0.40 (0.60 for TP=32 at 16k), 15 sequences admitted at 8k. The TP=4 rows admit 4 sequences at 8k and 3 at 16k
(`Effective concurrency will be capped at ...` in the log); KV cap 0.25 admits 7 but then fails requests with a device-memory
allocation error once 7 sequences decode, and cap 0.30 fails at 2 (the KV cap competes with the prefill graph's scratch HBM).
Decode is unchanged by the prefill kernel (TPOT at c=1 is within 1 % of before). Larger prompt buckets compile slower: about 1.5 to 3
minutes per prefill graph at TP=4.

**Projection kernels** (TP=16, short tier, TTFT p50 at 4k / 8k / 16k, earlier run): without QKV fusion 0.291 / 0.551 / 1.123 s;
`GEMMA4_PREFILL_QKV=1` 0.288 / 0.539 / 1.089 s (-1 to -3 %); `GEMMA4_PREFILL_OPROJ=1` 0.288 / 0.548 / 1.124 s (no change).
At TP=4 `GEMMA4_PREFILL_QKV=1` is 4 % slower (4k / 16k: 0.939 / 3.72 s against 0.904 / 3.58 s). QKV fusion is therefore on by
default at TP >= 8 only (`auto`; TP=8 measured on a `trn2.48xlarge`); `NF.o_proj` stays opt-in.

**TP=16 / TP=32 prefill changes** (KV-cache kernels split across the LNC=2 cores, QKV fusion and, at TP=32, the vendored
nki-library 2.31 MLP; see [src/README.md](src/README.md#nki-prefill-attention) for the profile), same method, every lane on
**one** `trn2.48xlarge` (other lanes compiling alongside). TTFT p50, s:

| Prompt | TP=32 before | TP=32 now | TP=16 before | TP=16 now | TP=4 before | TP=4 now |
|---|---:|---:|---:|---:|---:|---:|
| 4,000 | 0.232 | **0.215** | 0.284 | **0.275** | 0.935 | 0.938 |
| 8,000 | 0.426 | **0.399** | 0.543 | **0.526** | 1.962 | 1.963 |
| 16,000 | 0.835 | **0.785** | 1.125 | **1.056** | 4.380 | 4.418 |
| 32,000 | 2.165 | **2.061** | 3.228 | **3.162** | 13.62 | 11.0-14.2 (noisy) |
| 63,000 | 4.321 | **4.089** | 7.763 | **7.757** | 28.18 | 27.3-29.3 (noisy) |

TP=4 is unchanged by design (these defaults switched on at TP >= 8; this shared-instance run measured the KV split 7 % slower at TP=4, which a later single-tenant A/B did not reproduce: -3 %, so the split is now on at TP=4 for 31B, see `GEMMA4_KV_LNC_SPLIT`). The TP=4 and TP=16
long-tier rows on this shared instance are slower than the single-tenant numbers above; compare within a column. Loaded
serving, TP=16, 4000 / 128, KV cap 0.40, `--max-num-seqs 32` (15 admitted): peak 205 tok/s (51.3 per device) against 179 (44.8)
before, TPOT p50 at 16 clients 52.0 ms against 61.5 ms (decode uses the same KV kernels). The HF argmax gate at TP=4 (minimal
configuration) is 427/432 bf16, max margin 0.50 (fp32 426/432, max 0.205).

**Minimal configuration**, PyTorch attention (`GEMMA4_D256_DECODE=0`) against the default head_dim 256 NKI decode (these decode
rows predate the prefill kernel; TTFT here is the earlier PyTorch prefill):

| Input / output | c | PyTorch tok/s | PyTorch TTFT p50 | PyTorch TPOT p50 | NKI d256 tok/s | NKI d256 TPOT p50 | TPOT change |
|---|---|---:|---:|---:|---:|---:|---:|
| 1024 / 128 | 1 | 19.2 | 1.17 s | 43.3 ms | 20.1 | 40.9 ms | -5.5 % |
| 1024 / 128 | 2 | 25.6 | 0.98 s | 68.1 ms | | | |
| 1024 / 128 | 4 | 31.9 | 3.10 s | 71.9 ms | 34.0 | 70.0 ms | -2.6 % |
| 4096 / 128 | 1 | 14.0 | 3.50 s | 44.3 ms | 14.8 | 40.5 ms | -8.6 % |
| 4096 / 128 | 2 | 20.2 | 2.15 s | 70.9 ms | | | |
| 4096 / 128 | 4 | 19.6 | 10.44 s | 94.6 ms | 23.0 | 79.2 ms | -16 % |
| 8192 / 256 | 1 | 14.1 | 6.62 s | 45.1 ms | 15.1 | 40.5 ms | -10 % |
| 8192 / 256 | 2 | 21.0 | 3.72 s | 68.7 ms | | | |
| 8192 / 256 | 4 | 20.1 | 19.75 s | 94.2 ms | 23.8 | 76.2 ms | -19 % |

(c=2 was not run with the kernel.)

**Throughput configuration** (head_dim 256 NKI decode, `decode_context_length_buckets` [2048, 4096, 8192], KV cap 0.10, gmu 0.90,
`--max-num-seqs 8`). The last two columns add `GEMMA4_D512_DECODE=1`:

| Input / output | c | tok/s | TTFT p50 | TPOT p50 | + d512: tok/s | + d512: TPOT p50 |
|---|---|---:|---:|---:|---:|---:|
| 1024 / 128 | 1 | 21.3 | 1.19 s | 37.8 ms | 20.0 | 40.9 ms |
| 1024 / 128 | 4 | 49.0 | 2.00 s | 62.4 ms | 48.2 | 63.4 ms |
| 1024 / 128 | 8 | 45.7 | 13.6 s | 64.7 ms | 44.6 | 67.0 ms |
| 4096 / 128 | 1 | 14.9 | 3.55 s | 39.6 ms | 15.0 | 39.0 ms |
| 4096 / 128 | 4 | 28.8 | 5.36 s | 79.5 ms | 30.8 | 70.7 ms |
| 4096 / 128 | 8 | 23.6 | 28.7 s | 101.3 ms | | |

- At 8 clients only 4 requests run at a time (see [Admission](#throughput-configuration-gemma-4-31b)), so c=8 throughput is
  admission-bound and TTFT includes queueing.
- `GEMMA4_D512_DECODE=1` loses at 1k-token prompts (+8 % TPOT at c=1): with context buckets the PyTorch global path reads only a
  2048-token table there, and the kernel's fixed cost (head_dim 512 K transposes, cross-core softmax combine) is larger. It wins
  once the bucket is 8192 (4k-token prompts, -11 % TPOT at c=4).

**8 sequences without context buckets** (head_dim 256 NKI decode, KV cap 0.15, gmu 0.90, `--max-num-seqs 8`), 1024 / 128:

| `num_seqs_buckets` | c | tok/s | TPOT p50 |
|---|---|---:|---:|
| [1, 4, 8] | 8 | 40.4 | 103 ms |
| [8] | 8 | 39.6 | 103.4 ms |
| [8] | 16 (8 running, 8 queued) | 42.0 | 102.5 ms |

Without context buckets the decode step grows almost linearly with the batch: about 41 ms at 1 sequence, 70 to 79 ms at 4 and
103 ms at 8. A device profile (rank 0, [src/README.md](src/README.md#decode-profile-1-vs-8-sequences)) puts 96 % of the growth from
1 to 8 sequences in three parts that scale with the batch times the **padded** context: the global-layer attention in PyTorch, the
global-layer KV gather, and the sliding-window attention kernel. Context buckets address the first two (103 ms to 65 ms at 8
sequences above).

### Gemma 3 12B, vLLM Neuron 0.32 (SDK 2.34)

[Gemma 3 configuration](#gemma-3-text) (`--max-model-len 8192`, `--max-num-seqs 8`, gmu 0.85, default KV cap: 204,930 tokens,
max concurrency 25.0x). PyTorch attention (`GEMMA4_D256_DECODE=0`) against the default head_dim 256 NKI decode (sliding and
full-attention layers):

| Input / output | c | PyTorch tok/s | PyTorch TPOT p50 | NKI d256 tok/s | NKI d256 TPOT p50 | tok/s change |
|---|---|---:|---:|---:|---:|---:|
| 1024 / 128 | 1 | 34.4 | 24.0 ms | 38.5 | 20.8 ms | +12 % |
| 1024 / 128 | 8 | 97.9 | 63.5 ms | 122.9 | 46.6 ms | +26 % |
| 4096 / 128 | 1 | 28.1 | 23.4 ms | 29.6 | 21.2 ms | +5 % |
| 4096 / 128 | 8 | 62.8 | 87.2 ms | 70.0 | 73.9 ms | +11 % |

Cold engine start: 351 to 371 s.

### Gemma 3 1B, 4B and 27B, vLLM Neuron 0.32 (SDK 2.34)

Gemma 3 configuration as for 12B (`--max-model-len 8192`, `--max-num-seqs 8`, `num_seqs_buckets` [1, 4, 8]), default settings
(1B and 4B: head_dim 256 NKI decode on every layer; 27B: head_dim 128, PyTorch attention; 1B also needs
`--hf-overrides '{"architectures": ["Gemma3ForConditionalGeneration"]}'`), 1024 / 128:

| Model | c | tok/s | TPOT p50 | Cold engine start |
|---|---|---:|---:|---:|
| Gemma 3 1B | 1 | 83.0 | 7.6 ms | 260 s |
| Gemma 3 1B | 8 | 197.1 | 25.0 ms | |
| Gemma 3 4B | 1 | 58.0 | 12.4 ms | 391 s |
| Gemma 3 4B | 8 | 163.0 | 32.3 ms | |
| Gemma 3 27B | 1 | 21.5 | 39.4 ms | 581 s |
| Gemma 3 27B | 8 | 61.3 | 105.1 ms | |

### Gemma 4 E2B, E4B and 26B-A4B, vLLM Neuron 0.32 (SDK 2.34)

The configurations under [Gemma 4 E2B / E4B](#gemma-4-e2b--e4b) and [Gemma 4 26B-A4B](#gemma-4-26b-a4b-mixture-of-experts)
(`--max-model-len 8192`, `--max-num-seqs 4`, `num_seqs_buckets` [1, 4]), default flags unless stated, 1024 / 128:

| Model | Configuration | c | tok/s | TTFT p50 | TPOT p50 |
|---|---|---|---:|---:|---:|
| Gemma 4 E4B | default (head_dim 256 NKI decode) | 1 | 52.0 | 0.56 s | 15.0 ms |
| Gemma 4 E4B | default | 4 | 123.9 | 0.93 s | 23.1 ms |
| Gemma 4 E4B | PyTorch attention (`GEMMA4_D256_DECODE=0`) | 1 | 53.6 | 0.56 s | 14.2 ms |
| Gemma 4 E4B | PyTorch attention | 4 | 123.6 | 0.93 s | 23.3 ms |
| Gemma 4 E2B | default | 1 | 67.8 | 0.46 s | 11.3 ms |
| Gemma 4 E2B | default | 4 | 157.7 | 0.76 s | 17.9 ms |
| Gemma 4 26B-A4B | default (MoE kernels with float32 expert sum, head_dim 256 NKI decode) | 1 | 41.7 | 0.77 s | 18.1 ms |
| Gemma 4 26B-A4B | default | 4 | 86.5 | not recorded | 33.7 ms |
| Gemma 4 26B-A4B | default, 4096 / 128 | 1 | 31.0 | not recorded | 18.3 ms |
| Gemma 4 26B-A4B | default, 4096 / 128 | 4 | 59.7 | not recorded | 37.4 ms |
| Gemma 4 26B-A4B | every MoE and attention path on PyTorch (debugging) | 1 | 5.2 | 13.8 s | 86.5 ms |
| Gemma 4 26B-A4B | every MoE and attention path on PyTorch (debugging) | 4 | 9.3 | 23.0 s | 205.9 ms |

- At E4B size, attention is a small part of the decode step: the NKI and PyTorch decode attention paths are within one run's
  noise of each other. The kernel stays on by default (same accuracy, shorter compile).
- The PyTorch MoE path runs every expert on every token; it is there to check the graph, not to serve.
- 26B-A4B with the BF16 expert sum (`GEMMA4_MOE_CTE_ACC=bf16`), same session: 40.9 / 87.8 tok/s (1024 / 128, c=1 / 4) and
  31.7 / 60.4 tok/s (4096 / 128). The float32 sum is within run-to-run noise of it (an earlier session measured 42.5 / 88.0 tok/s
  at 1024 / 128 with the BF16 sum), so no performance flag is needed.
- Only TP=4 at `--max-num-seqs 4` was measured. Data parallelism (for example four TP=1 servers of E2B or E4B on one chip) and
  larger batches were not measured.

One device of a `trn3-dev1.48xlarge` (Trn3 UltraServer): 4 logical cores at LNC=2, TP=4, default head_dim 256 NKI decode,
1024 / 128. Measured on a shared host, one run per cell, so treat these as indicative:

| Model | c | tok/s | TPOT p50 |
|---|---|---:|---:|
| Gemma 4 31B | 1 | 24.7 | 31.7 ms |
| Gemma 4 31B | 4 | 51.5 | 57.0 ms |
| Gemma 3 12B | 1 | 46.6 | 16.7 ms |
| Gemma 3 12B | 4 | 101.6 | 28.2 ms |
| Gemma 4 E4B | 1 | 66.0 | 11.7 ms |
| Gemma 4 E4B | 4 | 150.2 | 18.7 ms |
| Gemma 4 E2B | 1 | 83.0 | 9.2 ms |
| Gemma 4 E2B | 4 | 188.4 | 14.6 ms |
| Gemma 4 26B-A4B | 1 | 47.8 | 15.5 ms |
| Gemma 4 26B-A4B | 4 | 95.9 | 29.2 ms |

E2B, E4B and 26B-A4B use the configurations of the Trn2 table above (`--max-model-len 8192`, `--max-num-seqs 4`). The Trn3
26B-A4B rows were measured with the BF16 expert sum, before the float32 sum became the default (no throughput difference on
Trn2). Engine start
with a cold cache: E4B 350 s, E2B 250 s, 26B-A4B 550 s to a ready server (engine initialization in the vLLM log: 192 s, 141 s,
212 s).

### Prefill attention kernel, every model, vLLM Neuron 0.32 (SDK 2.34)

One `trn2.3xlarge`, TP=4, `--max-model-len 16384`, `--max-num-batched-tokens 2048`, buckets [512, 2048], `--max-num-seqs 8`,
`num_seqs_buckets` [1, 4, 8], prefix caching off, asynchronous scheduling (26B-A4B and Gemma 3 27B: gmu 0.90, KV cap 0.30; the
others gmu 0.85). Kernel on (default) against `GEMMA4_PREFILL_KERNEL=0`, same session. TTFT: chat endpoint, streaming, 8 output
tokens, one client, 3 warm-up and 20 measured requests, p50. Peak: `vllm bench serve`, random 1024 / 128, concurrency doubled
until the output rate stopped rising (every row reached the plateau at the 8-sequence limit).

| Model | TTFT 1k | TTFT 4k | TTFT 8k | off: 1k / 4k / 8k | Peak tok/s 1024 / 128 | off |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 4 E2B | 0.057 s | 0.111 s | 0.208 s | 0.366 / 0.727 / 1.449 s | 374 | 196 |
| Gemma 4 E4B | 0.087 s | 0.175 s | 0.337 s | 0.458 / 0.908 / 1.805 s | 276 | 154 |
| Gemma 4 26B-A4B | 0.221 s | 0.443 s | 0.871 s | 0.637 / 1.272 / 2.533 s | 149 | 100 |
| Gemma 3 1B | 0.035 s | 0.067 s | 0.127 s | 0.292 / 0.578 / 1.146 s | 1003 | 334 |
| Gemma 3 4B | 0.068 s | 0.134 s | 0.263 s | 0.386 / 0.765 / 1.521 s | 510 | 226 |
| Gemma 3 12B | 0.181 s | 0.354 s | 0.698 s | 0.718 / 1.428 / 2.842 s | 226 | 116 |
| Gemma 3 27B | 0.544 s | 1.077 s | 2.145 s | 0.625 / 1.240 / 2.493 s | 50.0 | 48.5 |

- The kernel cuts TTFT 2.9 to 9x on every model except Gemma 3 27B, and raises the loaded peak 1.5 to 3x (the prefill steps of
  new requests take less time from the running decodes).
- Gemma 3 27B (head_dim 128) gains about 14 % TTFT: at head_dim 128 the PyTorch prefill is not the bottleneck it is at 256 / 512.
- These timings were measured before the live-block fix of the prior gather. The fix changes which blocks are read, not how many;
  re-measured after it: E4B 8k TTFT 0.336 s (0.337 s before), 26B-A4B TTFT 0.220 / 0.443 / 0.876 s (1k / 4k / 8k) and peak 149 tok/s (unchanged), serving check 7/7.
- Not measured: prompts above 8k tokens and larger prefill buckets for these models, Trn3 timings.

### Selective decode MoE kernel (`GEMMA4_MOE_DECODE=sel`)

Gemma 4 26B-A4B, the serving configuration of [Gemma 4 26B-A4B](#gemma-4-26b-a4b-mixture-of-experts) with
`GEMMA4_MOE_DECODE=sel` against the default, same session, interleaved
repeats, a fresh `VLLM_CACHE_ROOT` per configuration, `vllm bench serve` random prompts with `--ignore-eos`.
Measured on one Trainium2 device of a `trn2.48xlarge` (TP=4, LNC=2) with the server pinned to 12 host CPUs on the device's
NUMA node, because no `trn2.3xlarge` was available: the default path runs about 4 ms slower per token there than in the
[Trn2 table](#gemma-4-e2b-e4b-and-26b-a4b-vllm-neuron-032-sdk-234), so compare the columns with each other, not with that table. Median TPOT.

On `c41ae72` with this kernel (NKI prefill attention and the sliding-window K load on, their defaults), 1024 / 128, `--max-num-seqs 32`,
`num_seqs_buckets` [1, 4, 8, 16, 32], 2 interleaved repeats (default, default with `GEMMA4_MOE_SELECTIVE_THRESHOLD=4.0`,
`sel`), mean of the repeats (the repeats agree within 0.3 ms):

| c | default TPOT | default, threshold 4.0 | `sel` TPOT | `sel` vs default | tok/s default -> `sel` |
|---:|---:|---:|---:|---|---|
| 16 | 89.10 ms | 80.89 ms | 73.83 ms | -15.27 ms (-17.1 %); -7.06 ms (-8.7 %) against threshold 4.0 | 154.6 -> 181.1 |
| 32 | 122.94 ms | 143.24 ms | 105.07 ms | -17.87 ms (-14.5 %) | 211.7 -> 239.9 |

`GEMMA4_MOE_SELECTIVE_THRESHOLD` keeps its default (1.0) for the default path; it was not tuned. At 4.0 `moe_tkg` stays
selective up to 63 tokens per step: faster at 16 sequences, slower at 32. `sel` is faster than both settings at both batch sizes.

Earlier, at `2268ba8` (before NKI prefill attention became the default), interleaved repeats (default, `sel`); the range is
the min / max of the per-repeat difference:

| Input / output | c | default TPOT | `sel` TPOT | Difference | tok/s default -> `sel` | Repeats |
|---|---:|---:|---:|---|---|---:|
| 1024 / 128 | 1 | 22.54 ms | 21.33 ms | -1.21 ms [-1.32, -1.12] (-5.4 %) | 37.8 -> 39.7 | 3 |
| 1024 / 128 | 4 | 35.15 ms | 34.20 ms | -0.95 ms [-1.02, -0.88] (-2.7 %) | 89.4 -> 91.3 | 3 |
| 4096 / 128 | 1 | 22.51 ms | 21.32 ms | -1.18 ms [-1.31, -1.09] (-5.2 %) | 27.5 -> 28.4 | 3 |
| 4096 / 128 | 4 | 46.94 ms | 45.86 ms | -1.08 ms [-1.18, -0.93] (-2.3 %) | 50.4 -> 51.0 | 3 |
| 1024 / 128 | 16 | 106.62 ms | 91.49 ms | -15.12 ms [-15.15, -15.10] (-14.2 %) | 114.5 -> 128.2 | 2 |
| 1024 / 128 | 32 | 159.31 ms | 142.20 ms | -17.11 ms [-17.21, -17.00] (-10.7 %) | 142.8 -> 154.5 | 2 |

- In that table c = 16 / 32 use `--max-num-seqs 32` and `num_seqs_buckets` [1, 4, 16, 32]. From 16 tokens per step
  `moe_tkg` runs every expert (`GEMMA4_MOE_SELECTIVE_THRESHOLD`), while `sel` still reads only the routed ones: most of the
  gain is there.
- The decode graphs differ only in the MoE kernel (`moe_tkg` / `moe_sel_decode`); the prefill graph is byte-identical.
- Greedy chat completions (9 prompts x 48 tokens, `ignore_eos`) agree on 431 of 432 tokens between the two paths; the one
  difference is a near-tie (top-1 / top-2 logprob gap 0.042) after the end of turn.
- Gate on the folder's own 9 prompts: see [Gemma 4 26B-A4B accuracy](#gemma-4-26b-a4b-accuracy) (`sel` within the spread
  of the default on the same setup).
- An earlier teacher-forced gate (48 greedy tokens on 9 chat-templated prompts of 23 to 7,025 tokens; the three short
  prompts of `test_model_gemma4_moe.py` plus six with a longer context, not the gate's own prompt set): Hugging Face BF16 (32 threads) 424/432 for both the default and `sel`,
  Hugging Face FP32 424/432 (default) and 426/432 (`sel`). The largest margin (2.28 BF16, 2.82 FP32) is the same token on
  both paths (a 521-token prompt, position 5). Two greedy runs of the default path on the same prompts already differ on 2 of
  9 prompts (prefix-cache hits on the second run); `sel` and the default differ on 3 of 9, from position 27 on.
- `test_model_gemma4_moe.py` passes (5/5) with `GEMMA4_MOE_DECODE=sel` and with the default on Trn2.
- `sel` stays opt-in.

### Gemma 4 31B, vLLM Neuron 0.29 (SDK 2.33), original contrib

Minimal configuration, PyTorch attention.

**One client (`c=1`)**

| Input / output tokens | TTFT p50 | TPOT p50 | Decode tokens/s |
|---|---|---|---|
| 1024 / 128 | 0.82 s | 47.2 ms | 21.2 |
| 4096 / 128 | 3.30 s | 47.5 ms | 21.1 |
| 8192 / 256 | 6.60 s | 48.0 ms | 20.8 |

TPOT stayed between 47.1 and 48.0 ms for prompts from 85 to 11,395 tokens. Prefill ran at about 1.2k tokens/s. A strict JSON-schema request
had a TPOT of 48.9 ms against 47.7 ms without a constraint (60 integers, valid JSON).

**Several clients.** Greedy outputs of four requests decoded together were identical to the same requests decoded alone. Aggregate
decode throughput with 128 new tokens per client:

| Clients | Aggregate tokens/s | Per client |
|---|---|---|
| 1 | 19.9 | 19.9 |
| 2 | 26.3 | 13.2 |
| 4 | 31.1 | 7.8 |

The plugin prefills one sequence at a time (its log says Neuron only supports chunking prefills with batch size 1), and with four
clients the TTFT p50 was 2.1 s, 8.2 s and 16.4 s for 1k, 4k and 8k input tokens.

**Asynchronous scheduling.** With `--async-scheduling` and no structured output, TPOT for a single client was 38.9 ms (25.7 tokens/s)
against 48.8 ms with synchronous scheduling. With asynchronous scheduling on, a JSON-schema request returned HTTP 500. Not
re-tested on 0.32.

**Strict JSON with a long prompt.** With a ~9.4k-token prompt, JSON-schema output and greedy decoding, 8 of 10 requests returned valid JSON.
In the two invalid ones the output continued with newlines and spaces after the first field until `max_tokens` was reached. For one of
them, a Hugging Face forward pass over the Neuron-generated tokens preferred the same token at every position that the grammar did not
force; at the point where the output stopped, its logit for a newline was 28.4 and for a comma 1.1. Mitigations were not tested.

## Gemma 3 (text)

The same package also serves Google Gemma 3 checkpoints (`Gemma3ForConditionalGeneration`), text decoder only; vision tower
weights are not loaded. The Gemma 3 differences (RMSNorm `1 + w`, softmax scale `query_pre_attn_scalar ** -0.5`, linear RoPE
scaling on the full-attention layers, no V-norm or per-layer scalar) are switched on by the config's `model_type`, see
[src/README.md](src/README.md). `Gemma3ForCausalLM` is not registered here (it belongs to
[contrib/models/gemma3](../gemma3/README.md)); a text-only checkpoint such as gemma-3-1b-it can run on this definition with
`--hf-overrides '{"architectures": ["Gemma3ForConditionalGeneration"]}'`. Its hidden size (1152) is not a multiple of 256, so
the NKI MLP kernel rejects its decode shapes at LNC=2; those steps run the MLP in torch with the tanh GELU written out (see
[src/README.md](src/README.md)). Its single KV head is replicated across the TP=4 ranks.

gemma-3-4b-it, gemma-3-12b-it and gemma-3-27b-it are tested on Trainium2 (see Accuracy and Performance). By default (`GEMMA4_D256_DECODE=1`) Gemma 3 runs the NKI
decode kernel on every head_dim 256 layer: the sliding-window layers on the window-trimmed table, the full-attention layers on the
full (or context-bucketed) table. `GEMMA4_D256_GLOBAL=0` keeps the full-attention layers on PyTorch. gemma-3-27b has head_dim 128
and takes the PyTorch attention path.

At load, the log reports the checkpoint prefix, the number of norm weights folded (`1 + w`) and the number of vision tensors skipped;
for gemma-3-12b-it: `prefix='language_model.model.', 289 norm weights folded (1 + w), 439 vision/projector tensors not loaded,
0 other unused tensors`. Any other fold count stops the load with an error.

The tested gemma-3-12b-it configuration (default KV cap, 204,930 tokens of KV cache):

```bash
vllm serve google/gemma-3-12b-it \
    --served-model-name gemma3 \
    --tensor-parallel-size 4 \
    --max-model-len 8192 \
    --max-num-seqs 8 \
    --max-num-batched-tokens 512 \
    --gpu-memory-utilization 0.85 \
    --enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{
        "neuron_config": {
            "num_batched_tokens_buckets": [512],
            "num_seqs_buckets": [1, 4, 8],
            "enable_structured_outputs": true,
            "on_device_sampling_config": {"all_greedy": true}
        }
    }'
```

## Example Checkpoints

- <https://huggingface.co/google/gemma-4-31B-it> (Apache-2.0; not gated)
- <https://huggingface.co/google/gemma-4-E4B-it>, <https://huggingface.co/google/gemma-4-E2B-it> (Apache-2.0; not gated)
- <https://huggingface.co/google/gemma-4-26B-A4B-it> (Apache-2.0; not gated)
- <https://huggingface.co/google/gemma-3-12b-it> (Gemma terms of use; gated)
- <https://huggingface.co/google/gemma-3-4b-it>, <https://huggingface.co/google/gemma-3-27b-it> (Gemma terms of use; gated)
- <https://huggingface.co/google/gemma-3-1b-it> (Gemma terms of use; gated; with `--hf-overrides`, see above)

## Testing

Install the package first, so that TP worker processes register the model:

```bash
pip install -e contrib/models/gemma4
```

### CPU tests (no Neuron hardware)

Every file under `test/unit/`, what it needs and how to run it. "vLLM CPU mode" files need vLLM and vLLM Neuron installed
(`VLLM_NEURON_CPU_MODE=1`); "simulator" files need `nki` / `nkilib` 2.34 and `NKI_SIMULATOR=1` and skip without it; files run
with `--noconftest` need neither vLLM nor Neuron hardware. Run from the repository root:

| File | Needs | Command |
|---|---|---|
| `test_config_and_registration.py` | vLLM CPU mode | `VLLM_NEURON_CPU_MODE=1 pytest contrib/models/gemma4/test/unit/test_config_and_registration.py -v` |
| `test_gemma3_cpu.py` | torch, transformers | `pytest --noconftest contrib/models/gemma4/test/unit/test_gemma3_cpu.py -v` |
| `test_variants_and_mlp_cpu.py` | torch, transformers | `pytest --noconftest contrib/models/gemma4/test/unit/test_variants_and_mlp_cpu.py -v` |
| `test_dma_descriptor_guard.py` | torch | `pytest --noconftest contrib/models/gemma4/test/unit/test_dma_descriptor_guard.py -v` |
| `test_global_dcp_cpu.py` | torch | `pytest --noconftest contrib/models/gemma4/test/unit/test_global_dcp_cpu.py -v` |
| `test_global_dcp_engine_cpu.py` | vLLM CPU mode (starts TP=2 / TP=4 engines) | `VLLM_NEURON_CPU_MODE=1 pytest contrib/models/gemma4/test/unit/test_global_dcp_engine_cpu.py -v` |
| `test_e_variants_model_cpu.py` | vLLM CPU mode (+ simulator for the kernel cases) | `VLLM_NEURON_CPU_MODE=1 NKI_SIMULATOR=1 pytest contrib/models/gemma4/test/unit/test_e_variants_model_cpu.py -v` |
| `test_moe_model_cpu.py` | vLLM CPU mode (+ simulator for the kernel cases) | `VLLM_NEURON_CPU_MODE=1 NKI_SIMULATOR=1 pytest contrib/models/gemma4/test/unit/test_moe_model_cpu.py -v` |
| `test_kv_write_kernel.py` | vLLM CPU mode + simulator | `VLLM_NEURON_CPU_MODE=1 NKI_SIMULATOR=1 pytest contrib/models/gemma4/test/unit/test_kv_write_kernel.py -v` |
| `test_kv_kernels_lnc2_sim.py` | simulator | `NKI_SIMULATOR=1 pytest --noconftest contrib/models/gemma4/test/unit/test_kv_kernels_lnc2_sim.py -v` |
| `test_prefill_attention_sim.py` | simulator | `NKI_SIMULATOR=1 pytest --noconftest contrib/models/gemma4/test/unit/test_prefill_attention_sim.py -v` |
| `test_prefill_global_seg_sim.py` | simulator | `NKI_SIMULATOR=1 pytest --noconftest contrib/models/gemma4/test/unit/test_prefill_global_seg_sim.py -v` |
| `test_mlp_cte_231_sim.py` | simulator | `NKI_SIMULATOR=1 pytest --noconftest contrib/models/gemma4/test/unit/test_mlp_cte_231_sim.py -v` |
| `test_swa_decode_sim.py` | simulator | `NKI_SIMULATOR=1 pytest --noconftest contrib/models/gemma4/test/unit/test_swa_decode_sim.py -v` |
| `test_global_d512_sim.py` | simulator | `NKI_SIMULATOR=1 pytest --noconftest contrib/models/gemma4/test/unit/test_global_d512_sim.py -v` |
| `test_d256_kernels_sim.py` | simulator | `NKI_SIMULATOR=1 pytest --noconftest contrib/models/gemma4/test/unit/test_d256_kernels_sim.py -v` |
| `test_e_variants_decode_sim.py` | simulator | `NKI_SIMULATOR=1 pytest --noconftest contrib/models/gemma4/test/unit/test_e_variants_decode_sim.py -v` |
| `test_moe_kernels_sim.py` | simulator | `NKI_SIMULATOR=1 pytest --noconftest contrib/models/gemma4/test/unit/test_moe_kernels_sim.py -v` |
| `test_moe_sel_decode.py` | torch (+ simulator for the kernel cases) | `NKI_SIMULATOR=1 pytest --noconftest contrib/models/gemma4/test/unit/test_moe_sel_decode.py -v` |
| `test_prefill_swa_cte_sim.py` | simulator | `NKI_SIMULATOR=1 pytest --noconftest contrib/models/gemma4/test/unit/test_prefill_swa_cte_sim.py -v` |
| `test_swa_kt_sim.py` | simulator | `NKI_SIMULATOR=1 pytest --noconftest contrib/models/gemma4/test/unit/test_swa_kt_sim.py -v` |

Integration files (`test/integration/`, Neuron devices required, skipped elsewhere; commands under
[Integration tests (Trn2)](#integration-tests-trn2)):

| File | Models | Command (one `trn2.3xlarge`, TP=4) |
|---|---|---|
| `test_model.py` | Gemma 4 31B, E4B, E2B (`GEMMA4_TEST_MODELS`); 31B at TP=16 / 32 with `GEMMA4_TEST_TP` | `NEURON_LOGICAL_NC_CONFIG=2 GEMMA4_TEST_MODELS=31b,e4b,e2b pytest contrib/models/gemma4/test/integration/test_model.py -v -s` |
| `test_model_gemma3.py` | Gemma 3 12B (gated checkpoint) | `NEURON_LOGICAL_NC_CONFIG=2 pytest contrib/models/gemma4/test/integration/test_model_gemma3.py -v -s` |
| `test_model_gemma4_moe.py` | Gemma 4 26B-A4B (`GEMMA4_MOE_DECODE=sel` for the opt-in decode kernel) | `NEURON_LOGICAL_NC_CONFIG=2 pytest contrib/models/gemma4/test/integration/test_model_gemma4_moe.py -v -s` |
| `check_serving.py` | any running server (script, not a pytest file) | `python contrib/models/gemma4/test/integration/check_serving.py --url http://127.0.0.1:8000 --model gemma4 --context 16000` |

All of them in vLLM CPU mode (the simulator files run too; the engine and simulator files take several minutes):

```bash
VLLM_NEURON_CPU_MODE=1 NKI_SIMULATOR=1 pytest contrib/models/gemma4/test/unit/ -v
```

The files added with the prefill kernels, the sliding-window decode K load and the TP=16 / TP=32 work:

- `test_prefill_attention_sim.py`: `attention_cte` prefill (`src/kernels/prefill_attention.py`) at one TP=4 rank of every
  checkpoint (31B sliding head_dim 256 with 8 / 4 heads, global head_dim 512 with 8 / 1; E2B / E4B window 512; Gemma 3 1B, 4B /
  12B, 27B head_dim 128 with the Gemma 3 scale) against the model's PyTorch prefill: single-shot at LNC 1 and 2, segmented chunks
  with priors of 512 to 8,192 tokens gathered from permuted, poisoned blocks, trailing-window against whole-row gather, only live
  blocks gathered, and negative controls (no window, prior length off by one block, scale 1.0 on Gemma 3).
- `test_prefill_global_seg_sim.py`: the global-layer segmented path (`prefill_attention_segmented`, head_dim 512, TP=4 / TP=32
  rank shapes, chunks of 512 to 8192 tokens with priors of 0 to 24,576, LNC 1 and 2) against dense causal attention over
  [prior; chunk], with the rows past prior + chunk poisoned: the fixed copy one call per chunk, the stock kernel per 2048-query
  slice, and the stock kernel once per chunk as a negative control (must be wrong). A guard fails once the installed nki-library
  carries the fix, so the copy can be deleted.
- `test_prefill_swa_cte_sim.py`: the vendored sliding-window `attention_cte` copy (`src/kernels/nkilib_swa_cte/`, default
  `GEMMA4_SWA_PREFILL_KERNEL=vendored`) against the installed kernel and an fp32 reference: the 31B sliding layers (head_dim
  256, window 1024) at one rank of TP=4 / 16 / 32, and the window-512 layers of E2B / E4B and Gemma 3 1B with the model's
  544-token trailing-window prior (chunks of 512 to 8192, LNC 1 and 2), including a regression test for a later chunk whose
  first 2048-key tile holds both prior and active keys; with the skip switches off the copy is bit-identical to the installed
  kernel.
- `test_swa_kt_sim.py`: the head_dim 256 sliding-window decode kernel with the indirect DMA-transpose K load
  (`src/kernels/nkilib_g4_kt/`, `GEMMA4_SWA_KT=1`) against the model's PyTorch decode, at TP=4 / TP=8 rank shapes, about 1k and
  4k context, batch 1 / 13 / 32 with decode padding rows, LNC 1 and 2; a call-count check that the patched path runs and a
  layout mutation that must fail.
- `test_kv_kernels_lnc2_sim.py`: the KV-cache write and gather kernels (`src/kv_write.py`) at LNC 1 and 2, with and without the
  split of the 128-row tiles across the two cores (`GEMMA4_KV_LNC_SPLIT`), against NumPy: every row moved exactly once.
- `test_mlp_cte_231_sim.py`: the vendored nki-library 2.31 CTE MLP (`src/kernels/mlp_cte_231.py`) at the 31B per-rank widths
  (I 672 = TP=32, 1344 = TP=16) against the installed 2.34 `mlp` kernel and a float32 NumPy GeGLU with the fused RMS pre-norm.

The Gemma 3 parity and config tests and the DMA-descriptor guard tests need only torch and transformers (no vLLM). The Gemma 3
tests compare a small random Gemma 3 against the Hugging Face model in float32 (prefill logits and one decode step on a
window-trimmed paged table), parse the four Hub configs, and check that the Gemma 4 path is unchanged. The variant tests check
that the four Gemma 4 Hub configs are accepted (MoE configurations outside the implemented one are rejected with the reason),
that the 26B-A4B MoE fields and weight mappings parse (against the real Hub files when they are in the local cache), that the E2B / E4B per-layer
geometry (KV-sharing source layer, KV heads, MLP width) equals transformers' own layers, and the torch MLP fallback (explicit
tanh GELU against `F.gelu(approximate="tanh")`, and which shapes take it):

```bash
pytest --noconftest contrib/models/gemma4/test/unit/test_gemma3_cpu.py \
    contrib/models/gemma4/test/unit/test_variants_and_mlp_cpu.py \
    contrib/models/gemma4/test/unit/test_dma_descriptor_guard.py -v
```

`test_e_variants_model_cpu.py` runs `model.py` itself (TP=1, vLLM Neuron CPU mode) on a small random E4B-like and E2B-like
config (10 layers, the last 4 KV-shared, per-layer input embeddings, window 8) loaded through `load_weights` from a Hub-layout
safetensors file, with the KV cache from `get_kv_spec` / `bind_kv_cache`. It compares prefill logits of every position, a
chunked prefill and one decode step on a window-trimmed paged table against Hugging Face `Gemma4ForCausalLM` in float32, and
checks that dropping KV sharing, using the wrong source layer, or dropping the per-layer inputs moves the logits far off:

```bash
VLLM_NEURON_CPU_MODE=1 pytest contrib/models/gemma4/test/unit/test_e_variants_model_cpu.py -v
```

With `NKI_SIMULATOR=1` the same file also runs the KV-cache write/gather kernels and the NKI decode attention on the shared
layers in the simulator. `test_e_variants_decode_sim.py` runs the decode attention kernel at the E2B / E4B per-rank shapes
(1 or 2 KV heads, window 512 on the runner's 640-token frame at block 32 and 64, head_dim 512 global layers with V != K,
B 1 / 4 / 8, LNC 1 and 2) against the PyTorch decode path, and checks the DMA-descriptor guard over the serving buckets:

```bash
NKI_SIMULATOR=1 pytest --noconftest contrib/models/gemma4/test/unit/test_e_variants_decode_sim.py -v
```

The NKI decode-attention tests run the kernels on the NKI CPU simulator (target trn2) against the model's own PyTorch decode math.
They need `nki` and `nkilib` 2.34 but not vLLM, and skip without `NKI_SIMULATOR=1`:

```bash
NKI_SIMULATOR=1 pytest --noconftest \
    contrib/models/gemma4/test/unit/test_swa_decode_sim.py \
    contrib/models/gemma4/test/unit/test_global_d512_sim.py \
    contrib/models/gemma4/test/unit/test_d256_kernels_sim.py -v
```

| File | Covers |
|---|---|
| `test_swa_decode_sim.py` | head_dim 256 decode kernel: both kernels, LNC 1/2, batch 1/3/4, trimmed window frame with a nonzero frame offset, full-attention (Gemma 3) cases, poisoned out-of-window slots, negative controls |
| `test_global_d512_sim.py` | head_dim 512 decode kernel: tables of 1024 to 12,288 tokens, batch 1/3/4/8, LNC 1/2, both shard modes, full-table requests, padded tables |
| `test_d256_kernels_sim.py` | the vendored nki-library copies: attention output, KV update and output projection against a NumPy reference; identical to the stock kernel where the stock kernel applies |
| `test_dma_descriptor_guard.py` | the trace-time check that keeps kernel DMA descriptors under 64 KiB (verdicts checked against neuronx-cc 2.29 compiles) |
| `test_e_variants_decode_sim.py` | head_dim 256 / 512 decode kernels at the E2B / E4B per-rank shapes (window 512, 1 or 2 KV heads, V != K on the global layers) |
| `test_moe_kernels_sim.py` | the vendored GELU-tanh `moe_cte` prefill (T 128 / 512 / 2048) and the stock `moe_tkg` decode at the 26B-A4B TP=4 rank shape; the float32 expert sum closer to FP32 than the BF16 sum; SiLU output bitwise equal to the stock kernel; a canary that fails once the installed nki-library has its own GELU branch |
| `test_moe_sel_decode.py` | the opt-in selective decode MoE kernel at the 26B-A4B TP=4 rank shape (T 1 - 32, padding rows): on CPU, that skipping unrouted experts drops nothing (bitwise against `geglu_experts_torch`, with a negative control), the kernel arithmetic within 1.2x of the PyTorch BF16 error against FP32, the slot count, that decode padding rows carrying top-k affinities are zeroed and route to no expert, the SBUF budget check and the `kernel_rev()` fallback; with `NKI_SIMULATOR=1`, the same bound in `nki.simulate`, no NaN, exact zeros on padding rows and padded H columns, and the difference to `emulate()` bounded per element and against the output norm |

Simulator results are development evidence only. Correctness and performance are shown on Trainium hardware (Accuracy,
Performance and the integration tests below).

The global-layer DCP / K-only layout ([Global-layer KV](#global-layer-kv-decode-context-parallelism-and-k-only-cache-gemma-4-31b-tp--8))
has two test files. `test_global_dcp_cpu.py` (no vLLM) checks the ownership and row arithmetic against a brute-force model
(every token stored by exactly one rank, pads skipped), that the derived K equals the model's own `rope(k_norm(x))` bit for bit
in BF16, that the log-sum-exp merge of emulated ranks equals full attention (and that averaging the partial outputs does not),
the folded K-only attention, and the page-size arithmetic that gives the global group its larger block.
`test_global_dcp_engine_cpu.py` starts the real engine in CPU mode (TP=2 and TP=4 worker processes, float32, a small random
K=V checkpoint, prompts of 77 to 1,500 tokens in 512-token chunks) for each option and compares the greedy tokens and logprobs
with Hugging Face, teacher-forced; every option matches as closely as the stock path, and a negative control (no merge) does not:

```bash
pytest --noconftest contrib/models/gemma4/test/unit/test_global_dcp_cpu.py -v
VLLM_NEURON_CPU_MODE=1 pytest contrib/models/gemma4/test/unit/test_global_dcp_engine_cpu.py -v
```

`test_moe_model_cpu.py` runs `model.py` on a small random 26B-A4B-like config (4 layers, 8 experts top-2, K = V global
layers with 2 KV heads) loaded from a Hub-layout safetensors file, against Hugging Face in float32: prefill, chunked prefill
and one decode step, the router and one MoE layer against transformers' modules, the per-rank expert weight layout at TP=4,
negative controls (no `per_expert_scale`, router on the normed input, a missing or merged post-FFN norm, SiLU experts), and
that the padding rows of a prefill bucket take no expert (`test_bucket_padding_rows_take_no_expert`; it fails without the fix
described under [Accuracy](#gemma-4-26b-a4b-accuracy)).
With `NKI_SIMULATOR=1` it also runs the model with the MoE kernels (`moe_tkg` decode; the GELU-tanh `moe_cte` prefill at
`NEURON_LOGICAL_NC_CONFIG=2`). `test_moe_kernels_sim.py` runs both kernels at the 26B-A4B TP=4 rank shape against NumPy:

```bash
VLLM_NEURON_CPU_MODE=1 pytest contrib/models/gemma4/test/unit/test_moe_model_cpu.py -v
NKI_SIMULATOR=1 pytest --noconftest contrib/models/gemma4/test/unit/test_moe_kernels_sim.py -v
pytest --noconftest contrib/models/gemma4/test/unit/test_moe_sel_decode.py -v                  # CPU part
NKI_SIMULATOR=1 pytest --noconftest contrib/models/gemma4/test/unit/test_moe_sel_decode.py -v  # + simulator
```

### Integration tests (Trn2)

The integration tests serve the real checkpoints with the default flags and skip on machines without Neuron devices. Each
fixture shuts its engine down when its file (or variant) is done, so the files run as one pytest session on one chip.

- `test_model.py`: Gemma 4 31B, E4B and E2B, each with its serving configuration above (31B: the minimal configuration; E2B /
  E4B: the [E2B / E4B](#gemma-4-e2b--e4b) configuration with 2048-token prefill chunks, buckets `[512, 2048]`). A factual
  answer, arithmetic, greedy determinism, a ~6.4k-token prompt in several prefill segments, a ~6.4k-token prompt whose answer
  lies before the sliding window, a passcode at 5 / 50 / 95 % of a ~6.5k-token prompt (as `check_serving.py`), and strict JSON
  output. `GEMMA4_TEST_MODELS` (default `31b`) selects the variants; `GEMMA4_MODEL_PATH`, `GEMMA4_E4B_MODEL_PATH` and
  `GEMMA4_E2B_MODEL_PATH` point at local copies. `GEMMA4_TEST_TP` (default 4) runs 31B at TP=16 or TP=32 on a `trn2.48xlarge`
  with 4096-token prefill chunks and `--max-model-len 16384` (gmu 0.90), the TP >= 8 defaults on (DCP, fused QKV, KV split,
  and at TP=32 the 2.31 MLP).
- `test_model_gemma3.py`: Gemma 3 12B (the Gemma 3 configuration above; `GEMMA3_MODEL_PATH`, the checkpoint is gated): a
  factual answer, arithmetic, greedy determinism, a ~3.5k-token prompt whose answer lies before the 1024-token window, the
  passcode at 5 / 50 / 95 % of a ~6.5k-token prompt, and an odd batch of 3 requests that must equal each request decoded alone.
- `test_model_gemma4_moe.py`: Gemma 4 26B-A4B (the 26B-A4B recipe above; `GEMMA4_MOE_MODEL_PATH`): a factual answer,
  arithmetic, greedy determinism, a ~3k-token prompt across the window, and the first 12 greedy tokens of three
  chat-templated prompts of the accuracy gate against tokens recorded on Trn2. `GEMMA4_MOE_DECODE=sel` (and a fresh
  `VLLM_CACHE_ROOT`) runs the same file on the opt-in selective decode kernel.

One `trn2.3xlarge`, all three files in one session:

```bash
NEURON_LOGICAL_NC_CONFIG=2 NEURON_SKIP_EFA_AFFINITY=1 GEMMA4_TEST_MODELS=31b,e4b,e2b \
    pytest contrib/models/gemma4/test/integration/test_model.py \
           contrib/models/gemma4/test/integration/test_model_gemma3.py \
           contrib/models/gemma4/test/integration/test_model_gemma4_moe.py -v -s --timeout=7200
```

Gemma 4 31B at TP=16 and TP=32 on a `trn2.48xlarge` (two sessions can run side by side on disjoint cores):

```bash
NEURON_LOGICAL_NC_CONFIG=2 NEURON_SKIP_EFA_AFFINITY=1 NEURON_VISIBLE_DEVICES=0-15 GEMMA4_TEST_TP=16 \
    pytest contrib/models/gemma4/test/integration/test_model.py -v -s --timeout=7200
NEURON_LOGICAL_NC_CONFIG=2 NEURON_SKIP_EFA_AFFINITY=1 NEURON_VISIBLE_DEVICES=32-63 GEMMA4_TEST_TP=32 \
    pytest contrib/models/gemma4/test/integration/test_model.py -v -s --timeout=7200
```

Set `GEMMA4_D256_DECODE=0` / `GEMMA4_PREFILL_KERNEL=0` (and a fresh `VLLM_CACHE_ROOT`) to run these files on the PyTorch
attention paths.

Results at `ade7f76` (code identical to the PR head; SDK 2.34 DLAMI vLLM environment: vLLM 0.32.0, vLLM Neuron 0.32.0.1.3.0,
neuronx-cc 2.29.16866.0, nki 0.8.0, transformers 5.17.0, pytest 9.2.0; default flags; cold compile cache per session; wall time
of the pytest command including compilation). Every session ran on one `trn2.48xlarge`, each on its own devices
(`NEURON_VISIBLE_DEVICES`, `NEURON_LOGICAL_NC_CONFIG=2`); the seven sessions of the first group ran at the same time, so their
compile times are longer than on an idle `trn2.3xlarge`:

| Session | Cores | Result | Wall time |
|---|---|---|---|
| `GEMMA4_TEST_MODELS=31b test_model.py` (TP=4) | 0-3 | **9 passed** | 704 s |
| `GEMMA4_TEST_MODELS=e4b test_model.py` (TP=4) | 4-7 | **9 passed** | 559 s |
| `GEMMA4_TEST_MODELS=e2b test_model.py` (TP=4) | 8-11 | **9 passed** | 516 s |
| `test_model_gemma3.py` (Gemma 3 12B, TP=4) | 12-15 | **8 passed** | 563 s |
| `test_model_gemma4_moe.py` (26B-A4B, TP=4) | 16-19 | **5 passed** | 562 s |
| `GEMMA4_MOE_DECODE=sel test_model_gemma4_moe.py` (26B-A4B, TP=4) | 20-23 | **5 passed** | 548 s |
| `GEMMA4_TEST_TP=32 test_model.py` (31B, DCP D=8) | 32-63 | **9 passed** | 539 s |
| `GEMMA4_TEST_TP=16 test_model.py` (31B, DCP D=4), after the TP=32 session | 32-47 | **9 passed** | 444 s |

Earlier session at `f0d2893` (12-22, before the sliding-window prefill copy, segmented global prefill, DMA-transpose K load and
TP=4 KV split defaults, and before the passcode tests were added): `trn2.3xlarge` one session of all three files 28 passed,
2,135 s; `trn2.48xlarge` TP=16 6 passed 497 s, TP=32 6 passed 491 s; `trn3-dev1.48xlarge`, one device, TP=4, SDK 2.34 DLC,
the `trn2.3xlarge` session unchanged: 28 passed, 2,538 s (31B 738 s, E4B 364 s, E2B 273 s, Gemma 3 12B 514 s, 26B-A4B 648 s).

The expected tokens of `test_model_gemma4_moe.py` were recorded on Trn2 before the prefill kernel became the default; they
did not change with it. All 10 greedy dumps of the 26B-A4B gate runs with the current code (6 servers with the kernel on, 4
with `GEMMA4_PREFILL_KERNEL=0`; 2048- and 512-token chunks) start with the same 12 tokens on those three prompts, the
integration file passes with the kernel on, and the HF argmax gate of the kernel-on configuration is 426/432 (see
[Accuracy](#gemma-4-26b-a4b-accuracy)).

**Serving check.** [`test/integration/check_serving.py`](test/integration/check_serving.py) checks a running server (standard
library only): `/health`, the model listed, the capital of France, 2 + 2, and a passcode at 5 / 50 / 95 % of a prompt of about
`--context` tokens, all greedy through `/v1/chat/completions`. It prints one line per check and `RESULT 7/7 passed`:

```bash
python contrib/models/gemma4/test/integration/check_serving.py --url http://127.0.0.1:8000 --model gemma4 --context 16000
```

## TODO

- Serve pre-quantized FP8 checkpoints (compressed-tensors format). Today only BF16 weights are loaded.
- FP8 KV cache: implement the packed FP8 layout (write, gather and prefill) so that segmented prefill and prefix caching keep working.
- Decode step growth with the batch (profiled on 0.32, see Performance): context buckets address the global layers at short
  contexts. Remaining work:
  - the KV write / gather split across the two physical cores at TP=4 for the E2B / E4B / 26B-A4B checkpoints (on for 31B
    at TP >= 4 and for every model at TP >= 8, `GEMMA4_KV_LNC_SPLIT`);
  - reduce the fixed cost of the head_dim 512 kernel so that it also wins at short contexts;
  - reduce the transpose and vector work of the sliding-window kernel at 8 sequences.
- Prefill kernel on Trn3: HF argmax gates and timings (the integration tests pass), and prompts above 8k tokens for the models other
  than 31B.
- Global-layer DCP / K-only: an NKI decode kernel that reads the owned rows and applies RoPE to a K-only cache on read (today the
  PyTorch decode path; the K-only read cost is why it is opt-in); validate DCP on 26B-A4B (`GEMMA4_GLOBAL_DCP_MOE=1`) on hardware;
  a segmented prefill that merges per-rank partial attention instead of all-gathering the prior (smaller transient at 56K+).
- Prefill kernel for segmented steps with several requests (packed prefill: one prior length per request).
- A TP=4 63k-token prefill bucket of 8192 (compiles, fails to load with `Allocation Failure`; 4096 is used, with 1024 / 2048
  remainder buckets).
- Reserve per-graph scratch in the KV sizing, so that larger KV caches do not fail with `Allocation Failure`.
- Re-test asynchronous scheduling with structured outputs on 0.32.
- The plugin's head_dim 128 kernels for gemma-3-27b.
- Test other TP degrees, and data parallelism for E2B / E4B (for example four TP=1 servers per chip).
- 26B-A4B levers not yet measured: expert parallelism instead of sharding the expert intermediate dimension, the selective
  decode threshold, `GEMMA4_MOE_HIDDEN_TILE=128` for decode, and larger decode batches (with the default path; `sel`: see
  Performance).
- `GEMMA4_MOE_DECODE=sel`: run the strict accuracy gate on the reference setup of the table above, and measure on
  `trn2.3xlarge` and Trn3, before considering it as a default.
- Drop the vendored `moe_cte` copy once a released nki-library handles GELU in `moe_cte` (see `src/kernels/README.md`).
- Drop the vendored nki-library 2.31 CTE MLP (`src/kernels/nkilib_mlp_cte_231/`) once the installed CTE MLP is as fast at
  small per-rank widths (TP=32: weight loads on the Sync queue, see `src/README.md`).
- TP=32 prefill per layer at 16k tokens (sliding attention block 3.23 ms, MLP 4.05 ms): profile the remaining DMA-queue
  time of the sliding block and the MLP weight loads.
