# Qwen3.5 (text)

This folder serves the Qwen3.5 checkpoints, dense and MoE, with vLLM on AWS Trainium
through the `vllm-neuron` plugin. Qwen3.5 is a hybrid decoder: three of every
four layers are gated DeltaNet (linear attention with a recurrent state), the
fourth is full attention. The model runs on Model Runner V2, which keeps the
DeltaNet states in its recurrent state cache. See `src/README.md` for the
architecture and the feature-status card.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/qwen3_5
```

The install registers `Qwen3_5ForConditionalGeneration` and
`Qwen3_5MoeForConditionalGeneration` in every vLLM process
through a `vllm.general_plugins` entry point (`pyproject.toml`,
`src/plugin.py`).

### Serve with the OpenAI-compatible server

```bash
vllm serve Qwen/Qwen3.5-2B \
    --tensor-parallel-size 4 \
    --max-model-len 8192 \
    --max-num-seqs 4 \
    --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --limit-mm-per-prompt '{"image": 0, "video": 0}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {
        "num_seqs_buckets": [1, 4],
        "kv_segment_size_buckets": [2048],
        "num_batched_tokens_buckets": [2048]}}'
```

`kv_segment_size_buckets` turns on segmented (chunked) prefill, so prompts
longer than one 2048-token chunk are served. Without it a prompt must fit one
prefill bucket.

### MoE checkpoints

The fused decode MoE kernel needs `moe_intermediate_size / tp_degree` to be a
multiple of 128. Above that TP size, turn on expert parallelism and pick the
smallest `ep_degree` that meets it (`tp_degree = TP / ep_degree`). For
Qwen3.5-35B-A3B (`moe_intermediate_size` 512) at TP 16:

```bash
vllm serve Qwen/Qwen3.5-35B-A3B \
    --tensor-parallel-size 16 --enable-expert-parallel \
    --max-model-len 8192 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --limit-mm-per-prompt '{"image": 0, "video": 0}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"ep_degree": 4,
        "num_seqs_buckets": [1, 4],
        "kv_segment_size_buckets": [2048],
        "num_batched_tokens_buckets": [2048]}}'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3.5-2B",
    tensor_parallel_size=4,
    max_model_len=8192,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    limit_mm_per_prompt={"image": 0, "video": 0},
    additional_config={"logical_nc_config": 2, "neuron_config": {
        "num_seqs_buckets": [1, 4],
        "kv_segment_size_buckets": [2048],
        "num_batched_tokens_buckets": [2048],
    }},
)
print(llm.generate(["The capital of France is"],
                   SamplingParams(max_tokens=32, temperature=0.0))[0].outputs[0].text)
```

## Compatibility Matrix

All rows: trn2.48xlarge, vLLM Neuron 0.32.0.1.3.0, Neuron SDK 2.34; BF16 unless noted.
LNC 2 is the recommended setting (`NEURON_LOGICAL_NC_CONFIG=2` or
`--additional-config '{"logical_nc_config": 2}'`).

| Checkpoint | TP / EP | LNC | Status |
|------------|---------|-----|--------|
| Qwen3.5-2B | TP 4 | 2 (recommended) | Working |
| Qwen3.5-2B | TP 4 | 1 | Working |
| Qwen3.5-27B | TP 4, `gpu_memory_utilization` 0.65 | 2 | Working |
| Qwen3.5-35B-A3B | TP 16, EP 4 | 2 (recommended) | Working |
| Qwen3.5-35B-A3B | TP 16, EP 4 | 1 | Working; the MoE kernels need 2 cores, so they fall back to torch (`[lnc1-fallback]`) |
| Qwen3.5-397B-A17B | TP 64, EP 8 | 2 | Working (whole instance) |
| Qwen3.5-397B-A17B-FP8 (converted, see below) | TP 64, EP 8 | 2 | Working (whole instance) |

`test/integration/test_model.py` (logit validation against HuggingFace, batch
1 and 4) passes for Qwen3.5-2B and Qwen3.5-27B at LNC 2.

Greedy outputs were compared with the HuggingFace FP32 reference on CPU. Every
divergence below is at a near-tie of the reference (the Neuron token is the
reference's 2nd or 3rd choice, log-prob margin 0.004 to 0.21).

- Qwen3.5-2B (LNC 1 and LNC 2 give the same tokens): 6/6 short prompts match
  all tokens. A 6993-token prompt (4 prefill chunks of 2048) answers its needle.
- Qwen3.5-27B: 4/6 short prompts match all tokens, the other 2 diverge at tokens
  4 and 23. The 6993-token needle prompt matches all 16 tokens.
- Qwen3.5-35B-A3B: 5/6 short prompts match all tokens at LNC 2 (3/6 at LNC 1).
  The 6993-token needle prompt matches all 16 tokens at both.
- Qwen3.5-397B-A17B (no FP32 reference fits the host): greedy answers to
  factual prompts are correct, and the 6993-token needle prompt answers its
  needle.

Qwen3.5-397B-A17B needs the whole instance: 725 GiB of BF16 weights, so LNC 2
with TP 64, and EP 8 for the decode kernel (`moe_intermediate_size` 1024). Its
32 query heads do not divide TP 64; `src/plugin.py` lets the TP size be a whole
multiple of the head count, and the modules replicate the heads. It routes
top-10, more than the fused MoE kernels take, so decode reads only the routed
local experts (`src/kernels/moe_tkg_hits*.py`; `QWEN3_5_DECODE_HITS=0` reads all
of them).

### Qwen3.5-397B-A17B-FP8

The FP8 checkpoint (128 x 128 block scales, e4m3 range 448) is converted once to
Trn2 FP8: the routed experts are requantized to one scale per output row in the
range 240 (median error 2.6%), and the other FP8 weights become BF16. It halves
the expert reads of a decode step.

```bash
python -m qwen3_5.convert_checkpoint --src <dir>/Qwen3.5-397B-A17B-FP8 \
    --dst <dir>/Qwen3.5-397B-A17B-neuron-fp8 --workers 24
```

Serve the converted folder with decode context buckets, so each decode row
gathers only the context it has (bucket sizes must be multiples of 384: 128 and
the 96-token attention block):

```bash
vllm serve <dir>/Qwen3.5-397B-A17B-neuron-fp8 \
    --tensor-parallel-size 64 --enable-expert-parallel \
    --max-model-len 8192 --max-num-seqs 16 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --limit-mm-per-prompt '{"image": 0, "video": 0}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"ep_degree": 8,
        "num_seqs_buckets": [1, 16], "decode_context_length_buckets": [1536, 4608],
        "kv_segment_size_buckets": [2048], "num_batched_tokens_buckets": [2048]}}'
```

Greedy outputs match the BF16 checkpoint's text on the factual prompts and the
6993-token needle. Prefill dequantizes the experts to BF16 in the graph.

**FP8 KV cache** (`--kv-cache-dtype fp8`, add `"fp8_packed_kv": true` to
`neuron_config`): K and V are stored in Trn2 FP8 with one calibrated scale per
attention layer. The scales are read from `<checkpoint>/kv_scales.safetensors`,
`QWEN3_5_KV_SCALES`, or the bundled profile in `src/kv_profiles/` that matches
the checkpoint; `python -m qwen3_5.kv_scales calibrate <checkpoint> <samples.json>
<out.safetensors>` builds a new one from prompt token ids (about 1 h on 397B). FP8 KV
holds 3.5x the tokens (787,322 vs 221,920 at
`VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.55`) for about 1.5 ms more per decode
step, so use it for long contexts. The DeltaNet states stay FP32: a BF16 state
(`--mamba-ssm-cache-dtype bfloat16`) does not compile on SDK 2.34
(`NCC_IMCE902`).

`vllm bench serve`, 1024 input / 256 output tokens:

| KV cache | concurrency 1 TPOT | concurrency 16 ITL / TPOT | output tok/s at 16 |
|---|---|---|---|
| BF16 | 12.9 ms | 24.7 / 38.4 ms | 298 |
| FP8 | 14.5 ms | 26.0 / 38.5 ms | 304 |

**Long context** (`max_model_len` 262144, the checkpoint's native
`max_position_embeddings`; rope theta 1e7, no scaling). Use the FP8 KV cache,
256-token blocks (`--block-size 256`: past 8K the decode kernel walks the
context in 8192-token tiles that must hold whole pages, and the default
192-token page does not divide them), decode context buckets (`max_model_len`
itself is the last one), and 8192-token prefill chunks with a 2048 bucket for
short prompts:

```bash
VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.55 \
vllm serve <dir>/Qwen3.5-397B-A17B-neuron-fp8 \
    --tensor-parallel-size 64 --enable-expert-parallel \
    --max-model-len 262144 --max-num-seqs 16 --max-num-batched-tokens 8192 \
    --kv-cache-dtype fp8 --block-size 256 \
    --no-enable-prefix-caching --limit-mm-per-prompt '{"image": 0, "video": 0}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"ep_degree": 8,
        "num_seqs_buckets": [1, 4, 16], "fp8_packed_kv": true,
        "decode_context_length_buckets": [8192, 32768, 98304],
        "kv_segment_size_buckets": [2048], "num_batched_tokens_buckets": [2048, 8192]}}'
```

Each prefill chunk attends to its prefix with nkilib's `attention_segmented_cte`,
whose segment loop stops at the cached length, so a chunk costs what its prefix
holds. A passkey hidden at 10%, 50% or 90% of a 32K, 64K, 128K or 250K-token
chat prompt is answered 12/12. `vllm bench serve` (random prompts; the
concurrency-16 row was measured with the plugin scheduler's admission limit
raised to 16 by a local change, see below):

| input / output | concurrency | TTFT | TPOT | ITL |
|---|---|---|---|---|
| 1024 / 256 | 1 | 0.40 s | 14.5 ms | 14.5 ms |
| 1024 / 256 | 16 | 3.3 s | 39.5 ms | 28.4 ms |
| 32768 / 128 | 1 | 4.3 s | 17.1 ms | 17.4 ms |
| 32768 / 128 | 4 | 10.4 s | 76.2 ms | 27.9 ms |
| 131072 / 128 | 1 | 18.0 s | 22.1 ms | 23.0 ms |
| 250000 (passkey) / 8 | 1 | 36.8 s | | |

TPOT at concurrency 4 and above includes the decode steps the scheduler holds
back while another request prefills. The first start compiles two prefill and
12 decode graphs (about 50 minutes).

The KV cache holds 846,416 tokens. The plugin's scheduler admits only as many
requests as fit at `max_model_len` each, here 3, so concurrency above 3 needs a
shorter `max_model_len` or a scheduler that admits by the blocks requests
actually hold. With the admission limit raised to 16 (a local scheduler change,
proposed to vLLM Neuron separately), the server runs 16 requests of 1K or 32K
tokens (ITL 28.4 / 58.3 ms) and, with prefix caching, 32 requests of 62K tokens
at concurrency 16, more than the cache holds: once it is full the scheduler keeps
the rest waiting for blocks, and all requests complete. `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION`
above about 0.62 leaves too little HBM for the runtime (0.69, 1.06M tokens,
failed allocations once 16 requests ran).

**Prefix caching** (`--enable-prefix-caching` in place of
`--no-enable-prefix-caching`; vLLM runs hybrid models in its "align" mode). The
DeltaNet state is saved at block ends and at the prompt's last block boundary
(a second state write in the prefill's last chunk; the model declares a
128-token checkpoint grid, the GDN prefill kernel's chunk), and a hit resumes
both the attention prefix and the DeltaNet state from there. Use a
`--block-size` that is a multiple of 128 (256 above). On 397B-A17B-FP8 with the
long-context command above, greedy outputs after a hit equal a cold prefill
(prompts of 1K to 100K tokens, 32 tokens each; the only splits seen were bf16
ties), and the time to first token falls to the uncached part:

| prompt | cached tokens | TTFT cold | TTFT hit |
|---|---|---|---|
| 4,097 | 4,096 | 1.07 s | 0.40 s |
| 20,000 | 19,968 | 3.17 s | 0.43 s |
| 100,000 | 99,840 | 13.6 s | 0.57 s |
| 128K passkey (chat), new question | 127,744 | 18.1 s | 0.73 s |

Decode speed does not change (1024 / 256: 14.5 ms at concurrency 1, 28.4 ms ITL
at 16); a prefill step computes the DeltaNet checkpoint with a second GDN kernel
pass. Two behaviours of vLLM to plan for: by default
(`--prefix-cache-retention-interval 0`) a later turn hits at the earlier turn's
prompt boundary, not at the blocks its decode filled; and requests that share a
prefix but are admitted together all miss (the lookup is at admission).

## Testing

```bash
pytest contrib/models/qwen3_5/test/integration/test_model.py -v -s
```

The test serves the model through vLLM and compares the logits against a
HuggingFace reference. `QWEN35_MODEL_PATH` and `QWEN35_TP` override the
checkpoint and the tensor-parallel size, and `QWEN35_GPU_MEMORY_UTILIZATION`
the HBM share (27B at TP 4 needs 0.65).

## Limits

- Text only. The vision tower of the checkpoint is not loaded.
- No speculative decoding (MTP).
- At `max_model_len` 262144 the plugin's scheduler runs at most 3 requests at
  once (see the long-context section).
- Qwen3.5-397B-A17B-FP8 (TP 64): decode steps of 8 or 16 requests give tokens
  that differ from the same requests decoded one at a time, beyond bf16 ties
  (9 of 16 prompts split within 5 tokens at confident positions); 4 requests
  match. It does not depend on the KV dtype, the decode attention (kernel or
  torch), the MoE path (fused, hits or torch) or the GDN decode (kernel or
  torch), and 2B (TP 4) and 35B-A3B (TP 16) are not affected. Until it is
  fixed, serve 397B-A17B with `--max-num-seqs 4` and `num_seqs_buckets`
  `[1, 4]` where outputs matter; the concurrency-16 rows above measure speed.
- Model Runner V2 keeps a dense K/V buffer for each attention layer next to
  the shared KV pool of this hybrid model, so an attention token costs twice
  its K/V bytes.
