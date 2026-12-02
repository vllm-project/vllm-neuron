# Qwen2 (`Qwen2ForCausalLM`)

This directory holds the native (`neuron_native`) implementation of Qwen2 for
vLLM Neuron 0.32.0.1.3.0. The reference checkpoint is
`Qwen/Qwen2-7B-Instruct` (revision `f2826a00ceef68f0f2b946d945ecc0477ce4450c`).

Qwen2 is a dense, text-only decoder with a bias on the Q, K and V
projections. The implementation is adapted from the BF16 Qwen3 model in
`vllm_neuron/model/qwen3/model.py` and covers the BF16 checkpoint.

## Architecture

| Item | Value (Qwen2-7B-Instruct) |
|---|---|
| Registry name | `Qwen2ForCausalLM` |
| Decoder layers | 28 |
| Hidden size | 3584 |
| Attention | GQA, 28 Q heads, 4 KV heads, head dimension 128, bias on Q, K and V, no bias on O |
| MLP | SiLU gated (`down(silu(gate(x)) * up(x))`), intermediate size 18944, no bias |
| Normalization | RMSNorm (eps 1e-6), computed in FP32 |
| Position embedding | Default RoPE, theta 1,000,000, 32768 positions |
| Sliding window | Off (`use_sliding_window: false`; the `sliding_window: 131072` entry of `config.json` is not used) |
| Vocabulary | 152064, untied LM head |
| Dtype | BF16 |

## Differences from the Qwen3 model

- Q, K and V have a bias, and there is no per-head QK-norm. The fused Q/K/V
  bias (`qkv_proj_bias`) goes to the prefill QKV kernel (`NF.qkv_proj`,
  `bias=`) and to the decode kernel (`NF.attention_decode`, `bias_qkv=`), which
  add it before RoPE, as HF does. `fused_qkv_bias_loader` in `model.py` gives
  each rank the bias of its Q heads and of the KV head it holds, with the
  rank-to-head assignment of the plugin's `fused_qkv_weight_loader`.
- Single-step prefill attention calls the `attention_cte` kernel through
  `causal_flash_attention` in `attention.py`, with the softmax scale given to
  the kernel. `NF.flash_attention` multiplies Q by the scale in BF16 before
  the kernel; Qwen2's scale `1 / sqrt(128)` is not a power of two, so that
  rounds every Q element once more than the HF model, whose SDPA scales the
  FP32 scores. With the scale, the kernel scales the FP32 `Q @ K^T` scores
  itself. `causal_flash_attention` is the kernel call of
  `vllm_neuron/functional/attention/attention_cte.py` (`flash_attention`),
  adapted to pass Q unscaled and the scale. It is the only plugin code that
  this folder adapts. When the kernel cannot run (CPU mode), it calls
  `NF.flash_attention`, which runs its torch fallback. The segmented-prefill
  kernel and the decode kernel apply the scale inside the kernel, and this
  folder does not change them.
- The MLP splits the intermediate columns of each rank into chunks of at most
  4096 columns (multiples of 128), the range of the prefill MLP kernel:
  2432 and 2304 columns at TP 4, 3200, 3200 and 3072 at TP 2. Each chunk is
  one `NF.mlp` call, and the partial outputs are added in FP32 before the
  tensor-parallel reduction.
- `config.py` reads a transformers 5 config (`rope_parameters`, `dtype`)
  through `hoist_rope_parameters` of `vllm_neuron.model.config_utils`.

## KV cache

- The KV cache is BF16. The factory refuses an FP8 KV cache.
- Prefill writes K/V into the paged cache through `paged_slot_indices` of
  `vllm_neuron.model.kv_cache`, so a padding slot (-1) goes to the null block.
- Decode passes vLLM's shared 2D block table to `NF.attention_decode` and makes
  the causal mask with `NF.gen_attention_decode_mask` for the KV heads of the
  cache. The kernel returns the new K/V. At 1 KV head per rank (TP 4) the
  model writes them into the cache through `paged_slot_indices`; at more than
  1 KV head per rank (TP 2, TP 1) `NF.attention_decode` builds the per-head
  block table of the kernel and `scatter_new_kv` of
  `vllm_neuron.model.kv_cache` writes them, as the plugin's Qwen3 decoder
  does.
- Prefill has two attention paths. With segmented prefill
  (`kv_segment_size_buckets` set), each prefill step attends to the earlier
  steps of its prompt through the paged cache (`NF.segmented_attention`).
  Without it, a step attends only to its own tokens (`causal_flash_attention`),
  so the factory refuses a configuration where a prompt can prefill in more
  than one step (`max_num_batched_tokens < max_model_len`).

## Feature Status

| Feature | Status |
|---|---|
| Tensor parallelism | The code supports TP sizes that divide the 28 Q heads, the 4 KV heads (or a multiple of them), the 18944 MLP columns and the 152064-entry vocabulary: TP 1, 2 and 4. TP 4 at LNC 1 passed the integration test and the serve smoke on vLLM Neuron 0.32.0.1.3.0 (one `trn2.48xlarge`). TP 2 runs only in the CPU unit tests, and TP 1 is only built there (on the meta device). |
| Sequence parallelism (prefill) | Supported by the code: attention and MLP all-gather before and reduce-scatter after. Ran in the integration test and the serve smoke at TP 4. |
| Context length | The integration test validates the logits of two short prompts (6 and 11 tokens, 16 generated tokens each) at a 2048-token model length. The serve smoke ran one 1,727-token prompt with 256 generated tokens at the same model length, with no logit or text check. The accuracy of longer prompts, and model lengths other than 2048 up to the 32768 positions of the config, are untested on Neuron. The CPU RoPE test checks the cos/sin tables to position 32767. |
| Single-step prefill (segmented prefill off) | Ran in the integration test and the serve smoke: each prompt prefills in one step, padded to the 2048-token prefill bucket. |
| Chunked prefill with segmented prefill | Runs in the CPU unit tests only (attention layer, NKI kernels in the simulator), not on Neuron. |
| On-device sampling | The integration test and the serve smoke ran greedy on-device sampling (`all_greedy`). Other sampling settings are untested. |
| Batch size | The integration test ran batch 1 and batch 4, with the same prompt in every row of a batch. The serve smoke ran one request with 3 different prompts, with no reference check. Other batch sizes, and the logits of batches of different prompts, are untested. |
| Quantization | Not supported. The factory refuses a non-BF16 checkpoint, a `quantization_config` and a `neuron_config` quantization other than `bf16`. |
| FP8 KV cache | Not supported. The factory refuses a KV cache dtype other than BF16. |
| Sliding window attention | Not supported. The factory refuses `use_sliding_window: true` and any `layer_types` entry other than `full_attention`. |
| RoPE scaling | Not supported. The factory refuses a RoPE type other than `default`, for example the YaRN setting for long context. |
| Tied embeddings | Not supported. The factory refuses `tie_word_embeddings: true`. |
| Prefix caching | Untested. The integration test and the serve command run with prefix caching off. |
| LoRA, speculative decoding, pipeline parallelism | Not supported. The implementation has no code for them. |

## Kernel Paths

Each main path goes through an `NF` API, which uses its NKI kernel when its
eligibility check passes and its torch fallback otherwise. In CPU mode
(`VLLM_NEURON_CPU_MODE=1`) the APIs take the torch fallback, unless the NKI
simulator is on (`NKI_SIMULATOR=1`).

| Phase | Operation | API |
|---|---|---|
| Prefill | QKV projection with the bias and RoPE | `NF.qkv_proj` |
| Prefill | Causal attention, single step, scale on the FP32 scores | `causal_flash_attention` (`attention.py`, the `attention_cte` kernel) |
| Prefill | Attention over the paged cache (segmented prefill) | `NF.segmented_attention` |
| Prefill | Output projection | `NF.o_proj` |
| Decode | QKV with the bias, RoPE, attention, output projection | `NF.attention_decode` |
| Decode | Causal mask | `NF.gen_attention_decode_mask` |
| Prefill and decode | MLP (one call per chunk) | `NF.mlp` |
