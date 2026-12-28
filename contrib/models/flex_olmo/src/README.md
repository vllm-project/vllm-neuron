# FlexOlmo

This directory holds the native (`neuron_native`) implementation of FlexOlmo.
The reference checkpoint is `allenai/FlexOlmo-7x7B-1T` (revision
`0dabfa2e5fd7d8c4bec7e3d3b1a05608255fb096`).

FlexOlmo is a text-only mixture-of-experts decoder in the OLMo 2 layout. The
implementation reads the FP32 checkpoint and computes in BF16.

## Architecture

| Item | Value |
|---|---|
| Registry name | `FlexOlmoForCausalLM` |
| Decoder layers | 32, each with attention and an MoE block |
| Routed experts | 7, top-7 (every token uses every expert), expert intermediate size 11008, SiLU gated |
| Shared experts | None |
| Router | Softmax over all 7 experts, not renormalized (`norm_topk_prob=False`). FP32 router weight and logits |
| Attention | MHA, 32 Q heads, 32 KV heads, head dimension 128, no bias |
| Normalization | Post-norm: RMSNorm after attention and after the MoE block, no input RMSNorm. QK RMSNorm over the full projection width (4096) before RoPE |
| Position embedding | RoPE (rotate_half), `rope_theta = 500000` |
| Context | 4096 (`max_position_embeddings`) |
| Hidden size | 4096 |
| Vocabulary | 100352, untied LM head |
| Dtype | FP32 checkpoint, BF16 compute |

## Differences from Qwen3

The structure follows the plugin's Qwen3 decoder (`vllm_neuron/model/qwen3`).

- The decoder layer is post-norm: `h = x + post_attention_layernorm(attn(x))`
  and `out = h + post_feedforward_layernorm(moe(h))`.
- The QK-norm normalizes the whole Q projection (and the whole K projection),
  not each head. Under TP each rank holds a part of that width, so the norm
  all-reduces the per-token sums of squares. The rank keeps the norm weights
  of its own heads.
- The decode attention kernel can normalize only one head at a time. So the
  model applies the full-width QK-norm and RoPE before the kernel, then passes
  the normalized `[q | k | v]` rows with an identity matrix as the kernel's
  QKV weight and `cos=None`. The kernel runs the paged attention and the
  output projection, and `scatter_new_kv` writes the new K/V into the cache.
- An MoE block in place of the dense MLP. The router weight stays in FP32, as
  the checkpoint stores it, and the router computes in FP32.
- The tensor-parallel partial sums of the attention and MoE outputs are added
  in FP32 (FP32 all-reduce or reduce-scatter), then rounded one time to BF16.
- The decode attention mask is built for the KV heads of the cache that the
  decode kernel reads (`NF.cache_kv_heads`).

## Feature Status

| Feature | Status |
|---|---|
| Tensor parallelism | TP 8 at LNC 2 is the device degree of `test/integration/test_model.py` (device results pending). The factory accepts TP 1, 2, 4, 8 and 16. TP 2 runs in the CPU unit tests. Other degrees are untested. |
| LNC | LNC 2 (24 GiB of HBM per rank; the BF16 weights take about 8.5 GB per rank at TP 8). LNC 1 is untested. |
| Expert parallelism | Not supported. Every rank holds all 7 experts with 1/TP of the expert intermediate size, zero-padded to a multiple of 128 (1,376 to 1,408 at TP 8). |
| Sequence parallelism (prefill) | Supported by the code (the prefill exchanges SP shards). The integration test and the CPU unit tests run it. |
| Context length | 4096, the checkpoint's `max_position_embeddings`, is the model length of the integration test. The test validates the logits of two short prompts only (24 and 11 tokens); accuracy at longer prompts, up to 4,096 tokens, is untested. |
| On-device sampling | Supported by the code (`vllm_neuron.nn.sampler.Sampler`). The integration test runs greedy on-device sampling (`all_greedy`); other sampling settings are untested. |
| Quantization | Not supported. The factory accepts `quantization` `None` or `"bf16"` and rejects a checkpoint with a `quantization_config`. |
| FP8 KV cache | Not supported. The factory rejects a `kv_cache_dtype` other than `auto` or `bfloat16`. |
| Tied embeddings | Not supported. The factory requires a separate `lm_head.weight`. |
| Attention bias | Not supported. The factory rejects `attention_bias=True`. |
| Top-k routing | Top-k equal to the expert count, or `norm_topk_prob=True`. The router applies the softmax after the top-k, which equals the HF order only in these two cases; the factory rejects other configs. |
| Prefix caching | Untested. The tests run with prefix caching off. |
| Chunked and segmented prefill | The prefill attention uses `NF.segmented_attention` when segmented prefill is on; untested. With segmented prefill off, the factory rejects `max_num_batched_tokens < max_model_len`, because a later prefill step would not read the earlier tokens. |
| Padding slots in the KV write | The prefill KV write maps slots through `paged_slot_indices`, and the decode KV write uses `scatter_new_kv`. Both send `PAD_SLOT_ID` (-1) to the null block. A unit test covers a prefill slot mapping that ends in -1. |
| Speculative decoding | Not supported. The model raises an error. |
| LoRA | Not implemented. |

## Kernel Paths

Each main path goes through an `NF` API, which uses its NKI kernel when its
eligibility check passes and its PyTorch fallback otherwise. In CPU mode
(`VLLM_NEURON_CPU_MODE=1`) `can_run_kernel` is false, so every path takes the
PyTorch fallback.

| Phase | Operation | API |
|---|---|---|
| Prefill | QKV projection | `NF.qkv_proj` |
| Prefill | Full-width QK RMSNorm and RoPE | PyTorch (`FlexOlmoAttention._project_qkv`) |
| Prefill | Causal attention | `NF.flash_attention` |
| Prefill | Segmented prefill attention | `NF.segmented_attention` |
| Prefill | Output projection | `NF.o_proj` |
| Prefill | Router | `router_topk` kernel through `_nki_router_impl` of `vllm_neuron.functional.moe.router`, else `NF.router` |
| Prefill | Routed experts (blockwise) | `NF.moe_cte` (shard_on_block) with `NF.build_blockwise_mapping` |
| Decode | QKV projection, QK RMSNorm and RoPE | `NF.qkv_proj`, then PyTorch |
| Decode | Attention mask | `NF.gen_attention_decode_mask` |
| Decode | Attention and output projection | `NF.attention_decode` |
| Decode | Router | as in prefill |
| Decode | Routed experts (all-expert mode) | `NF.moe_tkg`, or a PyTorch expert loop when `can_run_kernel` is false |

The shared `NF.router` keeps its `router_topk` kernel path off for every model
at vLLM Neuron 0.32.0.1.3.0. The MoE block calls the same kernel through
`_nki_router_impl`, with the same eligibility limits, and falls back to
`NF.router` outside them.

## Files

| File | Content |
|---|---|
| `__init__.py` | Exports the factory and the config. |
| `config.py` | `FlexOlmoConfig.from_configs(hf_config, neuron_config)`. |
| `factory.py` | The registered `nn.Module`. Validates the config and the engine settings, and builds `model.py`. |
| `model.py` | The model: `forward`, `get_kv_spec`, `bind_kv_cache` and `load_weights`. |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point. |
