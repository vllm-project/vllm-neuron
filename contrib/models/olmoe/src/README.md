# OLMoE

This directory holds the native (`neuron_native`) implementation of OLMoE.
The reference checkpoint is `allenai/OLMoE-1B-7B-0924` (revision
`6d84c48581ece794365f2b8e9cfb043c68ade9c5`).

OLMoE is a text-only mixture-of-experts decoder. The implementation covers the
BF16 checkpoint.

## Architecture

| Item | Value |
|---|---|
| Registry name | `OlmoeForCausalLM` |
| Decoder layers | 16, each with attention and an MoE block |
| Routed experts | 64, top-8, expert intermediate size 1024, SiLU gated |
| Shared experts | None |
| Router | Softmax over all 64 experts, then the top-8 probabilities, not renormalized (`norm_topk_prob=False`). FP32 router weight and logits |
| Attention | MHA, 16 Q heads, 16 KV heads, head dimension 128, no bias |
| Normalization | RMSNorm, plus QK RMSNorm over the full projection width (2048) before RoPE |
| Position embedding | RoPE (rotate_half), `rope_theta = 10000` |
| Context | 4096 (`max_position_embeddings`) |
| Hidden size | 2048 |
| Vocabulary | 50304, untied LM head |
| Dtype | BF16 |

## Differences from Qwen3

- The QK-norm normalizes the whole Q projection (and the whole K projection),
  not each head. Under TP each rank holds a part of that width, so the norm
  all-reduces the per-token sums of squares (one all-reduce for Q and K
  together). The rank keeps the norm weights of its own heads.
- The decode attention kernel can normalize only one head at a time. So the
  model applies the full-width QK-norm before the kernel, then passes the
  normalized `[q | k | v]` rows with an identity matrix as the kernel's QKV
  weight. The kernel applies RoPE, the paged attention and the output
  projection.
- An MoE block in place of the dense MLP. The block owns the pre-MLP RMSNorm,
  so that the decode kernel can fuse it.
- The router computes in FP32: the top-8 choice over 64 experts is sensitive
  to BF16 rounding of the logits. In prefill, `OlmoeRMSNorm.forward_rounded`
  rounds the RMSNorm output to the nearest BF16 value in FP32 arithmetic
  before the router, so that the later cast to BF16 is exact.
- The tensor-parallel partial sums of the prefill MoE output are added in FP32
  (FP32 reduce-scatter), then rounded one time to BF16.
- The decode attention mask is built for the KV heads of the cache that the
  decode kernel reads (`NF.cache_kv_heads`), because the block layout of the
  mask depends on the folded KV-head geometry at LNC 2.

## Feature Status

| Feature | Status |
|---|---|
| Tensor parallelism | TP 8 at LNC 2 is the tested degree: the integration test (`test/integration/test_model.py`) and the serve smoke ran it on Neuron with vLLM Neuron 0.32.0.1.3.0. TP 2 runs only in the CPU unit test `test/unit/test_tiny_olmoe_e2e.py`, and `test/unit/test_olmoe_cpu.py` builds TP 8 on the meta device. The code shards the heads, the expert intermediate size and the vocabulary; the model rejects a degree that does not divide them. Other degrees are untested on Neuron. |
| LNC | LNC 2 is the tested degree; the logs of the 0.32.0.1.3.0 run have no `[lnc1-fallback]` warning. The BF16 `moe_cte` (shard_on_block) and `moe_block_tkg` kernels need 2 physical NeuronCores. At LNC 1 they take their PyTorch fallbacks; LNC 1 is untested. |
| Expert parallelism | Not supported. Every rank holds all experts. |
| Sequence parallelism (prefill) | Every prefill runs with SP (the prefill exchanges SP shards across the TP ranks). The integration test, the serve smoke and the tiny CPU test run it. |
| Context length | 4096, the checkpoint's `max_position_embeddings`, is the model length of the integration test and of the serve smoke. The integration test validates the logits of two short prompts (6 and 11 tokens) only; logit accuracy at longer prompts, up to 4,096 tokens, is untested. The long-prompt serve smoke ran one 3,513-token prompt with 512 generated tokens (4,025 positions) and checks only the lengths and the finish reason. |
| On-device sampling | Supported by the code (`vllm_neuron.nn.sampler.Sampler`). The integration test and the serve smoke run greedy on-device sampling (`all_greedy`); other sampling settings are untested. |
| Quantization | Not supported. The factory accepts `quantization` `None` or `"bf16"` and rejects a checkpoint with a `quantization_config`. |
| FP8 KV cache | Present in the code (quantize-on-write under `kv_cache_dtype=fp8`), untested. |
| Tied embeddings | Not supported. The factory requires a separate `lm_head.weight`. |
| Linear bias, QKV clipping | Not supported. The factory rejects `attention_bias=True` and `clip_qkv`. |
| Top-k renormalization | Not supported. The factory requires `norm_topk_prob=False`. |
| Prefix caching | Untested. The tests run with prefix caching off. |
| Chunked and segmented prefill | The prefill attention uses `NF.segmented_attention` when segmented prefill is on; untested. With segmented prefill off, the factory rejects `max_num_batched_tokens < max_model_len`, because a later prefill step would not read the earlier tokens. |
| Padding slots in the KV write | The prefill and decode KV writes map slots through `paged_slot_indices` (or `scatter_new_kv`), which send `PAD_SLOT_ID` (-1) to the null block. The CPU unit test `test_prefill_kv_write_sends_padding_to_null_block` checks the prefill write with -1 slots. |
| LoRA, speculative decoding | Untested. |

## Kernel Paths

Each main path goes through an `NF` API, which uses its NKI kernel when its
eligibility check passes and its PyTorch fallback otherwise. In CPU mode
(`VLLM_NEURON_CPU_MODE=1`) `can_run_kernel` is false, so every path takes the
PyTorch fallback.

| Phase | Operation | API |
|---|---|---|
| Prefill | QKV projection (no fused norm or RoPE) | `NF.qkv_proj` |
| Prefill | Causal attention | `NF.flash_attention` |
| Prefill | Segmented prefill attention | `NF.segmented_attention` |
| Prefill | Output projection | `NF.o_proj` |
| Prefill | RMSNorm | `OlmoeRMSNorm.forward_rounded` (PyTorch) |
| Prefill | Router | `softmax_topk_router` in `router.py` (`router_topk` kernel) |
| Prefill | Routed experts (blockwise) | `NF.moe_cte` (shard_on_block) with `NF.build_blockwise_mapping` |
| Decode | QKV projection | `NF.qkv_proj` |
| Decode | Attention mask | `NF.gen_attention_decode_mask` |
| Decode | RoPE, attention, output projection | `NF.attention_decode` |
| Decode | RMSNorm, router and routed experts | `NF.moe_block_tkg` |

## Files

| File | Content |
|---|---|
| `__init__.py` | Exports the factory and the config. |
| `config.py` | `OlmoeConfig.from_configs(hf_config, neuron_config)`. |
| `factory.py` | The registered `nn.Module`. Validates the config and builds `model.py`. |
| `model.py` | The model: `forward`, `get_kv_spec`, `bind_kv_cache` and `load_weights`. |
| `router.py` | The prefill router. |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point. |

`router.py` is adapted from `vllm_neuron/functional/moe/router.py` of vLLM
Neuron 0.32.0.1.3.0, and holds only the part that OLMoE uses. The shared
`NF.router` has no computation order for a softmax over all experts followed
by top-k without renormalization, and at 0.32.0.1.3.0 its `router_topk` kernel
path is turned off for every order. `router.py` calls the same `router_topk`
kernel with `router_pre_norm=True` and `norm_topk_prob=False`, scatters the
top-k values, and has a PyTorch path with the same math. The shared router
turns its kernel path off because of a compile issue on Trn3 (a TODO in that
file), so `router.py` keeps the PyTorch path on Trn3.
