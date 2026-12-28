# Kolibri 1 on vLLM Neuron

This directory holds the `Kolibri1ForCausalLM` implementation for the native
route (`neuron_native`, the default route of the plugin). The target
checkpoint is `Aleph-Alpha/Kolibri-1` (block FP8 weights). The model is text
only.

## Architecture

| Field | Value |
|-------|-------|
| Layers | 50 |
| Hidden size | 2560 |
| Attention | GQA, 48 Q heads, 4 KV heads, head_dim 128, per-head Q/K RMSNorm before RoPE, no bias |
| Layer types | Four sliding-window layers (window 513, RoPE theta 10000), then one full-attention layer without positional encoding (NoPE), 10 times (40 sliding, 10 full) |
| Routed experts | 384 SwiGLU experts of size 512, top 6 |
| Router | Float32 logits. The top-6 selection uses `logits + expert_bias`; the weights are `sigmoid(logits)` of the selected experts, without a renormalization (`norm_topk_prob` false) |
| Shared expert | One SwiGLU expert of size 512, no gate, added to the routed output |
| Normalization | RMSNorm, eps 1e-6. Sandwich norms: `post_attn_norm` after the attention and `post_ffn_norm` after the MoE |
| Vocabulary | 128000, untied `lm_head`, computed in float32 (`head_dtype`) |
| Weights | Block FP8 (E4M3) linear weights with one float32 `weight_scale_inv` for each 128 x 128 block; BF16 router, router bias, norms, embedding and LM head |

Each layer computes
`x = x + post_attn_norm(attn(input_layernorm(x)))`, then
`x = x + post_ffn_norm(moe(post_attention_layernorm(x)))`.

## Files

| File | Content |
|------|---------|
| `__init__.py` | Exports the factory `Kolibri1ForCausalLM`, `Kolibri1Config` and `Kolibri1HFConfig` |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point in `../pyproject.toml`: registers `Kolibri1HFConfig` with `AutoConfig` and the factory with vLLM |
| `hf_config.py` | `Kolibri1HFConfig`, the Hugging Face config class of `model_type` `kolibri1` |
| `factory.py` | Validates the HF config and the engine settings, and builds `model.py` |
| `config.py` | `Kolibri1Config`, the dataclass that the model reads |
| `model.py` | RMSNorm, RoPE, attention (prefill and decode), router, routed experts, shared expert, decoder layer, backbone, LM head, KV cache spec, weight loading |
| `weight_loaders.py` | The block FP8 loader: `BlockFP8DequantView` and `block_fp8_dequant_loader` |

Two files add what the release does not have:

- `hf_config.py`: the transformers 5.17 of the vLLM Neuron 0.32.0.1.3.0
  image has no `kolibri1` config class, and the checkpoint has no remote
  code. vLLM and the tokenizer read `config.json` through `AutoConfig`, so
  the plugin registers this class.
- `weight_loaders.py`: vLLM Neuron 0.32.0.1.3.0 has no loader for a block FP8
  checkpoint. The loader wraps the plugin's sharding loaders
  (`vllm_neuron.utils.weight_loader`): it gives them a view of each FP8
  weight that dequantizes only the rows and columns that a rank reads
  (`weight * weight_scale_inv` for each block, in float32, then one cast to
  BF16). The weights are BF16 on the device; the forward pass never
  dequantizes.

The shared helpers come from the release: `paged_slot_indices`, `KVSpec` and
`LayerSpec` from `vllm_neuron.model.kv_cache`, and `hoist_rope_parameters`
from `vllm_neuron.model.config_utils`.

## Block FP8 checkpoint and vLLM

vLLM reads the `quantization_config` of `config.json` (`quant_method`
`fp8`) and sets up its FP8 quantization method, which the Neuron platform
rejects (`fp8 quantization is currently not supported in neuron`). The model
converts the weights itself, so the serve command clears the entry with
`--hf-overrides '{"quantization_config": {}}'`. `Kolibri1HFConfig` keeps the
block size in `fp8_weight_block_size` when it reads `config.json`, before the
override applies, so the model still knows that the weights are block FP8. A
checkpoint without a `quantization_config` (BF16 weights) loads without the
conversion.

## Parallelism

Tensor parallelism with sequence parallelism in prefill, and expert
parallelism over the TP ranks (`--enable-expert-parallel`; the EP degree is
the TP size).

- Attention: each rank holds one KV head, so the TP size is a multiple of 4.
  It must also divide the 48 Q heads and the 512 rows of the shared expert:
  TP 4, 8 and 16 build, other sizes are rejected at construction. At TP 16
  each rank holds 3 Q heads, and 4 ranks share each KV head.
- Routed experts: EP rank `k` holds experts `24k` to `24k + 23` at EP 16. The
  prefill gathers the sequence-parallel shards of all ranks, runs the local
  experts on all tokens and reduce-scatters the sum in float32. The decode
  runs the local experts on the replicated tokens and all-reduces the sum in
  float32. Without expert parallelism each rank holds all 384 experts, which
  does not fit the published checkpoint.
- Data parallelism is not supported; the factory rejects
  `data_parallel_size` above 1.

TP 16 with EP 16 is the tested configuration. Each rank holds about 9.4 GiB of
BF16 weights (8.8 GiB of routed experts), so the tests run at LNC 2, with
24 GiB of HBM per rank.

## Kernel paths and numerics

| Operation | Prefill | Decode |
|-----------|---------|--------|
| QKV projection, QK-norm, RoPE | NKI QKV kernel with the pre-RoPE QK-norm (BF16 RoPE tables) | Torch: BF16 projection, QK-norm and RoPE in float32 |
| KV cache write | K and V from torch (QK-norm and RoPE in float32), the same math as the decode | Same |
| Attention | NKI flash attention on the tokens of the step, with the 513-token window on the sliding-window layers | Torch over the paged cache in float32, with the window and the causal mask from the positions |
| O projection | NKI `o_proj` kernel, then a float32 reduce-scatter | Float32 matmul, then a float32 all-reduce |
| Router | Float32 on the float32 output of `post_attention_layernorm` | Same |
| Routed experts | NKI blockwise MoE kernel (`NF.moe_cte`, `shard_on_block`), then a float32 reduce-scatter | Torch loop over the local experts, float32 sum, then a float32 all-reduce |
| Shared expert | NKI MLP kernel, then a float32 reduce-scatter | Float32 torch SwiGLU, then a float32 all-reduce |
| LM head | Float32 | Same |

The RoPE module moves each angle into `[-pi, pi)` before cos and sin, and
gives the full-attention layers an identity rotation (cos 1, sin 0), so the
fused kernel is the same on every layer.

## Sliding window

Every layer declares a full-attention KV cache (`get_kv_spec` sets no
`sliding_window_size`), so the scheduler does not trim any block table and
the cache layout is the same for every layer. The sliding-window layers
apply the window themselves: a key at position `j` is visible to a query at
position `i` when `j <= i` and `j > i - 513`.

## Feature status

| Feature | Status |
|---------|--------|
| Block FP8 checkpoint (128 x 128 blocks), BF16 compute and KV cache | Supported with the `quantization_config` override. The factory rejects other quantization methods, a `neuron_config.quantization` other than `bf16`, a non-BF16 `--kv-cache-dtype`, a dtype other than BF16, attention bias, tied embeddings, a `hidden_act` other than `silu`, a non-default RoPE and unknown layer types |
| TP 16 with EP 16 at LNC 2, one `trn2.48xlarge` | Covered by `test/integration/test_model.py` (device results pending) |
| Prompts past the 513-token window | Covered by the long prompt (960 to 1,088 tokens) of `test/integration/test_model.py` at a 2048-token model length (device results pending). The window is also checked on CPU with a 16-token window (`test/unit/test_kolibri1_tiny_e2e.py`) |
| Model lengths above 2048 | Untested |
| One-step prefill | Covered by `test/integration/test_model.py` (`max_num_batched_tokens` equals the model length) |
| Chunked or segmented prefill, prefix caching | Rejected by the factory: the prefill attention sees only the tokens of its step |
| Data parallelism, speculative decoding | Rejected by the factory |
| Padding slots (`slot_mapping` -1) | Redirected to the null block by `paged_slot_indices` |
| BF16 checkpoint without `quantization_config` | Untested on device. The loaders skip the conversion |
| LoRA, non-greedy on-device sampling | Untested |
| Other TP degrees, LNC 1, Trn3 | Untested on device. TP 4 with EP 4 runs in the CPU tests |
