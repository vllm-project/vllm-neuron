# ERNIE 4.5 MoE

This directory holds the native (`neuron_native`) implementation of ERNIE 4.5
MoE. The reference checkpoint is `baidu/ERNIE-4.5-21B-A3B-PT` (revision
`87db95487941cb39592ee0abca3b9155a6d19c5c`).

ERNIE 4.5 MoE is a text-only mixture-of-experts decoder. The implementation
covers the BF16 checkpoint.

## Architecture

| Item | Value |
|---|---|
| Registry name | `Ernie4_5_MoeForCausalLM` |
| Decoder layers | 28. Layer 0 has a dense SwiGLU MLP (intermediate size 12288). Layers 1 to 27 have a sparse MoE block |
| Routed experts | 64, top-6, expert intermediate size 1536, SiLU gated |
| Shared experts | 2, fused into one SwiGLU MLP of intermediate size 3072, added to the routed output |
| Router | FP32 router weight and logits, FP32 softmax. The `e_score_correction_bias` changes only the top-k selection. The weights are the unbiased probabilities of the selected experts, divided by their sum (`moe_norm_min` 1e-12) |
| Attention | GQA, 20 Q heads, 4 KV heads, head dimension 128, no bias |
| Normalization | RMSNorm (`rms_norm_eps` 1e-5) |
| Position embedding | Interleaved RoPE, `rope_theta = 500000` |
| Context | 131072 (`max_position_embeddings`). The tests run a 4,096-token model length |
| Hidden size | 2560 |
| Vocabulary | 103424, tied embeddings |
| Dtype | BF16 (the router weight and the correction bias are FP32 in the checkpoint) |

## Differences from Llama

- Interleaved RoPE. The loader permutes the Q and K output channels of each
  head (even channels first, then odd channels), which gives the half-split
  layout of the fused RoPE in `NF.qkv_proj` and `NF.attention_decode`. Q and K
  use the same permutation, so the Q.K scores do not change. V and the output
  projection do not change.
- A sparse MoE block with shared experts in place of the dense MLP, from
  layer 1 on.
- The router adds the correction bias to the softmax probabilities for the
  top-k selection only. No router of vLLM Neuron 0.32.0.1.3.0 does that:
  `NF.router` adds its bias to the logits. So the router runs the NKI kernel
  in `kernels/ernie45_router_topk.py` through `selection_bias_router.py`.
- The router weight is FP32 in the checkpoint. The tensor engine multiplies
  BF16 values, so the loader splits the FP32 weight into 3 parts with exact
  BF16 values, in the `[H, 3 * E]` layout of the router kernel. The kernel
  multiplies the exact BF16 values and accumulates in FP32, so the logits
  keep the FP32 precision of the HF router.
- In decode, the MoE block adds the routed and shared partial sums in FP32
  and does the TP all-reduce in FP32. Then it rounds the result to BF16 one
  time. In prefill, the partial sums are added and reduce-scattered in BF16.
- The multi-token prediction weights (`mtp_*`) of the checkpoint are not
  loaded.

## Feature Status

| Feature | Status |
|---|---|
| Tensor parallelism | TP 4 at LNC 2 is the tested degree on vLLM Neuron 0.32.0.1.3.0 (`test/integration/test_model.py`, both cases, and the serve smoke). The code shards the Q heads, the KV heads (replicated when TP is above 4), the expert and MLP intermediate sizes and the vocabulary, and rejects a degree that does not divide the Q heads or the intermediate sizes. The CPU unit tests also run TP 1. Other degrees are untested on device. |
| LNC | LNC 2, 24 GiB of HBM per rank (the integration test and the serve smoke). The workers log 10.31 GiB of model weights per rank at TP 4, which would leave less than 1.7 GiB of the 12 GiB of HBM per rank at LNC 1 for the KV cache and the compiled graphs. LNC 1 is untested. |
| Expert parallelism | Not supported. Every rank holds all 64 experts with 1/TP of the expert intermediate size. |
| Sequence parallelism (prefill) | Supported by the code (the prefill exchanges SP shards). The integration test and the CPU unit tests run it. A prefill bucket must be larger than and divisible by the TP degree. |
| Context length | The integration test runs a 4,096-token model length and validates the logits of two short prompts (6 and 11 tokens) only. Logit accuracy at longer prompts is untested. The long-prompt serve smoke runs a 3,492-token prompt and 512 generated tokens (4,004 of the 4,096 positions) and checks only the lengths and the finish reason. A longer model length, up to the 131,072 tokens of `max_position_embeddings`, is untested. |
| Logit tolerance | The integration test uses the template tolerance map except K5, which is 0.04 (template 0.03); atol is 1e-5 on every key. On trn2 at TP 4 and LNC 2, the largest K5 error against the CPU BF16 reference is at generated token 1 of the second prompt: 0.0332 (batch 1) and 0.0388 (batch 4). At that token the CPU BF16 reference is itself 0.0391 (L-inf) from FP32, and the Neuron logits are 0.0079 (batch 1) and 0.0083 (batch 4) from FP32. No token diverges in argmax, and K50, K1000 and All are within the template bounds. |
| On-device sampling | Supported by the code (`vllm_neuron.nn.sampler.Sampler`). The integration test and the serve smoke run greedy on-device sampling (`all_greedy`); other sampling settings are untested. |
| Quantization | Not supported. The factory rejects a checkpoint with a `quantization_config`, and a dtype other than BF16. |
| FP8 KV cache | Not implemented: the KV writes have no FP8 scales. Untested. |
| Linear bias | Not supported. The factory rejects `use_bias=True`. |
| RoPE scaling | Not supported. The factory rejects a RoPE type other than `default`. |
| Prefix caching | Untested. The tests run with prefix caching off. |
| Chunked and segmented prefill | The prefill attention uses `NF.segmented_attention` when segmented prefill is on. The CPU unit tests run it (a 600-token prompt in two 512-token chunks); it is untested on device. With segmented prefill off, the factory rejects `max_num_batched_tokens < max_model_len`, because a later prefill step would not read the earlier tokens. |
| Padding slots in the KV write | The prefill KV writes map slots through `paged_slot_indices`, which sends `PAD_SLOT_ID` (-1) to the null block. The decode kernel writes the cache itself and skips an out-of-range slot. |
| LoRA, speculative decoding | Not implemented in this folder. Untested. |

## Kernel Paths

Each main path goes through an `NF` API, which uses its NKI kernel when its
eligibility check passes and its PyTorch fallback otherwise. In CPU mode
(`VLLM_NEURON_CPU_MODE=1`) `can_run_kernel` is false, so every path takes the
PyTorch fallback.

| Phase | Operation | API |
|---|---|---|
| Prefill | QKV projection with fused RoPE | `NF.qkv_proj` |
| Prefill | Attention | `NF.flash_attention`, or `NF.segmented_attention` with segmented prefill |
| Prefill | Output projection | `NF.o_proj` |
| Prefill | Dense and shared MLP | `NF.mlp` |
| Prefill | Router | `selection_bias_router` (NKI kernel `ernie45_router_topk`) |
| Prefill | Routed experts | `NF.build_blockwise_mapping`, `NF.moe_cte` (shard_on_block) |
| Decode | Attention mask | `NF.gen_attention_decode_mask` |
| Decode | RoPE, attention, cache update and output projection | `NF.attention_decode` |
| Decode | Dense and shared MLP | `NF.mlp` |
| Decode | Router | `selection_bias_router` (NKI kernel `ernie45_router_topk`) |
| Decode | Routed experts | `NF.moe_tkg` (`torch_routed_experts` when its check fails) |

The embedding, the norms and the sampler stay in PyTorch.

## Files

| File | Content |
|---|---|
| `__init__.py` | Exports the factory and the config. |
| `config.py` | `Ernie45MoeConfig.from_configs(hf_config, neuron_config)`. |
| `factory.py` | The registered `nn.Module`. Validates the config and builds `model.py`. |
| `model.py` | The model: `forward`, `get_kv_spec`, `bind_kv_cache` and `load_weights`. |
| `selection_bias_router.py` | The router with a selection-only bias: the router weight split, the kernel check, and the kernel call with a PyTorch path of the same math. |
| `kernels/ernie45_router_topk.py` | The NKI kernel of the router (FP32 logits, softmax, biased top-k, renormalization) and its PyTorch reference. |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point. |

`selection_bias_router.py` and `kernels/` are specific to this model: vLLM
Neuron 0.32.0.1.3.0 has no router that adds the bias to the selection only.
They are whole files, not copies of shared plugin modules.
