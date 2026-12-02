# GLM-4.7-Flash (Glm4MoeLite)

This directory holds the native (`neuron_native`) implementation of
`Glm4MoeLiteForCausalLM`. The reference checkpoint is
[`zai-org/GLM-4.7-Flash`](https://huggingface.co/zai-org/GLM-4.7-Flash)
(revision `7dd20894a642a0aa287e9827cb1a1f7f91386b67`).

Glm4MoeLite is a text-only mixture-of-experts decoder with DeepSeek-V3 style
multi-latent attention (MLA). The implementation covers the BF16 checkpoint
and standard autoregressive generation.

## Architecture

| Item | Value |
|---|---|
| Registry name | `Glm4MoeLiteForCausalLM` |
| Decoder layers | 47. Layer 0 has a dense SiLU MLP (intermediate size 10,240); layers 1 to 46 have an MoE block (`first_k_dense_replace = 1`) |
| Routed experts | 64, top-4, expert intermediate size 1,536, SiLU gated |
| Shared experts | 1, intermediate size 1,536 |
| Router | `noaux_tc`: sigmoid scores of FP32 logits; the correction bias `e_score_correction_bias` is added to the scores for the top-4 choice only; the weights are the chosen scores without the bias, renormalized (`norm_topk_prob=True`) and scaled by `routed_scaling_factor = 1.8`. `n_group = topk_group = 1` |
| Attention | MLA with 20 heads. The Q path is low-rank (`q_lora_rank = 768`, with an RMSNorm); K and V come from a 512-dim latent (`kv_lora_rank`, with an RMSNorm) and one shared 64-dim RoPE key. Q/K head dimension 256 (192 without RoPE + 64 with RoPE), V head dimension 256, no bias |
| KV cache | The latent is expanded to one K and one V head for each query head (20 heads of 256), so the cache is a standard paged K/V cache, not the compressed latent |
| Normalization | RMSNorm (`rms_norm_eps = 1e-5`); the two latent norms use the transformers default eps of `1e-6` |
| Position embedding | RoPE on the 64-dim RoPE part, `rope_theta = 1000000`, interleaved pairs (`rope_interleave`, the transformers default) |
| Context | 202,752 (`max_position_embeddings`) |
| Hidden size | 2048 |
| Vocabulary | 154,880, untied LM head |
| Dtype | BF16 |
| MTP layer | The checkpoint holds one multi-token prediction layer (`model.layers.47`). It is not loaded |

## Differences from the Llama3 model of vLLM Neuron

The layer structure (sequence-parallel prefill, tensor-parallel decode,
vocabulary-sharded embedding and LM head, on-device sampling) follows the
Llama3 model. The differences:

- MLA. The four input projections (`q_a_proj`, `q_b_proj`,
  `kv_a_proj_with_mqa`, `kv_b_proj`) are separate `NF.qkv_proj` calls without
  a norm or a bias. The latent RMSNorms and the RoPE run in PyTorch between
  them. `q_a_proj` and `kv_a_proj_with_mqa` are replicated on each rank;
  `q_b_proj` and `kv_b_proj` are split by head.
- RoPE layout. The checkpoint applies RoPE to interleaved pairs. The loader
  permutes the RoPE rows of `q_b_proj` and `kv_a_proj_with_mqa` to
  `[even | odd]` order, so the model applies `rotate_half` RoPE and gets the
  same values (`test/unit/test_loading.py` checks this against transformers).
- Head dimension 256. `NF.flash_attention` of vLLM Neuron 0.32.0.1.3.0 sends
  a head dimension above 128 to its PyTorch fallback, and the fused decode
  kernel of `NF.attention_decode` takes a head dimension of 128 or less and
  computes Q, K and V itself. So the prefill attention calls the nkilib
  `attention_cte` kernel with its d-tiling (`flash_attention.py`), and the
  decode attention runs the `block_kv_decode_attention` kernel of this folder
  on precomputed Q, K and V. `NF.o_proj` takes each 256-dim V head as two
  128-dim tiles.
- The router. `NF.router` adds its bias to the logits, but this router adds
  the correction bias only to the selection scores. The router matmul runs
  in the `router_logits_fp32` kernel of this folder (FP32 inputs, FP32
  accumulation), as transformers computes the router logits in FP32. The
  sigmoid, the biased top-4 choice, the normalization and the scale run in
  PyTorch on the `[T, 64]` logits.
- The experts. Each rank holds all 64 experts with the expert intermediate
  size split over the ranks (384 per rank at TP 4). Prefill uses
  `NF.moe_cte` (shard_on_block, blocks of 256 tokens); decode uses
  `NF.moe_tkg`.
- `qkv_tkg` splits the input dimension of a projection across the launch
  grid, so it needs `input_dim // 128` to divide by the LNC degree, and
  `NF.qkv_proj` does not check this. The model runs such a projection in
  PyTorch (`qkv_tkg_refuses` in `model.py`). Each projection of the released
  checkpoint divides (input dimensions 2048, 768 and 512).

## Feature Status

| Feature | Status |
|---|---|
| Tensor parallelism | TP 4 at LNC 2 is the configuration of `test/integration/test_model.py` and of the serve command; both passed on vLLM Neuron 0.32.0.1.3.0 on one `trn2.48xlarge` (see the validation report in `README.md`). The code splits the heads, the MLP and expert intermediate sizes, and the vocabulary; the model rejects a degree that does not divide them, so TP 1, 2 and 4 are the only degrees it builds (20 heads and an expert intermediate size of 1,536). `test/unit/test_loading.py` builds the model at TP 4 on the meta device, and `test/unit/test_tiny_e2e.py` runs a tiny model at TP 2 in CPU mode. Other degrees are untested on Neuron. |
| Expert parallelism | Not implemented. `--enable-expert-parallel` is untested. |
| LNC | LNC 2, the setting of the integration test and the serve command on 0.32.0.1.3.0. At TP 4 the workers log 14.14 GiB of model weights per rank, more than the 12 GiB of a rank at LNC 1. LNC 1 is untested. |
| Sequence parallelism (prefill) | Supported by the code, and used by every prefill at TP > 1. The integration test at TP 4 on 0.32.0.1.3.0 and the tiny CPU tests at TP 2 run it. |
| Context length | The integration test runs a 2,048-token model length with two short prompts (6 and 11 tokens, 16 generated tokens each). The long-prompt serve smoke on 0.32.0.1.3.0 sent one 1,455-token prompt and generated 512 tokens (1,967 of the 2,048 positions); it checks the token counts and the finish reason only. Logit accuracy beyond the short prompts, and model lengths above 2,048, up to 202,752, are untested. |
| On-device sampling | Supported by the code (`vllm_neuron.nn.sampler.Sampler`). The integration test and the serve smoke on 0.32.0.1.3.0 run greedy on-device sampling (`all_greedy`); other sampling settings are untested. |
| Quantization | Not supported. The factory accepts `quantization` `None` or `"bf16"` and rejects a checkpoint with a `quantization_config`. |
| FP8 KV cache | Untested. The decode attention kernel takes a BF16 cache only; with another cache dtype the decode attention takes its PyTorch path. |
| MLA latent cache | Not used. Serving needs `VLLM_MLA_DISABLE=1`, so that vLLM sizes the cache from the K/V heads; the factory stops an engine that sizes it for the latent. |
| Prefix caching, chunked and segmented prefill | Not supported. Every prompt prefills in one step: the factory rejects `kv_segment_size_buckets` and `max_num_batched_tokens < max_model_len` (`test/unit/test_tiny_e2e.py` checks the rejection). vLLM Neuron 0.32.0.1.3.0 refuses prefix caching without segmented prefill. |
| Padding slots in the KV write | The KV write maps slots through `paged_slot_indices`, which sends `PAD_SLOT_ID` (-1) to the null block (`test/unit/test_components.py`). |
| MTP / speculative decoding | Not supported. The MTP layer is not loaded. |
| `inputs_embeds`, LoRA | Not supported. |

## Kernel Paths

Each path uses its NKI kernel when its eligibility check passes and a
PyTorch path otherwise. In CPU mode (`VLLM_NEURON_CPU_MODE=1`)
`can_run_kernel` is false, so every path takes the PyTorch path; with
`NKI_SIMULATOR=1` the kernels run on the NKI CPU simulator, which the unit
tests use.

| Phase | Operation | API | Kernel |
|---|---|---|---|
| Both | MLA input projections | `NF.qkv_proj` | nkilib `qkv_cte` (prefill), `qkv_tkg` (decode) |
| Prefill | Causal attention, head dim 256 | `flash_attention.flash_attention` | nkilib `attention_cte` (d-tiled) |
| Decode | Attention on the paged K/V cache | `block_kv_decode_attention.block_kv_decode_attention` | `kernels/block_kv_decode_attention.py` on nkilib `attention_tkg` |
| Both | Output projection | `NF.o_proj` | nkilib `output_projection_cte` |
| Both | Router logits (FP32) | `router_logits_fp32.router_logits_fp32` | `kernels/router_logits_fp32.py` |
| Prefill | Routed experts | `NF.moe_cte` (shard_on_block) with `NF.build_blockwise_mapping` | nkilib `moe_cte` |
| Decode | Routed experts | `NF.moe_tkg` | nkilib `moe_tkg` |
| Both | Dense MLP (layer 0) and shared expert | `NF.mlp` | nkilib `mlp_cte` / `mlp_tkg` |

The decode attention kernel needs a BF16 cache, an int32 block table, at most
7 active tokens per sequence and 128 tokens per batch, and a block-table
width times the block size that is a multiple of 128 times the LNC degree.
The PyTorch path runs otherwise.

## Files

| File | Content |
|---|---|
| `__init__.py` | Exports the factory and the config. |
| `config.py` | `Glm4MoeLiteConfig.from_configs(hf_config, neuron_config)`. |
| `factory.py` | The registered `nn.Module`. Validates the config and the engine settings, and builds `model.py`. |
| `model.py` | The model: `forward`, `get_kv_spec`, `bind_kv_cache` and `load_weights`. |
| `flash_attention.py` | The prefill attention for a head dimension above 128: the d-tiled `attention_cte` call, and `NF.flash_attention` otherwise. |
| `block_kv_decode_attention.py` | The decode attention on the paged K/V cache: the kernel gate, the kernel call and its PyTorch path. |
| `router_logits_fp32.py` | The FP32 router logits: the kernel gate, the kernel call and its PyTorch path. |
| `kernels/block_kv_decode_attention.py` | The NKI decode attention kernel for precomputed Q, K and V. |
| `kernels/router_logits_fp32.py` | The NKI FP32 router logits kernel. |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point. |

Why these helpers are in the folder: vLLM Neuron 0.32.0.1.3.0 ships no
decode attention for precomputed Q, K and V with a head dimension of 256, and
no router matmul without the bias on the logits. `flash_attention.py` is
adapted from `flash_attention` in
`vllm_neuron/functional/attention/attention_cte.py`: it keeps that kernel
call and widens only the head-dimension check to the d-tiled range of the
nkilib `attention_cte` kernel (a multiple of 128 up to 512). It does not copy
the rest of that module; every other case goes to `NF.flash_attention`.
