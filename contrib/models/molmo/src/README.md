# Molmo text decoder: architecture and feature status

This package implements the text path of `MolmoForCausalLM` for the
`neuron_native` backend of vLLM Neuron 0.32.0.1.3.0: the Qwen2-style text
decoder and the LM head of `allenai/Molmo-7B-D-0924` (revision
`cab33fb7f1a40091911f81165f8481920621948f`), in BF16. The vision backbone
(the CLIP ViT, the 2x2 attention pooling and the image projector) is not
implemented, and the model takes text input only.

## Architecture

| Parameter | Text decoder |
|-----------|--------------|
| Layers | 28 |
| Hidden size | 3584 |
| MLP | SwiGLU, 18944 columns per branch (`intermediate_size` 37888 holds both branches) |
| Attention heads | 28 query heads, 4 KV heads, head_dim 128 |
| Bias | QKV bias only |
| Normalization | RMSNorm (eps 1e-6), no QK-norm |
| Position | 1D RoPE (rotate_half), theta 1e6, no scaling |
| Vocabulary | 152064, LM head with its own weight |
| Context | 4096 (`max_position_embeddings`) |
| Checkpoint dtype | FP32 (cast to BF16 at load) |

The checkpoint stores the decoder under `model.transformer.*`:

| Checkpoint tensor | Layout | Parameter of this model |
|-------------------|--------|-------------------------|
| `wte.embedding` | `[152064, 3584]` | Token embedding |
| `wte.new_embedding` | `[128, 3584]`, ids 152064 to 152191 (the image tokens) | Not loaded |
| `blocks.N.att_proj` | Q, K and V rows of all heads in one tensor, with a bias | QKV weight and bias of each rank |
| `blocks.N.attn_out` | `[3584, 3584]` | O projection |
| `blocks.N.ff_proj` | Up branch rows, then gate branch rows | Gate and up weights of each rank, in kernel chunks |
| `blocks.N.ff_out` | `[3584, 18944]` | Down projection |
| `blocks.N.attn_norm`, `ff_norm`, `ln_f` | `[3584]` | RMSNorm weights |
| `ff_out` | `[152064, 3584]` | LM head |

HF Molmo computes `x, gate = ff_proj(h).chunk(2)` and then
`ff_out(silu(gate) * x)`, so the first half of `ff_proj` is the up branch. The
weight loading skips `model.vision_backbone.*` and `wte.new_embedding`.

## Files

| File | Contents |
|------|----------|
| `config.py` | `MolmoTextConfig`, built from the HF config, and its checks |
| `factory.py` | The registered class; the quantization, parallelism, dtype, prefill, KV cache dtype, prompt-embedding and decode context parallel checks |
| `model.py` | Text decoder, LM head, sampler, KV spec, KV binding and weight loading |
| `weight_loaders.py` | The loaders of the fused `att_proj` and of the SwiGLU branches of `ff_proj` |
| `decode_attention.py` | The decode attention ops: attention on a precomputed Q, K and V, and an output projection with an FP32 result |
| `kernels/attention_tkg_qkv_in.py` | The NKI kernel of the decode attention |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point |

The model uses the shared building blocks of vLLM Neuron 0.32.0.1.3.0
(`vllm_neuron.functional`, `vllm_neuron.nn`, `vllm_neuron.model.kv_cache`,
`vllm_neuron.model.config_utils` and `vllm_neuron.utils.weight_loader`).

## Feature status

| Feature | Status | Covered by |
|---------|--------|------------|
| Text generation, TP 4, LNC 1 | Implemented and validated on Trn2 | `test/integration/test_model.py` on Trn2 with vLLM Neuron 0.32.0.1.3.0 (batch 1 and batch 4 passed, model length 2048) and the `vllm serve` smoke in `../README.md`; `test/unit/test_tiny_model_cpu.py` on CPU (TP 4) |
| Prefill in one step (model length 2048) | Implemented; accuracy checked on short prompts only | `test/integration/test_model.py`, two prompts of 6 and 11 tokens in the 2048-token prefill bucket. The long-prompt `vllm serve` smoke (1,447 prompt tokens and 512 generated, 1,959 positions) checks only the token counts |
| Segmented (chunked) prefill | Implemented, untested on a device | `test/unit/test_tiny_model_cpu.py` on CPU (two 512-token chunks) |
| Model lengths above 2048 | Untested | None |
| Other TP degrees | Rejected for this checkpoint | `test/unit/test_config.py` (TP check) |
| Image input | Not implemented | None |
| Quantization, FP8 KV cache, prefix caching, prompt embeddings, LoRA, speculative decoding | Not supported or untested | None |

## Parallelism

`check_tp_degree` in `model.py` accepts TP 4 only for this checkpoint. The TP
degree must divide the 28 query heads, the SwiGLU branch (18944) and the
vocabulary (152064), and it must be a multiple of the 4 KV heads, because the
decode attention takes one KV head on each rank. At TP 4, each rank has 7
query heads and 1 KV head.

Prefill uses sequence parallelism: the embedding scatters the tokens over the
ranks, each attention and MLP all-gathers them and reduce-scatters the
result, and the final norm output is all-gathered. The prompt length (after
bucketing) must be larger than the TP degree and divisible by it. Decode uses
all-reduce. Data parallelism and decode context parallelism are not
implemented, and the factory rejects them.

## Kernels

| Path | Operation | Kernel |
|------|-----------|--------|
| Prefill and decode | Input RMSNorm, QKV projection, bias and RoPE | `NF.qkv_proj` |
| Prefill | Attention | `NF.flash_attention`, or `NF.segmented_attention` with segmented prefill |
| Prefill | O projection | `NF.o_proj` |
| Decode | Attention mask | `NF.gen_attention_decode_mask` |
| Decode | Attention on the block KV cache | `decode_attention.attention_decode_qkv_in` (`kernels/attention_tkg_qkv_in.py`) |
| Decode | O projection with an FP32 result | `decode_attention.o_proj_fp32` (the nkilib `output_projection_cte` kernel with `output_dtype` FP32) |
| Prefill and decode | SwiGLU MLP | `NF.mlp`, 2 calls for each layer at TP 4 |

The LM head is `vllm_neuron.nn.ColumnParallelLinear`, and the embedding is
`VocabDimShardedEmbedding`. In CPU mode the same functions run their torch
fallback paths.

The decode step does not use the fused `NF.attention_decode`. For a small
batch, that block computes the QKV projection with `qkv_tkg`, which adds each
array-tiled FP32 partial sum into a BF16 buffer. The decode step computes the
QKV with `NF.qkv_proj` instead, the same projection as prefill.
`attention_tkg_qkv_in` then runs the nkilib `attention_tkg` kernel on the
precomputed Q, K and V, with the configuration that the fused block uses for
a block KV cache and one KV head. The kernel does not write the cache; the
model writes the new K and V after the attention call. These two functions
are not in vLLM Neuron 0.32.0.1.3.0, so `decode_attention.py` and `kernels/`
hold them.

The rank shard of the MLP (4736 columns at TP 4) is wider than the 4096
intermediate columns that the prefill MLP kernel takes (8 PSUM banks of 512),
so the weights are stored in 2 chunks (4096 and 640), and each chunk is one
`NF.mlp` call. The MLP kernel rounds each chunk result to BF16. The model adds
the chunks in FP32, keeps FP32 through the TP reduction, and casts to BF16
once. The decode O projection keeps its FP32 partial sum through the
all-reduce in the same way. The prefill O projection rounds its partial sum
to BF16 before the reduce-scatter.

The model writes K and V into the paged cache with `index_put_` through
`paged_slot_indices`, which sends a padding slot (-1) to the null block.

A prefill without segmented prefill attends only to the tokens of its step,
so the factory rejects a `max_num_batched_tokens` smaller than
`max_model_len` unless `kv_segment_size_buckets` is set in `neuron_config`.

The model gives the model runner a per-graph compiler policy
(`compiler_args_for`): the decode graph compiles at `-O3`, and the other
graphs keep the base level. An explicit `--optimization-level` wins over the
policy.
