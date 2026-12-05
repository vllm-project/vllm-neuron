# Molmo2 text decoder: architecture and feature status

This package implements the text path of `Molmo2ForConditionalGeneration` for
the `neuron_native` backend of vLLM Neuron 0.32.0.1.3.0: the Qwen3-style text
decoder and the `lm_head` of `allenai/Molmo2-8B` (revision
`e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b`), in BF16. The vision encoder, the
attention pooling and the projector are not implemented, and the model takes
text input only.

## Architecture

| Parameter | Text decoder |
|-----------|--------------|
| Layers | 36 |
| Hidden size | 4096 |
| Intermediate size | 12288 |
| Attention heads | 32 query heads, 8 KV heads, head_dim 128 |
| QK norm | RMSNorm of each Q and K head before RoPE (`qk_norm_type` `qwen3`) |
| Bias | None (`qkv_bias` false) |
| Normalization | Pre-norm RMSNorm (eps 1e-6), `norm_after` false |
| Activation | SwiGLU (SiLU) |
| Position | 1D RoPE (rotate_half), theta 1e6, no scaling |
| Token embedding | 151936 + 128 rows (`wte.embedding` and `wte.new_embedding`) |
| LM head | 151936 columns, its own weight (`tie_word_embeddings` false) |
| Context | 36864 (`max_position_embeddings`) |
| Checkpoint dtype | FP32 (served in BF16) |

The checkpoint stores the text decoder under `model.transformer.*` and the
head as `lm_head.weight`. Three tensors use a layout of their own:

- `self_attn.att_proj.weight` fuses `[Q | K | V]` on the output dimension.
- `mlp.ff_proj.weight` fuses `[up | gate]` on the output dimension. The MLP
  computes `ff_out(silu(gate) * up)`.
- The token embedding is `cat[wte.embedding, wte.new_embedding]`. The 128
  additional rows hold the image and video marker tokens of the processor
  (ids 151936 to 152063); the tokenizer also produces them for their text
  form. The `lm_head` does not score them.

The loaders of `weight_loaders.py` split and shard these tensors for each
rank. The weight loading casts the FP32 tensors to BF16 and skips the
`model.vision_backbone.*` tensors.

For token ids without image inputs, the checkpoint's model applies the causal
mask to every token, which is what this model computes. The bidirectional
attention among image tokens of the checkpoint's model is not implemented.

## Files

| File | Contents |
|------|----------|
| `hf_config.py` | `Molmo2HFConfig`, the `transformers` config class of the `molmo2` model type |
| `config.py` | `Molmo2TextConfig`, built from `text_config` of the HF config |
| `factory.py` | The registered class; the quantization, parallelism, serving dtype, prefill, KV cache dtype and decode context parallel checks |
| `model.py` | Text decoder, LM head, sampler, KV spec, KV binding and weight loading |
| `weight_loaders.py` | Loaders for the fused `att_proj` and `ff_proj` tensors and the two-part token embedding |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point |

The model uses the shared building blocks of vLLM Neuron 0.32.0.1.3.0
(`vllm_neuron.functional`, `vllm_neuron.nn`, `vllm_neuron.model.kv_cache`,
`vllm_neuron.model.config_utils` and `vllm_neuron.utils.weight_loader`). The
attention and the parallel layout follow `vllm_neuron/model/qwen3/model.py`,
reduced to BF16 and tensor parallelism with sequence parallelism in prefill.

## The config class

The checkpoint's `config.json` names its config class
(`configuration_molmo2.Molmo2Config`) through `auto_map`, which is remote
code. `plugin.register()` registers `Molmo2HFConfig` for the `molmo2` model
type with `transformers.AutoConfig`, which prefers a registered class over an
`auto_map` entry, also with `trust_remote_code`. The class keeps the fields of
the checkpoint config and builds `text_config`, `vit_config` and
`adapter_config` as plain configs from their nested dicts. Only `text_config`
is used. The tokenizer loads from `tokenizer.json` (`Qwen2Tokenizer`) without
the checkpoint's remote processor class.

## Feature status

| Feature | Status | Covered by |
|---------|--------|------------|
| Text generation, TP 16, LNC 1 | Implemented and validated on Trn2 | `test/integration/test_model.py` on Trn2 with vLLM Neuron 0.32.0.1.3.0 (batch 1 and batch 4 passed, model length 2048) and the `vllm serve` smoke in `../README.md`; `test/unit/test_tiny_model_cpu.py` on CPU (TP 4 with the per-rank head geometry of TP 16) |
| Prefill in one step (model length 2048) | Implemented; accuracy checked on short prompts only | `test/integration/test_model.py`, two prompts of 24 and 11 tokens in the 2048-token prefill bucket. The long-prompt `vllm serve` smoke (1,447 prompt tokens and 512 generated, 1,959 positions) checks only the token counts |
| KV head replication (TP above 8) | Implemented and validated on Trn2 | `test/integration/test_model.py` at TP 16 on Trn2 (2 ranks per KV head), `test/unit/test_tiny_model_cpu.py` (2 ranks per KV head), `test/unit/test_weight_mapping.py` (loaders at TP 16) |
| Two-part token embedding | Implemented | `test/unit/test_tiny_model_cpu.py` (prompts use the additional rows), `test/unit/test_weight_mapping.py` |
| Segmented (chunked) prefill | Implemented, untested on a device | `test/unit/test_tiny_model_cpu.py` on CPU (two 512-token chunks) |
| Model lengths above 2048 | Untested | None |
| TP 1, 2, 4 and 8 | Accepted, untested on a device | `test/unit/test_weight_mapping.py` (loaders) and `test/unit/test_config.py` (TP check) |
| Image and video input | Not implemented | None |
| Quantization, FP8 KV cache, prefix caching, structured outputs, LoRA | Not supported or untested | None |
| Speculative decoding | Not supported (the forward rejects it) | None |

## Parallelism

`check_tp_degree` in `model.py` accepts TP 1, 2, 4, 8 and 16 for this
checkpoint: the TP degree must divide the 32 query heads, divide the 8 KV
heads (or be a multiple of 8, which replicates each KV head), and divide the
intermediate size (12288) and the `lm_head` vocabulary (151936). At TP 16,
each rank has 2 query heads and 1 KV head, and ranks `2r` and `2r + 1` hold KV
head `r`.

The token embedding (`VocabDimShardedEmbedding`) shards its 152064 rows over
the ranks (9504 rows per rank at TP 16). The LM head is column-parallel over
the 151936 columns (9496 per rank at TP 16).

Prefill uses sequence parallelism: the embedding scatters the tokens over the
ranks, each attention and MLP all-gathers them and reduce-scatters the
result, and the final norm output is all-gathered. The prompt length (after
bucketing) must be larger than the TP degree and divisible by it. Decode uses
all-reduce. Data parallelism and decode context parallelism are not
implemented, and the factory rejects them.

## Kernels

| Path | Operation | Kernel |
|------|-----------|--------|
| Prefill | QKV, QK norm and RoPE | `NF.qkv_proj` |
| Prefill | Attention | `NF.flash_attention`, or `NF.segmented_attention` with segmented prefill |
| Prefill | O projection | `NF.o_proj` |
| Decode | QKV, QK norm, RoPE, attention, KV write and O projection | `NF.attention_decode` (fused block, causal mask from `pos_ids`) |
| Prefill and decode | SwiGLU MLP | `NF.mlp` |

The LM head is `vllm_neuron.nn.ColumnParallelLinear`, and the embedding is
`VocabDimShardedEmbedding`. The RMSNorms of the layers run in torch (FP32
normalization, then the BF16 gamma multiply). In CPU mode the same functions
run their torch fallback paths.

The prefill writes K and V into the paged cache with `index_put_` through
`paged_slot_indices`, which sends a padding slot (-1) to the null block. The
decode passes the per-head block table and write slots of
`build_per_head_block_table` and `build_per_head_slot_mapping` to
`NF.attention_decode` with `update_cache=True`.

A prefill without segmented prefill attends only to the tokens of its step,
so the factory rejects a `max_num_batched_tokens` smaller than
`max_model_len` unless `kv_segment_size_buckets` is set in `neuron_config`.
