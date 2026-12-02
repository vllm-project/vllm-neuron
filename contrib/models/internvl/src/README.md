# InternVL3 text decoder: architecture and feature status

This package implements the text path of `InternVLForConditionalGeneration`
for the `neuron_native` backend of vLLM Neuron 0.32.0.1.3.0: the Qwen2 text
decoder and the `lm_head` of `OpenGVLab/InternVL3-1B-hf` (revision
`014c0583a0d4bedf29fbe2dbff4f865eb998e171`), in BF16. The InternViT vision
tower and the multimodal projector are not implemented, and the model takes
text input only.

## Architecture

| Parameter | Text decoder (Qwen2) |
|-----------|----------------------|
| Layers | 24 |
| Hidden size | 896 (padded to 1024 on the device, see below) |
| Intermediate size | 4864 |
| Attention heads | 14 query heads, 2 KV heads, head_dim 64 |
| Bias | Q, K and V. O has no bias |
| Normalization | RMSNorm (eps 1e-6) |
| Activation | SwiGLU (SiLU) |
| Position | 1D RoPE, theta 1000000, `rope_scaling` dynamic with factor 2 |
| Vocabulary | 151674, separate `lm_head` |
| Checkpoint dtype | bfloat16 |

The checkpoint stores the text decoder under `language_model.model.*` and the
head as `language_model.lm_head.weight`. The weight loading maps these
tensors and skips the `vision_tower.*` and `multi_modal_projector.*` tensors.
`config.json` leaves `text_config.tie_word_embeddings` unset (untied), and
the checkpoint has its own head tensor. The `transformers` top-level config
reports `tie_word_embeddings` as true, so the config reads the field from
`text_config` only.

## Files

| File | Contents |
|------|----------|
| `config.py` | `InternVLTextConfig`, built from `text_config` of the HF config |
| `factory.py` | The registered class, the quantization, encoder, prefill and model length checks |
| `model.py` | Text decoder, LM head, sampler, KV spec and weight loading |
| `weight_loaders.py` | Padded QKV, QKV bias and O loaders |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point |

## Feature status

| Feature | Status | Covered by |
|---------|--------|------------|
| Text generation, TP 2, LNC 1 | Supported | `test/integration/test_model.py` on Trn2 with vLLM Neuron 0.32.0.1.3.0 (batch 1 and batch 4, model length 2048); `test/unit/test_tiny_model_cpu.py` on CPU |
| Prefill in one step (model length 2048) | Supported; accuracy checked on short prompts only | `test/integration/test_model.py`, two prompts of 6 and 11 tokens in the 2048-token prefill bucket. The long-prompt serve smoke (one 1,447-token prompt) checks only the token counts and the finish reason |
| Segmented (chunked) prefill | Implemented, untested on a device | `test/unit/test_tiny_model_cpu.py` on CPU (two 512-token chunks) |
| Model lengths above 2048 | Untested | None. The factory rejects a length above 32768 |
| TP 1 | Accepted, untested on a device | `test/unit/test_weight_mapping.py` (loaders) and `test/unit/test_config.py` (TP check) |
| Image and video input | Not implemented | None |
| Quantization, FP8 KV cache, prefix caching, LoRA, speculative decoding | Not supported or untested | None |

## Parallelism

The text decoder supports the TP degrees that `check_tp_degree` in
`model.py` accepts; for InternVL3-1B these are 1 and 2:

- 14 query heads divide by 1, 2, 7 and 14.
- At TP 7 the 2 KV heads do not divide evenly, and at TP 14 the intermediate
  size (4864) and the vocabulary (151674) do not divide by 14.
- At TP 2, each rank has 7 query heads and 1 KV head. The fused decode
  attention kernel needs an even number of query heads on each rank, so the
  loaders add one zero query head on each rank (8 heads). The zero rows of
  the O projection remove the output of the padded head, so the model output
  does not change. Head padding needs exactly 1 KV head on each rank.

Prefill uses sequence parallelism: the embedding scatters the tokens over the
ranks, each attention and MLP all-gathers them and reduce-scatters the
result, and the final norm output is all-gathered. Decode uses all-reduce.

## Kernels

On a Neuron device, each main attention and MLP operation runs in an NKI
kernel of the plugin:

| Path | Operation | Kernel |
|------|-----------|--------|
| Prefill | QKV with bias and RoPE | `NF.qkv_proj` |
| Prefill | Attention | `NF.flash_attention`, or `NF.segmented_attention` with segmented prefill |
| Prefill | O projection | `NF.o_proj` |
| Decode | QKV with bias, RoPE, attention, KV write and O projection | `NF.attention_decode` (fused block) |
| Prefill and decode | SwiGLU MLP | `NF.mlp` |

The LM head is `vllm_neuron.nn.ColumnParallelLinear`, and the embedding is
`VocabDimShardedEmbedding`. In CPU mode the same functions run their torch
fallback paths.

### Hidden padding

The fused kernels shard the hidden size in tiles of 128 over the LNC cores.
896 / 128 is 7, which does not divide by an LNC degree of 2. The model thus
pads the text hidden size to 1024 (the next multiple of 256) with zeros:

- The embedding keeps 896. The model pads the hidden states after the
  embedding.
- The QKV, gate/up and LM head weights get zero rows for the pad inputs.
- The O and down weights get zero columns for the pad outputs.
- The RMSNorm divides by 896, not 1024. Its weight is zero in the pad.

The pad thus stays zero through all layers, and the model output does not
change. `InternVLTextConfig.hidden_size_padded` holds the padded size. The
model pads at every LNC degree, including the LNC 1 of the tested setup.

### Row-parallel precision

The O projection and the MLP kernels round each rank partial sum to BF16. The
attention and the MLP cast the partial sum to FP32 and reduce it in FP32, and
the decoder layer adds the residual in FP32 and rounds to BF16 one time. A
BF16 reduce and a BF16 residual add would give one more rounding for each
sublayer than the HF BF16 model.

### KV cache writes

The prefill writes K and V into the paged cache with `index_put_`, through
`paged_slot_indices` of `vllm_neuron/model/kv_cache.py`, which sends a
padding slot (-1) to the null block. The decode passes vLLM's block table and
write slots (cast to uint32) to `NF.attention_decode` with
`update_cache=True`. A padding slot is out of range after the cast: the
kernel skips it, and the torch fallback of CPU mode writes it to the last
cache slot, which holds no token. `test/unit/test_tiny_model_cpu.py` checks
that the padding slots of a prefill do not write the last KV block.

## RoPE

The checkpoint sets `rope_type: dynamic` with factor 2. HF dynamic NTK scaling
changes the frequencies only for a sequence longer than
`max_position_embeddings` (32768), so the model computes unscaled RoPE, and
the factory rejects a `max_model_len` above 32768. vLLM itself multiplies the
maximum length by the factor and would accept up to 65536.

## Prefill chunking

A prefill without segmented prefill attends only to the tokens of its step.
The factory therefore rejects a `max_num_batched_tokens` smaller than
`max_model_len` unless `kv_segment_size_buckets` is set in `neuron_config`.
