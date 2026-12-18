# Kanana-1.5-V text decoder: architecture and feature status

This package implements the text path of `KananaVForConditionalGeneration`
for the `neuron_native` backend of vLLM Neuron 0.32.0.1.3.0: the Llama text
decoder and the `lm_head` of `kakaocorp/kanana-1.5-v-3b-instruct` (revision
`2e00ef13ccec2e99459a8eada18a1bfd05bff44b`), in BF16. The Qwen2-VL vision
encoder and the C-Abstractor projector are not implemented, and the model
takes text input only.

## Architecture

| Parameter | Text decoder (Llama) |
|-----------|----------------------|
| Layers | 32 |
| Hidden size | 2048 |
| Intermediate size | 9216 |
| Attention heads | 32 query heads, 8 KV heads, head_dim 128 (the Q projection is 4096 wide) |
| Bias | None (`attention_bias` and `mlp_bias` are false) |
| Normalization | RMSNorm (eps 1e-5) |
| Activation | SwiGLU (SiLU) |
| Position | 1D RoPE (rotate_half), theta 8e6, no scaling |
| Vocabulary | 128259, `lm_head` with its own weight (`tie_word_embeddings` false) |
| Context | 32768 (`max_position_embeddings`) |
| Checkpoint dtype | BF16 |

The checkpoint stores the text decoder under `language_model.model.*` and the
head as `language_model.lm_head.weight`. The weight loading skips the
`vision_model.*` and `abstractor.*` tensors.

## Files

| File | Contents |
|------|----------|
| `hf_config.py` | `KananaVHFConfig`, the `transformers` config class of the `kanana-1.5-v` model type |
| `config.py` | `KananaVTextConfig`, built from `text_config` of the HF config |
| `factory.py` | The registered class; the quantization, parallelism, structured-output, prefill, KV cache dtype and decode context parallel checks |
| `model.py` | Text decoder, padded LM head, sampler, KV spec, KV binding and weight loading |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point |

The model uses the shared building blocks of vLLM Neuron 0.32.0.1.3.0
(`vllm_neuron.functional`, `vllm_neuron.nn`, `vllm_neuron.model.kv_cache`,
`vllm_neuron.model.config_utils` and `vllm_neuron.utils.weight_loader`). The
attention, the decode mask and the parallel layout follow
`vllm_neuron/model/llama3/model.py`, reduced to BF16 and tensor parallelism
with sequence parallelism in prefill.

## The config class

The checkpoint's `config.json` names its config class
(`configuration.KananaVConfig`) through `auto_map`, which is remote code.
`plugin.register()` registers `KananaVHFConfig` for the `kanana-1.5-v` model
type with `transformers.AutoConfig`, which prefers a registered class over an
`auto_map` entry, also with `trust_remote_code`. The class keeps the fields of
the checkpoint config and builds `text_config` (a `LlamaConfig`) from its
nested dict. `vision_config` and `projector_config` keep their fields and are
not used. The tokenizer loads from `tokenizer.json` without the checkpoint's
remote tokenizer class.

## Feature status

| Feature | Status | Covered by |
|---------|--------|------------|
| Text generation, TP 4, LNC 1 | Implemented; passes on Trn2 | `test/integration/test_model.py` on Trn2 with vLLM Neuron 0.32.0.1.3.0 (batch 1 and batch 4, model length 2048) and the `vllm serve` smoke; `test/unit/test_tiny_model_cpu.py` on CPU (TP 4) |
| Prefill in one step (model length 2048) | Implemented; logit accuracy checked on short prompts only (28 positions at most), untested on longer sequences | `test/integration/test_model.py`, two prompts of 7 and 12 tokens with 16 generated tokens in the 2048-token prefill bucket. The long-prompt serve smoke (a 1,454-token prompt and 512 generated tokens) checks only the token counts |
| Vocabulary padding (128259 to a multiple of the TP size) | Implemented | `test/integration/test_model.py` on Trn2 (128260 at TP 4), `test/unit/test_tiny_model_cpu.py` (2051 tokens at TP 4), `test/unit/test_weight_mapping.py` (head loader and pad mask) |
| Segmented (chunked) prefill | Implemented, untested on a device | `test/unit/test_tiny_model_cpu.py` on CPU (two 512-token chunks) |
| Model lengths above 2048 | Untested | None |
| TP 1, 2, 8 and 16 | Accepted, untested on a device | `test/unit/test_weight_mapping.py` (loaders) and `test/unit/test_config.py` (TP check) |
| Image input | Not implemented | None |
| Quantization, FP8 KV cache, prefix caching, structured outputs, LoRA, speculative decoding | Not supported or untested | None |

## Parallelism

`check_tp_degree` in `model.py` accepts TP 1, 2, 4, 8 and 16 for this
checkpoint: the TP degree must divide the 32 query heads, divide the 8 KV
heads (or be a multiple of 8, which replicates each KV head), and divide the
intermediate size (9216). At TP 4, each rank has 8 query heads and 2 KV
heads.

The vocabulary (128259) is not a multiple of the TP degree. The token
embedding (`VocabDimShardedEmbedding`) and the LM head pad it to the next
multiple (128260 at TP 4) with zero rows on the last rank. With on-device
sampling, the forward sets the logits of the pad columns to the BF16 minimum
before the sampler, and the gathered logits drop the pad columns. Structured
outputs are rejected, because their token mask does not cover the pad
columns.

Prefill uses sequence parallelism: the embedding scatters the tokens over the
ranks, each attention and MLP all-gathers them and reduce-scatters the
result, and the final norm output is all-gathered. The prompt length (after
bucketing) must be larger than the TP degree and divisible by it. Decode uses
all-reduce. Data parallelism and decode context parallelism are not
implemented, and the factory rejects them.

## Kernels

| Path | Operation | Kernel |
|------|-----------|--------|
| Prefill | QKV with RoPE | `NF.qkv_proj` |
| Prefill | Attention | `NF.flash_attention`, or `NF.segmented_attention` with segmented prefill |
| Prefill | O projection | `NF.o_proj` |
| Decode | QKV, RoPE, attention, KV write and O projection | `NF.attention_decode` (fused block) |
| Decode | Attention mask | `NF.gen_attention_decode_mask`, built once per step and shared by all layers |
| Prefill and decode | SwiGLU MLP | `NF.mlp` |

The LM head is `vllm_neuron.nn.ColumnParallelLinear`, and the embedding is
`VocabDimShardedEmbedding`. In CPU mode the same functions run their torch
fallback paths.

The O projection and the MLP kernels round each rank's partial sum to BF16;
the model reduces the partial sums in FP32, adds the residual in FP32 and
rounds to BF16 once.

The prefill writes K and V into the paged cache with `index_put_` through
`paged_slot_indices`, which sends a padding slot (-1) to the null block. The
decode passes vLLM's block table and write slots (cast to uint32) to
`NF.attention_decode` with `update_cache=True`.

A prefill without segmented prefill attends only to the tokens of its step,
so the factory rejects a `max_num_batched_tokens` smaller than
`max_model_len` unless `kv_segment_size_buckets` is set in `neuron_config`.
