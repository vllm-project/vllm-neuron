# HyperCLOVAX-SEED-Vision text decoder: architecture and feature status

This package implements the text path of `HCXVisionForCausalLM` for the
`neuron_native` backend of vLLM Neuron 0.32.0.1.3.0: the Llama text decoder
and the tied `lm_head` of
`naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B` (revision
`a78900bdac94cabc4648fe42c9ed31c3f4d522bd`), in BF16. The SigLIP vision tower,
the C-Abstractor projector and the image newline embedding are not
implemented, and the model takes text input only.

## Architecture

| Parameter | Text decoder (Llama) |
|-----------|----------------------|
| Layers | 32 |
| Hidden size | 3072 |
| Intermediate size | 7168 |
| Attention heads | 24 query heads, 8 KV heads, head_dim 128 |
| Bias | None (`attention_bias` and `mlp_bias` are false) |
| Normalization | RMSNorm (eps 1e-5) |
| Activation | SwiGLU (SiLU) |
| Position | 1D RoPE (rotate_half), theta 1e8, no scaling |
| Vocabulary | 110592, `lm_head` tied to the token embedding (`logits_scaling` 1.0) |
| Context | 131072 (`max_position_embeddings`) |
| Checkpoint dtype | FP32 tensors; the config declares bfloat16, the serving dtype |

The checkpoint stores the text decoder under `language_model.model.*` and has
no `lm_head` tensor, so the head loads
`language_model.model.embed_tokens.weight`. The weight loading skips the
`vision_model.*`, `mm_projector.*` and `image_newline` tensors and casts each
weight once from FP32 to BF16.

## Files

| File | Contents |
|------|----------|
| `hf_config.py` | `HCXVisionHFConfig`, the `transformers` config class of the `hyperclovax_vlm` model type |
| `config.py` | `HCXTextConfig`, built from `text_config` of the HF config |
| `factory.py` | The registered class; the quantization, parallelism, encoder, prefill, KV cache dtype and decode context parallel checks |
| `model.py` | Text decoder, LM head, sampler, KV spec, KV binding and weight loading |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point |

The model uses the shared building blocks of vLLM Neuron 0.32.0.1.3.0
(`vllm_neuron.functional`, `vllm_neuron.nn`, `vllm_neuron.model.kv_cache` and
`vllm_neuron.utils.weight_loader`). The attention, the decode mask and the
parallel layout follow `vllm_neuron/model/llama3/model.py`, reduced to BF16
and tensor parallelism with sequence parallelism in prefill.

## The config class

The checkpoint's `config.json` names its config class
(`configuration_hyperclovax.HCXVisionConfig`) through `auto_map`, which is
remote code. `plugin.register()` registers `HCXVisionHFConfig` for the
`hyperclovax_vlm` model type with `transformers.AutoConfig`, which prefers a
registered class over an `auto_map` entry, also with `trust_remote_code`. The
class keeps the fields and defaults of the checkpoint's own class and builds
`text_config` (a `LlamaConfig`) and `vision_config` (a `SiglipVisionConfig`)
from their nested dicts.

## Feature status

"Covered by" names the test of the validation report in the folder's
`README.md` (Trn2, TP 4, LNC 1, model length 2,048) or the CPU unit test that
runs the path.

| Feature | Status | Covered by |
|---------|--------|------------|
| Text generation, TP 4, LNC 1 | Supported | `test_model_accuracy[1-2048]` and `[4-2048]`; the serve smoke; `test/unit/test_tiny_model_cpu.py` (TP 4) |
| BF16 (from the FP32 checkpoint) | Supported | `test_model_accuracy`, the serve smoke |
| Prefill in one step (model length 2048) | Supported; logits validated on prompts of 6 and 11 tokens | `test_model_accuracy`. The long-prompt serve smoke prefills a 1,453-token prompt without a reference comparison |
| Decode (`NF.attention_decode`) | Supported; logits validated for generated tokens 1 to 15 of each prompt (token 0 comes from the prefill) | `test_model_accuracy`. The long-prompt serve smoke runs 511 decode steps without a reference comparison |
| Batched decode (4 sequences) | Supported | `test_model_accuracy[4-2048]` |
| On-device greedy sampling | Supported | `test_model_accuracy` (`"all_greedy": true`) |
| Plugin entry point and config class (no remote code) | Supported | The serve smoke, without `--trust-remote-code`; `test/unit/test_registration.py` |
| Segmented (chunked) prefill | Implemented, untested on a device | `test/unit/test_tiny_model_cpu.py` (two 512-token chunks) |
| Model lengths above 2048 | Untested | None |
| TP 1, 2 and 8 | Accepted, untested on a device | `test/unit/test_weight_mapping.py`, `test/unit/test_config.py` |
| Asynchronous scheduling | Untested | None |
| Image input | Not implemented | None |
| Quantization, FP8 KV cache, prefix caching, LoRA, speculative decoding | Not supported or untested | None |

## Parallelism

`check_tp_degree` in `model.py` accepts TP 1, 2, 4 and 8 for this checkpoint:
the TP degree must divide the 24 query heads, divide the 8 KV heads (or be a
multiple of 8, which replicates each KV head), and divide the intermediate
size (7168) and the vocabulary (110592). At TP 4, each rank has 6 query heads
and 2 KV heads.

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
