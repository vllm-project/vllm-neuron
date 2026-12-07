# HyperCLOVAX-SEED-Think-14B

Native (`neuron_native`) implementation of
`naver-hyperclovax/HyperCLOVAX-SEED-Think-14B` (`HyperCLOVAXForCausalLM`). The
model is text-only. The checkpoint stores fp32 weights. The loader casts each
weight to bf16.

## Architecture

| Parameter              | Value |
|------------------------|-------|
| hidden_size            | 6144 |
| intermediate_size      | 14336 |
| num_hidden_layers      | 38 |
| num_attention_heads    | 48 |
| num_key_value_heads    | 8 |
| head_dim               | 128 |
| vocab_size             | 110592 |
| max_position_embeddings | 131072 |
| rope_theta             | 1e8 |
| attention_multiplier   | 0.0078125 (the softmax scale) |
| embedding_multiplier   | 10.0 |
| logits_scaling         | 0.125 |
| residual_multiplier    | 1.0 |
| use_post_norm          | true |
| tie_word_embeddings    | false |
| Activation             | SiLU (SwiGLU MLP) |
| Normalization          | RMSNorm |

## Key Differences from Llama3

- **Peri-layer normalization.** `post_norm1` normalizes the attention output,
  and `post_norm2` normalizes the MLP output. Each normalization occurs before
  the residual add.
- **muP multipliers.** The model multiplies the embedding output by
  `embedding_multiplier` and the logits by `logits_scaling`. It multiplies each
  residual branch by `residual_multiplier`. The attention softmax scale is
  `attention_multiplier`, not `1 / sqrt(head_dim)`.
- **fp32 checkpoint.** The loader casts the weights to bf16.

## Kernel Paths

| Phase | Component | API |
|-------|-----------|-----|
| Prefill | QKV projection with fused RoPE | `NF.qkv_proj` |
| Prefill (one step) | KV cache write, then attention | torch `index_put_`, then `NF.flash_attention` |
| Prefill (segmented) | KV cache write in the QKV kernel, then attention over the cache | `NF.qkv_proj` with `slot_mapping`, then `NF.segmented_attention` |
| Prefill | Output projection | `o_proj` (`src/o_proj.py`: `NF.o_proj`, with an fp32-input torch fallback) |
| Decode | QKV, RoPE, attention, cache update and output projection | `NF.attention_decode` |
| Prefill and decode | SwiGLU MLP | `NF.mlp` |

Norms, the embedding, the decode mask and the `lm_head` use torch.

## Prefill and the KV cache

- **Two prefill paths.** When segmented prefill is off, a prompt prefills in
  one step: the model writes the step's K/V to the paged cache and runs flash
  attention over the step's own tokens. When segmented prefill is on
  (`kv_segment_size_buckets`), each step's queries attend to the earlier
  tokens of the prompt in the paged cache through `NF.segmented_attention`.
- **Scheduling check.** The one-step path is correct only if no prompt
  prefills in more than one step. The factory therefore refuses, when
  segmented prefill is off, a token budget (`max_num_batched_tokens`) below
  `max_model_len` and prefix caching. When segmented prefill is on, it refuses
  a prefill token bucket that is not a multiple of 128, because the runner
  runs such a step on the one-step path.
- **Padding slots.** The runner marks an inactive token slot with -1
  (`PAD_SLOT_ID`). Both prefill paths map the slots through
  `paged_slot_indices` (`vllm_neuron/model/kv_cache.py`), which sends a -1
  slot, and a slot past the end of the cache, to the null block 0. The decode
  kernel receives the slots as uint32, where -1 is out of range, and skips
  them.

## Parallelism

- Tensor parallelism shards the Q heads, the KV heads, the MLP intermediate
  dimension, the embedding and the LM head over the vocabulary. The TP size
  must divide 48, 14336 and 110592, and it must divide 8 (the KV head count)
  or be a multiple of 8. Above 8, each KV head repeats on TP / 8 ranks.
- Prefill uses sequence parallelism: all-gather before attention and MLP, and
  reduce-scatter after them. Decode uses all-reduce.
- The attention TP reduction adds the partial sums in fp32. In prefill, the O
  projection kernel gets an fp32 input and writes an fp32 output. In decode,
  the code casts the bf16 output of the attention kernel to fp32 before the
  all-reduce. The softmax scale is 1/128, so the attention output is small. A
  bf16 sum of the partials then adds more error than the base bf16 error.

## Copied code

`src/o_proj.py` adapts the torch fallback of
`vllm_neuron/functional/attention/o_proj.py` (`_torch_o_proj_impl`) for an
fp32 input with a bf16 weight. The plugin's NKI kernel accepts that input, but
the plugin's torch fallback multiplies the two tensors as they are, which torch
refuses. `o_proj` calls the plugin's `NF.o_proj` whenever the kernel can run or
the dtypes agree, and the local fallback otherwise (CPU mode without the NKI
simulator, `VLLM_NEURON_DISABLE_NKI_KERNELS=1`, or a shape that the kernel does
not take).

The folder's top-level `README.md` has the test commands and the validation
report.

## Feature Status

"Logit-validated" means covered by `test_model_accuracy[1-2048]` and
`[4-2048]` on `trn2.48xlarge` at TP 8 and LNC 1 (two prompts of 6 and 11
tokens, 16 generated tokens each). "Serve smoke" is the `vllm serve` run in
the folder's validation report, and "tiny CPU test" is
`test/unit/test_tiny_hyperclovax_e2e.py`.

| Feature | Status |
|---------|--------|
| BF16 (from the fp32 checkpoint) | Supported. Logit-validated; serve smoke |
| One-step prefill | Supported. Logit-validated; the serve smoke prefills a 953-token prompt without a reference comparison; tiny CPU test |
| Segmented prefill | Tiny CPU test only (600 tokens). Not tested on Neuron |
| Decode (`NF.attention_decode`) | Logit-validated for generated tokens 1 to 15 of each prompt (token 0 comes from the prefill step); the serve smoke runs 1,023 decode steps after the 953-token prompt without a reference comparison |
| Batched decode (4 sequences) | Logit-validated by `test_model_accuracy[4-2048]` |
| On-device greedy sampling | Logit-validated; serve smoke (`temperature` 0) |
| Plugin entry point (`pip install -e`) | Serve smoke; the registration contract is CPU-tested |
| Model length 2,048 | Logits validated for sequences of at most 27 tokens; the serve smoke reaches 1,977 of the 2,048 positions without a reference comparison |
| Model length above 2,048 tokens | Not tested |
| Prefix caching | Not tested (needs segmented prefill; refused without it) |
| Quantization | Not supported |
| FP8 KV cache | Not tested |
| LoRA, pipeline parallelism | Not supported |
| Multimodal | Not applicable (text-only model) |
