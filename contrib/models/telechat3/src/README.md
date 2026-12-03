# TeleChat3 (`TeleChat3ForCausalLM`) on vLLM Neuron

This directory holds the `TeleChat3ForCausalLM` implementation for the native
route (`neuron_native`, the default route of vLLM Neuron 0.32.0.1.3.0). The
target checkpoint is `Tele-AI/TeleChat3-36B-Thinking` (`model_type:
telechat3`). The model is text only.

## Architecture

| Field | Value |
|-------|-------|
| Layers | 64 |
| Hidden size | 6144 |
| Intermediate size | 24576 (SwiGLU, SiLU) |
| Attention | GQA, 48 Q heads, 8 KV heads, head_dim 128, no bias |
| RoPE | YaRN ("rotate half"), theta 1000000, factor 4 (32768 / 8192 original positions), beta_fast 32, beta_slow 1, attention factor `0.07 * ln(4) + 1` = 1.0970 |
| Normalization | RMSNorm, eps 1e-5, before attention and before the MLP |
| Vocabulary | 131072 ids (the same as the SentencePiece tokenizer), untied `lm_head` |
| Max position embeddings | 32768 |
| Compute dtype | BF16 (the checkpoint stores BF16) |

TeleChat3 has the Llama decoder layout and the Llama checkpoint tensor names
(`model.layers.N.self_attn.q_proj.weight` and so on). The only model-specific
part is the RoPE. The checkpoint's `rope_scaling` has the type
`telechat3-yarn`: YaRN frequencies with `0.07 * ln(factor) + 1` as the
attention factor, where standard YaRN has `0.1 * ln(factor) + 1`, and with
`max_position_embeddings / original_max_position_embeddings` as the factor.
vLLM rewrites this rope type to `yarn` with the precomputed attention factor
before the model sees the config. `config.py` reads both forms and gives the
same YaRN parameters for each; `TeleChat3RotaryEmbedding` computes the YaRN
frequencies and multiplies the cos/sin tables by the attention factor, as the
HuggingFace rotary embedding does.

`model.py` is adapted from the BF16 path of the plugin's Llama3 model
(`vllm_neuron/model/llama3/model.py` in vLLM Neuron 0.32.0.1.3.0), with the
classes renamed and these changes:

- **YaRN RoPE only.** `TeleChat3RotaryEmbedding` replaces the Llama 3.1
  `llama3` frequency scaling with YaRN and the TeleChat3 attention factor, and
  rejects any other RoPE type. The tables go into the same `NF.qkv_proj` and
  `NF.attention_decode` kernels as in the Llama3 model.
- **BF16 weights only.** The quantized attention and MLP variants, their
  scale loaders and the draft-model MLP groups are removed, and `config.py`
  rejects a quantized checkpoint. The FP8 KV cache (the runtime
  `--kv-cache-dtype` option) is kept from the Llama code; it is not
  validated.
- **No LoRA, no Eagle3 hidden-state capture and no split sampling.** The
  per-slot LoRA weights, `SupportsLoRA`, `SupportsEagle3` and
  `SplitSamplingMixin` of the Llama3 model are removed.
- **Pad slots.** The prefill KV write maps pad slots (-1) to the null block
  through `paged_slot_indices` from `vllm_neuron.model.kv_cache`.
- **`checkpoint_mappings`.** The checkpoint key mapping of `load_weights` is a
  static method, so the tests check it against the checkpoint index.

The folder imports no other model package; the Llama3 code it needs is in
`model.py`.

## Files

| File | Purpose |
|---|---|
| `__init__.py` | Exports the factory `TeleChat3ForCausalLM` and `TeleChat3Config`. |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point. |
| `factory.py` | The class registered with vLLM. Builds `TeleChat3Config` (which validates the config), checks the TP head split and the prefill configuration of the engine, then builds `model.TeleChat3ForCausalLM`. |
| `config.py` | `TeleChat3Config` dataclass. Reads the remote config class, a dictionary or `config.json`, turns `rope_theta` / `rope_scaling` / `rope_parameters` into one YaRN `rope_parameters` with the TeleChat3 attention factor, and rejects the options that `model.py` does not implement. |
| `model.py` | RMSNorm, YaRN RoPE, attention, MLP, decoder layer, backbone, LM head, KV spec, weight loading. |

## Kernel paths

| Phase | Component | API |
|---|---|---|
| Prefill | QKV projection and RoPE | `NF.qkv_proj` (fused RoPE; in segmented prefill it also writes the post-RoPE K/V into the cache) |
| Prefill | Attention | `NF.flash_attention`, or `NF.segmented_attention` for chunked prefill |
| Prefill | Output projection | `NF.o_proj` |
| Prefill and decode | MLP | `NF.mlp` (SiLU) |
| Decode | QKV, RoPE, cache update, attention and output projection | `NF.attention_decode` |

## Parallelism

Tensor parallelism shards the query heads, the KV heads, the MLP intermediate
dimension and the vocabulary. The factory rejects a TP size that does not
divide the query head count (48), or that neither divides nor is a multiple
of the KV head count (8). TP 1, 2, 4, 8 and 16 also divide the intermediate
size (24576) and the vocabulary (131072). The integration test and the serve
example use TP 8 at LNC 2.

- At TP 8 each rank has 6 query heads and 1 KV head (no KV replication),
  3072 MLP columns and 16384 vocabulary rows.
- Prefill uses sequence parallelism: each rank holds `T / TP` of the tokens
  between the attention and MLP blocks, so the prefill bucket must divide by
  the TP size.
- Prefill attention is `NF.flash_attention` when the prompt fits in one step
  (`max_num_batched_tokens >= max_model_len`), and `NF.segmented_attention`
  over the paged cache with segmented prefill (`kv_segment_size_buckets`).
  The factory rejects `max_num_batched_tokens` below `max_model_len` without
  segmented prefill, because a single-step prefill attends only to the tokens
  of its own step.
- Decode uses the fused `NF.attention_decode` kernel with the in-kernel KV
  cache update (`kv_cache_update_idx` as `uint32`), then a TP all-reduce.
- The embedding and the LM head are sharded on the vocabulary dimension.
- The data parallel (attention, MLP, embedding, LM head) and decode context
  parallel paths of the Llama3 code are kept, but not validated.

## Feature status

"Device integration test" means `test/integration/test_model.py` runs the
feature on Neuron and validates its logits (two short prompts of 6 and 11
tokens, 16 tokens each, batch 1 and 4). "Serve smoke" means the three short
`/v1/completions` requests of the validation report, and "serve long-prompt
smoke" the 1,472-token prompt with 512 generated tokens, which checks only the
token counts. All device results are from vLLM Neuron 0.32.0.1.3.0 on one
`trn2.48xlarge`, TP 8 at LNC 2, with a 2048-token model length.

| Feature | Status |
|---|---|
| BF16 checkpoint and compute | Device integration test |
| TP 8, LNC 2, single node | Device integration test; serve smoke |
| TP 1, 2, 4, 16 | Valid head layouts, not validated on device. CPU mode covers TP 1 and TP 2 with tiny random-weight models. |
| YaRN RoPE with the TeleChat3 attention factor | Device integration test (up to 27 positions); serve long-prompt smoke (1,984 positions). The CPU tests check the cos/sin tables against the checkpoint's rule up to position 32767. |
| Single-step (flash-attention) prefill | Device integration test; serve long-prompt smoke |
| Segmented (chunked) prefill | Untested on device. CPU mode covers a 600-token prompt in two chunks of at most 512 tokens. |
| Fused decode attention kernel | Device integration test (15 decode steps per prompt); serve long-prompt smoke (511 decode steps) |
| On-device greedy sampling | Device integration test; serve smoke |
| Full-vocabulary raw logits (131072 ids) | Device integration test. Logprobs through the OpenAI server are untested. |
| Plugin entry point (`pip install -e`) | Serve smoke; a CPU unit test calls `plugin.register()` |
| Context up to 27 tokens | Device integration test |
| Context up to 1,984 tokens | Serve long-prompt smoke only, no logit check |
| Context beyond 1,984 tokens (up to 32768) | Untested |
| Decode batch sizes 1 and 4 | Device integration test. Other batch sizes untested |
| Prefix caching | Untested (the tests and the serve example turn it off) |
| FP8 KV cache (`--kv-cache-dtype`) | Kept from the Llama3 code, untested |
| Data parallelism, decode context parallelism | Kept from the Llama3 code, untested |
| Speculative decoding | Code path kept from the Llama3 code, untested |
| Attention or MLP bias, RoPE types other than YaRN, partial rotary | Rejected by `config.py` |
| Quantized checkpoints, non-BF16 checkpoints | Rejected by `config.py` |
| LoRA, structured outputs with async scheduling, multimodal input, pooling | Not implemented |
| Trn3 | Untested |

## Tests

The tests are in the folder above this one:

- `test/unit/test_telechat3_cpu.py`: registration, config parse and rejected
  options, the attention factor, the RoPE tables, a tiny TP 2 decoder layer
  against the HF `LlamaDecoderLayer`, the pad-slot KV write and the
  factory's checks.
- `test/unit/test_telechat3_weight_loading.py`: the weight mapping against
  the checkpoint index and the TP 8 loaders.
- `test/unit/test_tiny_telechat3_e2e.py`: the whole vLLM pipeline in CPU mode
  at TP 2 and TP 1 on a tiny random-weight checkpoint, with single-step and
  segmented prefill.
- `test/integration/test_model.py`: serves the model through vLLM on Neuron
  at TP 8 and LNC 2 and compares the raw logits with a HuggingFace golden
  reference.

All of them reach this directory through `test/_local_src.py`, which loads it
by file location under the module name `contrib_telechat3_src`.
