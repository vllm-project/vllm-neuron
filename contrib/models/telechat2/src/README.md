# TeleChat2 on vLLM Neuron

The TeleChat2 implementation for the native route (`neuron_native`) of vLLM
Neuron 0.32.0.1.3.0, text only, for `chuhac/TeleChat2-35B`. The factory is
registered for `TeleChatForCausalLM`, the architecture in the checkpoint's
`config.json`.

| File | Content |
|---|---|
| `__init__.py` | Exports the factory and the config. |
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point. |
| `factory.py` | The registered class. It validates the model and engine configs and builds `model.py`. |
| `config.py` | `TeleChat2Config.from_configs(hf_config, neuron_config)`, with the Megatron-style field names of the checkpoint mapped. |
| `model.py` | RMSNorm, RoPE, the fused QKV loader, attention, MLP, decoder layer, backbone, LM head, KV spec, weight loading. |

## Architecture

| Parameter | TeleChat2-35B |
|---|---|
| Layers | 64 (`n_layer`) |
| Hidden size | 6,144 |
| Attention | 48 Q heads and 48 KV heads (MHA, `n_head`, `num_key_value_heads`), head dim 128; `query` and `key_value` projections without a bias; `dense` output projection with a bias; no QK-norm |
| Position | RoPE in the rotate_half form on the whole head, base 10,000; cos and sin rounded to FP16, as in the original model |
| MLP | SwiGLU, 20,480 (`ffn_hidden_size`); `gate_proj` and `up_proj` without a bias, `down_proj` with a bias |
| Norm | RMSNorm, epsilon 1e-5, before attention, before the MLP and after the last layer (`ln_f`); the variance is in FP32 and the weight multiplies after the cast back to BF16 |
| LM head | `lm_head`, not tied to the embedding |
| Vocabulary | 131,072 ids; the tokenizer has the same `vocab_size` |
| Length | `seq_length` and `training_seqlen` 8,192 in `config.json` |
| Compute dtype | BF16 (the checkpoint stores BF16) |

The checkpoint keys have the `transformer.` prefix
(`transformer.word_embeddings`, `transformer.h.N`, `transformer.ln_f`);
`lm_head.weight` has none. `get_weight_mappings` maps each parameter to its
key.

## Weight layout

- The checkpoint stores Q as `self_attention.query.weight`
  (`[48 * 128, hidden]`) and K and V together as
  `self_attention.key_value.weight` (`[48 * 2 * 128, hidden]`). The rows of
  each KV head hold K (128 rows) and then V (128 rows).
  `telechat2_qkv_weight_loader` takes the heads of a rank, splits K and V, and
  builds the fused `[hidden, q + k + v]` parameter of the plugin's QKV kernels.
- `dense.bias` and `down_proj.bias` are replicated on every rank. The kernels
  get no bias; the model adds each bias once, after the TP reduction.
- The other weights load through the plugin's `sharding_weight_loader`.

## Parallelism and paths

- Tensor parallelism shards the Q and KV heads, the MLP width and the
  vocabulary. The factory rejects a TP degree that does not divide the head
  count, the MLP width or the vocabulary, or that neither divides nor is a
  multiple of the KV head count.
- Prefill uses sequence parallelism: each rank holds `T / TP` tokens, and the
  padded prefill length must be larger than TP and divisible by it. Prefill
  runs `NF.qkv_proj` (with RoPE), `NF.flash_attention`, `NF.o_proj` and
  `NF.mlp`. The RMSNorms run in torch (`TeleChat2RMSNorm`), in the order of
  the original model: the weight multiplies after the cast back to BF16.
- Decode runs the fused decode kernel `NF.attention_decode` (QKV projection,
  RoPE, attention over the cache and output projection) with its fused norm
  and its cache update off. It passes the positions (`pos_ids`) and no
  attention mask, and the kernel path builds the causal mask from the
  positions. The model writes the new K and V to the cache itself. A rank with more than one KV head
  (3 at TP 16) passes a per-head block table
  (`build_per_head_block_table` of `vllm_neuron.model.kv_cache`) and the 4D
  cache; a rank with one KV head passes the 2D table and the 3D cache.

## KV cache writes and prefill

- Prefill and decode write the cache through `paged_slot_indices` and
  `scatter_new_kv` of `vllm_neuron.model.kv_cache`, which send a pad slot
  (-1) to the null block.
- Without segmented prefill, the prefill path attends only to the tokens of
  its own step (`NF.flash_attention`). `factory.py` therefore rejects an
  engine whose `max_num_batched_tokens` is smaller than `max_model_len` when
  segmented prefill is off, because a long prompt would prefill in more than
  one step. With segmented prefill on (`kv_segment_size_buckets`, or the
  plugin default for a token budget below the model length), the prefill path
  calls `NF.segmented_attention` over the cache.
- The original RoPE switches to NTK scaling for a sequence longer than
  `training_seqlen` (8,192). This implementation has only the unscaled RoPE,
  and the factory rejects a `max_model_len` above `training_seqlen`.

## Feature status

"CPU unit tests" are the tests in `test/unit/`, which run in CPU mode
(`VLLM_NEURON_CPU_MODE=1`); `test_tiny_engine.py` runs the NKI kernels in the
NKI simulator. "Device" is the integration test and the serve smoke on one
`trn2.48xlarge` at TP 16 and LNC 1 (see the validation report in
[../README.md](../README.md)); device results are pending.

| Feature | Status | Covered by |
|---|---|---|
| BF16 compute, BF16 checkpoint | Implemented | Device integration test and serve smoke (pending); CPU unit tests (`test_tiny_engine.py`) |
| Fused QKV loader (`query` + `key_value`) | Implemented | CPU unit tests (`test_layers.py`, `test_tiny_engine.py`) |
| TP 16 (3 Q heads and 3 KV heads per rank) | Implemented | Device integration test and serve smoke at LNC 1 (pending); CPU unit tests (QKV loader only) |
| TP 2 (2 KV heads per rank, per-head block table) | Implemented | CPU unit tests only (`test_tiny_engine.py`) |
| TP 1, 4, 8 | Implemented where the factory accepts them | Not tested |
| Short prompts (6 and 11 tokens) with 16 generated tokens, model length 2,048 | Implemented | Device integration test, batch 1 and batch 4 (pending) |
| One prompt of about 1,700 tokens with 256 generated tokens | Implemented | Device long-prompt serve smoke, no logit validation (pending) |
| Context above 2,048 tokens | Accepted up to 8,192 (`training_seqlen`) | Not tested |
| NTK-scaled RoPE (context above 8,192) | Rejected at construction | CPU unit tests (`test_config.py`) |
| Pad slots (-1) in prefill and decode | Implemented | CPU unit tests (`test_layers.py`) |
| Split prefill without segmented prefill | Rejected at construction | CPU unit tests (`test_config.py`) |
| Segmented prefill, prefix caching | Code path present | Not tested |
| `embed_layernorm`, `apply_residual_connection_post_layernorm`, tied embeddings | Rejected at construction | CPU unit tests (`test_config.py`) |
| Quantized checkpoints, a dtype other than BF16 | Rejected at construction | CPU unit tests (`test_config.py`) |
| FP8 KV cache | Not implemented | Not tested |
| Speculative decoding | Rejection-sampler branch present | Not tested |
| `inputs_embeds` | Rejected in `forward` | CPU unit tests (`test_layers.py`) |
| LoRA, pipeline parallelism | Not implemented | Not tested |
