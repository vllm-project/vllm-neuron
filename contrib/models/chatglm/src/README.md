# ChatGLM on vLLM Neuron

This directory holds the ChatGLM2 / ChatGLM3 implementation for the native
route (`neuron_native`) of vLLM Neuron 0.32.0.1.3.0. The target checkpoint is
`zai-org/chatglm3-6b`. The model is text only. The factory is registered for
the architecture strings `ChatGLMModel` (the one in the checkpoint's
`config.json`) and `ChatGLMForConditionalGeneration`.

| File | Content |
|---|---|
| `__init__.py` | Exports the factory and the config. |
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point. |
| `factory.py` | The registered class. It validates the model and engine configs and builds `model.py`. |
| `config.py` | `ChatGLMConfig.from_configs(hf_config, neuron_config)`. |
| `model.py` | Weight layout, RMSNorm, partial RoPE, attention, MLP, decoder layer, backbone, LM head, KV spec, weight loading. |
| `linear_fp32_acc.py` | The decode linear projection with FP32 accumulation and one rounding: the NKI kernel on Neuron, a torch path with the same numerics otherwise. |
| `kernels/linear_fp32_acc_tkg.py` | The NKI kernel of `linear_fp32_acc` and its torch reference. |

## Architecture

| Parameter | chatglm3-6b |
|---|---|
| Layers | 28 |
| Hidden size | 4096 |
| Attention | 32 Q heads and 2 KV groups (`multi_query_group_num`), head dim 128 (`kv_channels`), one fused `query_key_value` projection with a bias |
| Position | Partial RoPE on the first 64 dims of each head, on adjacent pairs (2j, 2j + 1), base 10,000 (`10000 * rope_ratio`) |
| MLP | SwiGLU, 13,696; `dense_h_to_4h` holds the gate rows, then the up rows; no bias |
| Norm | RMSNorm, epsilon 1e-5, before attention, before the MLP and after the last layer |
| LM head | `output_layer`, not tied to the embedding |
| Vocabulary | 65,024 ids (`padded_vocab_size`); the tokenizer has 64,798 |
| Length | `seq_length` 8,192 in `config.json` |
| Compute dtype | BF16 (the checkpoint stores FP16, and the loader casts it) |

The checkpoint keys have the `transformer.` prefix (`transformer.embedding`,
`transformer.encoder.layers.N`, `transformer.output_layer`).
`transformer.rotary_pos_emb.inv_freq` is a buffer that the model does not
load; `ChatGLMRotaryEmbedding` computes the RoPE tables.

## Weight layout

- The QKV loader (`select_qkv_rows`) takes the Q heads of a rank and the KV
  group of those heads. Q head `h` uses group `h // (num_heads / groups)`.
  When TP is larger than the group count, each group is on
  `TP / groups` ranks.
- The loader permutes the Q and K rows of each head: pair j of the rotating
  dims moves to dims (j, j + 64), and the dims that do not rotate fill the
  free places in their order (`rope_head_permutation`). The model then
  applies RoPE in the rotate_half form on the whole head, with cos 1 and sin
  0 for the dims that do not rotate. Q and K use the same permutation, so the
  attention scores do not change. V is not permuted. The RoPE tables are
  computed in FP32 and cast to BF16 before the rotation, as in the original
  model.
- `dense_h_to_4h` loads into two parameters, `gate_proj_weight` (rows
  `[0, I)`) and `up_proj_weight` (rows `[I, 2I)`), for `NF.mlp`.

## Parallelism and paths

- Tensor parallelism shards the Q heads, the KV groups (or replicates
  them), the MLP width and the vocabulary. The factory rejects a TP degree
  that gives an odd number of Q heads per rank, does not fit the group count,
  or does not divide the MLP width or the vocabulary.
- Prefill uses sequence parallelism: each rank holds `T / TP` tokens, and the
  padded prefill length must be larger than TP and divisible by it. Prefill
  runs `NF.rmsnorm_residual_prefill`, `NF.qkv_proj` (with the bias),
  `NF.flash_attention`, `NF.o_proj` and `NF.mlp`.
- Decode runs `linear_fp32_acc` for the QKV projection (bias added in FP32,
  softmax scale on the Q columns in FP32, one rounding), `NF.flash_attention`
  over the cached context of each sequence (`k_prior`, `v_prior`,
  `prior_used_len`), `linear_fp32_acc` with an FP32 output for the output
  projection, and `NF.mlp`. It does not use the plugin's fused decode kernel
  (`NF.attention_decode`).
- The TP reductions of the attention and MLP outputs (the reduce-scatter of
  prefill and the all-reduce of decode) run in FP32 and round to BF16 once.

## KV cache writes and prefill

- Prefill and decode write the cache through `paged_slot_indices` of
  `vllm_neuron.model.kv_cache`, which sends a pad slot (-1) to the null
  block. Decode reads the context with the block table and reads block 0
  for a -1 entry; the prior length of the attention kernel excludes it.
- Without segmented prefill, the prefill path attends only to the tokens of
  its own step (`NF.flash_attention`). `factory.py` therefore rejects an
  engine whose `max_num_batched_tokens` is smaller than `max_model_len` when
  segmented prefill is off, because a long prompt would prefill in more than
  one step. With segmented prefill on (`kv_segment_size_buckets`), the
  prefill path calls `NF.segmented_attention` over the cache.

## Feature status

"CPU unit tests" means a test in `test/unit/` that ran in CPU mode
(`VLLM_NEURON_CPU_MODE=1`) on vLLM Neuron 0.32.0.1.3.0, through the torch
fallbacks of the kernels. The NKI kernels, including `linear_fp32_acc_tkg`,
do not run in CPU mode. "Device" means the vLLM Neuron 0.32.0.1.3.0 run on one
`trn2.48xlarge` at TP 8 and LNC 1 that the validation report in
[../README.md](../README.md) describes: the integration test
(`test/integration/test_model.py`) and the serve smoke.

| Feature | Status | Covered by |
|---|---|---|
| BF16 compute, FP16 checkpoint | Implemented | Device integration test and serve smoke; CPU unit tests (`test_tiny_model.py`, `test_vllm_engine.py`) |
| QKV row selection and RoPE permutation | Implemented | CPU unit tests (`test_layers.py`, `test_tiny_model.py`) |
| TP 8 | Implemented | Device integration test and serve smoke, at LNC 1; CPU unit tests (row selection only) |
| TP 1, TP 2, TP 4 | Implemented | CPU unit tests only (TP 4 replicates each KV group on 2 ranks) |
| Other TP degrees | Implemented where the factory accepts them | Not tested |
| Short prompts (8 and 13 tokens) with 16 generated tokens, model length 2,048 | Implemented | Device integration test, batch 1 and batch 4 |
| One prompt of 1,706 tokens with 256 generated tokens (1,962 positions) | Implemented | Device long-prompt serve smoke (no logit validation) |
| Context above 2,048 tokens | Accepted up to 8,192 (`seq_length`) | Not tested |
| Pad slots (-1) in prefill and decode | Implemented | CPU unit tests (`test_pad_slots_keep_live_kv`) |
| Split prefill without segmented prefill | Rejected at construction | CPU unit tests (`test_config.py`) |
| Segmented prefill, prefix caching | Code path present | Not tested |
| `original_rope=False`, LayerNorm, `apply_residual_connection_post_layernorm`, `add_bias_linear`, `post_layer_norm=False` | Rejected at construction | CPU unit tests (`test_config.py`) |
| Quantized checkpoints (`quantization_bit`, `quantization_config`), P-tuning (`pre_seq_len`) | Rejected at construction | CPU unit tests (`test_config.py`) |
| FP8 KV cache | Not implemented | Not tested |
| Speculative decoding | Rejection-sampler branch present | Not tested |
| `inputs_embeds` | Rejected in `forward` | Not tested |
| LoRA, pipeline parallelism | Not implemented | Not tested |
