# Bloom on vLLM Neuron

This directory holds the `BloomForCausalLM` implementation for the native
route (`neuron_native`) of vLLM Neuron 0.32.0.1.3.0. The target checkpoint is
`bigscience/bloom-560m`. The model is text only.

| File | Content |
|---|---|
| `__init__.py` | Exports the factory and the config. |
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point. |
| `factory.py` | The registered class. It validates the model and engine configs and builds `model.py`. |
| `config.py` | `BloomConfig.from_configs(hf_config, neuron_config)`. |
| `model.py` | Attention, MLP, decoder block, backbone, LM head, KV spec, weight loading. |

## Architecture

| Parameter | bloom-560m |
|---|---|
| Layers | 24 |
| Hidden size | 1024 |
| Attention heads | 16 (MHA, 16 KV heads), head dim 64, padded to 128 |
| MLP | Non-gated, 4096, GELU (tanh approximation), with biases |
| Norm | LayerNorm with bias, epsilon 1e-5. BF16 input and output; the statistics and the affine step use fp32, as torch's LayerNorm does for a BF16 tensor on CPU |
| Position | ALiBi (no RoPE, no learned positions) |
| Embedding | LayerNorm after the word embedding |
| LM head | Tied to the word embedding |
| Vocabulary | 250,880 |
| Compute dtype | BF16 (the checkpoint stores FP16, and the loader casts it) |

The checkpoint keys have no `transformer.` prefix and no `lm_head` key.
`lm_head.weight` loads from `word_embeddings.weight`.

## ALiBi on the standard attention kernels

Bloom adds a per-head linear bias `slope_h * j` to the score of key `j`. The
plugin's prefill and decode attention kernels have no bias input, so the
model puts the bias into the QK dot product. Each head is padded from 64 to
128 dims, and 5 of the pad dims hold the bias terms:

```text
input X' = [LN(x), a, b, 0...]          a = pos // 256, b = pos % 256
key   K' = [k, a, a, b, b, 1, 0...]
query Q' = [q, 256*c_hi, 256*c_lo, c_hi, c_lo, -c*pos_q, 0...]
value V' = [v, 0...]
```

`c = slope / softmax_scale`, and `c_hi + c_lo` is `c` split into two bfloat16
values. So `Q'.K' = q.k + c * (pos_k - pos_q)`, and the scaled score is
`q.k / sqrt(d) + slope * (pos_k - pos_q)`. The `-slope * pos_q` term is the
same for every key of one query, so softmax removes it. It keeps the score
small, which keeps the bfloat16 rounding small.

- The QKV weight and bias build these dims at load time
  (`build_augmented_qkv_weight`, `build_augmented_qkv_bias`). The hidden
  state gets 256 position-feature columns (`alibi_position_features`), so the
  augmented input width is 1280, a multiple of 256.
- The KV cache stores K' and V' with 128 dims, so the decode kernel and the
  segmented prefill path read the bias terms of each cached key.
- The output projection has zero rows for the pad dims
  (`build_padded_o_proj_weight`), and the V' pad dims are zero.
- `a` and `b` are exact in bfloat16 for positions below 65,536.
  `factory.py` rejects a `max_model_len` above 65,536.
- The decode kernel gets `cos=None` and `sin=None`, so it applies no RoPE.

## Parallelism and paths

- Tensor parallelism shards the heads, the MLP width (4096) and the
  vocabulary. The constructors reject a TP degree that does not divide the 16
  heads, the MLP width or the vocabulary.
- Prefill uses sequence parallelism: each rank holds `T / TP` tokens, and the
  padded prefill length must be larger than TP and divisible by it. At TP 1
  the fused QKV width is 3 x 16 x 128 = 6144 columns. The prefill QKV kernel
  takes at most 4096 columns, so the prefill projection uses two kernel calls
  (`qkv_prefill_tiles`). Decode uses one fused call.
- Decode uses the fused attention kernel (`NF.attention_decode`) with the
  shared vLLM KV mapping: the 2D block table and the slots `[B, S]`. The
  kernel writes the new K' and V' into the cache (`update_cache=True`).
- The MLP uses `NF.mlp` with `skip_gate=True` for the non-gated GELU. Prefill
  adds the output bias once after the TP reduction. Decode and the CPU torch
  path add `1/TP` of it on each rank before the reduction.

## KV cache writes and prefill

- The prefill path writes the cache itself, through `paged_slot_indices` of
  `vllm_neuron.model.kv_cache`, which sends a pad slot (-1) to the null block.
  The decode path gives the slots to `NF.attention_decode`, which keeps a pad
  slot out of range of the live blocks.
- Without segmented prefill, the prefill path attends only to the tokens of
  its own step (`NF.flash_attention`). `factory.py` therefore rejects an
  engine whose `max_num_batched_tokens` is smaller than `max_model_len` when
  segmented prefill is off, because a long prompt would prefill in more than
  one step. With segmented prefill on (`kv_segment_size_buckets`), the
  prefill path calls `NF.segmented_attention` over the cached K' and V'.

## Feature status

"CPU unit tests" means a test in `test/unit/` that ran in CPU mode
(`VLLM_NEURON_CPU_MODE=1`) on vLLM Neuron 0.32.0.1.3.0, through the torch
fallbacks of the kernels. The NKI kernels do not run in CPU mode. "Device
integration test" means `test/integration/test_model.py` (batch 1 and batch 4,
model length 2,048, prompts of 6, 11 and 2,016 tokens with 16 generated tokens
each), and "serve smoke" means the two `vllm serve` checks of the validation
report in `../README.md` (prompts of 5 to 10 tokens with 32 generated tokens,
and one 1,855-token prompt with 128 generated tokens). Both ran on one
`trn2.48xlarge` at TP 1 and LNC 1 on vLLM Neuron 0.32.0.1.3.0.

| Feature | Status | Covered by |
|---|---|---|
| BF16 compute, FP16 checkpoint | Implemented | CPU unit tests (`test_tiny_model.py`), device integration test, serve smoke |
| ALiBi layout | Implemented | CPU unit tests (`test_alibi.py`, `test_tiny_model.py`), device integration test (positions up to 2,031) |
| TP 1 | Implemented | CPU unit tests, device integration test, serve smoke (LNC 1) |
| TP 2 | Implemented | CPU unit tests only |
| Other TP degrees | Implemented | Not tested |
| Context up to 2,048 tokens | Implemented | Device integration test (a 2,016-token prompt and 16 generated tokens reach position 2,031), serve smoke (1,855 + 128 tokens) |
| Context above 2,048 tokens | Accepted up to 65,536 | Not tested |
| `apply_residual_connection_post_layernorm=True` | Implemented | CPU unit tests only |
| Pad slots (-1) in prefill and decode | Implemented | CPU unit tests (`test_pad_slots_keep_live_kv`) |
| Split prefill without segmented prefill | Rejected at construction | CPU unit tests (`test_config.py`) |
| Segmented prefill, prefix caching | Code path present | Not tested |
| Quantized checkpoints | Rejected at construction | CPU unit tests (`test_config.py`) |
| FP8 KV cache | Not implemented | Not tested |
| Speculative decoding | Rejection-sampler branch present | Not tested |
| `inputs_embeds` | Rejected in `forward` | Not tested |
| LoRA, multimodal input | Not implemented | Not tested |
| Data parallelism | No data-parallel code in this folder | Not tested |
