# MiMo-V2 on Neuron: architecture and feature status

This package runs the text decoder of `MiMoV2ForCausalLM` checkpoints on the
`neuron_native` backend of vLLM Neuron 0.32.0.1.3.0. The tested checkpoint is
`XiaomiMiMo/MiMo-V2.6-Flash-RL` (revision
`9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92`). The model takes text input
only: the vision tower and the audio encoder of the checkpoint are not loaded.
`factory.py` validates the configs and builds `model.py`.

| File | Contents |
|------|----------|
| `config.py` | `MiMoV2Config.from_configs`: maps the checkpoint `config.json` keys (`hybrid_layer_pattern`, `moe_layer_freq`, `swa_rope_theta`, `swa_num_key_value_heads`, `layernorm_epsilon`, a flat `rope_parameters`) to one dataclass |
| `factory.py` | The registered class; config and engine checks; the multimodal `from_configs` signature of the model runner |
| `model.py` | The decoder stack, the vocabulary-sharded embedding and LM head, `get_kv_spec`, `bind_kv_cache`, `load_weights` |
| `attention.py` | Full and sliding-window attention with sinks, the head slot layout and the RoPE tables |
| `moe.py` | The dense MLP of layer 0 and the MoE block |
| `weights.py`, `loader.py` | The FP8 block and MXFP4 dequantization, the fused `qkv_proj` layout and the per-rank state dict |
| `plugin.py` | The `vllm.general_plugins` entry point |

## Architecture

The values are those of `XiaomiMiMo/MiMo-V2.6-Flash-RL`.

- 48 decoder layers, hidden size 4096, vocabulary 152,576, separate
  `lm_head` (not tied).
- Each query and key head has 192 channels, each value head 128. RoPE
  (rotate-half) applies to the first 64 channels of each Q and K head
  (`partial_rotary_factor` 0.334). The values are scaled by
  `attention_value_scale` 0.707.
- Layers 0, 5, 11, 17, 23, 29, 35, 41 and 47 use full attention with 64 query
  heads, 4 KV heads and RoPE theta 10,000,000.
- The other 39 layers use sliding-window attention with 64 query heads,
  8 KV heads, a 128-token window, RoPE theta 10,000, and one learned sink
  logit for each query head.
- Layer 0 has a dense SwiGLU MLP (width 16,384). The other 47 layers have a
  MoE block with 256 experts (width 2,048) and top-8 routing: sigmoid scores,
  a selection-only correction bias, normalized top-8 weights, no shared
  expert.
- RMSNorm epsilon 1e-6.
- The multi-token prediction modules (`model.mtp.*`), the vision tower
  (`visual.*`) and the audio encoder (`audio_encoder.*`,
  `speech_embeddings.*`) are not loaded.

## Weights

The checkpoint stores three formats:

- FP8 e4m3 with one fp32 scale for each 128 x 128 block
  (`weight_scale_inv`): the fused `qkv_proj` and the dense MLP of layer 0.
- MXFP4 (`weight_scale`): the experts. Each byte holds two E2M1 values, the
  even column in the low nibble, and each group of 32 values of a row has
  one E8M0 scale.
- bf16: `o_proj`, the embedding, the LM head, the router weights, the norms
  and the sinks. The router correction bias is fp32.

The fused `qkv_proj` of every layer is stored in 4 chunks (the
`num_key_value_heads` of the config, also in the sliding layers). Chunk `c`
is `[Q_c | K_c | V_c]`: 16 query heads, then the key heads and the value
heads of that chunk (1 of each in a full layer, 2 in a sliding layer). Each
chunk has its own grid of 128-row scale blocks: a full-layer chunk has 3,392
rows and 27 scale rows (`weights.scale_row_index`). `weights.fused_qkv_rows`
gives the rows of the heads that one rank holds.

The loader converts each weight to bf16 at load time: an FP8 weight as
`(fp8.float() * scale).to(bfloat16)`, an MXFP4 weight as
`e2m1 * 2 ** (scale - 127)`, which is exact in bf16. It reads only the rows
and columns that one rank holds. A checkpoint with FP8 experts
(`quantization_config.store_dtype` `fp8`) loads through the same FP8 path.

vLLM passes the `model` argument of the engine to `load_weights`. A local
directory is read as given. A Hugging Face Hub id (`vllm serve
XiaomiMiMo/MiMo-V2.6-Flash-RL`) is read from the snapshot of the engine's
`--revision` in the Hugging Face cache (`weights.local_checkpoint_dir`). The
JSON files and the shards that hold text decoder tensors are downloaded
first if they are not in the cache yet.

## Head slot layout

The decode kernel accepts a head dimension of 128 or less, or a multiple of
128. So the fused QKV weight and the KV cache give each head a slot of 256
channels. A channel that no weight row fills is zero, and a zero channel adds
nothing to Q.K or to P.V.

Within a Q or K slot, the loader places the rows of a head so that one
rotate-half RoPE over the whole slot computes the partial RoPE of the
checkpoint (`attention.qk_slot_index`):

| Head channels | Slot channels |
|---------------|---------------|
| 0-31 (first rotary half) | 0-31 |
| 32-63 (second rotary half) | 128-159 |
| 64-159 | 32-127 |
| 160-191 | 160-191 |
| (none) | 192-255 (zero) |

Rotate-half pairs slot channel `c` with `c + 128`, so channels 0-31 pair with
128-159, as head channels 0-31 pair with 32-63. The RoPE tables
(`attention.rope_tables`) hold the 32 rotary frequencies, then cos 1 and sin 0
for slot channels 32-127, so the other channels pass through unchanged. Q and
K use the same layout, so Q.K is the same as in the checkpoint layout. The V
slot keeps the 128 value channels first, and the attention output keeps those
128 channels. The KV cache stores the slotted K and V (`head_size` 256).

## Precision

The model computes in bf16 in the order of the remote code of the checkpoint
(`modeling_mimo_v2.py`): the residual stream, the norm outputs, the
projections, the TP all-reduces and the logits are bf16. As in the remote
code, the RMSNorm statistics and the router logits use fp32. The router
correction bias is fp32. The sinks are stored in fp32; this holds the bf16
checkpoint values exactly. The NF attention ops compute the softmax in fp32.
The value scale multiplies the attention output, which equals a
multiplication of V because the attention is linear in V.

## NF ops

On a Neuron device each NF op selects its NKI kernel when the kernel
predicate holds, and its PyTorch fallback otherwise. CPU mode runs the
fallbacks.

| Step | Prefill | Decode |
|------|---------|--------|
| QKV projection | `NF.qkv_proj` | Inside `NF.attention_decode` |
| RoPE | torch (elementwise, slot tables) | Inside `NF.attention_decode` (slot tables) |
| Attention | `NF.flash_attention` with the window and the sinks | `NF.attention_decode` with `pos_ids`, `swa_start_pos_ids` and the sinks |
| Output projection | `NF.o_proj` | `NF.o_proj` |
| Dense MLP (layer 0) | `NF.mlp` | `NF.mlp` |
| MoE experts | `NF.build_blockwise_mapping`, then `NF.moe_cte` (`shard_on_block`) | `NF.moe_tkg` (all experts); `NF.moe_cte` when `NF.moe_tkg` is not eligible |
| Router | torch, fp32 | torch, fp32 |

The router stays in torch because `NF.router` has no selection-only bias.

The decode op cannot update a cache with a head dimension above 128, so the
model writes the new K and V to the cache after the call, through
`paged_slot_indices` (a padding slot of -1 goes to the null block). The decode
op tiles a head dimension above 128 only when the batch times the query length
is 128 or less, so the model splits a larger decode batch into row groups. The
decode table is padded with -1 to a context of a multiple of 256 tokens; the
mask removes the padded positions.

## Parallelism

- TP on one node. Each rank holds `64 / TP` query heads. A rank holds a copy
  of the KV head that its query heads use when the KV head count is below the
  TP degree. The full and the sliding layers must give the same KV head count
  on each rank, so the factory accepts TP 8, 16, 32 and 64.
- The experts shard over the TP group (expert parallelism over the same
  ranks): each rank computes its `256 / TP` experts for all tokens, scales
  them by its routing weights, and an all-reduce adds the partial outputs.
  Every rank computes the full router.
- The embedding and the LM head are sharded over the vocabulary.
- The tested setup is TP 64 at LNC 2 on one trn2.48xlarge: 1 Q head, 1 KV
  head and 4 experts per rank, about 9.9 GB of bf16 weights per rank.

## Feature status

| Feature | Status |
|---------|--------|
| TP 64, LNC 2, one trn2.48xlarge, 2,048-token model length, batch 1 and 4 | Device results pending (`test/integration/test_model.py`) |
| Sliding window crossed by a 300 to 400-token prompt | Device results pending (`test/integration/test_model.py`) |
| Prompts above 400 tokens, model lengths above 2,048 (up to the 1,048,576 of the config) | Untested |
| TP 8, 16 and 32; LNC 1; more than one node | Untested on a device |
| TP 4 (tiny checkpoint, CPU) | Covered by `test_tiny_tp4_matches_tp1` and `test_tp4_engine_logits_match_reference` |
| Fused `qkv_proj` chunks, FP8 grids and MXFP4 experts | Covered by `test/unit/test_loading.py` |
| FP8 experts (`store_dtype` `fp8`) | CPU only (`test_rank_shards_reconstruct_checkpoint`); untested on a device |
| A Hub id as the `model` argument, read at `--revision` | Covered by `test_load_weights_resolves_a_hub_id_at_the_engine_revision` (CPU) |
| Head slot layout and the slot RoPE | Covered by `test_slot_rope_equals_partial_rope` and `test_rank_shards_reconstruct_checkpoint` |
| Segmented prefill (`kv_segment_size_buckets`) | CPU only (`test_attention_segmented_prefill_matches_hf`); untested on a device |
| Prefix caching, chunked prefill without segments | Untested; the factory rejects a chunked prefill without segments |
| Image, video and audio input | Not supported (text decoder only) |
| FP8 KV cache, FP8 compute | Not supported; the factory rejects an FP8 KV cache |
| Speculative decoding, the multi-token prediction modules | Not supported |
| LoRA, decode context parallelism | Not supported (the factory rejects decode context parallelism) |
| Group-limited routing (`n_group > 1`), a shared expert, attention bias, tied embeddings, a RoPE type other than default, the split q/k/v layout | Rejected by the factory |
| Sampled (non-greedy) on-device sampling | Untested |
