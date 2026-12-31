# MiMo-V2.5 on vLLM Neuron

Native-route implementation of `MiMoV2ForCausalLM` (`model_type="mimo_v2"`), text
decoder only. The vision and audio towers and the 3-layer MTP head in the
checkpoints are not built.

## Architecture

| | V2.5 / V2.6-Flash-RL | V2.5-Pro / V2.6-Pro-RL |
|---|---|---|
| Layers | 48 (9 full + 39 SWA) | 70 (10 full + 60 SWA) |
| Hidden size | 4096 | 6144 |
| MoE | layers 1-47: 256 experts, top-8, I=2048 | layers 1-69: 384 experts, top-8, I=2048 |
| Dense layer 0 | SwiGLU, 16384 | SwiGLU, 16384 |
| Q heads / KV heads (full, SWA) | 64 / 4, 8 | 128 / 8, 8 |
| Head dim | Q/K 192, V 128 | Q/K 192, V 128 |
| `attention_value_scale` | 0.707 | 0.612 |
| Parameters | ~310B | ~1.02T |

Shared by all four: sigmoid `noaux_tc` router with a selection-only correction
bias, SWA window 128 with a learned attention sink per Q head, partial RoPE (64 of
192 dims; base 1e7 full / 1e4 SWA), vocabulary 152576. The config is read from
`config.json`, so one implementation serves all four checkpoints.

## Weights

- Attention, layer 0 and the embedding / LM head: 128x128 blockwise FP8 on disk,
  dequantized to BF16 at load (`weight_loaders_bf16.py`).
- Routed experts: FP8 blockwise (V2.5, V2.5-Pro) or MXFP4 (V2.6). The expert
  dtype on device is chosen by `MIMO_V2_5_EXPERT_DTYPE=auto|bf16|fp8`. `auto`
  picks fp8 when one rank's experts would exceed 12 GiB in BF16: BF16 for
  V2.5 / V2.6-Flash-RL, per-output-channel fp8 for the Pro-sized checkpoints
  (scale = rowmax / 240, Trn2's e4m3 range). Requantization happens at load,
  per rank, with no offline conversion.
- The Pro router's correction bias is loaded mean-centred (it sits at 70-90 with a
  ~1e-4 spread, which bf16 cannot resolve). The ranking is unchanged.

## Parallelism and kernels

- TP + SP + EP. The reference layout is TP=64 / EP=64 on one trn2.48xlarge at
  LNC=2. The EP rank comes from the stamped `rank_in_group_tensor`, so the
  graphs are SPMD.
- Prefill: flash or segmented attention, `NF.moe_cte` for BF16 experts, the dense
  torch path (`moe_fp8.py`) for fp8 experts.
- Decode: eager paged attention (the fused kernel caps head dim at 128) with an
  in-place NKI KV scatter (`kernels/kv_cache_write.py`). MoE decode loops over
  only the routed local experts (`kernels/moe_tkg_hits*.py`): up to
  `min(8, 4 * E_local / 3)` tokens for BF16 experts and up to 128 for fp8 experts.
  Above that it uses `NF.moe_tkg`. `moe_tkg` switches to selective mode when
  `tokens * top_k` is below the local expert count (for example at EP=4).

## Limits

- Text only; no MTP / speculative decoding.
- Prefix caching is not supported.
- `--disable-hybrid-kv-cache-manager` is required for full decode speed. A KV
  buffer shared by several layers makes every KV write copy the whole pool, and
  `bind_kv_cache` warns when that happens.
- Validated at LNC=2 only.
