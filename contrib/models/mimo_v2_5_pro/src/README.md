# MiMo-V2 text decoder on Neuron: architecture and feature status

`MiMoV2ForCausalLM` (`model_type: mimo_v2`), validated with the text decoder
of `XiaomiMiMo/MiMo-V2.5` at revision `e810e497e21470fcaa726f403ecbf2c369cddb13`.

## Architecture

| Item | XiaomiMiMo/MiMo-V2.5 |
|---|---|
| Layers | 48: 9 full-attention layers (0, 5, 11, ..., 47) and 39 sliding-window layers |
| Hidden size, vocabulary | 4096, 152,576 (untied LM head) |
| Full attention | 64 Q heads, 4 KV heads, RoPE theta 1e7, no sink |
| Sliding-window attention | 128-token window, 64 Q heads, 8 KV heads, RoPE theta 1e4, a learned sink logit per head |
| Head dims | Q/K 192 with RoPE on the first 64 dims (`partial_rotary_factor` 0.334), V 128; `attention_value_scale` 0.707 on V |
| MLP | Layer 0: dense SiLU MLP, intermediate 16384. Layers 1-47: 256 routed experts, intermediate 2048, top 8 |
| Router | `sigmoid` scores with a selection-only correction bias (`noaux_tc`), one group, normalized top-8 weights, scale 1.0 |
| Norm | RMSNorm, eps 1e-5 |
| Checkpoint | FP8 e4m3 with [128, 128] block scales (`weight_scale_inv`); BF16 o_proj, norms, embedding, LM head and sinks; F32 router weight and bias. The fused qkv weights are saved in 4 row chunks [Q_c, K_c, V_c] (`metadata.tp_size` of the weight index), each with its own scale grid |

## Files

| File | Content |
|---|---|
| `plugin.py` | `register()`: the lazy `ModelRegistry` entry of `MiMoV2ForCausalLM` |
| `factory.py` | Config and scheduler checks, TP layout check, model selection |
| `config.py` | `MiMoV2Config.from_configs` (the HF config fields of the text decoder) |
| `model.py` | The decoder stack, the vocabulary-sharded embedding and LM head, on-device sampling, `get_kv_spec`, `bind_kv_cache`, `load_weights` |
| `layers.py` | Attention, dense MLP, MoE block and decoder layer |
| `ops.py` | Torch operations: RMSNorm, the padded RoPE tables, the paged KV write and gather, the sink attention, the dense expert fallback |
| `weights.py` | The FP8 block dequantization and the rank-shard loaders in the kernel layouts |
| `mappings.py` | The checkpoint keys of each module and their loaders |
| `router.py`, `kernels/noaux_tc_router.py` | The `noaux_tc` router: an NKI kernel and its torch implementation. `vllm_neuron.functional.router` adds its bias to the logits, so it cannot give this selection |

## Parallel layout (TP 64 on one trn2.48xlarge, LNC 2)

- Attention: each rank owns 1 query head. A KV head is replicated on 16 ranks
  in the full-attention layers and on 8 ranks in the sliding-window layers, so
  each rank holds 1 KV head in every layer. Each block ends with an fp32
  all-reduce of the head outputs.
- Dense MLP (layer 0): the intermediate dimension is sharded (256 per rank).
- MoE: each rank owns 4 complete experts of the 256. Every rank computes the
  router for all tokens and runs its local experts; the all-reduce adds the
  expert outputs.
- Embedding and LM head: sharded over the vocabulary (2,384 rows per rank).
- No sequence, data or pipeline parallelism.
- About 10 GB of BF16 weights per rank (9.5 GB of experts); the validation
  run had 9.39 GiB of HBM in use per rank after the weight load.

## Numerics

- The loaders dequantize each FP8 rank shard in fp32 and cast it once to BF16.
- The residual stream, the norms, the projections of the torch paths and the
  all-reduces use fp32. The router weight and the LM head are fp32, so the
  logits are fp32.
- Each Q, K and V head is padded to 256 columns in the fused qkv weight and in
  the KV cache. The Q/K columns are permuted so that a rotate-half RoPE over
  256 columns gives the partial RoPE of the checkpoint (`qk_pad_columns`), and
  `attention_value_scale` is folded into the V columns at load time.
- The KV cache is BF16.

## Kernel paths

Each path falls back to torch when its gate refuses the shape, and in CPU mode.

| Component | Prefill | Decode |
|---|---|---|
| Attention | `NF.flash_attention` (sink and sliding window) | `NF.attention_decode` with `update_cache=False`; the layer writes the new K/V through `paged_slot_indices` |
| Dense MLP | `NF.mlp` | `NF.mlp` |
| Router | `router_noaux_tc` (NKI) | `router_noaux_tc` (NKI) |
| Experts | `NF.moe_cte` (`shard_on_block`) | `NF.moe_tkg` (`is_all_expert`) |

## Feature status

| Feature | Status |
|---|---|
| Text generation, BF16 | Covered by `test_model_accuracy[1-2048]` and `[4-2048]` and the `vllm serve` smoke on vLLM Neuron 0.32.0.1.3.0 |
| Context | Logits validated for prompts up to 1,991 tokens with 16 generated tokens at a 2,048-token model length; the long-prompt serve smoke reaches 1,979 positions with no reference comparison. Longer contexts are untested |
| Sliding window (128) and sink logits | Crossed by the 1,991-token prompt of the integration test; CPU unit tests against the remote code |
| Batch | 1 and 4 |
| TP | 64 at LNC 2 on device; TP 4 on CPU only |
| On-device greedy sampling | Covered by the integration test; host sampling on CPU only |
| Vision tower, audio encoder | Not implemented (not loaded) |
| Multi-token prediction, speculative decoding | Not supported (MTP layers not loaded; speculative decoding rejected) |
| Prefix caching, chunked or segmented prefill | Not supported (rejected) |
| FP8 KV cache, quantized serving, LoRA | Not implemented (the KV cache spec is BF16) |
| `inputs_embeds` | Not supported (rejected) |
| Other `MiMoV2ForCausalLM` checkpoints (MiMo-V2.5-Pro, MiMo-V2.6-Flash-RL, MiMo-V2.6-Pro-RL, ...) | Untested. The MiMo-V2.6 checkpoints store MXFP4 routed experts, which the loaders do not read |
