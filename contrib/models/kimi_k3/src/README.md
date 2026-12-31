# Kimi-K3 / Kimi-K3.1 modeling code

One config-driven implementation of the text model of `moonshotai/Kimi-K3`
(`KimiK3ForConditionalGeneration`) and `moonshotai/Kimi-K3.1-Pro`
(`KimiK31ForConditionalGeneration`). Kimi-K3.1 is Kimi-K3 plus a DSA indexer on
every MLA layer; the factory enables the indexer when `text_config.dsa_config`
is present. The vision tower is not implemented (text only).

| File | Purpose |
| --- | --- |
| `__init__.py` | Exports the factory, the config and `ARCHITECTURES`. |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point (both architectures). |
| `config.py` | `KimiK3Config.from_configs`: reads `text_config` (1-based HF layer lists -> 0-based). |
| `factory.py` | `KimiK3ForConditionalGeneration`: validates the config and the vLLM settings, builds the model. |
| `model.py` | Decoder layer (AttnRes), backbone, `KimiK3ForCausalLM` (`forward`, `get_kv_spec`, `bind_kv_cache`, `get_weight_mappings`, `load_weights`). |
| `kda.py` | Kimi Delta Attention: chunked / recurrent gated delta rule, short conv, per-block state snapshots. |
| `mla.py` | NoPE MLA with output gate, paged latent cache, DSA indexer (`KimiIndexer`) and top-k mask. |
| `moe.py` | Router (`noaux_tc`, sigmoid), latent experts (SiTU), latent norm, shared experts; EP or TP placement. |
| `layers.py` | RMSNorm, SiTU, sharded `Weight`, dense SiTU MLP, AttnRes mix, TP helpers. |
| `cache.py` | Paged-cache helpers (row writes, context gather, KDA snapshot hi/lo split, null-block redirects). |
| `weight_loaders.py` | MXFP4 (compressed-tensors `mxfp4-pack-quantized`) packed EP/TP expert loaders, in-graph E2M1 decode (`e2m1_planes`), host reference dequant. |

## Architecture (release config)

| Parameter | Value |
| --- | --- |
| hidden_size | 7168 |
| num_hidden_layers | 93: 69 KDA, 24 MLA (1-based 4, 8, ..., 92, 93) |
| MLA | 96 heads, q_lora 1536, kv_lora 512, nope 128 + "rope" 64 (no RoPE: `mla_use_nope`), v 128, sigmoid output gate |
| KDA | 96 heads x 128, short conv 4, `gate_lower_bound` -5, full-rank output gate, gated RMSNorm |
| DSA (K3.1) | on the 24 MLA layers: 32 heads x 128, top-k 2048, no RoPE, LayerNorm k-norm, `index_topk_freq` 1 |
| MLP | layer 0 dense SiTU (33792); layers 1..92 latent MoE: 896 experts top-16 (sigmoid + bias, renormalized), latent 3584, expert intermediate 3072, 2 shared experts (6144), latent RMSNorm |
| Activation | SiTU: `4 tanh(g/4) sigmoid(g) * 25 tanh(u/25)` |
| Residual | AttnRes, block size 12 (softmax over block residuals with a per-layer query) |
| Normalization | RMSNorm (eps 1e-5; MLA q_a / kv_a norms eps 1e-6 as in HF) |
| vocab_size / tie | 163840 / untied |
| Quantization | routed experts MXFP4 (compressed-tensors, group 32, E8M0 scales); everything else BF16 |

## Key differences from the HF reference

- KDA prefill uses the chunked (WY) form of fla's `naive_chunk_kda` with chunk 16 and a
  static chunk loop; decode uses one recurrence step. HF calls fla's Triton kernels.
- The MLA cache holds `[kv_a_layernorm(c_kv) | k_rot]` per token and attention
  re-projects it with `kv_b_proj` (not the absorbed form). Softmax in FP32.
- On Neuron the routed experts run through nkilib's LNC2 blockwise MX MoE kernel with
  SiTU (`kernels.py`), which quantizes the expert inputs to MXFP8. On CPU (and when the
  kernel cannot run) they use the dense reference form (every local expert on every
  token, weighted by a sparse affinity matrix; exact, `O(E_local * T)`), with the MXFP4
  experts dequantized to BF16 in the graph (`e2m1_planes`, even/odd planes against
  split activations).
- MXFP4 experts stay packed in HBM. Serve with
  `--hf-overrides '{"quantization_config": {}}'`; the model reads
  `text_config.quantization_config` itself.

## KV / state cache

All caches are key-only `LayerSpec`s (one vector per token, `KeyOnlyAttentionSpec`),
in the KV-cache dtype (BF16), sharing the scheduler's block table.

| Layer type | Cache name | head size per rank | Content |
| --- | --- | --- | --- |
| MLA | `layers.{i}.self_attn` | kv_lora + rope (576) | one latent row per token |
| DSA (K3.1) | `layers.{i}.self_attn.indexer` | index_head_dim (128) | one indexer key per token |
| KDA | `layers.{i}.self_attn` | `ceil(2 * S / block_size)` (even) | one state snapshot per block |

`S` = fp32 values of a KDA snapshot per rank: `H_l * 128 * 128` (recurrent state) +
`3 * H_l * 128 * 3` (q/k/v conv windows), `H_l = ceil(96 / TP)`.

**KDA state design.** The runner has no recurrent-state spec, so each KDA layer stores
one snapshot per paged block: each fp32 value as a BF16 pair `hi = bf16(x)`,
`lo = bf16(x - hi)` (about 16 mantissa bits; arithmetic only, no bitcast in the graph) of the state
after the last token written to that block. A step that starts at absolute position
`p0` reads the snapshot of the block of `p0 - 1` (zero at `p0 = 0`); it writes the
snapshot of every block it completes and of the block of its last real token.

- Chunked prefill: the next chunk reads the snapshot of its predecessor token.
- Decode: read the block of `p - 1`, overwrite the block of `p` (in place within a block).
- Prefix caching: vLLM caches only full blocks; a full block's snapshot is the state after
  its last token, and a block hash chains its whole prefix, so an `n`-block hit restores
  the state after `n * block_size` tokens exactly.
- Prefill aligns blocks to chunks: tokens are shifted into a virtual sequence that starts
  at a multiple of the chunk size (needs `block_size % 16 == 0`); shifted-in slots and
  padding are identity steps (`g = 0`, `beta = 0`).
- Precision: over 64 prefill + 4000 decode tokens (real layer-1 KDA weights, 4 heads,
  fp32 compute) the hi/lo cache stays within 6.3e-5 of the HF fp32 output (relative to
  its largest value), with no drift (1.5e-5 at the last checkpoint); an fp32 cache gives
  1.7e-6.
- Cost: one snapshot (two BF16 elements per fp32 value) per block per KDA layer, independent of `block_size` (a larger
  block amortizes it). At TP 32: 210 KB per KDA layer per block, 14.5 MB for the 69 KDA
  layers, against 3.5 MB of MLA rows for a 128-token block (24 layers).

## Padded head count and vLLM

vLLM requires the attention head count to divide by the TP size. With the
checkpoint config, vLLM 0.32.0 stops at TP 128 with
`Total number of attention heads (96) must be divisible by tensor parallel size (128).`
(`ModelConfig.verify_with_parallel_config`). For this architecture vLLM reads
the head count from `hf_text_config` (`ModelArchConfigConvertorBase.get_total_num_attention_heads`),
so the serve command passes the padded count, and the real count in a key of
its own, under `text_config`:

```bash
--hf-overrides '{"quantization_config": {}, "text_config": {"num_attention_heads": 128, "unpadded_num_attention_heads": 96}}'
```

vLLM applies a dict-valued override to the nested config
(`ModelConfig._apply_dict_overrides`). A top-level `num_attention_heads` would
not reach `text_config`, and vLLM would still read 96.

`KimiK3Config.from_configs` reads `unpadded_num_attention_heads` as the real MLA
head count. The factory checks that `num_attention_heads` is then
`ceil(96 / TP) * TP`, the count `heads_per_rank` pads to. The model builds its
heads, its weight shards and its KV cache spec from the real count. The KDA head
count (`linear_attn_config.num_heads`) is not read by vLLM and needs no override.

Elsewhere in vLLM 0.32.0, the padded count reaches only these places:

- `get_head_size`: not affected. The text `model_type` is `kimi_linear` with a
  `kv_lora_rank`, so vLLM treats the model as MLA, and the head size is
  `kv_lora_rank + qk_rope_head_dim` (576). Under MLA, `get_num_kv_heads` is 1.
- The attention backends of other platforms (`get_num_attention_heads`), and
  `sparse_mla_attention.py`. vLLM's own models use these; this model does not.
- `weight_utils.py`: passes the head count into a compressed-tensors quant
  config. The serve command clears `quantization_config`, so this does not
  apply.
- The optional FLOP counters in `vllm/v1/metrics/perf.py`
  (`--enable-mfu-metrics`), which then also count the 32 zero heads.

In vllm-neuron, only the decode-context-parallel check in `platform.py` reads
the head count, and only when `decode_context_parallel_size > 1`.

## Feature status

| Feature | Status | Notes |
| --- | --- | --- |
| Kimi-K3 (dense MLA) and Kimi-K3.1 (MLA + DSA) from one factory | Implemented | CPU-tested on tiny random configs |
| TP (heads / intermediate dims) | Implemented | Heads that do not divide by TP are padded with zero heads (96 heads at TP 128: one head per rank, ranks 96-127 hold a zero head); CPU-tested at TP 2 and, with padding, at TP 3 |
| EP for routed experts | Implemented | `--enable-expert-parallel`; CPU-tested at EP 2 |
| SP (sequence parallel prefill) | Not implemented | hidden states are replicated, all-reduce after row-parallel projections |
| Chunked prefill | Implemented | KDA snapshots, MLA / indexer context from the cache |
| Prefix caching | Implemented | KDA snapshots per full block |
| MXFP4 experts | Packed in HBM | nkilib MX MoE kernel on Neuron (LNC2), in-graph dequant to BF16 on CPU |
| NKI kernels (KDA, MLA, indexer) | Not implemented | torch ops |
| Model Runner V2 | Supported | `VLLM_USE_V2_MODEL_RUNNER=1`; chunked prefill needs `kv_segment_size_buckets` |
| On-device sampling | Implemented (plugin `Sampler`) | |
| Speculative decoding / MTP | Not supported | rejected by the factory |
| FP8 KV cache | Not supported | rejected (snapshots store a BF16 hi/lo pair per fp32 value) |
| Vision tower | Not implemented | text only |
| Data parallel | Not tested | |
