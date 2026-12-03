# Voxtral text decoder: implementation card

The BF16 text decoder of `mistralai/Voxtral-Mini-3B-2507`
(`VoxtralForConditionalGeneration`, revision
`3060fe34b35ba5d44202ce9ff3c097642914f8f3`) on the native `torch.compile`
route of vLLM Neuron 0.32.0.1.3.0. The model takes text and gives text. The
audio encoder and the multimodal projector of the checkpoint are not
implemented, and their tensors are not loaded.

## Architecture

| Part | Parameter | Value |
|---|---|---|
| Text decoder (Llama) | layers | 30 |
| | hidden size | 3072 |
| | attention heads / KV heads / head dim | 32 / 8 / 128 (Q width 4096) |
| | MLP intermediate size | 8192 (SiLU gated) |
| | vocabulary | 131072, untied `lm_head` |
| | normalization | RMSNorm, eps 1e-5 |
| | position | 1D RoPE, `rope_theta` 1e8, no scaling |
| | bias | none (attention and MLP) |
| Checkpoint | text tensors | `language_model.model.*`, `language_model.lm_head.weight` |
| | files | `model-00001-of-00002.safetensors`, `model-00002-of-00002.safetensors` (named by `model.safetensors.index.json`) |
| | config | HF `config.json` with `text_config` and `audio_config` |
| | tokenizer | `tekken.json` (`mistral_common`) |

## Files

| File | Content |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | The registered class: the config checks, the engine checks (prefill steps, KV cache dtype) and the model build |
| `config.py` | `VoxtralTextConfig` from `text_config`, and the TP layout check |
| `model.py` | The text decoder, the `lm_head`, the sampler, the KV cache wiring and the weight mappings |
| `checkpoints.py` | `IndexedSafetensorsCheckpoint`, see below |

`checkpoints.py` subclasses `SafetensorsCheckpoint` of
`vllm_neuron/utils/checkpoints.py`, which reads every `.safetensors` file of
a checkpoint. This checkpoint also ships `consolidated.safetensors`, a second
copy of the weights (about 9 GB) in the Mistral layout that the index does
not name. The subclass keeps only the files that `model.safetensors.index.json`
names, so the loader neither downloads nor reads that copy.

## Parallelism

- TP shards the Q heads, the KV heads (or copies a KV head to
  `tp / num_kv_heads` ranks when TP is larger than 8), the MLP intermediate
  size, the embedding rows and the `lm_head` columns. The tested TP 8 gives 4
  Q heads and 1 KV head per rank.
- Prefill shards the residual stream on the token dimension (sequence
  parallelism): an all-gather before the QKV and MLP kernels and a
  reduce-scatter after the output and down projections. A prefill bucket must
  be larger than the TP degree and divide by it.
- Decode is TP only, with an all-reduce after the attention block and after
  the MLP.

## Kernels

| Path | Phase | Kernel |
|---|---|---|
| Input RMSNorm, QKV projection and RoPE | prefill | `NF.qkv_proj` (fused norm and RoPE) |
| Attention | prefill | `NF.flash_attention` (causal) over the tokens of the step. `NF.segmented_attention` when the runner gives `kv_segment_size` (segmented prefill) |
| KV cache write | prefill | `index_put_` through `paged_slot_indices` (a padding slot goes to the null block) |
| Output projection | prefill | `NF.o_proj` |
| Attention block (input RMSNorm, QKV, RoPE, attention, cache update, output projection) | decode | `NF.attention_decode` with `update_cache=True` |
| MLP (with the post-attention RMSNorm on decode) | prefill, decode | `NF.mlp` |

The embedding, the post-attention RMSNorm on prefill, the final RMSNorm, the
`lm_head` and the sampling stay in torch. When the caller sets no
optimization level, the model asks for `-O3` on the decode graph
(`compiler_args_for`); prefill keeps the base level.

## Feature status

| Feature | Status |
|---|---|
| Text generation, BF16, TP 8 at LNC 1 | Covered by `test/integration/test_model.py` (batch 1 and 4, 2048-token model length) |
| Contexts above the 28 tokens of the logit test | No logit check; the long-prompt serve smoke checks only token counts. Model lengths above 2048 tokens are untested |
| `vllm serve` through the `vllm.general_plugins` entry point | Serve smoke (see the README validation report) |
| Loading, prefill, decode and greedy sampling on CPU | Covered by `test/unit/test_tiny_e2e.py` (tiny checkpoint, TP 2, NKI simulator and torch fallbacks) |
| Weight mappings and TP 8 shards | Covered by `test/unit/test_loading.py` |
| Audio input | Not implemented |
| Segmented (chunked) prefill | Implemented, untested on a device |
| Prompt embeddings | Implemented, untested |
| Other TP degrees (1, 2, 4, 16, 32), LNC 2 | Accepted, untested |
| Tied embeddings, sliding window, RoPE scaling, bias, quantization, FP8 KV cache | Rejected |
