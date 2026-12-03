# dots.ocr: architecture and feature status

This package implements `dots-studio/dots.ocr` (`DotsOCRForCausalLM`) for the
native `torch.compile` route of vLLM Neuron 0.32.0.1.3.0. The model has a
vision tower and a Qwen2 text stack. The checkpoint and its pinned revision
are in the folder's `README.md`.

## Files

| File | Content |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point: the lazy `ModelRegistry.register_model` call |
| `factory.py` | `DotsOCRForCausalLM`, the class that vLLM registers: vLLM's multimodal processor registration, the config checks, and `from_configs` |
| `config.py` | `DotsOCRConfig` (text stack) and `DotsVisionConfig` (vision tower), from the HF config |
| `model.py` | The Qwen2 text stack, the LM head, the KV cache contract (`get_kv_spec`, `bind_kv_cache`), `load_weights`, and `embed_multimodal` |
| `vision_encoder.py` | `DotsVisionModel`, the vision tower, and its encoder-cache write |
| `vision_utils.py` | CPU helpers of the vision tower (one image per attention block, the encoder runs of one step, attention bounds, 2D RoPE) and the fused vision QKV weight loader, adapted from `vllm_neuron/model/qwen3_vl/` at v0.32.0.1.3.0 so that the package does not import another model's package |

## Architecture

- Text stack: 28 Qwen2 decoder layers, hidden size 1536, GQA with 12 Q heads
  and 2 KV heads of 128, a bias on Q, K and V (fused like the weights), no
  bias on O, RoPE with theta 1e6, RMSNorm, a SiLU gated MLP with intermediate
  size 8960, and an untied LM head over 151,936 ids.
- Vision tower: a 14 x 14 patch embedding (a convolution with a stride equal
  to its kernel, run as one matmul) with RMSNorm, 42 ViT blocks (RMSNorm,
  bidirectional attention with 12 heads of 128 and 2D RoPE, a SwiGLU MLP with
  intermediate size 4224, no bias), a post-trunk RMSNorm, and a patch merger
  (LayerNorm, then 2 x 2 patches to one token, Linear + GELU + Linear) to the
  text hidden size.
- Image flow: `embed_multimodal` packs each image into its own attention block
  of the encoder graph, runs the vision tower, and writes each merged row into
  the on-device encoder cache. The prefill graph merges the cached rows into
  the token embeddings at the `<|imgpad|>` positions
  (`merge_multimodal_embeddings`). dots.ocr uses 1D text positions (no M-RoPE)
  and has no deepstack.
- KV cache writes in prefill go through `paged_slot_indices`, so a padding slot
  (-1) goes to the null block. The decode kernel writes the new K and V.

## Kernels on the main path

| Component | Prefill | Decode |
|---|---|---|
| Text QKV projection (with bias) | `NF.qkv_proj` | inside `NF.attention_decode` |
| Text attention | `NF.flash_attention` (one-step prefill); `NF.segmented_attention` when the runner gives a KV segment size (untested on a device) | `NF.attention_decode` |
| Text output projection | `NF.o_proj` | inside `NF.attention_decode` |
| Text MLP | `NF.mlp`, split into chunks of 4096 or less on the intermediate dimension | `NF.mlp` |
| Image embedding merge | `merge_multimodal_embeddings` | — |
| Vision QKV projection | `NF.qkv_proj`. At encoder TP 1 the fused width is 4608, so Q, K and V get one call each | — |
| Vision attention, output projection | `NF.flash_attention` with block-local bounds, `NF.o_proj` | — |
| Vision MLP | `NF.mlp`. At encoder TP 1 the intermediate dimension is 4224, so the MLP runs 2 calls of 2112 | — |

The vision patch embedding, the vision RMSNorms and the patch merger use torch
operations.

## Encoder cache layout

The plugin reads the encoder interfaces of a model (`SupportsSpatialMerge`,
`SupportsEncoderBudget`, `SupportsMaxPixels`, and the encoder-cache layout)
only for the models in its own registry (`vllm_neuron/model/registry.py`).
This folder's model is not in it, so the plugin sizes one encoder-cache block
as `encoder_attention_block_size` rows (2048 at the tested setting) and
derives the block count from the scheduler's encoder budget in tokens. An
image takes one whole block. `embed_multimodal` reads the block size from the
cache, so the same code works with any block size. The factory still declares
the three interfaces, with the values of this model.

## Feature status

| Feature | Status |
|---|---|
| Text stack (28 Qwen2 layers, GQA 12 Q / 2 KV) | Implemented; device test `test/integration/test_model.py` on vLLM Neuron 0.32.0.1.3.0 (TP 2, LNC 1, batch 1 and 4: passed on the aggregate σ-ratio, with `PER_PROMPT_CHECKS` at 3/3 in the log; the run predates the assertion of `PER_PROMPT_CHECKS`, and a device rerun is pending) |
| Vision tower (42 layers), one image per prompt | Implemented; device test: the OCR prompt of `test/integration/test_model.py`, one 448 x 448 page sent through `LLM.generate`. Image requests through the server are untested |
| Bias on Q, K and V | Implemented; CPU unit tests (`test_tiny_model_cpu.py`) and the device test |
| Untied LM head | Implemented; CPU unit tests and the device test |
| Tensor parallelism | TP 2 at LNC 1 is the only device setup (integration test and serve smoke). The CPU unit tests run TP 1 and TP 2 with a tiny checkpoint |
| Encoder tensor parallelism | Encoder TP 2 is the only device setup (integration test). The CPU unit tests run encoder TP 1 and 2 with a tiny checkpoint |
| LNC | LNC 1 on a device. LNC 2 is untested on a device. The tiny CPU end-to-end test (`test_tiny_e2e_cpu.py`) sets LNC 1 itself; before it did, it gave non-finite logits at its second generated token at LNC 2 |
| Sequence-parallel prefill | Implemented (TP > 1) |
| One-step prefill (`--max-num-batched-tokens` = `--max-model-len`) | Device test (prompts of up to 268 tokens) and serve smoke (text prompts of up to 248 tokens) |
| Segmented (chunked) prefill | Implemented; untested |
| Context length | 2048-token model length; the logit test validates up to 284 positions (268 + 16). The long-prompt serve smoke runs 760 positions (248 + 512) and checks only the token counts and the finish reason. Logit accuracy at longer contexts is untested |
| On-device greedy sampling | Device test and serve smoke (`"all_greedy": true`) |
| BF16 | The only dtype |
| Video input | Not implemented |
| Precomputed image embeddings | Not implemented |
| Disaggregated encoder roles | Rejected by the factory |
| Sliding window | Rejected by the factory (`use_sliding_window=True`) |
| RoPE scaling | Rejected by the factory |
| Quantization, FP8 KV cache | Not implemented |
| Prefix caching, speculative decoding | Untested |
| LoRA, pipeline parallelism | Not implemented |
