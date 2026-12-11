# Hy4-preview on vLLM Neuron

This directory holds the native-route implementation of `HYV4ForCausalLM`, for
the converted `tencent/Hy4-preview-FP8` checkpoint (see the folder's
`README.md`). The model is text only.

## Architecture

| Field | Value |
|-------|-------|
| Layers | 78: layer 0 dense FFN (18432), 77 MoE |
| MoE | 256 routed experts of 2048, top-8, sigmoid + correction-bias routing, x2.827, SwiGLU clamp 10, 1 shared expert |
| Attention | gated MLA, 64 heads, q_lora 2048, kv_lora 512, qk 192+64, v 256, learned sink per head |
| Sparse attention | DSA, top-2048 keys; 20 "full" layers run the indexer, 58 "shared" ones reuse it |
| Residual | iHC, 4 streams |
| RoPE | interleaved pairs (as vLLM's and SGLang's ports; not transformers' `rotate_half`) |
| Vocabulary / hidden | 120832 / 6144 |

`model.py`'s module docstring lists the four details that give wrong answers
without failing (the four-stream residual, latent-space MLA, the sink logits,
the rope pairing).

## Layout

- **Pure TP over 64 ranks**, one attention head per rank. Every rank holds all
  256 experts and 32 of each one's 2048 intermediate columns. The MoE runs in
  torch, dense over the local experts with zero affinity on the unselected
  ones: exact, and independent of whether the MoE kernels accept fp8 weights.
- **MLA in latent space.** One key-only cache entry per token holds the normed
  512-wide latent, the 64-wide rope key and the 128-wide indexer key (704
  values); `kv_b_proj` is absorbed into the query and the output. The cache is
  replicated on every rank.
- **DSA.** The top-2048 selection is a per-row threshold found by bisection (no
  sort, no scatter), exact up to ties. In prefill the scoring and selection are
  split by query across the ranks and the mask is all-gathered. The attention
  is dense attention masked to the selection; prefill runs it in 2048-key
  blocks with an online softmax.
- **Chunked prefill** is the plugin's segmented prefill: one chunk of one
  request per step. `max_num_batched_tokens` must be one of
  512/1024/2048/4096/8192.

## Limits

- The converted checkpoint is required: `from_configs` rejects a config without
  `neuron_quantization`, and the BF16 checkpoint does not fit one trn2.48xlarge.
- `compiler_args_for` drops the runner's `--modular-flow-mac-threshold=10`: on
  graphs built mostly from torch ops it makes neuronx-cc fail codegen.
- In decode, the gathered context is masked with a separately computed predicate
  (`_zero_beyond`). Masking it with the same `in_prefix` tensor that is used
  elsewhere in the graph miscompiles on neuronx-cc.
- No MTP, no prefix caching, no mixed prefill/decode batches.
