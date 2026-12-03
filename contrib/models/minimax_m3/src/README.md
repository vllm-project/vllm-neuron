# MiniMax-M3 text model: architecture and feature status

This package implements the text model of `MiniMaxAI/MiniMax-M3` (revision
`8f11016727d9e05be3ca12d45ce8ad88ccb2bafe`), registered for the checkpoint
architecture `MiniMaxM3SparseForConditionalGeneration`. The vision tower and
the projector of the checkpoint are not implemented, so the model takes text
prompts only.

## Architecture

| Item | MiniMax-M3 |
|---|---|
| Layers | 60: layers 0 to 2 have a dense MLP, layers 3 to 59 a MoE block |
| Hidden size | 6,144 |
| Attention | 64 Q heads, 4 KV heads, head_dim 128, no bias, no output gate |
| QK norm | Per-head Gemma-style RMSNorm on Q and K before RoPE, scale `1 + weight` |
| RoPE | Default RoPE, theta 5,000,000, on the first 64 of the 128 channels of each head (`rotary_dim` 64) |
| Sparse attention | Layers 3 to 59 have an indexer that keeps the top 16 key blocks of 128 tokens for each query. For a context of 2,048 tokens or less that is every block, so the attention equals dense causal attention. The model implements the dense attention and does not load the indexer tensors. |
| Dense MLP | Intermediate size 12,288, clamped SwiGLU: `(clamp(up, -7, 7) + 1) * g * sigmoid(1.702 g)` with `g = min(gate, 7)` |
| MoE | 128 routed experts (intermediate 3,072), top 4, sigmoid router with an FP32 score correction bias for the selection, weights renormalized and scaled by 2.0; one shared expert (intermediate 3,072); the same clamped SwiGLU |
| Normalization | Gemma-style RMSNorm (`1 + weight`), eps 1e-6 |
| Vocabulary | 200,064, separate LM head |
| Weights | BF16, except the router weights and the correction biases (FP32) |

## Parallel layout (TP 64 at LNC 2)

| Part | Layout |
|---|---|
| Embedding | Vocabulary-sharded, 3,126 ids per rank |
| Attention | 1 real Q head per rank plus 1 zero head (zero Q columns and zero o_proj rows), so every attention op sees 2 Q heads. 1 KV head per rank; each KV head is on 16 ranks |
| Prefill | Sequence parallel: the token dimension is split over the ranks between the layers; each layer all-gathers its input and reduce-scatters its output in FP32 |
| Decode | All ranks hold all tokens; each layer all-reduces its output in FP32 |
| Dense MLP and shared expert | Intermediate dimension split over the ranks (192 and 48 channels per rank) |
| Routed experts | Expert parallel inside the TP group: rank r holds experts 2r and 2r + 1 of each MoE layer and computes them for all tokens. The router is replicated |
| LM head | Column-parallel over the vocabulary |

Each rank holds about 14 GB of weights at TP 64 (12.99 GiB), of the 24 GiB
of HBM that each rank has at LNC 2. The factory accepts the TP sizes that
shard the heads, the experts and the vocabulary (1, 2, 4, 8, 16, 32 and 64);
only TP 64 at LNC 2 is part of the device test.

## Kernels and numerics

| Phase | Part | Op |
|---|---|---|
| Prefill | QKV, QK norm, RoPE | `NF.qkv_proj` |
| Prefill | Attention | `NF.flash_attention` (or `NF.segmented_attention` with segmented prefill) |
| Prefill | Output projection | `NF.o_proj` |
| Prefill | Routed experts | `NF.moe_cte` (blockwise, shard on block) with the gate and up clamps |
| Decode | Attention block | `NF.attention_decode` (QKV, QK norm, RoPE, paged attention, output projection) |
| Decode | Routed experts | `NF.moe_tkg` (all experts of the rank) with the gate and up clamps; a torch path for more than 128 decode tokens |
| Both | Dense MLP and shared expert | The clamped SwiGLU MLP kernel of `kernels/clamped_swiglu_mlp.py` |
| Both | Router | Torch (three BF16 x BF16 matmuls, FP32 sum, sigmoid, top 4 by argmax) |

- The router weight is FP32 in the checkpoint. The loader splits it into
  three BF16 parts whose FP32 sum is the FP32 weight exactly, and the logits
  are the FP32 sum of the three BF16 x BF16 products, so they follow the FP32
  weight. The correction bias stays FP32.
- The expert kernels compute `act(gate + b_gate) * (up + b_up)`. The model
  sets `b_gate = 0`, `b_up = 1` and the up clamp to `[-6, 8]`, which gives
  `(clamp(up, -7, 7) + 1)`.
- `vllm_neuron.functional.mlp` sends a prefill-size call to the nkilib CTE MLP
  kernel, which refuses a gate or up clamp ("Gate projection clamp is only
  supported in TKG mode."), and its torch fallback has no clamp. The folder
  therefore carries its own NKI kernel for the clamped SwiGLU MLP
  (`kernels/clamped_swiglu_mlp.py`) and its dispatch with a torch fallback of
  the same math (`clamped_swiglu_mlp.py`). The kernel computes the clamps and
  the activation in FP32 on the PSUM values and gives the FP32 PSUM value of
  the down projection, which the model keeps in FP32 until the TP sum.
- The TP collectives that add the partial outputs of the ranks (the
  attention output projection, the dense MLP, the shared expert and the
  routed experts) add them in FP32 and round the sum one time to BF16
  (`tp_sum_fp32` in `layers.py`). Each rank adds its BF16 routed expert
  output to its FP32 shared expert partial in FP32. A BF16 collective rounds
  after each of the 64 partial sums: for these projection shapes at TP 64, a
  CPU emulation gives 5.9 times the L2 error of one BF16 matmul, against
  1.0 times (FP32 partials) and 1.4 times (BF16 partials) for the FP32 sum.
- The partial RoPE runs in a permuted channel layout: the loader permutes the
  Q and K channels of each head (and the QK norm gammas) so that the
  rotate-half RoPE of the attention ops over all 128 channels rotates the
  checkpoint's 64 rotary channels, with `cos = 1` and `sin = 0` on the other
  64. The K cache holds the permuted K.
- The model writes the KV cache of the prefill itself, through
  `paged_slot_indices` of `vllm_neuron.model.kv_cache`, so a padding slot
  (-1) goes to the null block, as zeros.

## Feature status

| Feature | Status |
|---|---|
| Text generation, BF16, TP 64 at LNC 2 on one trn2.48xlarge | Device test `test/integration/test_model.py` (results pending) |
| Batch 1 and batch 4 | Device test (results pending) |
| Context up to 2,048 tokens | Two short prompts in the device test; longer prompts untested |
| Context above 2,048 tokens | Not supported: the factory and the attention refuse it |
| Image and video input | Not supported (no vision tower) |
| Multi-token prediction modules | Not used (the checkpoint has no MTP tensors) |
| Speculative decoding | Not supported; the factory refuses it |
| Segmented and chunked prefill | The segmented path is in the code and untested; without it the factory refuses a token budget below the model length |
| Prefix caching | Untested |
| FP8 KV cache, quantized checkpoints | Not supported; the factory refuses them |
| Pipeline and decode context parallelism | Not supported; the factory refuses them |
| Other TP sizes, LNC 1 | Untested on a device; TP 2 and TP 8 run in the CPU unit tests on a tiny checkpoint |
| LoRA, sampled on-device sampling | Untested |

## Files

| File | Contents |
|---|---|
| `__init__.py` | Package exports |
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `config.py` | `MiniMaxM3Config.from_configs`: the text fields of the raw, vLLM and transformers configs |
| `factory.py` | The registered class: config and engine checks, `from_configs` for the runner's text and encoder configs |
| `model.py` | Backbone, LM head, sampler, checkpoint mappings, `get_kv_spec`, `bind_kv_cache`, `load_weights` |
| `layers.py` | RMSNorm, the permuted partial RoPE, the attention and its weight loaders |
| `moe.py` | Router, routed experts, shared expert, dense MLP, feed-forward collectives |
| `clamped_swiglu_mlp.py` | Dispatch of the clamped SwiGLU MLP kernel, and its torch fallback |
| `kernels/clamped_swiglu_mlp.py` | NKI kernel of the clamped SwiGLU MLP of one rank |
