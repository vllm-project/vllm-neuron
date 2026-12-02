# LFM2-MoE

This directory holds the native (`neuron_native`) implementation of LFM2-MoE.
The reference checkpoint is `LiquidAI/LFM2-8B-A1B` (revision
`7ed1404fdf502a5446c1b67d4fe1533158d6f2ad`).

LFM2-MoE is a text-only hybrid decoder: most layers mix tokens with a gated
short convolution, a few with GQA attention, and most layers have a sparse
mixture-of-experts FFN. The implementation covers the BF16 checkpoint.

## Architecture

| Item | Value |
|---|---|
| Registry name | `Lfm2MoeForCausalLM` |
| Decoder layers | 24: 18 ShortConv layers and 6 attention layers (2, 6, 10, 14, 18, 21) |
| ShortConv mixer | `in_proj` to `B`, `C`, `x` (3 x 2048), `y = C * conv(B * x)` with a causal depthwise convolution of 3 taps and no bias, then `out_proj` |
| Attention | GQA, 32 Q heads, 8 KV heads, head dimension 64, no bias, per-head QK RMSNorm before RoPE |
| FFN | Layers 0 and 1: dense SwiGLU (intermediate 7168). Layers 2 to 23: 32 routed experts, top-4, expert intermediate 1792, SiLU gated |
| Router | Sigmoid scores. The top-4 choice uses the scores plus a routing-only FP32 `expert_bias`; the weights are the unbiased scores, renormalized (`norm_topk_prob=True`), `routed_scaling_factor = 1.0` |
| Normalization | RMSNorm with the LFM2 cast order (`w * norm(x).to(dtype)`); the final norm is `model.embedding_norm` |
| Position embedding | RoPE (rotate_half), `rope_theta = 1000000`, no scaling |
| Context | 128000 (`max_position_embeddings`) |
| Hidden size | 2048 |
| Vocabulary | 65536, LM head tied to the embedding |
| Dtype | BF16 (the 22 `expert_bias` tensors are FP32) |

## Differences from a Qwen3-style decoder

- The hybrid mixer stack (`layer_types`). A ShortConv layer needs the `B * x`
  values of the 2 tokens before the current one. The layer registers a normal
  KV-cache layer (`LayerSpec`) with one head of `C / 2` channels, where `C` is
  the channel shard of the rank. The K half of a token's slot holds channels
  `0 .. C/2` of its `B * x`, and the V half holds channels `C/2 .. C`. Prefill
  and decode read the 2 earlier positions through the block table, so a
  later prefill chunk resumes from the cache. At TP 16, `C / 2` is 64, the head
  size of the attention layers, so every layer has the same KV page.
- The class does not declare vLLM's `IsHybrid` interface. vLLM treats the
  model as an attention model, and the scheduler manages the conv state as
  normal KV blocks.
- The sigmoid router with the routing-only expert bias, and expert parallelism
  over the TP ranks (each rank holds `32 / EP` experts with the full
  intermediate size).
- Tied embeddings: the LM head loads `model.embed_tokens.weight`.

## Feature Status

| Feature | Status |
|---|---|
| Tensor parallelism | TP 16 with EP 16 at LNC 2 is the target configuration of the integration test (`test/integration/test_model.py`), device results pending. The model needs one KV head per rank (a TP degree that is a multiple of the 8 KV heads) and rejects a degree that does not divide the Q heads, the hidden size or the vocabulary. TP 2 with EP 2 runs in the tiny CPU unit test only. Other degrees are untested. |
| Expert parallelism | Pure EP (EP = TP) or no EP. TP 16 with EP 16 is the target. TP 16 without EP (intermediate shard 112) is untested. |
| LNC | LNC 2. The BF16 `moe_cte` shard_on_block kernel of the MoE prefill needs 2 physical NeuronCores; at LNC 1 it takes its PyTorch fallback. LNC 1 is untested. |
| Sequence parallelism (prefill) | Supported by the code (the prefill exchanges SP shards). The integration test and the tiny CPU test run it. |
| Context length | 2,048 is the model length of the integration test. The test validates the logits of two short prompts only; accuracy at longer prompts, up to 2,048 tokens, and any model length above 2,048 are untested. |
| On-device sampling | Supported by the code (`vllm_neuron.nn.sampler.Sampler`). The integration test runs greedy on-device sampling (`all_greedy`); other sampling settings are untested. |
| Quantization | Not supported. The factory accepts `quantization` `None` or `"bf16"`, and rejects a checkpoint with a `quantization_config` or a dtype other than BF16. |
| FP8 KV cache | Untested. |
| RoPE scaling | Not supported. The factory rejects a RoPE type other than `default`. |
| Convolution bias | Not supported. The factory rejects `conv_bias=True`. |
| Prefix caching | Untested. The tests run with prefix caching off. |
| Chunked and segmented prefill | With segmented prefill on, the attention prefill uses `NF.segmented_attention` and the ShortConv prefill reads its state from the cache. Only the tiny CPU unit test runs it (a 600-token prompt in two 512-token steps); untested on device. With segmented prefill off, the factory rejects `max_num_batched_tokens < max_model_len`, because a later prefill step would not read the earlier tokens. |
| Padding slots in the cache writes | The attention KV writes and the ShortConv state writes map slots through `paged_slot_indices`, which sends `PAD_SLOT_ID` (-1) to the null block. A unit test covers the ShortConv write with -1 slots. |
| Speculative decoding | Not supported. The ShortConv decode rejects more than one token for each sequence. |
| LoRA | Untested. |

## Kernel Paths

Each main path goes through an `NF` API or a kernel of this folder, which uses
its NKI kernel when its eligibility check passes and its PyTorch fallback
otherwise. In CPU mode (`VLLM_NEURON_CPU_MODE=1`) `can_run_kernel` is false
unless the NKI simulator is on (`NKI_SIMULATOR=1`), so every path takes the
PyTorch fallback.

| Phase | Operation | API |
|---|---|---|
| Prefill and decode | Attention QKV projection with QK RMSNorm and RoPE | `NF.qkv_proj` |
| Prefill | Causal attention (one prefill step) | `NF.flash_attention` |
| Prefill | Attention over the cached context (segmented prefill) | `NF.segmented_attention` |
| Prefill | Attention output projection | `NF.o_proj` |
| Prefill and decode | ShortConv `in_proj` | `NF.qkv_proj` |
| Prefill | ShortConv core | `short_conv_prefill` (`src/short_conv.py`) |
| Decode | ShortConv core | `short_conv_decode` (`src/short_conv.py`) |
| Prefill and decode | ShortConv `out_proj` | `NF.o_proj` |
| Decode | Attention (paged attention and output projection; the QKV input comes from `NF.qkv_proj`) | `NF.attention_decode` |
| Prefill and decode | Dense SwiGLU MLP (layers 0 and 1) | `NF.mlp` |
| Prefill | Routed experts (blockwise) | `NF.build_blockwise_mapping`, `NF.moe_cte` (shard_on_block) |
| Decode | Routed experts (all-expert mode with the EP rank) | `NF.moe_tkg` |

## Copied and adapted code

The 0.32.0.1.3.0 plugin has no ShortConv kernel, so this folder carries its
own:

- `src/short_conv_kernel.py`: the NKI kernels of the gated causal short
  convolution (`lfm2_short_conv_prefill`, `lfm2_short_conv_decode`) and their
  torch references. Channels map to the partitions; at LNC 2 each program
  takes half of the channels.
- `src/short_conv.py`: the torch entry points of those kernels, with the
  eligibility check and the torch fallback.

No other code is copied.

## Decode attention

The decode attention calls the plugin APIs directly and changes no plugin or
nkilib code at run time. The pre-RoPE Q/K RMSNorm of the `NF.attention_decode`
megakernel asserts a partition dimension of 128, so at a head size of 64 the
kernel build stops with `partition dim must be 128, got 64`
(`test/unit/test_kernels_simulator.py` shows it in the NKI simulator). The
decode path therefore calls `NF.qkv_proj` with the per-head QK RMSNorm and
RoPE, the same call as the prefill path, and passes `[q, k, v]` to the
megakernel as its input, with a 0/1 selection matrix as its QKV weight and its
own QK RMSNorm and RoPE off. The selection matrix returns `[q, k, v]`
unchanged, and the megakernel runs the paged attention and the output
projection. Prefill and decode thus write K values from the same computation
to the cache.
