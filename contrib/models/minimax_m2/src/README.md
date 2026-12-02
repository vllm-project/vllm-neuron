# MiniMax-M2 on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of
`MiniMaxM2ForCausalLM`. The target checkpoint is `MiniMaxAI/MiniMax-M2.5`
(the tests pin revision `36f171c15db66576b4b40a4011eb77fe9ac770c2`). The
model is text only.

## Architecture

| Item | Value |
|------|-------|
| Layers | 62, full attention in every layer (`attn_type_list` of all 1) |
| Hidden size | 3072 |
| Attention | 48 Q heads, 8 KV heads, head_dim 128, no bias |
| QK norm | RMSNorm over the full Q width (6144) and the full K width (1024), before RoPE (`qk_norm_type="per_layer"`) |
| RoPE | Partial: the first 64 of 128 channels of each head (`rotary_dim` 64), theta 5e6, no scaling |
| MoE | 256 experts, top 8, sigmoid router with a selection-only correction bias, SwiGLU, intermediate size 1536, no shared expert |
| Vocabulary | 200064, untied LM head |
| Weights | FP8 e4m3 linear weights with one FP32 scale per 128 x 128 block; the router, the bias, the norms, the embedding and the LM head are not quantized |

The checkpoint also holds multi-token prediction (MTP) modules. The model
does not load or use them.

| File | Contents |
|------|----------|
| `config.py` | `MiniMaxM2Config.from_configs`, the padded Q head layout and the TP-size rule |
| `factory.py` | The registered class: config and engine checks, then `model.py` |
| `model.py` | Decoder layers, LM head, on-device sampling, KV spec, weight mappings and `load_weights` |
| `attention.py` | Fused QKV projection, full-width QK norm, partial RoPE, prefill and decode attention, cache write |
| `layers.py` | RMSNorm, partial RoPE, the router call and the MoE block |
| `router.py` | The router wrapper with the selection-only bias (kernel or torch) |
| `kernels/sigmoid_bias_topk_router.py` | The FP32 NKI router kernel |
| `weight_loaders.py` | The FP8 block dequant and the per-rank loaders |

## Parallelism

The model uses tensor parallelism over one group. The device validation ran
at TP 64 on one `trn2.48xlarge` at LNC 2, on vLLM Neuron 0.32.0.1.3.0.

- Attention: the layout pads the 6 Q heads of each KV group to 8 slots, which
  gives 64 slots. A padded slot holds zero weights (Q, Q norm and O rows) and
  adds nothing to the output. Each rank holds `64 / tp` slots, inside one KV
  group, and that one KV head. At TP 64, each rank has one slot, so 16 of the
  64 ranks hold only a zero head, and each KV head is on 8 ranks. The Q norm
  adds the partial sum of squares of each rank with an all-reduce, and divides
  by the real width (6144). Each rank computes the full K (1024 columns) for
  the K norm and keeps its KV head.
- MoE: each rank holds `256 / tp` experts (one expert-parallel shard). The
  router runs on every rank. An all-reduce in FP32 adds the expert outputs.
- The hidden state stays replicated on each rank. The embedding and the LM
  head are sharded on the vocabulary.
- A TP size must be a multiple of the 8 KV heads and must divide 64 (the
  slots), 256 (the experts) and 200064 (the vocabulary): 8, 16, 32 or 64. The
  factory rejects any other size. Only TP 64 ran on a device.

### Padded head count and vLLM

vLLM requires that the attention head count divides by the TP size. With the
checkpoint config, vLLM 0.32.0 stops at TP 32 or TP 64 with
`Total number of attention heads (48) must be divisible by tensor parallel size (64).`
(`ModelConfig.verify_with_parallel_config`). The serve command therefore
passes the padded slot count as the head count, and the real count in a key
of its own:

```bash
--hf-overrides '{"quantization_config": {}, "num_attention_heads": 64, "unpadded_num_attention_heads": 48}'
```

`MiniMaxM2Config.from_configs` reads `unpadded_num_attention_heads` as the
real head count and checks that `num_attention_heads` is then the padded slot
count (8 for each KV head). The model builds its heads, its weight shards and
its KV cache spec (`get_kv_spec`: one KV head of 128 channels on each rank)
from the real count. In vLLM 0.32.0, the other readers of the head count are
the attention backends of other platforms (the Neuron platform has its own),
`get_head_size` when the config has no `head_dim` (MiniMax-M2.5 sets 128),
and the optional FLOP counters in `vllm/v1/metrics/perf.py`, which then also
count the 16 zero heads. The CPU tests run vLLM with the same override at
TP 4 for a tiny checkpoint with 6 Q heads, and check vLLM's error without it.

`"quantization_config": {}` keeps vLLM from setting up FP8 quantization; the
model converts the weights itself (see below).

## NKI kernel paths

On a Neuron device, each forward path calls an NKI kernel through
`vllm_neuron.functional`, or the router kernel of this folder. The torch code
runs when `can_run_kernel()` is false, for example in CPU mode.

| Path | Kernel | Fallback condition |
|------|--------|--------------------|
| QKV projection (prefill and decode) | `NF.qkv_proj` (fused Q slots, full K and rank V weight, no norm, BSD layout) | The fallback rules of `NF.qkv_proj` apply. MiniMax-M2.5 at TP 64 has a fused width of 1280 |
| Prefill attention | `NF.flash_attention`, or `NF.segmented_attention` when segmented prefill is on | The fallback rules of these functions apply |
| Prefill O projection | `NF.o_proj` | The fallback rules of `NF.o_proj` apply |
| Decode attention and O projection | `NF.attention_decode` | `can_run_kernel()` is false, more than 8 decode steps, or a context length (`max_blocks_per_seq * block_size`) that does not divide by 256 |
| Router (prefill and decode) | `sigmoid_bias_topk_router` in `kernels/`, FP32 | `can_run_kernel()` is false, or not top 8, an FP32 router weight and bias, `H % 128 == 0`, and `E % 128 == 0` with `E <= 512`. MiniMax-M2.5 has `H = 3072` and `E = 256` |
| Decode MoE experts | `NF.moe_tkg` (all-expert mode) | `can_run_kernel()` is false |
| Prefill MoE experts | `NF.moe_cte` with a blockwise token map (`NF.build_blockwise_mapping`) | `can_run_kernel()` is false |

QK norm: the norm of the QKV and decode kernels covers one head only, while
the MiniMax-M2 norm covers all heads. So the QKV kernel does the projection
only, and torch then applies the full-width QK norms (with the all-reduce of
the Q sum of squares) and the partial RoPE, in the dtype of the HF reference.

Decode attention: the kernel gets the concatenated Q, K and V as its input,
with an identity matrix as its QKV weight, so its own projection, norm and
RoPE do nothing. The input is padded with zeros to a width that divides by
512. The kernel does not update the cache; the model writes the new K and V
after the kernel, through `paged_slot_indices` (a padding slot of -1 goes to
the null block).

Router: the routers that the plugin ships take a projection bias that they add
to the router logits, which changes the weights and the selection. MiniMax-M2
adds its correction bias to the sigmoid scores, for the selection only. The
router kernel of this folder keeps that contract:

- The input, the weight, the products, the accumulation and the output are
  FP32. A BF16 input becomes FP32 without rounding.
- The bias changes only the selection. The weights are the unbiased sigmoid
  scores of the 8 selected experts, divided by their sum.
- The kernel also returns the 8 indices in the order of descending biased
  score. Decode gives these indices to `NF.moe_tkg`, which uses only their
  shape in all-expert mode.

The kernel and the torch router can differ by a small FP32 rounding error:
the sigmoid runs on the Scalar Engine, the sum order is different, and the
kernel multiplies by a reciprocal. An exact tie between two biased scores
selects the lower expert index, as `torch.topk` does on CPU. The CPU tests run
the torch path; the kernel runs only on the device.

The fused gate and up weights of the experts have the layout
`[E_local, H, 2, I]` of the NKI MoE kernels.

## Load-time conversion from FP8 to BF16

The checkpoint stores each linear weight in FP8 (`float8_e4m3fn`) with one
FP32 scale (`weight_scale_inv`) for each 128 x 128 block. The model does not
run FP8 matrix operations. At load time, each loader:

1. reads only the region of the FP8 weight that the rank needs (each region
   starts on a 128 boundary);
2. multiplies each element by the scale of its block, in FP32;
3. casts the result to BF16.

This is the operation of the transformers `Fp8Dequantize`. The CPU tests
compare the two results bit for bit. The router weight and the correction
bias stay in FP32.

## Limits

The factory refuses a configuration it cannot run, rather than loading and
producing wrong output. It rejects a `quantization_config` that is still set
(pass the override above), a `quantization` other than `"bf16"` in
`neuron_config`, tied embeddings, a `hidden_act` other than `silu`, a router
other than sigmoid or without the correction bias, a shared expert, a QK norm
other than the full-width one, attention bias, a sliding window, a layer that
is not full attention, a RoPE type other than `default`, and a `head_dim` that
is not a multiple of 128. It also rejects a model dtype other than BF16, an
FP8 KV cache, decode context parallelism, speculative decoding, an
unsupported TP size, and a token budget below the model length when segmented
prefill is off.

## Feature status

| Feature | Status |
|---|---|
| BF16 inference from the FP8 checkpoint, text only | Supported. Ran on vLLM Neuron 0.32.0.1.3.0: `test_model_accuracy[1-2048]` and `[4-2048]` passed, and the serve smoke passed (see the validation report of the folder README) |
| TP 64 at LNC 2 on one `trn2.48xlarge` | Tested on vLLM Neuron 0.32.0.1.3.0: `test_model_accuracy[1-2048]` and `[4-2048]` passed `result.passed` on the aggregate σ-ratio (0.8854 and 0.8963), with the per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` 2/2, and the serve command of the folder README passed its smoke. The integration test also asserts those two checks for every prompt (`PER_PROMPT_CHECKS`); the rerun of the test with that assertion is pending |
| TP 8, 16 and 32 | In the code; untested on a device. TP 2 and TP 4 run in the CPU tests for a tiny checkpoint |
| On-device greedy sampling | Used by the integration test and the serve smoke on vLLM Neuron 0.32.0.1.3.0, and by the CPU tests |
| Context up to 2,048 tokens | The logit test validates two short prompts (6 and 11 tokens) in a 2,048-token model length. The serve long-prompt smoke completed a 1,455-token prompt with 512 tokens (1,967 positions), without an accuracy check. Logit accuracy at longer prompts and model lengths above 2,048 are untested |
| Segmented and chunked prefill, prefix caching | In the code (segmented attention); untested |
| Quantized compute (FP8 matmuls) and the FP8 KV cache | Not supported |
| Speculative decoding, decode context parallelism | Not supported; the factory rejects them |
| MTP modules | Not used |
| Multimodal input | Not applicable (text-only checkpoint) |
