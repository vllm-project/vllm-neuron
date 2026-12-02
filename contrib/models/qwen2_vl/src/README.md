# Qwen2-VL text decoder: implementation card

The vLLM Neuron implementation of the text decoder of the Qwen2-VL
architecture (`Qwen2VLForConditionalGeneration`) on the native
`torch.compile` route (`neuron_native`). The tested checkpoint is
`opendatalab/MinerU2.5-Pro-2605-1.2B`. The vision encoder is not implemented:
the model takes text input only.

## Architecture

| Parameter | Text decoder |
|-----------|--------------|
| Layers | 24 |
| Hidden size | 896 |
| Attention heads | 14 Q, 2 KV (GQA) |
| Head dimension | 64 |
| MLP | SwiGLU, intermediate 4864 |
| Normalization | RMSNorm (eps 1e-6) |
| Position embedding | M-RoPE, sections `[8, 12, 12]`, theta 1e6 |
| Bias | Q, K and V |
| Vocabulary | 151936, tied embeddings |
| Attention | Full attention in every layer (`use_sliding_window` false) |

For text input the three M-RoPE axes have the same position, so M-RoPE
equals 1D RoPE. `Qwen2VLTextRotaryEmbedding` takes 1D positions, or the
`[3, T]` M-RoPE positions.

## Files

| File | Content |
|------|---------|
| `config.py` | `Qwen2VLTextConfig`: the text config from the HF config, a `config.json` dict or path, and the config checks |
| `factory.py` | The registered class: the config checks, the prefill chunking check, and `from_configs` |
| `model.py` | Text decoder, LM head, sampler, KV spec and the weight loading |
| `weight_loaders.py` | Shard loaders for the text QKV bias and the zero padding of the hidden dim |
| `plugin.py` | The `vllm.general_plugins` entry point |

## Parallelism

- The text decoder uses tensor parallelism with sequence parallelism in
  prefill. Prefill all-gathers the sequence before attention. After
  attention, prefill all-gathers the heads and applies the full O projection
  to the sequence slice of the rank. The MLP applies the full weights to the
  same slice. Decode all-gathers the attention heads. Then each rank applies
  the full O projection and the full MLP weights. Thus the text decoder has
  no reduce-scatter and no all-reduce, and no bf16 TP partial sum: each
  projection output rounds to bf16 one time, as in HF. At TP 2 the full
  weights take about 360 MB more on each rank than TP shards would.
- KV heads replicate when the TP degree is larger than the KV head count.
- A TP degree must divide the 14 Q heads and the vocabulary (151936), and
  divide or be a multiple of the 2 KV heads. TP 1, TP 2 and TP 14 pass these
  checks; TP 2 is the tested degree. It gives 7 Q heads and 1 KV head on each
  rank.

## Kernels

At LNC 2 the decode attention kernel and the MLP kernel shard the `H // 128`
partition tiles of the hidden dim over the two physical cores of a rank. The
hidden size 896 gives 7 tiles, which LNC 2 cannot divide. Thus the model
keeps the text projection weights with a zero-padded hidden dim of
`padded_hidden_size(896)`: 1024 at LNC 2, and 896 (no padding) at LNC 1. The
loader adds the zero rows or columns one time at load time. The MLP pads its
input with zeros and removes the padded output columns.

| Component | Phase | Kernel path |
|-----------|-------|-------------|
| QKV projection (bias, M-RoPE) | Prefill | `NF.qkv_proj` with the unpadded rows of the weight |
| Attention | Prefill | `NF.flash_attention`, or `NF.segmented_attention` with segmented prefill |
| O projection | Prefill | `NF.o_proj` with the full weight, after the head all-gather |
| Attention block | Decode | `NF.attention_decode` without `W_out`. At LNC 2 the QKV bias is in the first pad row of `W_qkv` |
| O projection | Decode | `NF.o_proj` with the full weight, after the head all-gather |
| MLP (SwiGLU) | Prefill, decode | `NF.mlp` with the full weights. Prefill sends chunks of 64 rows |

The CTE path of `NF.mlp` cannot tile the full intermediate dim (4864 needs
10 PSUM banks, and the limit is 8). The TKG path tiles the intermediate dim.
Thus prefill sends chunks of 64 rows to the TKG path.

At LNC 2, decode folds the QKV bias into the QKV matmul of the attention
block kernel. Column 896 of the padded input holds 1.0, and row 896 of the
padded `W_qkv` holds the bias. The kernel adds the bias in its fp32
accumulation, so `xW + b` rounds to bf16 one time, as in HF. The bias input
of the kernel can round `xW` to bf16 before the add. At LNC 1 there is no pad
row, and decode gives the bias to the kernel bias input.

The residual stream, the norms and the projection outputs are BF16, with the
same rounding steps as the HF Qwen2 decoder. The RMSNorm normalizes in fp32,
rounds to BF16 and then scales by the weight, as the HF RMSNorm does.

## Feature status

| Feature | Status |
|---------|--------|
| Text generation at TP 2 and LNC 2, batch 1 and 4, prompts of 6 and 11 tokens plus 16 generated tokens (engine model length 2048) | Covered by `test/integration/test_model.py`: both cases PASSED on vLLM Neuron 0.32.0.1.3.0 on the per-prompt two-way check (aggregate σ-ratio 1.0482 and 1.0388) |
| `vllm serve` with the plugin entry point, `/v1/completions`, TP 2, LNC 2 | Serve smoke on vLLM Neuron 0.32.0.1.3.0: 3 short prompts and one 1,447-token prompt with 512 generated tokens; checks that text comes back, not its content |
| Contexts longer than the test prompts (6 and 11 tokens plus 16 generated) | Untested by the logit test (the long-prompt serve smoke checks only the token counts); model lengths above 2048 untested |
| TP 2 at LNC 1 | CPU unit tests only (`test_tiny_model_cpu.py`); untested on a device |
| Segmented (chunked) prefill | CPU unit tests only; untested on a device |
| Image and video input | Not implemented |
| Quantization, FP8 KV cache, prefix caching, LoRA, speculative decoding | Untested |
