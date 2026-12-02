# GLM-4.6V text decoder: implementation card

The vLLM Neuron implementation of the text decoder of the GLM-4.6V
architecture (`Glm4vForConditionalGeneration`) on the native
`torch.compile` route (`neuron_native`). The tested checkpoint is
`zai-org/GLM-4.6V-Flash` at revision
`411bb4d77144a3f03accbf4b780f5acb8b7cde4e`. The vision tower is not
implemented: the model takes text input only.

## Architecture

| Parameter | Text decoder |
|-----------|--------------|
| Layers | 40 |
| Hidden size | 4096 |
| Attention heads | 32 Q, 2 KV (GQA) |
| Head dimension | 128 (`hidden_size / num_attention_heads`, as in HF) |
| MLP | SwiGLU, intermediate 13696, fused `gate_up_proj` in the checkpoint |
| Normalization | RMSNorm (eps 1e-5), four in each layer (sandwich norms) |
| Position embedding | Partial M-RoPE: the first 64 of 128 head dims in interleaved pairs, sections `[8, 12, 12]`, theta 500000 |
| Bias | Q, K and V |
| Vocabulary | 151552, untied LM head |
| Attention | Full attention in every layer |

Each decoder layer is
`h = h + post_self_attn_layernorm(attn(input_layernorm(h)))`, then
`h = h + post_mlp_layernorm(mlp(post_attention_layernorm(h)))`, as in HF
`Glm4vTextDecoderLayer`.

For text input the three M-RoPE axes have the same position, so M-RoPE
equals 1D RoPE. The model does not implement `SupportsMRoPE`, so the model
runner gives it 1D positions.

## Files

| File | Content |
|------|---------|
| `config.py` | `Glm4vTextConfig`: the text config from `text_config` of the HF config, a `config.json` dict or path |
| `factory.py` | The registered class: the config checks, the prefill chunking check, and `from_configs` |
| `model.py` | Text decoder, LM head, sampler, KV spec and the weight loading |
| `weight_loaders.py` | The Q/K RoPE row permutation, the fused QKV weight and bias loader, and the gate/up split |
| `plugin.py` | The `vllm.general_plugins` entry point |

## RoPE layout

HF rotates the interleaved pairs `(2i, 2i + 1)` of the first 64 dims of each
head. The Neuron prefill QKV kernel and the decode attention kernel use the
contiguous ("rotate half") layout over the full head. At load time the QKV
loader permutes the rows of each Q and K head (weight and bias): dim `2i`
goes to `i` and dim `2i + 1` goes to `i + 64`. The 64 dims that do not rotate
take the other positions, with frequency zero (cos 1, sin 0). The same
permutation applies to Q and K, so Q.K does not change. V and the O
projection keep the checkpoint layout. The KV cache holds K in the permuted
layout.

## Parallelism

- The text decoder uses tensor parallelism with sequence parallelism in
  prefill: prefill all-gathers the sequence before attention and before the
  MLP, and reduce-scatters after them. Decode all-reduces after the
  attention block and after the MLP.
- KV heads replicate when the TP degree is larger than the KV head count.
- A TP degree must divide the 32 Q heads, the MLP intermediate (13696) and
  the vocabulary (151552), and divide or be a multiple of the 2 KV heads.
  TP 1, 2, 4, 8, 16 and 32 pass these checks. TP 8 is the tested degree. It
  gives 4 Q heads, 1 KV head and 1712 MLP columns on each rank.

## Kernels

| Component | Phase | Kernel path |
|-----------|-------|-------------|
| QKV projection (bias, RoPE) | Prefill | `NF.qkv_proj` with the fused bias and the cos/sin table |
| Attention | Prefill | `NF.flash_attention`, or `NF.segmented_attention` with segmented prefill |
| O projection | Prefill | `NF.o_proj` |
| Attention block (QKV with bias, RoPE, KV cache write, attention, O projection) | Decode | `NF.attention_decode` with `update_cache=True` |
| MLP (SwiGLU) | Prefill, decode | `NF.mlp` |

The prefill path writes K and V into the paged cache through
`paged_slot_indices`, so a padding slot (-1) writes to the null block.
Without segmented prefill the prefill attention sees only the tokens of the
current step, so the factory rejects a `--max-num-batched-tokens` smaller
than `--max-model-len` unless segmented prefill is on
(`kv_segment_size_buckets`).

The residual stream, the norms and the projection outputs are BF16, with the
same rounding steps as the HF decoder. The RMSNorm normalizes in fp32,
rounds to BF16 and then scales by the weight, as the HF RMSNorm does.

## Feature status

| Feature | Status |
|---------|--------|
| Text generation, TP 8, LNC 1, 2048-token model length, batch 1 and 4 | Covered by `test/integration/test_model.py` on vLLM Neuron 0.32.0.1.3.0: two prompts of 6 and 11 tokens, 16 generated tokens each, prefilled in one step; PASSED at batch 1 and batch 4 |
| `vllm serve` with `/v1/completions`, TP 8, LNC 1 | Covered by the serve smoke on vLLM Neuron 0.32.0.1.3.0: three short prompts with 32 generated tokens each, and one 1,455-token prompt with 512 generated tokens (1,967 of the 2,048 positions), which checks only the prompt and completion lengths |
| Contexts longer than the logit test (27 positions) | Untested by the logit test; the long-prompt serve smoke reaches 1,967 positions without a reference comparison; model lengths above 2048 untested |
| Other TP degrees | Untested on a device; the CPU unit tests run TP 4 with a tiny checkpoint |
| Segmented (chunked) prefill | Untested on a device and end to end; a CPU unit test checks only its block table |
| Image and video input | Not implemented |
| Quantization, FP8 KV cache, prefix caching, LoRA, speculative decoding | Untested |
