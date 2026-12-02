# GLM-OCR text decoder on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
text decoder of GLM-OCR and its LM head. It is registered for the
architecture `GlmOcrForConditionalGeneration`. The target checkpoint is
`zai-org/GLM-OCR` at revision `2e85a62840ccac27daa451df36c736c4636b8628`,
which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `GlmOcrForConditionalGeneration`, the registered class: config checks, then the build of the model |
| `config.py` | `GlmOcrTextConfig`, read from `text_config` of `config.json` |
| `model.py` | The decoder, the LM head, the KV cache wiring and the weight loading |
| `weight_loaders.py` | The fused QKV loader with the RoPE column permutation, and the `gate_up_proj` split loader |

## Architecture

| Field | Value (GLM-OCR) |
|-------|-------|
| Layers | 16 |
| Hidden size | 1536 |
| Intermediate size | 4608 (SwiGLU, `silu`); the checkpoint stores gate and up as one `gate_up_proj` tensor |
| Attention | GQA, 16 Q heads, 8 KV heads, head_dim 128, full attention, no bias, no QK norm |
| Norms | RMSNorm, eps 1e-5; four per layer: `input_layernorm`, `post_self_attn_layernorm`, `post_attention_layernorm`, `post_mlp_layernorm` |
| RoPE | M-RoPE with sections [16, 24, 24], theta 10000, full rotation, interleaved pairs. For text input it equals 1-D RoPE |
| Vocabulary | 59392, separate `lm_head.weight` (not tied) |
| Context | `max_position_embeddings` 131072 (lengths above the tested ones are untested, see Feature status) |
| Dtype | BF16 |

Each layer computes `h = x + post_self_attn_ln(attn(input_ln(x)))`, then
`h = h + post_mlp_ln(mlp(post_attention_ln(h)))`. The RMSNorm casts the
normalized value to the input dtype before it multiplies by the weight, as
the HF `GlmOcrRMSNorm` does.

The checkpoint holds the whole GLM-OCR model: the text decoder
(`model.language_model.*`), `lm_head.weight`, the vision encoder
(`model.visual.*`) and one multi-token prediction layer after the last
decoder layer (`model.language_model.layers.16.*`). The weight mappings read
the 163 tensors of the text decoder and the LM head and nothing else; HF does
not load the multi-token prediction layer either.

### RoPE layout

HF applies RoPE to interleaved pairs (`x[0::2]`, `x[1::2]`). The NKI kernels
apply it to split halves (`x[:d/2]`, `x[d/2:]`). The QKV weight loader
permutes the output columns of each Q and K head so that the even dimensions
come first and the odd dimensions second. Q and K get the same permutation,
so `q · k` does not change; V and the O projection keep their layout.

M-RoPE gives frequency `i` the temporal, height or width position of the
token, by the section of `mrope_section` that it falls in. A text token has
the same position in all three, so each frequency takes the token position,
which is 1-D RoPE. The model does not implement vLLM Neuron's
`SupportsMRoPE`, so the model runner gives it standard positions, and
`GlmOcrTextRotaryEmbedding` computes the 1-D rotation in FP32, as HF does.

## Kernel paths

- The decoder layer applies the four RMSNorms in torch, outside the kernels.
- Prefill: all-gather from sequence parallelism, the fused QKV + RoPE kernel
  (`NF.qkv_proj`), the KV cache write, attention, the O projection kernel
  (`NF.o_proj`) and a reduce-scatter. With segmented
  prefill on (`kv_segment_size` in the metadata), attention is
  `NF.segmented_attention` over the cached context of the earlier chunks and
  the current chunk. Otherwise it is `NF.flash_attention` over the current
  step, which is the whole prompt (see Limits).
- Decode: the fused attention block kernel (`NF.attention_decode`) with QKV,
  RoPE, the in-place KV cache write and the O projection, then an
  all-reduce. The model gives the kernel vLLM's 2D block table, the `[B, S]`
  write slots and the bound 4D cache; `attention_decode` builds the per-head
  mapping of the kernel when a rank holds more than one KV head.
- MLP: `NF.mlp` with the gate, up and down shards of the rank. Prefill
  all-gathers from sequence parallelism and reduce-scatters; decode
  all-reduces.
- The prefill KV cache write maps the write slots through
  `paged_slot_indices` of `vllm_neuron.model.kv_cache`, so a padding slot
  (-1) writes the null block. The decode kernel skips a padding slot.

## Parallelism

- Tensor parallelism over the Q and KV heads, the MLP intermediate dimension
  and the vocabulary (embedding and LM head).
- Sequence parallelism of the prefill residual stream: a prefill step needs a
  token count that is larger than the TP degree and a multiple of it.
- With fewer KV heads than ranks, a group of ranks holds the same KV head.
  The TP degree must divide the Q heads, the intermediate size and the
  vocabulary, and must divide the KV heads or be a multiple of them. For
  GLM-OCR that leaves TP 1, 2, 4, 8 and 16. Only TP 8 ran on a device.

## Limits

The config and the factory refuse a configuration that the model cannot run,
rather than loading it and producing wrong output. They reject attention
bias, an activation other than SiLU, tied embeddings, a RoPE type other than
`default`, partial rotation, M-RoPE sections that do not sum to
`head_dim / 2`, a quantization other than BF16, an `encoder_neuron_config`,
and a TP degree that does not fit the heads (see Parallelism). Without
segmented prefill, the prefill attention sees only the tokens of the current
step, so the factory rejects `max_num_batched_tokens` smaller than
`max_model_len` in that case. The forward raises an error for speculative
decoding metadata, prompt embeddings and LoRA adapter ids.

## Feature status

The rows below say which test covers each path. Every row that names the
integration test or the serve smoke ran and passed on vLLM Neuron
0.32.0.1.3.0, on one trn2.48xlarge at TP 8 and LNC 1; the validation report in
the folder's `README.md` has the numbers.

| Feature | Status |
|---|---|
| BF16 text generation | Supported; integration test (TP 8, LNC 1): passed |
| One-step prefill (segmented prefill off) | Supported; integration test (the two short prompts): passed. The long-prompt serve smoke prefilled a 1,456-token prompt in one step and generated 512 tokens, with no logit check. CPU: `test/unit/test_tiny_model_cpu.py` |
| Segmented prefill | Supported; CPU only (`test/unit/test_tiny_model_cpu.py`), untested on a device |
| Batch decode | Supported; integration test `[4-2048]` (batch 4): passed. CPU: batch 2 in `test/unit/test_tiny_model_cpu.py` |
| Two short prompts, model length 2048 | Integration test: passed |
| Contexts longer than the test prompts; model length beyond 2048 tokens (up to 131072) | Logits untested beyond the two short prompts; no device run goes past 1,968 positions (the long-prompt serve smoke). Model lengths above 2048 are untested |
| On-device greedy sampling | Integration test: passed |
| Non-greedy on-device sampling | Untested |
| Image and video input (the vision encoder) | Not implemented |
| Multi-token prediction layer, speculative decoding | Not implemented (the forward raises an error for speculative decoding metadata) |
| Quantization, FP8 KV cache | Not implemented |
| LoRA, prompt embeddings | Not implemented (the forward raises an error) |
| Prefix caching | Untested |
