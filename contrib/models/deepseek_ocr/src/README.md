# DeepSeek-OCR text decoder on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
text decoder of DeepSeek-OCR and its LM head. It is registered for the
architecture `DeepseekOCRForCausalLM`. The target checkpoint is
`deepseek-ai/DeepSeek-OCR` at revision
`9f30c71f441d010e5429c532364a86705536c53a`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `DeepseekOCRForCausalLM`, the registered class: config checks, then the build of the model |
| `config.py` | `DeepseekOCRTextConfig`, read from `language_config` of `config.json` (`text_config` in vLLM's config class) |
| `model.py` | The decoder, the router, the MoE, the LM head, the KV cache wiring and the weight loading |

## Architecture

| Field | Value (DeepSeek-OCR) |
|-------|-------|
| Layers | 12 |
| Hidden size | 1280 |
| Attention | Multi-head attention (DeepseekV2 with `use_mla` false): 10 Q heads, 10 KV heads, head_dim 128, full attention, no bias, no QK norm |
| RoPE | Default rotate_half RoPE, theta 10000 (the DeepseekV2 default; the checkpoint sets none), no scaling |
| Layer 0 | Dense SiLU MLP, intermediate 6848 |
| Layers 1-11 | Mixture of experts: 64 routed experts (SiLU MLP, intermediate 896), top-6, and 2 shared experts computed as one SiLU MLP of intermediate 1792 |
| Router | Float32 logits, a softmax over all 64 experts, a greedy top-6, no top-k normalization, a routed scale of 1.0 (`scoring_func` softmax, `topk_method` greedy) |
| Norms | RMSNorm, eps 1e-6, two per layer (`input_layernorm`, `post_attention_layernorm`) |
| Vocabulary | 129280, separate `lm_head.weight` (not tied) |
| Context | `max_position_embeddings` 8192 (lengths above the tested ones are untested, see Feature status) |
| Dtype | BF16 |

Each layer computes `h = x + attn(input_ln(x))`, then
`h = h + mlp(post_attention_ln(h))`, where `mlp` is the dense MLP in layer 0
and the routed plus shared experts in the other layers.

The checkpoint holds the whole DeepSeek-OCR model: the text decoder
(`model.embed_tokens`, `model.layers.*`, `model.norm`), `lm_head.weight`, the
SAM and CLIP vision towers (`model.sam_model.*`, `model.vision_model.*`), the
projector (`model.projector.*`) and the two image separator tensors
(`model.image_newline`, `model.view_seperator`). The weight mappings read the
2234 tensors of the text decoder and the LM head and nothing else; the 476
vision tensors stay on disk.

## Kernel paths

- Norms: the model applies the input and post-attention RMSNorms in torch,
  with the variance in float32 as the upstream `DeepseekV2RMSNorm` computes
  it, except in decode attention, where `NF.attention_decode` folds the input
  RMSNorm.
- Prefill attention: the input RMSNorm on the sequence-parallel shard, an
  all-gather, the fused QKV projection and RoPE kernel (`NF.qkv_proj`), the
  KV cache write, attention, the O projection kernel (`NF.o_proj`) and a
  reduce-scatter. With segmented prefill on (`kv_segment_size` in the
  metadata), attention is `NF.segmented_attention` over the cached context of
  the earlier chunks and the current chunk. Otherwise it is
  `NF.flash_attention` over the current step, which is the whole prompt (see
  Limits).
- Decode attention: the fused attention block kernel (`NF.attention_decode`)
  with the input RMSNorm, QKV, RoPE, the in-place KV cache write and the O
  projection, then an all-reduce. The model gives the kernel vLLM's 2D block
  table, the `[B, S]` write slots and the bound 4D cache;
  `attention_decode` builds the per-head mapping of the kernel, because a
  rank holds 5 KV heads at TP 2.
- Dense MLP (layer 0): `NF.mlp` with the gate, up and down shards of the
  rank. Prefill applies the post-attention norm on the sequence-parallel
  shard, all-gathers and reduce-scatters; decode applies the norm and
  all-reduces.
- Router (prefill): plain PyTorch in `DeepseekOCRTextMoE.route`, as the
  upstream `MoEGate` computes it. The affinities stay in float32.
- Routed experts, prefill: `NF.build_blockwise_mapping`, then `NF.moe_cte`
  (`shard_on_block`). The hidden size 1280 is not a multiple of the 512-wide
  hidden tiles of that kernel, so the prefill path adds zero columns to the
  activation and to the expert weights (hidden 1536) and removes them after
  the call. Zero columns add nothing to the result.
- Routed experts, decode: `NF.moe_block_tkg` with the post-attention norm, the
  router (softmax before top-k, no renormalization) and the experts.
- Shared experts: `NF.mlp` on the float32-normalized input, added to the
  routed output before one all-reduce (decode) or reduce-scatter (prefill).
- The prefill KV cache write maps the write slots through
  `paged_slot_indices` of `vllm_neuron.model.kv_cache`, so a padding slot
  (-1) writes the null block. The decode kernel skips a padding slot.

Each `NF.*` call picks the NKI kernel or its PyTorch fallback itself. At
LNC 1, the plugin's gates send `NF.moe_cte` (`shard_on_block`) and
`NF.moe_block_tkg` to their PyTorch fallbacks, because those kernels need 2
cores for BF16 weights, and the plugin logs an `[lnc1-fallback]` warning for
each (the validation run logged both).

## Parallelism

- Tensor parallelism over the Q and KV heads, the dense MLP and shared
  expert intermediate dimensions, the intermediate dimension of each routed
  expert (every rank holds all 64 experts) and the vocabulary (embedding and
  LM head).
- Sequence parallelism of the prefill residual stream: a prefill step needs a
  token count that is larger than the TP degree and a multiple of it.
- The TP degree must divide the Q heads, the intermediate sizes (6848, 896
  and 1792) and the vocabulary, and must divide the KV heads or be a
  multiple of them. For DeepSeek-OCR that leaves TP 1 and 2. Only TP 2 is
  the tested setup.
- Expert parallelism is not implemented; the factory rejects
  `--enable-expert-parallel`.

## Limits

The config and the factory refuse a configuration that the model cannot run,
rather than loading it and producing wrong output. They reject multi-head
latent attention (`use_mla` true) and Q or KV LoRA ranks, a router other than
the greedy top-k over softmax scores, group-limited routing, top-k
normalization, a routed scale other than 1.0, `moe_layer_freq` other than 1,
attention bias, an activation other than SiLU, tied embeddings, a RoPE type
other than `default`, a dtype other than BF16, a quantization other than
BF16, expert parallelism, and a TP degree that does not fit the sizes (see
Parallelism). Without segmented prefill, the
prefill attention sees only the tokens of the current step, so the factory
rejects `max_num_batched_tokens` smaller than `max_model_len` in that case.
The forward raises an error for speculative decoding metadata, prompt
embeddings and LoRA adapter ids.

## Feature status

The rows below say which test covers each path. The rows that name the
integration test or the serve smoke ran on vLLM Neuron 0.32.0.1.3.0 on one
trn2.48xlarge at TP 2 and LNC 1 (see the validation report in
`../README.md`).

| Feature | Status |
|---|---|
| BF16 text generation | Supported; covered by the integration test on vLLM Neuron 0.32.0.1.3.0 at TP 2 and LNC 1 (two short prompts, within every two-way bound at batch 1 and batch 4). CPU: `test/unit/test_tiny_model_cpu.py`, `test/unit/test_engine_cpu.py` |
| One-step prefill (segmented prefill off) | Supported; covered by the integration test on vLLM Neuron 0.32.0.1.3.0 (prompts of 7 and 12 tokens). The serve smoke and the long-prompt serve smoke (a 1,452-token prompt in one step) used it and check only the token counts. CPU: `test/unit/test_tiny_model_cpu.py` |
| Segmented prefill | Supported; CPU only (`test/unit/test_tiny_model_cpu.py`), untested on a device |
| Batch decode | Supported; covered by the integration case `[4-2048]` on vLLM Neuron 0.32.0.1.3.0 (each prompt in 4 rows); other batch sizes are untested in the logit test. CPU: batch 2 in `test/unit/test_tiny_model_cpu.py` |
| Two short prompts, model length 2048 | Covered by the integration test on vLLM Neuron 0.32.0.1.3.0 (7 and 12 tokens plus 16 generated tokens) |
| Contexts longer than the test prompts; model length beyond 2048 tokens (up to 8192) | Logits untested beyond 28 tokens (the 12-token prompt plus 16 generated tokens). The long-prompt serve smoke reached 1,964 tokens (1,452 prompt and 512 generated tokens) and checks only the token counts and the finish reason. Model lengths above 2048 are untested |
| On-device greedy sampling | Used by the integration test (`all_greedy`) on vLLM Neuron 0.32.0.1.3.0. CPU: `test/unit/test_engine_cpu.py` |
| Non-greedy on-device sampling | Untested |
| Image input (the SAM and CLIP vision encoder), OCR | Not implemented |
| Expert parallelism | Not implemented (the factory rejects it) |
| TP 1, LNC 2 | Untested |
| Quantization, FP8 KV cache | Not implemented |
| LoRA, prompt embeddings, speculative decoding | Not implemented (the forward raises an error) |
| Prefix caching | Untested |
