# OLMo-3 on vLLM Neuron

This directory holds the `Olmo3ForCausalLM` implementation for the native
route (`neuron_native`, the default route of the plugin). The target
checkpoint is `allenai/Olmo-3-7B-Instruct`. The model is text only.

## Architecture

| Field | Value |
|-------|-------|
| Layers | 32 |
| Hidden size | 4096 |
| Intermediate size | 11008 (SiLU gate, up and down projections, no bias) |
| Attention | MHA, 32 Q heads, 32 KV heads, head_dim 128 |
| Layer types | Three sliding-window layers (window 4096), then one full-attention layer, repeated (24 sliding, 8 full) |
| RoPE | Default RoPE (theta 500000) on the sliding-window layers. YaRN (factor 8, original length 8192, attention factor 1.2079) on the full-attention layers |
| Normalization | RMSNorm, eps 1e-6 |
| Vocabulary | 100278, untied `lm_head` |
| Data type | BF16 weights and KV cache |

OLMo-3 differs from Llama in these places, and all of them are in this folder:

- The decoder layer is post-norm: `h = h + norm(attn(h))`, then
  `h = h + norm(mlp(h))`. There is no input norm.
- `q_norm` and `k_norm` are one RMSNorm each over the full projected width
  (4096), before RoPE. Under tensor parallelism each rank holds a slice of
  that width, so the sums of squares of q and k go through one FP32 TP
  all-reduce.
- The two layer types use different RoPE. `config.py` reads the
  transformers 5 per-layer-type `rope_parameters` (and the flat
  `rope_scaling` / `rope_theta` layout) and rejects a non-default RoPE on the
  sliding-window layers.
- The vocabulary does not divide by the TP degree. The embedding and the LM
  head pad it with zero rows, and the forward pass masks the pad logits before
  on-device sampling and drops them from the returned logits.

## Files

| File | Content |
|------|---------|
| `__init__.py` | Exports the factory `Olmo3ForCausalLM` and `Olmo3Config` |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point in `../pyproject.toml` |
| `factory.py` | Validates the HF config and the engine settings, and builds `model.py` |
| `config.py` | `Olmo3Config`, the RoPE-parameter parse and `OLMO3_OPTIMIZATION_LEVEL` |
| `model.py` | RMSNorm, the two RoPE variants, attention (prefill and decode), MLP, decoder layer, backbone, LM head, KV cache spec, weight loading |
| `decode_attention_kernel.py` | Decode attention over the paged KV cache for a Q, K and V that the model has already normalized and rotated: the nkilib `attention_tkg` kernel, with a torch implementation for the inputs the kernel does not take |

`decode_attention_kernel.py` is the one helper that this folder adds on top
of the plugin's building blocks. The plugin's fused decode kernel
(`NF.attention_decode`) applies a per-head QK norm between the projection and
RoPE, and OLMo-3 needs a full-width norm with a TP all-reduce there, so the
model prepares Q, K and V itself and calls `attention_tkg` through this file.
The shared helpers come from the release: `paged_slot_indices` from
`vllm_neuron.model.kv_cache` and `hoist_rope_parameters` from
`vllm_neuron.model.config_utils`.

## Parallelism

Tensor parallelism with sequence parallelism in prefill. The TP degree must
divide the 32 heads and leave an even number of Q heads on each rank, so TP 1,
2, 4, 8 and 16 build and TP 32 is rejected at construction. TP 8 is the
tested degree.

## Kernel paths and numerics

| Operation | Prefill | Decode |
|-----------|---------|--------|
| QKV projection | NKI QKV kernel, BF16 in and out | Same |
| QK-norm and RoPE | Torch, FP32, full width, one all-reduce, rounded to BF16 one time | Same |
| Attention | NKI flash attention (`NF.flash_attention`) on the current tokens; `NF.segmented_attention` over the paged cache when the runner sets a KV segment size | `attention_tkg` over the paged cache (`decode_attention_kernel.py`) |
| O projection | NKI `o_proj` kernel, then an FP32 reduce-scatter | NKI `o_proj` kernel, then an FP32 all-reduce |
| MLP | NKI MLP kernel, then an FP32 reduce-scatter | NKI MLP kernel, then an FP32 all-reduce |
| Residual stream | FP32 between all 32 layers | Same |
| Final norm | FP32, rounded to BF16 one time before the LM head | Same |

The kernels read BF16 input and give BF16 output. The O projection and the
MLP give the partial sum of their rank, and the collective adds the partials
in FP32. The residual stream stays FP32, so it is not rounded after each of
the 64 residual adds. The RoPE module computes its
cos and sin tables one time on the CPU in FP32, for every position up to
`max_position_embeddings` (65536), with the HF math. The tables are
non-persistent buffers, so the meta default device of the model runner and
the weight loading do not touch them; the runner moves them to the device
with the model.

The implementation is tested at neuronx-cc `-O3` (`OLMO3_OPTIMIZATION_LEVEL`
in `config.py`). vLLM Neuron maps the vLLM optimization level 1:1 onto the
neuronx-cc level, and an explicit `--optimization-level 3` (or
`optimization_level=3` offline) applies to every graph. Other levels are
untested.

## Sliding window

Every layer declares a full-attention KV cache (`get_kv_spec` sets no
`sliding_window_size`), so the scheduler does not trim any block table and
the cache layout is the same for every layer. The sliding-window layers
apply the window with the attention mask: a key `j` is visible to a query at
position `i` when `j <= i` and `j > i - 4096`, the HF semantics.

- Prefill: a layer passes the window to the attention kernel only when the
  window is smaller than the longest context of the step (the bucket, or the
  block-table width with segmented prefill). A larger window masks no key.
- Decode: `decode_attention_kernel.py` masks the keys before
  `pos - 4096 + 1` when the window is smaller than the block-table context.

## Feature status

| Feature | Status |
|---------|--------|
| BF16 checkpoint, BF16 KV cache | Supported. The factory rejects other dtypes, a `quantization_config`, a non-BF16 `--kv-cache-dtype`, attention bias, tied embeddings, a `hidden_act` other than `silu` and unknown layer types |
| TP 8 at LNC 1, one `trn2.48xlarge` | Covered by `test/integration/test_model.py` on vLLM Neuron 0.32.0.1.3.0 (batch 1 and batch 4 passed) and by the `vllm serve` smoke in `../README.md` |
| Prompts past the 4096-token window | Covered by the long prompt of `test/integration/test_model.py` (4,480 to 4,736 tokens; 4,602 with the pinned tokenizer) at an 8192-token model length on vLLM Neuron 0.32.0.1.3.0. The long-prompt `vllm serve` smoke (7,092 prompt tokens, 1,024 generated) also runs past the window, with no reference check. The window mask is also checked on CPU with a 16-token window (`test/unit/test_olmo3_layer_cpu.py`, `test/unit/test_olmo3_tiny_e2e.py`) |
| Model lengths above 8192 | Untested |
| One-step prefill | Covered by `test/integration/test_model.py` (`max_num_batched_tokens` equals the model length) |
| Chunked prefill with segmented prefill | Untested. The code path exists (`NF.segmented_attention`) |
| Chunked prefill without segmented prefill | Rejected by the factory: the prefill attention sees only the tokens of its step |
| Padding slots (`slot_mapping` -1) | Redirected to the null block by `paged_slot_indices`; covered by `test/unit/test_olmo3_attention_cpu.py` |
| Chat template | `../chat_template.jinja`, passed to `vllm serve` with `--chat-template`: the checkpoint's template with an undefined `tools` treated like `None`, so that the server's startup render succeeds. Same text as the checkpoint's template, and accepted by the startup render, in `test/unit/test_olmo3_chat_template.py`. `vllm serve` started with it on device; chat requests are untested on device |
| Prefix caching, speculative decoding, LoRA, non-greedy on-device sampling | Untested |
| Other TP degrees, LNC 2, Trn3 | Untested on device. TP 2 runs in the CPU tests |
