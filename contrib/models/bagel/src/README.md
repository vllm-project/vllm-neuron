# BAGEL text model on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
text path of BAGEL: the Qwen2 language model with the understanding weights
and the LM head. It is registered for the architecture
`BagelForConditionalGeneration`. The target checkpoint is
`ByteDance-Seed/BAGEL-7B-MoT` at revision
`5019f57d168e5816e8f3f701b17cc816bb7cf24b`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `BagelForConditionalGeneration`, the registered class: config checks, then the build of the model |
| `config.py` | `BagelTextConfig`, read from `llm_config` |
| `model.py` | The language model, the LM head, the KV cache wiring and the weight loading |
| `weight_loaders.py` | The fused QKV bias loader and the loader of one MLP chunk |
| `linear_f32_out.py` | `linear_f32_out`: `x_t.T @ weight` with a float32 result (kernel or torch) |
| `kernels/linear_f32_out.py` | NKI kernel: dense projection with float32 PSUM accumulation and a float32 output |
| `mlp_f32.py` | `mlp_f32_out`: the SiLU-gated MLP on the nkilib CTE kernel with a float32 output |

`mlp_f32.py` is adapted from `mlp` in `vllm_neuron/functional/mlp.py` of vLLM
Neuron 0.32.0.1.3.0. `NF.mlp` sends a small token count (decode) to the TKG
kernel, which cannot give a float32 output with bf16 weights; `mlp_f32_out`
keeps the same nkilib kernel call, sends every call to the CTE kernel, and
covers only the form that this model uses (no norm, no bias, no quantization).

## Architecture

| Field | Value (BAGEL-7B-MoT) |
|-------|-------|
| Layers | 28 |
| Hidden size | 3584 |
| Intermediate size | 18944 (SwiGLU, `silu`) |
| Attention | GQA, 28 Q heads, 4 KV heads, head_dim 128, full causal attention |
| Bias | On Q, K and V; none on the output projection and the MLP |
| QK norm | Per-head RMSNorm on Q and K, before RoPE (`qk_norm: true`) |
| RoPE | Default, theta 1.0e6, no scaling |
| Vocabulary | 152064, separate `language_model.lm_head.weight` (not tied) |
| Dtype | BF16 |

The checkpoint holds the whole BAGEL model. Each text layer has the
understanding weights and the image generation weights (`*_moe_gen`, a
mixture of transformers). The checkpoint also holds the SigLIP vision tower
(`vit_model.*`), the connector, the vision position table, the VAE
(`encoder.*` and `decoder.*`) and the other image generation tensors. The
weight mappings read the 395 understanding tensors of the language model and
the LM head and nothing else.

## Numerics

The residual stream stays in float32 through all layers. The input norms read
the float32 residual and compute in float32; the kernels then read bf16
activations and bf16 weights. The attention output projection
(`linear_f32_out`), the MLP (`mlp_f32_out`) and the LM head (`linear_f32_out`)
return float32 sums, and the TP all-reduce and reduce-scatter run in float32.
The RoPE cos and sin tables are float32; the CPU computes them at the load,
and the forward pass gathers their rows by position.

## Kernel paths

- Prefill: all-gather from sequence parallelism, the fused QKV + bias + QK
  norm + RoPE kernel (`NF.qkv_proj`, on the activation that the float32 input
  norm gave), the KV cache write, attention, the output projection
  (`linear_f32_out`) and a float32 reduce-scatter. With segmented prefill on
  (`kv_segment_size` in the metadata), attention is `NF.segmented_attention`
  over the cached context of the earlier chunks and the current chunk.
  Otherwise it is `NF.flash_attention` over the current step, which is the
  whole prompt (see Limits).
- Decode: the fused attention block kernel (`NF.attention_decode`) with the
  QKV projection, the QKV bias, the QK norm before RoPE, RoPE, the in-place
  KV cache write and attention. Its output projection is an identity, so the
  kernel returns the bf16 attention output; then `linear_f32_out` and a
  float32 all-reduce. The model gives the kernel the bound 4D cache, the 2D
  block table and the `[B, S]` write slots.
- MLP: the intermediate shard of a rank (4736 columns at TP 4) is too wide
  for one call of the CTE kernel (at most 8 PSUM banks of 512 columns), so the
  model stores it as chunks of at most 4096 columns (2 chunks at TP 4) and
  adds the float32 results. Prefill normalizes on the sequence-parallel shard
  before the gather.
- LM head: `linear_f32_out` on the vocabulary shard of the rank.
- KV cache writes of the model (prefill) map the write slots through
  `paged_slot_indices` of `vllm_neuron.model.kv_cache`, so a padding slot (-1)
  writes the null block.
- The embedding and the sampler use the shared `vllm_neuron.nn` modules.

Each kernel uses its torch fallback when the kernel cannot run, for example
in CPU mode without the NKI simulator or with
`VLLM_NEURON_DISABLE_NKI_KERNELS=1`.

## Parallelism

- Tensor parallelism over the Q and KV heads, the MLP intermediate dimension
  and the vocabulary (embedding and LM head).
- Sequence parallelism of the prefill residual stream: a prefill step needs a
  token count that is larger than the TP degree and a multiple of it.
- With fewer KV heads than ranks, a group of ranks shares one KV head. The TP
  degree must divide the Q heads, the intermediate size and the vocabulary, and
  must divide the KV heads or be a multiple of them, so TP 1, 2 and 4 pass.
  TP 4 (7 Q heads and 1 KV head per rank) is the tested degree.

## Limits

The config and the factory refuse a configuration that the model cannot run,
rather than loading it and producing wrong output. They reject a model type
other than `bagel`, an `llm_config` without `qk_norm: true`, tied embeddings,
`use_sliding_window=True`, a `hidden_act` other than `silu`, a RoPE type other
than `default`, a checkpoint dtype other than BF16, a quantization other than
BF16, an `encoder_neuron_config`, and a TP degree that does not fit the heads
(see Parallelism). Without segmented prefill, the prefill attention sees only
the tokens of the current step, so the factory rejects `max_num_batched_tokens`
smaller than `max_model_len` in that case.

## Feature status

| Feature | Status |
|---|---|
| BF16 text generation | Supported; the integration test at TP 4 and LNC 1 on Trn2 with vLLM Neuron 0.32.0.1.3.0 is pending |
| One-step prefill (segmented prefill off) | Supported; used by the integration test (one 2,048-token prefill bucket); CPU: `test/unit/test_tiny_model_cpu.py` |
| Segmented prefill | Supported; CPU only (`test/unit/test_tiny_model_cpu.py`), untested on a device |
| Batch decode | Supported; used by the batch-4 integration case (decode bucket of 4 sequences); CPU: batch 2 in `test/unit/test_tiny_model_cpu.py` |
| Two short prompts (6 and 11 tokens) with 16 generated tokens, model length 2048 | Used by the integration test (logit validation) |
| Logit accuracy for longer contexts; model length beyond 2048 tokens (up to 32768) | Untested |
| On-device greedy sampling | Used by the integration test (`all_greedy`) |
| Chat requests (`/v1/chat/completions`, the checkpoint's chat template) | Untested on a device; the checkpoint expects `<\|im_start\|>` ... `<\|im_end\|>` turns, and plain prompts get a degenerate greedy continuation |
| Non-greedy on-device sampling, host sampling | Untested |
| Image input, image generation | Not implemented |
| Quantization, FP8 KV cache | Not implemented |
| Prefix caching, LoRA, speculative decoding | Untested |
