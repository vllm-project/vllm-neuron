# NV-Embed-v2 on vLLM Neuron

This directory holds the `NVEmbedModel` implementation for the pooling runner.
The target checkpoint is `nvidia/NV-Embed-v2` (revision
`3fa59658547db50a1e8e3346cf057fd0c77ed6ef`). The model returns one
L2-normalized vector of 4096 values for each input. It does not generate
tokens.

## Architecture

| Parameter | Value |
|-----------|-------|
| Backbone | Bidirectional Mistral (no causal mask) |
| hidden_size | 4096 |
| intermediate_size | 14336 (SiLU gated MLP) |
| num_hidden_layers | 32 |
| num_attention_heads / num_key_value_heads | 32 / 8 (head_dim 128) |
| Normalization | RMSNorm (eps 1e-5) |
| Position embedding | Default RoPE (theta 10000) |
| Latent head | 1 cross-attention block (8 heads, head dimension 4096, 512 latents) and 1 GEGLU feed forward (4 x 4096), each with a LayerNorm and a residual |
| Pooling | Mean over every token, then L2 normalization |
| Vocabulary | 32000, no LM head |
| Weight dtype | float16 |

`config.json` sets `sliding_window: 4096` in `text_config`. The HF backbone
does not apply it (its attention mask is a padding mask only), and neither does
this model: every token of a prompt attends to every real token of the prompt.

## Files

- `factory.py`: `NVEmbedModel`, the registered class. It validates the HF
  config and the engine settings and builds the implementation.
- `config.py`: `NVEmbedConfig`, which flattens `text_config` and
  `latent_attention_config` into one dataclass.
- `model.py`: the backbone, the latent head, the weight loaders and the
  pooling model.
- `latent_attention.py`: the two latent cross attention calls. Each one runs
  its NKI kernel when the shapes and dtypes allow it, and its torch reference
  otherwise.
- `kernels/latent_attn.py`: the NKI kernels of the latent head (partial scores,
  and a fused softmax with the value product) and their torch references.
- `plugin.py`: the `vllm.general_plugins` entry point that `pyproject.toml`
  installs.

## Forward path

vLLM Neuron runs one prefill per step and pads it to a prefill bucket. The
model runs:

- the token embedding with sequence parallelism (each rank holds `T/TP`
  tokens);
- for each layer: an all-gather, the fused RMSNorm, QKV projection and RoPE
  (`NF.qkv_proj`), the KV cache write, `NF.flash_attention` with
  `causal_mask=False` and key bounds `[0, n_real)` that remove the bucket pad
  tokens, the O projection (`NF.o_proj`) and a reduce-scatter; then the fused
  RMSNorm and MLP (`NF.mlp`) with the same all-gather and reduce-scatter;
- the final RMSNorm and an all-gather of the `[T, 4096]` hidden states;
- the latent head on the full token set (below);
- the vLLM MEAN pooler over the real tokens of the prompt and the L2
  normalization.

The runner gives each pad token the last real position, so the real length of
the prompt is `max(positions) + 1`. A step that the runner classifies as decode
holds 1-token inputs only; each token then attends to itself, and the step
keeps the full token set on each rank.

The KV cache write maps the pad slots (-1) to the null block through
`paged_slot_indices`. The model never reads the cache back, because each prompt
runs in one prefill; it reports a KV spec because the runner allocates and
binds a cache for every model.

### Latent head

The keys and values of the cross attention come from the 512 learned latents
only, so they do not depend on the input. The weight load computes them once in
float32 (`k = LN_ctx(latents) @ W_k^T`, `v = LN_ctx(latents) @ W_v^T`) and
keeps them as constant `latent_k_t` and `latent_v` tensors. At run time:

1. the fused LayerNorm and query projection (`NF.qkv_proj` with
   `NormType.LAYER_NORM` and the bias);
2. `latent_attn_scores`: the partial float32 scores `q @ k^T` of the local
   slice of the head dimension, then an all-reduce over the TP group;
3. `latent_attn_softmax_pv`: `softmax(scale * scores) @ v` over the latents,
   for the local slice of `v`;
4. the output projection (`NF.o_proj`), an all-reduce and the residual;
5. the fused LayerNorm and GEGLU feed forward (`NF.mlp` with `ActFnType.GELU`
   and the biases; the first half of `net.0` is the up projection and the
   second half is the gate), an all-reduce, the down bias and the residual.

The scores kernel needs a head slice, a token count and a latent count that
are multiples of 128, and at most 512 latents. The softmax kernel needs a token
count and a latent count that are multiples of 128, at most 512 latents, and a
head slice of at most 512. Other shapes take the torch path. Both kernels shard
the 8 heads across the logical NeuronCores of the launch grid, which is the LNC
degree of the process.

## Parallelism

Tensor parallelism shards the backbone heads, the MLP intermediate dimension,
the vocabulary of the embedding, the head dimension of each latent head and the
GEGLU intermediate dimension. The tested degree is TP 8: 4 Q heads and 1 KV
head per rank in the backbone, a 512-wide slice of each of the 8 latent heads,
and 2048 GEGLU channels per rank. The factory requires the TP degree to divide
32, 14336, 4096 and 16384, to be a multiple or a divisor of the 8 KV heads, and
to give a latent head slice of at most 128 or a multiple of 128.

## Feature status

| Feature | Status |
|---|---|
| Prefill in a padded bucket, inputs of 8 and 13 tokens | Device results pending (1,024-token bucket, TP 8, LNC 1); covered by the tiny CPU tests (128-token bucket, inputs of 1 to 128 tokens) |
| Latent attention NKI kernels | Covered by the NKI CPU simulator tests (TP 8 slice shape with fewer heads and tokens); device results pending |
| Inputs longer than 13 tokens on device | Untested |
| Decode-classified step of 1-token inputs | Covered by the tiny CPU tests only |
| TP degrees other than 8 | Untested on device; the tiny CPU tests run the forward at TP 1 and TP 2 and the weight load at TP 2 and TP 4 |
| Prefix caching, chunked prefill | Rejected by the factory (the backbone is bidirectional) |
| Quantization, FP8 KV cache | Rejected by the code |
| Instruction masking of the HF `encode()` | Not implemented (see the model README) |

## Unsupported configurations

The factory and the model reject: chunked prefill, prefix caching, a
quantization setting, a `--dtype` other than the checkpoint dtype, an FP8 KV
cache, a RoPE scaling, a backbone activation other than SiLU, a latent head
whose `latent_dim` or `hidden_dim` differs from `hidden_size`, a TP degree that
does not shard the model (see Parallelism), and the generate runner (the model
needs a pooler config).
