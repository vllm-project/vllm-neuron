# Gemma3 text (rnj-1-instruct) on vLLM Neuron

This directory holds the `Gemma3ForCausalLM` implementation for the native
route (`neuron_native`, the default route of vLLM Neuron 0.32.0.1.3.0). The
target checkpoint is `EssentialAI/rnj-1-instruct` (`model_type`
`gemma3_text`). The model is text only.

## Architecture

| Field | Value |
|-------|-------|
| Layers | 32, full attention in every layer |
| Hidden size | 4096 |
| Intermediate size | 16384 (gated, `gelu_pytorch_tanh`) |
| Attention | GQA, 32 Q heads, 8 KV heads, head_dim 128 |
| Softmax scale | `query_pre_attn_scalar ** -0.5` = `128 ** -0.5` |
| QK-norm | Per-head RMSNorm on Q and K, before RoPE |
| RoPE | YaRN, theta 10000, factor 4, original context 8192, beta_fast 64 |
| Normalization | Gemma RMSNorm (`norm(x) * (1 + w)` in FP32), eps 1e-6, four per layer |
| Embedding | Scaled by `sqrt(hidden_size)` = 64 |
| Logits | Final soft cap `tanh(x / 30) * 30` |
| Vocabulary | 128256, LM head tied to the embedding |
| Positions | 32768 (`max_position_embeddings`) |
| Checkpoint dtype | FP32; served in BF16 |

What differs from the plugin's Qwen3 dense model
(`vllm_neuron/model/qwen3/model.py`), which this implementation is adapted
from:

- Every RMSNorm multiplies by `1 + w` (the checkpoint stores zero-centered
  weights). The torch norms do it in FP32; the NKI kernels (the QK-norm in
  the QKV and decode-attention kernels) get the gamma `1 + w` in BF16.
- Each decoder layer has four norms. `post_attention_layernorm` and
  `post_feedforward_layernorm` apply to the sublayer output, before the
  residual add.
- The token embeddings are multiplied by `sqrt(hidden_size)`, rounded to BF16
  once, as the HF scaled embedding does.
- The MLP activation is the tanh approximation of GELU
  (`ActFnType.GELU_Tanh_Approx`).
- YaRN RoPE. The table is built on the CPU in FP32 from the same formula as
  transformers `_compute_yarn_parameters`, and cos/sin include the YaRN
  attention factor (`0.1 * ln(4) + 1`). The checkpoint's `attn_factor` key is
  not a key transformers reads, so it is ignored here too.
- The logits get the final soft cap, on the vocabulary-sharded logits before
  sampling and before the logit gather.
- The LM head is a separate vocabulary-sharded parameter that the weight load
  fills from `model.embed_tokens.weight`.
- The weight load casts each FP32 checkpoint tensor to the served dtype.

The checkpoint stores separate `q_proj`, `k_proj` and `v_proj` weights. The
weight loaders fuse them into one `qkv_proj_weight` per rank and transpose each
projection to `[in_features, out_features]`.

The checkpoint's `config.json` has `layer_type` (singular). transformers
ignores that key and derives `layer_types` from `sliding_window_pattern`,
which is 1, so every layer is a full-attention layer; `src/config.py` follows
the same order. The `sliding_window` of 32768 in the same file therefore
applies to no layer.

The KV cache helpers come from the plugin's shared `vllm_neuron.model.kv_cache`
module: `paged_slot_indices` for every KV write that this folder does, and
`scatter_new_kv` for the decode KV write with more than one KV head per rank.

## Parallelism

Tensor parallelism shards the heads, the MLP intermediate dimension and the
vocabulary. With 8 KV heads, TP 8 gives each rank one KV head, TP 4 gives each
rank two, and TP 16 gives each rank one KV head that two ranks share
(`num_kv_replicas` 2).

- Prefill uses sequence parallelism: each rank holds `T / TP` of the tokens.
  The prompt bucket must be larger than TP and divisible by it.
- Decode uses the fused attention block kernel and an all-reduce. With one KV
  head per rank (TP 8 and TP 16) the cache is passed as a 3D cache with a 2D
  block table, and the decode path writes the new K/V itself. With more than
  one KV head per rank (TP 1, 2, 4) the cache stays 4D, the decode attention
  function builds the per-head block table of the kernel from vLLM's 2D table,
  and `scatter_new_kv` writes the new K/V.
- The embedding and the LM head are sharded on the vocabulary dimension.

The tested setup is TP 8 at LNC 1, the default LNC of vLLM Neuron
0.32.0.1.3.0: 8 of the 128 logical NeuronCores of a `trn2.48xlarge`, with
12 GiB of HBM per rank. In the device run each worker logged 2.06 GiB of
model weights.

## Prefill attention

`Gemma3Attention.forward_prefill` has two attention branches. The plugin picks
one per prefill step through the `kv_segment_size` it puts in the attention
metadata:

- **Full prefill** (`kv_segment_size` 0): `NF.flash_attention` over the new
  tokens of the step. The plugin uses it when segmented prefill is off: when
  `kv_segment_size_buckets` is not set and `max_num_batched_tokens` is at
  least `max_model_len` or is not a supported segment size (512, 1024, 2048,
  4096 or 8192), or with an FP8 KV cache without `fp8_packed_kv`. The tested
  configuration (`max_model_len` and `max_num_batched_tokens` both 2048)
  uses it for every prefill step.
- **Segmented prefill** (`kv_segment_size` > 0): the step writes its K/V to
  the paged cache first, then `NF.segmented_attention` reads the prior and
  the new K/V back through the block table, in segments of `kv_segment_size`
  tokens. The plugin uses it when `kv_segment_size_buckets` is set, or by
  default when `max_num_batched_tokens` is below `max_model_len` and is a
  supported segment size. The device test does not run it.

The full-prefill branch reads no prior K/V. So the factory rejects a
configuration in which a prompt can prefill in more than one step while
segmented prefill is off: `max_num_batched_tokens` below `max_model_len`
without segmented prefill. The plugin's model runner rejects prefix caching
without segmented prefill itself.

## Feature status

"Exercised" means that the device run in the validation report of the model
folder's `README.md` (vLLM Neuron 0.32.0.1.3.0, `trn2.48xlarge`, TP 8, LNC 1,
a 2048-token model length) runs the path: the integration test
(`test/integration/test_model.py`: batch 1 and 4, two short prompts of 7 and
12 tokens, logits of 16 generated tokens each), or the `vllm serve` smoke
(three short prompts, and one 1,454-token prompt with 512 generated tokens
that is checked for its lengths and finish reason only). "CPU-tested" means
that a CPU-mode test in `test/unit/` covers it. "Implemented, not covered"
means that the code path is here but no test covers it. "Not supported" means
that the factory or the code refuses it.

| Feature | Status |
|---|---|
| BF16 served dtype (FP32 checkpoint) | Exercised; CPU-tested |
| TP 8, single node, LNC 1 | Exercised (batch 1 and 4) |
| TP 16 | Implemented, not covered: only the head split is CPU-tested |
| One KV head per rank (the TP 8 and TP 16 decode branch) | Exercised (TP 8); CPU-tested at TP 2 with a tiny model that has 2 KV heads |
| More than one KV head per rank (the TP 1, 2 and 4 decode branch) | CPU-tested at TP 1 with the same tiny model (2 KV heads on the rank, NKI simulator), and the TP 4 head split; not run on device |
| Context length | Logit-validated at a 2048-token model length with two short prompts (7 and 12 tokens) and the logits of their first 16 generated tokens, sequences of at most 28 tokens. The long-prompt serve smoke runs 1,966 of the 2,048 positions (1,454 prompt and 512 generated tokens) without a reference comparison. Logit accuracy for longer prompts, and model lengths above 2048 (up to the checkpoint's 32768 positions), are untested |
| YaRN RoPE | Logit-validated at the positions of the short prompts (below 28); the long-prompt serve smoke reaches 1,966 positions without a reference comparison; the RoPE table is CPU-tested against HF at positions up to 32767. Positions past the 8192-position `original_max_position_embeddings` are untested on device |
| Full prefill (`NF.flash_attention`), one step per prompt | Exercised (logit-validated with prompts of 7 and 12 tokens; a 1,454-token prompt in the long-prompt serve smoke); CPU-tested (the tiny end-to-end test, and the component test against segmented prefill) |
| Segmented prefill (a token budget below the model length) | CPU-tested (two 512-token steps, the second with prior KV, the torch reference of the attention kernel); not run on device |
| Padding slots (`-1`) in the prefill KV write | CPU-tested (the second segmented step above is padded) |
| Chunked prefill without segmented prefill | Not supported (the factory rejects it) |
| Fused decode attention kernel | Exercised (logit-validated for the 16 generated tokens of each short prompt; 512 decode steps after the 1,454-token prompt of the long-prompt serve smoke, without a reference comparison) |
| Prefix caching | Not covered: every test disables prefix caching. The plugin allows it only with segmented prefill |
| On-device greedy sampling | Exercised; CPU-tested |
| Plugin entry point (`pip install -e`) | Exercised by the `vllm serve` smoke (the server log names `gemma3_neuron.model`); CPU-tested |
| Sliding-window layers | Not supported (the factory rejects any `sliding_attention` layer) |
| Attention logit soft cap | Not supported (the factory rejects `attn_logit_softcapping`) |
| Attention bias, other activations | Not supported |
| FP8 KV cache | Code path present (scales from the checkpoint or 1.0); not tested |
| Quantized weights | Not supported |
| Speculative decoding | Code path present (`rejection_sampler`); not tested |
| Multimodal Gemma 3 (`Gemma3ForConditionalGeneration`) | Not implemented |
| Trn3 | Not tested |
