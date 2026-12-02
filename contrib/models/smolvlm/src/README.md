# SmolVLM text decoder (SmolVLM2-2.2B-Instruct) on vLLM Neuron

This directory holds the `SmolVLMForConditionalGeneration` implementation for
the native route (`neuron_native`, the default route of vLLM Neuron
0.32.0.1.3.0). The target checkpoint is
`HuggingFaceTB/SmolVLM2-2.2B-Instruct` (`model_type` `smolvlm`) at revision
`be92141c8d0ceb98596a923c308ac2bbb4a7c466`.

The implementation serves the Llama text decoder of the checkpoint with its
LM head, for text prompts only. The SigLIP vision encoder and the
pixel-shuffle connector are not implemented: the factory builds no encoder,
the weight load does not read the `model.vision_model.*` and
`model.connector.*` tensors, and the factory declares no multimodal support,
so vLLM serves the checkpoint as a text generation model.

| File | Contents |
|------|----------|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `SmolVLMForConditionalGeneration`, the registered class: config checks, then the model of `model.py` |
| `config.py` | `SmolVLMConfig` and `SmolVLMTextConfig`, parsed from the HF `text_config` |
| `model.py` | `SmolVLMTextForCausalLM`: the decoder, the LM head, the KV spec and the weight load |

## Architecture

| Field | Value |
|-------|-------|
| Layers | 24, full attention in every layer |
| Hidden size | 2048 |
| Intermediate size | 8192 (gated, SiLU) |
| Attention | Multi-head: 32 Q heads and 32 KV heads (the Llama defaults; the `text_config` sets neither), head_dim 64, no bias |
| RoPE | Default, theta 130000 |
| Normalization | RMSNorm, eps 1e-5, two per layer and a final norm |
| Vocabulary | 49280, separate LM head (`tie_word_embeddings` false) |
| Positions | 8192 (`max_position_embeddings`) |
| Checkpoint dtype | FP32; served in BF16 |

The checkpoint stores separate `q_proj`, `k_proj` and `v_proj` weights. The
weight loaders fuse them into one `qkv_proj_weight` per rank and transpose each
projection to `[in_features, out_features]`. The weight load casts each FP32
checkpoint tensor to BF16.

The KV cache helpers come from the plugin's shared `vllm_neuron.model.kv_cache`
module: `paged_slot_indices` for the prefill KV write (it sends the `-1`
padding slots to the null block), and `build_per_head_block_table` and
`build_per_head_slot_mapping` for the decode kernel. The RoPE config of
transformers 5 (`rope_parameters`) is read through
`vllm_neuron.model.config_utils.hoist_rope_parameters`. Nothing is copied from
another model package or from the plugin.

## Parallelism

Tensor parallelism shards the heads, the MLP intermediate dimension and the
vocabulary. The TP degree must divide the 32 heads, the intermediate size of
8192 and the vocabulary of 49280. At TP 16 each rank has 2 Q heads and 2 KV
heads.

- Prefill uses sequence parallelism: each rank holds `T / TP` of the tokens.
  The prompt bucket must be larger than TP and divisible by it.
- Decode uses the fused attention block kernel (`NF.attention_decode`) and an
  all-reduce. With more than one KV head per rank (TP 16 and lower) the
  cache stays 4D, and the decode path passes the kernel a per-head block
  table and a per-head slot mapping. With one KV head per rank (TP 32) the
  cache is passed as a 3D view with a 2D block table.
- The embedding and the LM head are sharded on the vocabulary dimension.
- The decode graph compiles at `-O3` (`compiler_args_for`). Prefill keeps the
  base optimization level.

The tested setup is TP 16 at LNC 1, the default LNC of vLLM Neuron
0.32.0.1.3.0: 16 of the 128 logical NeuronCores of a `trn2.48xlarge`, with
12 GiB of HBM per rank. In the validation run each worker logged 0.21 GiB of
BF16 model weights.

## Prefill attention

`SmolVLMTextAttention.forward_prefill` writes the new K/V of the step to the
paged cache and has two attention branches. The plugin picks one per prefill
step through the `kv_segment_size` it puts in the attention metadata:

- **Full prefill** (`kv_segment_size` 0): `NF.flash_attention` over the new
  tokens of the step. The plugin uses it when segmented prefill is off. The
  tested configuration (`max_model_len` and `max_num_batched_tokens` both
  2048) uses it for every prefill step.
- **Segmented prefill** (`kv_segment_size` > 0): `NF.segmented_attention`
  reads the prior and the new K/V back through the block table. The plugin
  uses it when `kv_segment_size_buckets` is set, or by default when
  `max_num_batched_tokens` is below `max_model_len` and is a supported
  segment size (512, 1024, 2048, 4096 or 8192). No test in this folder runs it.

The full-prefill branch reads no prior K/V. So the factory rejects a
configuration in which a prompt can prefill in more than one step while
segmented prefill is off: `max_num_batched_tokens` below `max_model_len`
without segmented prefill. The plugin's model runner rejects prefix caching
without segmented prefill itself.

## Feature status

"Exercised" means that the device integration test
(`test/integration/test_model.py`: vLLM Neuron 0.32.0.1.3.0, `trn2.48xlarge`,
TP 16, LNC 1, batch 1 and 4, a 2048-token model length, two one-sentence
prompts) runs the path; its results are in the validation report of the
model folder's `README.md`. The same run also served the model with the
Usage command, for three short prompts and one 1,450-token prompt with 512
generated tokens; those serve smokes check that every token is returned, not
the logits. "CPU-tested"
means that a CPU-mode test in `test/unit/` covers it. "Implemented, not
covered" means that the code path is here but no test covers it. "Not
supported" means that the factory or the code refuses it, or that the code is
not in this folder.

| Feature | Status |
|---|---|
| Text prompts, BF16 served dtype (FP32 checkpoint) | Exercised; CPU-tested |
| TP 16, single node, LNC 1 | Exercised (batch 1 and 4) |
| More than one KV head per rank (the TP 16 decode branch) | Exercised (TP 16); CPU-tested at TP 2 with a tiny model that has 4 KV heads (2 per rank, NKI simulator) |
| One KV head per rank (TP 32) | Implemented, not covered |
| Other TP degrees | Implemented, not covered: only the TP 16 head split is CPU-tested |
| Context length | Exercised at a 2048-token model length with two one-sentence prompts (6 and 11 tokens) and the logits of their first 16 generated tokens. The long-prompt serve smoke runs a 1,450-token prompt and 512 generated tokens (1,962 tokens in all) with no logit check. Accuracy past the short prompts, and model lengths above 2048 (up to the checkpoint's 8192 positions), are untested |
| Full prefill (`NF.flash_attention`), one step per prompt | Exercised; CPU-tested (the tiny end-to-end test) |
| Padding slots (`-1`) in the prefill KV write | Exercised (6- and 11-token prompts in the 2,048-token prefill bucket); CPU-tested (the tiny end-to-end test pads a 60-token prompt to its 128-token bucket) |
| Segmented prefill (a token budget below the model length) | Implemented, not covered |
| Chunked prefill without segmented prefill | Not supported (the factory rejects it) |
| Fused decode attention kernel | Exercised (16 tokens after prompts of 6 and 11 tokens, at a 2048-token model length); CPU-tested. The long-prompt serve smoke decodes 512 tokens after a 1,450-token prompt, with no logit check |
| Prefix caching | Not covered: every test disables prefix caching. The plugin allows it only with segmented prefill |
| On-device greedy sampling | Exercised; CPU-tested |
| Image input (vision encoder, connector) | Not supported (not implemented in this folder) |
| Non-default RoPE, attention or MLP bias, an activation other than SiLU | Not supported (the config rejects them) |
| Served dtype other than BF16, quantization | Not supported (the factory rejects them) |
| FP8 KV cache, speculative decoding | Not tested |
| Trn3 | Not tested |
