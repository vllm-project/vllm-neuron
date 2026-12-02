# Ovis2 text decoder (Ovis2-1B) on vLLM Neuron

This directory holds the implementation of the `Ovis` architecture for the
native route (`neuron_native`, the default route of vLLM Neuron
0.32.0.1.3.0). The target checkpoint is `AIDC-AI/Ovis2-1B`. The folder
implements the **text decoder only**: the Qwen2 model under `llm.*` in the
checkpoint and its LM head. The visual tokenizer (the AIMv2 backbone, the
visual head and the visual embedding table `vte`) is not implemented, so the
model takes text in and gives text out.

## Architecture

| Field | Value |
|-------|-------|
| Layers | 24 |
| Hidden size | 896 (padded to 1024 at the kernel inputs) |
| Intermediate size | 4864 (SwiGLU) |
| Attention | GQA, 14 Q heads, 2 KV heads, head_dim 64 |
| Attention bias | Q, K and V have a bias; the output projection has none |
| RoPE | Default (rotate half), theta 1,000,000, no scaling |
| Normalization | RMSNorm, eps 1e-6, variance in FP32 |
| Sliding window | None (`use_sliding_window` is false) |
| Vocabulary | 151936 model ids (the tokenizer has 151643 base tokens), LM head tied to the embedding |
| Max position embeddings | 32768 |
| Compute dtype | BF16 (the checkpoint stores BF16) |

The decoder is a Qwen2 decoder. Two things are specific to Ovis2-1B, and both
are handled in this folder:

- **Checkpoint layout.** The decoder config is `llm_config` in `config.json`
  (vLLM's `OvisConfig` exposes it as `text_config`), and the decoder tensors
  are under `llm.model.*`. `config.text_config_of` reads either form. The
  checkpoint also stores `llm.lm_head.weight`; the config ties the head to
  the embedding, so the head loads from `llm.model.embed_tokens.weight`.
  The load reads no `visual_tokenizer.*` or `vte.*` tensor.
- **Padded hidden size.** The hidden size (896) is not a multiple of 128,
  which the NKI QKV, decode attention and MLP kernels need. The residual
  stream keeps 896. Each kernel input is padded with zeros to 1024
  (`padded_hidden_size`, the next multiple of 256), and each kernel output is
  sliced back to 896. The padded weight rows and columns are zero. Both
  RMSNorms of a layer run in torch on the 896 columns, before the padding.
  The input norm is not fused into the QKV kernels: vLLM Neuron's Qwen3 BF16
  model keeps it out of its decode kernel, because the fused norm perturbs
  the BF16 decode logits.

## Files

| File | Purpose |
|---|---|
| `__init__.py` | Exports the factory `Ovis` and `OvisTextConfig`. |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point. |
| `factory.py` | The class registered with vLLM. Validates the config (quantization, encoder config, chunked prefill), then builds `model.OvisTextForCausalLM`. |
| `config.py` | `OvisTextConfig` dataclass parsed from the decoder config, and the tensor parallel size check. It reads `rope_parameters` of transformers 5 through `hoist_rope_parameters` from `vllm_neuron.model.config_utils`. |
| `model.py` | RMSNorm, RoPE, attention, MLP, decoder layer, backbone, LM head, KV spec, the QKV bias loader and weight loading. |

The code in `src/` imports only the shared building blocks of vLLM Neuron
(`vllm_neuron.functional`, `vllm_neuron.nn`, `vllm_neuron.model.kv_cache`,
`vllm_neuron.model.config_utils`, `vllm_neuron.model.neuron_config`,
`vllm_neuron.parallel`, and the checkpoint and weight-loader utilities) and
vLLM's public APIs. It copies no plugin module.

## Parallelism

Tensor parallelism shards the query heads, the MLP intermediate dimension and
the vocabulary.

- At TP 2 each rank has 7 query heads and 1 KV head. `config.check_tp_degree`
  stops the build when the TP size does not split the query heads, the KV
  heads (or a whole multiple of them), the MLP size or the vocabulary evenly.
  For Ovis2-1B it accepts TP 1 and 2.
- Prefill uses sequence parallelism: each rank holds `T / TP` of the tokens,
  so the prefill bucket must be larger than TP and divisible by it. The model
  raises a clear error otherwise.
- Without a KV segment size (`max_num_batched_tokens >= max_model_len`),
  prefill attention is `NF.flash_attention` over the tokens of the step. The
  factory rejects a `max_num_batched_tokens` below `max_model_len` without
  `kv_segment_size_buckets`, because a prefill chunk would then not attend to
  the earlier chunks of its prompt.
- With a KV segment size (segmented prefill), prefill attention is
  `NF.segmented_attention` over the paged cache, so every chunk after the
  first attends to the K/V of the earlier chunks.
- Prefill writes K/V into the paged cache itself. Pad tokens have the slot -1,
  and `paged_slot_indices` from `vllm_neuron.model.kv_cache` sends them to the
  null block.
- Decode uses the fused `NF.attention_decode` kernel with the QKV bias and the
  in-kernel KV cache update (`build_per_head_slot_mapping` and
  `build_per_head_block_table` from `vllm_neuron.model.kv_cache`), then a TP
  all-reduce.
- The embedding and the LM head are sharded on the vocabulary dimension.

## Feature status

Device results for vLLM Neuron 0.32.0.1.3.0 are pending. The rows below say
which test covers each path; the validation report in the folder's
`README.md` records which of those runs passed.

| Feature | Status |
|---|---|
| BF16 checkpoint and compute | Integration test (TP 2, LNC 1) |
| TP 2 | Integration test (single node, LNC 1) |
| TP 1 | Implemented, not run on device |
| Short text prompts at a 2048-token model length | Integration test (prompts of 6 and 11 tokens plus 16 generated tokens) |
| Longer prompts, model lengths above 2048 (up to 32768) | Implemented, untested |
| One-step flash-attention prefill | Integration test |
| Segmented (chunked) prefill | Implemented; CPU unit test on a tiny random-weight model only, not run on device |
| Fused decode attention kernel with QKV bias | Integration test |
| On-device greedy sampling | Integration test |
| Batch 4 decode | Integration test (`[4-2048]`) |
| Prefix caching | Not tested (every test disables it) |
| Image input (visual tokenizer) | Not implemented |
| `rope_scaling` other than default, sliding window | Rejected by the config |
| Decoders other than Qwen2, activations other than SiLU | Rejected by the config |
| Quantization other than BF16, `encoder_neuron_config` | Rejected by the factory |
| LoRA, pipeline parallelism, pooling | Not implemented |
| Trn3 | Not tested |

## Tests

The tests are in the folder above this one:

- `test/unit/test_registration.py`: the registration contract and vLLM's view
  of the factory.
- `test/unit/test_config.py`: config parse, config and factory rejections,
  the TP size check and the pinned revision.
- `test/unit/test_weight_mapping.py`: the weight mappings against the pinned
  checkpoint's tensor names and shapes.
- `test/unit/test_tiny_model_cpu.py`: a tiny random-weight model at TP 2 on
  2 CPU ranks against HF Qwen2 (padded prefill with slot -1, segmented
  prefill, batch-2 decode).
- `test/integration/test_model.py`: serves the model through vLLM on Neuron at
  TP 2 and compares the raw logits with a HuggingFace golden reference.

All of them reach this directory through `test/_local_src.py`, which loads it
by file location under the module name `contrib_ovis_src`.
