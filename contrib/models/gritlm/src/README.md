# GritLM (`GritLM`, text generation) on vLLM Neuron

This directory holds the `GritLM` implementation for the native route
(`neuron_native`, the default route of vLLM Neuron 0.32.0.1.3.0). The target
checkpoint is `parasail-ai/GritLM-7B-vllm` (architecture string `GritLM`,
`model_type: mistral`). The implementation serves text generation; the GritLM
embedding mode is not implemented, and the factory refuses `--runner pooling`.

## Architecture

| Field | Value |
|-------|-------|
| Layers | 32 |
| Hidden size | 4096 |
| Intermediate size | 14336 (SwiGLU, SiLU) |
| Attention | GQA, 32 Q heads, 8 KV heads, head_dim 128, no bias |
| Sliding window | 4096 tokens in every layer (`sliding_window` in `config.json`) |
| RoPE | Default ("rotate half"), theta 10000, no scaling |
| Normalization | RMSNorm, eps 1e-5, before attention and before the MLP, and a final norm |
| Vocabulary | 32000, untied `lm_head` |
| Max position embeddings | 32768 |
| Compute dtype | BF16 (the checkpoint stores BF16) |

GritLM-7B is a Mistral-7B decoder: in text generation it has the Llama decoder
layout and the Llama checkpoint tensor names
(`model.layers.N.self_attn.q_proj.weight` and so on). The one difference from
the Llama layout is the sliding window: the token at position `q` attends to
the keys at positions `q - 4095` to `q`. While every position is below 4096,
that is for a context of at most 4096 tokens, this is the same as full causal
attention. `model.py` runs full causal attention, and the factory refuses a
`max_model_len` above `sliding_window`, so the window never applies and the KV
spec declares full-attention layers.

`model.py` is adapted from the BF16 path of the plugin's Llama3 model
(`vllm_neuron/model/llama3/model.py` in vLLM Neuron 0.32.0.1.3.0), with the
classes renamed and these changes:

- **Default RoPE only.** The Llama 3.1 `llama3` frequency scaling is removed.
  `GritLMRotaryEmbedding` rejects any other RoPE type.
- **BF16 weights only.** The quantized attention and MLP variants and their
  scale loaders are removed, and `config.py` rejects a quantized checkpoint.
  The FP8 KV cache (the runtime `--kv-cache-dtype` option) is kept from the
  Llama code; it is not validated.
- **No LoRA and no split sampling.** The per-slot LoRA weights,
  `SupportsLoRA` and `SplitSamplingMixin` of the Llama3 model are removed.
- **Pad slots.** The prefill KV write maps pad slots (-1) to the null block
  through `paged_slot_indices` from `vllm_neuron.model.kv_cache`.
- **`checkpoint_mappings`.** The checkpoint key mapping of `load_weights` is a
  static method, so the tests check it against the checkpoint tensor names.

The copy is needed because a contrib model must not import another model's
package (`vllm_neuron.model.llama3`). The folder imports no model package;
it imports the plugin's shared modules (`vllm_neuron.functional`,
`vllm_neuron.nn`, `vllm_neuron.parallel`, `vllm_neuron.utils`,
`vllm_neuron.model.kv_cache`, `vllm_neuron.model.neuron_config` and the
speculative-decoding decorator in `vllm_neuron.vllm.spec_decode`) and vLLM.

## Files

| File | Purpose |
|---|---|
| `__init__.py` | Exports the factory `GritLMForCausalLM` and `GritLMConfig`. |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point: registers `GritLM` with vLLM's `ModelRegistry` (lazy string form). |
| `factory.py` | The class registered with vLLM. Builds `GritLMConfig` (which validates the checkpoint config), checks the engine settings (runner, `max_model_len` against the window, prefill chunking, TP size), then builds `model.GritLMForCausalLM`. |
| `config.py` | `GritLMConfig` dataclass. Reads the transformers `MistralConfig`, a dictionary or `config.json`, folds `rope_theta` / `rope_scaling` / `rope_parameters` into one `rope_parameters`, and rejects the options that `model.py` does not implement. |
| `model.py` | RMSNorm, RoPE, attention, MLP, decoder layer, backbone, LM head, KV spec, weight loading. |

## Kernel paths

| Phase | Component | API |
|---|---|---|
| Prefill | QKV projection and RoPE | `NF.qkv_proj` (fused RoPE; in segmented prefill it also writes the post-RoPE K/V into the cache) |
| Prefill | Attention | `NF.flash_attention`, or `NF.segmented_attention` for chunked prefill |
| Prefill | Output projection | `NF.o_proj` |
| Prefill and decode | MLP | `NF.mlp` (SiLU) |
| Decode | QKV, RoPE, cache update, attention and output projection | `NF.attention_decode` |

The tensor-parallel reductions (reduce-scatter after the prefill attention
and MLP, all-reduce after the decode attention and MLP) run in BF16, as in the
Llama3 model.

## Parallelism

Tensor parallelism shards the query heads, the KV heads, the MLP intermediate
dimension and the vocabulary. The factory requires a TP size that divides the
32 query heads and either divides the 8 KV heads or is a multiple of them
(TP 1, 2, 4, 8, 16 or 32). The integration test and the serve example use
TP 8 at LNC 1.

- At TP 8 each rank has 4 query heads and 1 KV head (no KV replication),
  1792 MLP columns and 4000 vocabulary rows.
- Prefill uses sequence parallelism: each rank holds `T / TP` of the tokens
  between the attention and MLP blocks, so the prefill bucket must divide by
  the TP size.
- Prefill attention is `NF.flash_attention` when the prompt fits in one step
  (`max_num_batched_tokens >= max_model_len`), and `NF.segmented_attention`
  over the paged cache with segmented prefill (`kv_segment_size_buckets`).
  The factory rejects `max_num_batched_tokens` below `max_model_len` without
  segmented prefill, because a single-step prefill attends only to the tokens
  of its own step.
- Decode uses the fused `NF.attention_decode` kernel with the in-kernel KV
  cache update, then a TP all-reduce.
- The embedding and the LM head are sharded on the vocabulary dimension.
- The data parallel (attention, MLP, embedding, LM head) and decode context
  parallel paths of the Llama3 code are kept, but not validated.

## Feature status

The statuses come from the code in this folder and from what the tests in
`test/` run on vLLM Neuron 0.32.0.1.3.0. "Device integration test" means that
`test/integration/test_model.py` runs the feature on Neuron (TP 8 at LNC 1, a
4096-token model length, the two short prompts of the test, 7 and 12 tokens,
16 validated tokens each, batch 1 and 4) and passed both of its assertions,
`result.passed` and the per-prompt FP32 checks. "Serve smoke" means that
the serve command of the model folder's `README.md` ran on Neuron and answered
the three short requests and the long-prompt request, whose outputs are not
checked against a reference. The results are in the Validation report of that
`README.md`.

| Feature | Status |
|---|---|
| Text generation, BF16 checkpoint and compute | Device integration test |
| TP 8, LNC 1, single node | Device integration test; serve smoke |
| TP 1, 2, 4, 16, 32 | Accepted head layouts, not validated on device. CPU mode covers TP 1 and TP 2 with a tiny random-weight model. |
| Single-step (flash-attention) prefill | Device integration test (each prompt prefills in one step of the 4096-token bucket); the long-prompt serve smoke prefills a 2,993-token prompt in one step, output not checked |
| Segmented (chunked) prefill | Untested on device. CPU mode covers a 600-token prompt in two chunks of at most 512 tokens with a tiny model. |
| Fused decode attention kernel | Device integration test (15 decode steps per prompt after the token from the prefill); the long-prompt serve smoke decodes 1,023 steps up to 4,017 positions, output not checked |
| On-device greedy sampling | Device integration test; serve smoke (`"all_greedy": true`) |
| Context of the two short prompts plus 16 generated tokens | Device integration test |
| Context beyond the tested prompts, up to 4096 tokens | Untested for logit accuracy. The long-prompt serve smoke (2,993 prompt and 1,024 generated tokens) checks only the token counts and the finish reason |
| Sliding-window attention (contexts above 4096 tokens) | Not implemented: the factory refuses a `max_model_len` above 4096 |
| Decode batch sizes 1 and 4 | Device integration test; other batch sizes untested in the logit test |
| Prefix caching | Untested (the tests and the serve example turn it off) |
| FP8 KV cache (`--kv-cache-dtype`) | Kept from the Llama3 code, untested |
| Data parallelism, decode context parallelism | Kept from the Llama3 code, untested |
| Speculative decoding | Code path kept from the Llama3 code, untested |
| Embedding (pooling) mode | Not implemented: the factory refuses `--runner pooling` |
| Attention or MLP bias, other RoPE types, activations other than SiLU | Rejected by `config.py` (the pinned checkpoint uses none of them) |
| Quantized checkpoints, non-BF16 checkpoints | Rejected by `config.py` (BF16 only) |
| LoRA, multimodal input | Not implemented |
| Trn3 | Untested |

## Tests

The tests are in the folder above this one:

- `test/unit/test_gritlm_config.py`: CPU-mode registration contract (vLLM
  0.32.0 has no `GritLM` class; the plugin entry point; vLLM's resolution of
  the pinned config to the factory as a text-generation model), the config
  parse and rejected options, the factory's engine checks (sliding window,
  pooling runner, prefill chunking, TP size), and the pinned revision.
- `test/unit/test_gritlm_weights.py`: the weight mapping of the 32-layer model
  against the tensor names of the transformers `MistralForCausalLM`, the TP 8
  parameter shapes and KV spec, and the TP 8 loaders against independent
  slices of random full-size tensors.
- `test/unit/test_gritlm_kv_write.py`: the prefill KV write with pad slots
  (-1) in the slot mapping.
- `test/unit/test_tiny_gritlm_e2e.py`: the whole vLLM pipeline in CPU mode at
  TP 2 and TP 1 on a random-weight tiny GritLM checkpoint, single-step and
  segmented prefill, against the HF `MistralForCausalLM`.
- `test/integration/test_model.py`: serves the model through vLLM on Neuron at
  TP 8 and LNC 1 with a 4096-token model length, and compares the raw logits
  of 16 generated tokens for two short prompts with a HuggingFace golden
  reference at batch 1 and batch 4. It asserts `result.passed` and the
  per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`.

All of them reach this directory through `test/_local_src.py`, which loads it
by file location under the module name `contrib_gritlm_src`.
