# OLMo (OLMo-1B-hf) on vLLM Neuron

This directory holds the `OlmoForCausalLM` implementation for the native
route (`neuron_native`). The target checkpoint is `allenai/OLMo-1B-hf`, the
original OLMo in the transformers format (not OLMo 2, which is the separate
`Olmo2ForCausalLM` architecture). The model is text only.

## Architecture

| Field | Value |
|-------|-------|
| Layers | 16 |
| Hidden size | 2048 |
| Intermediate size | 8192 (SwiGLU, SiLU) |
| Attention | MHA, 16 Q heads, 16 KV heads, head_dim 128, no bias |
| RoPE | Standard (rotate-half), theta 10000, no scaling |
| Normalization | Non-parametric LayerNorm, eps 1e-5 |
| Vocabulary | 50304 rows (the tokenizer has 50280 tokens), tied `lm_head` |
| Context | 2048 (`max_position_embeddings`) |
| Compute dtype | BF16 (the checkpoint stores FP32) |

OLMo is a Llama-style decoder. It differs from Llama in these places, and all
of them are in this folder:

- Every norm (before attention, before the MLP and the final norm) is a
  LayerNorm with **no weight and no bias**: it subtracts the mean and divides
  by the standard deviation, in FP32. The checkpoint has no norm tensors.
- HF OLMo keeps the RoPE cos/sin in FP32, rotates the BF16 q and k in FP32,
  and rounds the result to BF16 one time. Prefill and decode both do the same
  calculation (`apply_rotary_pos_emb` in `model.py`).
- The embeddings are tied. The checkpoint has no `lm_head.weight`; the loader
  reads `model.embed_tokens.weight` for the LM head.
- The HF config can clamp Q/K/V (`clip_qkv`). This checkpoint sets it to
  `null`; a checkpoint with a value is rejected at construction, because the
  fused decode kernel has no clamp step.

The checkpoint stores separate `q_proj`, `k_proj` and `v_proj` weights. The
weight loaders fuse them into one `qkv_proj_weight` per rank and transpose each
projection to `[in_features, out_features]`. Each weight is cast once from FP32
to BF16 at load.

## Files

| File | Contents |
|---|---|
| `config.py` | `OlmoConfig`, parsed from the HF config with `hoist_rope_parameters` from `vllm_neuron.model.config_utils` |
| `factory.py` | The registered `OlmoForCausalLM`: config checks, engine checks, model selection |
| `model.py` | The model: LayerNorm, RoPE, attention, MLP, KV cache spec and binding, weight loading |
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |

The model imports the shared helpers that vLLM Neuron 0.32.0.1.3.0 ships
(`paged_slot_indices`, `KVSpec` and `LayerSpec` from
`vllm_neuron.model.kv_cache`). It copies no plugin code.

## Parallelism

Tensor parallelism shards the heads, the MLP intermediate dimension and the
vocabulary. The model requires `num_attention_heads % TP == 0` with an **even**
head count per rank, so with 16 heads the legal sizes are TP 1, 2, 4 and 8.
TP 3 and TP 16 (one head per rank) are rejected at construction. The
integration test runs TP 8 (2 Q heads and 2 KV heads per rank) at LNC 1.

- Prefill uses sequence parallelism: each rank holds `T / TP` of the tokens.
  The prompt length (after bucketing) must be larger than TP and divisible by
  it. The prefill KV write maps a padding slot (`-1`) to the null block with
  `paged_slot_indices`.
- Decode computes Q/K/V with `NF.qkv_proj` and applies the FP32 RoPE of the
  prefill path. Then the fused attention kernel (`NF.attention_decode`) gets
  `[q, k, v]` as its input with a 0/1 selection matrix as `W_qkv` and no
  cos/sin, and does the attention, the output projection and the KV-cache
  write; an all-reduce follows. The kernel's own RoPE would round cos/sin and
  the rotation to BF16. The model passes the shared 2D block table and the
  shared write slots. A rank holds more than one KV head, so for the NKI
  kernel `NF.attention_decode` builds the per-head block table and the
  per-head write slots itself; the torch fallback uses the shared forms.
- The embedding and the LM head are sharded on the vocabulary dimension.

## Engine checks

The factory reads vLLM's engine config when the engine builds the model:

- Without segmented prefill, the prefill path attends only to the tokens of
  the current step. The factory therefore rejects `max_num_batched_tokens`
  below `max_model_len` unless segmented prefill is on (a supported segment
  size, or `kv_segment_size_buckets` in `neuron_config`).
- The model has no KV cache scales, so the factory rejects an FP8 KV cache.

## Feature status

"Covered by CPU tests" means a test in `test/unit/` exercises the path.
"Integration test (device)" means `test/integration/test_model.py` exercises
it; both of its cases passed on one trn2.48xlarge with vLLM Neuron
0.32.0.1.3.0 at TP 8 and LNC 1 (the validation report in the model README has
the results). "Serve smoke (device)" means the `vllm serve` requests of that
report exercise it: they check that each output is not empty and, for the long
prompt, the prompt and completion lengths; they compare no logits.
"Implemented, untested" means the code path is here but no test covers it.
"Not supported" means the code refuses it.

| Feature | Status |
|---|---|
| BF16 compute from the FP32 checkpoint | Covered by CPU tests (tiny model, TP 2); integration test (device); serve smoke (device) |
| TP 8, single node, LNC 1 | Integration test (device); serve smoke (device) |
| TP 1, 2, 4 | TP 2 covered by CPU tests; TP 1 and 4 implemented, untested |
| Prefill (flash attention, sequence parallel) | Covered by CPU tests (tiny model, TP 2); integration test (device), prompts of 6 and 11 tokens in the 2,048-token prefill bucket |
| Prefill KV write with padding slots | Covered by CPU tests (`test_prefill_kv_write_pad_slot`, tiny model) |
| Fused decode attention kernel, more than one KV head per rank | Covered by CPU tests (NKI simulator and torch fallback, tiny model); integration test (device), 2 KV heads per rank at TP 8 |
| Prompts of 6 and 11 tokens plus 16 generated tokens, `max_model_len` 2048 | Integration test (device) |
| Sequences longer than 27 tokens, up to 2048 | Logit accuracy untested (no logit-validated sequence reaches them). Serve smoke (device): a 1,465-token prompt in one prefill step plus 512 generated tokens, 1,977 positions |
| Batch 4 decode | Integration test (device), `[4-2048]` |
| Segmented prefill | Implemented, untested (every test prefills each prompt in one step) |
| `max_num_batched_tokens` below `max_model_len` without segmented prefill | Not supported (the factory rejects it) |
| Prefix caching | Untested (every test turns it off) |
| On-device greedy sampling | Covered by CPU tests; integration test (device); serve smoke (device) |
| Non-greedy on-device sampling | Untested |
| Sliding-window attention | Not supported (OLMo does not use one) |
| `inputs_embeds` | Not supported; pass `input_ids` |
| `clip_qkv`, RoPE scaling, `attention_bias` | Not supported (the factory rejects them) |
| FP8 KV cache | Not supported (the factory rejects it) |
| Weight quantization (FP8, MXFP4) | Not supported |
| Speculative decoding | Code path present (`rejection_sampler` when the runner passes spec-decode metadata); untested |
| LoRA, multimodal input | Not implemented |

## Tests

The tests that ship with this model are in the folder above this one:

- `test/unit/test_loading.py`: vLLM model protocol, plugin entry point, config
  parse, factory and engine checks, TP checks, the prefill KV write of a
  padding slot, checkpoint mapping coverage (from the safetensors header), TP 8
  weight-loader shards, the pinned revision, and the token counts of the
  integration prompts.
- `test/unit/test_components.py`: LayerNorm and RoPE against HF.
- `test/unit/test_tiny_e2e.py`: a random-weight tiny OLMo served through vLLM
  at TP 2 in CPU mode, compared with HF.
- `test/integration/test_model.py`: serves `allenai/OLMo-1B-hf` through vLLM
  at TP 8 and compares the raw logits of two short prompts with a HuggingFace
  golden reference, against the template's BF16 tolerance map with K5 at 0.04
  instead of 0.03 (the Testing section of the model README gives the measured
  reason).
