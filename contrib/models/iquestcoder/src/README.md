# IQuestCoder (`IQuestCoderForCausalLM`) on vLLM Neuron

This directory holds the `IQuestCoderForCausalLM` implementation for the
native route (`neuron_native`, the default route of vLLM Neuron 0.32.0.1.3.0).
The target checkpoint is `IQuestLab/IQuest-Coder-V1-40B-Instruct`
(`model_type: iquestcoder`). The model is text only.

## Architecture

| Field | Value |
|-------|-------|
| Layers | 80 |
| Hidden size | 5120 |
| Intermediate size | 27648 (SwiGLU, SiLU) |
| Attention | GQA, 40 Q heads, 8 KV heads, head_dim 128, no bias |
| RoPE | Default ("rotate half"), theta 500000, no scaling |
| Normalization | RMSNorm, eps 1e-5, before attention and before the MLP |
| Vocabulary | 76800 model ids (the tokenizer decodes 75885), untied `lm_head` |
| Max position embeddings | 131072 |
| Compute dtype | BF16 (the checkpoint stores BF16) |

IQuestCoder has the Llama decoder layout and the Llama checkpoint tensor names
(`model.layers.N.self_attn.q_proj.weight` and so on). The checkpoint's remote
modeling code adds two options to that layout, `clip_qkv` and a sliding
window; the pinned checkpoint disables both (`clip_qkv: null`,
`use_sliding_window: false`), and `config.py` rejects a config that enables
either.

`model.py` is adapted from the BF16 path of the plugin's Llama3 model
(`vllm_neuron/model/llama3/model.py` in vLLM Neuron 0.32.0.1.3.0), with the
classes renamed and these changes:

- **Default RoPE only.** The Llama 3.1 `llama3` frequency scaling is removed.
  `IQuestCoderRotaryEmbedding` rejects any other RoPE type.
- **BF16 weights only.** The quantized attention and MLP variants and their
  scale loaders are removed, and `config.py` rejects a quantized checkpoint.
  The FP8 KV cache (the runtime `--kv-cache-dtype` option) is kept from the
  Llama code; it is not validated.
- **No LoRA and no split sampling.** The per-slot LoRA weights,
  `SupportsLoRA` and `SplitSamplingMixin` of the Llama3 model are removed.
- **Pad slots.** The prefill KV write maps pad slots (-1) to the null block
  through `paged_slot_indices` from `vllm_neuron.model.kv_cache`.
- **`checkpoint_mappings`.** The checkpoint key mapping of `load_weights` is a
  static method, so the tests check it against the checkpoint index.

The folder imports no other model package.

## Files

| File | Purpose |
|---|---|
| `__init__.py` | Exports the factory `IQuestCoderForCausalLM` and `IQuestCoderConfig`. |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point. |
| `factory.py` | The class registered with vLLM. Builds `IQuestCoderConfig` (which validates the config), checks the prefill configuration of the engine, then builds `model.IQuestCoderForCausalLM`. |
| `config.py` | `IQuestCoderConfig` dataclass. Reads the remote config class, a dictionary or `config.json`, folds `rope_theta` / `rope_scaling` / `rope_parameters` into one `rope_parameters`, and rejects the options that `model.py` does not implement. |
| `model.py` | RMSNorm, RoPE, attention, MLP, decoder layer, backbone, LM head, KV spec, weight loading. |

## Kernel paths

| Phase | Component | API |
|---|---|---|
| Prefill | QKV projection and RoPE | `NF.qkv_proj` (fused RoPE; in segmented prefill it also writes the post-RoPE K/V into the cache) |
| Prefill | Attention | `NF.flash_attention`, or `NF.segmented_attention` for chunked prefill |
| Prefill | Output projection | `NF.o_proj` |
| Prefill and decode | MLP | `NF.mlp` (SiLU) |
| Decode | QKV, RoPE, cache update, attention and output projection | `NF.attention_decode` |

## Parallelism

Tensor parallelism shards the query heads, the KV heads, the MLP intermediate
dimension and the vocabulary. The TP size must divide the query head count
(40), the intermediate size (27648) and the vocabulary (76800), and either
divide the KV head count (8) or be a multiple of it. For
IQuest-Coder-V1-40B that leaves TP 1, 2, 4 and 8; the integration test and the
serve example use TP 8 at LNC 2.

- At TP 8 each rank has 5 query heads and 1 KV head (no KV replication),
  3456 MLP columns and 9600 vocabulary rows.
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
  cache update (`kv_cache_update_idx` as `uint32`), then a TP all-reduce.
- The embedding and the LM head are sharded on the vocabulary dimension.
- The data parallel (attention, MLP, embedding, LM head) and decode context
  parallel paths of the Llama3 code are kept, but not validated.

## Feature status

"Device integration test" means `test/integration/test_model.py` runs the
feature on Neuron and validates its logits (TP 8, LNC 2, two short prompts,
16 tokens each, batch 1 and 4). "Serve smoke" means the `/v1/completions`
requests of the validation report in the model folder's `README.md`,
including one 1,450-token prompt with 512 generated tokens (no logit check).

| Feature | Status |
|---|---|
| BF16 checkpoint and compute | Device integration test |
| TP 8, LNC 2, single node | Device integration test; serve smoke |
| TP 1, 2, 4 | Valid head layouts, not run on device. CPU mode covers TP 1 and TP 2 with tiny random-weight models |
| Single-step (flash-attention) prefill | Device integration test; serve smoke |
| Segmented (chunked) prefill | CPU mode only: a 600-token prompt in two chunks of at most 512 tokens with a tiny model |
| Fused decode attention kernel | Device integration test; serve smoke (512 decode steps) |
| On-device greedy sampling | Device integration test; serve smoke |
| Full-vocabulary logprobs (76800 ids) | Device integration test, with `detokenize=False` (the tokenizer cannot decode the padding ids 75885 to 76799). Untested through the OpenAI server |
| Plugin entry point (`pip install -e`) | Serve smoke; a CPU unit test calls `plugin.register()` |
| Context up to 27 positions | Device integration test |
| Context up to 1,962 positions | Serve smoke only, no logit check |
| Longer context (up to 131072) | Untested |
| Decode batch sizes 1 and 4 | Device integration test; other sizes untested |
| Prefix caching | Untested (the tests and the serve example turn it off) |
| FP8 KV cache, data parallelism, decode context parallelism, speculative decoding | Kept from the Llama3 code, untested |
| `clip_qkv`, sliding window, attention or MLP bias, other RoPE types | Rejected by `config.py` |
| Quantized or non-BF16 checkpoints | Rejected by `config.py` |
| LoRA, multimodal input, pooling | Not implemented |
| Trn3 | Untested |

## Tests

The tests are in the folder above this one:

- `test/unit/test_iquestcoder_cpu.py`: CPU-mode registration contract, config
  parse and rejected options, the factory's prefill check, the Llama reference
  against the remote modeling code, the RoPE tables and a tiny decoder layer
  at TP 2 against the HF `LlamaDecoderLayer`.
- `test/unit/test_iquestcoder_weight_loading.py`: the weight mapping against
  the checkpoint index and the TP 8 loaders.
- `test/unit/test_tiny_iquestcoder_e2e.py`: the whole vLLM pipeline in CPU
  mode at TP 2 and TP 1 on a tiny random-weight IQuestCoder checkpoint.
- `test/integration/test_model.py`: serves the model through vLLM on Neuron
  and compares the raw logits with a HuggingFace golden reference.

All of them reach this directory through `test/_local_src.py`, which loads it
by file location under the module name `contrib_iquestcoder_src`.
