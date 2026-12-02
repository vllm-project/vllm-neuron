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

The folder imports no other model package: the Llama3 code it needs is in
`model.py`.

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

The statuses come from the code in this folder and from what the tests in
`test/` run. The device results are in the validation report of the model
folder's `README.md` (vLLM Neuron 0.32.0.1.3.0, one `trn2.48xlarge`, TP 8 at
LNC 2, a 2048-token model length). "Device integration test" means that
`test/integration/test_model.py` runs the feature on Neuron and validates its
logits (two short prompts of 6 and 11 tokens, 16 validated tokens each, batch
1 and 4). "Serve smoke" means the three short `/v1/completions` requests
against the serve example of the model folder's `README.md`. "Serve
long-prompt smoke" means one `/v1/completions` request against the same
server with a 1,450-token prompt and 512 generated tokens (1,962 of the 2,048
positions); it checks the prompt and completion lengths, and compares no
logits.

| Feature | Status |
|---|---|
| BF16 checkpoint and compute | Device integration test |
| TP 8, LNC 2, single node | Device integration test; serve smoke |
| TP 1, 2, 4 | Valid head layouts, not validated on device. CPU mode covers TP 1 and TP 2 with a tiny random-weight model, and TP 2 with one tiny decoder layer. |
| Single-step (flash-attention) prefill | Device integration test (each prompt prefills in one 2048-token step); serve long-prompt smoke (the 1,450-token prompt in one step, no logit check) |
| Segmented (chunked) prefill | Untested on device. CPU mode covers a 600-token prompt in two chunks of at most 512 tokens with a tiny model. |
| Fused decode attention kernel | Device integration test (16 decode steps per prompt); serve long-prompt smoke (512 decode steps after the 1,450-token prompt, no logit check) |
| On-device greedy sampling | Device integration test; serve smoke |
| Full-vocabulary logprobs (76800 ids) | Device integration test, with `detokenize=False`; the tokenizer cannot decode the padding ids 75885 to 76799. Logprobs through the OpenAI server are untested |
| Plugin entry point (`pip install -e`) | Serve smoke, after the install (the installed environment lists `iquestcoder_neuron.plugin:register` among the `vllm.general_plugins` entry points, and the server log shows the factory building `iquestcoder_neuron.model.IQuestCoderForCausalLM`); a CPU unit test calls `plugin.register()` |
| Context up to 27 positions (prompt plus 16 generated tokens) | Device integration test |
| Context up to 1,962 positions (a 1,450-token prompt plus 512 generated tokens) | Serve long-prompt smoke only, no logit check |
| Context beyond 1,962 positions, up to the 2048-token model length | Untested |
| Context beyond 2048 tokens (up to 131072) | Untested |
| Decode batch sizes 1 and 4 | Device integration test; the server warms up one decode batch bucket (4), and one serve smoke request carried 3 prompts. Other batch sizes untested |
| Prefix caching | Untested (the tests and the serve example turn it off) |
| FP8 KV cache (`--kv-cache-dtype`) | Kept from the Llama3 code, untested |
| Data parallelism, decode context parallelism | Kept from the Llama3 code, untested |
| Speculative decoding | Code path kept from the Llama3 code, untested |
| `clip_qkv`, sliding window, attention or MLP bias, other RoPE types | Rejected by `config.py` (the pinned checkpoint uses none of them) |
| Quantized checkpoints, non-BF16 checkpoints | Rejected by `config.py` (BF16 only) |
| LoRA, multimodal input, pooling | Not implemented |
| Trn3 | Untested |

## Tests

The tests are in the folder above this one:

- `test/unit/test_iquestcoder_cpu.py`: CPU-mode registration contract, vLLM
  model resolution, config parse and rejected options, the factory's prefill
  check, the transformers Llama reference against the checkpoint's remote
  modeling code, the RoPE tables, a tiny decoder layer at TP 2 (prefill and
  decode through the KV cache, with the PyTorch functionals and with the NKI
  kernels in the CPU simulator) against the HF `LlamaDecoderLayer`, the
  tokenizer's padding ids, the integration-test prompts and its
  `generate_fn`.
- `test/unit/test_iquestcoder_weight_loading.py`: the weight mapping against
  the checkpoint index, the TP 8 parameter shapes, the TP 8 loaders against
  independent slices of random tensors and (with the full checkpoint) of the
  checkpoint tensors, and the TP 8 rank-7 load of every parameter.
- `test/unit/test_tiny_iquestcoder_e2e.py`: the whole vLLM pipeline in CPU
  mode at TP 2 and TP 1 on a random-weight tiny IQuestCoder checkpoint with
  the real vocabulary and tokenizer, against HF.
- `test/integration/test_model.py`: serves the model through vLLM on Neuron at
  TP 8 and LNC 2 with a 2048-token model length, and compares the raw logits
  of 16 generated tokens for two short prompts with a HuggingFace golden
  reference at batch 1 and batch 4.

All of them reach this directory through `test/_local_src.py`, which loads it
by file location under the module name `contrib_iquestcoder_src`.
