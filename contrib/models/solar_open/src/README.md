# Solar-Open: architecture and feature status

This directory holds the native (`neuron_native`) implementation of
`SolarOpenForCausalLM`. The reference checkpoint is
`upstage/Solar-Open-100B` (revision
`1f591439b14055004d1a5d1a975608953a022fea`). The implementation covers the
BF16 checkpoint. Every row below was read out of the code in this directory or
out of the tests in `../test/`. "Untested on device" means that the code path
exists and the device run of this folder (vLLM Neuron 0.32.0.1.3.0, see the
validation report in `../README.md`) does not cover it.

## Architecture

| Item | Value |
|---|---|
| Registry name | `SolarOpenForCausalLM` (`model_type: solar_open`) |
| Parameters | 102.65B (BF16), about 205 GB of weights |
| Decoder layers | 48, each with attention and a MoE block (`first_k_dense_replace: 0`) |
| Routed experts | 128 SiLU-gated experts, top-8, intermediate size 1280 |
| Shared expert | 1 SiLU-gated expert (intermediate size 1280), replicated on each rank |
| Router | Sigmoid scores in FP32. The selection uses `score + e_score_correction_bias` (an FP32 tensor in the checkpoint), the weights use the score without the bias, the top-8 weights normalize to a sum of 1 and multiply by `routed_scaling_factor` (1.0). One group (`n_group: 1`, `topk_group: 1`). |
| Attention | GQA: 64 query heads, 8 KV heads, head dimension 128, no bias, no sliding window |
| Position embedding | YaRN RoPE (`rope_theta` 1e6, factor 2.0, `original_max_position_embeddings` 65536), rotate-half layout, cos and sin scaled by the YaRN attention factor (about 1.069) |
| Normalization | RMSNorm (eps 1e-5) before attention, before the MoE block and at the end |
| Hidden size | 4096 |
| Vocabulary | 196608, untied LM head |
| Context | `max_position_embeddings` 131072 |

| File | Contents |
|---|---|
| `config.py` | `SolarOpenConfig` dataclass and `from_configs`, which accepts a `PretrainedConfig`, a `config.json` path or a dict. It reads the transformers 5 `rope_parameters` through `vllm_neuron.model.config_utils.hoist_rope_parameters`. |
| `factory.py` | The `SolarOpenForCausalLM` factory that vLLM resolves. It checks the checkpoint config, the Neuron config and the engine settings (see "Configurations the factory rejects"), then builds the model. |
| `model.py` | RMSNorm, the decoder layer, the backbone with the vocabulary-sharded embedding, and the `ForCausalLM` with `forward`, `get_kv_spec`, `bind_kv_cache`, `checkpoint_mappings` and `load_weights`. |
| `attention.py` | GQA attention: prefill (`NF.flash_attention`, or `NF.segmented_attention` when segmented prefill is on) and decode (`NF.attention_decode`). |
| `moe.py` | The router, the expert-parallel routed experts and the shared expert. |
| `rope.py` | The YaRN inverse frequencies and the cos and sin tables. |
| `weight_loaders.py` | The loaders that stack the per-expert checkpoint tensors into the layout of the MoE kernels. |
| `plugin.py` | The `vllm.general_plugins` entry point that registers the factory with vLLM in every process. |

### Parallel layout

- Attention shards the query heads over the TP ranks. When TP is at least the
  KV head count, each rank holds one KV head, and each KV head is replicated on
  `TP / 8` ranks. At TP 32 a rank holds 2 query heads and 1 KV head.
- The routed experts use expert parallelism with an EP degree equal to the TP
  size (`--enable-expert-parallel`): each rank holds `128 / TP` complete
  experts. At TP 32 that is 4 experts per rank. The model raises an error for
  a TP size above 1 without EP, and for an expert count that does not divide
  by the EP degree.
- The router weight (FP32), the selection bias and the shared expert are
  replicated on each rank.
- Prefill is sequence-parallel. The embedding gives each rank its slice of the
  tokens. Attention all-gathers the slices, and reduce-scatters its output. The
  MoE block all-gathers the slices and the routing weights, runs the local
  experts on all tokens, and reduce-scatters the sum. So the prefill token
  count after padding to a bucket must be larger than the TP size and a
  multiple of it (`model.py` raises otherwise).
- Decode runs all tokens on each rank, with an all-reduce after attention and
  after the routed experts.
- The embedding and the LM head shard the vocabulary over the TP ranks.

### Weight loading

`load_weights` reads the safetensors checkpoint with
`vllm_neuron.utils.checkpoints.SafetensorsCheckpoint`. Each rank reads only the
tensors of its own experts. Q, K and V fuse into one transposed weight with the
KV replication of the rank. The expert loaders transpose and stack the
per-expert `gate_proj`, `up_proj` and `down_proj` tensors to `[E_local, H, 2,
I]` and `[E_local, I, H]`. The router weight loads as FP32. The loaders do not
change any value.

### KV cache

One paged BF16 KV cache per layer, `[num_blocks, kv_heads_per_rank,
block_size, 128]`. The prefill write maps each slot through
`vllm_neuron.model.kv_cache.paged_slot_indices`, so a padding slot (-1) goes to
the null block. The decode kernel writes the new K and V itself
(`update_cache=True`).

## Kernel paths

Each path goes through an `NF` API, which uses its NKI kernel when its
eligibility check passes and its PyTorch fallback otherwise. In CPU mode
(`VLLM_NEURON_CPU_MODE=1`) every API takes the PyTorch fallback.

| Phase | Operation | NF API |
|---|---|---|
| Prefill | QKV projection | `NF.qkv_proj` |
| Prefill | Causal attention over the step (segmented prefill off) | `NF.flash_attention` |
| Prefill | Attention over the cached context (segmented prefill on) | `NF.segmented_attention` |
| Prefill | Output projection | `NF.o_proj` |
| Prefill | Routed experts (blockwise) | `NF.build_blockwise_mapping`, `NF.moe_cte` (`shard_on_block`) |
| Decode | Attention mask | `NF.gen_attention_decode_mask` |
| Decode | QKV, RoPE, KV cache write, attention, output projection | `NF.attention_decode` |
| Decode | Routed experts | PyTorch: each rank runs its local experts on all decode tokens |
| Prefill and decode | Local expert columns of the routing weights | `NF.get_local_expert_affinities` |
| Prefill and decode | Shared expert | `NF.mlp` |

The blockwise prefill MoE kernel (`moe_cte`, `shard_on_block`) needs 2
physical NeuronCores. At LNC 1 it runs its PyTorch fallback, so the tested
setup runs at LNC 2.

## Feature status

| Feature | Status |
|---|---|
| BF16 weights, BF16 KV cache | Covered by the CPU unit tests (tiny checkpoint, full `load_weights` and forward against transformers). On device (vLLM Neuron 0.32.0.1.3.0, TP 32 / EP 32, LNC 2), the integration test and the serve smokes load the BF16 checkpoint and run the BF16 KV cache: 7.50 GiB of weights per rank. |
| Tensor parallelism with expert parallelism | TP 32 / EP 32 at LNC 2 is covered on device by the integration test (both cases passed) and the serve smokes. The CPU unit tests run TP 2 / EP 2 on a tiny checkpoint with the per-rank head and expert counts of TP 32. Other degrees, and LNC 1, are untested on device. |
| Sequence-parallel prefill | Covered by the CPU tiny-model test, and on device by the integration test (the 2048-token prefill graph at TP 32). |
| Prefill in one step (`NF.flash_attention`) | Covered on CPU by the tiny-model test, and on device by the integration test, with two short prompts (6 and 11 tokens) at model length 2048. The long-prompt serve smoke also prefills a 1,460-token prompt in one step, with no logit check. |
| Segmented (chunked) prefill (`NF.segmented_attention`) | Covered on CPU by the tiny-model test (two 128-token chunks). Untested on device. |
| Decode (`NF.attention_decode`, the PyTorch routed experts) | Covered on CPU by the tiny-model test (3 decode steps), and on device by the integration test (16 generated tokens per prompt, the first from the prefill, in the 1-sequence and the 4-sequence decode graph) and the serve smokes (up to 512 generated tokens). |
| Context length | The integration test runs a 2048-token model length and validates the logits of the first 16 generated tokens of two short prompts (6 and 11 tokens). The long-prompt serve smoke sends one 1,460-token prompt and generates 512 tokens (1,972 positions), with no logit check. Longer prompts and every model length above 2048, including positions past `original_max_position_embeddings` (65536) of the YaRN scaling, are untested on device. The CPU unit tests compare the YaRN tables with transformers up to 131072 positions. |
| On-device sampling | Greedy on-device sampling (`all_greedy`) is covered on device by the integration test. The serve smokes use `temperature` 0. Other sampling settings are untested. |
| Full-vocabulary logprobs (`max_logprobs=-1`, `raw_logits`) | Used by the integration test on device: all 196608 logits of every generated token. |
| Prefix caching | Untested. It needs segmented prefill. |
| Quantization, FP8 KV cache | Not supported. The factory rejects them. |
| Speculative decoding | Not supported. `forward` rejects speculative decode metadata. |
| Prompt embeddings (`inputs_embeds`), multimodal input, LoRA | Not supported. `forward` rejects `inputs_embeds`. There is no LoRA code. |
| Sliding-window attention | Not used by this architecture. `get_kv_spec` reports no sliding window. |
| Data parallelism, multi-node | Untested. |
| Trn3 | Untested. |

## Configurations the factory rejects

`factory.py` raises `ValueError` for:

- a dtype other than bfloat16, or a checkpoint with a `quantization_config`;
- `neuron_config.quantization` other than unset or `"bf16"`;
- group-limited routing (`n_group` or `topk_group` other than 1);
- dense layers (`first_k_dense_replace` other than 0);
- tied embeddings, `partial_rotary_factor` other than 1.0, an attention bias,
  or a `hidden_act` other than `silu`;
- a RoPE type other than `default` or `yarn`;
- an FP8 KV cache dtype;
- `max_num_batched_tokens` smaller than `max_model_len` while segmented
  prefill is off. Without segmented prefill, a second prefill step of a prompt
  would not attend to the earlier tokens. The decision comes from
  `vllm_neuron.utils.bucket_utils.segmented_prefill_enabled`, the function that
  the plugin uses for the same choice. Segmented prefill is on when
  `max_num_batched_tokens` is 512, 1024, 2048, 4096 or 8192 and smaller than
  `max_model_len`, or when `kv_segment_size_buckets` is set.

`model.py` and `moe.py` raise `ValueError` for a query head count that does
not divide by the TP size, an EP degree other than the TP size, an expert
count that does not divide by the EP degree, and a prefill token count that is
not a multiple of the TP size larger than it.
