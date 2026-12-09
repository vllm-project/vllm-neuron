# Aion Instruct (`AionInstructForCausalLM`)

The native (`neuron_native`) implementation of the Aion Instruct decoder for
vLLM Neuron 0.32.0.1.3.0. The reference checkpoint is
`microsoft/Aion-1.0-Instruct-2.3B` at revision
`c29e95f3e7ad3df7f539aba7c362d3f654091563`.

| File | Contents |
|---|---|
| `hf_config.py` | `AionInstructHFConfig`, the transformers config class of the `aion_instruct` model type, and `register_hf_config()` |
| `config.py` | `AionInstructConfig`: reads the checkpoint config and refuses the settings that the code does not implement |
| `model.py` | The decoder (`AionInstructModel`), the LM head and the sampler (`AionInstructForCausalLM`), the KV cache spec and the weight mappings |
| `factory.py` | `AionInstructForCausalLM`, the registered class: the quantization and engine checks, then the model build |
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |

## Why `hf_config.py`

transformers 5.17.0 has no `aion_instruct` model type. The checkpoint names
its own configuration code (`configuration_aion_instruct.py`) in the
`auto_map` of `config.json`, which vLLM runs only with `--trust-remote-code`.
`hf_config.py` gives a config class with the same fields, defaults and
per-layer-type RoPE layout (`test/unit/test_config.py` compares them with that
file). `register()` registers it with `AutoConfig`, and `AutoConfig` prefers a
registered class over the `auto_map` entry, so vLLM parses `config.json` with
it and serves the checkpoint without `--trust-remote-code`. The model code is
in this folder; the checkpoint's `modeling_aion_instruct.py` is not used.

## Architecture

| Item | Value (Aion-1.0-Instruct-2.3B) |
|---|---|
| Registry name | `AionInstructForCausalLM` |
| Decoder layers | 28 (`layer_types`): 21 sliding-window layers and 7 full-attention layers (layers 2, 3, 4, 9, 13, 15 and 16) |
| Hidden size | 2048 |
| Attention | GQA, 24 Q heads, 8 KV heads, head dimension 128, no bias, a per-head RMSNorm on Q and K before RoPE, softmax scale `1/sqrt(128)` |
| Sliding window | 2048 tokens on the sliding layers: a query at position `p` attends to the keys `p - 2047` to `p` |
| Position embedding | One RoPE for each layer type. Full layers: YaRN (theta 32,000, factor 16 over 2,048 original positions, `beta_fast` 32, `beta_slow` 1), with the attention factor `1 + 0.1 ln 16` (about 1.277) on cos and sin. Sliding layers: the default RoPE with theta 32,000 |
| Decoder layer | Pre-norm: `h = h + attn(norm(h))`, then `h = h + mlp(norm(h))`, and a final norm |
| MLP | SiLU gated (`down(silu(gate(x)) * up(x))`), intermediate size 8192, no bias |
| Normalization | RMSNorm (eps 1e-6) in FP32, cast to BF16 before the weight multiply |
| Vocabulary | 200,029, LM head tied to the embedding |
| Positions | 1-D (`max_position_embeddings` 32,768) |
| Dtype | BF16, 2.29B parameters |

The RoPE tables are computed one time on the host CPU in FP32 with the HF
math, for every position up to `max_position_embeddings`, and the forward
pass gathers the rows of its positions and casts them to BF16, as HF casts cos
and sin to the dtype of the hidden states.

## Parallelism

- Tensor parallelism: the Q, K and V heads, the O projection input and the MLP
  intermediate dimension are sharded; the embedding and the LM head are
  sharded on the vocabulary. At TP 8 a rank holds 3 Q heads and 1 KV head,
  1024 MLP columns and 25,004 vocabulary rows: 337M parameters, 0.63 GiB in
  BF16 (the tied LM head is loaded as its own shard). With fewer KV heads than
  ranks, each KV head goes to `TP / 8` ranks.
- The vocabulary pads to a multiple of the TP degree (200,032 at TP 8). The
  pad rows of the LM head are zero, the pad logits get the lowest value before
  the on-device sampler, and the returned logits leave them out.
- Sequence parallelism in prefill: the hidden states stay sharded on the
  sequence between layers. The attention and the MLP all-gather before and
  reduce-scatter after. The prefill reduce-scatter and the decode all-reduce
  add the partial sums in FP32 and round to BF16 once, as the unsharded
  projection does.
- The MLP shard of a rank is split into equal chunks of at most 4096 columns,
  because the prefill MLP kernel takes at most 8 PSUM banks of 512 columns in
  one call. At TP 8 the 1024-column shard is one chunk; at TP 1 it is two.

## KV cache

- The KV cache is BF16, with one KV cache layer for each decoder layer. A
  sliding layer declares its 2048-token window in the KV spec
  (`sliding_window_size`); a full layer declares none.
- Prefill writes K/V into the paged cache through `paged_slot_indices` of
  `vllm_neuron.model.kv_cache`, so a padding slot (-1) goes to the null block.
- Single-step prefill attends to the tokens of the step with
  `NF.flash_attention`, with the window on the sliding layers. Segmented
  prefill (`kv_segment_size_buckets`) reads the earlier steps of the prompt
  from the cache with `NF.segmented_attention`, with the same window. Without
  segmented prefill, a prefill step attends only to its own tokens, so the
  factory refuses `max_num_batched_tokens < max_model_len` then.
- Decode runs the fused `NF.attention_decode` kernel, which applies the QK
  RMSNorm and RoPE and writes the new K/V into the cache (`update_cache=True`)
  through the per-head block table and slots of `build_per_head_block_table`
  and `build_per_head_slot_mapping`. For a sliding layer, the model runner
  trims the block table to the blocks of the window and gives the offset of
  the first kept block (`swa_kv_pos_offset`). The model moves the positions
  into that frame and passes the window start (`swa_start_pos_ids`) to the
  kernel.
- LNC 1 is the tested setup. Other LNC degrees are untested.

## Feature Status

Device coverage is the vLLM Neuron 0.32.0.1.3.0 run in the validation report
of `../README.md` (TP 8 and LNC 1 on one `trn2.48xlarge`).

| Feature | Status |
|---|---|
| Text generation | Supported. Covered by `test/integration/test_model.py` at TP 8 and LNC 1 on vLLM Neuron 0.32.0.1.3.0 (batch 1 and batch 4 passed) and by the `vllm serve` smoke in `../README.md`. The CPU unit tests run the full vLLM pipeline at TP 2 with a tiny model. |
| Tensor parallelism | The code supports TP sizes that divide the 24 Q heads and the 8192 MLP columns, are a divisor or a multiple of the 8 KV heads, and keep whole groups of Q heads on a rank (TP 1, 2, 4 and 8). The integration test runs TP 8. TP 2 runs in the CPU unit tests with a tiny model; TP 8 is only built there (on the meta device). |
| Sliding-window attention | Covered by the long prompt of `test/integration/test_model.py` (2,688 to 2,944 tokens; 2,814 with the pinned tokenizer) across the 2048-token window, in single-step prefill and in decode with the trimmed block tables, at batch 1 and batch 4 on vLLM Neuron 0.32.0.1.3.0. The long-prompt `vllm serve` smoke (2,802 prompt tokens, 1,024 generated) also runs past the window, with no reference check. The CPU unit tests run a tiny model with a 256-token window: a decoder layer against HF, and the full vLLM pipeline at TP 2 with prompts of 300 to 900 tokens. |
| Context length | The integration test validates the logits up to 2,830 positions (the 2,814-token prompt) at a 4096-token model length. The long-prompt `vllm serve` smoke reaches 3,826 positions, with no reference check. Model lengths above 4096, up to the 32,768 of the config, are untested. |
| Single-step prefill (segmented prefill off) | The integration test and the serve command use it: each prompt prefills in one step, padded to the 4096-token prefill bucket. |
| Chunked prefill with segmented prefill | Runs in the CPU unit tests only (a 900-token prompt in two 512-token steps at TP 2), not on Neuron. |
| Batch size | The integration test runs batch 1 and batch 4, with the same prompt in every row. The CPU unit tests also run a batch of two different prompts. Other batch sizes are untested. |
| On-device sampling | The integration test and the serve command use greedy on-device sampling (`all_greedy`). Other sampling settings are untested. |
| Quantization | Not supported. The config refuses a dtype other than BF16, and the factory a `quantization_config` and a `neuron_config` quantization other than `bf16`. |
| FP8 KV cache | Not supported. The factory refuses a KV cache dtype other than BF16. |
| RoPE types | `yarn` and `default` on the full layers, `default` on the sliding layers. The config refuses any other type and a partial rotary factor. |
| Tied embeddings | Supported: the reference checkpoint is tied. An untied checkpoint (`lm_head.weight`) is untested. |
| Prefix caching | Untested. The integration test and the serve command run with prefix caching off (vLLM Neuron needs segmented prefill for it). |
| Speculative decoding | Untested. The forward keeps the plugin's rejection-sampling step. |
| LoRA, pipeline parallelism | Not supported. The implementation has no code for them. |

## Kernel Paths

Each main path goes through an `NF` API, which uses its NKI kernel when its
eligibility check passes and its torch fallback otherwise. In CPU mode
(`VLLM_NEURON_CPU_MODE=1`) the APIs take the torch fallback.

| Phase | Operation | API |
|---|---|---|
| Prefill | QKV projection with the QK RMSNorm and RoPE | `NF.qkv_proj` |
| Prefill | Causal attention, with the window on a sliding layer, single step | `NF.flash_attention` |
| Prefill | Attention over the paged cache (segmented prefill) | `NF.segmented_attention` |
| Prefill | Output projection | `NF.o_proj` |
| Prefill and decode | SwiGLU MLP, one call per chunk | `NF.mlp` |
| Decode | QKV projection, QK RMSNorm, RoPE, attention over the paged cache, cache update and output projection | `NF.attention_decode` |
| Both | Embedding (vocabulary sharded) | `VocabDimShardedEmbedding` |
| Both | LM head (vocabulary sharded) and greedy sampling | `ColumnParallelLinear`, `Sampler` |

## Weight loading

The checkpoint is one `model.safetensors` with 310 BF16 tensors and no
`lm_head.weight`; the LM head loads from `model.embed_tokens.weight`. The
separate Q, K and V weights load into one fused QKV weight through
`fused_qkv_weight_loader`, and the other tensors through
`sharding_weight_loader` of `vllm_neuron.utils.weight_loader`, which pads the
last vocabulary shard. The MLP loaders reshape the shard of a rank into its
chunks. Every parameter must map to a checkpoint tensor: the load raises when
one is missing.
