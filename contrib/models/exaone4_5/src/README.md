# EXAONE 4.5 text decoder (`Exaone4_5_ForConditionalGeneration`)

This directory holds the native (`neuron_native`) implementation of the
EXAONE 4.5 text decoder for vLLM Neuron 0.32.0.1.3.0. The reference
checkpoint is `LGAI-EXAONE/EXAONE-4.5-33B` (revision
`570aa4b15a4f45ba1133072b45f50198f6e3b4fd`).

An EXAONE 4.5 checkpoint holds a text decoder (`text_config`, which
transformers builds as an `Exaone4Config`), a vision tower (`vision_config`)
and a multi-token-prediction head (`mtp.*`). This implementation serves the
text decoder only: it takes token ids and gives text. The vision tower and the
multi-token-prediction head are not implemented, and their tensors are not
loaded.

| File | Contents |
|---|---|
| `config.py` | `Exaone4_5TextConfig`: reads `text_config` and the top-level `tie_word_embeddings`, and refuses the settings that the code does not implement |
| `model.py` | The text decoder (`Exaone4_5TextModel`), the LM head and the sampler (`Exaone4_5TextForCausalLM`), the KV cache spec and the weight mappings |
| `factory.py` | `Exaone4_5_ForConditionalGeneration`, the registered class: the quantization and engine checks, then the model build |
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |

## Architecture

| Item | Value (EXAONE-4.5-33B text decoder) |
|---|---|
| Registry name | `Exaone4_5_ForConditionalGeneration` |
| Decoder layers | 64: 48 sliding-window layers and 16 full-attention layers (`layer_types`, the pattern `LLLG`: layers 3, 7, ..., 63 are full) |
| Hidden size | 5120 |
| Attention | GQA, 40 Q heads, 8 KV heads, head dimension 128, no bias, a per-head RMSNorm on Q and K before RoPE |
| Sliding window | 4096 tokens on the sliding layers: a query at position `p` attends to the keys `p - 4095` to `p` |
| Position embedding | llama3 RoPE (theta 1,000,000, factor 16, low and high frequency factors 1 and 4, original length 8192) on the sliding layers; no position embedding (NoPE) on the full layers |
| Decoder layer | Post-norm: `h = h + norm(attn(h))`, then `h = h + norm(mlp(h))`, with no input norm |
| MLP | SiLU gated (`down(silu(gate(x)) * up(x))`), intermediate size 27392, no bias |
| Normalization | RMSNorm (eps 1e-5) in FP32, cast to BF16 before the weight multiply |
| Vocabulary | 153600, untied LM head |
| Positions | 1-D (`max_position_embeddings` 262144) |
| Dtype | BF16; the text decoder is 32.5B of the 34.4B parameters of the checkpoint |

## Parallelism

- Tensor parallelism: the Q, K and V heads, the O projection input and the MLP
  intermediate dimension are sharded; the embedding and the LM head are
  sharded on the vocabulary. At TP 8 a rank holds 5 Q heads and 1 KV head,
  3424 MLP columns and 19200 vocabulary rows: 4.07B parameters, 7.57 GiB in
  BF16. With fewer KV heads than ranks, each KV head goes to `TP / 8` ranks.
- Sequence parallelism in prefill: the hidden states stay sharded on the
  sequence between layers. The attention and the MLP all-gather before and
  reduce-scatter after. The prefill reduce-scatter adds the partial sums in
  FP32 and rounds to BF16 once.
- The MLP shard of a rank is split into equal chunks of at most 4096 columns,
  because the prefill MLP kernel takes at most 8 PSUM banks of 512 columns in
  one call. At TP 8 the 3424-column shard is one chunk; at TP 4 it is two.
  Decode uses the same chunks.

## KV cache

- The KV cache is BF16, with one KV cache layer for each decoder layer. A
  sliding layer declares its 4096-token window in the KV spec
  (`sliding_window_size`); a full layer declares none.
- Prefill writes K/V into the paged cache through `paged_slot_indices` of
  `vllm_neuron.model.kv_cache`, so a padding slot (-1) goes to the null block.
- Single-step prefill attends to the tokens of the step with
  `NF.flash_attention`, with the window on the sliding layers. Segmented
  prefill (`kv_segment_size_buckets`) reads the earlier steps of the prompt
  from the cache with `NF.segmented_attention`, with the same window. Without
  segmented prefill, a prefill step attends only to its own tokens, so the
  factory refuses `max_num_batched_tokens < max_model_len` then.
- Decode runs the fused `NF.attention_decode` kernel, which writes the new K/V
  into the cache (`update_cache=True`) through the per-head block table and
  slots of `build_per_head_block_table` and `build_per_head_slot_mapping`. For
  a sliding layer, the model runner trims the block table to the blocks of the
  window and gives the offset of the first kept block (`swa_kv_pos_offset`).
  The model moves the positions into that frame and passes the window start
  (`swa_start_pos_ids`) to the kernel.
- At LNC 1 (the tested setup) a trimmed sliding-layer table is 132 blocks of
  32 tokens (4224 tokens, a multiple of the kernel's 128-token tile). On
  vLLM Neuron 0.32.0.1.3.0 the plugin logs that the decode attention reduces
  its KV block length from 32 to 1 token at this 4224-token decode context,
  which it says makes decode slower. Other LNC degrees are untested.

## Feature Status

The device rows below come from the vLLM Neuron 0.32.0.1.3.0 run in the
validation report of `../README.md` (TP 8 and LNC 1 on one `trn2.48xlarge`):
both integration cases, the 37 CPU unit tests and both serve smokes passed.
The rows say what the code supports, what the integration test runs on the
device, and what the CPU unit tests cover.

| Feature | Status |
|---|---|
| Text generation | Supported. The integration test validates the logits at TP 8 and LNC 1, and both of its cases pass on vLLM Neuron 0.32.0.1.3.0. The serve smokes run the same setup through `vllm serve`. |
| Image and video input | Not supported. The vision tower is not implemented, and the factory does not declare vLLM's multimodal interface, so vLLM serves the checkpoint as a text model. |
| Tensor parallelism | The code supports TP sizes that divide the 40 Q heads, are a divisor or a multiple of the 8 KV heads, and divide the 27392 MLP columns and the 153600-entry vocabulary (TP 1, 2, 4 and 8). The integration test runs TP 8. TP 2 runs in the CPU unit tests with a tiny model; TP 4 and TP 8 are only built there (on the meta device). |
| Sliding-window attention | The integration test runs a 4,589-token prompt (the test accepts 4,480 to 4,736 tokens) across the 4096-token window, in single-step prefill and in decode with the trimmed block tables, at batch 1 and batch 4. The long-prompt serve smoke (7,080 prompt tokens, 1,024 generated) also crosses the window but checks only that the request completes. The CPU unit tests run a tiny model with a 256-token window: a decoder layer against HF, and the full vLLM pipeline at TP 2 with prompts of 300 to 900 tokens. |
| Context length | The integration test validates the logits up to 4,605 positions (the 4,589-token prompt plus 16 generated tokens), at an 8192-token model length. The long-prompt serve smoke reaches 8,104 of the 8,192 positions and checks only the token counts and the finish reason. Logit accuracy past 4,605 positions, and model lengths above 8192 up to 262144, are untested. |
| Single-step prefill (segmented prefill off) | The integration test and the serve command use it: each prompt prefills in one step, padded to the 8192-token prefill bucket. |
| Chunked prefill with segmented prefill | Runs in the CPU unit tests only (a 900-token prompt in two 512-token steps at TP 2), not on Neuron. |
| Batch size | The integration test runs batch 1 and batch 4, with the same prompt in every row of a batch. The CPU unit tests also run a batch of two different prompts, and the serve smoke sends one request with three different prompts (not compared with a reference). Other batch sizes are untested. |
| On-device sampling | The integration test and the serve command use greedy on-device sampling (`all_greedy`). Other sampling settings are untested. |
| Quantization | Not supported. The config refuses a dtype other than BF16, and the factory a `quantization_config` and a `neuron_config` quantization other than `bf16`. |
| FP8 KV cache | Not supported. The factory refuses a KV cache dtype other than BF16. |
| RoPE types | `llama3` and `default`. The config refuses any other type. |
| Tied embeddings | The weight mapping supports `tie_word_embeddings: true`; the reference checkpoint is untied, and a tied checkpoint is untested. |
| Prefix caching | Untested. The integration test and the serve command run with prefix caching off (vLLM Neuron needs segmented prefill for it). |
| Multi-token prediction | Not supported. The `mtp.*` tensors are not loaded. |
| Speculative decoding | Untested. The forward keeps the plugin's rejection-sampling step. |
| LoRA, pipeline parallelism | Not supported. The implementation has no code for them. |

## Kernel Paths

Each main path goes through an `NF` API, which uses its NKI kernel when its
eligibility check passes and its torch fallback otherwise. In CPU mode
(`VLLM_NEURON_CPU_MODE=1`) the APIs take the torch fallback.

| Phase | Operation | API |
|---|---|---|
| Prefill | QKV projection with the QK RMSNorm and RoPE (identity cos/sin on a full layer) | `NF.qkv_proj` |
| Prefill | Causal attention, with the window on a sliding layer, single step | `NF.flash_attention` |
| Prefill | Attention over the paged cache (segmented prefill) | `NF.segmented_attention` |
| Prefill | Output projection | `NF.o_proj` |
| Prefill and decode | SwiGLU MLP, one call per chunk | `NF.mlp` |
| Decode | QKV projection, QK RMSNorm, RoPE, attention over the paged cache, cache update and output projection | `NF.attention_decode` |
| Both | Embedding (vocabulary sharded) | `VocabDimShardedEmbedding` |
| Both | LM head (vocabulary sharded) and greedy sampling | `ColumnParallelLinear`, `Sampler` |

## Weight loading

The checkpoint stores the text decoder under `model.language_model.*` and an
untied `lm_head.weight`. The separate Q, K and V weights load into one fused
QKV weight through `fused_qkv_weight_loader`, and the other tensors through
`sharding_weight_loader` and `sharding_weight_loader_with_padding` of
`vllm_neuron.utils.weight_loader`. The MLP loaders reshape the shard of a rank
into its chunks. Every parameter must map to a checkpoint tensor: the load
raises when one is missing. The `model.visual.*` and `mtp.*` tensors are not
mapped, so the load skips them.
