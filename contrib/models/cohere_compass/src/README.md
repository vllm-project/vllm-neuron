# Cohere Compass text decoder (`CohereCompassForConditionalGeneration`)

The native (`neuron_native`) implementation of the Cohere Compass text decoder
for vLLM Neuron 0.32.0.1.3.0. The reference checkpoint is
`CohereLabs/North-Micro-Vision-Instruct` at revision
`fa548d9aa62c1220bfd21fc6cfc465f1bd2a1a40`.

A Cohere Compass checkpoint holds a text decoder (`text_config`, which
transformers builds as a `CohereCompassTextConfig`) and a vision tower
(`vision_config`). Only the text decoder is implemented; the vision tensors
are not loaded.

| File | Contents |
|---|---|
| `config.py` | `CohereCompassTextConfig`: reads `text_config` and the top-level `tie_word_embeddings`, and refuses the settings that the code does not implement |
| `model.py` | The text decoder (`CohereCompassTextModel`), the tied LM head with the logit scale and the sampler (`CohereCompassTextForCausalLM`), the KV cache spec and the weight mappings |
| `factory.py` | `CohereCompassForConditionalGeneration`, the registered class: the quantization and engine checks, then the model build |
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |

## Architecture

| Item | Value (North-Micro-Vision-Instruct text decoder) |
|---|---|
| Registry name | `CohereCompassForConditionalGeneration` |
| Decoder layers | 28: 21 sliding-window layers and 7 full-attention layers (`layer_types`: layers 3, 7, ..., 27 are full) |
| Hidden size | 2048 |
| Attention | GQA, 16 Q heads, 8 KV heads, head dimension 128, no bias, no QK norm |
| Sliding window | 4096 tokens on the sliding layers: a query at position `p` attends to the keys `p - 4095` to `p` |
| Position embedding | M-RoPE (theta 50,000, sections [24, 20, 20]) on the sliding layers; no position embedding (NoPE) on the full layers |
| Decoder layer | Parallel residual with one norm: `h = h + attn(norm(h)) + mlp(norm(h))` |
| MLP | SiLU gated (`down(silu(gate(x)) * up(x))`), intermediate size 6144, no bias |
| Normalization | LayerNorm without bias (eps 1e-5): mean subtracted, computed in FP32, cast to BF16 after the weight multiply |
| Vocabulary | 262144 (the tokenizer has 255,000 base tokens); the LM head is tied to the embedding, and the logits are multiplied by `logit_scale` 0.25 |
| Positions | 1-D (`max_position_embeddings` 500000) |
| Dtype | BF16; the text decoder is 1.95B of the 2.48B parameters of the checkpoint |

### M-RoPE at text positions

HF computes cos and sin for three position rows (temporal, height and width)
over pre-rotated frequencies: the first 44 of the 64 frequencies (the height
and width sections) are reordered to the even entries, then the odd entries.
It then takes section 0 from the height row, section 1 from the width row and
section 2 from the temporal row. A text token has the same position in the
three rows, so the result is one rotation over the pre-rotated frequencies.
`CohereCompassRotaryEmbedding` computes that rotation from the 1-D positions
(`cohere_compass_inv_freq` gives the frequencies). The model does not
implement `SupportsMRoPE`, so the Neuron model runner gives it 1-D positions
although the config declares M-RoPE.

## Parallelism

- Tensor parallelism: the Q, K and V heads, the O projection input and the MLP
  intermediate dimension are sharded; the embedding and the LM head are
  sharded on the vocabulary. At TP 8 a rank holds 2 Q heads and 1 KV head,
  768 MLP columns and 32768 vocabulary rows of the embedding and of the LM
  head: about 0.31B parameters, 0.62 GB in BF16. With fewer KV heads than
  ranks, each KV head goes to `TP / 8` ranks.
- Sequence parallelism in prefill: the hidden states stay sharded on the
  sequence between layers. The attention and the MLP all-gather the normed
  hidden states before and reduce-scatter after. The prefill reduce-scatter
  adds the partial sums in FP32 and rounds to BF16 once.

## KV cache

- The KV cache is BF16, with one KV cache layer for each decoder layer. A
  sliding layer declares its 4096-token window in the KV spec
  (`sliding_window_size`); a full layer declares none.
- Prefill writes K/V (K after RoPE) into the paged cache through
  `paged_slot_indices` of `vllm_neuron.model.kv_cache`, so a padding slot (-1)
  goes to the null block.
- Single-step prefill attends to the tokens of the step with
  `NF.flash_attention`, with the window on the sliding layers. Segmented
  prefill (`kv_segment_size_buckets`) reads the earlier steps of the prompt
  from the cache with `NF.segmented_attention`, with the same window. Without
  segmented prefill, a prefill step attends only to its own tokens, so the
  factory refuses `max_num_batched_tokens < max_model_len` then.
- Decode runs the fused `NF.attention_decode` kernel, which writes the new K/V
  into the cache (`update_cache=True`). The model passes the shared block
  table and slots of vLLM; `NF.attention_decode` builds their per-head form
  for the kernel. For a sliding layer, the model runner trims the block table
  to the blocks of the window and gives the offset of the first kept block
  (`swa_kv_pos_offset`). The model moves the positions into that frame and
  passes the window start (`swa_start_pos_ids`) to the kernel.

## Feature Status

Device coverage comes from the vLLM Neuron 0.32.0.1.3.0 run in the validation
report of `../README.md` (TP 8 and LNC 1 on one `trn2.48xlarge`).

| Feature | Status |
|---|---|
| Text generation | Supported. The integration test validates the logits at TP 8 and LNC 1 (3/3 prompts in each case), and the `vllm serve` smoke runs the README command. |
| Image and video input | Not supported. The vision tower is not implemented, and the factory does not declare vLLM's multimodal interface, so vLLM serves the checkpoint as a text model. |
| Tensor parallelism | The code supports TP sizes that divide the 16 Q heads, are a divisor or a multiple of the 8 KV heads, and divide the 6144 MLP columns and the 262144-entry vocabulary (TP 1, 2, 4, 8 and 16). The integration test runs TP 8. TP 2 runs in the CPU unit tests with a tiny model; TP 8 is only built there (on the meta device). |
| Sliding-window attention | The integration test runs a 4,602-token prompt across the 4096-token window, in single-step prefill and in decode with the trimmed block tables, at batch 1 and batch 4. The `vllm serve` long-prompt smoke runs a 7,082-token prompt and 1,024 decode steps, and checks only the token counts. The CPU unit tests run a tiny model with a 256-token window: a decoder layer against HF, and the full vLLM pipeline at TP 2 with prompts of 300 to 900 tokens. |
| Context length | The integration test validates the logits up to 4,618 positions at an 8192-token model length. The `vllm serve` long-prompt smoke reaches 8,106 positions and checks only the token counts. Longer contexts and other model lengths are untested. |
| Single-step prefill (segmented prefill off) | The integration test and the serve command use it: each prompt prefills in one step, padded to the 8192-token prefill bucket. |
| Chunked prefill with segmented prefill | Runs in the CPU unit tests only (a 900-token prompt in two 512-token steps at TP 2), not on Neuron. |
| Batch size | The integration test runs batch 1 and batch 4, with the same prompt in every row. The CPU unit tests also run a batch of two different prompts. Other batch sizes are untested. |
| On-device sampling | The integration test and the serve command use greedy on-device sampling (`all_greedy`). Other sampling settings are untested. |
| Quantization | Not supported. The config refuses a dtype other than BF16, and the factory a `quantization_config` and a `neuron_config` quantization other than `bf16`. |
| FP8 KV cache | Not supported. The factory refuses a KV cache dtype other than BF16. |
| RoPE types | `default` only, with M-RoPE sections that add up to `head_dim / 2`. The config refuses any other type. |
| Tied embeddings | The reference checkpoint ties the LM head to the embedding (no `lm_head.weight` tensor). The weight mapping also supports an untied checkpoint, which is untested. |
| Prefix caching | Untested. The integration test and the serve command run with prefix caching off (vLLM Neuron needs segmented prefill for it). |
| Speculative decoding | Untested. The forward keeps the plugin's rejection-sampling step. |
| LoRA, pipeline parallelism | Not supported. The implementation has no code for them. |

## Kernel Paths

Each main path goes through an `NF` API, which uses its NKI kernel when its
eligibility check passes and its torch fallback otherwise. In CPU mode
(`VLLM_NEURON_CPU_MODE=1`) the APIs take the torch fallback.

| Phase | Operation | API |
|---|---|---|
| Prefill | QKV projection with RoPE (identity cos/sin on a full layer) | `NF.qkv_proj` |
| Prefill | Causal attention, with the window on a sliding layer, single step | `NF.flash_attention` |
| Prefill | Attention over the paged cache (segmented prefill) | `NF.segmented_attention` |
| Prefill | Output projection | `NF.o_proj` |
| Prefill and decode | SwiGLU MLP | `NF.mlp` |
| Decode | QKV projection, RoPE, attention over the paged cache, cache update and output projection | `NF.attention_decode` |
| Both | LayerNorm (FP32, torch) | `CohereCompassLayerNorm` |
| Both | Embedding (vocabulary sharded) | `VocabDimShardedEmbedding` |
| Both | LM head (vocabulary sharded), logit scale and greedy sampling | `ColumnParallelLinear`, `Sampler` |

## Weight loading

The checkpoint stores the text decoder under `model.language_model.*` and no
`lm_head.weight`: the LM head reads `model.language_model.embed_tokens.weight`.
The separate Q, K and V weights load into one fused QKV weight through
`fused_qkv_weight_loader`, and the other tensors through
`sharding_weight_loader` and `sharding_weight_loader_with_padding` of
`vllm_neuron.utils.weight_loader`. Every parameter must map to a checkpoint
tensor: the load raises when one is missing. The `model.visual.*` tensors are
not mapped, so the load skips them.
