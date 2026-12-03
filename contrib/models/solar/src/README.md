# Solar Pro (`SolarForCausalLM`)

This directory holds the native (`neuron_native`) implementation of Solar Pro
for vLLM Neuron 0.32.0.1.3.0. The reference checkpoint is
`upstage/solar-pro-preview-instruct` (revision
`dd4bcf7006df9b1ce3f87711e702e4063832aae3`).

Solar Pro is a dense, text-only decoder with the Llama layout and the Llama
checkpoint tensor names, plus block skip connections between decoder layers.
`model.py` is adapted from the BF16 path of the plugin's Llama model
(`vllm_neuron/model/llama3/model.py` in vLLM Neuron 0.32.0.1.3.0), with the
classes renamed. It is a copy and not an import, because a contrib folder
does not import another model's package; the copy keeps only the BF16, TP and
SP code that this checkpoint uses (see "Differences from the Llama model").
`config.py` reads the Solar config, and `factory.py` refuses the settings
that the code does not implement.

## Architecture

| Item | Value (solar-pro-preview-instruct) |
|---|---|
| Registry name | `SolarForCausalLM` |
| Decoder layers | 64 |
| Hidden size | 5120 |
| Attention | GQA, 40 Q heads, 10 KV heads, head dimension 128 (`hidden_size / num_attention_heads`; the config has no `head_dim`), no bias |
| Sliding window | 2047 in the config; not applied (see "Sliding window") |
| MLP | SiLU gated (`down(silu(gate(x)) * up(x))`), intermediate size 17920, no bias |
| Block skip connections | Store before layers 12, 20, 32 and 44 (`bskcn_1`) and 20 and 32 (`bskcn_2`); blend before layers 16, 24, 36 and 48 (`bskcn_3`) and 28 and 40 (`bskcn_4`), with the eval weight `bskcn_tv[1]` = 0.8 |
| Normalization | RMSNorm (eps 1e-5), computed in FP32 |
| Position embedding | RoPE (rotate_half), theta 10,000, no scaling, `max_position_embeddings` 4096 |
| Vocabulary | 32128, untied LM head (the tokenizer decodes all 32128 ids) |
| Dtype | BF16 (about 44.3 GB of weights, about 22.1B parameters) |

## Differences from the Llama model

- Block skip connections (see "Block skip connections").
- Zero-padded KV groups for TP sizes that do not split the heads (see
  "Head padding").
- A padded vocabulary for TP sizes that do not divide 32128 (see
  "Vocabulary padding").
- RoPE uses the default frequencies with `rope_theta` from the config. It is
  applied in torch after the QKV projection, in the model dtype, with the
  frequencies computed in FP32, as in the HF model. The Llama 3.1 frequency
  scaling is removed, and the factory refuses any RoPE scaling.
- BF16 only. The quantized attention and MLP variants, their scale loaders
  and the FP8 KV cache are removed, and the factory refuses them.
- TP with sequence parallelism in prefill only. The attention, MLP,
  embedding and LM-head data parallelism, decode context parallelism, LoRA,
  the Eagle3 hidden-state outputs and split sampling are removed, and the
  factory refuses the `neuron_config` and engine settings that would need
  them.
- The prefill KV writes map padding slots through `paged_slot_indices` of
  `vllm_neuron.model.kv_cache` (see "KV cache").
- `config.py` reads a transformers 5 config (`rope_parameters`, `dtype`)
  through `hoist_rope_parameters` of `vllm_neuron.model.config_utils`.

The collectives (the TP all-gather, reduce-scatter and all-reduce) are the
plugin's, in the model dtype (BF16), as in the Llama model.

## Block skip connections

Before decoder layer `i`, `apply_block_skip_connections` runs the four steps
of the layer loop of the checkpoint's `SolarModel.forward`, in its order:

1. `i` in `bskcn_1`: store the residual stream as `b1`.
2. `i` in `bskcn_2`: store the residual stream as `b2`.
3. `i` in `bskcn_3`: `hidden = b1 * tv + hidden * (1 - tv)`.
4. `i` in `bskcn_4`: `hidden = b2 * tv + hidden * (1 - tv)`.

`tv` is `bskcn_tv[1]`, the value the checkpoint's model uses in eval mode.
The blend is elementwise, so in prefill each rank blends its own
sequence-parallel slice of the residual stream, and the stored states stay
on the rank. The factory refuses a layer index outside the model, a blend
with no earlier store, and a `bskcn_tv` without two values.

## Head padding

vLLM accepts a TP size that divides the 40 query heads. The model also needs
the KV heads to split: their count must divide by the TP size, or the TP size
by it (a KV head is then replicated). When that does not hold,
`padded_head_counts` adds zero KV groups of the same group size (4 query
heads per KV head) until it does. At TP 8 the model has 64 query heads and 16
KV heads: each rank holds 8 query heads and 2 KV heads, ranks 0 to 4 hold the
40 real query heads and the 10 real KV heads, and ranks 5 to 7 hold only zero
heads.

`padded_qkv_weight_loader` and `padded_o_proj_weight_loader` read the rows of
the real heads of a rank from the checkpoint and fill the rows of the zero
heads with zeros. A zero head has zero Q, K and V, so its attention output is
the mean of zero values, and its `o_proj` rows are zero, so it adds nothing
to the layer output. The KV cache spec (`get_kv_spec`) and the decode mask use
the padded per-rank KV head count.

## Vocabulary padding

When the TP size does not divide 32128, the embedding (`VocabDimShardedEmbedding`)
and the LM head pad each rank to `ceil(32128 / TP)` rows. The LM head sets the
logits of the padding columns to the dtype minimum (`mask_padded_vocab`),
pads a sampler logit mask to the padded width (`_pad_logit_mask`), and slices
the gathered logits back to 32128 columns. At TP 8 each rank holds 4016 rows
and there are no padding columns.

## Sliding window

The config has a 2047-token sliding window. The checkpoint's attention masks
a key only when its distance to the query is 2047 or more, so at a model
length of at most 2047 the window masks no key, and full causal attention is
exact. The model uses full causal attention (the KV cache spec has no sliding
window), and the factory refuses a `max_model_len` above the window.

## KV cache

- The KV cache is BF16. The factory refuses an FP8 KV cache.
- Prefill writes K/V into the paged cache through `paged_slot_indices`, so a
  padding slot (-1) goes to the null block.
- With segmented prefill (`kv_segment_size_buckets` set), each step then
  attends to the earlier steps of its prompt through the cache
  (`NF.segmented_attention`).
- Without segmented prefill, a prefill step attends only to its own tokens
  (`NF.flash_attention`), so the factory refuses a configuration where a
  prompt can prefill in more than one step (`max_num_batched_tokens <
  max_model_len`).
- Decode builds the causal mask once per step with
  `NF.gen_attention_decode_mask` (for the per-rank KV head count of the
  cache) and passes vLLM's shared 2D block table to `NF.attention_decode`,
  which writes the new K/V into the cache (`update_cache=True`). The slots go
  to the kernel as uint32, so a padding slot (-1) is out of range: the NKI
  kernel skips it, and the torch fallback writes it to the last cache slot.

## Feature Status

The rows below say what the code supports and which tests cover it on vLLM
Neuron 0.32.0.1.3.0: the integration test and the two serve smokes on one
`trn2.48xlarge` at TP 8 and LNC 1 (see the validation report in
`../README.md`), and the CPU unit tests.

| Feature | Status |
|---|---|
| Tensor parallelism | The code supports TP sizes that divide the 40 Q heads and the 17920 MLP columns (TP 1, 2, 4, 5, 8, 10, 20 and 40), with zero KV-group padding where the KV heads do not split. The integration test and the serve smokes ran TP 8 at LNC 1 on Neuron (8 Q heads and 2 KV heads per rank after the padding). The tiny end-to-end CPU test runs TP 2 with the same per-rank head counts; the CPU unit tests load weights at TP 1, 2 and 4 and only build TP 20. Other TP sizes are untested on Neuron. |
| Sequence parallelism (prefill) | Supported: attention and MLP all-gather before and reduce-scatter after. Runs in every prefill at TP > 1: on Neuron at TP 8 in the integration test and the serve smokes, and in the tiny end-to-end CPU test at TP 2. |
| Block skip connections | Supported. The integration test validates the logits of the full model with them on Neuron at TP 8. The CPU unit tests check them against the layer loop of the checkpoint's model, and the tiny end-to-end CPU test runs them in the full model. |
| Head padding (zero KV groups) | Supported. The integration test runs it on Neuron at TP 8 (ranks 5 to 7 hold only zero heads). The CPU unit tests check the padded head counts, the QKV shards at TP 2, 4, 8 and 20 and the o_proj shards at TP 4 and 8, the shards that a tiny checkpoint loads at TP 2 and 4, and the tiny end-to-end CPU test runs a rank with a zero KV group. |
| Vocabulary padding | Supported by the code. The CPU unit tests check the logit mask and the sampler mask padding at TP 20 geometry. TP 8 has no padding columns. |
| Context length | The integration test validates the logits of two short prompts (6 and 11 tokens, 16 generated tokens each) at a 2040-token model length. The long-prompt serve smoke runs one 1,459-token prompt with 512 generated tokens and checks only the token counts and the finish reason. The accuracy of longer prompts, and model lengths other than 2040, are untested. Model lengths above 2047 are refused. |
| Single-step prefill (segmented prefill off) | Runs on Neuron in the integration test and the serve smokes: each prompt prefills in one step, padded to the 2040-token prefill bucket. |
| Chunked prefill with segmented prefill | Untested. |
| On-device sampling | The integration test and the serve smokes use greedy on-device sampling (`all_greedy`). Other sampling settings are untested. |
| Batch size | The integration test runs batch 1 and batch 4, with the same prompt in every row of a batch. The serve smoke sends one request with 3 different prompts, which is not compared with a reference. Other batch sizes are untested. |
| Quantization | Not supported. The factory refuses a non-BF16 checkpoint, a `quantization_config` and a `neuron_config` quantization other than `bf16`. |
| FP8 KV cache | Not supported. The factory refuses a KV cache dtype other than BF16 and `fp8_packed_kv`. |
| Projection biases, tied embeddings | Not supported. The factory refuses `attention_bias: true`, `mlp_bias: true` and `tie_word_embeddings: true`. |
| RoPE types | `default` only. The factory refuses RoPE scaling. |
| Sliding window | Not implemented; the factory refuses a model length at which it would mask a key (see "Sliding window"). |
| Prefix caching | Untested. The integration test and the serve command run with prefix caching off. |
| Prompt embeddings | Not supported. The model raises a `ValueError` for `inputs_embeds`. |
| Speculative decoding | Untested. The forward keeps the plugin's rejection-sampling step, and it has no Eagle3 hidden-state outputs. |
| LoRA, pipeline parallelism | Not supported. The implementation has no code for them. |

## Kernel Paths

Each main path goes through an `NF` API, which uses its NKI kernel when its
eligibility check passes and its torch fallback otherwise. In CPU mode
(`VLLM_NEURON_CPU_MODE=1`) the APIs take the torch fallback, unless the NKI
simulator is on (`NKI_SIMULATOR=1`).

| Phase | Operation | API |
|---|---|---|
| Prefill | QKV projection | `NF.qkv_proj` |
| Prefill | Causal attention, single step | `NF.flash_attention` |
| Prefill | Attention over the paged cache (segmented prefill) | `NF.segmented_attention` |
| Prefill | Output projection | `NF.o_proj` |
| Decode | Causal mask | `NF.gen_attention_decode_mask` |
| Decode | QKV, RoPE, cache update, attention, output projection | `NF.attention_decode` |
| Prefill and decode | MLP | `NF.mlp` |

At TP 8 the MLP of each rank has 2240 intermediate columns, which fit the
PSUM-bank limit of the prefill MLP kernel at LNC 1 (5 tiles of 512 columns,
at most 8).
