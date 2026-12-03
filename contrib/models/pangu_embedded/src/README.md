# openPangu-Embedded (`PanguEmbeddedForCausalLM`)

This directory holds the native (`neuron_native`) implementation of
openPangu-Embedded for vLLM Neuron 0.32.0.1.3.0. The reference checkpoint is
`FreedomIntelligence/openPangu-Embedded-7B-V1.1` (revision
`67013c4c5cd7467546e72cbc254ceac03f333cf7`).

openPangu-Embedded is a dense, text-only decoder with the Llama layout and the
Llama checkpoint tensor names, plus a bias on the Q, K, V and O projections.
`model.py` is adapted from the BF16 path of the plugin's Llama model
(`vllm_neuron/model/llama3/model.py`): the classes are renamed, the projection
biases are added, and only the BF16, TP and SP code that this checkpoint uses
is kept, so that the folder does not import another model's package. `config.py` reads
the PanguEmbedded config, `factory.py` refuses the settings that the code does
not implement, and `weight_loaders.py` holds the fused Q/K/V bias loader.

## Architecture

| Item | Value (openPangu-Embedded-7B-V1.1) |
|---|---|
| Registry name | `PanguEmbeddedForCausalLM` |
| Decoder layers | 34 |
| Hidden size | 4096 |
| Attention | GQA, 32 Q heads, 8 KV heads, head dimension 128 (`hidden_size / num_attention_heads`; the config has no `head_dim`), a bias on the Q, K, V and O projections (`bias: true`) |
| MLP | SiLU gated (`down(silu(gate(x)) * up(x))`), intermediate size 12800, no bias |
| Normalization | RMSNorm (eps 1e-5), computed in FP32 |
| Position embedding | RoPE (rotate_half), theta 16,000,000, no scaling, `max_position_embeddings` 32768 |
| Vocabulary | 153376, untied LM head (the tokenizer decodes all 153376 ids) |
| Dtype | BF16 (about 16.1 GB of weights, about 8.0B parameters) |

## Differences from the Llama model

- A bias on the Q, K and V projections and on the O projection (see
  "Projection biases").
- RoPE uses the default frequencies with `rope_theta` from the config. The
  Llama 3.1 frequency scaling is removed, and the factory refuses any RoPE
  scaling.
- BF16 only. The quantized attention and MLP variants, their scale loaders
  and the FP8 KV cache are removed, and the factory refuses them.
- TP with sequence parallelism in prefill only. Attention, MLP, embedding and
  LM-head data parallelism, decode context parallelism, LoRA, the Eagle3
  hidden-state outputs and split sampling are removed, and the factory refuses
  the settings that would need them.
- The prefill KV writes map padding slots through `paged_slot_indices` (see
  "KV cache").
- `config.py` reads the PanguEmbedded bias flags, and a transformers 5 config
  (`rope_parameters`, `dtype`) through `hoist_rope_parameters` of
  `vllm_neuron.model.config_utils`.

The TP collectives (all-gather, reduce-scatter and all-reduce) are the
plugin's, in BF16, as in the Llama model.

## Projection biases

`config.py` follows the rule of vLLM's own model
(`vllm/model_executor/models/openpangu.py`): the Q/K/V and O biases are on when
`attention_bias` or `bias` is true, and a `qkv_bias` key, when present, sets
the Q/K/V bias alone. The pinned checkpoint has `bias: true`.

- Q/K/V: each rank holds the fused `[q | k | v]` bias of its heads, in the
  column order of the fused QKV weight. `NF.qkv_proj` (prefill) and
  `NF.attention_decode` (decode) add it after the projection and before RoPE,
  as the HF model does.
- O: each rank holds `o_bias / TP` (`scaled_bias_loader`). `NF.o_proj`
  (prefill) and `NF.attention_decode` (decode) add it to the rank's partial
  output, and the TP reduce-scatter or all-reduce restores the full bias once.

## Weight loading

The checkpoint stores separate Q, K and V weights and biases. The weights load
through the plugin's `fused_qkv_weight_loader`. The plugin has no loader for
1-D Q, K and V biases, so `weight_loaders.py` adds `fused_qkv_bias_loader`,
which gives each rank the same Q and KV head slices as its weight columns (a
KV head on several ranks goes to each of them). The other tensors load through
`sharding_weight_loader` and `scaled_bias_loader`, and the embedding through
`VocabDimShardedEmbedding`. The per-layer RoPE buffer
(`self_attn.rotary_emb.inv_freq`) is not loaded: the frequencies come from
`rope_theta`.

## KV cache

- The KV cache is BF16; the factory refuses an FP8 KV cache.
- Single-step prefill writes K/V through `paged_slot_indices`, so a padding
  slot (-1) goes to the null block.
- Segmented prefill (`kv_segment_size_buckets` set) writes K/V inside
  `NF.qkv_proj`, with flat slots rebuilt from the `paged_slot_indices` block
  and position indices, and each step attends to the earlier steps of its
  prompt through the cache (`NF.segmented_attention`).
- Without segmented prefill a prefill step attends only to its own tokens
  (`NF.flash_attention`), so the factory refuses
  `max_num_batched_tokens < max_model_len`.
- Decode builds the causal mask once per step with
  `NF.gen_attention_decode_mask` and passes vLLM's 2D block table to
  `NF.attention_decode`, which writes the new K/V into the cache. The slots go
  to the kernel as uint32, so a padding slot (-1) is out of range: the NKI
  kernel skips it, and the torch fallback writes it to the last cache slot.

## Feature Status

The integration test, the serve smoke and the CPU unit tests ran on vLLM
Neuron 0.32.0.1.3.0 at TP 8 and LNC 1 on one `trn2.48xlarge` (see the
validation report in `../README.md`). The rows below say what the code
supports and which of those runs covers it.

| Feature | Status |
|---|---|
| Tensor parallelism | TP sizes that divide the 32 Q heads, the 12800 MLP columns and the vocabulary and are a divisor or a multiple of the 8 KV heads (TP 1, 2, 4, 8, 16 and 32). The integration test runs TP 8 at LNC 1 (4 Q heads and 1 KV head per rank). TP 2 and TP 4 run in the CPU unit tests; TP 8 and TP 16 are only built there. |
| Sequence parallelism (prefill) | Supported; runs in the CPU unit tests at TP 2 and TP 4. |
| Q/K/V and O bias | Supported; the integration test runs the biased projections on device, and the CPU unit tests check the shards, the load and the attention outputs against the HF Llama attention with `attention_bias=True`. |
| Context length | The integration test validates the logits of two short prompts (7 and 12 tokens) at a 2048-token model length. The serve long-prompt smoke completes one 1,458-token prompt with 512 generated tokens, without a reference comparison. Logit accuracy for longer prompts and other model lengths up to 32768 is untested. |
| Single-step prefill | Used by the integration test and the serve smoke (prompts of up to 1,458 tokens), padded to the 2048-token prefill bucket. |
| Chunked prefill with segmented prefill | CPU unit tests only (NKI simulator and torch fallbacks). |
| On-device sampling, batch size | The integration test uses greedy sampling (`all_greedy`) at batch 1 and 4, with the same prompt in every row, and the serve smoke sends at most 3 prompts in one request. Other settings are untested. |
| Quantization, FP8 KV cache | Not supported; the factory refuses them. |
| MLP bias, tied embeddings, RoPE scaling | Not supported; the factory refuses them. |
| Other openPangu variants | Not supported; the factory refuses MLA attention, routed experts, attention sinks, sliding windows and `is_causal: false`. |
| Prefix caching, speculative decoding | Untested. The forward keeps the plugin's rejection-sampling step and has no Eagle3 hidden-state outputs. |
| Prompt embeddings | Not supported; the model raises a `ValueError` for `inputs_embeds`. |
| LoRA, pipeline parallelism | Not supported; no code for them. |

## Kernel Paths

Each path goes through an `NF` API, which uses its NKI kernel when its
eligibility check passes and its torch fallback otherwise. In CPU mode
(`VLLM_NEURON_CPU_MODE=1`) the APIs take the torch fallback unless the NKI
simulator is on (`NKI_SIMULATOR=1`).

| Phase | Operation | API |
|---|---|---|
| Prefill | QKV projection with the Q/K/V bias and RoPE (and the cache write, segmented prefill) | `NF.qkv_proj` |
| Prefill | Causal attention, single step | `NF.flash_attention` |
| Prefill | Attention over the paged cache (segmented prefill) | `NF.segmented_attention` |
| Prefill | Output projection with the per-rank O bias | `NF.o_proj` |
| Decode | Causal mask | `NF.gen_attention_decode_mask` |
| Decode | QKV with bias, RoPE, cache update, attention, output projection with bias | `NF.attention_decode` |
| Prefill and decode | MLP | `NF.mlp` |

At TP 8 each rank's MLP has 1600 intermediate columns, which fit the PSUM-bank
limit of the prefill MLP kernel (4 tiles of 512 columns, at most 8). The tiny
end-to-end CPU test runs the NKI simulator at the same 1600 columns per rank.
