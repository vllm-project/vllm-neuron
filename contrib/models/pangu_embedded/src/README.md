# openPangu-Embedded (`PanguEmbeddedForCausalLM`)

This directory holds the native (`neuron_native`) implementation of
openPangu-Embedded for vLLM Neuron 0.32.0.1.3.0. The reference checkpoint is
`FreedomIntelligence/openPangu-Embedded-7B-V1.1` (revision
`67013c4c5cd7467546e72cbc254ceac03f333cf7`).

openPangu-Embedded is a dense, text-only decoder with the Llama layout and the
Llama checkpoint tensor names, plus a bias on the Q, K, V and O projections.
`model.py` is adapted from the BF16 path of the plugin's Llama model
(`vllm_neuron/model/llama3/model.py` in vLLM Neuron 0.32.0.1.3.0), with the
classes renamed and the projection biases added. It is a copy and not an
import, because a contrib folder does not import another model's package; the
copy keeps only the BF16, TP and SP code that this checkpoint uses (see
"Differences from the Llama model"). `config.py` reads the PanguEmbedded
config, `factory.py` refuses the settings that the code does not implement,
and `weight_loaders.py` holds the one loader that the plugin does not ship
(see "Weight loading").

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
- TP with sequence parallelism in prefill only. The attention, MLP,
  embedding and LM-head data parallelism, decode context parallelism, LoRA,
  the Eagle3 hidden-state outputs and split sampling are removed, and the
  factory refuses the `neuron_config` and engine settings that would need
  them.
- The prefill KV writes map padding slots through `paged_slot_indices` of
  `vllm_neuron.model.kv_cache` (see "KV cache").
- `config.py` reads the PanguEmbedded bias flags and a transformers 5 config
  (`rope_parameters`, `dtype`) through `hoist_rope_parameters` of
  `vllm_neuron.model.config_utils`.

The collectives (the TP all-gather, reduce-scatter and all-reduce) are the
plugin's, in the model dtype (BF16), as in the Llama model.

## Projection biases

`config.py` follows the rule of vLLM's own PanguEmbedded model
(`vllm/model_executor/models/openpangu.py`): the Q/K/V bias and the O bias are
on when `attention_bias` or `bias` is true, and a `qkv_bias` key, when the
config has one, sets the Q/K/V bias alone. The pinned checkpoint has
`bias: true`, so both are on.

- Q/K/V: each rank holds the fused `[q | k | v]` bias of its heads, in the
  column order of the fused QKV weight. `NF.qkv_proj` (prefill) and
  `NF.attention_decode` (decode) add it after the projection and before RoPE,
  as the HF model does.
- O: each rank holds `o_bias / TP` (`scaled_bias_loader` of
  `vllm_neuron.utils.weight_loader`). `NF.o_proj` (prefill) and
  `NF.attention_decode` (decode) add it to the partial output of the rank,
  and the TP reduce-scatter (prefill) or all-reduce (decode) that sums the
  partial outputs restores the full bias once.

## Weight loading

The checkpoint stores separate Q, K and V weights and biases. The weights
load through `fused_qkv_weight_loader` of `vllm_neuron.utils.weight_loader`.
The plugin has no loader for 1-D Q, K and V biases, so `weight_loaders.py`
adds `fused_qkv_bias_loader`, which gives each rank the same Q and KV head
slices as `fused_qkv_weight_loader` gives its weight columns (a KV head that
is on several ranks goes to each of them). The other tensors load through the
plugin's `sharding_weight_loader` and `scaled_bias_loader`, and the
embedding through `VocabDimShardedEmbedding`.

The checkpoint also stores a RoPE buffer in each layer
(`self_attn.rotary_emb.inv_freq`). Neither the HF models nor this
implementation load it: the frequencies come from `rope_theta`.

## KV cache

- The KV cache is BF16. The factory refuses an FP8 KV cache.
- Single-step prefill writes K/V into the paged cache through
  `paged_slot_indices`, so a padding slot (-1) goes to the null block.
- Segmented prefill (`kv_segment_size_buckets` set) writes K/V inside the
  QKV kernel (`NF.qkv_proj` with the cache). The kernel takes flat slots,
  which `model.py` rebuilds from the `paged_slot_indices` block and position
  indices, so a padding slot also goes to the null block. Each step then
  attends to the earlier steps of its prompt through the cache
  (`NF.segmented_attention`).
- Without segmented prefill, a prefill step attends only to its own tokens
  (`NF.flash_attention`), so the factory refuses a configuration where a
  prompt can prefill in more than one step (`max_num_batched_tokens <
  max_model_len`).
- Decode builds the causal mask once per step with
  `NF.gen_attention_decode_mask` and passes vLLM's shared 2D block table to
  `NF.attention_decode`, which writes the new K/V into the cache
  (`update_cache=True`). The slots go to the kernel as uint32, so a padding
  slot (-1) is out of range: the NKI kernel skips it, and the torch fallback
  writes it to the last cache slot.

## Feature Status

Device results for vLLM Neuron 0.32.0.1.3.0 are pending (see the validation
report in `../README.md`). The rows below say what the code supports and what
the CPU unit tests cover.

| Feature | Status |
|---|---|
| Tensor parallelism | The code supports TP sizes that divide the 32 Q heads, are a divisor or a multiple of the 8 KV heads, and divide the 12800 MLP columns and the 153376-entry vocabulary (TP 1, 2, 4, 8, 16 and 32). The integration test runs TP 8 at LNC 1 (4 Q heads and 1 KV head per rank). TP 2 and TP 4 run in the CPU unit tests; TP 8 and TP 16 are only built there (on the meta device). |
| Sequence parallelism (prefill) | Supported by the code: attention and MLP all-gather before and reduce-scatter after. Runs in the CPU unit tests at TP 2 and TP 4. |
| Q/K/V and O bias | Supported. The CPU unit tests check the per-rank bias shards at TP 1 to 16, the bias load of a tiny checkpoint at TP 2 and TP 4, and the attention outputs with biases against the HF Llama attention with `attention_bias=True`. |
| Context length | The integration test validates the logits of two short prompts at a 2048-token model length. The accuracy of longer prompts, and model lengths other than 2048 up to 32768, are untested. |
| Single-step prefill (segmented prefill off) | The integration test and the serve command use it: each prompt prefills in one step, padded to the 2048-token prefill bucket. |
| Chunked prefill with segmented prefill | Runs in the CPU unit tests only (attention layer, NKI kernels in the simulator and torch fallbacks), not on Neuron. |
| On-device sampling | The integration test uses greedy on-device sampling (`all_greedy`). Other sampling settings are untested. |
| Batch size | The integration test runs batch 1 and batch 4, with the same prompt in every row of a batch. Other batch sizes are untested. |
| Quantization | Not supported. The factory refuses a non-BF16 checkpoint, a `quantization_config` and a `neuron_config` quantization other than `bf16`. |
| FP8 KV cache | Not supported. The factory refuses a KV cache dtype other than BF16 and `fp8_packed_kv`. |
| MLP bias, tied embeddings | Not supported. The factory refuses `mlp_bias: true` and `tie_word_embeddings: true`. |
| RoPE types | `default` only. The factory and the model refuse RoPE scaling. |
| Other openPangu variants | Not supported. The factory refuses MLA attention (`kv_lora_rank`), routed experts (`n_routed_experts`), attention sinks (`param_sink_number`), sliding windows and `is_causal: false`, which vLLM's own model handles. |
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
| Prefill | QKV projection with the Q/K/V bias and RoPE (and the cache write, segmented prefill) | `NF.qkv_proj` |
| Prefill | Causal attention, single step | `NF.flash_attention` |
| Prefill | Attention over the paged cache (segmented prefill) | `NF.segmented_attention` |
| Prefill | Output projection with the per-rank O bias | `NF.o_proj` |
| Decode | Causal mask | `NF.gen_attention_decode_mask` |
| Decode | QKV with bias, RoPE, cache update, attention, output projection with bias | `NF.attention_decode` |
| Prefill and decode | MLP | `NF.mlp` |

At TP 8 the MLP of each rank has 1600 intermediate columns, which fit the
PSUM-bank limit of the prefill MLP kernel (4 tiles of 512 columns, at most 8).
The tiny end-to-end CPU test runs the model with the NKI simulator on
(`NKI_SIMULATOR=1`) at the same 1600 columns per rank (the tiny checkpoint at
TP 4), at a hidden size of 1024.
