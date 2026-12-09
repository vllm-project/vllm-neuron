# K2 Horizon (`K2HorizonForCausalLM`)

This directory holds the native (`neuron_native`) implementation of the dense
K2 Horizon decoder for vLLM Neuron 0.32.0.1.3.0. The reference checkpoint is
`IFM/K2-Horizon-7B` (revision `4e551ff236eed827690a6804b6d360135347a835`).

The K2 Horizon config describes dense layers, MoE layers, attention with
routed value experts (MoVA), an attention output gate, Q/K norms and a
partial RoPE. K2-Horizon-7B uses only the dense subset, which is the Llama
decoder with a grouped RMSNorm and the Llama checkpoint tensor names.
`model.py` is adapted from the BF16 path of the plugin's Llama model
(`vllm_neuron/model/llama3/model.py` in vLLM Neuron 0.32.0.1.3.0), with the
classes renamed, the RMSNorm grouped, and only the BF16, TP and SP code kept.
`config.py` reads the K2 Horizon config, and `factory.py` refuses the settings
that the code does not implement.

## Architecture

| Item | Value (K2-Horizon-7B) |
|---|---|
| Registry name | `K2HorizonForCausalLM` |
| Decoder layers | 36, all dense (`mlp_only_layers` lists every layer, `num_experts` 0) |
| Hidden size | 4096 |
| Attention | GQA, 32 Q heads, 8 KV heads, head dimension 128, no bias, no Q/K norm, no output gate |
| MLP | SiLU gated (`down(silu(gate(x)) * up(x))`), intermediate size 12288, no bias |
| Normalization | Grouped RMSNorm (`layernorm_num_groups` 4, eps 1e-6), computed in FP32; see "Grouped RMSNorm" |
| Position embedding | RoPE, theta 10,000,000, default type, over the full head dim (`rope_head_dim` 128) |
| Vocabulary | 250624, untied LM head (the tokenizer has a token for each id) |
| Context | `max_position_embeddings` 524,288 in the config; the tests use a 2048-token model length |
| Dtype | BF16 (about 18.0 GB of weights) |

## Differences from the Llama model

- The RMSNorm is grouped (see "Grouped RMSNorm").
- RoPE uses the default frequencies with `rope_theta` from the config. The
  Llama 3.1 frequency scaling is removed.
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
  through `hoist_rope_parameters` of `vllm_neuron.model.config_utils`, and
  keeps the K2 Horizon fields that select MoE layers, MoVA attention, the
  output gate, Q/K norms and a partial RoPE, so that the factory can refuse
  them.

The kernels are the plugin's `NF` APIs (see "Kernel Paths").

## Grouped RMSNorm

Each RMSNorm of the model (`input_layernorm`, `post_attention_layernorm` and
the final `norm`) splits the 4096-dim hidden vector of a token into
`layernorm_num_groups` (4) groups of 1024 and divides each group by its own
root mean square, then multiplies the whole vector by one weight of 4096
values. With 1 group it is the Llama RMSNorm. As in the HF reference,
`K2HorizonRMSNorm` casts the input to FP32 for the mean of squares, the
scaling and the weight multiply, and casts the result back once. It is plain
torch code; in prefill each rank normalizes its sequence-parallel share of
the tokens. The CPU unit tests check it bit for bit against the remote
`K2HorizonRMSNorm` of the checkpoint, in FP32 and in BF16.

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
  slot (-1) is out of range.

## Feature Status

| Feature | Status |
|---|---|
| Tensor parallelism | TP sizes that divide the 32 Q heads, the 12288 MLP columns and the 250624-entry vocabulary and are a divisor or a multiple of the 8 KV heads (TP 1, 2, 4, 8, 16 and 32). TP 8 at LNC 1 runs on Neuron (integration test and serve smokes); TP 2 and TP 8 run in the CPU unit tests. Other sizes are untested. |
| Sequence parallelism (prefill) | Attention and MLP all-gather before and reduce-scatter after. Covered by the integration test at TP 8 on Neuron and by the CPU unit tests at TP 2 and TP 8. |
| Context length | Up to `max_position_embeddings` in the code. Tested at a 2048-token model length: logit validation for two short prompts, and a serve smoke with a 1,465-token prompt and 512 generated tokens. Longer prompts and model lengths are untested. |
| Single-step prefill (segmented prefill off) | Each prompt prefills in one step, padded to the prefill bucket. Covered by the integration test and the serve smokes on Neuron and by the CPU unit tests. |
| Chunked prefill with segmented prefill | CPU unit tests only (NKI kernels in the simulator and torch fallbacks). |
| On-device sampling | Greedy (`all_greedy`) in the tests. Other sampling settings are untested. |
| Batch size | Batch 1 and 4 in the logit test, with the same prompt in every row; the serve smoke also sends one batched request of three different prompts. |
| Quantization, FP8 KV cache | Not supported; the factory refuses them. |
| MoE layers, MoVA attention, attention output gate, Q/K norms, partial RoPE | Not supported; the factory refuses them. |
| Bias, sliding window, tied embeddings | Not supported; the factory refuses `attention_bias`, `use_sliding_window` and `tie_word_embeddings`. |
| RoPE types | `default` only. |
| Prefix caching | Untested; every test has it off. |
| Prompt embeddings | Not supported. The model raises a `ValueError` for `inputs_embeds`. |
| Speculative decoding | Untested. The forward keeps the plugin's rejection-sampling step; there are no Eagle3 hidden-state outputs. |
| LoRA, pipeline parallelism | Not supported. |

## Kernel Paths

Each main path goes through an `NF` API, which uses its NKI kernel when its
eligibility check passes and its torch fallback otherwise. In CPU mode
(`VLLM_NEURON_CPU_MODE=1`) the APIs take the torch fallback, unless the NKI
simulator is on (`NKI_SIMULATOR=1`).

| Phase | Operation | API |
|---|---|---|
| Prefill | QKV projection with RoPE (and the cache write, segmented prefill) | `NF.qkv_proj` |
| Prefill | Causal attention, single step | `NF.flash_attention` |
| Prefill | Attention over the paged cache (segmented prefill) | `NF.segmented_attention` |
| Prefill | Output projection | `NF.o_proj` |
| Decode | Causal mask | `NF.gen_attention_decode_mask` |
| Decode | QKV, RoPE, cache update, attention, output projection | `NF.attention_decode` |
| Prefill and decode | MLP | `NF.mlp` |
| Prefill and decode | Grouped RMSNorm | torch operations |
