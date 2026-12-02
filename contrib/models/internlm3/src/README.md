# InternLM3 (`InternLM3ForCausalLM`)

This directory holds the native (`neuron_native`) implementation of InternLM3
for vLLM Neuron 0.32.0.1.3.0. The reference checkpoint is
`internlm/internlm3-8b-instruct` (revision
`28c99415adaf61767bd1c619f4f99f308fdfd223`).

InternLM3 is a dense, text-only decoder with the Llama layout and the Llama
checkpoint tensor names. `model.py` is adapted from the BF16 path of the
plugin's Llama model (`vllm_neuron/model/llama3/model.py` in vLLM Neuron
0.32.0.1.3.0), with the classes renamed. It is a copy and not an import,
because a contrib folder does not import another model's package; the copy
keeps only the BF16, TP and SP code that this checkpoint uses (see
"Differences from the Llama model"). `config.py` reads the InternLM3 config,
and `factory.py` refuses the settings that the code does not implement.

## Architecture

| Item | Value (internlm3-8b-instruct) |
|---|---|
| Registry name | `InternLM3ForCausalLM` |
| Decoder layers | 48 |
| Hidden size | 4096 |
| Attention | GQA, 32 Q heads, 2 KV heads, head dimension 128, no bias (`qkv_bias: false`, `bias: false`) |
| MLP | SiLU gated (`down(silu(gate(x)) * up(x))`), intermediate size 10240, no bias |
| Normalization | RMSNorm (eps 1e-5), computed in FP32 |
| Position embedding | RoPE, theta 50,000,000, dynamic NTK scaling (factor 6) over 32768 positions; see "RoPE" |
| Vocabulary | 128512, untied LM head (the tokenizer decodes 128133 ids) |
| Dtype | BF16 (about 17.6 GB of weights) |

## Differences from the Llama model

- RoPE uses the default frequencies with `rope_theta` from the config (see
  "RoPE"). The Llama 3.1 frequency scaling is removed.
- BF16 only. The quantized attention and MLP variants, their scale loaders
  and the FP8 KV cache are removed, and the factory refuses them.
- TP with sequence parallelism in prefill only. The attention, MLP,
  embedding and LM-head data parallelism, decode context parallelism, LoRA,
  the Eagle3 hidden-state outputs and split sampling are removed, and the
  factory refuses the `neuron_config` and engine settings that would need
  them.
- The prefill KV writes map padding slots through `paged_slot_indices` of
  `vllm_neuron.model.kv_cache` (see "KV cache").
- `config.py` reads the InternLM3 bias flags (`qkv_bias` for Q, K and V,
  `bias` for O and the MLP) and a transformers 5 config (`rope_parameters`,
  `dtype`) through `hoist_rope_parameters` of `vllm_neuron.model.config_utils`.

The folder copies no other plugin code. The kernels are the plugin's `NF`
APIs (see "Kernel Paths").

## RoPE

The checkpoint sets `rope_scaling: {"rope_type": "dynamic", "factor": 6.0}`.
The HF dynamic NTK scaling changes the RoPE base only for a sequence longer
than `max_position_embeddings` (32768 tokens); for a shorter sequence it is the
default RoPE with theta 50,000,000. `InternLM3RotaryEmbedding` computes the
default tables, and the factory refuses a `max_model_len` above 32768, so the
tables are exact for every position the engine can reach. The CPU unit tests
check the tables against the remote rotary embedding of the checkpoint at
every position up to 32767, and check that the remote tables change past
32768 positions. On Neuron, only a 2048-token model length has run: the
integration test (short prompts) and the serve smoke (up to 1,966 positions,
with no logit check).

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

| Feature | Status |
|---|---|
| Tensor parallelism | The code supports TP sizes that divide the 32 Q heads, are a divisor or a multiple of the 2 KV heads, and divide the 10240 MLP columns and the 128512-entry vocabulary (TP 1, 2, 4, 8, 16 and 32). TP 4 at LNC 1 passed the integration test and the serve smoke on vLLM Neuron 0.32.0.1.3.0 (one `trn2.48xlarge`): 8 Q heads and 1 KV head per rank, each KV head on 2 ranks. TP 2 and TP 4 run in the CPU unit tests; TP 8 is only built there (on the meta device). |
| Sequence parallelism (prefill) | Supported by the code: attention and MLP all-gather before and reduce-scatter after. Ran in the integration test and the serve smoke at TP 4. |
| Context length | The integration test validates the logits of two short prompts (7 and 13 tokens, 16 generated tokens each) at a 2048-token model length. The serve smoke ran one 1,454-token prompt with 512 generated tokens at the same model length, with no logit or text check. The accuracy of longer prompts, and model lengths other than 2048 up to 32768, are untested on Neuron. The factory refuses a model length above 32768. |
| Single-step prefill (segmented prefill off) | Ran in the integration test and the serve smoke: each prompt prefills in one step, padded to the 2048-token prefill bucket. |
| Chunked prefill with segmented prefill | Runs in the CPU unit tests only (attention layer, NKI kernels in the simulator and torch fallbacks), not on Neuron. |
| On-device sampling | The integration test and the serve smoke ran greedy on-device sampling (`all_greedy`). Other sampling settings are untested. |
| Batch size | The integration test ran batch 1 and batch 4, with the same prompt in every row of a batch. The serve smoke ran one request with 3 different prompts, with no reference check. Other batch sizes, and the logits of batches of different prompts, are untested. |
| Quantization | Not supported. The factory refuses a non-BF16 checkpoint, a `quantization_config` and a `neuron_config` quantization other than `bf16`. |
| FP8 KV cache | Not supported. The factory refuses a KV cache dtype other than BF16 and `fp8_packed_kv`. |
| Bias, tied embeddings | Not supported. The factory refuses `qkv_bias: true`, `bias: true` and `tie_word_embeddings: true`. |
| RoPE types | `default`, and `dynamic` within `max_position_embeddings`. The factory refuses other types. |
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
| Prefill | QKV projection with RoPE (and the cache write, segmented prefill) | `NF.qkv_proj` |
| Prefill | Causal attention, single step | `NF.flash_attention` |
| Prefill | Attention over the paged cache (segmented prefill) | `NF.segmented_attention` |
| Prefill | Output projection | `NF.o_proj` |
| Decode | Causal mask | `NF.gen_attention_decode_mask` |
| Decode | QKV, RoPE, cache update, attention, output projection | `NF.attention_decode` |
| Prefill and decode | MLP | `NF.mlp` |

At TP 4 the MLP of each rank has 2560 intermediate columns, which the prefill
MLP kernel accepts. At TP 2 a rank has 5120 columns, more than the PSUM bank
limit of the prefill MLP kernel at hidden size 4096 (8 tiles of 512 columns),
so `NF.mlp` would run its torch fallback for prefill there. TP 2 is not tested
on Neuron.
