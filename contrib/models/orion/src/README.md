# Orion (`OrionForCausalLM`)

This directory holds the native (`neuron_native`) implementation of Orion for
vLLM Neuron 0.32.0.1.3.0. The reference checkpoint is
`OrionStarAI/Orion-14B-Base` (revision
`b988a511e9c880a465e704c57e3f297a3e7ef282`).

Orion is a dense, text-only decoder with the Llama block structure, LayerNorm
in place of RMSNorm, and multi-head attention. `model.py` follows the BF16
dense decoders of the plugin (`vllm_neuron/model/llama3/model.py`, and the
decode path for more than one KV head per rank of
`vllm_neuron/model/qwen3/model.py`, in vLLM Neuron 0.32.0.1.3.0), with only the
BF16, TP and SP code. `config.py` reads the Orion config, `factory.py` refuses
the settings that the code does not implement, and `bin_checkpoint.py` loads
the weights from the PyTorch `.bin` shards of the checkpoint.

## Architecture

| Item | Value (Orion-14B-Base) |
|---|---|
| Registry name | `OrionForCausalLM` |
| Decoder layers | 40 |
| Hidden size | 5120 |
| Attention | MHA, 40 Q heads, 40 KV heads, head dimension 128, no bias (`attention_bias: false`) |
| MLP | SiLU gated (`down(silu(gate(x)) * up(x))`), intermediate size 15360, no bias |
| Normalization | LayerNorm with weight and bias (eps 1e-5, named `rms_norm_eps` in the config), computed in FP32 |
| Position embedding | RoPE (`rotate_half`), theta 10000, no scaling, 4096 positions (`max_position_embeddings`) |
| Vocabulary | 84608, untied LM head (the tokenizer decodes the same 84608 ids) |
| Dtype | BF16 (about 29.0 GB of weights in two `pytorch_model-*.bin` shards) |

## Differences from the Llama decoder

- Each norm (input, post-attention and final) is `OrionLayerNorm`, a LayerNorm
  with a weight and a bias, as `nn.LayerNorm` in the HF model. The decode
  megakernel fuses only RMSNorm, so the decoder layer applies the input norm
  before `NF.attention_decode`.
- Multi-head attention. Each rank holds the same number of query and KV
  heads, and the TP degree must leave at least 2 KV heads on each rank (see
  "KV cache").
- RoPE uses the default frequencies with `rope_theta` from the config. The
  factory refuses any `rope_scaling`.
- BF16 only. The factory refuses quantized checkpoints and an FP8 KV cache.
- TP with sequence parallelism in prefill only. The factory refuses
  data-parallel `neuron_config` sizes and decode context parallelism.
- `config.py` reads a transformers 5 config, which writes the plain RoPE as
  `{"rope_type": "default", "rope_theta": ...}` and the dtype as `dtype`,
  through `hoist_rope_parameters` of `vllm_neuron.model.config_utils`.

## Weight loading

The checkpoint ships its weights only as PyTorch `.bin` shards
(`pytorch_model-00001-of-00002.bin`, `pytorch_model-00002-of-00002.bin` and
`pytorch_model.bin.index.json`). `SafetensorsCheckpoint` of
`vllm_neuron/utils/checkpoints.py` reads only `.safetensors` files, so
`bin_checkpoint.py` gives the same per-parameter load over the `.bin` files.
It is adapted from `SafetensorsCheckpoint.load_sharded`: it memory-maps each
shard with `torch.load(mmap=True, weights_only=True)`, gives each parameter's
weight loader (`vllm_neuron.utils.weight_loader`) the slices of its
checkpoint keys, and moves the result to the device. It does not copy the
rest of the checkpoint module. For a Hub model id, it downloads the `.bin`
files at the revision of the engine config (`--revision`). `load_weights`
refuses a checkpoint tensor that no parameter uses, except the RoPE
`inv_freq` buffers of the HF checkpoint.

## KV cache

- The KV cache is BF16, 4D (`[num_blocks, kv_heads, block_size, head_dim]`).
  The factory refuses an FP8 KV cache.
- Prefill writes K/V into the paged cache through `paged_slot_indices` of
  `vllm_neuron.model.kv_cache`, so a padding slot (-1) goes to the null
  block.
- With segmented prefill (`kv_segment_size_buckets` set), each step attends to
  the earlier steps of its prompt through the cache (`NF.segmented_attention`).
  Without it, a prefill step attends only to its own tokens
  (`NF.flash_attention`), so the factory refuses a configuration where a
  prompt can prefill in more than one step (`max_num_batched_tokens <
  max_model_len`).
- Decode builds the causal mask per layer with `NF.gen_attention_decode_mask`
  for the KV head count of the cache, and passes vLLM's shared 2D block table
  to `NF.attention_decode`, which builds the per-head kernel table. The kernel
  returns the new K/V (`update_cache=False`), and `scatter_new_kv` of
  `vllm_neuron.model.kv_cache` writes them; it maps a padding slot (-1) to
  the null block. `scatter_new_kv` needs 2 or more KV heads per rank.

## Feature Status

| Feature | Status |
|---|---|
| Tensor parallelism | TP sizes that divide the 40 heads, the 15360 MLP columns and the 84608-entry vocabulary and leave at least 2 KV heads per rank (TP 1, 2, 4 and 8). TP 8 at LNC 1 ran on Neuron with vLLM Neuron 0.32.0.1.3.0 (logit test and serve smokes). TP 2 runs in the CPU unit tests, and TP 4 is only built there; TP 1, 2 and 4 are untested on Neuron. |
| Sequence parallelism (prefill) | Attention and MLP all-gather before and reduce-scatter after. |
| Context length | 4096 (`max_position_embeddings`). The logit test runs a 4096-token model length with short prompts only. The long-prompt serve smoke ran a 3,001-token prompt and 1,024 generated tokens (4,025 positions) with no reference check; longer prompts are untested. |
| Single-step prefill (segmented prefill off) | Ran on Neuron in the logit test and the serve smokes: each prompt prefills in one step, padded to the 4096-token prefill bucket. |
| Chunked prefill with segmented prefill | CPU unit tests only (NKI kernels in the simulator and torch fallbacks). |
| On-device sampling | Greedy (`all_greedy`) in the tests. Other sampling settings are untested. |
| Batch size | Batch 1 and 4 in the logit test, with the same prompt in every row. The serve smoke also sent one request with three different prompts, with no reference check. |
| `.bin` checkpoint shards | Implemented (`bin_checkpoint.py`); CPU unit tests, and the Neuron runs load the two shards of the pinned checkpoint. A `.safetensors` checkpoint is not read. |
| Quantization, FP8 KV cache | Not supported; the factory refuses them. |
| Bias, tied embeddings, RoPE scaling, `pretraining_tp` > 1 | Not supported; the factory refuses them. |
| Prefix caching | Untested; every configuration in the tests has it off. |
| Prompt embeddings | Not supported. The model raises a `ValueError` for `inputs_embeds`. |
| Speculative decoding | Untested. The forward keeps the plugin's rejection-sampling step. |
| LoRA, pipeline parallelism | Not supported. |

## Kernel Paths

Each main path goes through an `NF` API, which uses its NKI kernel when its
eligibility check passes and its torch fallback otherwise. In CPU mode
(`VLLM_NEURON_CPU_MODE=1`) the APIs take the torch fallback, unless the NKI
simulator is on (`NKI_SIMULATOR=1`).

| Phase | Operation | API |
|---|---|---|
| Prefill | QKV projection with RoPE | `NF.qkv_proj` |
| Prefill | Causal attention, single step | `NF.flash_attention` |
| Prefill | Attention over the paged cache (segmented prefill) | `NF.segmented_attention` |
| Prefill | Output projection | `NF.o_proj` |
| Decode | Causal mask | `NF.gen_attention_decode_mask` |
| Decode | QKV, RoPE, attention, output projection | `NF.attention_decode` |
| Decode | KV cache write | `scatter_new_kv` |
| Prefill and decode | MLP | `NF.mlp` |

The NKI kernel of `NF.attention_decode` returns the new K as
`[head_dim, B, kv_heads, S]` and the torch fallback as
`[head_dim, B * kv_heads, S]`; `forward_decode` reshapes the second to the
first before `scatter_new_kv`.
