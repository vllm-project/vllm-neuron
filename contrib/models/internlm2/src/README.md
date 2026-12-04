# InternLM2 (`InternLM2ForCausalLM`)

This directory holds the native (`neuron_native`) implementation of InternLM2
for vLLM Neuron 0.32.0.1.3.0. The reference checkpoint is
`internlm/internlm2-7b` (revision `8fbef1b948aa2f021030c942308f123e9ffe58bf`).

InternLM2 is a dense, text-only decoder with the Llama layout. `model.py` is
adapted from the BF16 path of the plugin's Llama model
(`vllm_neuron/model/llama3/model.py` in vLLM Neuron 0.32.0.1.3.0), with the
classes renamed and only the BF16, TP and SP code kept. `checkpoint.py` reads
the InternLM2 checkpoint format (see "Checkpoint"), `config.py` reads the
InternLM2 config, and `factory.py` refuses the settings that the code does not
implement.

## Architecture

| Item | Value (internlm2-7b) |
|---|---|
| Registry name | `InternLM2ForCausalLM` |
| Decoder layers | 32 |
| Hidden size | 4096 |
| Attention | GQA, 32 Q heads, 8 KV heads, head dimension 128 (`hidden_size / num_attention_heads`; the config has no `head_dim` key), no bias (`bias: false`) |
| MLP | SiLU gated (`w2(silu(w1(x)) * w3(x))`), intermediate size 14336, no bias |
| Normalization | RMSNorm (eps 1e-5), computed in FP32 |
| Position embedding | RoPE, theta 1,000,000, no scaling (`rope_scaling: null`), `max_position_embeddings` 32768 |
| Vocabulary | 92544, untied output head (`output.weight`) |
| Checkpoint | BF16, about 15.5 GB in two `pytorch_model-*.bin` shards, Q, K and V of a layer in one grouped `attention.wqkv.weight` tensor |

## Differences from the Llama model

- Checkpoint: the InternLM2 tensor names and the grouped `wqkv` tensor in
  `.bin` shards (see "Checkpoint").
- RoPE uses the default frequencies with `rope_theta` from the config. The
  Llama 3.1 frequency scaling is removed, and the factory refuses RoPE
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
- `config.py` sets the head size to `hidden_size / num_attention_heads` and
  reads a transformers 5 config (`rope_parameters`, `dtype`) through
  `hoist_rope_parameters` of `vllm_neuron.model.config_utils`.

The kernels are the plugin's `NF` APIs (see "Kernel Paths").

## Checkpoint

The published checkpoint has only `pytorch_model-*.bin` shards, and the
plugin's `SafetensorsCheckpoint` reads only `.safetensors` files. So
`checkpoint.py` has a small reader of its own instead of a copy of the plugin
loader:

- `InternLM2Checkpoint` memory-maps each `.bin` shard
  (`torch.load(mmap=True, weights_only=True)`), so a rank reads only the
  pages of the slices that it loads. A checkpoint with `.safetensors` files
  and the same tensor names is read through `safe_open`.
- `split_wqkv` splits the grouped `attention.wqkv.weight` tensor. Its rows
  are grouped by KV head: for KV head `h`, the `groups` query heads
  `h * groups .. h * groups + groups - 1`, then the key head, then the value
  head (`groups = 32 / 8 = 4` for internlm2-7b), as in the remote
  `modeling_internlm2.py`.
- `load_weights` gives the Q, K and V parts and the other tensors to the
  same plugin weight loaders that the Llama model uses (through `SliceView`
  of `vllm_neuron.utils.weight_loader`), so each rank takes its TP shard in
  the same way. It refuses a checkpoint tensor that no parameter reads (for
  example a bias), and it raises if a parameter stays unloaded.
- For a Hub id, `resolve_checkpoint_dir` downloads the config files and the
  weights of one format at the engine's `--revision`, so the weights match
  the config and the tokenizer that vLLM reads at that revision.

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
  slot (-1) is out of range and is not written to the cache of a sequence.

## Feature Status

| Feature | Status |
|---|---|
| Tensor parallelism | The code supports TP sizes that divide the 32 Q heads, are a divisor or a multiple of the 8 KV heads, and divide the 14336 MLP columns and the 92544-entry vocabulary (TP 1, 2, 4, 8, 16 and 32). On Neuron, TP 8 at LNC 1 (4 Q heads and 1 KV head per rank) passed both integration cases and the `vllm serve` smoke on 0.32.0.1.3.0. In the CPU unit tests, the tiny model runs end to end at TP 2 (4 Q heads, 1 KV head and 1792 MLP columns per rank, the per-rank shapes of internlm2-7b at TP 8), and the weight load runs at TP 2 and TP 8. |
| Sequence parallelism (prefill) | Supported by the code: attention and MLP all-gather before and reduce-scatter after. Runs in the integration test and the serve smoke at TP 8. |
| Context length | The integration test validates the logits of two short prompts at a 2048-token model length. A `vllm serve` request with a 1,458-token prompt and 512 generated tokens completed at that model length, with no logit check. Longer prompts, and model lengths other than 2048 up to 32768, are untested on Neuron. |
| Single-step prefill (segmented prefill off) | Runs in the integration test and the serve smoke: each prompt, up to the 1,458-token one, prefills in one step, padded to the 2048-token prefill bucket. |
| Chunked prefill with segmented prefill | Runs in the CPU unit tests only (a 700-token prompt in two 512-token steps, NKI kernels in the simulator and torch fallbacks), not on Neuron. |
| On-device sampling | The integration test and the serve smoke run greedy on-device sampling (`all_greedy`). Other sampling settings are untested. |
| Batch size | The integration test runs batch 1 and batch 4 (the same prompt in every row). The serve smoke sends one request with 3 prompts (`--max-num-seqs 4`), with no logit check. |
| Quantization | Not supported. The factory refuses a non-BF16 checkpoint, a `quantization_config` and a `neuron_config` quantization other than `bf16`. |
| FP8 KV cache | Not supported. The factory refuses a KV cache dtype other than BF16 and `fp8_packed_kv`. |
| Bias, tied embeddings | Not supported. The factory refuses `bias: true` and `tie_word_embeddings: true`, and the weight load refuses bias tensors. |
| RoPE types | `default` only. The factory refuses RoPE scaling. |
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
