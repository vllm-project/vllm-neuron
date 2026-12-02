# Limite on Neuron: architecture and feature status

BF16 implementation of `LimiteForCausalLM` (`model_type: limite`) for the
native Neuron route of vLLM Neuron 0.32.0.1.3.0. The tested checkpoint is
`paradigma-inc/limite-1b-violetto`. The model is text only: standard causal
generation, with no vision or audio encoder.

## Architecture

| Parameter | limite-1b-violetto |
|---|---|
| hidden_size | 1280 |
| num_hidden_layers | 48 |
| num_attention_heads / num_key_value_heads | 10 / 2 |
| head_dim | 128 |
| intermediate_size | 3328 (SwiGLU) |
| vocab_size | 151680 (tied embeddings; the tokenizer has 151667 ids) |
| max_position_embeddings | 131072 |
| Normalization | Gain-free RMS norm. The epsilon is the float32 machine epsilon |
| Local layers | Sliding window (`k >= q - 1024`, 1025 keys with the query) with interleaved partial RoPE (32 of the 64 lane pairs, base 1024) |
| Global layers | 3, 7, ..., 47. No position encoding (NoPE) |
| Value embeddings (VE) | Layers 1, 4, ..., 46. A gated second token lookup that adds to V |
| Exclusive self attention (XSA) | All layers |
| Attention output gate | Per-head sigmoid gate from 128 input channels |
| Residual | Four learned residual scales in each layer |
| MUDD | Layers 24 and 47 mix earlier hidden states into the attention input and the residual base |
| Logits | BF16 LM head, then the float32 soft cap `23 * sigmoid((x + 5) / 7.5)` |

## Files

| File | Contents |
|---|---|
| `__init__.py`, `plugin.py` | The exports and the `vllm.general_plugins` entry point (`register()`) |
| `config.py` | `LimiteConfig.from_configs(hf_config, neuron_config)` |
| `factory.py` | The registered `nn.Module`. It checks the config and the engine settings, then builds `model.py` |
| `model.py` | The model: weight loaders, attention, MLP, MUDD, decoder layer, LM head, `get_kv_spec`, `bind_kv_cache` and `load_weights` |
| `paged_decode_kernel.py` | The decode attention core on the nkilib `attention_tkg` kernel, with a torch fallback (see below) |

## Implementation notes

- The fused attention kernels of the plugin cannot apply VE, XSA or the
  output gate between the attention core and the output projection. The
  model thus computes Q, K and V in torch, writes the paged KV cache itself,
  and calls an NKI kernel for the attention core only:
  - Single-step prefill uses `NF.flash_attention` (`attention_cte`) once per
    sequence, with the window on local layers.
  - Segmented (chunked) prefill uses `NF.segmented_attention`. Its kernel
    needs a window that is a multiple of the block size, so a local layer
    (1025 keys) uses the torch path of that function, and a global layer uses
    the kernel.
  - Decode uses `paged_decode_attention` of `paged_decode_kernel.py`.
  - A local layer gives a window of 1025 keys to the kernels (`0 <= q - k <=
    1024`).
- `paged_decode_kernel.py` is in this folder because vLLM Neuron 0.32.0.1.3.0
  has no function for the decode attention core alone: its
  `NF.attention_decode` is a fused kernel that also projects Q, K and V and
  applies RoPE and the output projection. The file loads Q and the active K
  into SBUF and calls `attention_tkg` with position ids and a block KV cache.
  It folds the KV heads into the batch with `build_per_head_block_table` of
  `vllm_neuron.model.kv_cache`. Its torch fallback has the same mask rules and
  runs in CPU mode without the NKI simulator.
- The KV cache write maps the slot mapping through `paged_slot_indices` of
  `vllm_neuron.model.kv_cache`, so a padding slot (-1) writes the null block.
- Each layer keeps a full KV cache (`sliding_window_size` is None in
  `get_kv_spec`). The window mask removes the keys outside the window.
- The MLP uses `NF.mlp`. The MUDD mix stays in torch, because its products
  are small (contraction 32).
- The loader folds `qkv_scale` into the fused QKV weight and `o_scale` into
  the output projection weight. The small parameters (XSA, gates, residual
  scales, MUDD) stay in float32.
- The factory accepts only the BF16 checkpoint layout. It rejects a
  `quantization_config`, a `neuron_config` quantization other than `bf16`, a
  different soft cap, a different LM head precision mode, a MUDD tap list
  that is not valid, a KV cache dtype other than BF16, and a
  `max_num_batched_tokens` below `max_model_len` without segmented prefill
  (`kv_segment_size_buckets`), because a later prefill step would then not
  read the earlier ones.

## Feature status

| Feature | Status | Notes |
|---|---|---|
| TP (head sharding) | Supported | The legal TP degrees are 1 and 2, because `num_key_value_heads` is 2. TP 2 at LNC 1 passes the integration test on Neuron (vLLM Neuron 0.32.0.1.3.0); TP 1 runs only in the CPU unit tests, which build the full-size model at TP 1 and TP 2 |
| SP (sequence parallel) | Supported | Prefill only, at every TP above 1, so every prefill of the integration test (TP 2) runs it. The prefill bucket must divide by the TP degree |
| Context length | 2048-token model length, in the integration test | Two short prompts (6 and 11 tokens) and one prompt of 1408 to 1472 tokens (1442 in the tested run), each with 16 validated decode tokens, at a 2048-token model length. The checkpoint allows 131072 positions; prompts above 1472 tokens and every context above 2048 are untested. The CPU RoPE test checks the tables to position 131071 |
| Sliding window (1024) | In the integration test | The long prompt (1442 tokens in the tested run) crosses the 1025-key window in prefill and in each of its 16 decode steps. The CPU unit tests cross the 64-token window of the tiny checkpoint |
| Single-step prefill | In the integration test | `max_num_batched_tokens` equal to `max_model_len` (2048), one 2048-token prefill bucket |
| Segmented (chunked) prefill | CPU unit tests only | `test_tiny_e2e.py` runs a 700-token prompt in two 512-token chunks. Untested on Neuron |
| Prefix caching | Not tested | |
| DP, EP, PP | Not supported | |
| Quantization, FP8 KV cache | Not supported | BF16 only; the factory refuses both |
| Speculative decoding, LoRA | Not supported | |
| Non-greedy sampling | Not tested | The tests sample greedily on the device |
| `inputs_embeds` | Not supported | The value embeddings need the token IDs |
