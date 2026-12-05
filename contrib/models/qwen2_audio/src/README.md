# Qwen2-Audio on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of
Qwen2-Audio: a Whisper-style audio encoder, a linear projector and a Qwen2-7B
text decoder, in BF16. It is registered for the architecture
`Qwen2AudioForConditionalGeneration`. The target checkpoint is
`Qwen/Qwen2-Audio-7B-Instruct` at revision
`0a095220c30b7b31434169c3086508ef3ea5bf0a`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `Qwen2AudioForConditionalGeneration`, the registered class: vLLM's multimodal interface and processor, the config and engine checks, then the build of the model |
| `config.py` | `Qwen2AudioConfig` with the text (`text_config`) and audio (`audio_config`) sub-configs, and the clip, embedding and MLP padding arithmetic |
| `model.py` | The text decoder, the `lm_head`, the audio merge into the prompt, the KV cache wiring, the weight loading, and the encoder hooks of the model runner |
| `audio_encoder.py` | The audio encoder and the projector, which write the audio embeddings into the on-device encoder cache |
| `weight_loaders.py` | The loaders that fuse the Q, K and V tensors for each rank and pack the convolution weights |
| `audio_merge.py` | A copy of `merge_audio_embeddings` from `vllm_neuron/model/qwen3_asr/utils/merge_audio_embeds.py` at v0.32.0.1.3.0: the merge of the cached audio embeddings into the prompt |

## Architecture

| Field | Value (Qwen2-Audio-7B-Instruct) |
|-------|-------|
| Text decoder | Qwen2: 32 layers, hidden size 4096, SiLU gated MLP with intermediate size 11008, RMSNorm (eps 1e-5) |
| Text attention | MHA, 32 Q heads, 32 KV heads, head_dim 128, bias on Q, K and V, no bias on O, full attention in every layer |
| Text RoPE | Default 1D RoPE, theta 10000, `max_position_embeddings` 8192 |
| Vocabulary | 156032, separate `lm_head` |
| Audio encoder | Whisper style: two convolutions (kernel 3, the second with stride 2) with GELU, 1500 learned positions, 32 pre-norm layers (hidden size 1280, 20 heads, head_dim 64, bias on Q, V and O, no bias on K, GELU MLP with intermediate size 5120, LayerNorm), then an average pool (kernel 2, stride 2) and a LayerNorm |
| Projector | `linear` (1280 to 4096), with bias |
| Audio tokens | `<|AUDIO|>` (151646); one clip of up to 30 seconds gives up to 750 tokens |
| Dtype | BF16 |

## Audio path

1. vLLM's Qwen2-Audio processor (the processor of vLLM's own class for this
   architecture, which the factory keeps) computes 128 log-mel bins for the
   clip (3000 frames, padded and truncated to 30 seconds) and expands the one
   `<|AUDIO|>` token of the prompt to one token for each audio embedding.
2. The model runner calls `embed_multimodal` with the mel features. One clip
   runs in one encoder block: the 1500 encoder tokens of a clip pad to the
   1536-token attention block, and the attention bounds stop at the real
   tokens of the clip, as the HF attention mask does. A graph of
   `encoder_graph_shapes` holds a number of blocks; the tested graph holds one
   block. More clips than the largest graph holds run in several encoder
   runs.
3. The audio encoder graph runs the encoder and the projector, and writes the
   real embeddings of each clip densely into the clip's blocks of the encoder
   cache (`audio_cache_write_indices` in `model.py`). The pad rows of a clip
   and the rows of a padding block go to the scratch block.
4. The prefill graph reads the cached embeddings through the encoder slot
   mapping of the model runner and puts them in the `<|AUDIO|>` rows of the
   prompt embeddings.

The factory declares none of the plugin's encoder hooks
(`SupportsSpatialMerge`, `SupportsEncoderBudget`,
`SupportsEncoderCacheLayout`), and the plugin looks them up in its own model
registry, which does not hold contrib models. The plugin therefore uses its
defaults: a merge factor of 1, so one encoder cache block holds
`encoder_attention_block_size` rows (1536), and no per-step encoder budget.
The model packs each clip densely in its blocks, so it works with any block
size, and the block count comes from the scheduler's encoder cache budget.

## Kernel paths

- Text prefill: all-gather from sequence parallelism, the fused input
  RMSNorm + QKV + bias + RoPE kernel (`NF.qkv_proj`), the KV cache write,
  attention, the O projection kernel and a reduce-scatter. The KV cache write
  maps the write slots through `paged_slot_indices` of
  `vllm_neuron.model.kv_cache`, so a padding slot (-1) writes the null block.
  With segmented prefill on (`kv_segment_size` in the metadata), attention is
  `NF.segmented_attention` over the cached context and the current chunk;
  otherwise it is `NF.flash_attention` over the whole prompt (see Limits).
- Text decode: the fused attention block kernel (`NF.attention_decode`) with
  the input RMSNorm, QKV, the QKV bias, RoPE, the in-place KV cache write and
  the O projection, then an all-reduce. The kernel gets the bound 4D cache,
  vLLM's 2D block table and the write slots, and the decode mask is built for
  the KV heads of the cache (`NF.cache_kv_heads`).
- Text MLP: `NF.mlp`, one call on each rank. The 2,752 intermediate columns
  of a rank at TP 4 are zero-padded to 2,816, a multiple of 128
  (`padded_intermediate_size`); zero gate and up columns give zero, so the
  output does not change. Decode folds the post-attention RMSNorm and the
  attention residual add into the kernel.
- Logits: a vocabulary-sharded `lm_head`, on-device greedy sampling, and an
  all-gather of the logits when logprobs are requested. The gathered logits
  are made contiguous, because vLLM's sampler applies its penalties to them in
  place.
- Audio encoder: `NF.qkv_proj` with the fused LayerNorm and bias,
  `NF.flash_attention` with `bound_min` / `bound_max` per row (non-causal),
  `NF.o_proj`, and `NF.mlp` (`skip_gate=True`, exact GELU, fused LayerNorm and
  fc1 bias). The TP reduce, the bias adds and the residual adds of a layer run
  in FP32 and round to BF16 once, at the residual add. The convolutions (an
  im2col matrix product), the average pool, the final LayerNorm, the
  projector and the cache write are torch.
- The decode graph and the audio encoder graph compile at `-O3`
  (`compiler_args_for`); prefill keeps the base level.

## Parallelism

- Tensor parallelism of the text decoder over the Q and KV heads, the MLP
  intermediate dimension and the vocabulary (embedding and `lm_head`). TP 4
  gives each rank 8 Q heads and 8 KV heads. The factory accepts a TP degree
  that divides the 32 Q heads and the 32 KV heads; only TP 4 at LNC 2 is
  tested.
- Sequence parallelism of the prefill residual stream: a prefill step needs a
  token count that is larger than the TP degree and a multiple of it.
- Tensor parallelism of the audio encoder over its 20 heads and the MLP
  intermediate dimension (`encoder_neuron_config.tp_size`, 4 in the tested
  setup). The convolutions, the positions and the projector are replicated.
  The encoder data-parallel path (the blocks scatter across the encoder DP
  group) is in the code and untested.

## Limits

The config and the factory reject a configuration that the model cannot run,
rather than loading it and producing wrong output: a text `hidden_act` other
than `silu`, `use_sliding_window=True`, a RoPE type other than `default`, an
audio activation other than GELU, `scale_embedding=True`, a clip length other
than 1500 encoder tokens, an encoder `d_model` that is not the head count
times the head size, a quantization other than BF16, a quantized checkpoint,
a missing `encoder_neuron_config`, an encoder attention block that is not a
multiple of 512 or is smaller than one clip, an encoder bucket below one
block, an encoder TP size that does not divide the encoder heads or the
encoder MLP, a KV cache dtype other than BF16, a serving dtype other than
BF16, and a TP degree that does not split the heads. Without segmented
prefill, the prefill attention sees only the tokens of the current step, so
the factory rejects `max_num_batched_tokens` smaller than `max_model_len` in
that case. Precomputed `audio_embeds` raise an error; send the audio as
samples.

## Feature status

The README's validation report has the measured results and the tested
context lengths.

| Feature | Status |
|---|---|
| Audio request (one clip of up to 30 seconds and an instruction), BF16 | Supported; integration test on Trn2 (through `LLM.generate`, a 4-second clip, 131 prompt tokens) and the CPU unit tests. Audio through `vllm serve` is untested |
| Text prompt, model length 2048 | Supported; integration test (logits on prompts of up to 131 tokens, 147 positions) and `vllm serve` smokes (the long-prompt smoke reaches 1,897 positions and checks the token counts only) |
| Batch decode | Supported; batch-4 integration case (each prompt in all 4 rows) |
| One-step prefill, on-device greedy sampling | Supported; the tested setup |
| Contexts beyond the tested lengths, model length other than 2048 | Untested |
| Several clips per prompt, encoder graphs with more than one block | In the code, untested |
| Segmented (chunked) prefill | In the code, untested |
| Disaggregated encoder roles (`mm_encoder_only`, `mm_language_model_only`), encoder data parallelism | In the code, untested |
| Non-greedy on-device sampling, prefix caching, LoRA, speculative decoding | Untested |
| Precomputed audio embeddings | Not supported |
| Quantization, FP8 KV cache | Not implemented |
