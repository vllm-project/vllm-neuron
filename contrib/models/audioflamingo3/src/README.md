# Audio Flamingo 3 on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of
Audio Flamingo 3: a Whisper-style audio encoder, the Audio Flamingo 3
projector and a Qwen2 text decoder, in BF16. It is registered for the
architecture `AudioFlamingo3ForConditionalGeneration`, which Music Flamingo
uses too. The target checkpoint is `nvidia/music-flamingo-hf` at revision
`e560c33247f20e2f735c87ce9adebb8e53befe69`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `AudioFlamingo3ForConditionalGeneration`, the registered class: vLLM's multimodal interface and processor, the config and engine checks, then the build of the model |
| `config.py` | `AudioFlamingo3Config` with the text (`text_config`) and audio (`audio_config`) sub-configs, and the window, embedding and MLP slice arithmetic |
| `model.py` | The text decoder, the `lm_head`, the audio merge into the prompt, the KV cache wiring, the weight loading, and the encoder hooks of the model runner |
| `audio_encoder.py` | The audio encoder and the projector, which write the audio embeddings into the on-device encoder cache |
| `weight_loaders.py` | The loaders that fuse the Q, K and V tensors and slice the MLP weights for each rank |
| `audio_helpers.py` | Four helpers adapted from `vllm_neuron/model/qwen3_asr` at v0.32.0.1.3.0 (see below) |

`audio_helpers.py` holds an exact (erf) GELU written in plain torch ops, the
reading of an HF sub-config into a dataclass, and the merge of the cached
audio embeddings into the prompt (a wrapper around
`vllm_neuron.functional.merge_multimodal_embeddings`). They are small copies
of `qwen3_asr` functions, because a contrib model does not import another
model's package.

## Architecture

| Field | Value (music-flamingo-hf) |
|-------|-------|
| Text decoder | Qwen2: 28 layers, hidden size 3584, SiLU gated MLP with intermediate size 18944, RMSNorm (eps 1e-6) |
| Text attention | GQA, 28 Q heads, 4 KV heads, head_dim 128, bias on Q, K and V, no bias on O, full attention in every layer |
| Text RoPE | Default 1D RoPE, theta 1.0e6, `max_position_embeddings` 32768 |
| Vocabulary | 151672, separate `lm_head` |
| Audio encoder | Whisper style: two convolutions (kernel 3, the second with stride 2) with GELU, 1500 learned positions, 32 pre-norm layers (hidden size 1280, 20 heads, head_dim 64, bias on Q, V and O, no bias on K, GELU MLP with intermediate size 5120, LayerNorm), then an average pool (kernel 2, stride 2) and a LayerNorm |
| Projector | `linear_1` (1280 to 3584), GELU, `linear_2` (3584 to 3584), with bias |
| Audio tokens | `<sound>` (151669); one 30-second window gives up to 750 tokens |
| Dtype | BF16 |

## Audio path

1. vLLM's Audio Flamingo 3 processor (the processor of vLLM's own class for
   this architecture, which the factory keeps) cuts the clip into 30-second
   windows, computes 128 log-mel bins for each window (3000 frames, padded),
   and expands the one `<sound>` token of the prompt to one token for each
   audio embedding.
2. The model runner calls `embed_multimodal` with the mel windows. One
   window runs in one encoder block: the 1500 encoder tokens of a window pad
   to the 1536-token attention block, and the attention bounds stop at the
   real tokens of the window. A graph of `encoder_graph_shapes` holds a number
   of blocks; the tested graph holds one block, one 30-second window.
3. The audio encoder graph runs the encoder and the projector, and writes the
   real embeddings of each item densely into the item's blocks of the encoder
   cache (`audio_cache_write_indices` in `model.py`). The pad rows of a window
   and the rows of a padding block go to the scratch block.
4. The prefill graph reads the cached embeddings through the encoder slot
   mapping of the model runner and puts them in the `<sound>` rows of the
   prompt embeddings.

The plugin finds the encoder hooks of a model (`SupportsSpatialMerge`,
`SupportsEncoderBudget`, `SupportsEncoderCacheLayout`) through its own model
registry, which does not hold contrib models. For this model it therefore
uses its defaults: a merge factor of 1, so one encoder cache block holds
`encoder_attention_block_size` rows (1536), and no per-item encoder budget.
The model packs each item densely in its blocks, so it works with any block
size, and the block count comes from the scheduler's encoder cache budget.
The factory declares none of these hooks.

## Kernel paths

- Text prefill: all-gather from sequence parallelism, the fused input
  RMSNorm + QKV + bias + RoPE kernel (`NF.qkv_proj`), the KV cache write,
  attention, the O projection kernel and a reduce-scatter. The KV cache write
  maps the write slots through `paged_slot_indices` of
  `vllm_neuron.model.kv_cache`, so a padding slot (-1) writes the null block.
  With segmented prefill on (`kv_segment_size` in the metadata), attention is
  `NF.segmented_attention` over the cached context and the current chunk.
  Otherwise it is `NF.flash_attention` over the current step, which is the
  whole prompt (see Limits).
- Text decode: the fused attention block kernel (`NF.attention_decode`) with
  the input RMSNorm, QKV, the QKV bias, RoPE, the in-place KV cache write and
  the O projection, then an all-reduce. The kernel gets the bound 4D cache,
  vLLM's 2D block table and the write slots, and the decode mask is built for
  the KV heads of the cache (`NF.cache_kv_heads`).
- Text MLP: `NF.mlp`, in 3 intermediate slices on each rank at TP 2 (3200,
  3200 and 3072 columns), because 9472 columns are more than one CTE kernel
  call holds (8 PSUM banks of 512). Decode folds the post-attention RMSNorm
  and the attention residual add into the first slice.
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
  intermediate dimension and the vocabulary (embedding and `lm_head`). TP 2
  gives each rank 14 Q heads and 2 KV heads. The factory accepts a TP degree
  that divides the 28 Q heads and that divides, or is a multiple of, the 4 KV
  heads; only TP 2 is tested.
- Sequence parallelism of the prefill residual stream: a prefill step needs a
  token count that is larger than the TP degree and a multiple of it.
- Tensor parallelism of the audio encoder over its 20 heads, the MLP
  intermediate dimension and the projector hidden dimension
  (`encoder_neuron_config.tp_size`, 2 in the tested setup). The encoder
  data-parallel path (the blocks scatter across the encoder DP group) is in
  the code and untested.

## Limits

The config and the factory refuse a configuration that the model cannot run,
rather than loading it and producing wrong output. They reject a text
`hidden_act` other than `silu`, `use_sliding_window=True`, a RoPE type other
than `default`, an audio activation or a projector activation other than
GELU, a projector without bias, `scale_embedding=True`, a window length other
than 1500 encoder tokens, a quantization other than BF16, a quantized
checkpoint, a missing `encoder_neuron_config`, an encoder attention block
that is not a multiple of 512 or is smaller than one window, an encoder
bucket that is not a block count from 1 to 20, an encoder TP size that does
not divide the encoder, a KV cache dtype other than BF16, a serving dtype
other than BF16, and a TP degree that does not split the heads. Without
segmented prefill, the prefill attention sees only the tokens of the current
step, so the factory rejects `max_num_batched_tokens` smaller than
`max_model_len` in that case. Precomputed `audio_embeds` raise an error; send
the audio as samples. A clip with more windows than the largest graph holds
raises an error in `embed_multimodal`.

## Feature status

| Feature | Status |
|---|---|
| Audio request (one clip of up to 30 seconds and an instruction), BF16 | Supported; covered by the integration test, which passed on Trn2 at TP 2 and LNC 2 with vLLM Neuron 0.32.0.1.3.0 (one 4-second clip, 100 audio tokens, a 123-token prompt, through `LLM.generate`); CPU: `test/unit/test_tiny_e2e_cpu.py` and `test/unit/test_tiny_model_cpu.py` (tiny model, the same clip). Audio through `vllm serve` is untested |
| Text prompt, model length 1024 | Covered by the integration test (prompts of 6 and 11 tokens, passed on Trn2 with vLLM Neuron 0.32.0.1.3.0) and by the `vllm serve` smokes of the validation report (`/v1/completions`; the smokes check the outputs as text only) |
| Contexts above 139 tokens (the audio prompt plus 16 generated tokens) | Not logit-validated; the long-prompt serve smoke ran one 677-token text prompt with 256 generated tokens (933 positions) and checks only the lengths and the finish reason |
| Contexts above 933 positions (up to the model length of 1024), model length above 1024 | Untested |
| Clips longer than 30 seconds (more than one encoder block) | In the code, untested; the tested graph holds one block |
| One-step prefill (segmented prefill off) | Used by the integration test and the serve smokes |
| Batch decode | Covered by the batch-4 integration case (each prompt in all 4 rows) |
| Segmented (chunked) prefill | In the code, untested |
| On-device greedy sampling | Used by the integration test and the serve smokes |
| Non-greedy on-device sampling | Untested |
| Precomputed audio embeddings | Not supported |
| Disaggregated encoder roles (`mm_encoder_only`, `mm_language_model_only`), encoder data parallelism | In the code, untested |
| Quantization, FP8 KV cache | Not implemented |
| Prefix caching, LoRA, speculative decoding | Untested |
