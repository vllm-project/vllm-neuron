# Cosmos3 text decoder on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
text path of Cosmos3: the text decoder and the LM head. It is registered for
the architecture `Cosmos3ForConditionalGeneration`. The target checkpoint is
`nvidia/Cosmos3-Nano` at revision `45666784803b3a7ad577e0def405f9afcc3bddb2`,
which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `Cosmos3ForConditionalGeneration`, the registered class: config checks, then the build of the model |
| `config.py` | `Cosmos3TextConfig`, read from `text_config` of `config.json` (a dict, a path, or transformers' `Cosmos3OmniConfig`) |
| `weights.py` | The checkpoint layout: the text weight mappings, the generation tower key rules, and the resolution of the `transformer/` directory |
| `model.py` | The decoder, the LM head, the KV cache wiring and the weight loading |

## Architecture

| Field | Value (Cosmos3-Nano) |
|-------|-------|
| Layers | 36 |
| Hidden size | 4096 |
| Intermediate size | 12288 (SwiGLU, `silu`) |
| Attention | GQA, 32 Q heads, 8 KV heads, head_dim 128, full attention |
| QK norm | Per-head RMSNorm on Q and K before RoPE (`norm_q`, `norm_k`) |
| Bias | None on the attention and MLP projections |
| RoPE | Interleaved M-RoPE with sections [24, 20, 20], theta 5.0e6. For text input it equals 1D RoPE |
| Vocabulary | 151936, separate LM head (`tie_word_embeddings` false) |
| Model length in `config.json` | 262144 (`text_config.max_position_embeddings`) |
| Dtype | BF16 |

The text decoder is the Qwen3-VL text decoder (`text_config.model_type`
`qwen3_vl_text`). Cosmos3 is a mixture-of-transformers model: each decoder
layer also has a generation copy (`*_moe_gen`) with its own attention
projections (`add_*_proj`, `to_add_out`, `norm_added_*`), used with the time,
audio and action modules to generate video, sound and actions. Text tokens
use only the understanding layers, so the text logits come from the Qwen3-VL
text decoder alone, as in transformers' `Cosmos3OmniForConditionalGeneration`.

The checkpoint keeps each component in its own directory. `transformer/`
(seven `diffusion_pytorch_model-*.safetensors` shards, 814 tensors) holds the
399 text tensors (11 in each of the 36 layers, the embedding, the final norm
and `lm_head.weight`) and the 415 tensors of the generation tower. The keys
have no prefix and use the attention names `to_q`, `to_k`, `to_v`, `to_out`,
`norm_q` and `norm_k`. `vision_encoder/` holds the vision tower, and `vae/`
and `sound_tokenizer/` hold the decoders of the generated video and sound.
The weight mappings read the 399 text tensors of `transformer/` and nothing
else. A missing text tensor, and a tensor of `transformer/` that is neither
mapped nor a generation tower tensor, are errors at load time. The other
directories are not read.

The shared safetensors loader of vLLM Neuron reads the files at the top of a
directory or a Hub repository, so `load_weights` gives it the `transformer/`
directory. For a local checkpoint directory that is its `transformer/`
subdirectory. For a Hub id, `load_weights` first downloads
`transformer/*.safetensors` and `transformer/*.json` at the revision of the
engine's model config (`--revision`; the default branch when it is unset),
so the weights and the config are of the same revision.

M-RoPE splits the rotary frequencies into time, height and width sections and
gives each section its own position. Text tokens have the same position in all
three sections, so the rotation is the 1D RoPE of `rope_theta`, and the model
computes 1D RoPE. The model does not implement vLLM Neuron's `SupportsMRoPE`,
so the model runner gives it standard positions.

The checkpoint config has a `vision_config`, so the Neuron platform makes an
`encoder_neuron_config` for it, and the model runner passes that config to
`from_configs` with `text_neuron_config`. The model has no encoder and does
not use it.

## Kernel paths

- Prefill: all-gather from sequence parallelism, the input RMSNorm, the fused
  QKV + QK RMSNorm + RoPE kernel (`NF.qkv_proj`), the KV cache write,
  attention, the O projection kernel (`NF.o_proj`) and a reduce-scatter. With
  segmented prefill on (`kv_segment_size` in the metadata), attention is
  `NF.segmented_attention` over the cached context of the earlier chunks and
  the current chunk. Otherwise it is `NF.flash_attention` over the current
  step, which is the whole prompt (see Limits).
- Decode: the input RMSNorm, then the fused attention kernel
  (`NF.attention_decode`) with QKV, the QK RMSNorm, RoPE, the in-place KV
  cache write and the O projection, then an all-reduce. The model gives the
  kernel the bound 4D cache, the 2D block table and the `[B, S]` write slots;
  `attention_decode` builds the per-head mapping when a rank holds more than
  one KV head.
- MLP: `NF.mlp` (SwiGLU) on the per-rank intermediate columns (1536 at TP 8),
  with an all-gather and a reduce-scatter on prefill and an all-reduce on
  decode.
- The KV cache write of the model (prefill) maps the write slots through
  `paged_slot_indices` of `vllm_neuron.model.kv_cache`, so a padding slot (-1)
  writes the null block. In decode, the shared `NF.attention_decode` writes the
  cache.
- LM head: a column-parallel linear layer sharded on the vocabulary, then the
  on-device sampler.
- The model's `compiler_args_for` compiles the plain decode graph at `-O3`
  and keeps the caller's arguments for the other graphs, unless the caller
  sets an optimization level.

The attention, the MLP and the decoder layer are adapted from
`vllm_neuron/model/qwen3_vl/model_bf16.py`, and the top-level `forward` (LM
head, logits gather and sampler), the backbone `forward` and the compiler
argument policy from `vllm_neuron/model/qwen3_vl/model_common.py`
(`Qwen3VLGenerationMixin` and `Qwen3VLTextBackboneForwardMixin`), without the
M-RoPE positions and the vision inputs. The folder imports nothing from
another model package.

## Parallelism

- Tensor parallelism over the Q and KV heads, the MLP intermediate dimension
  and the vocabulary (embedding and LM head).
- Sequence parallelism of the prefill residual stream: a prefill step needs a
  token count that is larger than the TP degree and a multiple of it.
- At TP 8 each rank holds 4 Q heads and 1 KV head. With fewer KV heads than
  ranks (TP 16 or 32), a group of ranks shares one KV head. The TP degree must
  divide the Q heads, the intermediate size and the vocabulary, and must
  divide the KV heads or be a multiple of them. For Cosmos3-Nano that leaves
  TP 1, 2, 4, 8, 16 and 32.
- The BF16 text weights are 8.19 billion parameters (about 16.4 GB), so a
  rank holds 1.91 GiB of them at TP 8 (measured on Trn2 after the weights
  load), of the 12 GiB of HBM of a logical NeuronCore at LNC 1.

## Limits

The config and the factory refuse a configuration that the model cannot run,
rather than loading it and producing wrong output. They reject a config
without `text_config`, a sliding window, a `hidden_act` other than `silu`, an
attention bias, a RoPE type other than the default, a RoPE scaling factor, an
`mrope_section` that does not sum to `head_dim / 2`, a quantized checkpoint, a
quantization other than BF16, and a TP degree that does not fit the heads (see
Parallelism). Without segmented prefill, the prefill attention sees only the
tokens of the current step, so the factory rejects `max_num_batched_tokens`
smaller than `max_model_len` in that case.

## Feature status

| Feature | Status |
|---|---|
| BF16 text generation | Supported; Trn2 at TP 8 and LNC 1 with vLLM Neuron 0.32.0.1.3.0: the integration test (batch 1 and batch 4) and the serve smokes; CPU: a tiny checkpoint through the vLLM engine in `test/unit/test_engine_cpu.py` |
| One-step prefill (segmented prefill off) | Supported; Trn2: the integration test (prompts of 6 and 11 tokens) and the serve smokes (prompts of up to 1,447 tokens); CPU: `test/unit/test_tiny_model_cpu.py` |
| Segmented prefill | Supported; CPU only (`test/unit/test_tiny_model_cpu.py`), untested on a device |
| Batch decode | Supported; Trn2: the batch-4 integration case (the same prompt in all 4 rows); CPU: batch 2 in `test/unit/test_tiny_model_cpu.py` |
| Two short prompts, model length 2048 | Passed: the integration test on Trn2 (TP 8, LNC 1), batch 1 and batch 4 |
| Contexts longer than the test prompts | Logit accuracy untested; the long-prompt serve smoke reaches 1,959 positions with no reference check |
| Model length beyond 2048 tokens (up to 262144) | Untested |
| Separate LM head | Supported; Trn2: the integration test; CPU: `test/unit/test_tiny_model_cpu.py` |
| Tied LM head | Mapped; CPU mapping test only (`test/unit/test_weight_mapping.py`), untested on a device |
| On-device greedy sampling | Used by the integration test on Trn2 (`all_greedy`) |
| Non-greedy on-device sampling | Untested |
| Image or video input | Not implemented |
| Video, sound and action generation | Not implemented |
| Quantization, FP8 KV cache | Not implemented |
| Prefix caching, LoRA, speculative decoding | Untested |
