# Ultravox text decoder on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
text path of Ultravox: the Llama text decoder and its `lm_head`, in BF16. It
is registered for the architecture `UltravoxModel`. The target checkpoint is
`fixie-ai/ultravox-v0_4` at revision
`335521c44228935b20fd87e43b4453ae93f30658`, which the tests pin. The Whisper
audio encoder and the projector are not implemented.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `UltravoxModel`, the registered class: the config and engine checks, then the build of the model |
| `config.py` | `UltravoxConfig`: the text decoder config (through vLLM's `UltravoxConfig` parser) and the location of the text weights |
| `model.py` | `UltravoxForCausalLM`: the embedding, the decoder layers, the `lm_head`, the KV cache wiring and the weight loading |
| `llama_text.py` | The Llama 3 decoder pieces (config, RMSNorm, RoPE with the `llama3` scaling, attention, MLP, decoder layer), adapted from `vllm_neuron/model/llama3/config.py` and `vllm_neuron/model/llama3/model.py` at v0.32.0.1.3.0 |

## Architecture

| Field | Value (ultravox-v0_4) |
|-------|-------|
| Text decoder | Llama-3.1-8B-Instruct (frozen in Ultravox training, per the model card): 32 layers, hidden size 4096, SiLU gated MLP with intermediate size 14336, RMSNorm (eps 1e-5) |
| Attention | GQA, 32 Q heads, 8 KV heads, head_dim 128, no bias, full causal attention in every layer |
| RoPE | `llama3` frequency scaling (factor 8, low/high frequency factors 1 and 4, original context 8192), theta 500000, `max_position_embeddings` 131072 |
| Vocabulary | 128256, separate `lm_head` |
| Text weights | In the checkpoint under `language_model.*` (`text_model_id` is null) |
| Not implemented | The Whisper-medium audio encoder (`audio_model_id` `openai/whisper-medium`) and the projector (`multi_modal_projector.*`) |
| Dtype | BF16 |

### Text weight location

`config.py` reads the text decoder config from vLLM's `UltravoxConfig`, which
builds `text_config` from the inline `text_config` of the checkpoint or from
the config of `text_model_id`. `UltravoxForCausalLM.load_weights` then reads:

- the Ultravox checkpoint under `language_model.model.*` and
  `language_model.lm_head.weight`, when `text_model_id` is null (ultravox-v0_4);
- the checkpoint of `text_model_id` under `model.*` and `lm_head.weight`, when
  it is set (for example ultravox-v0_5-llama-3_2-1b, whose text decoder is
  `meta-llama/Llama-3.2-1B-Instruct`). With tied embeddings the `lm_head`
  loads from `model.embed_tokens.weight`.

The second layout is covered by the CPU unit tests only (a tiny checkpoint
with the Llama-3.2-1B head geometry and tied embeddings).

## Kernel paths

- Prefill: all-gather from sequence parallelism, the fused QKV + RoPE kernel
  (`NF.qkv_proj`), the KV cache write, attention, the O projection kernel
  (`NF.o_proj`) and a reduce-scatter. The KV cache write maps the write slots
  through `paged_slot_indices` of `vllm_neuron.model.kv_cache`, so a padding
  slot (-1) writes the null block. With segmented prefill on
  (`kv_segment_size` in the metadata) the QKV kernel writes the cache and
  attention is `NF.segmented_attention` over the cached context and the
  current chunk; otherwise it is `NF.flash_attention` over the prompt (see
  Limits).
- Decode: the fused attention block kernel (`NF.attention_decode`) with QKV,
  RoPE, the in-place KV cache write and the O projection, then an all-reduce.
  The decode mask is built once per step for the KV heads of the cache
  (`NF.cache_kv_heads`) and shared by the layers.
- MLP: `NF.mlp` with the intermediate dimension sharded, then a
  reduce-scatter (prefill) or an all-reduce (decode).
- Logits: a vocabulary-sharded `lm_head`, on-device greedy sampling, and an
  all-gather of the logits when logprobs are requested.
- The decode graph compiles at `-O3` (`compiler_args_for`); prefill keeps the
  base level.

## Parallelism

- Tensor parallelism over the Q and KV heads, the MLP intermediate dimension
  and the vocabulary (embedding and `lm_head`). TP 8 gives each rank 4 Q heads
  and 1 KV head. With a TP degree above the KV head count, each rank holds one
  KV head and the ranks of a group share it. Only TP 8 is tested on a device.
- Sequence parallelism of the prefill residual stream: a prefill step needs a
  token count that is larger than the TP degree and a multiple of it.
- When the vocabulary is not a multiple of the TP degree, the embedding and
  the `lm_head` pad the last shard and the forward masks the pad logits
  (128256 is a multiple of 8, so the tested setup has no padding).

## Limits

The config and the factory reject a configuration that the model cannot run,
rather than loading it and producing wrong output: a text model type other
than `llama`, a text LoRA of rank above 0 (`text_model_lora_config`), a
quantized text decoder, `pretraining_tp` other than 1, a RoPE type other than
`default` or `llama3`, attention or MLP bias, a `hidden_act` other than
`silu`, a head count that the KV heads do not divide, a quantization other
than BF16, an engine dtype or KV cache dtype other than BF16, an
`encoder_neuron_config`, prompt embeddings, embedding / attention / MLP /
`lm_head` data parallelism, speculative decoding, a packed FP8 KV cache, and,
with segmented prefill off, a `max_num_batched_tokens` below
`max_model_len` (a later prefill chunk would not attend to the earlier ones).

## Feature status

| Feature | Status |
|---|---|
| Text generation, BF16, TP 8 at LNC 1 | Covered by `test/integration/test_model.py` and the `vllm serve` smoke on vLLM Neuron 0.32.0.1.3.0 (`trn2.48xlarge`) |
| Prompt lengths of 7 and 12 tokens, 16 generated tokens, model length 2048 | Logits covered by the integration test; a 1,454-token prompt with 512 generated tokens ran through `vllm serve` with no reference check; logit accuracy at longer contexts and model lengths other than 2048 are untested |
| Batch 1 and batch 4 | Covered by the integration test |
| Padded prefill, segmented prefill, batch-2 decode, padding slots | CPU unit test `test_tiny_model_cpu.py` only |
| Text weights from `text_model_id`, tied embeddings | CPU unit test `test_tiny_model_cpu.py` only |
| Audio input | Not implemented |
| Quantization other than BF16, FP8 KV cache, text LoRA, speculative decoding | Not implemented; rejected (see Limits) |
| Prefix caching (needs segmented prefill), vLLM LoRA adapters | Untested |
