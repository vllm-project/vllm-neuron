# OpenCUA text decoder on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
text path of OpenCUA: the Qwen2 text decoder and its LM head. It is
registered for the architecture `OpenCUAForConditionalGeneration`. The
target checkpoint is `xlangai/OpenCUA-7B` at revision
`a2efb7d2b104d477a4a2666a357e79550a28aafc`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | `OpenCUAForConditionalGeneration`, the registered class: config checks, then the build of the model |
| `config.py` | `OpenCUATextConfig`, read from the nested `text_config` of the checkpoint config |
| `model.py` | The decoder, the LM head, the KV cache wiring and the weight loading |
| `weight_loaders.py` | The fused QKV bias loader and the MLP chunk loaders |
| `tokenizer.py` | The tokenizer mode `opencua`: the checkpoint's tokenizer, loaded so that it works with transformers 5 |

## Architecture

| Field | Value (OpenCUA-7B) |
|-------|-------|
| Layers | 28 |
| Hidden size | 3584 |
| Intermediate size | 18944 (SwiGLU, `silu`) |
| Attention | GQA, 28 Q heads, 4 KV heads, head_dim 128, full attention |
| QKV bias | Yes; `o_proj` and the MLP have no bias |
| RoPE | 1D RoPE, theta 1.0e6, no scaling |
| RMSNorm | eps 1e-5 |
| Vocabulary | 152064, separate LM head (`tie_word_embeddings` false) |
| Dtype | BF16 |

OpenCUA puts a Qwen2.5-VL vision tower in front of a Qwen2 text decoder. In
the text decoder it uses 1D positions, not the M-RoPE of Qwen2.5-VL. The
checkpoint config is remote code (`configuration_opencua.py`): an
`OpenCUAConfig` that nests a transformers `Qwen2Config` in `text_config` next
to `vision_config`. `config.py` reads the nested `text_config` and fills a
missing field from the top level.

The checkpoint holds the whole model: `language_model.model.*` and
`language_model.lm_head.weight` (the text decoder and its LM head, 339
tensors), a RoPE `inv_freq` buffer in each of the 28 layers, and
`vision_tower.*` (the vision tower, 390 tensors). The weight mappings read
the 339 text tensors and nothing else. The model computes RoPE from
`rope_theta`, so it does not read the stored buffers. A checkpoint with tied
embeddings maps too (the LM head then reads the embedding tensor).

The checkpoint config has a `vision_config`, so the Neuron platform makes an
`encoder_neuron_config` for it, and the model runner passes that config to
`from_configs` with `text_neuron_config`. The model has no encoder and does
not use it.

## Tokenizer

The checkpoint's tokenizer is remote code (`TikTokenV3` in
`tokenization_opencua.py`, a tiktoken BPE with 151,643 base tokens and 421
special tokens). Its `tokenizer_config.json` lists the special tokens in
`additional_special_tokens` and also has an empty `extra_special_tokens`.
transformers 5 folds the first key into the second and keeps the empty
value, so `TikTokenV3.__init__` gets no list. It then builds the list itself,
but first rejects the `unk_token` and `pad_token` of the config:

```text
ValueError: unk_token should not be set in dumping mode when additional_special_tokens is None
```

`tokenizer.py` loads the tokenizer with `unk_token=None` and
`pad_token=None`. The tokenizer then builds the special tokens in the
checkpoint's order, so each of the 24 entries of `added_tokens_decoder` gets
its id (`[BOS]` 151643, `[EOS]` 151644, `<|im_end|>` 151645,
`<|media_placeholder|>` 151664, `[UNK]` 152062, `[PAD]` 152063), and the
vocabulary has the model's 152,064 ids. `OpenCUATokenizer` is vLLM's cached
HF tokenizer with these arguments; `plugin.py` registers it as the tokenizer
mode `opencua` with vLLM's `TokenizerRegistry`, and vLLM's HF renderer
(chat template) for the same mode.

## Kernel paths

- Prefill: all-gather from sequence parallelism, the input RMSNorm, the fused
  QKV + bias + RoPE kernel (`NF.qkv_proj`), the KV cache write, attention, the
  O projection kernel (`NF.o_proj`) and a reduce-scatter. With segmented
  prefill on (`kv_segment_size` in the metadata), attention is
  `NF.segmented_attention` over the cached context of the earlier chunks and
  the current chunk. Otherwise it is `NF.flash_attention` over the current
  step, which is the whole prompt (see Limits).
- Decode: the input RMSNorm, then the fused attention block kernel
  (`NF.attention_decode`) with QKV, bias, RoPE, the in-place KV cache write
  and the O projection, then an all-reduce. The model gives the kernel the
  bound 4D cache, the 2D block table and the `[B, S]` write slots;
  `attention_decode` builds the per-head mapping when a rank holds more than
  one KV head.
- MLP: `NF.mlp` (SwiGLU). At TP 4 a rank holds 4736 intermediate columns. The
  prefill MLP kernel takes at most 4096 at LNC 1 (8 PSUM banks of 512
  columns), so the model splits the columns of a rank into chunks of 4096 and
  640, runs `NF.mlp` on each chunk and adds the outputs. The down projection
  is linear in the intermediate dimension, so the sum is the MLP output.
  Decode uses the same chunks. An all-gather and a reduce-scatter run on
  prefill, and an all-reduce on decode.
- Row-parallel precision: the O projection and the MLP of one rank give a
  partial sum (over the rank's heads or intermediate columns), and the MLP
  adds the outputs of its chunks. HF computes each projection as one matmul
  with an FP32 accumulator and rounds the result to BF16 once. The model adds
  the chunk outputs and the TP partial sums (reduce-scatter on prefill,
  all-reduce on decode) in FP32 and rounds to BF16 once, then adds the
  residual in BF16, as HF does.
- KV cache writes of the model (prefill) map the write slots through
  `paged_slot_indices` of `vllm_neuron.model.kv_cache`, so a padding slot (-1)
  writes the null block. The decode kernel skips a padding slot.
- LM head: a column-parallel linear layer sharded on the vocabulary, then the
  on-device sampler.

The folder imports nothing from another model package.

## Parallelism

- Tensor parallelism over the Q and KV heads, the MLP intermediate dimension
  and the vocabulary (embedding and LM head).
- Sequence parallelism of the prefill residual stream: a prefill step needs a
  token count that is larger than the TP degree and a multiple of it.
- At TP 4 each rank holds 7 Q heads and 1 KV head. With more ranks than KV
  heads, a group of ranks shares one KV head. The TP degree must divide the
  28 Q heads, the intermediate size and the vocabulary, and must divide the 4
  KV heads or be a multiple of them. For OpenCUA-7B that leaves TP 1, 2, 4
  and 28.

## Limits

The config and the factory refuse a configuration that the model cannot run,
rather than loading it and producing wrong output. They reject a config
without `text_config`, `use_sliding_window=True` or a `layer_types` entry
other than `full_attention`, a `hidden_act` other than `silu`, a RoPE type
other than the default 1D RoPE, a checkpoint dtype other than BF16, a
quantization other than BF16, and a TP degree that does not fit the heads
(see Parallelism). Without segmented prefill, the prefill attention sees only
the tokens of the current step, so the factory rejects
`max_num_batched_tokens` smaller than `max_model_len` in that case.

## Feature status

| Feature | Status | Covered by |
|---|---|---|
| BF16 text generation, TP 4 at LNC 1 | Implemented; passed on Trn2 with vLLM Neuron 0.32.0.1.3.0 | `test/integration/test_model.py` (batch 1 and batch 4, model length 2048, both passed) and the `vllm serve` smoke in `../README.md`; `test/unit/test_tiny_model_cpu.py` on CPU (TP 4) |
| One-step prefill (segmented prefill off) | Implemented; accuracy checked on short prompts only | `test/integration/test_model.py`, two prompts of 6 and 11 tokens in the 2048-token prefill bucket. The long-prompt `vllm serve` smoke prefills 1,447 tokens in one step and checks only the token counts |
| Segmented (chunked) prefill | Implemented, untested on a device | `test/unit/test_tiny_model_cpu.py` on CPU (two 512-token chunks) |
| Batch decode | Implemented; passed on device at batch 4 | `test/integration/test_model.py` (batch 4); batch 2 in `test/unit/test_tiny_model_cpu.py` |
| MLP chunks (4096 and 640 columns per rank at TP 4) | Implemented; passed on device | `test/integration/test_model.py`; `test/unit/test_tiny_model_cpu.py` on CPU (the same split), `test/unit/test_config.py` |
| On-device greedy sampling | Implemented; passed on device | `test/integration/test_model.py` |
| Tokenizer mode `opencua` | Implemented; passed on device | `test/integration/test_model.py` and the `vllm serve` smoke; `test/unit/test_tokenizer.py` and `test/unit/test_engine_cpu.py` on CPU |
| Model length beyond 2048 tokens (up to 128000) | Untested | None |
| Tied LM head | Implemented, untested on a device | `test/unit/test_weight_mapping.py`, `test/unit/test_config.py` |
| TP 1, 2 and 28; LNC 2 | Accepted, untested | `test/unit/test_config.py` (head layout) |
| Non-greedy on-device sampling | Untested | None |
| Image input | Not implemented | None |
| Quantization, FP8 KV cache | Not implemented | None |
| Prefix caching, LoRA, speculative decoding | Untested | None |
