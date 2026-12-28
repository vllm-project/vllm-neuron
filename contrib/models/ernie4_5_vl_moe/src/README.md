# ERNIE 4.5 VL MoE text decoder on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
text path of ERNIE 4.5 VL MoE: the MoE text decoder and the tied LM head, in
BF16. It is registered for the architecture
`Ernie4_5_VLMoeForConditionalGeneration`. The target checkpoint is
`baidu/ERNIE-4.5-VL-28B-A3B-Thinking` at revision
`e7487b6ff5e726e21bb8bcf9af83b34a82fcdaae`, which the tests pin.

| File | Contents |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point: the architecture, the `ernie4_5_vl` tokenizer mode and its renderer |
| `factory.py` | `Ernie4_5_VLMoeForConditionalGeneration`, the registered class: config checks, then the build of the model |
| `config.py` | `Ernie4_5_VLMoeConfig`, the text fields of the checkpoint config |
| `model.py` | The decoder, the MoE blocks, the LM head, the KV cache wiring and the weight loading |
| `tokenizer.py` | `Ernie4_5_VLTokenizer` (SentencePiece) and the vLLM loader of the `ernie4_5_vl` tokenizer mode |

## Architecture

| Field | Value (ERNIE-4.5-VL-28B-A3B) |
|-------|-------|
| Layers | 28: layer 0 dense, layers 1 to 27 MoE |
| Hidden size | 2560 |
| Dense MLP (layer 0) | SwiGLU, intermediate size 12288 |
| Attention | GQA, 20 Q heads, 4 KV heads, head_dim 128, full attention, no bias |
| MoE | 64 text experts (intermediate 1536) and 64 vision experts (intermediate 512), each set with its own router; top-6; two shared experts (fused intermediate 3072) for all tokens |
| Router | Softmax in FP32, top-k on the probabilities plus the aux-free correction bias, the selected probabilities renormalized |
| RoPE | Interleaved pairs, theta 500000; 3D RoPE (`mrope_section` [22, 22, 20]) |
| Normalization | RMSNorm, eps 1e-5 |
| Vocabulary | 103424 model ids, LM head tied to the embedding |
| Dtype | BF16 (the router weights and the correction bias in FP32) |

A MoE layer sends an image patch token (`im_patch_id` 100295) to the vision
router and experts, and every other token to the text router and experts, as
the checkpoint's modeling code does. A text prompt has no image patch token,
so text generation uses the text experts. The model still loads the vision
experts and the vision router, and runs them on all tokens with a zero
routing weight for a text token.

For a text token the t, h and w positions of the 3D RoPE are equal, and the
3D RoPE then equals 1D RoPE with the same frequencies. The rotation of the
checkpoint is on interleaved pairs (2i, 2i+1). The weight loader permutes the
Q and K rows of each head to put pair i at (i, i + head_dim/2), so the
rotate-half kernels give the same result. The permutation is the same for Q
and K, so the attention scores do not change.

The checkpoint holds the whole model in 11,106 tensors: the text decoder
under `model.layers.*`, `model.embed_tokens.weight`, `model.norm.weight` and
`lm_head.weight` (10,704 tensors), the vision encoder under `vision_model.*`
(387 tensors) and the resampler under `model.resampler_model.*` (15 tensors).
The weight mappings read the 10,703 text tensors other than `lm_head.weight`:
`tie_word_embeddings` is set, so the LM head loads from the embedding, as the
HF model ties it.

## Kernel paths

- Prefill attention: `NF.qkv_proj` (fused Q, K and V projection), RoPE, the
  KV cache write, attention and `NF.o_proj`. With segmented prefill on
  (`kv_segment_size` in the metadata), attention is `NF.segmented_attention`
  over the cached context of the earlier chunks and the current chunk.
  Otherwise it is `NF.flash_attention` over the current step, which is the
  whole prompt (see Limits).
- Decode attention: the fused attention block kernel (`NF.attention_decode`)
  with the QKV projection, RoPE and the O projection. The model gives it the
  shared 2D block table, which `NF.attention_decode` turns into the per-head
  table of the 4D cache on the kernel path; the torch fallback (CPU mode)
  reads the 2D table. The kernel does not write the cache: the model writes
  the new K and V of all heads with `scatter_new_kv`.
- KV cache writes of the prefill map the write slots through
  `paged_slot_indices` of `vllm_neuron.model.kv_cache`, so a padding slot (-1)
  writes the null block.
- Dense MLP, shared experts and each routed expert: `NF.mlp`.
- The embedding, the LM head and the sampler use the shared `vllm_neuron.nn`
  modules.

## Parallelism

One tensor-parallel group of `world_size` ranks, without sequence
parallelism (each rank gets all tokens):

- Attention is replicated: each rank holds all Q, K, V and O weights and all
  4 KV heads in its KV cache (`get_kv_spec` reports 4 KV heads per rank), so
  attention needs no collective. vLLM still requires the 20 Q heads to divide
  by the TP degree.
- The dense MLP and the shared experts shard the intermediate dim.
- The routed experts: when the TP degree divides the expert count, each rank
  holds `64 / TP` whole experts of each set and runs them on all tokens,
  scaled by the routing weight of each expert. When the TP degree is a
  multiple of 64, `TP / 64` ranks share one expert and each holds a slice of
  its intermediate dim.
- The dense, shared and routed partial sums of a layer add in one all-reduce.
- The embedding and the LM head shard the vocabulary.

So the TP degree must divide 20 (vLLM), the vocabulary (103424 = 2^10 x 101),
12288 and 3072, and must divide 64 or be a multiple of it. On one
`trn2.48xlarge` that leaves TP 1, 2 and 4. TP 4 is the degree under test: each
rank holds 16 text and 16 vision experts and 14.1 GiB of weights, so the
tested setup uses LNC 2 (24 GiB per rank).

## Tokenizer

The checkpoint maps `AutoTokenizer` to `Ernie4_5_VLTokenizer` in its remote
file `processing_ernie4_5_vl.py`, which imports `decord` at module level for
its video reader. In an environment without `decord` (the vLLM Neuron 0.32
DLC has none) the tokenizer does not load:

```text
ImportError: This modeling file requires the following packages that were not found in your environment: decord. Run `pip install decord`
```

`tokenizer.py` holds an `Ernie4_5_VLTokenizer` adapted from that class
(Apache-2.0), without the image and video code. It reads the same
`tokenizer.model`, `tokenizer_config.json`, `special_tokens_map.json` and
`added_tokens.json`, and adds no BOS or EOS token, as the checkpoint class
does. `plugin.register()` registers it with vLLM's `TokenizerRegistry` as the
tokenizer mode `ernie4_5_vl`, so `--tokenizer-mode ernie4_5_vl` selects it.
vLLM also builds an engine's renderer (prompt and chat rendering) from the
tokenizer mode and has no renderer for a mode it does not ship, so
`plugin.register()` maps `ernie4_5_vl` to vLLM's `HfRenderer`, the renderer of
the `hf` mode, in vLLM's renderer registry. `Ernie4_5_VLTokenizer` is a
transformers `PreTrainedTokenizer`, the tokenizer type that `HfRenderer` takes.
A unit test checks that it gives the same ids, decoded text, vocabulary and
special tokens as the checkpoint class.

The LM head has 103,424 rows. Ids 0 to 100,294 are the SentencePiece pieces,
ids 100,295 to 101,309 are added tokens, and the ids after them are padding
rows with no token. vLLM decodes every id that it returns a logprob for, so
`Ernie4_5_VLTokenizer` maps a padding id to an empty piece and decodes it to
an empty string, as the `tokenizers` backend of transformers does; the
checkpoint class raises `IndexError` for these ids. A unit test checks the
decoded text of every LM head id against that backend.

## Limits

The factory refuses a configuration that the model cannot run, rather than
loading it and producing wrong output. It rejects a dtype other than BF16, a
quantized checkpoint (`quantization_config`), a Neuron quantization other
than BF16, `rope_3d=False`, a RoPE type other than `default`, and
`use_bias=True`. The model rejects a TP degree that does not fit the experts,
the MLP or the vocabulary (see Parallelism). Without segmented prefill, the
prefill attention sees only the tokens of the current step, so the factory
rejects `max_num_batched_tokens` smaller than `max_model_len` in that case.

The plugin's platform adds an `encoder_neuron_config` to every engine whose
HF config has a `vision_config`, and Neuron Model Runner V1, which vLLM
Neuron 0.32.0.1.3.0 selects for a MoE model, passes it to `from_configs`.
The factory builds the text decoder and does not use it.

## Feature status

| Feature | Status |
|---|---|
| BF16 text generation | Implemented; integration test at TP 4 and LNC 2 on Trn2 (device results pending) |
| One-step prefill (segmented prefill off) | Implemented; integration test (device results pending) and CPU unit tests |
| Segmented prefill | Implemented; untested |
| Batch decode | Implemented; batch-4 integration case (device results pending) |
| Neuron Model Runner V1 (the 0.32.0.1.3.0 default for a MoE model) | Used by the integration test (device results pending); CPU unit test (tiny model, TP 4) |
| Neuron Model Runner V2 | Untested |
| Routed experts, whole experts per rank (TP 1, 2, 4) | Integration test at TP 4 (device results pending); CPU unit tests at TP 1 and 4 |
| Routed experts, one expert shared by several ranks (TP a multiple of the expert count) | CPU unit test of the MoE block only (tiny model with 8 experts per set, TP 16) |
| Image patch tokens through the vision experts | CPU unit test of the MoE block only; image input is not implemented |
| Logit accuracy for longer contexts; model length beyond 2048 tokens (up to 131072) | Untested |
| On-device greedy sampling | Used by the integration test (`all_greedy`) |
| Non-greedy on-device sampling | Untested |
| Image and video input (vision encoder, resampler) | Not implemented |
| Quantization, FP8 KV cache | Not implemented |
| Prefix caching, LoRA, speculative decoding | Untested |
