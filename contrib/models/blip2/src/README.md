# BLIP-2 (OPT): architecture and feature status

BF16 implementation of `Salesforce/blip2-opt-2.7b` (revision
`59a1ef6c1e5117b3f65523d1c6066825bcf315e3`) for the native (`neuron_native`)
route of vLLM Neuron 0.32.0.1.3.0. The model has three parts: a ViT-g image
encoder, a Q-Former, and an OPT-2.7B text decoder. The Q-Former gives 32
query embeddings for each image. A linear projection maps these embeddings
into the text hidden size.

## Files

| File | Contents |
|------|----------|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | The registered class: vLLM's BLIP-2 multimodal processor, the config and engine checks, `from_configs` |
| `config.py` | The nested config dataclasses and `Blip2Config.from_configs` |
| `model.py` | The OPT text decoder, the composed model (`forward`, `embed_multimodal`, `get_kv_spec`, `bind_kv_cache`, `load_weights`) |
| `vision_encoder.py` | The vision tower, the Q-Former and the projection, run as one encoder graph |
| `weight_loaders.py` | The TP shard transforms of the fused vision QKV, the text QKV bias and the patch embedding |
| `kernel_routing.py` | The kernel-or-torch routing of the decode attention and the MLP, adapted from `vllm_neuron/functional/attention/attention_decode.py` and `vllm_neuron/functional/mlp.py` |

## Architecture

| Parameter | Vision (ViT-g) | Q-Former | Text (OPT-2.7B) |
|-----------|----------------|----------|-----------------|
| hidden_size | 1408 | 768 | 2560 |
| layers | 39 | 12 (cross-attention on every second layer) | 32 |
| heads | 16 | 12 | 32 (no GQA) |
| head_dim | 88 | 64 | 80 |
| intermediate_size | 6144 | 3072 | 10240 |
| activation | GELU (exact) | GELU (exact) | ReLU |
| normalization | LayerNorm with bias, pre-norm | LayerNorm with bias, post-norm | LayerNorm with bias, pre-norm |
| position embedding | learned, 257 positions | none (32 learned query tokens) | learned, 2048 positions, offset 2 |
| vocabulary | n/a | n/a | 50,304 rows, LM head tied to the token embedding |

## Implementation notes

- **Image path.** `embed_multimodal` runs one encoder graph for a run of
  images: the patch embedding (a reshape and one matmul), 39 ViT layers (257
  tokens, padded to 384 for the attention kernel, with bounds that mask the
  padding), the Q-Former over the 32 query tokens with cross-attention to the
  image tokens, and the projection to 2560. The graph writes the 32 embeddings
  of an image into one 32-token block of the on-device encoder cache. The
  prefill merges the block into the 32 image token positions
  (`merge_multimodal_embeddings`, through the runner's `encoder_slot_mapping`)
  before it adds the learned positions. A run fills the smallest compiled
  bucket that holds its images; more images than the largest bucket run as
  several runs, and the pad images of a run write the scratch block.
- **Dtypes.** Every parameter is BF16, the served dtype; the loaders cast the
  FP32 checkpoint tensors. The Q-Former and the query tokens are BF16 too, as
  in a BF16 load of the transformers model (its `_keep_in_fp32_modules`
  applies to FP16 loads only). The LayerNorms outside the fused QKV kernel
  compute their statistics in FP32 and round the output to BF16 once, which is
  what the host LayerNorm of torch does for the BF16 reference.
- **LayerNorm, not RMSNorm.** The prefill QKV kernel fuses the pre-attention
  LayerNorm and its bias. The decode attention fuses RMSNorm only, so decode
  applies the LayerNorm before the attention.
- **Head dimension 80.** The `attention_block_tkg` decode kernel accepts a head
  dimension of 64 or 128 only, and the shared router of `NF.attention_decode`
  does not check it. `kernel_routing.use_attention_decode_kernel` sends head
  dimension 80 to the torch implementation of the decode attention, which takes
  vLLM's shared block table and writes the 4D KV cache in place.
- **No RoPE.** The decode attention gets no rotation (on the kernel route, an
  identity rotation of cos 1 and sin 0).
- **Biases on each projection.** The model adds the O bias and the fc2 bias
  one time, after the TP reduction.
- **Gate-free ReLU MLP.** A long prefill runs `NF.mlp` with `skip_gate=True`
  and `ActFnType.ReLU` (the CTE MLP kernel). The TKG MLP kernel does not
  accept `skip_gate` together with a bias, so decode and a prefill of at most
  96 tokens run fc1, ReLU and fc2 in torch, in BF16
  (`kernel_routing.use_mlp_kernel`).
- **Prefill in one step.** The prefill attention sees only the tokens of its
  step, so the factory refuses chunked prefill, segmented prefill and prefix
  caching. The prefill writes the KV cache through `paged_slot_indices`, which
  sends a padding slot (-1) to the null block.

## Feature status

| Feature | Status | Notes |
|---------|--------|-------|
| TP (head sharding) | TP 16 at LNC 1 (integration test and `vllm serve`, `trn2.48xlarge`) | TP must divide 32 (text heads), 10240 (text MLP) and 50304 (vocabulary); the encoder TP must divide 16 (vision heads) and 6144 (vision MLP). TP 2 runs in the CPU unit tests |
| Image input | Yes: the 224 x 224 image prompt of the integration test (logits), and one 640 x 320 PNG request of the serve chat smoke (answer only) | One image per prompt; vLLM's BLIP-2 processor puts the 32 image tokens first |
| Text-only input | Yes: two text prompts of the integration test (logits), and the serve smokes (answers only) | The OPT decoder alone |
| Chat requests (`vllm serve`) | `../chat_template.jinja`: the serve chat smoke, three text requests and one image request (answers only, no logit check) | `Question: <text> Answer:` after the BOS token; user and assistant turns only. `test/unit/test_chat_template.py` checks the prompt tokens on CPU |
| Batch | Batch 1 and 4 (integration test) | Batch 4 runs each prompt in 4 sequences |
| Context | Logits checked for prompts of up to 44 tokens with 16 generated tokens (integration test) | The long-prompt serve smoke ran a 1,471-token prompt with 512 generated tokens and checks only that they come back; logit accuracy of longer prompts, up to the 2048-token model length, is untested |
| SP (sequence-parallel prefill) | Yes: every prefill at TP 16 (2,048-token bucket) | The prefill bucket must be larger than the TP degree and a multiple of it |
| Encoder TP | Yes: encoder TP 16 (integration test and `vllm serve`) | Vision heads and the vision MLP shard across the encoder TP group; the Q-Former and the projection are replicated |
| Encoder DP, disaggregated encoder | No | Refused by the factory |
| Prefix caching, chunked or segmented prefill | No | Refused by the factory |
| Quantization, FP8 KV cache | No | BF16 only |
| LoRA, speculative decoding | No | |
| Sampling | Greedy on-device sampling (integration test and `vllm serve`) | Non-greedy sampling is untested |
