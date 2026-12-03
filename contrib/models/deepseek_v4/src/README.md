# DeepSeek-V4: architecture and feature status

This directory holds the native (`neuron_native`) implementation of
`DeepseekV4ForCausalLM`. The reference checkpoint is
`deepseek-ai/DeepSeek-V4-Flash-0731` (revision
`7872f01b1d1fe23eabc4c98b48bffcef5a386062`). The checkpoint stores FP8 and
FP4 weights; the model dequantizes them once at load time and serves BF16.
Every row below was read out of the code in this directory or out of the
tests in `../test/`. "Untested on device" means that the code path exists and
the device run of this folder does not cover it. The device results are in
the vLLM Neuron 0.32.0.1.3.0 validation report in `../README.md`.

## Architecture

| Item | Value |
|---|---|
| Registry name | `DeepseekV4ForCausalLM` (`model_type: deepseek_v4`) |
| Parameters | 284.3B without the multi-token-prediction modules, 568.7 GB in BF16 (529.6 GiB) |
| Checkpoint formats | FP8 e4m3 with one ue8m0 scale per [128, 128] block (attention projections, shared expert, indexer query projection); FP4 e2m1, two values per byte, with one ue8m0 scale per [1, 32] block (routed experts); BF16 or FP32 (embedding, LM head, norms, compressor, router, hyper-connections) |
| Decoder layers | 43, each with attention and a MoE block |
| Attention | 64 query heads, one shared K=V head (head dimension 512), low-rank query projection (`q_lora_rank` 1024), grouped low-rank output projection (8 groups, `o_lora_rank` 1024), one attention sink per head |
| Attention kinds | Every layer attends to a 128-token sliding window. 21 CSA layers (compress ratio 4, overlapping windows) and 20 HCA layers (ratio 128) also attend to compressed KV entries; 2 layers are sliding only |
| Position embedding | Interleaved RoPE on the last 64 of the 512 dimensions. Sliding layers use `rope_theta` 10000; CSA and HCA layers use YaRN (factor 16, `original_max_position_embeddings` 65536) at `compress_rope_theta` 160000, with no attention scaling. The output of the attention is de-rotated |
| Residual | Manifold-constrained hyper-connections: 4 residual streams. Before the attention and before the MoE, a hyper-connection collapses the streams into the layer input and mixes them with a Sinkhorn-normalized matrix (20 iterations). Before the final norm, a learned weighting collapses the 4 streams into one |
| Routed experts | 256 SwiGLU experts (clamped at 10), top 6, intermediate size 2048. Scores are `sqrt(softplus(logit))`. Layers 0 to 2 select the experts with a token-id table (`tid2eid`); the other layers select with the scores plus a correction bias. The weights are the normalized scores times 1.5 |
| Shared expert | 1 SwiGLU expert, intermediate size 2048 |
| Normalization | RMSNorm (eps 1e-6) with FP32 weights |
| Vocabulary | 129280, untied LM head |
| Context | `max_position_embeddings` 1048576; this implementation accepts `max_model_len` up to 2048 (see "Limits") |

| File | Contents |
|---|---|
| `config.py` | `DeepseekV4Config` dataclass and `from_configs`, which accepts the raw `config.json` form (also the `DeepseekV4Config` of vLLM) and the transformers form (`layer_types`, `rope_parameters`); `compute_inv_freq` for the plain and YaRN RoPE |
| `factory.py` | The `DeepseekV4ForCausalLM` factory that vLLM resolves. It checks the checkpoint config and the engine settings (see "Configurations the factory rejects"), then builds the model |
| `model.py` | The attention, the compressor, the MoE block, the hyper-connections, the decoder layer, the backbone, and the `ForCausalLM` with `forward`, `get_kv_spec`, `bind_kv_cache`, `checkpoint_mappings` and `load_weights` |
| `weights.py` | The FP8 and FP4 dequantizing weight loaders of this checkpoint format |
| `plugin.py` | The `vllm.general_plugins` entry point that registers the factory with vLLM in every process |

### Parallel layout

- Attention: each rank owns `64 / TP` query heads, so the TP size must divide
  64. At TP 64 a rank owns 1 query head, the `o_lora_rank` block of its
  output group in `wo_a` and the matching columns of `wo_b`. Its output
  projection gives a partial sum, and one FP32 all-reduce combines the ranks.
- The shared K=V projection, the low-rank query projection, the compressor
  and the indexer weights are replicated on every rank, and so is the KV
  cache (one shared KV head).
- Routed experts: with `--enable-expert-parallel` the EP degree is the TP
  size, and each rank owns `256 / EP` complete experts (4 at EP 64). Without
  it, each rank owns `1 / TP` of the intermediate dimension of every expert.
- The shared expert splits its intermediate dimension over the TP ranks. One
  FP32 all-reduce combines the routed and the shared experts.
- The embedding and the LM head shard the vocabulary over the TP ranks.
- There is no sequence parallelism: every rank processes every token, and
  prefill and decode use the same code.

At TP 64 with EP 64 a rank holds 10.26 GiB of BF16 weights (8.06 GiB of
routed experts, 1.41 GiB of replicated attention, compressor and indexer
weights). A logical NeuronCore has 24 GiB of HBM at LNC 2 and 12 GiB at LNC 1,
so the tested layout runs at LNC 2.

### Weight loading

`load_weights` reads the safetensors checkpoint with
`vllm_neuron.utils.checkpoints.SafetensorsCheckpoint`. The loaders in
`weights.py` read only the scale blocks that cover the slice of a rank,
dequantize them (`w = fp8 * scale` per [128, 128] block, or the e2m1 table
value times the scale per [1, 32] block) and cut the exact slice, in BF16.
The forward pass never dequantizes. The `mtp.*` keys (the
multi-token-prediction modules) are not loaded.

### KV cache

Each layer has a key-only paged BF16 cache `layers.{i}.attn` with the 512-wide
post-norm, post-RoPE K=V vector of each token. A CSA or HCA layer also has
`layers.{i}.attn.compressor`, the raw `[kv | gate]` compressor projections of
each token (2048 wide for CSA, 1024 for HCA); the attention computes the
compressed entries from it at each step. At TP 64 a token takes 171,008 bytes
of KV cache on every rank. The writes map each slot through
`vllm_neuron.model.kv_cache.paged_slot_indices`, so a padding slot (-1) goes
to the null block, and the token-to-request map finds the request of each
token through the same function.

### Attention computation

All operations are PyTorch; there are no NKI kernels in this directory. The
attention gathers the whole paged context of each request from the block
table, masks it with the sliding window and with the causality of the
compressed entries, and computes the scores in FP32 with the sink logit of
each head. The MoE block runs every local expert on every token and weights
the outputs with the routing weights of the local experts.

### Limits

- The Lightning Indexer selects the top `index_topk` (512) compressed CSA
  entries. Up to `4 * index_topk` = 2048 tokens of context the selection keeps
  every causal entry and the indexer has no effect, so the forward pass does
  not run it (it loads its weights). The factory refuses a longer
  `max_model_len`.
- Prefix caching must be off: the attention finds the request of each token
  from its KV-cache block.

## Feature status

| Feature | Status |
|---|---|
| FP8 / FP4 checkpoint, BF16 weights and KV cache | The dequantization is covered by the CPU unit tests (against an independent decode of the bits). The CPU tiny-model test loads a tiny random checkpoint in the same format through `LLM()` and compares the logits with transformers. On Neuron, the integration test and the serve smoke load the pinned FP8 / FP4 checkpoint at TP 64 / EP 64. |
| Tensor parallelism with expert parallelism | TP 64 / EP 64 at LNC 2 passed the integration test and the serve smoke on Neuron. The CPU unit tests build all 64 ranks of that layout on the meta device and check the weight mapping against the pinned checkpoint index, and run TP 4 / EP 4 on a tiny checkpoint with the per-rank head and expert counts of TP 64 / EP 64. Other degrees are untested on device. |
| Tensor parallelism without expert parallelism | Covered by the CPU tiny-model test at TP 2. Untested on device. |
| Prefill in one step | The integration test prefills each prompt in one 2048-token step on Neuron; covered by the CPU tiny-model test. |
| Chunked prefill | The attention attends to the whole cached context of each request, so a prompt can prefill over several steps. Covered by the CPU tiny-model test (64-token steps). Untested on device. |
| Decode | The integration test validates 16 generated tokens per prompt in the 1-sequence and the 4-sequence decode graph on Neuron, and the serve smoke generates 32 and 128 tokens; covered by the CPU tiny-model test (12 tokens). |
| Sliding window, CSA and HCA attention | The integration test has a 2,002-token prompt that crosses the 128-token sliding window and 15 HCA windows on Neuron. The CPU tiny-model test crosses its 16-token window and one 128-token HCA window. |
| Context length | `max_model_len` up to 2048. The integration test runs 2048 with prompts of 6, 24 and 2,002 tokens plus 16 generated tokens, and the long-prompt serve smoke 1,837 prompt tokens plus 128 generated. Longer model lengths are refused by the factory. |
| On-device sampling | Greedy on-device sampling (`all_greedy`) is the setting of the integration test and of the serve smoke on Neuron; covered by the CPU tiny-model test. Other sampling settings are untested. |
| Full-vocabulary logprobs (`max_logprobs=-1`, `raw_logits`) | Used by the integration test and the CPU tiny-model test. |
| Prefix caching | Not supported. The factory rejects it. |
| Lightning Indexer | Not run (exact up to 2048 tokens, see "Limits"). |
| Speculative decoding, multi-token prediction | Not supported. The factory rejects a speculative config and `forward` rejects speculative decode metadata. The `mtp.*` weights are not loaded. |
| Prompt embeddings (`inputs_embeds`), LoRA | Not supported. `forward` rejects `inputs_embeds`. There is no LoRA code. |
| Data, pipeline and decode context parallelism, multi-node | Not supported. The factory rejects them. |
| Trn3 | Untested. |

## Configurations the factory rejects

`factory.py` raises `ValueError` for:

- a dtype other than bfloat16;
- a compress ratio other than 0, 4 or 128;
- data parallelism, pipeline parallelism or decode context parallelism;
- a TP size that does not divide the 64 attention heads (this includes TP
  128: vLLM 0.32.0 also refuses a TP size that does not divide the head
  count);
- a speculative decoding config;
- prefix caching;
- a `max_model_len` above `4 * index_topk` (2048).

`model.py` raises `ValueError` for an EP degree that does not divide the 256
experts, an intermediate size that does not split evenly over the ranks of an
EP partition or over the TP ranks, a vocabulary that does not divide by the
TP size, `inputs_embeds`, and speculative decode metadata. `config.py` raises
for a config without per-layer compress ratios and for a RoPE type other than
`yarn` or `default`.
