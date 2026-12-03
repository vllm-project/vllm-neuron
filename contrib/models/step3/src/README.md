# Step3 text model on vLLM Neuron

This folder implements the text model of
[`stepfun-ai/step3`](https://huggingface.co/stepfun-ai/step3/tree/e2d67fc936dc60f8f606f2429728f1dea503e10d)
(revision `e2d67fc936dc60f8f606f2429728f1dea503e10d`) for the `neuron_native`
backend of vLLM Neuron 0.32.0.1.3.0, in BF16. The checkpoint is a
vision-language model (`Step3VLForConditionalGeneration`, `model_type`
`step3_vl`); the vision encoder and the projector are not implemented, so the
model takes text in and gives text out.

| File | Content |
|---|---|
| `plugin.py` | `register()`: the `vllm.general_plugins` entry point. It registers `Step3VLForConditionalGeneration` with vLLM's `ModelRegistry`, in the lazy string form |
| `factory.py` | `Step3VLForConditionalGeneration`, the registered class. It validates the configs and builds the model of `model.py` |
| `config.py` | `Step3Config`, the text fields of the checkpoint config (`text_config`), flattened |
| `model.py` | The text model: attention, dense MLP, MoE, decoder layer, LM head, KV cache spec, weight loading |

## Architecture

| Item | Value |
|---|---|
| Layers | 61. Layers 0-3 and 60 are dense; layers 4-59 (`moe_layers_enum`) are MoE layers |
| Hidden size | 7168 |
| Attention | 64 Q heads, 1 KV head, `head_dim` 256, no bias. The query is factored: `q = wq(inter_norm(q_proj(x)))`, with `q_proj` 7168 → 2048, an RMSNorm over the 2048 channels, and `wq` 2048 → 64 × 256 |
| RoPE | Default RoPE (`rotate_half`) over the 256 channels, theta 500000, no scaling |
| Dense MLP | SwiGLU, intermediate size 18432 |
| MoE | 48 experts, top-3 of a softmax router over all experts (no renormalization of the top-3 weights), expert intermediate size 5120, plus one shared expert (SwiGLU, 5120) on every MoE layer |
| Norms | RMSNorm, eps 1e-5, computed in FP32 and cast back before the weight |
| Vocabulary | 128,815 ids, separate LM head |
| Dtype | BF16 |
| Parameters | 321B (about 642 GB of BF16 safetensors with the vision encoder) |

The checkpoint holds 1,663 tensors in 89 safetensors files: 898 text tensors
(`model.*` and `lm_head.weight`) and 765 vision tensors (`vision_model.*`,
`vit_downsampler.*`, `vit_downsampler2.*` and `vit_large_projector.*`).
`checkpoint_mappings()` names the 898 text tensors and nothing else, so the
loader reads no vision tensor. A missing text tensor is an error at load time.

vLLM reads `config.json` with its own `Step3VLConfig` (`model_type`
`step3_vl`), so the checkpoint's remote code does not run. The config has a
`vision_config`, so the Neuron platform adds an `encoder_neuron_config` for it,
and the model runner passes that config to `from_configs` with
`text_neuron_config`. The model has no encoder and does not use it.

## Kernel paths

`head_dim` 256 is above the 128 of the attention kernels, so attention runs in
torch:

- Prefill: all-gather from sequence parallelism, the input RMSNorm, the
  factored query, K and V, RoPE, the KV cache write, attention, the O
  projection and a reduce-scatter. Attention is `NF.flash_attention` over the
  current step (its torch fallback) when the prompt prefills in one step, and
  `NF.segmented_attention` (its torch fallback) over the cached context and
  the current chunk when segmented prefill is on (`kv_segment_size` in the
  metadata).
- Decode: the same projections, the KV cache write of the new token, then a
  torch attention over the paged KV cache (gathered by the block table) with
  the softmax in FP32, the O projection and an all-reduce.
- KV cache writes map the write slots through `paged_slot_indices` of
  `vllm_neuron.model.kv_cache`, so a padding slot (-1) writes the null block.
- Dense MLP, shared expert and routed experts: torch matmuls. The routed
  experts run densely over the local experts of the rank, and the router
  weights of the tokens that did not select an expert are zero.

## Parallelism

| Part | Layout at TP 64 with EP 16 (the tested layout) |
|---|---|
| Attention | Q heads sharded over the TP ranks: 1 Q head per rank (`wq` columns and `o_proj` rows). `q_proj`, `inter_norm`, `k_proj` and `v_proj` are replicated, so each rank holds the 1 KV head |
| Routed experts | EP 16 with an EP-TP group of 4: each rank holds 3 of the 48 experts and 1280 of their 5120 intermediate columns. The router is replicated |
| Dense MLP and shared expert | Intermediate size sharded over the 64 ranks: 288 and 80 columns per rank |
| Embedding and LM head | Vocabulary sharded: 2013 rows per rank (128,832 padded rows). The last rank holds 1996 real rows and 17 zero pad rows; the model masks the pad columns of the logits before sampling |
| Prefill | Sequence parallel: all-gather before each block, reduce-scatter after it |
| Decode | All-reduce after each block |

The BF16 parameters of one rank take 12,127,856,640 bytes (11.29 GiB), of the
24 GiB of HBM that a rank has at LNC 2 (`test/unit/test_weight_mapping.py`).
The replicated attention projections make the 64 ranks hold about 776 GB in
total. At LNC 1 a rank has 12 GiB, less than the weights of a rank at TP 64,
and the 128 ranks of the instance cannot all be used: vLLM requires the TP
degree to divide the attention heads and stops with "Total number of
attention heads (64) must be divisible by tensor parallel size (128)." So the
tested layout is TP 64 at LNC 2.

The TP degree must divide the 64 Q heads and the intermediate sizes, and the
EP degree must divide the 48 experts and the TP degree. With EP on, the EP-TP
size (TP / EP) must divide 5120. Without `--enable-expert-parallel` every
rank holds all 48 experts with 5120 / TP intermediate columns; that layout
runs in the CPU unit tests only.

## Limits

- BF16 only. The factory rejects another dtype, a quantization other than
  BF16, and a KV cache dtype other than BF16.
- Default RoPE only, 1 KV head only, `norm_expert_weight` false only.
- A chunked prefill needs segmented prefill. The factory rejects a
  `--max-num-batched-tokens` below `--max-model-len` when segmented prefill
  is off, because a later chunk would not see the earlier ones.
- Speculative decoding is rejected.
- The prefill token count of a step must be larger than the TP degree and a
  multiple of it (sequence parallelism). The prefill buckets of the tested
  setup (2048) are.

## Feature status

| Feature | Status |
|---|---|
| BF16 text generation | Supported. Trn2 at TP 64, LNC 2 and EP 16 with vLLM Neuron 0.32.0.1.3.0: the integration test and the serve smoke. CPU: a tiny checkpoint through the vLLM engine at TP 8 and EP 2 in `test/unit/test_engine_cpu.py` |
| One-step prefill (segmented prefill off) | Supported. Trn2: the integration test (prompts of 6 and 24 tokens, logits validated) and the long-prompt serve smoke (1,451 tokens, lengths only). CPU: `test/unit/test_engine_cpu.py`, `test/unit/test_tiny_model.py` |
| Segmented prefill | Supported. CPU only (a 700-token prompt in 512-token chunks in `test/unit/test_engine_cpu.py`); untested on a device |
| Batch decode | Supported. Trn2: the batch-4 integration case (4 copies of each prompt). CPU: batch 2 in `test/unit/test_engine_cpu.py` |
| Expert parallelism (EP 16 at TP 64) | Trn2: the integration test and the serve smoke. CPU: EP 2 at TP 8 in `test/unit/test_engine_cpu.py` and `test/unit/test_components.py` |
| Two short prompts, model length 2048 | Trn2: the integration test (batch 1 and 4, 16 generated tokens per prompt) passed on the aggregate σ-ratio, with `pp_max_linf_1.5x` and `pp_max_l2_1.5x` 2/2 |
| Contexts longer than the test prompts | Logit accuracy untested. The long-prompt serve smoke (1,963 positions) checks only the lengths |
| Model length beyond 2048 tokens (up to 65536) | Untested |
| Padded vocabulary LM head | Supported. CPU: `test/unit/test_engine_cpu.py` (the last of 8 ranks has 1 pad row) and `test/unit/test_weight_mapping.py` (the TP 64 layout) |
| On-device greedy sampling | Trn2: the integration test and the serve smoke (`all_greedy`) |
| Non-greedy on-device sampling | Untested |
| Image input | Not implemented |
| Quantization, FP8 KV cache | Not implemented |
| Prefix caching, LoRA | Untested |
| Speculative decoding | Not supported (rejected) |
