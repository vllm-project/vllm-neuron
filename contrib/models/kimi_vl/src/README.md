# Kimi-VL text decoder: architecture and feature status

This card describes the implementation in this folder. Everything in it was
read out of `config.py`, `factory.py` and `model.py`, or out of the tests under
`../test/`. Nothing here is a plan or an expectation.

## Architecture

The text decoder of `moonshotai/Kimi-VL-A3B-Thinking-2506` (`text_config` in
the checkpoint, `model_type` `deepseek_v3`) is a DeepSeek-V3 style decoder.
The checkpoint stores its tensors under `language_model.`. The MoonViT vision
encoder (`vision_tower.`) and the projector (`multi_modal_projector.`) are not
implemented; their tensors stay unused.

| Parameter | Value |
| --- | --- |
| Layers | 27: layer 0 with a dense MLP, layers 1 to 26 with a mixture of experts |
| Hidden size | 2,048 |
| Attention | Multi-head latent attention (MLA), 16 heads, `q_lora_rank` null (a direct `q_proj`), `kv_lora_rank` 512 |
| Head dims | 128 without RoPE and 64 with RoPE for Q and K (192, softmax scale 192^-0.5), 128 for V |
| Dense MLP | SwiGLU, intermediate size 11,264 |
| Routed experts | 64, 6 per token, intermediate size 1,408 |
| Shared experts | 2 (one SwiGLU of intermediate size 2,816) |
| Router | `noaux_tc`, sigmoid scores, one group, fp32 correction bias for the top-k choice, normalized top-k weights, routed scaling factor 2.446 |
| RoPE | theta 800,000, no scaling, on interleaved pairs (the input is de-interleaved before `rotate_half`) |
| Norms | RMSNorm in fp32 (eps 1e-5; `kv_a_layernorm` eps 1e-6, the HF default) |
| Vocabulary | 163,840, untied LM head |
| Dtype | bfloat16; the router correction bias is stored and kept in fp32 |

| File | Contents |
| --- | --- |
| `config.py` | `KimiVLTextConfig` dataclass and `from_configs`, which accepts a `PretrainedConfig` (the top-level Kimi-VL config or its `text_config`), a `config.json` path or a dict, and unpacks `rope_parameters` with `hoist_rope_parameters` from `vllm_neuron.model.config_utils`. |
| `factory.py` | The `KimiVLForConditionalGeneration` factory that vLLM resolves. It validates the configs and builds the text decoder. It takes the `text_neuron_config` that the model runner gives for a config with a `vision_config`, and ignores the encoder config. |
| `model.py` | RMSNorm, RoPE, MLA attention (full prefill, segmented prefill, decode), the dense MLP, the MoE block with the router, the decoder layer, the backbone, and `KimiVLForCausalLM` with `forward`, `get_kv_spec`, `bind_kv_cache`, `get_weight_mappings` and `load_weights`. |
| `plugin.py` | The `vllm.general_plugins` entry point that registers the factory with vLLM in every process. |

### Parallelism

Attention shards the heads across tensor-parallel ranks: `q_proj`,
`kv_b_proj` and `o_proj` hold the rows or columns of the rank's heads, and
`kv_a_proj_with_mqa` and `kv_a_layernorm` are replicated, so each rank writes
the full latent row of each token to its own cache. The dense MLP and the
shared experts shard their intermediate dimension. The routed experts use
expert parallelism over the TP group: rank r holds the full experts
`[r * 64 / TP, (r + 1) * 64 / TP)`, and the router runs on every rank with
replicated weights. The embedding and the LM head shard the vocabulary. Each
attention block and each MLP or MoE block ends with one all-reduce. The TP
degree must divide the 16 heads, the 64 routed experts, the MLP sizes and the
vocabulary; the model raises `ValueError` otherwise. At TP 16 each rank holds
1 head and 4 routed experts of each MoE layer.

### Kernels

The model calls these `vllm_neuron.functional` (NF) APIs. Each one runs its
NKI kernel when the kernel's constraints hold and the tensors are on a Neuron
device, and a PyTorch implementation otherwise (CPU mode).

| Phase | Operation | API |
| --- | --- | --- |
| Prefill and decode | `q_proj`, `kv_a_proj_with_mqa`, and the `kv_b_proj` expansion of the latent context to K and V | `NF.qkv_proj` (BSD layout, no fused norm) |
| Full prefill | Causal attention over the current step | `NF.flash_attention` |
| Segmented prefill and decode | Attention over the latent context read from the paged cache; each query row attends to the keys `[0, position]` (`bound_min`, `bound_max`), with the query rows padded to a multiple of 128 | `NF.flash_attention` |
| Prefill and decode | `o_proj` | `NF.o_proj` (BNdS layout) |
| Prefill and decode | Dense MLP (layer 0) and shared experts | `NF.mlp` (no fused norm) |
| Prefill and decode | Routed experts: every local expert for every token, scaled by the dense routing weight (zero for an expert the token did not choose) | `NF.moe_tkg` with `is_all_expert=True` and `POST_SCALE` |

The norms, RoPE, the cache write and read, the router, the embedding
(`VocabDimShardedEmbedding`), the LM head (`ColumnParallelLinear`) and the
sampler (`vllm_neuron.nn.sampler.Sampler`) are torch ops or `vllm_neuron.nn`
modules. The router computes in fp32, as the HF model does.

### KV cache

Each layer has one key-only cache (`LayerSpec(key_only=True)`, one KV head)
with a row of 576 values per token: `kv_a_layernorm(compressed_kv)` (512) and
the roped `k_pe` (64). The attention expands the latent context through
`kv_b_proj` at each step (no weight absorption), as the HF model does.

The cache write takes the block and the position of each token from
`paged_slot_indices` (`vllm_neuron.model.kv_cache`), which sends a padding slot
(-1) to the null block. The cache read sends a block-table entry of -1 to the
null block; the attention bounds remove those positions.

### Checkpoint revision

`load_weights` calls `resolve_checkpoint_dir` first. For a Hub id with a
revision in the vLLM config (`--revision`), it downloads the safetensors files
of that revision and loads them from their snapshot directory. The plugin's
`SafetensorsCheckpoint` alone reads a Hub id at its default branch.

## Feature status

"Covered by" names a test in `../test/` that runs the feature. The CPU unit
tests, the integration test and the serve smoke ran on vLLM Neuron
0.32.0.1.3.0, the device runs on one `trn2.48xlarge` at TP 16 and LNC 1 (see
the README's validation report).

| Feature | Status |
| --- | --- |
| Text generation | Covered on CPU by `test/unit/test_tiny_model.py` and `test/unit/test_tiny_e2e.py`. On device by `test/integration/test_model.py` (TP 16, LNC 1, two single-sentence prompts of 27 and 24 tokens and 16 decoded tokens each, `max_model_len` 2,048, batch 1 and batch 4): both cases passed. `vllm serve` with the README command passed the serve smoke. |
| Image and video input | Not implemented. The class does not declare multimodal support to vLLM (covered by `test/unit/test_registration.py`), and `forward` rejects `inputs_embeds`. |
| Registration through the plugin entry point | Covered by `test/unit/test_registration.py`. |
| Config parsing and the factory checks | Covered by `test/unit/test_registration.py` (the pinned `config.json` through vLLM's `KimiVLConfig`, and 9 rejected settings). |
| Checkpoint mappings | Covered by `test/unit/test_loading.py`: at the pinned size and TP 16, every parameter has a mapping, every text decoder tensor of the pinned revision is read once, and every parameter has the shape and dtype that its sharding gives. |
| `load_weights` and the shards of every rank (TP and EP) | Covered by `test/unit/test_loading.py` on a tiny checkpoint at TP 4 on CPU (every shard against the HF layout), and run by the model runner in `test/unit/test_tiny_e2e.py`. |
| Router (top-k choice and weights) | Covered by `test/unit/test_components.py`: 6 of 64 experts, against the HF router at TP 4. |
| MoE block (routed experts with EP, shared experts) | Covered by `test/unit/test_components.py`: three-way against the HF block at TP 4. |
| Full prefill (segmented prefill off) and decode | Covered on CPU by `test/unit/test_tiny_model.py` (a 250-token prompt in one step, then 16 decode steps, three-way against HF). Not used on device: the tested configuration turns segmented prefill on. |
| Segmented prefill and decode | Covered on CPU by `test/unit/test_tiny_model.py` (two 128-token steps, then 16 decode steps, three-way against HF) and by `test/unit/test_tiny_e2e.py` (the vLLM offline pipeline at TP 4, batch 2, 512-token steps; the 700-token prompt takes two steps). On device by `test/integration/test_model.py` (each prompt fits in one 1,024-token step): passed. On device, a prompt that takes more than one step ran only in the long-prompt serve smoke of the validation report (1,467 prompt tokens, 512 generated tokens), which checks the lengths and the finish reason, not the logits. |
| Prompts longer than the two single-sentence prompts | Untested for accuracy, up to the 2,048-token model length. The long-prompt serve smoke (1,467 prompt tokens, 1,979 of the 2,048 positions) checks only the lengths. The decoder has no sliding window, no ALiBi and no chunked attention, so the integration test has no long-prompt case. |
| Padding slots in the KV write | Covered by `test/unit/test_tiny_model.py`: the prefill pads to 256 tokens with slot -1, and the unused last cache block stays zero. |
| Rejection of chunked prefill without segmented prefill, and of an FP8 KV cache | Covered by `test/unit/test_registration.py`. |
| Revision of the weight files | Covered by `test/unit/test_registration.py`, with `snapshot_download` replaced by a stub. |
| Full-vocabulary logprobs (`max_logprobs=-1`, `raw_logits`) and greedy on-device sampling | Covered on CPU by `test/unit/test_tiny_e2e.py`. Used on device by `test/integration/test_model.py`: passed. |
| NKI kernels | The NF calls above. The CPU tests run their PyTorch implementations. On device, the integration test and the serve smoke run these calls at TP 16 and LNC 1; their logs do not record which calls ran the NKI kernel and which the PyTorch implementation. No log of the run has an `[lnc1-fallback]` warning. |
| Prefix caching | Untested. The tested configurations turn it off. |
| Speculative decoding | Not implemented. `forward` rejects `spec_decode_metadata`. |
| Non-greedy on-device sampling | Untested. |
| Model lengths above 2,048 | Untested. |
| Quantization, FP8 KV cache | Not implemented. The factory rejects a `quantization_config`, a dtype other than bfloat16 and an FP8 KV cache dtype. |
| LoRA, data parallelism, prompt embeddings | Not implemented. |
| Trn3 | Not tested. |

## Configurations the factory rejects

`validate_config` raises `ValueError` for a `q_lora_rank` that is not null, a
RoPE type other than `default` in `rope_scaling` or `rope_parameters`,
`n_group` or `topk_group` other than 1, a router other than `noaux_tc` with
`sigmoid` scores, an activation other than `silu`, `attention_bias=True`, a
dtype other than bfloat16 and a `quantization_config`.
`validate_engine_config` raises `ValueError` for a KV cache dtype other than
`auto` or `bfloat16`, and when `max_num_batched_tokens` is less than
`max_model_len` and `kv_segment_size_buckets` is unset (segmented prefill off):
full prefill would then not attend to the tokens of the earlier prefill steps.
