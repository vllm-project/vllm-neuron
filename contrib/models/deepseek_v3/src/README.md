# DeepSeek-V3 on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
DeepSeek-V3 decoder, registered as `DeepseekV3ForCausalLM`, the architecture
in the checkpoint `config.json`. The device validation runs
`ByteDance-Seed/academic-ds-9B`, a 9B checkpoint of this architecture; no
other checkpoint ran.

## Architecture

The values are those of `ByteDance-Seed/academic-ds-9B`. The code reads every
size from the config.

| Parameter | Value |
| --- | --- |
| Layers | 16: layer 0 with a dense MLP (`first_k_dense_replace` 1), layers 1 to 15 with a mixture of experts |
| Hidden size | 2,048 |
| Attention | Multi-head latent attention (MLA), 16 heads, query LoRA (`q_lora_rank` 1024: `q_a_proj`, `q_a_layernorm`, `q_b_proj`), `kv_lora_rank` 512 |
| Head dims | 128 without RoPE and 64 with RoPE for Q and K (192), 128 for V |
| RoPE | YaRN (factor 40, `original_max_position_embeddings` 4096, `beta_fast` 32, `beta_slow` 1, `mscale` = `mscale_all_dim` = 1.0), theta 10,000, on interleaved pairs (the input is de-interleaved before `rotate_half`) |
| Softmax scale | 192^-0.5 × (0.1 ln 40 + 1)², the HF YaRN correction |
| Dense MLP | SwiGLU, intermediate size 10,944 |
| Routed experts | 64, 8 per token, intermediate size 1,408 |
| Shared experts | 2 (one SwiGLU of intermediate size 2,816) |
| Router | `noaux_tc`, sigmoid scores, an fp32 correction bias for the choice, 8 expert groups of 8 with the 4 best groups kept (a group scores the sum of its two best biased experts), normalized top-k weights, routed scaling factor 1.0 |
| Norms | RMSNorm in fp32 (eps 1e-6; `q_a_layernorm` and `kv_a_layernorm` use eps 1e-6, the HF default) |
| Vocabulary | 129,280, untied LM head |
| Dtype | bfloat16; the router correction bias is kept in fp32 |

The checkpoint config sets `num_nextn_predict_layers` 1, but the checkpoint
holds no multi-token prediction tensors. A checkpoint that holds them stores
them after the last decoder layer (`model.layers.{num_hidden_layers}.*`);
`load_weights` has no mapping for them and leaves them unused.

| File | Contents |
| --- | --- |
| `config.py` | `DeepseekV3Config` and `from_configs`, which accepts a `PretrainedConfig`, a `config.json` path or a dict, with the YaRN parameters and the softmax scale. |
| `factory.py` | The `DeepseekV3ForCausalLM` factory that vLLM resolves. It validates the configs and builds the model. |
| `model.py` | RMSNorm, RoPE (default and YaRN), MLA attention (full prefill, segmented prefill, decode), the dense MLP, the MoE block with the group-limited router, the decoder layer, and `DeepseekV3ForCausalLM` with `forward`, `get_kv_spec`, `bind_kv_cache`, `get_weight_mappings` and `load_weights`. |
| `plugin.py` | The `vllm.general_plugins` entry point that registers the factory in every vLLM process. |

## Parallelism

Attention shards the heads across tensor-parallel ranks: `q_b_proj` (or
`q_proj`), `kv_b_proj` and `o_proj` hold the rows or columns of the rank's
heads, and `q_a_proj`, `q_a_layernorm`, `kv_a_proj_with_mqa` and
`kv_a_layernorm` are replicated, so each rank writes the full latent row of
each token to its own cache. The dense MLP and the shared experts shard their
intermediate dimension. The routed experts use expert parallelism over the TP
group: rank r holds the full experts `[r * 64 / TP, (r + 1) * 64 / TP)`, and
the router runs on every rank with replicated weights. The embedding and the
LM head shard the vocabulary. Each attention block and each MLP or MoE block
ends with one all-reduce. The TP degree must divide the heads, the routed
experts, the MLP sizes and the vocabulary; the model raises `ValueError`
otherwise. At TP 16 each rank holds 1 head and 4 routed experts of each MoE
layer.

## Kernels

The model calls these `vllm_neuron.functional` (NF) APIs. Each one runs its
NKI kernel when the kernel's constraints hold and the tensors are on a Neuron
device, and a PyTorch implementation otherwise (CPU mode).

| Phase | Operation | API |
| --- | --- | --- |
| Prefill and decode | `q_a_proj`, `q_b_proj` (or `q_proj`), `kv_a_proj_with_mqa`, and the `kv_b_proj` expansion of the latent context to K and V | `NF.qkv_proj` (BSD layout, no fused norm) |
| Full prefill | Causal attention over the current step | `NF.flash_attention` |
| Segmented prefill and decode | Attention over the latent context read from the paged cache; each query row attends to the keys `[0, position]` (`bound_min`, `bound_max`), with the query rows padded to a multiple of 128 | `NF.flash_attention` |
| Prefill and decode | `o_proj` | `NF.o_proj` (BNdS layout) |
| Prefill and decode | Dense MLP and shared experts | `NF.mlp` (no fused norm) |
| Prefill and decode | Routed experts: every local expert for every token, scaled by the dense routing weight (zero for an expert the token did not choose) | `NF.moe_tkg` with `is_all_expert=True` and `POST_SCALE` |

The norms, RoPE, the cache write and read, the router (in fp32, as in the HF
model), the embedding, the LM head and the sampler are torch ops or
`vllm_neuron.nn` modules. The RoPE inverse frequencies are computed once on
the CPU in fp32, in the order of transformers, and kept in a non-persistent
buffer that moves to the device with the model.

## KV cache

Each layer has one key-only cache (`LayerSpec(key_only=True)`, one KV head)
with a row of 576 values per token: `kv_a_layernorm(compressed_kv)` (512) and
the roped `k_pe` (64). The attention expands the latent context through
`kv_b_proj` at each step (no weight absorption), as the HF model does. The
cache write sends a padding slot (-1) to the null block, and the cache read
sends a block-table entry of -1 to the null block; the attention bounds remove
those positions.

## Checkpoint revision

`load_weights` calls `resolve_checkpoint_dir` first. For a Hub id with a
revision in the vLLM config (`--revision`), it downloads the safetensors files
of that revision and loads them from their snapshot directory, so the weights
match the config and tokenizer that vLLM read.

## Feature status

"Device test" means that the integration test of this folder (TP 16 at LNC 1
on one `trn2.48xlarge`, vLLM Neuron 0.32.0.1.3.0) or its `vllm serve` smoke
ran the path in the run that the Validation report in the model folder's
`README.md` describes.

| Feature | Status |
| --- | --- |
| Text generation with the query LoRA, YaRN RoPE and the group-limited router | Device test (logits of prompts of 24 and 11 tokens at batch 1 and 4, and the serve smoke), and CPU tests (`test_tiny_model.py`; `test_tiny_e2e.py` with default RoPE) |
| Segmented prefill | Device test and CPU tests. In the integration test every prompt fits in one 1,024-token step; a multi-step prefill runs on device only in the long-prompt serve smoke (a 1,451-token prompt in two steps), which checks lengths only |
| Full prefill (segmented prefill off) | CPU only (`test_tiny_model.py`) |
| Direct `q_proj` (`q_lora_rank` null) with default RoPE | CPU only (`test_tiny_model.py`, `test_loading.py`) |
| Router (expert groups, top-k) and MoE block with EP | Checked on CPU against the HF modules at TP 4 (`test_components.py`) |
| RoPE tables and softmax scale | Checked on CPU against the transformers modules (`test_registration.py`) |
| Checkpoint mappings and `load_weights` | Checked on CPU (`test_loading.py`: the mappings at TP 16 on the meta device, every shard of tiny checkpoints at TP 4) |
| Greedy on-device sampling, full-vocabulary raw logits | Device test and CPU tests |
| Model lengths above 2,048, positions past `original_max_position_embeddings` (4,096) | Untested |
| Prefix caching, non-greedy on-device sampling, asynchronous scheduling, batch sizes other than 1 and 4 | Untested |
| Multi-token prediction layers, speculative decoding | Not implemented; `forward` rejects `spec_decode_metadata` |
| Quantized checkpoints (for example FP8 block-quantized weights), FP8 KV cache | Not supported (the factory rejects them) |
| LoRA, data parallelism | Not implemented |
| Trn3 | Not tested |

## Configurations the factory rejects

`validate_config` raises `ValueError` for a RoPE type other than `default` or
`yarn` in `rope_scaling` or `rope_parameters`, a router other than `noaux_tc`
with `sigmoid` scores, an `n_group` that does not split the routed experts
into groups of at least 2, a `topk_group` outside `[1, n_group]`, a
`num_experts_per_tok` above the experts of `topk_group` groups,
`moe_layer_freq` other than 1, an activation other than `silu`,
`attention_bias=True`, `tie_word_embeddings=True`, a dtype other than
bfloat16 and a `quantization_config`. `validate_engine_config` raises
`ValueError` for a KV cache dtype other than `auto` or `bfloat16`, and when
`max_num_batched_tokens` is less than `max_model_len` without
`kv_segment_size_buckets`: full prefill would then not attend to the tokens
of the earlier prefill steps.
