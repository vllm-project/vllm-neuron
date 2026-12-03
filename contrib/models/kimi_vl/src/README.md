# Kimi-VL text decoder on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
text decoder of `moonshotai/Kimi-VL-A3B-Thinking-2506`, registered as
`KimiVLForConditionalGeneration`. The model takes text only.

## Architecture

The text decoder (`text_config` in the checkpoint, `model_type`
`deepseek_v3`) is a DeepSeek-V3 style decoder. The checkpoint stores its
tensors under `language_model.`. The MoonViT vision encoder (`vision_tower.`)
and the projector (`multi_modal_projector.`) are not implemented; their
tensors stay unused.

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
| `config.py` | `KimiVLTextConfig` and `from_configs`, which accepts a `PretrainedConfig` (the top-level Kimi-VL config or its `text_config`), a `config.json` path or a dict. |
| `factory.py` | The `KimiVLForConditionalGeneration` factory that vLLM resolves. It validates the configs and builds the text decoder from the `text_neuron_config` that the model runner gives for a config with a `vision_config`. |
| `model.py` | RMSNorm, RoPE, MLA attention (full prefill, segmented prefill, decode), the dense MLP, the MoE block with the router, the decoder layer, and `KimiVLForCausalLM` with `forward`, `get_kv_spec`, `bind_kv_cache`, `get_weight_mappings` and `load_weights`. |
| `plugin.py` | The `vllm.general_plugins` entry point that registers the factory in every vLLM process. |

## Parallelism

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

## Kernels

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

The norms, RoPE, the cache write and read, the router (in fp32, as in the HF
model), the embedding, the LM head and the sampler are torch ops or
`vllm_neuron.nn` modules.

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

The device runs are TP 16 at LNC 1 on one `trn2.48xlarge` with vLLM Neuron
0.32.0.1.3.0 (see the validation report in the model folder's `README.md`).

| Feature | Status |
| --- | --- |
| Text generation | Exercised on device (integration test and `vllm serve`) and on CPU (`test_tiny_model.py`, `test_tiny_e2e.py`) |
| Segmented prefill | Exercised on device and on CPU. On device, every logit-test prompt fits in one 1,024-token step; a multi-step prefill ran only in the long-prompt serve smoke, which checks lengths only |
| Full prefill (segmented prefill off) | CPU only (`test_tiny_model.py`) |
| Router and MoE block with EP | Checked on CPU against the HF modules at TP 4 (`test_components.py`) |
| Checkpoint mappings and `load_weights` | Checked on CPU (`test_loading.py`: the mappings at TP 16 on the meta device, every shard of a tiny checkpoint at TP 4) |
| Greedy on-device sampling, full-vocabulary raw logits | Exercised on device and on CPU |
| Model lengths above 2,048 | Untested |
| Prefix caching, non-greedy on-device sampling | Untested |
| Image and video input | Not implemented; the class does not declare multimodal support, and `forward` rejects `inputs_embeds` |
| Speculative decoding | Not implemented; `forward` rejects `spec_decode_metadata` |
| Quantization, FP8 KV cache | Not supported (the factory rejects them) |
| LoRA, data parallelism | Not implemented |
| Trn3 | Not tested |

## Configurations the factory rejects

`validate_config` raises `ValueError` for a `q_lora_rank` that is not null, a
RoPE type other than `default` in `rope_scaling` or `rope_parameters`,
`n_group` or `topk_group` other than 1, a router other than `noaux_tc` with
`sigmoid` scores, an activation other than `silu`, `attention_bias=True`, a
dtype other than bfloat16 and a `quantization_config`.
`validate_engine_config` raises `ValueError` for a KV cache dtype other than
`auto` or `bfloat16`, and when `max_num_batched_tokens` is less than
`max_model_len` without `kv_segment_size_buckets`: full prefill would then
not attend to the tokens of the earlier prefill steps.
