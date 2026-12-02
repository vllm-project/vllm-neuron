# HY-V3

This directory holds the native (`neuron_native`) implementation of HY-V3.
The reference checkpoint is `tencent/Hy3-preview-Base` (revision
`54a62bb00a50195423bffb6b55e91aa28b6a8ce2`).

HY-V3 is a text-only mixture-of-experts decoder. The implementation covers the
BF16 checkpoint.

## Architecture

| Item | Value |
|---|---|
| Registry name | `HYV3ForCausalLM` |
| Decoder layers | 80. Layer 0 has a dense MLP (intermediate size 13312); layers 1 to 79 have a MoE block |
| Routed experts | 192, top-8, expert intermediate size 1536, SiLU gated, no bias |
| Shared experts | 1, intermediate size 1536, SiLU gated |
| Router | Sigmoid of the FP32 router logits. The expert bias (`expert_bias`, FP32) is added for the top-8 selection only; the weights are the unbiased scores, renormalized to sum 1 and scaled by `router_scaling_factor` (2.826) |
| Attention | GQA, 64 Q heads, 8 KV heads, head dimension 128 (Q width 8192 against a hidden size of 4096), no bias |
| Normalization | RMSNorm (normalize in FP32, cast, then scale), plus per-head QK RMSNorm before RoPE |
| Position embedding | RoPE (rotate_half), `rope_theta = 11158840` |
| Context | 262144 (`max_position_embeddings`) |
| Hidden size | 4096 |
| Vocabulary | 120832, untied LM head |
| Multi-token prediction | One MTP layer in the checkpoint (layer 80); not built and not loaded |
| Dtype | BF16 |

## Differences from Qwen3

- The RMSNorm casts the normalized value to the input dtype before it
  multiplies by the weight, as the HF HY-V3 RMSNorm does.
- Layer 0 has a dense MLP. Each later layer has a MoE block with a shared
  expert, whose output is added to the routed output.
- The router is a sigmoid router with an expert bias that changes only the
  selection, as in the HF `HYV3TopKRouter`. It runs in PyTorch in FP32, on
  the SP shard in prefill and on the full batch in decode.
- The routed experts use expert parallelism over the TP group. With EP equal
  to TP, each rank holds `192 / TP` experts with the full expert intermediate
  size. A smaller EP degree also shards the expert intermediate size over the
  ranks of one EP partition.
- The prefill MoE gathers the SP shards, runs the blockwise `moe_cte` kernel on
  the local experts, and reduce-scatters the result. The decode MoE runs the
  `moe_tkg` kernel in all-expert mode and all-reduces the result.
- In CPU mode, the dense and shared-expert MLPs compute the down projection in
  FP32 under TP, so that each rank does not round its partial sum before the
  reduction (`mlp_fallback.py`). On Neuron they call `NF.mlp`, which runs the
  NKI MLP kernel.

## Feature Status

| Feature | Status |
|---|---|
| Tensor parallelism | TP 64 at LNC 2 ran on device with vLLM Neuron 0.32.0.1.3.0 (`test/integration/test_model.py` and the serve smoke in the README validation report). The factory rejects a degree that does not divide the 64 Q heads, or that neither divides the 8 KV heads nor is a multiple of them; the model rejects a degree that does not divide the MLP intermediate sizes. Other degrees run only in the CPU unit tests (TP 1, 2 and 4) and are untested on device. |
| LNC | LNC 2. In the device run, each of the 64 ranks logs 8.84 GiB of model weights and 24.00 GiB of HBM per logical NeuronCore, and no log has an `[lnc1-fallback]` warning. LNC 1 is untested. |
| Expert parallelism | EP 64 over the TP group (`--enable-expert-parallel` with the default `ep_degree`) ran on device, in the integration test and the serve smoke. Other EP degrees run only in the CPU unit tests. |
| Data parallelism with EP | The code can span EP over data-parallel replicas (`wide_ep_group` collectives only). It runs only in the CPU unit tests (`test_hy_v3_modules.py`), and is untested on device. |
| Sequence parallelism (prefill) | Supported by the code (the prefill exchanges SP shards). The integration test and the serve smoke run it on device, and the tiny CPU test runs it on CPU. |
| Context length | The integration test runs a 2,048-token model length and validates the logits of two short prompts only. It asserts `result.passed` and then the per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every prompt. Accuracy at longer prompts, up to 2,048 tokens, is untested, and so is any model length above 2,048, up to the 262,144 tokens of `max_position_embeddings`. The long-prompt serve smoke reaches 1,958 of the 2,048 positions (1,446 prompt tokens and 512 generated tokens) and checks only the lengths and the finish reason. |
| On-device sampling | Supported by the code (`vllm_neuron.nn.sampler.Sampler`). The integration test and the serve smoke run greedy on-device sampling (`all_greedy`); other sampling settings are untested. |
| Quantization | Not supported. The factory accepts `quantization` `None` or `"bf16"` and rejects a checkpoint with a `quantization_config`. |
| FP8 KV cache | Present in the code (quantize-on-write under `kv_cache_dtype=fp8`), untested. |
| Tied embeddings | Not supported. The factory requires a separate `lm_head.weight`. |
| Linear bias | Not supported. The factory rejects `attention_bias=True` and `mlp_bias=True`. |
| Router variants | Only the sigmoid router with normalized top-k weights. The factory rejects `moe_router_use_sigmoid=False` and `route_norm=False`. |
| Multi-token prediction | Not supported. The MTP layer is not built. |
| Prefix caching | Untested. The tests and the serve smoke run with prefix caching off. |
| Chunked and segmented prefill | The prefill attention uses `NF.segmented_attention` when segmented prefill is on; untested. With segmented prefill off, the factory rejects `max_num_batched_tokens < max_model_len`, because a later prefill step would not read the earlier tokens. |
| Padding slots in the KV write | The prefill and decode KV writes map slots through `paged_slot_indices` (or `scatter_new_kv`), which send `PAD_SLOT_ID` (-1) to the null block. |
| LoRA | Not supported. |
| Speculative decoding | Untested. The MTP layer is not built, so MTP speculative decoding is not supported. |

## Kernel Paths

Each main path goes through an `NF` API, which uses its NKI kernel when its
eligibility check passes and its PyTorch fallback otherwise. In CPU mode
(`VLLM_NEURON_CPU_MODE=1`) `can_run_kernel` is false, so every path takes the
PyTorch fallback.

| Phase | Operation | API |
|---|---|---|
| Prefill | QKV projection with per-head QK-norm and RoPE | `NF.qkv_proj` |
| Prefill | Causal attention | `NF.flash_attention` |
| Prefill | Segmented prefill attention | `NF.segmented_attention` |
| Prefill | Output projection | `NF.o_proj` |
| Prefill | Dense and shared-expert MLP | `NF.mlp` |
| Prefill | Router | `hy_v3_route` (PyTorch, FP32) |
| Prefill | Routed experts (blockwise) | `NF.moe_cte` (shard_on_block) with `NF.build_blockwise_mapping` |
| Decode | Attention mask | `NF.gen_attention_decode_mask` |
| Decode | QKV, QK-norm, RoPE, attention, output projection | `NF.attention_decode` |
| Decode | Dense and shared-expert MLP | `NF.mlp` |
| Decode | Router | `hy_v3_route` (PyTorch, FP32) |
| Decode | Routed experts (all-expert mode) | `NF.moe_tkg` |

## Files

| File | Content |
|---|---|
| `__init__.py` | Exports the factory and the config. |
| `config.py` | `HYV3Config.from_configs(hf_config, neuron_config)`. |
| `factory.py` | The registered `nn.Module`. Validates the config and the engine settings and builds `model.py`. |
| `model.py` | The model: `forward`, `get_kv_spec`, `bind_kv_cache` and `load_weights`. |
| `mlp_fallback.py` | The CPU-mode SiLU MLP with an FP32 down projection. |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point. |

`mlp_fallback.py` is adapted from `_torch_mlp_impl` in
`vllm_neuron/functional/mlp.py` of vLLM Neuron 0.32.0.1.3.0. It keeps only the
no-norm, no-bias SiLU case, and adds an output dtype for the down projection.
The shared fallback rounds the down projection to the input dtype, so under
TP each rank rounds its partial sum to BF16 before the reduction. The model
uses this file only when `can_run_kernel` is false (CPU mode); on Neuron it
calls `NF.mlp`.
