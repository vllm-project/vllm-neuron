# DeepSeek-V4-Flash

This directory holds the native (`neuron_native`) implementation of the
DeepSeek-V4 architecture (`DeepseekV4ForCausalLM`). The reference checkpoint
is `deepseek-ai/DeepSeek-V4-Flash` (revision
`60d8d70770c6776ff598c94bb586a859a38244f1`).

DeepSeek-V4-Flash is a text-only mixture-of-experts decoder. The checkpoint
stores FP8 and FP4 weights. The implementation dequantizes them to BF16 when it
loads them and computes in BF16.

## Architecture

| Item | Value |
|---|---|
| Registry name | `DeepseekV4ForCausalLM` |
| Decoder layers | 43: 2 sliding-window layers, 21 CSA layers (compression ratio 4) and 20 HCA layers (compression ratio 128) |
| Attention | 64 query heads and one shared K=V head, head dimension 512, low-rank query (`q_lora_rank` 1024), grouped low-rank output (8 groups, `o_lora_rank` 1024), a sink logit for each head |
| Sliding window | 128 tokens in every layer |
| Compressed attention | A CSA layer adds one entry for each 4 tokens (two overlapped windows), an HCA layer one entry for each 128 tokens. Each entry is a softmax-gated sum of the token projections of its window, normalized and rotated |
| CSA indexer | Selects the top 512 compressed entries. Not run (see Feature Status) |
| Position embedding | Interleaved partial RoPE on the last 64 channels: plain RoPE (theta 10000) in the sliding layers, YaRN (theta 160000, factor 16) in the compressed layers |
| Residual stream | Manifold-constrained hyper-connection with 4 streams (Sinkhorn normalization, 20 iterations) around the attention and the MoE, and a hyper head before the final norm |
| Routed experts | 256, top 6, expert intermediate size 2048, SwiGLU with the clamp `silu(min(gate, 10)) * clamp(up, -10, 10)`. Hash routing (`tid2eid[token]`) in the first 3 layers, top-6 of `sqrt(softplus(logits)) + bias` in the others, weights normalized and scaled by 1.5 |
| Shared experts | 1, intermediate size 2048, the same clamped SwiGLU |
| Hidden size | 4096 |
| Vocabulary | 129280, untied LM head |
| Multi-token prediction | One MTP layer in the checkpoint; not built and not loaded |
| Checkpoint storage | FP8 e4m3 with a 128 x 128 e8m0 block scale (attention and shared-expert projections), FP4 e2m1 with a 1 x 32 e8m0 block scale (routed experts), BF16 and FP32 for the other tensors |
| Compute dtype | BF16. The hyper-connection, the norms, the router and the sink logits compute in FP32 |

## Parallel layout

At tensor-parallel size `tp` (64 in the tested setup):

- Attention: each rank holds `64 / tp` query heads (1 at TP 64), a copy of the
  K=V head, and the `wo_a` columns of its heads with the matching `wo_b`
  columns. The rank output is an exact partial sum.
- MoE: each rank holds `256 / tp` complete routed experts (4 at TP 64) and a
  `2048 / tp` slice of the shared expert, padded with zeros to a multiple of
  128 for the kernel. Every rank computes the router for all tokens.
- Embedding and LM head: split on the vocabulary.
- One FP32 all-reduce after the attention and one after the MoE sum the rank
  partial outputs.

## Feature Status

| Feature | Status |
|---|---|
| Tensor parallelism | TP 64 at LNC 2 is the tested degree (`test/integration/test_model.py`). The factory rejects a degree that does not divide the 64 query heads, the 256 routed experts, the shared-expert size or the vocabulary. TP 1 and TP 2 run only in the CPU unit tests (`test/unit/test_tiny_e2e.py`) and are untested on device. |
| LNC | LNC 2. Each of the 64 ranks holds about 10.6 GB of weights and about 2.2 GB of KV cache (257 blocks), and LNC 2 gives it 24 GiB of HBM. LNC 1 is untested on device. The tiny CPU test (`test/unit/test_tiny_e2e.py`) runs its kernels in the NKI simulator at LNC 1. |
| Context length | At most 2,048 tokens (4 x `index_topk`). In that range a CSA layer has at most 512 entries, so the indexer would select every entry, and the attention without the indexer is exact. The factory rejects a longer model length. The integration test validates the logits at a 2,048-token model length with two short prompts and one prompt of 1,792 to 1,856 tokens, which crosses the sliding window and fills the HCA and CSA layers. |
| Sliding window and compressed attention | Covered by the long prompt of the integration test, which asks for its first line, outside the sliding window when the model answers, and by the 200-token prompts of the tiny CPU test (sliding window of 32 tokens). |
| Batch size | One prefill sequence for each step (the Neuron scheduler schedules one prefill at a time) and a decode batch of several sequences. The integration test runs batch 1 and batch 4. |
| On-device sampling | Supported by the code (`vllm_neuron.nn.sampler.Sampler`). The integration test runs greedy on-device sampling (`all_greedy`); other sampling settings are untested. |
| Quantization | The FP8 and FP4 checkpoint weights are dequantized to BF16 at load time. On-device FP8 or FP4 weights are not supported. vLLM must not apply the checkpoint's quantization config: serve with `--hf-overrides '{"quantization_config": null}'`. |
| FP8 KV cache | Not supported. The factory rejects a KV cache dtype other than the model dtype. |
| Prefix caching, chunked and segmented prefill | Not supported. The prefill attends to the tokens of the current step only, so the factory rejects prefix caching and a token budget below the model length, and the attention rejects a segmented step. |
| Prefill buckets | The factory accepts prefill buckets of 256, 512, 1,024 and 2,048 tokens above 128 tokens (the blockwise MoE token mapping of vLLM Neuron 0.32.0.1.3.0 needs a power-of-two bucket). The tested run uses one 2,048-token bucket. |
| Padding slots in the KV write | The KV write maps slots through `paged_slot_indices`, which sends `PAD_SLOT_ID` (-1) to the null block (`test/unit/test_components.py`). |
| Multi-token prediction | Not supported. The MTP layer is not built. |
| Pipeline, data and decode context parallelism, LoRA, speculative decoding | Not supported. The factory rejects pipeline, data and decode context parallelism and speculative decoding. LoRA is untested. |

## Kernel Paths

Each kernel path checks `can_run_kernel` and its shape rules, and uses the
PyTorch path otherwise. In CPU mode (`VLLM_NEURON_CPU_MODE=1`) the kernels run
in the NKI simulator when `NKI_SIMULATOR=1` is set, as in the unit tests, and
the PyTorch paths run otherwise.

| Phase | Operation | API |
|---|---|---|
| Both | `wq_a`, `wq_b`, `wkv`, the compressor `wkv` and `wgate`, each local group of `wo_a`, and `wo_b` | `NF.qkv_proj` (BSD layout, no norm) through `dense.project` |
| Both | Sink attention over the window keys and the compressed entries | `kernels/dsv4_sink_attention.py` through `sink_attention.sink_attention` (one group in prefill, one group for each sequence in decode) |
| Both | Shared expert with the SwiGLU clamps | nkilib MLP kernel in TKG mode through `dense.shared_expert` |
| Both | Router, hyper-connections, norms, rotary, compressor pooling | PyTorch (router and hyper-connections in FP32) |
| Prefill (more than 128 tokens) | Routed experts | `NF.moe_cte` (`shard_on_block`) with `NF.build_blockwise_mapping` |
| Decode (128 tokens or fewer) | Routed experts | `NF.moe_tkg` in all-expert mode |
| Decode | KV read of each sequence | PyTorch one-hot matmul over the cache blocks |

## Files

| File | Content |
|---|---|
| `__init__.py` | Exports the factory and the config. |
| `config.py` | `DeepseekV4FlashConfig.from_configs(hf_config, neuron_config)`. Reads the raw `config.json` form and the transformers `DeepseekV4Config` form. |
| `factory.py` | The registered `nn.Module`. Validates the config and the engine settings and builds `model.py`. |
| `model.py` | The model: `forward`, `get_kv_spec`, `bind_kv_cache` and `load_weights`. |
| `attention.py` | The sliding, CSA and HCA attention and the compressor. |
| `moe.py` | The router, the routed experts and the shared expert. |
| `layers.py` | RMS norms, the interleaved RoPE with YaRN, the hyper-connection and the hyper head. |
| `dense.py` | The projections and the clamped shared-expert MLP. |
| `weights.py` | The load-time FP8 and FP4 dequantization and the rank layout. |
| `mappings.py` | The map from the model parameters to the checkpoint keys. |
| `sink_attention.py` | The sink attention dispatch and its PyTorch path. |
| `kernels/dsv4_sink_attention.py` | The NKI sink attention kernel. |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point. |

Two pieces of this folder carry code that vLLM Neuron 0.32.0.1.3.0 does not
ship:

- `kernels/dsv4_sink_attention.py` and `sink_attention.py` are the attention
  core of the model: one shared K=V head of size 512, a sink logit for each
  head, and an additive mask. The shared `NF.flash_attention` kernel accepts a
  head size of at most 128 and has no sink logit.
- `dense.shared_expert` calls the nkilib MLP kernel in the way of `mlp()` in
  `vllm_neuron/functional/mlp.py` of vLLM Neuron 0.32.0.1.3.0, adapted to pass
  `ComputationMode.DECODE`. Only the TKG mode of the kernel applies the gate
  and up clamps. `mlp()` selects `AUTO` for this call, which runs the CTE mode
  above 96 tokens, and the CTE mode rejects the clamps. The PyTorch path of
  `mlp()` does not apply the clamps, so `dense.shared_expert` has its own
  PyTorch path with the clamps.
