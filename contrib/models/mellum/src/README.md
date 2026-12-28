# Mellum

This directory holds the native (`neuron_native`) implementation of Mellum.
The reference checkpoint is `JetBrains/Mellum2.1-12B-A2.5B-Thinking`
(revision `92ddae9fc7665e9f801d141d2e5a6b2caf2460c4`).

Mellum is a text-only mixture-of-experts decoder. Its sliding-window layers
and full-attention layers alternate, and each layer type has its own RoPE.
The implementation covers the BF16 checkpoint.

## Architecture

| Item | Value |
|---|---|
| Registry name | `MellumForCausalLM` |
| Decoder layers | 28, each with attention and an MoE block. The layer types repeat `[sliding_attention] x 3, full_attention` |
| Routed experts | 64, top-8, expert intermediate size 896, SiLU gated |
| Shared experts | None |
| Router | Softmax over the 64 experts, then the top-8 probabilities, renormalized (`norm_topk_prob=True`) |
| Attention | GQA, 32 Q heads, 4 KV heads, head dimension 128, no bias |
| Sliding window | 1,024 tokens on the 21 `sliding_attention` layers (a query at position `p` sees the keys `p - 1023` to `p`). The 7 `full_attention` layers see every earlier token |
| Normalization | RMSNorm, plus per-head QK RMSNorm (over the head dimension) before RoPE |
| Position embedding | RoPE (rotate_half), `rope_theta = 500000`. The full-attention layers use YaRN (factor 16 over 8,192 original positions, attention factor 1.2773); the sliding layers use the default RoPE |
| Context | 131,072 (`max_position_embeddings`) |
| Hidden size | 2304 |
| Vocabulary | 98,304, untied LM head |
| Dtype | BF16 |

## Differences from Qwen3 and GPT-OSS

The attention follows the Qwen3 model of vLLM Neuron (per-head QK-norm before
RoPE). The sliding-window layers and the expert-parallel MoE block follow its
GPT-OSS model. The differences:

- Two RoPE tables, one for each layer type: YaRN for the full-attention
  layers and the default RoPE for the sliding layers. Each layer gets the
  table of its type.
- The output projection keeps the FP32 partial of each rank
  (`o_proj_fp32.py`), and the tensor-parallel sum of the partials runs in
  FP32, with one rounding to BF16 after the sum. The decode attention kernel
  runs without its output projection for this reason. The partial sums of
  the MoE output are added in FP32 too.
- The decode MoE does not use the fused `moe_block_tkg` kernel, whose router
  multiplies a BF16 norm output by BF16 weights. The decode router computes
  the RMSNorm in FP32, then the router logits with FP32 accuracy (the FP32
  input is split into three parts that BF16 holds exactly), then the top-8
  selection with exact FP32 compares (a tie selects the lower expert index).
  The experts run in the all-expert `moe_tkg` kernel with these affinities.
- The blockwise MoE prefill kernel reads the hidden dimension in tiles larger
  than 128, so the prefill pads the hidden size with zeros from 2,304 to
  3,072 for the kernel and removes the padding after it.
- The decode block table is padded to a multiple of 256 tokens (the 2
  programs of LNC 2 times 128 partitions), the granularity in which the
  decode attention kernel splits the prior tokens. The model runner trims
  the table of a sliding layer to the window plus one block, rounded up to
  128 tokens: 36 blocks of 32 tokens (1,152 tokens) for the 1,024-token
  window, which is not a multiple of 256. The padding columns repeat the
  last block of the row, and the prior mask of the kernel removes them.

## Feature Status

| Feature | Status |
|---|---|
| Tensor parallelism | TP 16 at LNC 2 is the configuration of `test/integration/test_model.py` (device results pending). The code shards the Q heads and the vocabulary, and replicates the KV heads when TP is larger than 4; the model rejects a degree that does not divide the Q heads or the vocabulary. `test/unit/test_loading.py` builds the model at TP 16 on the meta device, and `test/unit/test_tiny_e2e.py` runs a tiny model at TP 2 in CPU mode. Other degrees are untested. |
| Expert parallelism | EP over the same ranks as TP (`--enable-expert-parallel`), 4 of the 64 experts per rank at TP 16: the configuration of the integration test. Without EP, the code splits the expert intermediate size over the ranks; that layout is untested. EP across data-parallel replicas is rejected. |
| LNC | LNC 2. The BF16 `moe_cte` (shard_on_block) kernel needs 2 physical NeuronCores; at LNC 1 it takes its PyTorch fallback. LNC 1 is untested. |
| Sequence parallelism (prefill) | Supported by the code (the prefill exchanges SP shards). The integration test and the tiny CPU test run it. |
| Sliding window | Prefill passes the window to `NF.flash_attention` (or `NF.segmented_attention`); decode passes `swa_start_pos_ids` to `NF.attention_decode`, in the frame of the block table that the model runner trims to the window. The integration test has one prompt of 1,408 to 1,472 tokens that crosses the window (device results pending). `test/unit/test_components.py` checks the prefill window against transformers, and `test/unit/test_tiny_e2e.py` runs prefill and decode past a 32-token window in CPU mode. |
| Context length | The integration test runs a 2,048-token model length and validates prompts of up to 1,472 tokens. Accuracy at longer prompts, up to 2,048 tokens, and model lengths above 2,048, up to 131,072, are untested. |
| On-device sampling | Supported by the code (`vllm_neuron.nn.sampler.Sampler`). The integration test runs greedy on-device sampling (`all_greedy`); other sampling settings are untested. |
| Quantization | Not supported. The factory accepts `quantization` `None` or `"bf16"` and rejects a checkpoint with a `quantization_config`. |
| FP8 KV cache | Present in the code (quantize-on-write under `kv_cache_dtype=fp8`), untested. |
| Tied embeddings | Not supported. The factory requires a separate `lm_head.weight`. |
| Attention bias, dense MLP layers | Not supported. The factory rejects `attention_bias=True` and an `mlp_layer_types` entry other than `sparse`. |
| Prefix caching | Untested. The tests run with prefix caching off. |
| Chunked and segmented prefill | The prefill attention uses `NF.segmented_attention` when segmented prefill is on; untested. With segmented prefill off, the factory rejects `max_num_batched_tokens < max_model_len`, because a later prefill step would not read the earlier tokens. `test/unit/test_tiny_e2e.py` checks the rejection. |
| Padding slots in the KV write | The prefill KV write maps slots through `paged_slot_indices`, which sends `PAD_SLOT_ID` (-1) to the null block (`test/unit/test_components.py`). In decode, the attention kernel writes the cache from `build_per_head_slot_mapping`, and skips a pad slot. |
| LoRA, speculative decoding | Untested. |

## Kernel Paths

Each main path goes through an `NF` API, which uses its NKI kernel when its
eligibility check passes and its PyTorch fallback otherwise. In CPU mode
(`VLLM_NEURON_CPU_MODE=1`) `can_run_kernel` is false, so every path takes the
PyTorch fallback.

| Phase | Operation | API |
|---|---|---|
| Prefill | QKV projection, QK-norm and RoPE | `NF.qkv_proj` |
| Prefill | Causal attention (window on the sliding layers) | `NF.flash_attention` |
| Prefill | Segmented prefill attention | `NF.segmented_attention` |
| Prefill | Output projection with an FP32 partial | `o_proj_fp32` (`kernels/o_proj_fp32_partial.py`) |
| Prefill | Router (FP32) | `NF.router` |
| Prefill | Routed experts (blockwise) | `NF.moe_cte` (shard_on_block) with `NF.build_blockwise_mapping` |
| Decode | QKV projection, QK-norm, RoPE, paged attention and KV write | `NF.attention_decode` |
| Decode | Output projection with an FP32 partial | `o_proj_fp32` (`kernels/o_proj_fp32_partial.py`) |
| Decode | RMSNorm and router (FP32) | PyTorch (`MellumSparseMoeBlock._decode_router`) |
| Decode | Routed experts (all experts of the rank) | `NF.moe_tkg`; where the NKI kernels do not run, `MellumSparseMoeBlock._local_experts_torch` |

## Files

| File | Content |
|---|---|
| `__init__.py` | Exports the factory and the config. |
| `config.py` | `MellumConfig.from_configs(hf_config, neuron_config)`. |
| `factory.py` | The registered `nn.Module`. Validates the config and builds `model.py`. |
| `model.py` | The model: `forward`, `get_kv_spec`, `bind_kv_cache` and `load_weights`. |
| `o_proj_fp32.py` | The output projection with an FP32 partial: the kernel dispatch and its PyTorch path. |
| `kernels/o_proj_fp32_partial.py` | The NKI kernel of the output projection with an FP32 output. |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point. |

`o_proj_fp32.py` and `kernels/` exist because vLLM Neuron 0.32.0.1.3.0 has no
output projection that keeps the FP32 partial of a rank: `NF.o_proj` has no
output dtype argument and calls its kernel with `output_dtype=None`, so a BF16
input gives a BF16 partial. The kernel copies the FP32 PSUM result into an
FP32 tile and stores an FP32 output. Its launch grid is the LNC degree of the
process.
