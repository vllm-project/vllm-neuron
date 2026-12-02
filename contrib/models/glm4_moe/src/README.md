# GLM-4.5 MoE (`Glm4MoeForCausalLM`)

This directory holds the native (`neuron_native`) implementation of GLM-4.5
MoE for vLLM Neuron 0.32.0.1.3.0. The reference checkpoint is
`zai-org/GLM-4.5-Air` (revision `a24ceef6ce4f3536971efe9b778bdaa1bab18daa`).
The model is text only.

The layout of `model.py` follows the plugin's BF16 Qwen3 model
(`vllm_neuron/model/qwen3/model.py`). The attention, the MoE block and the
dense MLP are written with torch operations.

## Architecture

| Item | Value (GLM-4.5-Air) |
|---|---|
| Registry name | `Glm4MoeForCausalLM` |
| Decoder layers | 46: layer 0 has a dense MLP, layers 1 to 45 are MoE layers |
| Hidden size | 4096 |
| Attention | GQA, 96 Q heads, 8 KV heads, head dimension 128, bias on Q, K and V, no bias on O, no QK-norm |
| Position embedding | Partial RoPE: the first 64 of the 128 channels of each head rotate (`partial_rotary_factor` 0.5), theta 1,000,000; 131,072 positions in the config |
| Dense MLP (layer 0) | SiLU gated, intermediate size 10944 |
| MoE | 128 routed experts (SiLU gated, intermediate size 1408), top-8, sigmoid router with a selection-only correction bias (`e_score_correction_bias`), `norm_topk_prob`, one group (`n_group` 1), one shared expert of intermediate size 1408 |
| Normalization | RMSNorm (eps 1e-5), computed in FP32, pre-norm decoder layer |
| Vocabulary | 151552, untied LM head |
| Dtype | BF16 (the router correction bias is FP32 in the checkpoint) |
| MTP | The checkpoint holds one multi-token prediction layer (index 46). The model does not build or load it. |

## Layout

- **Attention.** Each KV group of 12 Q heads is padded to 16 Q slots, 128
  slots in total. A pad slot has zero Q weights, a zero Q bias and zero
  O-proj rows, so its output is exactly zero. Each rank holds 128 / TP slots
  and the one KV head of its group: at TP 32, 4 slots and 1 KV head, with
  every fourth rank holding pad slots only and each KV head on 4 ranks.
- **Partial RoPE.** The weight loader permutes the Q and K channels inside
  each head, and the inverse frequencies of the pass-through channels are
  zero, so a full-head `rotate_half` gives the transformers result. The
  permutation index is always a CPU tensor, because the runner builds the
  model on the meta device.
- **Dense layer 0.** Each rank holds `ceil(10944 / TP)` contiguous channels
  (342 at TP 32), zero-padded to a multiple of 128 (384).
- **MoE layers.** The router runs in FP32: sigmoid scores, the correction
  bias for the selection only, and `top_k` max passes with a dense mask
  (no top-k index, gather, scatter or cumulative sum). On a tie the lowest
  expert index wins. The routed experts shard over the TP group: each rank
  holds `128 / TP` experts (4 at TP 32) with the full intermediate size,
  computes them for all tokens, scales each by its dense routing weight (a
  token that did not select the expert adds exactly 0), and adds its slice
  of the shared expert (`1408 / TP` channels, 44 at TP 32, zero-padded to
  128). The MoE block selects its routing columns from the TP rank tensor,
  so all ranks trace one graph.
- **Finite sentinels.** The attention mask and the router use the finite
  value -1e9, not the FP32 minimum, which becomes -inf in BF16.
- **FP32 TP sums.** The attention O-proj, the dense MLP and the MoE block
  sum the partials of all ranks with an FP32 reduce-scatter (prefill) or an
  FP32 all-reduce (decode), then go back to BF16.
- **Load-time check.** Each rank loads its weights to the CPU first, and
  `validate_loaded_weights` checks that every parameter has a finite value of
  the right shape and dtype before the weights move to the device.

## Files

| File | Purpose |
|---|---|
| `__init__.py` | Exports the factory and the config. |
| `config.py` | `Glm4MoeConfig.from_configs`, which reads both the pre-v5 layout and the transformers 5 `rope_parameters` layout (through `hoist_rope_parameters` of `vllm_neuron.model.config_utils`). |
| `factory.py` | The class that vLLM registers. It refuses unsupported configs, TP sizes and prefill settings at construction, then builds `model.py`. |
| `model.py` | Attention, dense MLP, MoE block, decoder layer, backbone, LM head, KV-cache spec and weight loading. |
| `plugin.py` | The `vllm.general_plugins` entry point that `pyproject.toml` installs. |

## KV cache

- Each rank caches one KV head of 128 per layer. The prefill and decode paths
  write the K/V of the active tokens with `index_put_` on the slots that
  `paged_slot_indices` of `vllm_neuron.model.kv_cache` gives, so a padding
  slot (-1) goes to the null block.
- The attention reads the prior positions of each sequence from the gathered
  paged cache and sets every other cache position to zero with `torch.where`
  before the matmuls. The K/V of the active tokens come from the current
  step. An unwritten slot or the null block cannot change the output.
- Prefill has two routes. With segmented prefill (`kv_segment_size_buckets`
  set), a prefill step reads the earlier steps of its prompt from the cache.
  Without it, a step attends only to its own tokens, so the factory refuses a
  configuration where a prompt can prefill in more than one step
  (`max_num_batched_tokens < max_model_len`).
- The FP8 KV cache path (quantize on write, scales from the checkpoint) is in
  the code but untested.

## Parallelism

Tensor parallelism shards the padded Q slots, the routed experts, the shared
expert and dense MLP intermediate dimensions, and the vocabulary. The factory
accepts a TP size that is a multiple of the 8 KV heads, divides the 128 padded
slots, divides the 96 checkpoint heads (vLLM checks this before it builds the
model), and divides the 128 experts, the expert intermediate size 1408 and the
vocabulary 151552: TP 8, 16 and 32 for GLM-4.5-Air.

- Prefill uses sequence parallelism: each rank holds `T / TP` of the tokens.
  The prefill bucket must be larger than TP and divisible by it.
- Decode all-reduces the attention, MLP and MoE outputs.
- The embedding and the LM head are sharded on the vocabulary dimension.
- Expert parallelism outside the TP group (`--enable-expert-parallel`),
  pipeline parallelism and data parallelism are not supported.

## Feature Status

"Device test" means that the integration test of this folder runs the path
on Neuron (TP 32 at LNC 2 on one `trn2.48xlarge`), and both of its cases
passed on vLLM Neuron 0.32.0.1.3.0. "Serve smoke" means the serve command
and the smoke requests of the same run, which also passed (see the
Validation report in the model folder's `README.md`). "CPU tests only" means
that only the CPU unit tests run it.

| Feature | Status |
|---|---|
| Tensor parallelism | TP 32 at LNC 2: device test and serve smoke on 0.32.0.1.3.0. TP 8 runs end to end in the CPU tests only (tiny random-weight model through vLLM); TP 2 to 32 run per component in the CPU tests. TP 8 and 16 on Neuron are untested. |
| LNC | LNC 2, the setting of the integration test and the serve command on 0.32.0.1.3.0. At TP 32 the workers log 6.55 GiB of model weights and 6.56 GiB of HBM in use of the 24 GiB of a rank. LNC 1, the 0.32.0.1.3.0 default with 12 GiB per rank, is untested. |
| Sequence parallelism (prefill) | Device test and serve smoke at TP 32 (every prefill at TP > 1 uses it). |
| Context length | The integration test validates the logits of two short prompts (6 and 11 tokens) with 16 generated tokens each at a 2048-token model length. The long-prompt serve smoke on 0.32.0.1.3.0 sent one 1,455-token prompt and generated 512 tokens (1,967 of the 2,048 positions); it checks the token counts and the finish reason only. The accuracy of longer prompts, and model lengths other than 2048 up to the 131,072 positions of the config, are untested. |
| Single-step prefill (segmented prefill off) | Device test and serve smoke: each prompt prefills in one step, padded to the 2048-token prefill bucket; the long-prompt serve smoke prefills its 1,455 tokens in one step. |
| Chunked prefill with segmented prefill | CPU tests only (the attention module over two prefill chunks on a paged cache). |
| Paged decode attention (torch) | Device test at batch 1 and batch 4, and serve smoke in the batch-4 decode graph (the long-prompt smoke decodes up to a 1,967-token sequence, with no accuracy check). |
| On-device sampling | Device test and serve smoke with greedy sampling (`all_greedy`). Other sampling settings are untested. |
| Batch size | The integration test runs batch 1 and batch 4, with the same prompt in every row of a batch; the 4 rows pass every bound but do not give the same logits. The serve smoke sends one request with 3 different prompts, which is not compared with a reference. Other batch sizes, and the accuracy of batches of different prompts, are untested on Neuron; the CPU tiny test runs batch 2 with different prompts. |
| Quantization | Not supported. The factory refuses a quantized or non-BF16 checkpoint. |
| FP8 KV cache | Untested. |
| Prefix caching | Untested. The integration test and the serve command run with prefix caching off. |
| MTP layer and speculative decoding | Not supported: the model does not load the MTP layer. The `rejection_sampler` call is in the code but untested. |
| QK-norm (`use_qk_norm: true`), no QKV bias, tied embeddings, `hidden_act` other than `silu`, `n_group` or `topk_group` other than 1, RoPE types other than `default`, more than 16 Q heads per KV head | Not supported. The factory refuses them. |
| LoRA, pipeline parallelism, pooling | Not supported. The implementation has no code for them. |

## Kernel Paths

The attention, the dense MLP, the router and the MoE block use torch
operations on every path, on Neuron and in CPU mode. The embedding, the LM
head and the sampler use the plugin's shared layers.

| Phase | Operation | Implementation |
|---|---|---|
| Prefill and decode | QKV projection with bias, permuted partial RoPE | torch (`Glm4MoeAttention._qkv_rope`) |
| Prefill and decode | Causal attention over the prior cache positions and the active tokens | torch (`glm4_moe_paged_attention`) |
| Prefill and decode | Dense MLP (layer 0) | torch (`Glm4MoeMLP`) |
| Prefill and decode | Router and MoE block with the shared expert | torch (`glm4_moe_route`, `Glm4MoeMoE`) |
| Prefill and decode | TP sums | FP32 reduce-scatter or all-reduce of the TP group |
| Embedding and LM head | Vocabulary-sharded embedding and column-parallel LM head | `vllm_neuron.nn` |
| Sampling | Greedy or top-k / top-p sampling on the vocabulary shards | `vllm_neuron.nn.sampler.Sampler` |

## Tests

The tests that ship with this model are in the folder above this one; see
the Testing section of its `README.md`. They reach this directory through
`test/_local_src.py`, which loads it by file location under the unique module
name `contrib_glm4_moe_src`, so no test needs the repository root on
`sys.path`.
