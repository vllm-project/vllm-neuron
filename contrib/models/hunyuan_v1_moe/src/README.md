# HunYuan-MoE-V1 (`HunYuanMoEV1ForCausalLM`)

This directory holds the native (`neuron_native`) implementation of
HunYuan-MoE-V1 for vLLM Neuron 0.32.0.1.3.0. The reference checkpoint is
`tencent/Hunyuan-A13B-Instruct` (revision
`290ddb9a56ed23c2c83a1c8081533e58925df952`). The model is text only: the
checkpoint has no vision tower (`vit_type` is null).

The attention is adapted from the BF16 Qwen3 model in
`vllm_neuron/model/qwen3/model.py`. The MoE block (expert parallelism, the
fused decode kernel and the blockwise prefill kernel) is adapted from the BF16
GPT-OSS model in `vllm_neuron/model/gpt_oss/model_bf16.py`. The
implementation covers the BF16 checkpoint and keeps all layers, all experts
and the original weights.

## Architecture

| Item | Value (Hunyuan-A13B-Instruct) |
|---|---|
| Registry name | `HunYuanMoEV1ForCausalLM` |
| Parameters | About 80B in total, about 13B active per token (160.8 GB of BF16 safetensors) |
| Decoder layers | 32, every layer a MoE layer |
| Hidden size | 4096 |
| Attention | GQA, 32 Q heads, 8 KV heads, head dimension 128, no bias |
| QK-norm | Per-head RMSNorm on Q and K, applied **after** RoPE |
| Routed experts | 64 per layer, top 8, SiLU gated (`down(silu(gate(x)) * up(x))`), intermediate size 3072, no bias |
| Router | Linear with an FP32 weight (`mlp.gate.wg`), softmax, top 8, the 8 weights renormalized to sum to 1 |
| Shared MLP | One SiLU gated MLP per layer (`mlp.shared_mlp`), intermediate size 3072, added to the routed output |
| Normalization | RMSNorm (eps 1e-5), computed in FP32 and cast to BF16 before the weight multiply, pre-norm decoder layer |
| Position embedding | Dynamic NTK-alpha RoPE: theta 10000, alpha 1000, so the base is `10000 * 1000 ** (128 / 126)`; 32768 positions |
| Vocabulary | 128167, LM head tied to the embedding (the checkpoint has no `lm_head.weight`) |
| Dtype | BF16 (the router weight FP32) |

## Differences from the Qwen3 and GPT-OSS models

- The per-head QK-norm (`query_layernorm` / `key_layernorm` in the
  checkpoint) runs after RoPE. Prefill uses the post-RoPE norm slot of
  `NF.qkv_proj`, and decode uses `rmsnorm_QK_post_rope_enabled=True` in
  `NF.attention_decode`, with the same learned weights.
- The RoPE base is scaled by the NTK alpha. HuggingFace changes the
  frequencies again only for a sequence longer than `max_position_embeddings`
  (32768), and the factory refuses a longer model length, so the base is
  static at every supported length.
- The router is the HuggingFace softmax, top-k and renormalization. A softmax
  over the top-k logits gives the same weights, and that is what the kernels
  compute (`router_act_fn=SOFTMAX` in decode, `activation="softmax"` in
  prefill), with the FP32 router weight.
- The shared MLP runs as a separate TP-sharded MLP (`NF.mlp`) next to the
  routed experts. Its partial sum and the routed partial sum go into one TP
  collective (an all-reduce in decode, a reduce-scatter in prefill).
- The checkpoint stores each expert as separate `gate_proj`, `up_proj` and
  `down_proj` tensors. The expert weight loaders (`expert_gate_up_loader`,
  `expert_down_loader` in `model.py`) read only the experts of the rank, and
  build the `[experts, hidden, 2 * intermediate]` gate/up and the
  `[experts, intermediate, hidden]` down weights that the MoE kernels read.
- `lm_head` is tied to the embedding. The vocabulary of 128167 does not divide
  by the TP degree, so the embedding and the LM head pad it to a multiple of
  TP (128176 at TP 16, 8011 entries per rank). The pad rows get zero weights,
  and with on-device sampling the forward pass gives the pad columns the
  lowest BF16 value, so the sampler cannot select them. The returned logits
  omit the pad columns.
- `config.py` reads the checkpoint's `config.json` (`rope_scaling` and
  per-layer lists for `moe_topk`, `moe_intermediate_size` and
  `num_shared_expert`) and a transformers 5 config (`rope_parameters`, through
  `hoist_rope_parameters` of `vllm_neuron.model.config_utils`).

## Files

| File | Purpose |
|---|---|
| `__init__.py` | Exports the factory and the config. |
| `config.py` | `HunYuanMoEV1Config.from_configs`. It refuses checkpoint features that the model does not implement. |
| `factory.py` | The class that vLLM registers. It refuses unsupported configs at construction and builds `model.py`. |
| `model.py` | Attention, expert weight loaders, MoE block, decoder layer, backbone, LM head, KV-cache spec and weight loading. |
| `plugin.py` | The `vllm.general_plugins` entry point that `pyproject.toml` installs. It registers the model and the tokenizer mode. |
| `tokenizer.py` | The `hunyuan_v1_moe` tokenizer mode: vLLM's HuggingFace tokenizer loaded with `add_bos_token=True`, registered with vLLM's tokenizer registry and, with vLLM's own `HfRenderer`, with its renderer registry. |

## KV cache

- Prefill writes K/V into the paged cache through `write_paged_kv` in
  `model.py`, which maps the slots with `paged_slot_indices` of
  `vllm_neuron.model.kv_cache`, so a padding slot (-1) goes to the null block.
- Decode runs the fused attention kernel (`NF.attention_decode`), which
  returns the new K/V, and the model writes them through `write_paged_kv`. The
  decode path holds one KV head per rank, so the factory needs a TP degree
  that is a multiple of the 8 KV heads.
- Prefill has two attention paths. With segmented prefill
  (`kv_segment_size_buckets` set), each prefill step attends to the earlier
  steps of its prompt through the paged cache (`NF.segmented_attention`).
  Without it, a step attends only to its own tokens (`NF.flash_attention`),
  so the factory refuses a configuration where a prompt can prefill in more
  than one step (`max_num_batched_tokens < max_model_len`).
- The FP8 KV cache path (quantize on write, scales from the checkpoint) is
  in the code but untested.

## Parallelism

Tensor parallelism shards the attention heads, the shared MLP and the
vocabulary. The factory needs an even number of Q heads per rank (the decode
kernel), one KV head per rank (KV heads are replicated above TP 8), and
dimensions that divide by TP. For the checkpoint that leaves TP 8 and TP 16.

- With `--enable-expert-parallel`, expert parallelism spans the TP group
  (`ep_degree` = TP): at TP 16 each rank holds 4 of the 64 experts of each
  layer with the full intermediate size. The factory refuses an explicit
  `ep_degree` other than TP.
- Without it, every rank holds all 64 experts with a TP slice of their
  intermediate dimension (192 columns at TP 16).
- Prefill uses sequence parallelism: each rank holds `T / TP` of the tokens.
  The padded prompt length must be larger than TP and divisible by it.
- Decode all-reduces the attention output and the MoE output.
- Data parallelism and pipeline parallelism are refused.

## Feature Status

"Device test" means that the integration test of this folder runs the path
on Neuron (TP 16 with expert parallelism at LNC 2 on one `trn2.48xlarge`); its
results are pending (see the Validation report in the model folder's
`README.md`). "CPU tests only" means that only the CPU unit tests run it.

| Feature | Status |
|---|---|
| Tensor parallelism | TP 16 at LNC 2: device test. TP 2: CPU tests only (tiny random-weight model). TP 8 passes the factory checks but is untested. |
| Expert parallelism | EP 16 over the TP group: device test. EP 2: CPU tests only. |
| Experts sharded by TP (no expert parallelism) | CPU tests only (TP 2 on the tiny model). |
| Sequence parallelism (prefill) | Device test at TP 16. |
| Context length | The integration test validates the logits of two single-sentence prompts (25 and 28 tokens with the BOS token, 16 generated tokens each) at a 2048-token model length. The accuracy of longer prompts, and model lengths other than 2048 up to the 32768 positions of the config, are untested on Neuron. The CPU RoPE test checks the cos/sin tables to position 32767. |
| Single-step prefill (segmented prefill off) | Device test: each prompt prefills in one step, padded to the 2048-token prefill bucket. |
| Chunked prefill with segmented prefill | CPU tests only (a 900-token prompt in two 512-token steps on the tiny model). |
| Fused decode attention and MoE kernels | Device test. |
| On-device sampling | Device test with greedy sampling (`all_greedy`). Other sampling settings are untested. |
| Batch size | The integration test runs batch 1 and batch 4, with the same prompt in every row of a batch. Other batch sizes, and batches of different prompts, are untested. |
| `hunyuan_v1_moe` tokenizer mode | CPU tests only. The integration test feeds the token ids that the mode gives a completion request. |
| Quantization | Not supported. The factory refuses a quantized or a non-BF16 checkpoint. |
| FP8 KV cache | Untested. |
| Prefix caching | Untested. The integration test and the serve command run with prefix caching off. |
| `inputs_embeds` (prompt embeddings) | Untested (`NF.merge_prompt_embeds` is in the code). |
| Speculative decoding | Not supported. The model raises an error for a speculative config. |
| Cross-layer attention (`use_cla`), MLA (`use_mla`), `use_qk_norm: false`, `use_mixed_mlp_moe: false`, `attention_bias`, `mlp_bias`, more than one shared MLP, per-layer values that differ | Not supported. The config and the factory refuse them. |
| RoPE types other than `default` and `dynamic` (with an alpha) | Not supported. The config refuses them. |
| LoRA, pipeline parallelism, data parallelism, pooling | Not supported. |

## Kernel Paths

Each main path goes through an `NF` API, which uses its NKI kernel when its
eligibility check passes and its torch fallback otherwise. In CPU mode
(`VLLM_NEURON_CPU_MODE=1`) the APIs take the torch fallback, unless the NKI
simulator is on (`NKI_SIMULATOR=1`).

| Phase | Operation | API |
|---|---|---|
| Prefill | QKV projection with RoPE and the post-RoPE QK-norm | `NF.qkv_proj` |
| Prefill | Causal attention over the tokens of the step (segmented prefill off) | `NF.flash_attention` |
| Prefill | Attention over the paged cache (segmented prefill) | `NF.segmented_attention` |
| Prefill | Output projection | `NF.o_proj` |
| Prefill | Router (FP32, softmax over the top 8) | `NF.router` |
| Prefill | Routed experts, blockwise (`shard_on_block`) | `NF.build_blockwise_mapping`, `NF.moe_cte` |
| Decode | QKV, RoPE, QK-norm, attention and output projection | `NF.attention_decode` |
| Decode | Causal mask | `NF.gen_attention_decode_mask` |
| Decode | Post-attention RMSNorm, router and routed experts | `NF.moe_block_tkg` |
| Prefill and decode | Shared MLP | `NF.mlp` |
| Sampling | Greedy or top-k / top-p sampling on the vocabulary shards | `vllm_neuron.nn.sampler.Sampler` |

## Tests

The tests that ship with this model are in the folder above this one; see
the Testing section of its `README.md`. They reach this directory through
`test/_local_src.py`, which loads it by file location under the unique module
name `contrib_hunyuan_v1_moe_src`, so no test needs the repository root on
`sys.path`.
