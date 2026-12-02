# HunYuan Dense V1 (`HunYuanDenseV1ForCausalLM`)

This directory holds the native (`neuron_native`) implementation of HunYuan
Dense V1 for vLLM Neuron 0.32.0.1.3.0. The reference checkpoint is
`tencent/Hunyuan-7B-Instruct` (revision
`6fd6ecb05e76589bc43b79f49e3619445c6b4593`). The model is text only.

The implementation is adapted from the BF16 Qwen3 model in
`vllm_neuron/model/qwen3/model.py` and covers the BF16 checkpoint.

## Architecture

| Item | Value (Hunyuan-7B-Instruct) |
|---|---|
| Registry name | `HunYuanDenseV1ForCausalLM` |
| Decoder layers | 32 |
| Hidden size | 4096 |
| Attention | GQA, 32 Q heads, 8 KV heads, head dimension 128, no bias |
| QK-norm | Per-head RMSNorm on Q and K, applied **after** RoPE |
| MLP | SiLU gated (`down(silu(gate(x)) * up(x))`), intermediate size 14336, no bias |
| Normalization | RMSNorm (eps 1e-5), computed in FP32, pre-norm decoder layer |
| Position embedding | Dynamic NTK-alpha RoPE: theta 10000, alpha 1000, so the base is `10000 * 1000 ** (128 / 126)`; 32768 positions |
| Vocabulary | 128167, LM head tied to the embedding (the checkpoint has no `lm_head.weight`) |
| Dtype | BF16 |

## Differences from the Qwen3 model

- The per-head QK-norm (`query_layernorm` / `key_layernorm` in the
  checkpoint) runs after RoPE. Prefill uses the post-RoPE norm slot of
  `NF.qkv_proj`, and decode uses `rmsnorm_QK_post_rope_enabled=True` in
  `NF.attention_decode`, with the same learned weights.
- The RoPE base is scaled by the NTK alpha. HuggingFace changes the
  frequencies again only for a sequence longer than `max_position_embeddings`,
  so the base is static at every supported length.
- `lm_head` is tied to the embedding. The vocabulary of 128167 does not divide
  by the TP degree, so the embedding and the LM head pad it to a multiple of
  TP (128168 at TP 8, 16021 entries per rank). The pad rows of both get zero
  weights, and the forward pass sets the pad logits to `-inf`. The sampler
  cannot select a pad column, and the returned logits omit them.
- The TP partial sums of the MLP are reduced in FP32 and rounded to BF16
  once.
- The checkpoint stores separate `q_proj`, `k_proj` and `v_proj` weights. The
  weight loaders fuse them into one `qkv_proj_weight` per rank and transpose
  each projection to `[in_features, out_features]`.
- `config.py` reads a transformers 5 config (`rope_parameters`) through
  `hoist_rope_parameters` of `vllm_neuron.model.config_utils`.

## Files

| File | Purpose |
|---|---|
| `__init__.py` | Exports the factory and the config. |
| `config.py` | `HunYuanDenseV1Config.from_configs`, which reads both the pre-v5 `rope_scaling` and the transformers 5 `rope_parameters` layout. |
| `factory.py` | The class that vLLM registers. It refuses unsupported configs at construction and builds `model.py`. |
| `model.py` | Attention, MLP, decoder layer, backbone, LM head, KV-cache spec and weight loading. |
| `plugin.py` | The `vllm.general_plugins` entry point that `pyproject.toml` installs. It registers the model and the tokenizer mode. |
| `tokenizer.py` | The `hunyuan_v1_dense` tokenizer mode: vLLM's HuggingFace tokenizer loaded with `add_bos_token=True`, registered with vLLM's tokenizer registry and, with vLLM's own `HfRenderer`, with its renderer registry. |

## KV cache

- Prefill writes K/V into the paged cache through `write_paged_kv` in
  `model.py`, which maps the slots with `paged_slot_indices` of
  `vllm_neuron.model.kv_cache`, so a padding slot (-1) goes to the null block.
- Decode runs the fused attention kernel (`NF.attention_decode`), which
  returns the new K/V. At 1 KV head per rank (TP 8 and above) the model
  writes them through `write_paged_kv`; at more than 1 KV head per rank (TP 4
  and below) it passes a per-head block table (`build_per_head_block_table`)
  to the kernel and writes them with `scatter_new_kv`, both from
  `vllm_neuron.model.kv_cache`.
- Prefill has two attention paths. With segmented prefill
  (`kv_segment_size_buckets` set), each prefill step attends to the earlier
  steps of its prompt through the paged cache (`NF.segmented_attention`).
  Without it, a step attends only to its own tokens (`NF.flash_attention`),
  so the factory refuses a configuration where a prompt can prefill in more
  than one step (`max_num_batched_tokens < max_model_len`).
- The FP8 KV cache path (quantize on write, scales from the checkpoint) is
  in the code but untested.

## Parallelism

Tensor parallelism shards the heads, the MLP intermediate dimension and the
vocabulary. The attention constructor needs `num_attention_heads % TP == 0`,
and either `num_key_value_heads % TP == 0` or `TP % num_key_value_heads == 0`
(KV heads are replicated when TP is larger than 8). The MLP needs
`intermediate_size % TP == 0`. So TP 1, 2, 4, 8, 16 and 32 pass construction.

- Prefill uses sequence parallelism: each rank holds `T / TP` of the tokens.
  The padded prompt length must be larger than TP and divisible by it.
- Decode all-reduces the attention and MLP outputs.
- The embedding and the LM head are sharded on the vocabulary dimension.

## Feature Status

"Device test" means that the integration test of this folder runs the path
on Neuron (TP 8 at LNC 1 on one `trn2.48xlarge`); it passed on vLLM Neuron
0.32.0.1.3.0 (see the Validation report in the model folder's `README.md`).
"Serve smoke" means that the `vllm serve` requests of that report run it, and
they check only that the server answers, not the accuracy. "CPU tests only"
means that only the CPU unit tests run it.

| Feature | Status |
|---|---|
| Tensor parallelism | TP 8 at LNC 1: device test. TP 1 and TP 2: CPU tests only (the tiny random-weight model at TP 1 and TP 2, and the full-checkpoint load at TP 1, which also runs at TP 8 on CPU). Other TP sizes are untested. |
| Sequence parallelism (prefill) | Device test at TP 8. |
| Context length | The integration test validates the logits of two short prompts (7 and 12 tokens with the BOS token, 16 generated tokens each) at a 2048-token model length. Serve smoke: one 1,728-token prompt with 256 generated tokens (1,984 positions), with no accuracy check. The accuracy of longer prompts, and model lengths other than 2048 up to the 32768 positions of the config, are untested on Neuron. The CPU RoPE test checks the cos/sin tables to position 32767. |
| Single-step prefill (segmented prefill off) | Device test: each prompt prefills in one step, padded to the 2048-token prefill bucket. Serve smoke: the 1,728-token prompt prefills in one step as well. |
| Chunked prefill with segmented prefill | CPU tests only (a 900-token prompt in two 512-token steps on the tiny model). |
| Fused decode attention kernel | Device test (1 KV head per rank). The per-head block table path (more than 1 KV head per rank) runs in the CPU tests only. |
| On-device sampling | Device test with greedy sampling (`all_greedy`). Other sampling settings are untested. |
| Batch size | The integration test runs batch 1 and batch 4, with the same prompt in every row of a batch. Other batch sizes, and batches of different prompts, are untested. |
| `hunyuan_v1_dense` tokenizer mode | CPU tests, and the serve smoke (`--tokenizer-mode hunyuan_v1_dense`; the server counts the BOS token in every prompt). The integration test feeds the token ids that the mode gives a completion request. |
| Quantization | Not supported. The factory refuses a non-BF16 checkpoint. |
| FP8 KV cache | Untested. |
| Prefix caching | Untested. The integration test and the serve command run with prefix caching off. |
| Speculative decoding | Untested (the `rejection_sampler` call is in the code). |
| Cross-layer attention (`use_cla: true`), `use_qk_norm: false`, `attention_bias`, `mlp_bias` | Not supported. The factory refuses them. |
| RoPE types other than `default` and `dynamic` | Not supported. The factory refuses them. |
| `inputs_embeds` | Not supported. The model refuses it: pass token IDs. |
| LoRA, pipeline parallelism, pooling | Not supported. The implementation has no code for them. |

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
| Decode | QKV, RoPE, QK-norm, attention and output projection | `NF.attention_decode` |
| Decode | Causal mask | `NF.gen_attention_decode_mask` |
| Prefill and decode | MLP | `NF.mlp` |
| Sampling | Greedy or top-k / top-p sampling on the vocabulary shards | `vllm_neuron.nn.sampler.Sampler` |

## Tests

The tests that ship with this model are in the folder above this one; see
the Testing section of its `README.md`. They reach this directory through
`test/_local_src.py`, which loads it by file location under the unique module
name `contrib_hunyuan_v1_dense_src`, so no test needs the repository root on
`sys.path`.
