# Spark2.5

This directory holds the native (`neuron_native`) implementation of Spark2.5.
The reference checkpoint is `XHToken/Spark-X2.5-4B` (revision
`0bcb35678590218655dff3765b9e61c83b35e9c4`).

Spark2.5 is a dense, text-only decoder. Three sliding-window layers and one
full-attention layer repeat, and each layer type has its own RoPE. The
implementation covers the BF16 checkpoint. It keeps all 36 layers and all the
weights of the checkpoint.

## Architecture

| Item | Value |
|---|---|
| Registry name | `Spark2_5ForCausalLM` (`model_type` `spark2_5`) |
| Parameters | 4.11B, BF16 (8.2 GB) |
| Decoder layers | 36. The layer types repeat `[sliding_attention] x 3, full_attention`, so layers 3, 7, ..., 35 are full-attention layers |
| Attention | GQA, 16 Q heads, 4 KV heads, head dimension 256, one fused `q_k_v_proj` weight, no bias |
| Output gate | `g_proj` gives one sigmoid gate for each Q head; the gate scales the head output before `out_proj` |
| Sliding window | 512 tokens on the 27 `sliding_attention` layers (a query at position `p` sees the keys `p - 511` to `p`). The 9 `full_attention` layers see every earlier token |
| Position embedding | RoPE (rotate_half). Full-attention layers: partial rotary 0.25 (the first 64 of the 256 dimensions), `rope_theta` 5,000,000. Sliding layers: full rotary, `rope_theta` 10,000 |
| MLP | `down(gelu(gate(x)) * up(x))` with exact (erf) GELU, intermediate size 10,240, no bias |
| Normalization | RMSNorm (eps 1e-6), computed in FP32 |
| Residual stream | FP32. The embedding output is cast to FP32; each norm output is cast to BF16 before the attention, the MLP and the LM head |
| Context | 1,048,576 (`max_position_embeddings`) |
| Hidden size | 2560 |
| Vocabulary | 131,072, LM head tied to `model.embedding.weight` |

## Implementation notes

- **Config class.** The checkpoint's `configuration_spark.py` (`auto_map`)
  does not load with transformers 5.17.0: `PreTrainedConfig` adds a top-level
  `rope_theta` to the per-layer-type `rope_parameters` dict, and
  `validate_rope` then fails with
  `AttributeError: 'float' object has no attribute 'get'`. `hf_config.py`
  defines `Spark2_5HFConfig` with the same fields, which keeps one RoPE dict
  for each layer type, and `plugin.py` registers it with `AutoConfig`. A
  registered class outside the `transformers` package wins over `auto_map`,
  so vLLM parses `config.json` without remote code, with or without
  `--trust-remote-code`.
- **Head dimension 256.** The plugin's `NF.flash_attention` sends a head
  dimension above 128 to its PyTorch fallback, while the `attention_cte`
  kernel of the installed nkilib accepts up to 512 (`_MAX_HEAD_DIM`).
  `attention_cte.py` is adapted from
  `vllm_neuron/functional/attention/attention_cte.py`: it reads that limit
  and calls the kernel for the prefill attention.
- **Decode attention.** `NF.attention_decode` runs the `attention_block_tkg`
  kernel with the QKV projection, the partial RoPE (the kernel rotates the
  first `2 * rotary_half` channels) and the paged attention. At head
  dimension 256 the kernel neither applies the output projection nor writes
  the cache, so the model writes the new K/V with `scatter_new_kv`, applies
  the gate and calls `NF.o_proj`. The output projection kernel accepts a head
  dimension of 128 or less, so the model passes each 256-wide head as two
  adjacent 128-wide parts (the flat channel index does not change). Off a
  NeuronCore (CPU mode), `Spark2_5Attention._decode_attention_torch` computes
  the same outputs; the PyTorch fallback of `NF.attention_decode` takes RoPE
  tables for the full head width only.
- **Head gate.** `NF.qkv_proj` computes the gate projection in prefill and
  decode. The loader zero-pads the 8 gate columns of a rank (at TP 2) to one
  128-column tile, and the model reads the first columns. The sigmoid runs in
  FP32, as in the checkpoint's modeling code.
- **MLP.** `NF.mlp` with `ActFnType.GELU`. The prefill (CTE) kernel accepts
  an intermediate size of 4,096 or less (8 PSUM banks of 512), so the prefill
  splits the 5,120 columns of a rank (at TP 2) into 2 chunks of 2,560 and adds
  the chunk outputs.
- **Reductions.** The tensor-parallel partial sums of the output projection
  and of the MLP down projection are reduced in FP32 and added to the FP32
  residual stream.

## Feature Status

| Feature | Status |
|---|---|
| Tensor parallelism | TP 2 at LNC 1 on one `trn2.48xlarge` ran on vLLM Neuron 0.32.0.1.3.0: `test/integration/test_model.py` passed at batch 1 and batch 4, and the serve smoke under Usage in `README.md` passed. The code shards the Q heads, the gate, the MLP and the vocabulary, and replicates the KV heads when TP is larger than 4; the factory rejects a degree that does not divide the Q heads, the MLP, the vocabulary or the KV heads. `test/unit/test_loading.py` builds the model at TP 2 on the meta device, and `test/unit/test_tiny_e2e.py` runs a tiny model at TP 1 and TP 2 in CPU mode. Other degrees are untested. |
| LNC | LNC 1, the 0.32.0.1.3.0 default. LNC 2 is untested. |
| Sequence parallelism (prefill) | Supported by the code (all-gather before the attention and the MLP, reduce-scatter after them). The integration test and the tiny CPU test run it. |
| Sliding window | Prefill passes the window to the `attention_cte` kernel (or `NF.segmented_attention`); decode passes `swa_start_pos_ids` to `NF.attention_decode`, in the frame of the block table that the model runner trims to the window (`swa_kv_pos_offset`). The integration test has one prompt of 1,198 tokens that crosses the window; on 0.32.0.1.3.0 its logits passed the per-prompt FP32 checks at batch 1 and batch 4 and the two-way check against `TOL_MAP` (see the validation report in `README.md`). `test/unit/test_components.py` checks the prefill and the trimmed-table decode of a sliding layer against the reference, and `test/unit/test_tiny_e2e.py` runs prefill and decode past a 32-token window in CPU mode. |
| Context length | The integration test runs a 2,048-token model length and validates prompts of up to 1,198 tokens. The long-prompt serve smoke generates to position 1,752 without a reference check. Accuracy at longer prompts, up to 2,048 tokens, and model lengths above 2,048, up to 1,048,576, is untested. |
| On-device sampling | Supported by the code (`vllm_neuron.nn.sampler.Sampler`). The integration test runs greedy on-device sampling (`all_greedy`); other sampling settings are untested. |
| Quantization | Not supported. The factory accepts `quantization` `None` or `"bf16"` and rejects a checkpoint with a `quantization_config`. |
| FP8 KV cache | Untested. |
| Prefix caching | Untested. The tests run with prefix caching off. |
| Chunked and segmented prefill | The prefill attention uses `NF.segmented_attention` when segmented prefill is on; at head dimension 256 that API takes its PyTorch fallback. Untested. With segmented prefill off, the factory rejects `max_num_batched_tokens < max_model_len`, because a later prefill step would not read the earlier tokens. `test/unit/test_tiny_e2e.py` checks the rejection. |
| Padding slots in the KV write | The prefill KV write maps slots through `paged_slot_indices`, and the decode write uses `scatter_new_kv`, which does the same; both send `PAD_SLOT_ID` (-1) to the null block (`test/unit/test_components.py`). |
| Tied embeddings | Required. The checkpoint has no `lm_head.weight`; the factory rejects `tie_word_embeddings=False`. |
| Attention or MLP bias, other gate modes | Not supported. The factory rejects `attention_bias=True`, `mlp_bias=True`, `headwise_attn_output_gate=False` and a `gate_attn_act_mode` other than `sigmoid`. |
| LoRA, speculative decoding | Untested. |

## Kernel Paths

Each path goes through an `NF` API (or `attention_cte.py`), which uses its NKI
kernel when its eligibility check passes and its PyTorch fallback otherwise.
In CPU mode (`VLLM_NEURON_CPU_MODE=1`) `can_run_kernel` is false, so every
path takes the PyTorch fallback.

| Phase | Operation | API |
|---|---|---|
| Prefill | Fused QKV projection; head gate projection | `NF.qkv_proj` |
| Prefill | Partial RoPE | PyTorch (`apply_partial_rotary`, FP32) |
| Prefill | Causal attention, GQA, window on the sliding layers | `prefill_flash_attention` (`attention_cte.py`, the `attention_cte` kernel) |
| Prefill | Segmented prefill attention | `NF.segmented_attention` |
| Prefill and decode | Output projection (two 128-wide parts per head) | `NF.o_proj` |
| Prefill and decode | MLP, exact GELU (2 intermediate chunks in prefill at TP 2) | `NF.mlp` |
| Decode | QKV projection, partial RoPE and paged attention | `NF.attention_decode` (`attention_block_tkg`, no output projection, no cache update) |
| Decode | KV write | `scatter_new_kv` |
| Decode | Head gate projection | `NF.qkv_proj` |

## Files

| File | Content |
|---|---|
| `__init__.py` | Exports the factory and the config. |
| `attention_cte.py` | The prefill attention for head dimension 256, adapted from `vllm_neuron/functional/attention/attention_cte.py`. |
| `config.py` | `Spark2_5Config.from_configs(hf_config, neuron_config)`. |
| `factory.py` | The registered `nn.Module`. Validates the configs and builds `model.py`. |
| `hf_config.py` | `Spark2_5HFConfig`, the HuggingFace config class, and `register_hf_config()`. |
| `model.py` | The model: `forward`, `get_kv_spec`, `bind_kv_cache` and `load_weights`. |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point. |
