# LFM2: architecture and feature status

This card describes the implementation in this folder. Everything in it was
read out of `config.py`, `factory.py`, `model.py`, `short_conv.py` and
`kernels/`, or out of the tests under `../test/`. Nothing here is a plan or an
expectation.

## Architecture

`Lfm2ForCausalLM` is the layout of `LiquidAI/LFM2-1.2B`: 16 decoder layers,
hidden size 2,048, a vocabulary of 65,536 and an LM head tied to the token
embeddings. `layer_types`, or `full_attn_idxs` as in the pinned config, gives
the mixer of each layer: 10 layers are short-convolution layers, and layers 2, 5,
8, 10, 12 and 14 are attention layers. It differs from Qwen3
(`vllm_neuron/model/qwen3`) in these points:

- **Short-convolution mixer.** One `in_proj` gives three chunks `B`, `C` and
  `x` of width 2,048. The mixer computes `out_proj(C * conv(B * x))`, where
  `conv` is a depthwise causal convolution with `conv_L_cache` (3) taps, no
  bias and no activation.
- **Conv state.** A conv layer keeps `B * x` of every token in a paged
  key-only cache (`LayerSpec(key_only=True)`, shape
  `[num_blocks, 1, block_size, 2048 / TP]`) that shares the block table of the
  attention KV cache. A prefill step or a decode step reads the 2 values before
  its first token from that cache and writes the values of its own tokens.
- **Attention.** 32 query heads and 8 KV heads of size 64, a per-head RMSNorm
  on Q and K (`q_layernorm`, `k_layernorm`) before default RoPE
  (`rope_theta` 1,000,000), no bias, no sliding window. The output projection
  is `out_proj`.
- **MLP.** SwiGLU, `w2(silu(w1 x) * w3 x)`. Its width comes from
  `intermediate_size` (`block_ff_dim`) after the HF adjustment
  (`block_auto_adjust_ff_dim`, `block_ffn_dim_multiplier`,
  `block_multiple_of`): 12,288 gives 8,192.
- **Norms.** RMSNorm before each mixer (`operator_norm`) and each MLP
  (`ffn_norm`), and `embedding_norm` after the last layer.

| File | Contents |
| --- | --- |
| `config.py` | `Lfm2Config` dataclass and `from_configs`, which accepts a `PretrainedConfig`, a `config.json` path or a dict, maps the legacy `block_ff_dim` and `tie_embedding` names, resolves the layer types, computes the MLP width, and unpacks `rope_parameters` with `hoist_rope_parameters` from `vllm_neuron.model.config_utils`. |
| `factory.py` | The `Lfm2ForCausalLM` factory that vLLM resolves. It validates the configs and the engine settings, and builds the implementation. |
| `model.py` | RMSNorm, RoPE, attention (prefill, segmented prefill, decode), the short-convolution layer and its weight loaders, MLP, decoder layer, backbone, and the `Lfm2ForCausalLM` with `forward`, `get_kv_spec`, `bind_kv_cache`, `checkpoint_mappings` and `load_weights`. |
| `short_conv.py` | The short-convolution call: it runs the NKI kernel of `kernels/short_conv_gated.py` when the kernel can run, and its torch reference otherwise. |
| `kernels/short_conv_gated.py` | The `short_conv_gated` NKI kernel (gated depthwise causal convolution, channels on the partition axis, the channels split over the programs at LNC > 1) and `short_conv_gated_torch_ref`, the same math in torch. |
| `plugin.py` | The `vllm.general_plugins` entry point that registers the factory with vLLM in every process. |

### Parallelism

Attention shards the query heads across tensor-parallel ranks. When the TP
degree is larger than 8, each KV head is replicated on `TP / 8` consecutive
ranks. The conv layer shards its channels: each rank takes the same channel
range of `B`, `C` and `x` from `in_proj`, the depthwise convolution needs no
collective, and `out_proj` is row-parallel. The MLP shards its intermediate
dimension, and the embedding and the LM head shard the vocabulary. The TP
degree must divide the 32 query heads, the 2,048 channels, the MLP width and
the vocabulary, and be a multiple or a divisor of the 8 KV heads;
`check_tp_size` raises `ValueError` otherwise. At TP 2 a rank holds 16 query
heads, 4 KV heads, 1,024 conv channels, 4,096 MLP columns and 32,768 LM head
rows.

Prefill is sequence-parallel: the embedding gives each rank its slice of the
prompt, each mixer and MLP all-gathers the sequence, and a reduce-scatter
returns the sequence-parallel layout. Decode does one all-reduce after each
mixer and each MLP. The output projections and the MLP give BF16 partial
sums, and the collectives add them in BF16.

### Kernels

| Phase | Operation | API |
| --- | --- | --- |
| Prefill and decode | QKV projection, Q/K RMSNorm and RoPE | `NF.qkv_proj` |
| Prefill | Attention, one step per prompt | `NF.flash_attention` |
| Prefill | Attention, segmented prefill (`kv_segment_size` set) | `NF.segmented_attention` |
| Prefill | Attention output projection | `NF.o_proj` |
| Decode | Attention mask | `NF.gen_attention_decode_mask` |
| Decode | Attention over the paged cache, from the finished Q, K and V | `NF.attention_decode` (identity `W_qkv`, `W_out=None`, `update_cache=False`) |
| Prefill and decode | Short convolution | `short_conv` (`src/short_conv.py`), NKI kernel `short_conv_gated` |
| Prefill and decode | MLP (SwiGLU) | `NF.mlp` |

The layer RMSNorms, the RoPE tables, the conv `in_proj` and `out_proj`, and
the decode attention output projection are torch ops. The RMSNorm and the
RoPE tables compute in FP32 and return BF16, as their HF counterparts do; the
projections run in BF16. The embedding and the LM head use
`VocabDimShardedEmbedding` and `ColumnParallelLinear` from `vllm_neuron.nn`,
and on-device sampling uses `vllm_neuron.nn.sampler.Sampler`.

`short_conv` runs the NKI kernel when `can_run_kernel` allows it, the dtype is
BF16, FP16 or FP32, and the channels of one program (`2048 / TP / LNC`) are a
multiple of 128 or fewer than 128. Otherwise it runs the torch reference. At
TP 2 and LNC 1 a program has 1,024 channels.

### Cache writes

Prefill writes K and V, and every conv layer writes `B * x`, into the paged
caches with `index_put_`. The block and position of each token come from
`paged_slot_indices` (`vllm_neuron.model.kv_cache`), which sends a padding slot
(-1) to the null block. Decode writes the new K and V the same way with one KV
head per rank, and with `scatter_new_kv` (`vllm_neuron.model.kv_cache`) with
more than one, as at TP 2.

## Feature status

"Covered by" names a test in `../test/` that runs the feature. The CPU unit
tests and the integration test ran on vLLM Neuron 0.32.0.1.3.0, the
integration test on one `trn2.48xlarge` at TP 2 and LNC 1 (see the README's
validation report).

| Feature | Status |
| --- | --- |
| Registration through the plugin entry point | Covered by `test/unit/test_loading.py` (`test_registration_contract`). |
| Config parsing and the factory checks | Covered by `test/unit/test_loading.py` (the pinned `config.json`, the legacy key names, and the refused settings). |
| TP sharding of every layer | Covered by `test/unit/test_loading.py` on the meta device at TP 1, 2, 4, 8 and 16, and refused at TP 3 and 64. |
| KV cache declaration (K/V caches and conv state caches) | Covered by `test/unit/test_loading.py` (`test_kv_spec`) at TP 2. |
| Checkpoint mappings and the `in_proj` and conv loaders | Covered by `test/unit/test_loading.py`: every parameter has a mapping, every HF tensor is read, and the loaders rebuild the shard of each rank at TP 1, 2 and 4. |
| `load_weights` | Covered by `test/unit/test_loading.py` (`test_full_model_load`, TP 2 on CPU, every shard against the safetensors file), and run by the model runner in `test/unit/test_tiny_e2e.py`. |
| Full prefill, decode and the logits | Covered on CPU by `test/unit/test_tiny_e2e.py` (the vLLM offline pipeline at TP 2 with 2 KV heads per rank, through the NKI kernels in the simulator and through the torch fallbacks). On device by `test/integration/test_model.py` (TP 2 and LNC 1, two single-sentence prompts of 7 and 12 tokens and 16 decoded tokens each at `max_model_len` 2,048, batch 1 and batch 4): both cases passed. |
| Short-convolution NKI kernel | Covered on CPU in the NKI simulator by `test/unit/test_tiny_e2e.py`. On device, `test/integration/test_model.py` runs the conv layers at TP 2 and LNC 1, where the selection rule of `short_conv` picks the kernel (1,024 channels per program, NKI kernels not disabled), and both cases passed; the log does not name the path that ran. |
| Segmented prefill and the conv state hand-off between prefill steps | Covered on CPU by `test/unit/test_tiny_e2e.py` (a 514-token prompt in two prefill steps with `kv_segment_size_buckets` [512]). Untested on device. |
| Prompts longer than the two single-sentence prompts | Untested for accuracy on device, up to the 2,048-token model length. LFM2 has no sliding window, no ALiBi and no chunked attention, and the 3-tap convolution is crossed by any prompt of more than 2 tokens, so the integration test has no long-prompt case. The long-prompt serve smoke (one 1,471-token prompt, 512 generated tokens, at TP 2 and LNC 1) checks only that the server returns every token. |
| Rejection of multi-step prefill and prefix caching without segmented prefill | Covered by `test/unit/test_loading.py`. |
| Full-vocabulary logprobs (`max_logprobs=-1`, `raw_logits`) and greedy on-device sampling | Covered on CPU by `test/unit/test_tiny_e2e.py`. Used on device by `test/integration/test_model.py`, which passed. |
| Prefix caching | Untested. The factory refuses it without segmented prefill. |
| Speculative decoding | Implemented, untested. `forward` returns `rejection_sampler(...)` when it gets `spec_decode_metadata`. |
| Prompt embeddings | Implemented (`NF.merge_prompt_embeds`), untested. |
| Non-greedy on-device sampling | Untested. |
| Model lengths above 2,048 | Untested. The config allows 128,000 positions. |
| Quantization, FP8 KV cache | Not implemented. The factory refuses a `quantization_config`, a `neuron_config` quantization other than `bf16`, a dtype other than bfloat16 and a KV cache dtype other than BF16. |
| `conv_bias=True`, RoPE scaling types | Not implemented. The factory refuses them. |
| LoRA, data parallelism | Not implemented. |
| Trn3 | Not tested. |

## Configurations the factory rejects

`_validate_config` raises `ValueError` for a dtype other than bfloat16, a
`quantization_config`, a `neuron_config` quantization other than `bf16`,
`conv_bias=True`, a RoPE type other than `default`, and (through
`Lfm2Config`) a layer type other than `conv` and `full_attention` or a
`layer_types` list whose length is not `num_hidden_layers`.
`_validate_engine_config` raises `ValueError` for a KV cache dtype other than
`auto` and `bfloat16`, and `_validate_prefill_config` raises `ValueError` when
`kv_segment_size_buckets` is unset and `max_num_batched_tokens` is less than
`max_model_len` or prefix caching is on: a prefill step without segmented
prefill attends to its own tokens only. `check_tp_size` in `model.py` raises
`ValueError` for a TP degree that does not shard the model evenly (see
Parallelism).
