# Falcon (new decoder architecture): architecture and feature status

This card describes the implementation in this folder. Everything in it was
read out of `config.py`, `factory.py` and `model.py`, or out of the tests under
`../test/`. Nothing here is a plan or an expectation.

## Architecture

`FalconForCausalLM` with `new_decoder_architecture=True` is the layout of
`tiiuae/falcon-40b`: 60 decoder layers, hidden size 8,192, 128 query heads and
8 key/value heads of head dimension 64 (grouped-query attention), a non-gated
MLP of size 32,768 with the exact GELU, default RoPE (`rope_theta` 10,000) over
the whole head dimension, a vocabulary of 65,024 and an LM head tied to the
token embeddings. It differs from Llama in these points:

- Attention and MLP run in parallel on the same input. Each layer has two
  LayerNorms with bias, `ln_attn` and `ln_mlp`, and computes
  `x + attn(ln_attn(x)) + mlp(ln_mlp(x))`.
- The fused `query_key_value` weight is grouped: for each of the 8 KV groups,
  it holds the rows of 16 query heads, then one K head, then one V head.
  `falcon_qkv_weight_loader` takes the rows of the query heads and the KV head
  of each rank from this layout.
- The MLP is `dense_4h_to_h(gelu(dense_h_to_4h(x)))`. No linear layer has a
  bias, and the final norm is a LayerNorm with bias.

| File | Contents |
| --- | --- |
| `config.py` | `FalconConfig` dataclass and `from_configs`, which accepts a `PretrainedConfig`, a `config.json` path or a dict, maps the old `n_head`/`n_head_kv` names and unpacks `rope_parameters` with `hoist_rope_parameters` from `vllm_neuron.model.config_utils`. |
| `factory.py` | The `FalconForCausalLM` factory that vLLM resolves. It validates the configs and builds the implementation. |
| `model.py` | LayerNorm, RoPE, the grouped QKV loader, attention (prefill, segmented prefill, decode), MLP, decoder layer, backbone, and the `FalconForCausalLM` with `forward`, `get_kv_spec`, `bind_kv_cache`, `checkpoint_mappings` and `load_weights`. |
| `plugin.py` | The `vllm.general_plugins` entry point that registers the factory with vLLM in every process. |

### Parallelism

Attention shards the query heads across tensor-parallel ranks. When the TP
degree is larger than 8, each KV head is replicated on `TP / 8` consecutive
ranks (at TP 32: 4 query heads and 1 KV head on each rank, each KV head on 4
ranks). The MLP shards its intermediate dimension, and the embedding and the
LM head shard the vocabulary. The TP degree must divide the 128 query heads,
the MLP size and the vocabulary, and be a multiple or a divisor of the 8 KV
heads; the model raises `ValueError` otherwise.

Prefill is sequence-parallel: each rank takes its slice of the prompt, one
all-gather gives both branches the full sequence, the attention and MLP
partial sums are added, and one reduce-scatter returns the sequence-parallel
layout. So the prefill token count, after padding to a bucket, must be larger
than the TP degree and a multiple of it (`forward` raises otherwise). Decode
does one all-reduce of the summed attention and MLP partials in each layer.

### Kernels

| Phase | Operation | `vllm_neuron.functional` API |
| --- | --- | --- |
| Prefill | QKV projection | `NF.qkv_proj` |
| Prefill | Attention, one step per prompt | `NF.flash_attention` |
| Prefill | Attention, segmented prefill (`kv_segment_size` set) | `NF.segmented_attention` |
| Prefill | Output projection | `NF.o_proj` |
| Prefill and decode | MLP (no gate, GELU) | `NF.mlp` with `skip_gate=True` |
| Decode | Attention mask | `NF.gen_attention_decode_mask` |
| Decode | QKV, RoPE, KV cache update, attention and output projection | `NF.attention_decode` |

The LayerNorms and the RoPE tables are torch ops. The embedding and the LM
head use `VocabDimShardedEmbedding` and `ColumnParallelLinear` from
`vllm_neuron.nn`, and on-device sampling uses `vllm_neuron.nn.sampler.Sampler`.

### KV cache writes

Prefill writes K and V into the paged cache with `index_put_`. The block and
position of each token come from `paged_slot_indices`
(`vllm_neuron.model.kv_cache`), which sends a padding slot (-1) to the null
block. Decode writes the cache inside `NF.attention_decode`
(`update_cache=True`). Its kernel skips an out-of-range slot, and its CPU path
sends that write to the last cache slot.

### Checkpoint revision

`load_weights` calls `resolve_checkpoint_dir` first. For a Hub id with a
revision in the vLLM config (`--revision`), it downloads the safetensors files
of that revision and loads them from their snapshot directory. The plugin's
`SafetensorsCheckpoint` alone reads a Hub id at its default branch.

## Feature status

"Covered by" names a test in `../test/` that runs the feature. The CPU unit
tests, the integration test and the serve smoke ran on vLLM Neuron
0.32.0.1.3.0, on one `trn2.48xlarge` at TP 32 and LNC 1 (see the README's
validation report).

| Feature | Status |
| --- | --- |
| Registration through the plugin entry point | Covered by `test/unit/test_registration.py`. Used on device by the serve smoke, after `pip install --no-deps -e`. |
| Config parsing and the factory checks | Covered by `test/unit/test_registration.py` (the pinned `config.json` and 10 rejected settings). |
| Grouped QKV loading at TP 32 and TP 4 | Covered by `test/unit/test_loading.py`, against the HF `_split_heads` of the Falcon-40B geometry. |
| Checkpoint mappings | Covered by `test/unit/test_loading.py`: every parameter of the Falcon-40B model has a mapping, and every HF tensor name except the tied `lm_head.weight` is read. |
| `load_weights` and the shards of every rank | Covered by `test/unit/test_tiny_model.py` on a tiny checkpoint at TP 4 on CPU (every shard against the HF layout), and run by the model runner in `test/unit/test_tiny_e2e.py`. |
| Full prefill, decode and the logits | Covered on CPU by `test/unit/test_tiny_model.py` (TP 4, a 250-token prompt and 16 decode steps, three-way against HF) and by `test/unit/test_tiny_e2e.py` (the vLLM offline pipeline at TP 4, batch 2). On device by `test/integration/test_model.py` (TP 32, LNC 1, two short prompts of 6 and 11 tokens and 16 decoded tokens each at `max_model_len` 2,048, batch 1 and batch 4, full prefill in one step): passed on the per-prompt two-way check. |
| Prompts longer than the two short prompts | Untested for accuracy, up to the 2,048-token model length. Falcon-40B has no sliding window and no ALiBi, so the integration test has no long-prompt case. The long-prompt serve smoke runs one 1,450-token prompt in one prefill step and 512 decoded tokens (1,962 of the 2,048 positions) on device, and checks only the token counts and the finish reason. |
| Padding slots in the prefill KV write | Covered by `test/unit/test_tiny_model.py`: the prefill pads to 256 tokens with slot -1, and the unused last cache block stays zero. |
| Rejection of chunked prefill without segmented prefill | Covered by `test/unit/test_registration.py`. |
| Revision of the weight files | Covered by `test/unit/test_registration.py`, with `snapshot_download` replaced by a stub. On device, the server loaded the pinned revision of `tiiuae/falcon-40b` by its Hub id with `--revision`. |
| Full-vocabulary logprobs (`max_logprobs=-1`, `raw_logits`) and greedy on-device sampling | Covered on CPU by `test/unit/test_tiny_e2e.py`. Used on device by `test/integration/test_model.py` (passed) and by the serve smoke (greedy, `temperature` 0). |
| Segmented prefill (`NF.segmented_attention`) | Implemented, untested. No test sets `max_num_batched_tokens` below `max_model_len`. |
| Prefix caching | Untested. The tested configurations turn it off; the plugin's model runner refuses it without segmented prefill. |
| Speculative decoding | Implemented, untested. `forward` returns `rejection_sampler(...)` when it gets `spec_decode_metadata`. |
| Non-greedy on-device sampling | Untested. |
| Model lengths above 2,048 | Untested. 2,048 is `max_position_embeddings` of the checkpoint. |
| Quantization, FP8 KV cache | Not implemented. The factory rejects a `quantization_config` and a dtype other than bfloat16. |
| LoRA, data parallelism, prompt embeddings | Not implemented. `forward` rejects `inputs_embeds`. |
| Sliding-window attention, ALiBi | Not implemented. `get_kv_spec` reports no sliding window, and the factory rejects `alibi=True`. |
| Trn3 | Not tested. |

## Configurations the factory rejects

`_validate_config` raises `ValueError` for `new_decoder_architecture=False`
(the Falcon-7B multi-query layout), `parallel_attn=False`, `alibi=True`,
`bias=True`, `num_ln_in_parallel_attn` other than 2, an activation other than
`gelu`, a RoPE type other than `default` in `rope_scaling` or
`rope_parameters`, a dtype other than bfloat16 and a `quantization_config`.
`_validate_prefill_config` raises `ValueError` when `max_num_batched_tokens` is
less than `max_model_len` and the plugin keeps segmented prefill off for the
configuration (`vllm_neuron.utils.bucket_utils.segmented_prefill_enabled`):
full prefill would then not attend to the tokens of the earlier prefill steps.
