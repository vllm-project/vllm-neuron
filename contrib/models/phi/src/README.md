# Phi: architecture and feature status

This card describes the implementation in this folder. Everything in it comes
from `config.py`, `factory.py`, `model.py`, `weight_loaders.py` and
`lm_head.py`, or from the tests in `../test/`. The model folder's `README.md`
has the usage, the test commands and the validation report.

## Architecture

`PhiForCausalLM` (microsoft/phi-2) is a dense multi-head decoder with these
differences from Llama:

- One LayerNorm with a weight and a bias (`layer_norm_eps`) in each layer, in
  place of RMSNorm, and a parallel residual:
  `h = x + attn(ln(x)) + mlp(ln(x))`. Each norm computes its statistics in
  FP32.
- Partial RoPE: only the first `rotary_dim = head_dim * partial_rotary_factor`
  channels of each head are rotated (32 of 80).
- A non-gated MLP, `fc2(gelu_tanh(fc1(x)))` (`gelu_new` of HF).
- A bias on q/k/v, dense, fc1, fc2 and the LM head.

| Field | Value |
|-------|-------|
| Layers | 32 |
| Hidden size | 2560 |
| Intermediate size | 10240 (not gated, GELU tanh approximation) |
| Attention | MHA, 32 Q heads, 32 KV heads, head_dim 80 |
| RoPE | Partial: the first 32 of 80 channels of each head (`partial_rotary_factor` 0.4), theta 10000, no scaling |
| Normalization | LayerNorm with weight and bias, eps 1e-5 |
| Residual | Parallel, one LayerNorm per layer |
| Bias | q/k/v, dense, fc1, fc2 and `lm_head` |
| Vocabulary | 51200 (the tokenizer has 50295 tokens), untied `lm_head` |
| Compute dtype | BF16 (the checkpoint stores float16; the loader casts it) |

The config dataclass defaults are this geometry, and `from_configs`
overwrites them from the checkpoint's `config.json`. `hoist_rope_parameters`
from `vllm_neuron.model.config_utils` reads `rope_theta` out of the
transformers 5 `rope_parameters` field; `config.py` reads
`partial_rotary_factor` from there too.

| File | Contents |
| --- | --- |
| `config.py` | `PhiConfig` dataclass and `from_configs`. |
| `factory.py` | The `PhiForCausalLM` factory that vLLM builds. It validates the HF config and the engine config, then builds the implementation. |
| `model.py` | LayerNorm, partial RoPE in the permuted layout, attention (prefill, segmented prefill, decode, and a torch decode path for CPU mode), MLP, decoder layer, backbone, and the `ForCausalLM` with `forward`, `get_kv_spec`, `bind_kv_cache`, `build_weight_mappings` and `load_weights`. |
| `weight_loaders.py` | The QKV weight and bias loaders with the head-channel permutation, and the bias loaders. |
| `lm_head.py` | `BiasShardedColumnParallelLinear`, the LM head. See below. |
| `plugin.py` | The `vllm.general_plugins` entry point that registers the factory with vLLM in every process. |

### Partial RoPE layout

HF Phi pairs rotary channel `j` with channel `j + rotary_dim / 2` inside the
first `rotary_dim` channels of each head. The decode kernel and the prefill
path use the rotate-half pairing `(p, p + S / 2)` over the first `S` channels
of the head, the RoPE span. `S` is 64 for phi-2: the kernel RoPE width is 64
or 128 (`phi_rope_span` in `weight_loaders.py`), and 64 is the smallest width
that holds the 32 rotary channels.

The QKV loaders permute the head channels of the Q and K weights and biases
at load time:

```text
new order = rot[:16] + pass[:16] + rot[16:] + pass[16:]
```

`rot` is the 32 rotary channels and `pass` is the 48 other channels, in
order. Then channel `p < 16` pairs with channel `p + 32`, which holds the HF
rotary channel `p + 16`. The `cos`/`sin` tables give `cos = 1` and `sin = 0`
to the pass-through channels inside the span, and the kernel passes the
channels after the span through. Q and K get the same permutation, so
`Q @ K^T` does not change; V and the dense projection keep the HF order.
Prefill and decode use the same layout, so the KV cache layout is the same in
both phases.

### Execution

Attention shards the heads across the tensor-parallel ranks (TP 8: 4 query
and 4 KV heads on each rank). Prefill is sequence-parallel: each rank takes a
slice of the prompt, so a prefill bucket must be a multiple of the TP size and
larger than it. Each layer sums the attention and the MLP partial outputs of
a rank before one collective (a reduce-scatter in prefill, an all-reduce in
decode). It adds the dense and fc2 biases one time to the reduced sum, and
then adds the residual: `h = x + ((sum + dense_b) + fc2_b)`. As in HF
(`attn_out + mlp_out + residual`), the residual comes last, so in BF16 each
layer rounds one sum at the magnitude of the residual stream.

- **Prefill** runs `NF.qkv_proj` (with the QKV bias), the partial RoPE, a KV
  cache write, then `NF.flash_attention` over the tokens of the step, and
  `NF.o_proj`. The KV write derives the block and the position of each slot
  with `paged_slot_indices` from `vllm_neuron.model.kv_cache`, so a padding
  slot (`-1`) goes to the null block. With segmented prefill on, the step
  calls `NF.segmented_attention`, which reads the earlier tokens of the
  sequence from the paged cache.
- **Decode** runs the fused `NF.attention_decode` kernel (QKV with bias,
  partial RoPE, attention against the paged cache, O projection and the
  in-kernel KV cache update) with an explicit mask from
  `NF.gen_attention_decode_mask` for the KV heads of the cache, and vLLM's
  shared block table and write slots. `NF.attention_decode` builds the
  per-head forms of the kernel from them. When the kernel cannot run (CPU
  mode), `PhiAttention._forward_decode_torch` computes the step in torch: the
  torch fallback inside `NF.attention_decode` takes `cos`/`sin` with
  `head_dim / 2` rows only, and this model gives `S / 2` = 32 rows.
- **MLP** calls `NF.mlp` with `skip_gate=True`, the GELU tanh activation and
  the fc1 bias. The call passes the fc1 bias as the gate bias too: neither
  the kernel nor the torch path applies a gate bias with `skip_gate`, but the
  decode kernel reads the dtype of the gate bias to allocate its bias tile.

### Why `lm_head.py`

`lm_head.py` is adapted from `ColumnParallelLinear._load_from_state_dict` in
`vllm_neuron/nn/cpl.py`. That method decides whether the bias is already
sharded by comparing the weight shape with the bias shape, which never match,
so it slices the `[vocab / TP]` bias that the checkpoint loaders already
sharded a second time: every rank after rank 0 gets an empty slice. The copy
compares the bias with the bias, and keeps the weight logic of the plugin.

## Feature status

"Device" means that the run on Trn2 (one `trn2.48xlarge`, TP 8, LNC 1) with
vLLM Neuron 0.32.0.1.3.0 in the validation report of `../README.md` covers
it: the integration test, or the `vllm serve` smokes. "CPU" means a unit
test in `../test/unit/` runs it without Neuron hardware. "Not run" means the
code path exists, but no test runs it.

| Feature | Status |
| --- | --- |
| BF16 compute from the float16 checkpoint | Device: `test_model_accuracy[1-2048]` and `[4-2048]`, both PASSED on `agg_bc` with `PER_PROMPT_CHECKS` 2/2. CPU: `test_tiny_phi_tp2_logits_match_hf` (a float16 tiny checkpoint). |
| Tensor parallelism | Device: TP 8 at LNC 1. CPU: TP 2 end to end and for the MLP. |
| Context | Device: prompts of 6 and 11 tokens plus 16 decode tokens at a 2,048-token model length (logit validation), and one 1,470-token prompt plus 512 decode tokens (1,982 positions) in the `vllm serve` long-prompt smoke (lengths and finish reason only). Longer prompts are untested. |
| Single-step prefill (`NF.flash_attention`) | Device: both integration cases, and the 1,470-token prompt of the long-prompt smoke (one step, logits not checked). CPU: `test_tiny_phi_tp2_logits_match_hf`. |
| Chunked prefill with segmented prefill (`NF.segmented_attention`) | Not run. |
| Fused decode kernel (`NF.attention_decode`) | Device: both integration cases. CPU: `test_decode_kernel_call_contract` checks the inputs of the call only. |
| Torch decode path (`_forward_decode_torch`) | CPU: `test_tiny_phi_tp2_logits_match_hf` (two sequences decoded together). |
| Decode batch 1 and 4 | Device: `[1-2048]` (batch 1) and `[4-2048]` (batch 4). |
| Padding slots in the KV writes | CPU: `test_kv_cache_write_maps_padding_slot_to_null_block` (prefill and torch decode). On device the decode kernel skips an out-of-range slot. |
| Dense and fc2 biases added before the residual (BF16 add order) | CPU: `test_decoder_layer_adds_biases_before_residual` (prefill and decode). |
| LM head bias on every rank | CPU: `test_lm_head_keeps_presharded_bias`, and the TP 2 end-to-end test. |
| Full-vocabulary logprobs (`max_logprobs=-1`, `raw_logits`) and on-device greedy sampling | Device: the integration test uses both. CPU: the tiny end-to-end test. |
| Registration through the plugin entry point | Device: the `vllm serve` smokes, after `pip install --no-deps -e contrib/models/phi`. CPU: `test_plugin_entry_point_and_lazy_registration`. |
| Prefix caching | Not run. Every test and command disables it. |
| Speculative decoding | Not run. `forward` returns `rejection_sampler(...)` when it gets `spec_decode_metadata`. |
| `qk_layernorm`, tied embeddings, GQA | Not implemented; the factory refuses them. |
| Quantization, FP8 KV cache | Not implemented; the factory refuses both. |
| LoRA, prompt embeddings | Not implemented. `forward` refuses `inputs_embeds`. |
| Trn3 | Not tested. |

## Configurations the factory rejects

`PhiForCausalLM._validate_config` raises `ValueError` for:

- a quantized checkpoint (`quantization_config`);
- a `hidden_act` other than `gelu_new` or `gelu_pytorch_tanh`;
- a RoPE type other than `default` in `rope_scaling` (or in
  `rope_parameters`);
- `qk_layernorm`, tied embeddings, or a KV head count that differs from the
  query head count;
- a rotary dimension that is not a positive even number up to `head_dim`, or
  an odd `head_dim`;
- an FP8 KV cache (`--kv-cache-dtype fp8*`);
- a `max_num_batched_tokens` below `max_model_len` while segmented prefill is
  off (the decision of `vllm_neuron.utils.bucket_utils.segmented_prefill_enabled`).

The attention and the MLP constructors raise `ValueError` for a TP size that
does not divide the head counts or the intermediate size.
