# StableLM: architecture and feature status

This card describes the implementation in this folder. Everything in it comes
from `config.py`, `factory.py`, `model.py` and `decode_attention.py`, or from
the tests in `../test/`. The model folder's `README.md` has the usage, the
test commands and the validation report.

## Architecture

`StableLmForCausalLM` (stabilityai/stablelm-3b-4e1t) is a dense multi-head
decoder with two differences from Llama:

- LayerNorm with a weight and a bias (`layer_norm_eps`), in place of RMSNorm.
  Each norm computes its mean and variance in FP32.
- Partial RoPE: only the first `rotary_dim = head_dim * partial_rotary_factor`
  channels of each head are rotated (20 of 80).

| Field | Value |
|-------|-------|
| Layers | 32 |
| Hidden size | 2560 |
| Intermediate size | 6912 (SwiGLU, SiLU) |
| Attention | MHA, 32 Q heads, 32 KV heads, head_dim 80 |
| RoPE | Partial: the first 20 of 80 channels of each head (`partial_rotary_factor` 0.25), theta 10000, no scaling |
| Normalization | LayerNorm with weight and bias, eps 1e-5 |
| Vocabulary | 50304 (the tokenizer has 50277 tokens), untied `lm_head` |
| Compute dtype | BF16 (the checkpoint stores BF16) |

The config dataclass defaults are this geometry, and `from_configs`
overwrites them from the checkpoint's `config.json`. `hoist_rope_parameters`
from `vllm_neuron.model.config_utils` reads `rope_theta` out of the
transformers 5 `rope_parameters` field; `config.py` reads
`partial_rotary_factor` from there too.

| File | Contents |
| --- | --- |
| `config.py` | `StableLmConfig` dataclass and `from_configs`. |
| `factory.py` | The `StableLmForCausalLM` factory that vLLM builds. It validates the HF config and the engine config, then builds the implementation. |
| `model.py` | LayerNorm, partial RoPE in the kernel layout, attention (prefill, segmented prefill, decode), MLP, decoder layer, backbone, and the `ForCausalLM` with `forward`, `get_kv_spec`, `bind_kv_cache`, `checkpoint_mappings` and `load_weights`. |
| `decode_attention.py` | The torch decode attention for partial rotary, used when the NKI decode kernel cannot run (CPU mode). See below. |
| `plugin.py` | The `vllm.general_plugins` entry point that registers the factory with vLLM in every process. |

### Partial RoPE layout

HF StableLM pairs rotary channel `i` with channel `i + rotary_dim / 2`. The
decode kernel pairs channel `c` with channel `c + rotary_half`, where
`rotary_half` is the row count of its `cos`/`sin` input, and it needs a
32-aligned `rotary_half`. The QKV weight loader therefore permutes the Q and K
channels of each head at load time, so that each HF rotary pair lands on a
kernel pair with `rotary_half` 32 (a kernel rotary width of 64). The `cos` and
`sin` tables hold `cos = 1` and `sin = 0` in the kernel channels that do not
carry an HF rotary channel. Q and K get the same permutation, so `Q . K` does
not change; V and O keep the HF layout. Prefill and decode use the same
layout, so the KV cache layout is the same in both phases.

### Execution

Attention shards the heads across the tensor-parallel ranks (TP 1: all 32
query and 32 KV heads on the one rank). Prefill is sequence-parallel: each
rank takes a slice of the prompt, so a prefill bucket must be a multiple of
the TP size and larger than it. The row-parallel outputs (O projection and
MLP down projection) are summed in FP32, and the residual stream stays in
FP32.

- **Prefill** runs `NF.qkv_proj` (on column chunks of at most 4,096; TP 1 uses
  two), the partial RoPE, a KV cache write, then `NF.flash_attention` over
  the tokens of the step, and `NF.o_proj` (on groups of at most 16 heads; TP 1
  uses two). The KV write derives the block and the position of each slot
  with `paged_slot_indices` from `vllm_neuron.model.kv_cache`, so a padding
  slot (`-1`) goes to the null block. With segmented prefill on, the step
  reads the earlier tokens of the sequence from the paged cache and passes
  them to `NF.flash_attention` as a prior.
- **Decode** runs the fused `NF.attention_decode` kernel (QKV, partial RoPE,
  attention against the paged cache and O projection) with an explicit mask
  from `NF.gen_attention_decode_mask` and vLLM's shared block table, then
  writes the new K and V with `scatter_new_kv` from
  `vllm_neuron.model.kv_cache`, which also maps padding slots to the null
  block. When the kernel cannot run, the same inputs go to
  `torch_attention_decode`.
- **MLP** calls `NF.mlp` (SwiGLU). Prefill splits the intermediate part of a
  rank into chunks of at most 4,096 (TP 1: two chunks of 3,456) and sums the
  partial outputs in FP32; decode makes one call.

### Why `decode_attention.py`

`decode_attention.py` is adapted from `_torch_apply_rope` and
`_torch_attention_decode_impl` in
`vllm_neuron/functional/attention/attention_decode.py`, reduced to the one
call that `StableLmAttention.forward_decode` makes. The torch fallback inside
`NF.attention_decode` expands `cos` to `2 * rotary_half` channels and
multiplies it with all `head_dim` channels, so with the 32-row `cos` of this
model (fewer than `head_dim / 2` = 40) it stops with a shape error. The copy
rotates the first `2 * rotary_half` channels and passes the others through, as
the kernel does, and computes the attention scores in FP32, as the kernel
accumulates them.

## Feature status

"Device" means that the validation run on Trn2 with vLLM Neuron 0.32.0.1.3.0
covers it: the integration test at TP 1 and LNC 1, or the `vllm serve` smokes
of the validation report in `../README.md`. "CPU" means a unit test in
`../test/unit/` runs it without Neuron hardware, at LNC 1 (the command in
`../README.md` sets it). "Not run" means the code path exists, but no test
runs it.

| Feature | Status |
| --- | --- |
| BF16 weights and compute | Device: `test_model_accuracy[1-2048]` and `[4-2048]`. CPU: the component and tiny end-to-end tests. |
| Tensor parallelism | Device: TP 1 at LNC 1. CPU: TP 1 and TP 2 end to end and per component. Other TP sizes and LNC 2 are untested. |
| Context | Device: prompts of 6 and 11 tokens plus 16 decode tokens at a 2,048-token model length (logit validation), and one 1,726-token prompt plus 256 decode tokens in the `vllm serve` long-prompt smoke (lengths and finish reason only). Accuracy past the logit-test prompts is untested, and so are model lengths above 2,048 tokens (up to `max_position_embeddings` 4,096). |
| Single-step prefill (`NF.flash_attention`) | Device: both integration cases. CPU: `test_attention_prefill`, `test_logits_match_hf[wide-tp1]` and `[tiny-tp2]`. |
| Chunked prefill with segmented prefill (prior through `NF.flash_attention`) | CPU only: `test_logits_match_hf[tiny-segmented]` (a 700-token prompt in two 512-token steps). |
| Fused decode kernel (`NF.attention_decode`) | Device: both integration cases. On CPU the same call runs `torch_attention_decode` (`test_attention_prefill_to_decode`, the tiny end-to-end tests). At LNC 2, `test_attention_prefill_to_decode` fails on CPU (see Testing in `../README.md`). |
| Decode batch 1 and 4 | Device: `[1-2048]` (batch 1) and `[4-2048]` (batch 4). |
| Padding slots in the KV writes | CPU: `test_padding_slots_write_the_null_block`. |
| Prefill kernel chunks at TP 1 | CPU: `test_prefill_chunk_plan`, and the `wide` component and end-to-end cases (the widths of the real model at TP 1). |
| Full-vocabulary logprobs (`max_logprobs=-1`, `raw_logits`) and on-device greedy sampling | Device: the integration test uses both. CPU: the tiny end-to-end tests. |
| Registration through the plugin entry point | Device: the `vllm serve` smokes, after `pip install --no-deps -e contrib/models/stablelm`. CPU: `test_registration_contract`. |
| Prefix caching | Not run. Every test and command disables it. |
| Speculative decoding | Not run. `forward` returns `rejection_sampler(...)` when it gets `spec_decode_metadata`. |
| `use_qkv_bias`, `qk_layernorm`, `use_parallel_residual`, tied embeddings | Not implemented; the factory refuses them. |
| Quantization, FP8 KV cache | Not implemented; the factory refuses both. |
| LoRA, prompt embeddings, multimodal input | Not implemented. `forward` refuses `inputs_embeds`. |
| Trn3 | Not tested. |

## Configurations the factory rejects

`StableLmForCausalLM._validate_config` raises for:

- a checkpoint dtype other than BF16, or a quantized checkpoint
  (`ValueError`);
- `use_qkv_bias`, `qk_layernorm` or `use_parallel_residual`, tied embeddings,
  or a `hidden_act` other than `silu` (`NotImplementedError`);
- a RoPE type other than `default` in `rope_parameters` or `rope_scaling`
  (`ValueError`);
- a rotary dimension that is not a positive even number up to `head_dim`
  (`ValueError`);
- an FP8 KV cache (`--kv-cache-dtype fp8*`, `ValueError`);
- a `max_num_batched_tokens` below `max_model_len` while segmented prefill is
  off (the decision of `vllm_neuron.utils.bucket_utils.segmented_prefill_enabled`,
  `ValueError`).

The attention and the MLP constructors raise `ValueError` for a TP size that
does not divide the query heads or the intermediate size.
