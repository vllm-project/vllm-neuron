# Phi-4-multimodal-instruct (text decoder) on vLLM Neuron

This directory holds the native-route (`neuron_native`) implementation of the
text decoder of `microsoft/Phi-4-multimodal-instruct`, registered as
`Phi4MMForCausalLM`. It takes text input only.

## Modality coverage

| Modality | Status |
|----------|--------|
| Text | Implemented (base decoder weights) |
| Image | Not implemented: the image encoder and the vision LoRA adapter are not loaded |
| Audio | Not implemented: the audio encoder and the speech LoRA adapter are not loaded |

The class implements neither vLLM's multimodal interface nor its LoRA
interface, so vLLM serves the checkpoint as a text-only model.

## Architecture

| Field | Value |
|-------|-------|
| Layers | 32 |
| Hidden size | 3072 |
| Intermediate size | 8192 (SwiGLU, fused gate/up in the checkpoint) |
| Attention | GQA, 24 Q heads, 8 KV heads, head_dim 128, no bias, fused QKV in the checkpoint |
| RoPE | Partial (0.75, 96 of 128 dims), LongRoPE with short and long factors, 4096 original positions, 131072 positions |
| Norm | RMSNorm, fp32 variance, eps 1e-5 |
| Vocabulary | 200064, LM head tied to the embedding |
| Sliding window | 262144 in the config, larger than the 131072 positions, so no effect |
| Dtype | BF16 |

## Files

| File | Content |
|------|---------|
| `config.py` | `Phi4MMConfig.from_configs`: the config fields, the LongRoPE factor sets and the attention factor |
| `factory.py` | The registered `nn.Module`: config and engine checks, the LongRoPE factor selection, and the build of `model.py` |
| `model.py` | The decoder: attention, MLP, rotary tables, weight loaders, `forward`, `get_kv_spec`, `bind_kv_cache`, `load_weights` |
| `mlp_fp32_out.py` | The float32-output MLP call, adapted from `vllm_neuron/functional/mlp.py` (see below) |
| `plugin.py` | The `vllm.general_plugins` entry point |

## Weight loading

- The loader reads the `base_layer` weight of each projection
  (`model.layers.N.self_attn.qkv_proj.base_layer.weight` and so on).
- It does not read the LoRA adapter weights (`lora_A`, `lora_B`, for the
  vision and speech modes) or the encoders (`model.embed_tokens_extend.*`).
  The HF model also runs text input with the base weights only: its text mode
  unsets the LoRA adapter.
- The fused `qkv_proj` and `gate_up_proj` weights are split for each TP rank.
  The gate projection is the first half of `gate_up_proj`.
- The loader permutes the Q and K rows of each head into the RoPE layout of
  the kernels (next section). V and `o_proj` are not permuted.
- The LM head weight comes from `model.embed_tokens.weight`; the checkpoint has
  no `lm_head` key.
- The model runner builds the model under `torch.device("meta")`. The loaders
  keep the permutation as a Python list, so no meta tensor reaches a weight,
  and `load_weights` writes the host copy of the RoPE `inv_freq` buffer.

## Partial LongRoPE

The NKI kernels rotate the pairs (j, j + 64) of the full 128-dim head. HF
rotates the pairs (i, i + 48) of the first 96 dims. The weight loader
permutes the Q and K head dims so that the HF pairs go to the kernel pairs, and
the 32 dims that do not rotate go to the kernel slots 48 to 63 and 112 to 127,
which get cos 1 and sin 0. A permutation that Q and K share does not change
Q·K.

The rotary tables use `inv_freq = 1 / (factor_i * theta^(2i / 96))` and the
attention factor `sqrt(1 + ln(131072 / 4096) / ln(4096))` on cos and sin. The
48 `inv_freq` values are held as Python floats, and the forward builds the
table from them with factory ops, so the traced graph reads no buffer and no
tensor constant.

The factor set is chosen once per engine, as vLLM's
`Phi3LongRoPEScaledRotaryEmbedding` chooses it: the long factors when
`max_model_len` is larger than `original_max_position_embeddings` (4096), the
short factors otherwise. HF switches per call, on the length of the sequence,
so the two agree for every sequence when `max_model_len` is at most 4096, and
for sequences longer than 4096 when it is larger.

## Parallelism

Use TP 1, 2, 4 or 8. TP must divide the 24 Q heads, and divide the 8 KV heads
or be a multiple of them; it must also divide the 8192 MLP columns and the
vocabulary.

| TP | Q heads per rank | KV heads per rank |
|----|------------------|-------------------|
| 1  | 24               | 8                 |
| 2  | 12               | 4                 |
| 4  | 6                | 2                 |
| 8  | 3                | 1                 |

TP 3, 6 and 12 divide the Q heads but not the KV heads, and TP 16 and 24 split
the Q heads or the MLP columns unevenly; the model refuses them.

- Prefill uses sequence parallelism: each rank holds 1/TP of the tokens.
  Attention and the MLP all-gather the tokens and reduce-scatter the result.
  The prefill token count (the bucket) must be a multiple of the TP size.
- Decode uses the fused attention kernel and the MLP kernel, then an
  all-reduce.
- The embedding and the LM head are sharded on the vocabulary dimension.

### TP reduction of the MLP

The weights and the activations are BF16. At TP > 1, the MLP kernel writes the
down-projection partial sum of each rank in float32 (the kernel accumulates
the matmul in float32 in any case), the TP reduction adds the float32 partial
sums, and the result is cast to BF16 once, as an unsharded BF16 matmul rounds
once. The attention output projection reduces in BF16. At TP 1 there is no
reduction, and the MLP returns BF16.

`vllm_neuron.functional.mlp` lets the nkilib kernel choose its CTE or TKG path
by the token count, and a decode step takes TKG. TKG cannot write a float32
output from BF16 weights: in the NKI simulator of vLLM Neuron 0.32.0.1.3.0,
`vllm_neuron.functional.mlp.mlp(..., output_dtype="float32")` with 4 tokens
and the TP 8 shapes of a rank stops with
`AssertionError: nc_matmul: if one input is tfloat32/float32, both must be. Got stationary=float32, moving=bfloat16`.
`mlp_fp32_out.py` therefore calls the same nkilib kernel (`wrapped_mlp`) with
`ComputationMode.PREFILL`, which selects CTE at any token count, and pads the
tokens to a multiple of the LNC degree. It copies only the arguments of an
unquantized, bias-free, norm-free call from `vllm_neuron/functional/mlp.py`,
and imports the shipped `wrapped_mlp` and `_cte_i_tiles_fit`.

## Kernels

| Phase | Component | API |
|-------|-----------|-----|
| Prefill | QKV projection | `NF.qkv_proj` |
| Prefill | Attention (single-step prefill) | `NF.flash_attention` |
| Prefill | Attention (segmented prefill) | `NF.segmented_attention` |
| Prefill | Output projection | `NF.o_proj` |
| Decode | Attention mask | `NF.gen_attention_decode_mask` |
| Decode | Attention block (QKV, RoPE, KV write, attention, output projection) | `NF.attention_decode` |
| Prefill and decode | MLP, TP > 1 | nkilib MLP kernel in CTE mode, `mlp_fp32_out.py` |
| Prefill and decode | MLP, TP 1 | `NF.mlp` |

RMSNorm and the prefill RoPE use torch. Prefill does not use the fused RoPE of
`NF.qkv_proj`. The prefill KV write maps padding slots (-1) to the null block
through `paged_slot_indices` of `vllm_neuron.model.kv_cache`.

## Feature status

| Feature | Status |
|---------|--------|
| BF16 text generation, single-step prefill, TP 8, LNC 1 | Validated on Neuron with vLLM Neuron 0.32.0.1.3.0 on one `trn2.48xlarge`: integration test (`test/integration/test_model.py`), both cases PASSED |
| Batch 1 and 4, 4096-token model length, LongRoPE short factors, short prompts (6 and 11 tokens, 16 generated tokens) | Validated on Neuron: `test_model_accuracy[1-4096]` and `test_model_accuracy[4-4096]` PASSED (batch 4 holds the same prompt in every row) |
| `vllm serve` through the plugin entry point, TP 8, LNC 1 | Serve smoke on Neuron: 3 short prompts and one 3,769-token prompt completed; no comparison with a reference |
| TP 2, single-step prefill, short and long LongRoPE factors | CPU unit tests only (`test/unit/test_tiny_e2e.py`, tiny checkpoint) |
| LongRoPE long factors (`max_model_len` above 4096) | CPU unit tests only (`test/unit/test_components.py`, `test/unit/test_tiny_e2e.py`); untested on Neuron |
| Context beyond the short test prompts | Accuracy untested (one 3,769-token serve request completed with 256 tokens, with no logit or text check) |
| Segmented prefill (`kv_segment_size_buckets`) | Code path present, untested |
| Prefix caching | Untested (needs segmented prefill) |
| Image and audio input, LoRA adapters | Not implemented |
| Quantized checkpoints, FP8 KV cache | Refused by the factory |
| `inputs_embeds` | Refused by the model; send token IDs or a text prompt |
| Speculative decoding | Untested |
