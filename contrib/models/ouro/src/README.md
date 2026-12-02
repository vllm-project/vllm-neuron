# Ouro

Neuron implementation of the ByteDance Ouro looped language model
(`OuroForCausalLM`, for example `ByteDance/Ouro-1.4B`). The model runs on the
`neuron_native` route in BF16. It follows the structure of the Qwen3 dense
model in `vllm_neuron/model/qwen3`.

## Files

| File | Purpose |
|---|---|
| `hf_config.py` | HuggingFace configuration class for `model_type: "ouro"`. Importing it registers the class with `AutoConfig`, so the checkpoint config parses without `trust_remote_code`. |
| `config.py` | `OuroConfig` dataclass, built from the HF config with `from_configs`. It imports `hoist_rope_parameters` from `vllm_neuron.model.config_utils`. |
| `factory.py` | `OuroForCausalLM` factory that vLLM's `ModelRegistry` maps the architecture to. It validates the config and builds `model.py`. |
| `model.py` | The implementation (attention, MLP, decoder layer, loop, early exit, LM head, KV spec, weight loading). It imports `paged_slot_indices` and `scatter_new_kv` from `vllm_neuron.model.kv_cache`. |
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point: imports `hf_config` and registers the factory with the lazy `"ouro_neuron.factory:OuroForCausalLM"` string. |

## Architecture

- One stack of `num_hidden_layers` decoder layers runs `total_ut_steps` times
  with shared weights (Universal Transformer loop). The final norm applies
  after each step, and the normed output is the input of the next step.
- Each decoder layer has sandwich norms: `input_layernorm` and
  `input_layernorm_2` before and after the attention, and
  `post_attention_layernorm` and `post_attention_layernorm_2` before and after
  the MLP. The RMSNorm casts the normalized value to the input dtype before
  the multiplication by the weight, as the HF `OuroRMSNorm` does.
- An early-exit gate (`Linear(hidden_size, 1)` with bias) after each step
  gives an exit probability. The language-model head uses the hidden state of
  the first step where the cumulative exit probability is at or above
  `early_exit_threshold`. If no step reaches the threshold, the head uses the
  last step. A fixed `early_exit_step` in the config selects that step, as in
  the HF model.
- Attention is MHA with RoPE (default type) and no bias. The MLP is SwiGLU.

## KV cache

Each loop step writes its own KV cache. The KV spec has
`num_hidden_layers * total_ut_steps` layers with the names
`layers.{ut_step * num_hidden_layers + layer_idx}.self_attn`. This is the
cache index of the HF model. Each attention module holds one
`OuroKVCacheSlot` for each loop step.

Every KV write maps the slot mapping through `paged_slot_indices`, so a
padding slot (-1) writes to the null block. The decode path writes the K and
V that `NF.attention_decode` returns: through `scatter_new_kv` when a rank has
more than one KV head (TP 8 gives 2), and through the same
`paged_slot_indices` mapping when it has one.

## Numerics

The residual stream between the decoder layers is FP32. The HF model keeps it
in BF16. The stack has 96 layers (24 layers x 4 steps), and the BF16 rounding
of each residual add accumulates. Each kernel gets its input in BF16 and
returns its output in BF16. The output of each step rounds to BF16 before the
early-exit selection, as in the HF model. The early-exit selection computes in
FP32 and rounds each intermediate value to BF16 in the HF operation order, so
it selects the same step as the HF model.

## Kernels

| Phase | Operation | Function |
|---|---|---|
| Prefill | QKV projection and RoPE | `NF.qkv_proj` |
| Prefill | Attention, segmented prefill off | `NF.flash_attention` |
| Prefill | Attention, segmented prefill on | `NF.segmented_attention` |
| Prefill | Output projection | `NF.o_proj` |
| Decode | QKV, RoPE, attention, output projection | `NF.attention_decode` with `NF.gen_attention_decode_mask` |
| Both | MLP | `NF.mlp` |

The RMSNorms and the early-exit selection are torch operations.

The model takes the segmented path whenever the attention metadata has a KV
segment size. With `kv_segment_size_buckets` set, the runner gives one for
every prefill chunk, so every chunk, the first one included, runs
`NF.segmented_attention`, and each later chunk attends to the KV cache of the
earlier ones. The device configuration of the README and of the integration
test does not set it: `max_num_batched_tokens` equals `max_model_len`, so
every prompt prefills in one step through `NF.flash_attention`.
`NF.flash_attention` attends only to the tokens of the current step. It runs
when segmented prefill is off, which is correct only when every prompt
prefills in one step. So the factory stops at startup when
`max_num_batched_tokens` is smaller than `max_model_len` and segmented prefill
is off, or when a prefill bucket is not a multiple of 128 tokens (the runner
gives no KV segment size for such a bucket).

## Feature status

| Feature | Status | Covered by |
|---|---|---|
| BF16, TP with sequence parallelism in prefill | Implemented | Integration test at TP 8 and LNC 1 on vLLM Neuron 0.32.0.1.3.0 (`test_model_accuracy[1-2048]` and `[4-2048]` passed); CPU tests at TP 2 and 4 |
| Maximum model length 2048 (device configuration) | Implemented | Logits: the integration test with two short prompts (6 and 11 tokens, 16 generated tokens each). Serving: one `vllm serve` request with a 1,708-token prompt and 256 generated tokens (1,964 of the 2,048 positions), without a logit check. Longer prompts and contexts above 2048 tokens are untested |
| Segmented chunked prefill | Implemented | `test_tiny_e2e.py` (512) and `test_components_cpu.py` (64) in CPU mode only |
| Flash prefill (one-step prompts) | Implemented | Integration test and `vllm serve` smokes on vLLM Neuron 0.32.0.1.3.0 (every prompt prefilled in one step, prompts of up to 1,708 tokens); `test_components_cpu.py` and `test_tiny_e2e.py` in CPU mode |
| Padding slots in KV writes | Implemented | `test_components_cpu.py` in CPU mode |
| Threshold early exit | Implemented | Integration test on vLLM Neuron 0.32.0.1.3.0, with the checkpoint's threshold of 1.0; `test_components_cpu.py`, `test_checkpoint_cpu.py` |
| Fixed `early_exit_step` | Implemented | `test_components_cpu.py` only |
| FP8 KV cache, prompt embeddings | Implemented | Not tested |
| Prefix caching, sampled requests | Not validated | None |
| Speculative decoding | Not supported | The model stops with an error |
| RoPE scaling, sliding window, tied embeddings, quantized checkpoints | Not supported | Rejected by the factory (`test_registration_config.py`) |

## Limits

- The factory rejects RoPE scaling, sliding-window attention, an activation
  other than SiLU, tied embeddings, `total_ut_steps` below 1, quantized
  checkpoints and a Neuron quantization mode other than BF16.
- The model stops at construction if the TP degree does not divide the
  attention heads, the KV heads (or the KV heads do not divide the TP degree),
  the MLP intermediate size or the vocabulary.
- The KV memory is `total_ut_steps` times the memory of a model with
  `num_hidden_layers` layers.
