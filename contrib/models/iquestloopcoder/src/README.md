# IQuest Loop Coder (`IQuestLoopCoderForCausalLM`) on vLLM Neuron

This directory holds the `IQuestLoopCoderForCausalLM` implementation for the
native route (`neuron_native`, the default route of vLLM Neuron 0.32.0.1.3.0).
The target checkpoint is `IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct` at
revision `61e8589747f6987ec7725e4ffe205f7a84561bd2`
(`model_type: iquestloopcoder`). The model is text only.

## Architecture

| Field | Value |
|-------|-------|
| Layers | 80, run two times (`loop_num` 2) |
| Hidden size | 5120 |
| Intermediate size | 27648 (SwiGLU, SiLU) |
| Attention | GQA, 40 Q heads, 8 KV heads, head_dim 128, no bias |
| Loop-1 window | 64 tokens (`loop_window_size`) |
| Loop-1 gate | Per layer and head: `sigmoid(q_rot . w_h + b_h)` (`model.gate_projections.{i}`) |
| RoPE | Default ("rotate half"), theta 500000, no scaling |
| Normalization | RMSNorm, eps 1e-5, before attention and before the MLP; the final norm once, after loop 1 |
| Vocabulary | 76800 model ids (the tokenizer decodes 75885), untied `lm_head` |
| Max position embeddings | 131072 |
| Compute dtype | BF16 (the checkpoint stores BF16) |

The forward pass:

- Loop 0 runs the 80 layers as causal GQA attention. Each layer writes its
  post-RoPE K/V into the shared KV cache (KV spec layer `layers.{i}.self_attn`).
- Loop 1 runs the same 80 layers again on the loop-0 output. Each layer
  computes a new Q/K/V and mixes two attentions with its gate:
  - global attention: the loop-1 Q attends to the loop-0 K/V of the same
    layer, causally;
  - local attention: the loop-1 Q attends to the loop-1 K/V of the keys in
    `[t - 63, t]`. The loop-1 K/V goes into a second KV cache (KV spec layer
    `layers.{i + 80}.self_attn`);
  - `out = local * (1 - g) + global * g`, then the output projection.
- The final RMSNorm and the LM head run once, after loop 1.

## Semantics against the HF remote code and vLLM's model

The semantics are those of vLLM's model for the architecture
(`vllm/model_executor/models/iquest_loopcoder.py`). The checkpoint's remote
modeling code is different for a call with more than one new token (a
prefill):

1. **Head layout.** It reshapes the mixed loop-1 output
   `[batch, heads, tokens, head_dim]` to `[batch, tokens, heads * head_dim]`
   without a head transpose. This folder and vLLM keep the per-head layout.
2. **Window.** Its loop-1 window keeps only the last 64 prompt tokens, so a
   prompt query at position `j` sees the keys in `[max(S - 64, 0), j]` (`S`
   is the prompt length). This folder and vLLM use a sliding window: the keys
   in `[t - 63, t]`, in prefill and in decode.

With one new token per call, the remote code computes what vLLM's model
computes, and the test reference (`test/loopcoder_reference.py`) matches it
(`test_reference_matches_remote_code_token_by_token`).

The install replaces vLLM's `IQuestLoopCoderForCausalLM` (see the model
README). The differences against vLLM's class are:

| Area | vLLM's class | This folder |
|---|---|---|
| Gate and mix | In the model dtype | Sigmoid and the gated mix in FP32, rounded to BF16 before the output projection |
| TP reductions | The row-parallel all-reduce in the model dtype | The BF16 partials are summed in FP32 and rounded once (see Numerics) |
| Query heads | `40 / TP` per rank | Padded with zero-weight heads to an even count per rank (6 at TP 8); no effect on the output |
| Loop-1 window cache | An attention layer with a 64-token sliding window | A second full-length paged KV cache; the decode mask keeps the window |
| Tensor parallelism | A TP degree that divides 40, with the KV heads split or replicated | A TP degree that is a multiple of 8 (one KV head per rank); TP 8 for this checkpoint |
| `inputs_embeds` | Accepted by `forward` | Refused by the model |
| Quantized checkpoints | Passed to the layers as vLLM's quantization config | Refused by the factory |

This folder also refuses chunked prefill, prefix caching and speculative
decoding (see the feature status below).

## Files

| File | Purpose |
|---|---|
| `__init__.py` | Exports the factory `IQuestLoopCoderForCausalLM` and `IQuestLoopCoderConfig`. |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point. |
| `factory.py` | The class registered with vLLM. Rejects the model, `neuron_config` and engine options that `model.py` does not implement, then builds `model.IQuestLoopCoderForCausalLM`. |
| `config.py` | `IQuestLoopCoderConfig` dataclass. Reads the remote config class, a dictionary or `config.json`; `hoist_rope_parameters` from `vllm_neuron.model.config_utils` unpacks the transformers 5 `rope_parameters`. |
| `model.py` | Padded head layout and its weight loaders, RMSNorm, RoPE, the loop-0 and loop-1 attention, MLP, decoder layer, backbone, LM head, KV spec, weight loading. |

`model.py` is adapted from the Llama3 model of the plugin
(`vllm_neuron/model/llama3/model.py`). It imports the shared building blocks
of the plugin only (`vllm_neuron.functional`, `vllm_neuron.nn`,
`vllm_neuron.model.kv_cache`, `vllm_neuron.model.neuron_config` and the
checkpoint and weight-loader utilities), and no other model package.

## Kernel paths

| Phase | Operation | API |
|---|---|---|
| Prefill | Q/K/V projection (loop 0 and loop 1) | `NF.qkv_proj` |
| Prefill | Loop-0 causal, loop-1 global and loop-1 window attention | `NF.flash_attention` (the window through `bound_min` and `bound_max`) |
| Prefill | Output projection | `NF.o_proj` |
| Prefill | KV cache write (both caches) | `index_put_` through `paged_slot_indices` from `vllm_neuron.model.kv_cache` |
| Decode | Loop-0 attention block with the cache update and the output projection | `NF.attention_decode` |
| Decode | Loop-1 window attention with the cache update, and loop-1 global attention over the loop-0 cache | `NF.attention_decode` (no output projection) |
| Decode | Q projection for the loop-1 gate | `NF.qkv_proj` |
| Decode | Loop-1 output projection | `NF.o_proj` |
| Prefill and decode | MLP | `NF.mlp` |

The decode masks come from `NF.gen_attention_decode_mask`: a causal mask for
loop 0, a window mask (`start_pos = max(p - 63, 0)`) for the loop-1 window,
and, for the loop-1 global attention, the loop-0 cache slots `[0, p]` with the
active loop-1 token masked out.

## Parallelism

Tensor parallelism shards the query heads, the MLP intermediate dimension and
the vocabulary; each rank holds one KV head. The NKI decode kernel needs an
even number of query heads on each rank, so the model pads each KV group with
query heads that have zero Q, gate and O-proj weights.

| TP | KV heads per rank | Q heads per rank (real + pad) | MLP columns per rank | Vocabulary rows per rank |
|---|---|---|---|---|
| 8 | 1 | 6 (5 + 1) | 3456 | 9600 |

TP 8 is the only degree for this checkpoint: the TP degree must be a multiple
of the 8 KV heads (`padded_head_layout` rejects the others), vLLM needs it to
divide the 40 query heads, and the MLP size must divide by it.

- Prefill uses sequence parallelism: each rank holds `T / TP` of the tokens
  between the attention and MLP blocks, so the prefill bucket must divide by
  the TP size.
- Prefill attention runs over the tokens of the step only. The factory
  therefore rejects `max_num_batched_tokens` below `max_model_len` (chunked
  prefill), prefix caching and segmented prefill.
- Decode runs one token per sequence through `NF.attention_decode`, then a TP
  all-reduce.

## Numerics

The weights, the KV caches, the matmuls and the activations between the
operations are BF16. RMSNorm and softmax run in FP32 and round to BF16, as in
the HF remote code. Three places sum or mix in FP32 and round to BF16 once:

- The TP all-reduce and reduce-scatter take the BF16 partial sums, add them in
  FP32 and round the result to BF16 (`_all_reduce_fp32`,
  `_reduce_scatter_fp32`). A BF16 reduction would round once per rank.
- The loop-1 gate: `sigmoid(q_rot . w_h + b_h)` in FP32.
- The gated mix of the global and window attention outputs, in FP32, before
  the BF16 output projection.

## Memory at TP 8

| Item | Per rank |
|---|---|
| Weights (with the pad heads and the gate's Q projection) | 10.05 GiB (logged by every worker at TP 8 and LNC 2) |
| KV cache, both caches (2 x 80 layers, 1 KV head, BF16) | 80 KiB per token |

The loop-1 decode gate needs the rotated Q, and the decode kernel does not
return Q, so each layer also keeps the Q weight on its own (`q_proj_weight`,
about 0.6 GB of the total at TP 8). At LNC 1 a rank has 12 GiB of HBM, which
would leave less than 2 GiB for both KV caches and the runtime, so the serve
example and the integration test use LNC 2 (24 GiB per rank). LNC 1 is
untested. At LNC 2, vLLM sizes the KV cache to 86,816 tokens.

## Feature status

The statuses come from the code in this folder and from what the tests in
`test/` run. "Device integration test" means that
`test/integration/test_model.py` runs the feature on Neuron and compares its
logits with the reference (TP 8 at LNC 2, a 2048-token model length, two short
prompts of 6 and 11 tokens and one long prompt of 2,014 tokens, 16 validated
tokens each, batch 1 and 4). "Serve smoke" means that the `vllm serve` run of
the validation report exercises it without a reference comparison. Both ran on
vLLM Neuron 0.32.0.1.3.0; the results are in the validation report of the
model folder's `README.md`.

| Feature | Status |
|---|---|
| BF16 checkpoint and compute | Device integration test; serve smoke |
| TP 8, LNC 2, single node | Device integration test; serve smoke |
| TP 2 | CPU mode only, with tiny random-weight models (one decoder layer at TP 8 with the 40/8 head layout also runs in CPU mode) |
| Loop-1 window in prefill (prompt longer than 64 tokens) | Device integration test, long prompt (2,014 tokens); serve smoke, 1,450-token prompt; CPU mode with tiny models |
| Loop-1 window in decode (past position 64) | Device integration test, long prompt (16 generated tokens after the 2,014-token prompt); serve smoke, 512 tokens after a 1,450-token prompt; CPU mode with tiny models |
| Single-step (flash-attention) prefill | Device integration test (each prompt prefills in one 2048-token step) |
| Fused decode attention kernel | Device integration test (generated tokens 1 to 15 of each prompt); serve smoke |
| On-device greedy sampling | Device integration test; serve smoke |
| Full-vocabulary logprobs (76800 ids) | Device integration test, with `detokenize=False`; the tokenizer cannot decode the padding ids |
| Context up to 2,030 positions (the 2,014-token prompt plus 16 generated tokens) | Device integration test |
| Context beyond 2048 tokens (up to 131072) | Untested |
| Decode batch sizes 1 and 4 | Device integration test, with the same prompt in every row; other batch sizes, and batches of different prompts, untested |
| Chunked prefill, segmented prefill, prefix caching | Rejected by the factory |
| Speculative decoding, `inputs_embeds` | Rejected by the model |
| Attention data parallelism, expert parallelism, `decode_context_length_buckets` | Rejected by the factory |
| FP8 KV cache (`--kv-cache-dtype`) | Untested |
| Quantized checkpoints, non-BF16 checkpoints, biases, tied embeddings, other RoPE types, `loop_num` other than 2 | Rejected by the factory |
| LoRA, multimodal input, pooling | Not implemented |
| Trn3 | Untested |

## Tests

The tests are in the folder above this one:

- `test/unit/test_iquestloopcoder_cpu.py`: CPU-mode registration contract,
  vLLM model resolution, config parse, the checkpoint keys of
  `load_weights`, the rejected options, the padded head layout and weight
  loaders at TP 8, the loop-1 window bounds and the prefill and decode
  attention calls against the reference, the prefill KV write with padding
  slots, the FP32 TP reductions, and the integration test's constants,
  prompts and `generate_fn`.
- `test/unit/test_reference.py`: the golden reference against the
  checkpoint's remote modeling code (one token at a time), its prefill
  against its cached steps, and its `model_loader` contract.
- `test/unit/test_decoder_layer_tp8.py`: decoder layer 0 at TP 8 with the
  40/8 head layout and the 64-token window, prefill and decode, against the
  reference.
- `test/unit/test_tiny_iquestloopcoder_e2e.py`: the whole vLLM pipeline in
  CPU mode at TP 2 on a random-weight tiny checkpoint with an 8-token window,
  at batch 1 and batch 2, against the reference.
- `test/integration/test_model.py`: serves the model through vLLM on Neuron
  at TP 8 and LNC 2 with a 2048-token model length, and compares the raw
  logits of 16 generated tokens for two short prompts and one long prompt
  with the reference goldens at batch 1 and batch 4.
