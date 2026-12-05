# Granite Speech text decoder: implementation card

The BF16 text decoder of `ibm-granite/granite-speech-3.3-8b`
(`GraniteSpeechForConditionalGeneration`, revision
`5670dcfae4a296e6993ac53eb25f638c6aaa54d0`) on the native `torch.compile`
route of vLLM Neuron 0.32.0.1.3.0. The model takes text and gives text. The
Conformer CTC audio encoder, the QFormer projector and the LoRA adapter of the
checkpoint are not implemented, and their tensors are not loaded.

## Architecture

| Part | Parameter | Value |
|---|---|---|
| Text decoder (Granite) | layers | 40 |
| | hidden size | 4096 |
| | attention heads / KV heads / head dim | 32 / 8 / 128 |
| | MLP intermediate size | 12800 (SiLU gated) |
| | vocabulary | 49160 (the 49152 ids of the tokenizer's `vocab_size` and its 8 added tokens), `lm_head` tied to the embedding |
| | normalization | RMSNorm, eps 1e-5 |
| | position | RoPE, `rope_theta` 1e7, no scaling |
| | bias | none (attention and MLP) |
| | multipliers | `embedding_multiplier` 12 on the input embeddings, `attention_multiplier` 1/128 as the softmax scale, `residual_multiplier` 0.22 on each sublayer output before its residual add, `logits_scaling` 16 not applied |
| Checkpoint | text tensors | `language_model.model.*`; no `lm_head` tensor (tied) |
| | files | `model-00001-of-00009.safetensors` to `model-00009-of-00009.safetensors`, and the LoRA adapter (`adapter_config.json`, `adapter_model.safetensors`, rank 64 on `q_proj` and `v_proj`) |
| | config | HF `config.json` with `text_config`, `encoder_config`, `projector_config` and `has_lora_adapter: true`; dtype bfloat16 |

The logits are `lm_head(hidden)`, as in the HF
`GraniteSpeechForConditionalGeneration.forward` of transformers 5.17. Only the
HF `GraniteForCausalLM` divides by `logits_scaling`, and the speech model does
not use it.

The HF model enables the LoRA adapter only when the input has audio features
(`GraniteSpeechForConditionalGeneration.generate`), so a text prompt runs the
base weights. This model loads the base weights only.

## Files

| File | Content |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | The registered class: the config checks, the engine checks (prefill steps, KV cache dtype) and the model build |
| `config.py` | `GraniteSpeechTextConfig` from `text_config` and the top-level dtype |
| `model.py` | The text decoder, the `lm_head`, the sampler, the KV cache wiring, the weight mappings and the checkpoint directory of the configured revision |

`model.py` also has `resolve_checkpoint_dir`. The Neuron model runner gives
`load_weights` the `--model` value. For a Hub id, the shared safetensors loader
downloads the files of the default branch, while vLLM reads the config and the
tokenizer at `--revision`. The function downloads the safetensors and JSON
files at the revision of the engine's model config instead, without the LoRA
adapter files. A local directory is used as it is.

## Parallelism

- TP shards the Q heads, the KV heads, the MLP intermediate size, the
  embedding rows and the `lm_head` rows. The tested TP 8 gives 4 Q heads and 1
  KV head per rank. The vocabulary must divide by the TP size, which rules out
  TP 16 and 32 for this checkpoint.
- Prefill shards the residual stream on the token dimension (sequence
  parallelism): an all-gather before the QKV and MLP kernels and a
  reduce-scatter after the output and down projections. A prefill bucket must
  be larger than the TP degree and divide by it.
- Decode is TP only, with an all-reduce after the attention block and after
  the MLP.

## Kernels

| Path | Phase | Kernel |
|---|---|---|
| Input and post-attention RMSNorm | prefill, decode | torch, in FP32 with a BF16 result (HF `GraniteRMSNorm`) |
| QKV projection and RoPE | prefill | `NF.qkv_proj` (fused RoPE) |
| Attention | prefill | `NF.flash_attention` (causal) over the tokens of the step. `NF.segmented_attention` when the runner gives `kv_segment_size` (segmented prefill) |
| KV cache write | prefill | `index_put_` through `paged_slot_indices` (a padding slot goes to the null block) |
| Output projection | prefill | `NF.o_proj` |
| QKV projection, RoPE, KV cache write, attention and output projection | decode | `NF.attention_decode` (fused decode kernel, the KV write in the kernel) with the mask of `NF.gen_attention_decode_mask` |
| MLP | prefill, decode | `NF.mlp` |

The embedding, the final RMSNorm, the `lm_head` and the sampling stay in torch
and `vllm_neuron.nn`.

## Feature status

| Feature | Status |
|---|---|
| Text generation, BF16, TP 8 at LNC 1 on Trn2 | Covered by `test/integration/test_model.py` on vLLM Neuron 0.32.0.1.3.0 (batch 1 and 4, 2048-token model length, prompts of 6 and 11 tokens with 16 generated tokens each; both cases passed) and the `vllm serve` smoke of `README.md` |
| Contexts above the 27 tokens of the logit test | Untested for accuracy; the 1,448-token serve smoke checks lengths only. Model lengths above 2048 tokens are untested |
| Loading, prefill, decode and greedy sampling on CPU | Covered by `test/unit/test_tiny_e2e.py` on vLLM Neuron 0.32.0.1.3.0 (tiny checkpoint, TP 2, NKI simulator and torch fallbacks) |
| Weight mappings and TP 8 shards | Covered by `test/unit/test_loading.py` on vLLM Neuron 0.32.0.1.3.0 |
| Audio input, LoRA adapter | Not implemented |
| Segmented (chunked) prefill | Implemented, untested (the unit tests check only the prefill-step rule of the factory) |
| Prompt embeddings | Implemented, untested |
| Other TP degrees (1, 2, 4), LNC 2 | Accepted, untested on a device (TP 2 runs only in `test/unit/test_tiny_e2e.py`, on a tiny checkpoint) |
| RoPE scaling, bias, another activation or dtype, quantization, FP8 KV cache, TP 16 or 32 | Rejected |
