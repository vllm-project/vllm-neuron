# Granite 4 Vision text decoder: implementation card

The BF16 text decoder of `ibm-granite/granite-vision-4.1-4b`
(`Granite4VisionForConditionalGeneration`, revision
`12e928afb004ac65a44effbf50ca3a70375fa0bd`) on the native `torch.compile`
route of vLLM Neuron 0.32.0.1.3.0. The model takes text and gives text. The
SigLIP vision tower, the eight window-QFormer projectors and the injection of
their image features into decoder layers 0 to 21 are not implemented, and
their tensors are not loaded. For text input the HF model runs only the text
decoder, so the two agree on text prompts.

## Architecture

| Part | Parameter | Value |
|---|---|---|
| Text decoder (Granite) | layers | 40 |
| | hidden size | 2560 |
| | attention heads / KV heads / head dim | 40 / 8 / 64 |
| | MLP intermediate size | 8192 (SiLU gated) |
| | vocabulary | 100352, `lm_head` tied to the embedding |
| | normalization | RMSNorm, eps 1e-5 |
| | position | RoPE, `rope_theta` 1e7, no scaling |
| | bias | none (attention and MLP) |
| | multipliers | `embedding_multiplier` 12 on the input embeddings, `attention_multiplier` 1/64 as the softmax scale, `residual_multiplier` 0.22 on each sublayer output before its residual add, `logits_scaling` 10 dividing the logits |
| Checkpoint | text tensors | `model.language_model.*`; no `lm_head` tensor (tied) |
| | files | `model-00001-of-00002.safetensors` and `model-00002-of-00002.safetensors` |
| | config | HF `config.json` with `text_config` (`model_type` `granite`), `vision_config` (SigLIP) and the projector fields; the top-level `dtype` is bfloat16 |

The logits are `lm_head(hidden) / logits_scaling`, as in the HF
`Granite4VisionForConditionalGeneration.forward` of transformers 5.17.

## Files

| File | Content |
|---|---|
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |
| `factory.py` | The registered class: the config checks, the engine checks (prefill steps, KV cache dtype) and the model build |
| `config.py` | `Granite4VisionTextConfig` from `text_config` and the top-level dtype |
| `model.py` | The text decoder, the `lm_head`, the sampler, the KV cache wiring, the weight mappings and the checkpoint directory of the configured revision |
| `fp32_projections.py` | FP32-output output projection and MLP, adapted from `vllm_neuron/functional/attention/o_proj.py` and `vllm_neuron/functional/mlp.py`; see below |

`fp32_projections.py` keeps the FP32 accumulator result of each row-parallel
projection through the TP reduction and rounds it to BF16 one time, after the
sum, as an unsharded BF16 matmul does. The shipped
`vllm_neuron.functional.o_proj` calls the output projection kernel with no
output dtype, so its output is BF16, and the shipped
`vllm_neuron.functional.mlp` sends a decode step to the TKG kernel, which
cannot give an FP32 output from BF16 weights. The two functions here call the
same nkilib kernels (`output_projection_cte`, and the nkilib MLP kernel that
the shipped module wraps as `wrapped_mlp`, in CTE mode at every token count)
with an FP32 output, for the one unquantized, bias-free call of this decoder.
The matmul operands stay BF16. They reuse the kernel gates of the shipped
modules (`_can_use_kernel` of `o_proj.py`, `_cte_i_tiles_fit` of `mlp.py`) and
copy none of the quantized, normed, fused-add or LoRA routes.

`model.py` also has `resolve_checkpoint_dir`. The Neuron model runner gives
`load_weights` the `--model` value. For a Hub id, the shared safetensors loader
downloads the files of the default branch, while vLLM reads the config and the
tokenizer at `--revision`. The function downloads the safetensors and JSON
files at the revision of the engine's model config instead. A local directory
is used as it is.

## Parallelism

- TP shards the Q heads, the KV heads (or copies a KV head to
  `tp / num_kv_heads` ranks when TP is larger than 8), the MLP intermediate
  size, the embedding rows and the `lm_head` columns. The `lm_head` columns
  are padded to a multiple of the TP degree when the vocabulary does not
  divide by it, and the padded columns get -inf. The tested TP 8 gives 5 Q
  heads and 1 KV head per rank, and 100,352 vocabulary columns divide by 8.
- Prefill shards the residual stream on the token dimension (sequence
  parallelism): an all-gather before the QKV and MLP kernels and a
  reduce-scatter after the output and down projections. A prefill bucket must
  be larger than the TP degree and divide by it.
- Decode is TP only, with an all-reduce after the attention block and after
  the MLP.

## Kernels

| Path | Phase | Kernel |
|---|---|---|
| Input RMSNorm, QKV projection and RoPE | prefill, decode | `NF.qkv_proj` (fused norm and RoPE) |
| Attention | prefill | `NF.flash_attention` (causal) over the tokens of the step. `NF.segmented_attention` when the runner gives `kv_segment_size` (segmented prefill) |
| Attention | decode | `NF.flash_attention` with the paged context of the sequence as the prior (`k_prior`, `v_prior`, `prior_used_len`), one call for each sequence |
| KV cache write | prefill, decode | `index_put_` through `paged_slot_indices` (a padding slot goes to the null block) |
| Output projection | prefill, decode | `o_proj_fp32_out` (`output_projection_cte`, FP32 output) |
| MLP | prefill, decode | `mlp_fp32_out` (nkilib MLP, CTE, FP32 output) |

The embedding, the post-attention RMSNorm, the final RMSNorm, the `lm_head`
and the sampling stay in torch and `vllm_neuron.nn`. When the caller sets no
optimization level, the model asks for `-O3` on the decode graph
(`compiler_args_for`); prefill keeps the base level.

## Feature status

| Feature | Status |
|---|---|
| Text generation, BF16, TP 8 at LNC 1 on Trn2 | Passed on vLLM Neuron 0.32.0.1.3.0: `test/integration/test_model.py` (batch 1 and 4, 2048-token model length, prompts of 6 and 11 tokens with 16 generated tokens each), and the `vllm serve` runs of the model README's validation report |
| Contexts above the 27 tokens of the logit test | Untested for accuracy. The `vllm serve` long-prompt run (a 1,452-token prompt and 512 generated tokens, 1,964 positions) checks only the token counts. Model lengths above 2048 tokens are untested |
| Loading, prefill, decode and greedy sampling on CPU | Covered by `test/unit/test_tiny_e2e.py` (tiny checkpoint, TP 2, NKI simulator and torch fallbacks) |
| FP32-output projections | Covered by `test/unit/test_fp32_projections.py` (torch paths, and kernel paths in the NKI simulator) |
| Weight mappings and TP 8 shards | Covered by `test/unit/test_loading.py` |
| Image input | Not implemented |
| Segmented (chunked) prefill | Implemented, untested (the unit tests check only the prefill-step rule of the factory) |
| Prompt embeddings | Implemented, untested |
| Other TP degrees (1, 2, 4), LNC 2 | Accepted, untested on a device (TP 2 runs only in `test/unit/test_tiny_e2e.py`, on a tiny checkpoint) |
| RoPE scaling, bias, another activation or dtype, quantization, FP8 KV cache | Rejected |
