# LLaVA-OneVision language model: implementation card

The vLLM Neuron implementation of the language model of the LLaVA-OneVision
architecture (`LlavaOnevisionForConditionalGeneration`) on the native
`torch.compile` route (`neuron_native`). The tested checkpoint is
`llava-hf/llava-onevision-qwen2-7b-ov-hf`. The SigLIP vision tower and the
projector are not implemented: the model takes text input only.

## Architecture

| Parameter | Text decoder (Qwen2) |
|-----------|----------------------|
| Layers | 28 |
| Hidden size | 3584 |
| Attention heads | 28 Q, 4 KV (GQA) |
| Head dimension | 128 |
| MLP | SwiGLU (SiLU), intermediate 18944 |
| Normalization | RMSNorm (eps 1e-6) |
| Position embedding | 1D RoPE, theta 1e6 |
| Bias | Q, K and V; none on O or the MLP |
| Vocabulary | 152128, untied LM head |
| Attention | Full causal attention in every layer (`use_sliding_window` false) |
| Checkpoint dtype | FP16; the model computes in BF16 |

The checkpoint keeps the decoder under `language_model.model.*` and the LM
head as `language_model.lm_head.weight`. The other 426 of its 765 tensors
(`vision_tower.*`, `multi_modal_projector.*`, `image_newline`) are not read.

## Files

| File | Content |
|------|---------|
| `config.py` | `LlavaOnevisionTextConfig`: the text config from the HF config, a `config.json` dict or path, and the config checks |
| `hf_sub_config.py` | Adapted from `_from_hf_sub_config` in `vllm_neuron/model/qwen3_vl/config.py`: builds a config dataclass from an HF sub-config |
| `factory.py` | The registered class: the quantization, model dtype and prefill chunking checks, and `from_configs` |
| `model.py` | Text decoder, LM head, sampler, KV spec and the weight loading |
| `weight_loaders.py` | Shard loaders for the fused QKV bias and the chunked MLP weights |
| `plugin.py` | The `vllm.general_plugins` entry point |

`config.py` imports `hoist_rope_parameters` from
`vllm_neuron.model.config_utils`, and `model.py` imports
`paged_slot_indices`, `build_per_head_slot_mapping` and
`build_per_head_block_table` from `vllm_neuron.model.kv_cache`.

## Parallelism

- Tensor parallelism over the attention heads, the MLP intermediate
  dimension and the vocabulary (embedding and LM head), with sequence
  parallelism on the prefill residual stream: between the layers each rank
  holds `T / tp` of the padded prefill tokens. Prefill all-gathers before
  attention and before the MLP and reduce-scatters after them; decode
  all-reduces after attention and after the MLP. The padded prefill length
  must be larger than the TP degree and divisible by it.
- KV heads replicate when the TP degree is larger than the KV head count.
- A TP degree must divide the 28 Q heads, the MLP size (18944) and the
  vocabulary (152128), and divide or be a multiple of the 4 KV heads. TP 1,
  TP 2 and TP 4 pass these checks; TP 4 is the tested degree. It gives 7 Q
  heads and 1 KV head on each rank.

## Kernels

| Component | Phase | Kernel path |
|-----------|-------|-------------|
| RMSNorm + QKV projection + bias + RoPE | Prefill | `NF.qkv_proj` |
| KV cache write | Prefill | `index_put_` into the paged cache; `paged_slot_indices` sends the padding slots (-1) to the null block |
| Attention | Prefill | `NF.flash_attention` (K and V repeated to the Q heads of the rank), or `NF.segmented_attention` over the cached context with segmented prefill |
| O projection | Prefill | `NF.o_proj`, then a reduce-scatter |
| Attention block (RMSNorm, QKV + bias, RoPE, cache update, attention, O projection) | Decode | `NF.attention_decode`; at one KV head per rank with the 3D cache and the 2D block table |
| MLP (SwiGLU) | Prefill, decode | `NF.mlp` per chunk; decode fuses the residual add and the RMSNorm into the first chunk call |
| LM head | Prefill, decode | Column-parallel over the vocabulary, then the on-device sampler |

The intermediate size of a rank (4736 at TP 4) is larger than one NKI MLP
prefill call takes (8 PSUM banks of 512 columns, 4096). The MLP weights of a
rank therefore hold 2 equal chunks of 2432 columns, each zero-padded from
2368; a zero pad column gives `silu(0) * 0 = 0` and has a zero down
projection row. Each chunk is one `NF.mlp` call that writes its output in
BF16. The two chunk outputs are added in FP32 and rounded to BF16 once, then
reduced over the ranks.

The residual stream, the norm outputs and the projection outputs are BF16.
The RMSNorm normalizes in FP32. The decode graph compiles at `-O3`
(`compiler_args_for`); the prefill graph keeps the default arguments.

## Feature status

| Feature | Status |
|---------|--------|
| Text generation at TP 4 and LNC 1, batch 1 and 4, two short prompts (6 and 11 tokens) plus 16 generated tokens (engine model length 2048) | `test/integration/test_model.py`: `[1-2048]` and `[4-2048]` passed on Trn2 with vLLM Neuron 0.32.0.1.3.0 |
| `vllm serve` with the plugin entry point, `/v1/completions`, TP 4, LNC 1 | Serve smoke on Trn2 with vLLM Neuron 0.32.0.1.3.0: three short prompts (`max_tokens` 32) and one 1,447-token prompt (512 generated tokens); token counts and non-empty outputs only, no reference comparison |
| Contexts longer than the two short test prompts plus 16 generated tokens | Accuracy untested. The long-prompt serve smoke runs a 1,447-token prompt plus 512 generated tokens and checks only the token counts and the finish reason; model lengths above 2048 untested |
| TP 4 on 4 CPU ranks: weight shards, padded prefill, segmented prefill, batch-2 decode against HF | CPU unit tests (`test_tiny_model_cpu.py`) |
| vLLM pipeline in CPU mode at TP 4, full-vocabulary raw logits | CPU unit tests (`test_tiny_e2e.py`) |
| Segmented (chunked) prefill | CPU unit tests only; untested on a device |
| Image and video input | Not implemented; vLLM refuses a request with image data (`test_tiny_e2e.py`) |
| Quantization, FP8 KV cache, prefix caching, prompt embeddings, LoRA, speculative decoding | Untested |
