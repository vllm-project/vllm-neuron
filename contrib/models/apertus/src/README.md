# Apertus (`ApertusForCausalLM`)

This directory holds the native (`neuron_native`) implementation of Apertus
for vLLM Neuron 0.32.0.1.3.0. The reference checkpoint is
`swiss-ai/Apertus-8B-Instruct-2509` (revision
`b946d40447b2b597999b9c86d44bee0b452c919f`).

Apertus is a dense, text-only decoder. Its attention has the Qwen3 layout
(per-head QK-norm before RoPE, no bias), its RoPE has the Llama 3 frequency
scaling, and its MLP has no gate projection: `down(xIELU(up(x)))`, where
xIELU is an activation with four learned scalars in each layer.

## Files

| File | What it is |
|---|---|
| `config.py` | `ApertusConfig`: reads the HF config (also the transformers 5 `rope_parameters` and `dtype` layout, through `hoist_rope_parameters` of `vllm_neuron.model.config_utils`). |
| `factory.py` | The registered `nn.Module`. It refuses the settings that the code does not implement, then builds the model. |
| `model.py` | The model. `ApertusAttention` is adapted from `Qwen3Attention` in `vllm_neuron/model/qwen3/model.py`, and `ApertusRotaryEmbedding` from `LlamaRotaryEmbedding` in `vllm_neuron/model/llama3/model.py` (both at 0.32.0.1.3.0). They are copies and not imports, because a contrib folder does not import another model's package. |
| `xielu_mlp.py` | The torch entry point of the xIELU MLP of one TP rank: the NKI kernel when it can run, a torch path otherwise. |
| `o_proj_fp32_out.py` | The torch entry point of the decode output projection with an FP32 output: the NKI kernel when it can run, a torch path otherwise. |
| `kernels/xielu_mlp.py` | NKI kernel: up projection, xIELU and down projection on chip, FP32 output. |
| `kernels/fp32_out_projection.py` | NKI kernel: `x.T @ w` with FP32 accumulation and an FP32 output. |
| `plugin.py` | The `vllm.general_plugins` entry point (`pyproject.toml` in the folder above). |

vLLM Neuron 0.32.0.1.3.0 has no xIELU activation (the activation types of
the shared MLP kernel do not include it), so the MLP and its kernel live in
this folder. The folder copies no other plugin code; every other kernel is a
plugin `NF` API (see "Kernel paths").

## Architecture

| Item | Value (Apertus-8B-Instruct-2509) |
|---|---|
| Registry name | `ApertusForCausalLM` |
| Decoder layers | 32 |
| Hidden size | 4096 |
| Attention | GQA, 32 Q heads, 8 KV heads, head dimension 128, no bias, RMSNorm on each Q and K head before RoPE |
| MLP | `down(xIELU(up(x)))`, intermediate size 21504, no gate, no bias |
| xIELU | `alpha_p * x^2 + beta * x` for `x > 0`, `(expm1(min(x, eps)) - x) * alpha_n + beta * x` otherwise, with `alpha_p = softplus(alpha_p_raw)` and `alpha_n = beta + softplus(alpha_n_raw)` from the checkpoint scalars of each layer |
| Normalization | RMSNorm (eps 1e-5), named `attention_layernorm` and `feedforward_layernorm`; the HF order (normalize in FP32, cast, then multiply by the weight) |
| Position embedding | RoPE, theta 12,000,000, Llama 3 scaling (factor 8, low 1, high 4, original 8192 positions) |
| Vocabulary | 131072, untied LM head (the tokenizer decodes all 131072 ids) |
| Dtype | BF16 (451 tensors, about 16.1 GB) |

## Precision of the TP partial sums

Each TP rank holds a slice of the contraction dimension of the attention
output projection and of the MLP down projection, so its output is a
partial sum. The HF BF16 model accumulates each projection in FP32 and
rounds the output to BF16 once. This implementation keeps the partial sums
in FP32 until the reduction is done:

- MLP: `xielu_mlp` returns the FP32 partial sum of the rank. The
  reduce-scatter (prefill) and the all-reduce (decode) run in FP32, and the
  MLP casts to BF16 once.
- Attention decode: `NF.attention_decode` runs without its output projection
  (`W_out=None`), and `o_proj_fp32_out` gives the FP32 partial sum. The
  all-reduce runs in FP32, the decode attention returns FP32, and the decoder
  layer adds the residual and casts to BF16 once.
- Attention prefill: `NF.o_proj` returns the BF16 partial sum of the rank,
  and the reduce-scatter adds the partial sums in FP32.

The FP32 collectives move twice the bytes of BF16 collectives.

## KV cache

- The KV cache is BF16. The factory refuses an FP8 KV cache.
- Prefill writes K/V into the paged cache through `paged_slot_indices` of
  `vllm_neuron.model.kv_cache`, so a padding slot (-1) goes to the null
  block (`ApertusAttention._write_paged_kv_cache`).
- With segmented prefill on (`kv_segment_size_buckets`), each prefill step
  attends to the earlier steps of its prompt through the cache
  (`NF.segmented_attention`). Without it, a prefill step attends only to its
  own tokens (`NF.flash_attention`), so the factory refuses a configuration
  where a prompt can prefill in more than one step
  (`max_num_batched_tokens < max_model_len`).
- Decode passes vLLM's shared 2D block table and the slots (as uint32) to
  `NF.attention_decode`, which builds the mask from the positions
  (`pos_ids`) and writes the new K/V into the cache (`update_cache=True`). A
  padding slot (-1) is out of range as uint32: the NKI kernel skips it, and
  the torch fallback writes it to the last cache slot.

## Feature Status

| Feature | Status |
|---|---|
| Tensor parallelism | The model accepts TP sizes that divide the 32 Q heads, the 21504 MLP columns and the 131072-entry vocabulary, and that divide or are a multiple of the 8 KV heads (TP 1, 2, 4, 8, 16 and 32), and refuses others. The integration test and the serve smoke run TP 8 at LNC 1 on one `trn2.48xlarge` with vLLM Neuron 0.32.0.1.3.0: 4 Q heads, 1 KV head and 2688 MLP columns per rank. On a tiny checkpoint with the same per-rank head split and MLP size at TP 2, the CPU unit tests run the attention at TP 1, 2 and 4, the MLP and the vLLM offline pipeline at TP 2, and the weight load at TP 2 and TP 4. They build a decoder layer of the real config at TP 1, 2, 4, 8 and 16 on the meta device. Only TP 8 runs on Neuron. |
| Sequence parallelism (prefill) | Supported by the code: attention and MLP all-gather before and reduce-scatter after. Runs in the integration test and the serve smoke at TP 8. |
| Context length | The logit test runs two short prompts (7 and 12 tokens, 16 generated tokens each) at a 2048-token model length. The serve smoke sends one 1,444-token prompt with 512 generated tokens (1,956 of the 2,048 positions) and checks only the token counts and the finish reason, not the logits or the text. Accuracy of longer prompts, and model lengths other than 2048 up to the 65536 positions of the config, are untested on Neuron. No Neuron run reaches the 8192-token original context of the Llama 3 RoPE scaling; the CPU unit tests check the RoPE tables against the HF tables at every position below 65536. |
| Single-step prefill (segmented prefill off) | Runs in the integration test and the serve smoke: each prompt prefills in one step, padded to the 2048-token prefill bucket (the server warms up that bucket with no KV segments). |
| Chunked prefill with segmented prefill | Runs in the CPU unit tests only (attention layer, NKI kernels in the simulator and torch fallbacks), not on Neuron. |
| xIELU MLP kernel | Runs in the integration test and the serve smoke (H 4096, 2688 columns per rank at TP 8). The CPU unit tests check it in the NKI simulator against its torch reference at that shape. The kernel accepts at most 4096 columns per rank, so at TP 1, 2 and 4 the MLP takes its torch path; those TP sizes are untested on Neuron. |
| On-device sampling | The integration test and the serve smoke run greedy on-device sampling (`all_greedy`). Other sampling settings are untested. |
| Batch size | The integration test runs batch 1 and batch 4, with the same prompt in every row of batch 4. The serve smoke sends one request with 3 different prompts and does not compare its outputs with a reference. Other batch sizes are untested. |
| Quantization | Not supported. The factory refuses a non-BF16 checkpoint, a `quantization_config` and a `neuron_config` quantization other than `bf16`. |
| FP8 KV cache | Not supported. The factory refuses a KV cache dtype other than BF16 and `fp8_packed_kv`. |
| Bias, tied embeddings, `post_norm`, no QK-norm | Not supported. The factory refuses `attention_bias`, `mlp_bias`, `post_norm`, `qk_norm: false` and `tie_word_embeddings`. |
| Activation | `xielu` only. The factory refuses other `hidden_act` values. |
| RoPE types | `default` and `llama3`. The factory refuses other types. |
| Prefix caching | Untested. The integration test and the serve command run with prefix caching off. |
| Prompt embeddings | Not supported. The model raises a `ValueError` for `inputs_embeds`. |
| Speculative decoding | Untested. The forward keeps the plugin's rejection-sampling step. |
| Data parallelism, decode context parallelism, LoRA, pipeline parallelism | Not supported. The factory refuses the `neuron_config` data-parallel sizes above 1 and decode context parallelism; the implementation has no code for LoRA or pipeline parallelism. |

## Kernel paths

Each path uses its NKI kernel when its eligibility check passes and its
torch fallback otherwise. In CPU mode (`VLLM_NEURON_CPU_MODE=1`) the kernels
are off, unless the NKI simulator is on (`NKI_SIMULATOR=1`).

| Phase | Operation | API |
|---|---|---|
| Prefill | QKV projection with QK-norm and RoPE | `NF.qkv_proj` |
| Prefill | Causal attention, single step | `NF.flash_attention` |
| Prefill | Attention over the paged cache (segmented prefill) | `NF.segmented_attention` |
| Prefill | Output projection (BF16 partial sum) | `NF.o_proj` |
| Decode | QKV, QK-norm, RoPE, mask, cache update, attention | `NF.attention_decode` (`W_out=None`) |
| Decode | Output projection (FP32 partial sum) | `o_proj_fp32_out` (`kernels/fp32_out_projection.py`) |
| Prefill and decode | xIELU MLP (FP32 partial sum) | `xielu_mlp` (`kernels/xielu_mlp.py`) |

## Differences from the HF model

- The MLP kernel accumulates the up projection in FP32 and computes xIELU in
  FP32 (with `exp() - 1` for `expm1()`). It rounds the xIELU output to BF16
  before the down projection, as the HF BF16 module does. HF computes xIELU
  in the checkpoint dtype.
- The decode output projection does not round its output to BF16; the model
  rounds after the residual add. HF rounds the projection output before the
  residual add.
- The TP reductions add the partial sums in FP32 (see "Precision of the TP
  partial sums").
- The torch path of `xielu_mlp` (CPU, or a shape that the kernel refuses)
  rounds the up projection to BF16 and computes xIELU and the down
  projection in FP32.
