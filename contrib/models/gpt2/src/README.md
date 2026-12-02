# GPT-2 (openai-community/gpt2) on vLLM Neuron

This directory holds the `GPT2LMHeadModel` implementation for the native
route of vLLM Neuron 0.32.0.1.3.0 (`neuron_native`). The checkpoint of the
tests is [openai-community/gpt2](https://huggingface.co/openai-community/gpt2)
at revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`. The model is text
only.

Deployment, compatibility, tests and the validation report: see
[../README.md](../README.md).

## Files

| File | What it holds |
|---|---|
| `__init__.py` | Exports `GPT2LMHeadModel` (the factory) and `GPT2Config` |
| `plugin.py` | `register()`: registers `GPT2LMHeadModel` with vLLM's `ModelRegistry` with the lazy `"gpt2_neuron.factory:GPT2LMHeadModel"` string, which replaces vLLM's own `GPT2LMHeadModel`. Run in every process through the `vllm.general_plugins` entry point in `../pyproject.toml` |
| `config.py` | `GPT2Config`, parsed from the Hugging Face config (`from_configs`). Maps the GPT-2 field names (`n_embd`, `n_layer`, `n_head`, `n_inner`, `n_positions`, `activation_function`) to the names of the model code |
| `factory.py` | Registry entry; validates the config and the engine settings (model dtype, TP size, model length, KV cache dtype, prefill steps) and builds the model with `from_configs`. Carries the vLLM model protocol stubs (`embed_input_ids`, `compute_logits`) that vLLM's front end inspects |
| `model.py` | The model: weight loaders, `GPT2LayerNorm`, `GPT2Attention`, `GPT2MLP`, `GPT2Block`, `GPT2Model`, `GPT2LMHeadModel` (`forward`, `get_kv_spec`, `bind_kv_cache`, `load_weights`) |

The folder copies no plugin code. It uses the plugin's operators
(`vllm_neuron.functional`), layers (`vllm_neuron.nn`) and KV cache helpers
(`paged_slot_indices` and `scatter_new_kv` of `vllm_neuron.model.kv_cache`)
as vLLM Neuron 0.32.0.1.3.0 ships them. It imports two names from `nkilib`,
the kernel library under `vllm_neuron.functional`: the activation enum
`ActFnType` that `NF.mlp` takes, and the token count
`TKG_BS_SEQLEN_THRESHOLD` at which the MLP kernel switches from its decode
path to its prefill path.

## Architecture

| Parameter | openai-community/gpt2 |
|---|---|
| `n_embd` (hidden size) | 768 |
| `n_layer` | 12 |
| `n_head` | 12 (MHA, one KV head for each query head) |
| Head size | 64 |
| `n_inner` (MLP size) | unset, so 4 × 768 = 3072 |
| `vocab_size` | 50257 (the tokenizer has the same 50257 ids) |
| `n_positions` | 1024 (learned absolute position table `wpe`) |
| Normalization | Pre-LayerNorm with bias, `eps=1e-5`, two per block, plus `ln_f` |
| Residual | Sequential: `x + attn(ln_1(x))`, then `x + mlp(ln_2(x))` |
| Activation | `gelu_new` (GELU, tanh approximation) |
| Position encoding | Learned absolute (`wpe`), no RoPE |
| Projection bias | Fused `c_attn` (Q, K and V), `attn.c_proj`, `mlp.c_fc` and `mlp.c_proj` |
| Weight layout | Conv1D, `[in, out]` |
| `tie_word_embeddings` | True (the LM head is `wte`; the checkpoint has no `lm_head.weight`) |
| Checkpoint format | One safetensors file, float32 (about 550 MB); the repository also has TensorFlow, Flax, ONNX and PyTorch-pickle copies |
| Runtime dtype | bfloat16 |

## Implementation notes

The model follows the dense models of the plugin: TP for the heads and the
MLP, SP for prefill, flash attention for prefill and the fused decode
attention kernel for decode.

- **Fused QKV layout.** The checkpoint stores `c_attn.weight` as `[768, 2304]`
  with the columns in `Q | K | V` order. The loader gives each rank the
  columns of its heads from each of the three blocks, in the same
  `Q | K | V` order. Conv1D stores `[in, out]`, so no loader transposes.
- **V bias.** The softmax weights of a query add up to 1, so the V bias adds
  `b_v @ W_o` to every attention output row. The QKV projection runs without
  the V bias, the KV cache holds V without it, and the model adds
  `b_v @ W_o` after the output projection. That keeps the values that the
  BF16 cache rounds smaller. Prefill and decode use the same split.
- **Row-parallel biases.** Each rank adds 1 / TP of the `attn.c_proj` bias
  inside the output projection, so the TP reduction adds the full bias one
  time. The `mlp.c_proj` bias is added one time after the reduction.
- **Precision.** The weights are BF16, and every kernel gets BF16 inputs.
  The residual stream between the blocks is FP32: the attention and MLP
  outputs are cast to FP32 before the TP reduction (reduce-scatter in
  prefill, all-reduce in decode) and the residual add. The prefill MLP kernel
  gives its FP32 result directly; the other kernels give BF16. LayerNorm
  computes in FP32 and gives BF16. Two products take BF16 values in FP32
  arithmetic: the LM head (the BF16 final hidden state times the BF16 `wte`),
  which gives FP32 logits, and the V-bias term `b_v @ W_o`.
- **Prefill KV write.** The prefill path writes the cache through
  `paged_slot_indices`, which sends a padding slot (`-1`) to the null block.
- **Decode attention.** `NF.attention_decode` gets the QKV bias without the V
  block (no RoPE: `cos` and `sin` are `None`), the output bias share of the
  rank and vLLM's shared 2D block table. A rank holds 6 KV heads at TP 2, and
  the plugin builds the per-head block table of the kernel from the shared
  one. The mask comes from `NF.gen_attention_decode_mask` for the folded KV
  head layout. The model writes the new K and V with `scatter_new_kv`.
- **MLP.** `NF.mlp` runs with `skip_gate=True` and
  `ActFnType.GELU_Tanh_Approx`; the `c_fc` weight fills the gate weight
  argument. The decode (TKG) path of the kernel reads the dtype of the gate
  bias also when it skips the gate projection, so the model gives the `c_fc`
  bias in the gate bias argument at `T <= 96` (`TKG_BS_SEQLEN_THRESHOLD`);
  the kernel adds no gate bias with `skip_gate`. Above that, the prefill (CTE)
  path gives an FP32 result.
- **LM head.** The vocabulary (50257) does not divide by the TP size, so each
  rank holds the full tied `wte` as the LM head and computes every logit; the
  sampler needs no collective. The LM head pads the vocabulary to 50304
  columns with zero rows, and the forward sets the padding columns to `-inf`,
  so neither sampling nor the returned logits select them.
- **Positions.** The learned position table is replicated. In prefill each
  rank takes the rows of its SP shard with the same runtime rank input as the
  token embedding.
- The checkpoint buffers `h.N.attn.bias` and `h.N.attn.masked_bias` (causal
  masks) are not read.

## Legal TP sizes

The TP size must divide the 12 heads and the MLP size (3072), and give an
even head count per rank: TP 1, 2 and 6. The factory rejects TP 4 and TP 12
(3 and 1 heads per rank) and any TP size that does not divide 12. A prefill
bucket must be a multiple of the TP size and larger than it. Only TP 2 runs
in the integration test.

## Feature status

| Feature | Status |
|---|---|
| Tensor parallelism (TP) | Heads and MLP are sharded; the token embedding is sharded on the vocabulary, the LM head and the position table are replicated. TP 2 ran on Trn2 in the integration test (both cases passed) and in the serve smoke, and it is the setup of the CPU end-to-end tests. TP 1 and TP 6 pass the factory checks but are untested |
| Sequence parallelism (SP) in prefill | Same SP pattern as the dense models of the plugin |
| Context length | The integration test validates the logits of at most 27 positions (prompts of 6 and 11 tokens, 16 generated tokens) under a 1,024-token `max_model_len`. The long-prompt serve smoke ran a 692-token prompt with 256 generated tokens (948 positions) and checks only the token counts and the finish reason. Logit accuracy past 27 positions is untested. The factory rejects a `max_model_len` above the 1,024 positions |
| Batch | Batch 1 and batch 4 in the integration test on Trn2; one request of 3 prompts in the serve smoke (`--max-num-seqs 4`); batch 2 in the CPU end-to-end test |
| Expert parallelism (EP) | N/A, dense model |
| Attention DP | Not supported |
| Segmented (chunked) prefill | `NF.segmented_attention` when `kv_segment_size` is set. Untested. Without segmented prefill the factory rejects `max_num_batched_tokens` below `max_model_len` |
| Prefix caching | Untested; every test turns it off |
| On-device sampling | The shared `Sampler`; only greedy sampling is tested |
| Speculative decoding | The rejection sampler path is present; untested |
| FP8 KV cache | Not supported; the factory rejects it |
| Quantized weights | Not supported |
| `inputs_embeds` | Passed to `NF.merge_prompt_embeds`; untested |
| Pipeline parallelism | Not supported |
| LNC | LNC 1 is the tested setup on Trn2 (integration test and serve smoke); LNC 2 is untested |
| Trn3 | Untested |
