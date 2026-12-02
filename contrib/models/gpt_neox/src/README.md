# GPT-NeoX (EleutherAI/gpt-neox-20b) on vLLM Neuron

This directory holds the `GPTNeoXForCausalLM` implementation for the native
route of vLLM Neuron 0.32.0.1.3.0 (`neuron_native`). The checkpoint of the
tests is `EleutherAI/gpt-neox-20b`. The model is text only.

Deployment, compatibility, tests and the validation report: see
[../README.md](../README.md).

## Files

| File | What it holds |
|---|---|
| `__init__.py` | Exports `GPTNeoXForCausalLM` (the factory) and `GPTNeoXConfig` |
| `plugin.py` | `register()`: registers `GPTNeoXForCausalLM` with vLLM's `ModelRegistry`, replacing vLLM's Transformers-backend entry. Run in every process through the `vllm.general_plugins` entry point in `../pyproject.toml` |
| `config.py` | `GPTNeoXConfig`, parsed from the Hugging Face config (`from_configs`). Reads `rotary_pct` / `rotary_emb_base` of the raw `config.json` and `rope_parameters` of transformers 5 (through `hoist_rope_parameters` of `vllm_neuron.model.config_utils`) |
| `factory.py` | Registry entry; validates the config and the engine settings (KV cache dtype, prefill steps) and builds the model with `from_configs`. Carries the vLLM model protocol stubs (`embed_input_ids`, `compute_logits`) that vLLM's front end inspects |
| `model.py` | The model: weight loaders, `GPTNeoXLayerNorm`, the partial rotary embedding, `GPTNeoXAttention`, `GPTNeoXMLP`, `GPTNeoXDecoderLayer`, `GPTNeoXModel`, `GPTNeoXForCausalLM` (`forward`, `get_kv_spec`, `bind_kv_cache`, `load_weights`) |

The folder copies no plugin code. It uses the plugin's operators
(`vllm_neuron.functional`), layers (`vllm_neuron.nn`) and KV cache helpers
(`vllm_neuron.model.kv_cache`) as vLLM Neuron 0.32.0.1.3.0 ships them.

## Architecture

| Parameter | EleutherAI/gpt-neox-20b |
|---|---|
| `hidden_size` | 6144 |
| `num_hidden_layers` | 44 |
| `num_attention_heads` | 64 (MHA, one KV head for each query head) |
| `head_dim` | 96 (padded to 128 in the kernel layout) |
| `intermediate_size` | 24576 |
| `vocab_size` | 50432 (the tokenizer has 50277; the last 155 ids are padding) |
| `max_position_embeddings` | 2048 |
| Normalization | Pre-LayerNorm with bias, `eps=1e-5`, two per layer (attention and MLP) |
| Residual | Parallel: `x + attn(ln1(x)) + mlp(ln2(x))` |
| Activation | `gelu_fast` (GELU, tanh approximation) |
| Position encoding | Partial RoPE: `rotary_pct` 0.25 (24 of 96 dims), base 10000, rotate-half pairing inside the rotary dims |
| Projection bias | Fused QKV, dense (output), `dense_h_to_4h` and `dense_4h_to_h` |
| `tie_word_embeddings` | False (`embed_in` and `embed_out`) |
| Checkpoint format | 46 safetensors files, float16 (the repository also has a `.bin` copy) |
| Runtime dtype | bfloat16 |

## Implementation notes

The model follows the dense models of the plugin: TP for the heads, the MLP
and the vocabulary, SP for prefill, flash attention for prefill and the fused
decode attention kernel for decode.

- **Fused QKV layout.** The checkpoint stores one `query_key_value` tensor in
  the per-head `[q, k, v]` order. The loader gives each rank the rows of its
  heads and reorders them to the `[Q | K | V]` layout of the kernels.
- **Partial RoPE.** The kernels rotate the full head with the rotate-half
  pairing `(i, i + head_dim / 2)`. The checkpoint pairs `(i, i + 12)` inside
  the first 24 dims. The loader permutes the Q and K rows of each head
  (`rotary_head_permutation`) so that each checkpoint pair lands at
  `(i, i + head_dim / 2)`, and the cos and sin tables hold 1 and 0 on the
  pass-through dims. Q and K get the same permutation, so `q · k` does not
  change; V is not permuted.
- **Head padding.** The RoPE stage of the fused decode kernel accepts a head
  size of 64 or 128. The loader pads each Q, K and V head from 96 to 128 dims
  with zeros, and pads the output projection with zero rows. The zero dims add
  nothing to `q · k`, and the zero output dims meet zero output-projection
  rows. The softmax scale stays `96 ** -0.5`. Prefill, decode and the KV cache
  use the padded layout.
- **Parallel residual.** Both branches read the same SP all-gather in prefill,
  and their partial outputs are summed before one reduction (reduce-scatter in
  prefill, all-reduce in decode). In decode the sum, the all-reduce and the
  residual add run in FP32, with one rounding to BF16 at the end.
- **Row-parallel biases.** Rank 0 holds the full output-projection bias and
  the full `dense_4h_to_h` bias; each other rank holds zeros, so the reduction
  adds each bias one time with the checkpoint values.
- **Prefill KV write.** The prefill path writes the cache through
  `paged_slot_indices`, which sends a padding slot (`-1`) to the null block.
- **Decode attention.** `NF.attention_decode` gets the shared int32 block
  table and the uint32 write slots of vLLM. A rank holds 8 KV heads at TP 8,
  and the plugin builds the per-head block table and write slots of the
  kernel from the shared ones. The kernel writes the new K/V into the cache
  (`update_cache=True`) and makes the causal mask from `pos_ids`.
- **MLP.** `NF.mlp` runs with `skip_gate=True` and
  `ActFnType.GELU_Tanh_Approx`; the up weight fills the gate weight argument.
  The decode (TKG) path of the kernel reads the dtype of the gate bias also
  when it skips the gate projection, so the model gives the up bias in the
  gate bias argument at `T <= 96` (`TKG_BS_SEQLEN_THRESHOLD`). The kernel adds
  no gate bias with `skip_gate`.
- LayerNorm runs in FP32 torch code.
- The checkpoint buffers `attention.bias`, `attention.masked_bias` and
  `attention.rotary_emb.inv_freq` are not read; any other unmapped checkpoint
  key stops the load with an error.

## Legal TP sizes

The TP size must divide the 64 heads, the intermediate size (24576) and the
vocabulary (50432): TP 1, 2, 4, 8, 16, 32 and 64. A prefill bucket must be a
multiple of the TP size and larger than it. The prefill MLP kernel accepts at
most 4,096 intermediate columns on each rank when the projections have a
bias, so at TP 4 and below the prefill MLP runs on the plugin's PyTorch
fallback. Only TP 8 runs on device.

## Feature status

| Feature | Status |
|---|---|
| Tensor parallelism (TP) | Heads, MLP and vocabulary are sharded. TP 8 ran on Trn2 with vLLM Neuron 0.32.0.1.3.0 (the integration test at batch 1 and 4, and the serve smoke); TP 2 is covered by the CPU unit tests on a tiny checkpoint; other TP sizes are untested |
| Sequence parallelism (SP) in prefill | Same SP pattern as the dense models of the plugin. SP is on in every prefill at TP > 1, so it ran in the TP 8 device runs on Trn2 (the integration test and the serve smoke) and in the TP 2 CPU test `test_tiny_e2e.py` |
| Context length | The integration test validates the logits of at most 27 positions (prompts of 6 and 11 tokens, 16 generated tokens) under a 2,048-token `max_model_len`. The long-prompt serve smoke runs 1,977 positions (a 1,465-token prompt and 512 generated tokens) and checks only the token counts and the finish reason. Logit accuracy at longer contexts is untested |
| Expert parallelism (EP) | N/A, dense model |
| Attention DP | Not supported |
| Segmented (chunked) prefill | `NF.segmented_attention` when `kv_segment_size` is set. Untested. Without segmented prefill the factory rejects `max_num_batched_tokens` below `max_model_len` |
| Prefix caching | Untested; every test turns it off |
| On-device sampling | The shared `Sampler`; only greedy sampling (`"all_greedy": true`) is tested, in the integration test and the serve smoke |
| Speculative decoding | The rejection sampler path is present; untested |
| FP8 KV cache | Not supported; the factory rejects it |
| Quantized weights | Not supported |
| `inputs_embeds` | Not supported, the model raises a ValueError |
| LNC | LNC 1 ran on Trn2 (integration test and serve smoke, with `"logical_nc_config": 1` and `NEURON_LOGICAL_NC_CONFIG=1`); LNC 2 is untested |
| Trn3 | Untested |
