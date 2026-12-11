# OPT (facebook/opt-125m) on vLLM Neuron

This directory holds the `OPTForCausalLM` implementation for the native route
of vLLM Neuron 0.32.0.1.3.0 (`neuron_native`). The checkpoint of the tests is
[facebook/opt-125m](https://huggingface.co/facebook/opt-125m) at revision
`27dcfa74d334bc871f3234de431e71c6eeba5dd6`. The model is text only.

Deployment, compatibility, tests and the validation report: see
[../README.md](../README.md).

## Files

| File | What it holds |
|---|---|
| `__init__.py` | Exports `OPTForCausalLM` (the factory) and `OPTConfig` |
| `plugin.py` | `register()`: registers `OPTForCausalLM` with vLLM's `ModelRegistry` with the lazy `"opt_neuron.factory:OPTForCausalLM"` string, which replaces vLLM's own `OPTForCausalLM`. Run in every process through the `vllm.general_plugins` entry point in `../pyproject.toml` |
| `config.py` | `OPTConfig`, parsed from the Hugging Face `config.json` (`from_configs`) |
| `factory.py` | Registry entry; validates the config and the engine settings (model dtype, model length, KV cache dtype, prefill steps) and builds the model with `from_configs`. Carries the vLLM model protocol stubs (`embed_input_ids`, `compute_logits`) that vLLM's front end inspects |
| `model.py` | The model: weight loaders, `OPTLayerNorm`, `OPTAttention`, `OPTMLP`, `OPTDecoderLayer`, `OPTModel`, `OPTForCausalLM` (`forward`, `get_kv_spec`, `bind_kv_cache`, `load_weights`) |
| `checkpoints.py` | `TorchBinCheckpoint`, a reader for `pytorch_model*.bin` checkpoints with the loading interface of the plugin's `SafetensorsCheckpoint`, and `has_safetensors_files`, which picks one of the two |
| `mlp.py` | `mlp`: the plugin's `vllm_neuron.functional.mlp` when its NKI kernel can run, else a PyTorch path with ReLU; `_get_activation_fn`, adapted from `vllm_neuron/functional/mlp.py` with a ReLU branch |

Two files fill gaps of vLLM Neuron 0.32.0.1.3.0 for this checkpoint, without
a change to the installed plugin:

- `checkpoints.py`: the `facebook/opt-*` repositories have only
  `pytorch_model*.bin` weights, and the plugin's checkpoint loader reads only
  safetensors. The reader is a new class, not a copy of the plugin module; it
  uses the plugin's checkpoint-source resolution (`_get_checkpoint_source`)
  and weight loaders, so the model's sharding and bias transforms run
  unchanged.
- `mlp.py`: the PyTorch fallback of `vllm_neuron.functional.mlp` raises
  `ValueError` for `ActFnType.ReLU`. The fallback runs in CPU mode and for any
  shape the kernel cannot tile. `mlp` makes the same eligibility check as the
  plugin (its `_can_use_kernel`) and calls the plugin function when the kernel
  can run, so the device path is the plugin's own.

The unit tests assert both gaps, so they fail once the plugin closes one.
Everything else comes from the plugin as 0.32.0.1.3.0 ships it: the operators
(`vllm_neuron.functional`), the layers (`vllm_neuron.nn`) and the KV cache
helpers (`paged_slot_indices`, `scatter_new_kv`).

## Architecture

| Parameter | facebook/opt-125m |
|---|---|
| `hidden_size` | 768 |
| `num_hidden_layers` | 12 |
| `num_attention_heads` | 12 (MHA, one KV head for each query head) |
| Head size | 64 |
| `ffn_dim` | 3072 |
| `vocab_size` | 50272 (the tokenizer has 50265; the last 7 ids are padding) |
| `max_position_embeddings` | 2048 (learned table with 2050 rows) |
| Normalization | Pre-LayerNorm with bias, `eps=1e-5` |
| Activation | ReLU |
| Position encoding | Learned absolute embedding, read at row `position + 2`; no RoPE |
| Projection bias | Q, K, V, `out_proj`, `fc1` and `fc2` |
| `tie_word_embeddings` | True (the LM head loads `embed_tokens`) |
| Checkpoint format | `pytorch_model.bin`, float16 (about 250 MB); the repository also has TensorFlow and Flax copies |
| Runtime dtype | bfloat16 |

## Implementation notes

The model follows the dense models of the plugin: TP for the heads and the
MLP, SP for prefill, flash attention for prefill and the fused decode
attention kernel for decode.

- **Positions.** The learned position embedding is replicated on each rank.
  The model reads row `position + 2`, as HF OPT does. In prefill each rank
  takes the positions of its SP shard.
- **Biases.** Each projection has a bias. A row-parallel bias (`out_proj`,
  `fc2`) is divided by the TP size at load, because the TP reduction adds the
  partial sums. The division runs in float32 before the cast to bfloat16.
- **LayerNorm** runs in float32 torch code.
- **Prefill KV write.** The prefill path writes the cache through
  `paged_slot_indices`, which sends a padding slot (`-1`) to the null block.
- **Decode attention.** `NF.attention_decode` gets the QKV and the output
  biases, `cos=None` and `sin=None` (no RoPE) and vLLM's shared 2D block
  table; the plugin builds the per-head block table of the kernel from it.
  The mask comes from `NF.gen_attention_decode_mask` for the KV head count of
  the cache. The kernel runs with `update_cache=False`, and the model writes
  the new K and V with `scatter_new_kv`.
- **MLP.** `mlp` (`mlp.py`) runs with `skip_gate=True` and `ActFnType.ReLU`.
  The `fc1` weight and bias fill both the gate and the up arguments.
- **Weights.** The loader reads `pytorch_model*.bin` through
  `TorchBinCheckpoint` when the checkpoint has no safetensors file, and
  `SafetensorsCheckpoint` otherwise. It accepts the `model.decoder.` and the
  `decoder.` key prefixes, and casts the float16 tensors to bfloat16.
- **Rejected configurations.** The factory raises a ValueError for
  `do_layer_norm_before=False` (for example `facebook/opt-350m`),
  `word_embed_proj_dim != hidden_size`, an activation other than ReLU,
  `enable_bias=False`, `layer_norm_elementwise_affine=False`,
  `tie_word_embeddings=False`, a model dtype other than bfloat16, a
  `max_model_len` above `max_position_embeddings`, an FP8 KV cache and a
  `max_num_batched_tokens` below `max_model_len` without segmented prefill.

## Legal TP sizes

The TP size must divide the 12 heads, the MLP size (3072) and the vocabulary
(50272), and give an even head count per rank: TP 1 and TP 2. TP 3 and TP 6
do not divide the vocabulary, and TP 4 and TP 12 give 3 and 1 heads per rank.
A prefill bucket must be a multiple of the TP size and larger than it. Only
TP 1 runs in the integration test.

## Feature status

| Feature | Status |
|---|---|
| Tensor parallelism (TP) | Heads, MLP and vocabulary are sharded; the position table is replicated. TP 1 passed the device integration test and the serve smoke on Trn2 (vLLM Neuron 0.32.0.1.3.0) and runs in the CPU end-to-end tests; TP 1 and TP 2 run in the CPU full-model and component tests; TP 2 is untested on device |
| Sequence parallelism (SP) in prefill | Same SP pattern as the dense models of the plugin |
| Context length | `max_model_len` up to the 2,048 positions; the factory rejects more. The device integration test validates logits up to 28 positions (a 12-token prompt and 16 generated tokens); the long-prompt serve smoke reaches 1,973 positions (1,717 + 256 tokens) and checks only the token counts. Logit accuracy past 28 positions is untested on device |
| Batch | Batch 1 and 4 in the device integration test, 3 prompts in one serve request, batch 2 in the CPU end-to-end test |
| Expert parallelism (EP) | N/A, dense model |
| Attention DP | Not supported |
| Segmented (chunked) prefill | `NF.segmented_attention` when `kv_segment_size` is set. Untested. Without segmented prefill the factory rejects `max_num_batched_tokens` below `max_model_len` |
| Prefix caching | Untested; every test turns it off |
| On-device sampling | The shared `Sampler`; only greedy sampling is tested |
| Speculative decoding | The rejection sampler path is present; untested |
| FP8 KV cache | Not supported; the factory rejects it |
| Quantized weights | Not supported |
| `inputs_embeds` | Not supported; the model raises a ValueError |
| Pipeline parallelism | Not supported |
| LNC | LNC 1 in the device integration test and the serve smoke; LNC 2 is untested |
| Trn3 | Untested |
