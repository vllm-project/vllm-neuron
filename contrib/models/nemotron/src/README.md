# Nemotron (nvidia/Minitron-8B-Base) on vLLM Neuron

This directory holds the `NemotronForCausalLM` implementation for the native
route of vLLM Neuron 0.32.0.1.3.0 (`neuron_native`). The checkpoint of the
tests is `nvidia/Minitron-8B-Base` at revision
`e2c30f2d4c8751f21b33be2b403d10d5f373ffc1`. The model is text only.

Deployment, compatibility, tests and the validation report: see
[../README.md](../README.md).

## Files

| File | What it holds |
|---|---|
| `__init__.py` | Exports `NemotronForCausalLM` (the factory) and `NemotronConfig` |
| `plugin.py` | `register()`: registers `NemotronForCausalLM` with vLLM's `ModelRegistry`, replacing vLLM's own entry. Run in every process through the `vllm.general_plugins` entry point in `../pyproject.toml` |
| `config.py` | `NemotronConfig`, parsed from the Hugging Face config (`from_configs`). Reads `partial_rotary_factor` and `rope_parameters` of transformers 5 (through `hoist_rope_parameters` of `vllm_neuron.model.config_utils`) |
| `factory.py` | Registry entry; validates the config and the engine settings (TP size, KV cache dtype, prefill steps) and builds the model with `from_configs`. Carries the vLLM model protocol stubs (`embed_input_ids`, `compute_logits`) that vLLM's front end inspects |
| `model.py` | The model: `NemotronLayerNorm1P`, the partial rotary embedding, `NemotronAttention`, `NemotronMLP`, `NemotronDecoderLayer`, `NemotronModel`, `NemotronForCausalLM` (`forward`, `get_kv_spec`, `bind_kv_cache`, `load_weights`) |
| `mlp.py` | The squared-ReLU MLP on top of `NF.mlp` (see below) |
| `checkpoints.py` | `PytorchBinCheckpoint` and `open_checkpoint`, a `.bin` checkpoint loader on top of the plugin's loader (see below) |

The model uses the plugin's operators (`vllm_neuron.functional`), layers
(`vllm_neuron.nn`), KV cache helpers (`vllm_neuron.model.kv_cache`) and
weight loaders (`vllm_neuron.utils.weight_loader`) as vLLM Neuron 0.32.0.1.3.0
ships them. Two small files add what 0.32.0.1.3.0 does not have for this
model, without a change to the plugin:

- **`mlp.py`: squared ReLU.** `NF.mlp` has no squared ReLU: the nkilib MLP
  kernel has none on its projection path, and the torch fallback of `NF.mlp`
  raises for `ActFnType.ReLU` and `ActFnType.SquaredReLU`.
  `squared_relu_mlp` uses the exact identity `relu(u) ** 2 == relu(u) * u`:
  it gives the up projection to the gate input of `NF.mlp` and selects the
  gated ReLU kernel (`skip_gate=False`, `act_fn=ActFnType.ReLU`), at the cost
  of a second read of the up weight. It calls `NF.mlp` only when the plugin's
  kernel predicate accepts the shape. Otherwise (CPU mode, or a shape that the
  kernel refuses) `torch_squared_relu_mlp` computes the same function with the
  up projection, the activation and the product in FP32 and one cast before
  the down projection, as the kernel does in its FP32 tiles.
- **`checkpoints.py`: `.bin` loading.** The plugin's loader reads only
  safetensors files, and the checkpoint has only `pytorch_model.bin`.
  `PytorchBinCheckpoint` gives `pytorch_model*.bin` files the load interface
  of `SafetensorsCheckpoint`: it opens each file with
  `torch.load(..., mmap=True, weights_only=True)` and runs the plugin's
  per-parameter weight loaders on it, so each rank copies out only its shard.
  `open_checkpoint` picks `SafetensorsCheckpoint` when the checkpoint has
  safetensors files and `PytorchBinCheckpoint` otherwise. The file holds only
  these two pieces; it imports the checkpoint sources, `CheckpointLoadResult`,
  `SafetensorsCheckpoint` and the weight loaders from the plugin.

## Architecture

| Parameter | nvidia/Minitron-8B-Base |
|---|---|
| `hidden_size` | 4096 |
| `num_hidden_layers` | 32 |
| `num_attention_heads` | 48 |
| `num_key_value_heads` | 8 (GQA) |
| `head_dim` | 128 |
| `intermediate_size` | 16384 |
| `vocab_size` | 256000 (the same as the tokenizer) |
| `max_position_embeddings` | 4096 |
| Normalization | LayerNorm1P: LayerNorm with a bias that scales by `1 + weight`, `norm_eps` 1e-5; two per layer and one final |
| Activation | `relu2`: `down(relu(up(x)) ** 2)`, no gate |
| Position encoding | Partial RoPE: `partial_rotary_factor` 0.5 (64 of 128 dims), theta 10000, rotate-half pairing inside the rotary dims |
| Projection bias | None |
| `tie_word_embeddings` | False |
| Checkpoint format | One `pytorch_model.bin` file, BF16 (the repository also has a NeMo copy in `nemo/`, which the model does not read) |
| Runtime dtype | bfloat16 |

## Implementation notes

The model follows the dense models of the plugin: TP for the heads, the MLP
and the vocabulary, SP for prefill, flash attention for prefill and the fused
decode attention kernel for decode.

- **LayerNorm1P.** The loader adds 1 to each LayerNorm1P weight once, in BF16
  as HF does, so the forward pass runs a standard `F.layer_norm` with the
  folded weight and the bias.
- **Partial RoPE.** The kernels rotate the full head with the rotate-half
  pairing `(i, i + head_dim / 2)`. HF pairs `(i, i + 32)` inside the first 64
  dims. The loader permutes the Q and K columns of each head
  (`partial_rope_head_permutation`: `[0..31, 64..95, 32..63, 96..127]`) so
  that each HF pair lands at `(i, i + 64)`, and the cos and sin tables hold 1
  and 0 on the pass-through dims. Q and K get the same permutation, so
  `q · k` does not change; V and the output projection are not permuted.
  Prefill and the fused decode kernel both use this layout.
- **Prefill KV write.** The prefill path writes the cache through
  `paged_slot_indices`, which sends a padding slot (`-1`) to the null block.
- **Decode attention.** `NF.attention_decode` gets the shared block table and
  the uint32 write slots of vLLM, writes the new K/V into the cache
  (`update_cache=True`) and runs the QKV projection, RoPE, attention and the
  output projection in one kernel. The causal mask comes from
  `NF.gen_attention_decode_mask`.
- **MLP.** `squared_relu_mlp` (`mlp.py`). The TP partial outputs are added in
  FP32 (reduce-scatter in prefill, all-reduce in decode) and cast to BF16
  once: the squared-ReLU partial outputs of the ranks are correlated, so a
  BF16 reduction would round each partial sum.
- **LM head.** Untied, column-parallel over the vocabulary, with the shared
  on-device `Sampler`.
- **Weights.** `load_weights` opens the checkpoint with `open_checkpoint`
  (`checkpoints.py`) and fuses `q_proj`, `k_proj` and `v_proj` into one QKV
  weight per rank.

## Legal TP sizes

The TP size must divide the 48 query heads, the intermediate size (16384) and
the vocabulary (256000), and it must divide the 8 KV heads or be a multiple of
them: TP 1, 2, 4, 8 and 16. From TP 8 up each rank holds one KV head (at
TP 16 each KV head is on 2 ranks). A prefill bucket must be a multiple of the
TP size and larger than it. Only TP 8 runs on device.

## Feature status

| Feature | Status |
|---|---|
| Tensor parallelism (TP) | Heads, MLP and vocabulary are sharded. TP 8 runs on device (the integration test and the serve smoke on vLLM Neuron 0.32.0.1.3.0); TP 2 runs in the CPU unit tests on a tiny checkpoint; other TP sizes are untested |
| Sequence parallelism (SP) in prefill | Same SP pattern as the dense models of the plugin, on in every prefill at TP > 1 (the TP 8 device test and the TP 2 CPU test `test_tiny_e2e.py`) |
| Context length | Logits validated up to 27 positions under a 2,048-token `max_model_len`. The long-prompt serve smoke runs a 1,461-token prompt and 512 generated tokens and checks only the token counts. Logit accuracy at longer contexts, and any `max_model_len` above 2,048, is untested (see `../README.md`) |
| Batch size | Batch 1 and 4 in the integration test (the same prompt in every row of batch 4); the serve smoke sends one request with 3 prompts and compares only the text. Other batch sizes are untested |
| Expert parallelism (EP) | N/A, dense model |
| Attention DP | Not supported |
| Segmented (chunked) prefill | `NF.segmented_attention` when `kv_segment_size` is set. Untested. Without segmented prefill the factory rejects `max_num_batched_tokens` below `max_model_len` |
| Prefix caching | Untested; every test turns it off |
| On-device sampling | The shared `Sampler`; only greedy sampling (`"all_greedy": true`) is tested |
| Speculative decoding | The rejection sampler path is present; untested |
| FP8 KV cache | Not supported; the factory rejects it |
| Quantized weights | Not supported |
| `inputs_embeds` | Not supported, the model raises a ValueError |
| LNC | LNC 1 runs on device; LNC 2 is untested |
| Trn3 | Untested |
