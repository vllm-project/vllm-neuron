# Llama-3.1-Nemotron-Nano-VL text decoder on vLLM Neuron

This directory holds the text decoder of the `Llama_Nemotron_Nano_VL`
architecture for the native route of vLLM Neuron 0.32.0.1.3.0
(`neuron_native`). The checkpoint of the tests is
`nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1` at revision
`437f4e28b989cc2d9a16b6767cc930cdf48797ff`. The input is text only: the vision
tower and the projector of the checkpoint are not implemented.

Deployment, compatibility, tests and the validation report: see
[../README.md](../README.md).

## Files

| File | What it holds |
|---|---|
| `__init__.py` | Exports `LlamaNemotronNanoVLForCausalLM` (the factory) and `LlamaNemotronNanoVLConfig` |
| `plugin.py` | `register()`: registers `LlamaNemotronNanoVLConfig` with `transformers.AutoConfig` and the factory with vLLM's `ModelRegistry` for `Llama_Nemotron_Nano_VL`, replacing vLLM's own entry. Run in every process through the `vllm.general_plugins` entry point in `../pyproject.toml` |
| `hf_config.py` | `LlamaNemotronNanoVLConfig`, a transformers config class for the model type, so that `config.json` parses without the remote code of the checkpoint. `text_config` is a `LlamaConfig` built from `llm_config`; the image-path fields are dropped |
| `config.py` | `NemotronVLConfig`, the decoder parameters, parsed from the text config (`from_configs`). Reads the transformers 5 `rope_parameters` through `hoist_rope_parameters` of `vllm_neuron.model.config_utils` |
| `factory.py` | Registry entry; validates the config and the engine settings and builds the model with `from_configs`. Carries the vLLM model interface stubs (`forward`, `embed_input_ids`, `compute_logits`) that vLLM's front end inspects |
| `model.py` | The decoder: `NemotronVLRMSNorm`, `NemotronVLRotaryEmbedding`, `NemotronVLAttention`, `NemotronVLMLP`, `NemotronVLDecoderLayer`, `NemotronVLModel`, `NemotronVLForCausalLM` (`forward`, `get_kv_spec`, `bind_kv_cache`, `load_weights`) |

`model.py` and `config.py` are adapted from the plugin's BF16 Llama model,
`vllm_neuron/model/llama3/model.py` and `vllm_neuron/model/llama3/config.py`.
The language model of the checkpoint is a Llama-3.1-8B decoder, and a contrib
folder does not import another model's package, so the folder carries its own
copy of the BF16 path with TP and SP. The copy leaves out the FP8 and MX FP8
variants, the FP8 KV cache, LoRA, Eagle3, decode context parallelism and the
attention, MLP, embedding and LM-head data parallelism; the factory rejects
the settings that would need them. The model uses the plugin's operators
(`vllm_neuron.functional`), layers (`vllm_neuron.nn`), KV cache helpers
(`vllm_neuron.model.kv_cache`), checkpoint loader
(`vllm_neuron.utils.checkpoints`) and weight loaders
(`vllm_neuron.utils.weight_loader`) as vLLM Neuron 0.32.0.1.3.0 ships them.

## Architecture

| Parameter | Language model of Llama-3.1-Nemotron-Nano-VL-8B-V1 (`llm_config`) |
|---|---|
| `hidden_size` | 4096 |
| `num_hidden_layers` | 32 |
| `num_attention_heads` | 32 |
| `num_key_value_heads` | 8 (GQA) |
| `head_dim` | 128 |
| `intermediate_size` | 14336 |
| `vocab_size` | 128512 (the tokenizer has 128,000 base tokens and 265 added tokens) |
| `max_position_embeddings` | 131072 (`config.json` also has `max_sequence_length` 16384) |
| Normalization | RMSNorm, `rms_norm_eps` 1e-5; two per layer and one final |
| Activation | SiLU-gated MLP: `down(silu(gate(x)) * up(x))` |
| Position encoding | RoPE, theta 500000, llama3 scaling (factor 8, low/high frequency factors 1 and 4, original length 8192) |
| Projection bias | None |
| `tie_word_embeddings` | False |
| Checkpoint format | One `model.safetensors` file, BF16 |
| Runtime dtype | bfloat16 |

## Checkpoint layout

| Prefix | Use |
|---|---|
| `language_model.` | Loaded. `checkpoint_mappings` adds the prefix to every key |
| `vision_model.` | Not loaded (C-RADIOv2-H vision tower) |
| `mlp1.` | Not loaded (projector) |

## Implementation notes

- **Config.** `hf_config.py` gives `AutoConfig` a local class for the model
  type. `AutoConfig` prefers a registered class from outside the
  `transformers` package over the `auto_map` entry of `config.json`, also with
  `trust_remote_code=True`, so no remote code runs. The class has no
  `vision_config` attribute: the Neuron platform sets up vision encoder graphs
  for every config that has one.
- **Attention.** Prefill runs the QKV projection with fused llama3 RoPE
  (`NF.qkv_proj`), writes K/V into the paged cache and runs causal flash
  attention over the step's tokens. The prefill KV write maps the slots
  through `paged_slot_indices`, which sends a padding slot (`-1`) to the null
  block. With segmented prefill on (`kv_segment_size`), the QKV kernel writes
  the cache and `NF.segmented_attention` attends over it. Decode runs
  `NF.attention_decode`, which writes the new K/V into the cache
  (`update_cache=True`) and runs the QKV projection, RoPE, attention and the
  output projection in one kernel; the causal mask comes from
  `NF.gen_attention_decode_mask`, built on layer 0 and reused by the other
  layers.
- **MLP.** `NF.mlp` with the gate, up and down weights sharded over TP;
  reduce-scatter in prefill (SP) and all-reduce in decode.
- **LM head.** Untied, column-parallel over the vocabulary, with the shared
  on-device `Sampler`.
- **Weights.** `load_weights` reads the `language_model.` tensors with the
  plugin's `SafetensorsCheckpoint` and fuses `q_proj`, `k_proj` and `v_proj`
  into one QKV weight per rank.

## Legal TP sizes

The TP size must divide the 32 query heads and the intermediate size (14336),
and it must divide the 8 KV heads or be a multiple of them: TP 1, 2, 4, 8, 16
and 32. From TP 8 up each rank holds one KV head (at TP 16 each KV head is on
2 ranks, at TP 32 on 4). A prefill bucket must be a multiple of the TP size
and larger than it. Only TP 8 runs on device.

## Feature status

| Feature | Status |
|---|---|
| Text input | TP 8 at LNC 1 on Trn2: the integration test (`test_model_accuracy[1-2048]` and `[4-2048]`) and the serve smoke passed on 0.32.0.1.3.0; TP 2 CPU test `test_tiny_e2e.py` on a tiny checkpoint |
| Image input | Not supported: the vision tower and the projector are not implemented |
| Tensor parallelism (TP) | Heads, MLP and vocabulary are sharded. TP 8 is the device setup (the integration test and the serve smoke); TP 2 runs in the CPU unit tests; other TP sizes are untested |
| Sequence parallelism (SP) in prefill | On in every prefill at TP > 1 (the TP 8 device test and the TP 2 CPU test) |
| Context length | Logits validated up to 28 positions under a 2,048-token `max_model_len`. The long-prompt serve smoke runs a 1,454-token prompt and 512 generated tokens (1,966 positions) and checks only the lengths. Logit accuracy at longer contexts, and any `max_model_len` above 2,048, is untested (see `../README.md`) |
| Expert parallelism (EP) | N/A, dense model |
| Attention, MLP, embedding and LM-head DP | Not supported; the factory rejects them |
| Decode context parallelism | Not supported; the factory rejects it |
| Segmented (chunked) prefill | `NF.segmented_attention` when `kv_segment_size` is set. Untested. Without segmented prefill the factory rejects `max_num_batched_tokens` below `max_model_len` |
| Prefix caching | Untested; every test turns it off |
| On-device sampling | The shared `Sampler`; only greedy sampling (`"all_greedy": true`) is tested, at decode batch 1 and 4 |
| Speculative decoding | Not supported; the factory rejects it |
| LoRA | Not supported; the factory rejects it |
| FP8 KV cache | Not supported; the factory rejects it |
| Quantized weights | Not supported; the factory rejects them |
| `inputs_embeds` | Not supported, the model raises a `ValueError` |
| LNC | LNC 1 is the device setup (the integration test and the server log LNC 1); LNC 2 is untested |
| Trn3 | Untested |
