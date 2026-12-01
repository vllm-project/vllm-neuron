# Arcee (`ArceeForCausalLM`)

This directory holds the native (`neuron_native`) implementation of Arcee for
vLLM Neuron 0.32.0.1.3.0. The reference checkpoint is `arcee-ai/AFM-4.5B`
(revision `e84d19711eca5817c1608cb344d931bf05c966dd`).

Arcee is a dense, text-only, Llama-style decoder. The implementation is
adapted from the BF16 Llama model in `vllm_neuron/model/llama3/model.py` and
covers the BF16 checkpoint.

## Architecture

| Item | Value (AFM-4.5B) |
|---|---|
| Registry name | `ArceeForCausalLM` |
| Decoder layers | 36 |
| Hidden size | 2560 |
| Attention | GQA, 20 Q heads, 4 KV heads, head dimension 128, no bias |
| MLP | No gate projection: `down(relu(up(x)) ** 2)`, intermediate size 18432, no bias |
| Normalization | RMSNorm (eps 1e-5), computed in FP32 |
| Position embedding | YaRN RoPE: theta 10000, factor 20 over 4096 original positions, 65536 positions |
| Vocabulary | 128005, untied LM head |
| Dtype | BF16 |

## Differences from the Llama model

- The MLP has no gate. The nkilib MLP kernel has the gated form
  `act(x @ gate) * (x @ up)`, so the model passes the up weight as the gate
  weight with `act = ReLU`: `relu(u) * u == relu(u) ** 2`. Each rank splits
  its intermediate columns into equal chunks of at most 4096 columns, the
  range of the prefill MLP kernel (2 chunks of 2304 at TP 4, 3 chunks of 3072
  at TP 2), and adds the partial outputs in FP32.
- `mlp.py` makes that call. When an NKI kernel can run (on Neuron, or in the
  NKI simulator) it calls `NF.mlp`, which runs the kernel. Otherwise (CPU mode)
  it runs a torch implementation, because the torch fallback of `NF.mlp` has
  no ReLU. `_get_activation_fn` in `mlp.py` is adapted from the function of
  the same name in `vllm_neuron/functional/mlp.py`, with the ReLU and
  SquaredReLU arms added, and `_torch_mlp` repeats the no-norm, no-bias steps
  of `_torch_mlp_impl` of that module. They are the only plugin code that this
  folder copies, and only CPU mode runs them.
- YaRN RoPE. The cos/sin tables follow `_compute_yarn_parameters` of the HF
  `modeling_rope_utils` and include the YaRN attention factor
  (`0.1 * ln(20) + 1`), the same as the HF rotary embedding. The prefill QKV
  kernel and the decode attention kernel apply the tables. The config sets
  the factor to 20, while `max_position_embeddings /
  original_max_position_embeddings` is 16. transformers 5.17.0 warns about the
  difference and uses 20, and so does this implementation.
- The vocabulary (128005) is not a multiple of the TP size. Each rank holds
  `ceil(128005 / TP)` rows of the embedding and of the LM head. The padding
  logits are masked before sampling and cut from the returned logits.
- `config.py` reads a transformers 5 config (`rope_parameters`) through
  `hoist_rope_parameters` of `vllm_neuron.model.config_utils`.

## KV cache

- Prefill writes K/V into the paged cache through `paged_slot_indices` of
  `vllm_neuron.model.kv_cache`, so a padding slot (-1) goes to the null block.
- Decode passes vLLM's shared block table to `NF.attention_decode`, which
  builds the per-head table of the kernel when a rank has more than one KV
  head. At 1 KV head per rank (TP 4) the decode kernel writes the new K/V into
  the cache itself. At more than 1 KV head per rank (TP 2, TP 1) the kernel
  returns the new K/V and `scatter_new_kv` of `vllm_neuron.model.kv_cache`
  writes them after the kernel, as the plugin's qwen3 decoder does. The
  kernel makes the causal mask on chip from the positions (`pos_ids`).
- Prefill has two attention paths. With segmented prefill
  (`kv_segment_size_buckets` set), each prefill step attends to the earlier
  steps of its prompt through the paged cache (`NF.segmented_attention`).
  Without it, a step attends only to its own tokens (`NF.flash_attention`), so
  the factory refuses a configuration where a prompt can prefill in more than
  one step (`max_num_batched_tokens < max_model_len`).

## Feature Status

| Feature | Status |
|---|---|
| Tensor parallelism | The code supports TP sizes that divide the 20 Q heads, the 4 KV heads and the 18432 MLP columns: TP 1, 2 and 4. The integration test and the serve smokes ran TP 4 at LNC 1 on vLLM Neuron 0.32.0.1.3.0. TP 2 runs only in the CPU unit tests, and TP 1 is only built there (on the meta device). |
| Sequence parallelism (prefill) | Supported by the code: attention and MLP all-gather before and reduce-scatter after, in every prefill step at TP > 1. Ran in the integration test and the serve smokes at TP 4. |
| Context length | At a 9216-token model length, the integration test ran 8000- to 8192-token prompts, and the long-prompt serve smoke an 8114-token prompt with 1024 generated tokens (9138 positions). Both reach positions past the 4096 original YaRN positions. Longer contexts, up to the 65536 positions of the config, are untested on Neuron. The CPU RoPE test checks the cos/sin tables to position 65535. |
| Chunked prefill with segmented prefill | Ran in the integration test, where each prompt prefills in two 4096-token chunks and the second chunk reads the first from the KV cache, and in the long-prompt serve smoke. |
| Single-step prefill (segmented prefill off) | Runs in the CPU unit tests only. The factory refuses segmented prefill off with `max_num_batched_tokens < max_model_len`. |
| On-device sampling | The integration test and the serve smokes ran greedy on-device sampling (`all_greedy`). Other sampling settings are untested. |
| Batch size | The integration test ran batch 1 and batch 4. Other batch sizes are untested in the logit test. |
| Quantization | Not supported. The factory refuses a non-BF16 checkpoint, a `quantization_config` and a `neuron_config` quantization other than `bf16`. |
| FP8 KV cache | Not supported. The factory refuses a KV cache dtype other than BF16. |
| Tied embeddings | Present in the code (`lm_head.weight` loads from the embedding), untested. AFM-4.5B has an untied LM head. |
| Prefix caching | Untested. The integration test and the serve command run with prefix caching off. |
| LoRA, speculative decoding, pipeline parallelism | Not supported. The implementation has no code for them. |

## Kernel Paths

Each main path goes through an `NF` API, which uses its NKI kernel when its
eligibility check passes and its torch fallback otherwise. In CPU mode
(`VLLM_NEURON_CPU_MODE=1`) the APIs take the torch fallback, unless the NKI
simulator is on (`NKI_SIMULATOR=1`).

| Phase | Operation | NF API |
|---|---|---|
| Prefill | QKV projection with RoPE | `NF.qkv_proj` |
| Prefill | Causal attention, single step | `NF.flash_attention` |
| Prefill | Attention over the paged cache (segmented prefill) | `NF.segmented_attention` |
| Prefill | Output projection | `NF.o_proj` |
| Decode | QKV, RoPE, mask, attention, KV cache write, output projection | `NF.attention_decode` |
| Prefill and decode | MLP (gated ReLU form, one call per chunk) | `NF.mlp` |
