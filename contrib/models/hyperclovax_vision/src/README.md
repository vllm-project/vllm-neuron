# HyperCLOVAX-SEED-Vision text decoder: architecture and feature status

This package implements the text path of `HCXVisionForCausalLM` for the
`neuron_native` backend of vLLM Neuron 0.32.0.1.3.0: the Llama text decoder
and the tied `lm_head` of
`naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B` (revision
`a78900bdac94cabc4648fe42c9ed31c3f4d522bd`), in BF16. The SigLIP vision tower,
the C-Abstractor projector and the image newline embedding are not
implemented, and the model takes text input only.

## Architecture

| Parameter | Text decoder (Llama) |
|-----------|----------------------|
| Layers | 32 |
| Hidden size | 3072 |
| Intermediate size | 7168 |
| Attention heads | 24 query heads, 8 KV heads, head_dim 128 |
| Bias | None (`attention_bias` and `mlp_bias` are false) |
| Normalization | RMSNorm (eps 1e-5) |
| Activation | SwiGLU (SiLU) |
| Position | 1D RoPE (rotate_half), theta 1e8, no scaling |
| Vocabulary | 110592, `lm_head` tied to the token embedding (`logits_scaling` 1.0) |
| Context | 131072 (`max_position_embeddings`) |
| Checkpoint dtype | FP32 tensors; the config declares bfloat16, the serving dtype |

The checkpoint stores the text decoder under `language_model.model.*` and has
no `lm_head` tensor: the checkpoint's own model ties its head to the token
embedding, so the head of this model loads `language_model.model.embed_tokens.weight`.
The weight loading skips the `vision_model.*`, `mm_projector.*` and
`image_newline` tensors. Each weight is cast once from FP32 to BF16 at load.

## Files

| File | Contents |
|------|----------|
| `hf_config.py` | `HCXVisionHFConfig`, the `transformers` config class of the `hyperclovax_vlm` model type |
| `config.py` | `HCXTextConfig`, built from `text_config` of the HF config with `hoist_rope_parameters` from `vllm_neuron.model.config_utils` |
| `factory.py` | The registered class; the quantization, parallelism, encoder, prefill, KV cache dtype and decode context parallel checks |
| `model.py` | Text decoder, LM head, sampler, KV spec, KV binding and weight loading |
| `plugin.py` | `register()` for the `vllm.general_plugins` entry point |

The model imports the shared building blocks that vLLM Neuron 0.32.0.1.3.0
ships (`vllm_neuron.functional`, `vllm_neuron.nn`, `paged_slot_indices`,
`KVSpec` and `LayerSpec` from `vllm_neuron.model.kv_cache`, and the weight
loaders of `vllm_neuron.utils.weight_loader`). It imports no other model
package and copies no plugin code. The structure of the attention, the
decode mask and the parallel layout follows `vllm_neuron/model/llama3/model.py`
at the same release, reduced to the features that this checkpoint needs
(BF16, tensor parallelism with sequence parallelism in prefill).

## The config class

The checkpoint's `config.json` has `model_type` `hyperclovax_vlm` and names
its config class (`configuration_hyperclovax.HCXVisionConfig`) through
`auto_map`, which is remote code. `plugin.register()` registers
`HCXVisionHFConfig` for that model type with `transformers.AutoConfig`.
`AutoConfig.from_pretrained` uses a registered class from outside the
`transformers` package instead of an `auto_map` entry, also when
`trust_remote_code` is set, so vLLM and the tokenizer loader parse the config
without the checkpoint's Python files. The class keeps the fields and the
defaults of the checkpoint's own class, and builds `text_config` (a
`LlamaConfig`) and `vision_config` (a `SiglipVisionConfig`) from their nested
dicts. `test/unit/test_registration.py` checks the parse, with and without
`trust_remote_code`, in a directory that has no remote code file.

## Feature status

"Covered by" names the part of the device run in the validation report of the
folder's `README.md` (vLLM Neuron 0.32.0.1.3.0, `trn2.48xlarge`, TP 4, LNC 1,
a 2,048-token model length) that runs the path: the integration test
`test_model_accuracy[1-2048]` and `[4-2048]` (two short prompts of 6 and 11
tokens, logits of 16 generated tokens each, both passed), or the `vllm serve`
smoke (three short prompts, and one 1,453-token prompt with 512 generated
tokens that is checked for its lengths and finish reason only), or a CPU unit
test.

| Feature | Status | Covered by |
|---------|--------|------------|
| Text generation, TP 4, LNC 1 | Supported | `test_model_accuracy[1-2048]` and `[4-2048]` on Trn2; the serve smoke; `test/unit/test_tiny_model_cpu.py` on CPU (TP 4) |
| BF16 (from the FP32 checkpoint) | Supported | `test_model_accuracy[1-2048]` and `[4-2048]`, and the serve smoke |
| Prefill in one step (model length 2048) | Supported; logits validated on short prompts only | `test_model_accuracy[1-2048]` and `[4-2048]`, two prompts of 6 and 11 tokens in the 2048-token prefill bucket. The long-prompt serve smoke prefills one 1,453-token prompt in one step without a reference comparison |
| Decode (`NF.attention_decode`) | Supported; logits validated for generated tokens 1 to 15 of each short prompt (token 0 comes from the prefill step) | `test_model_accuracy[1-2048]` and `[4-2048]`. The long-prompt serve smoke runs 511 decode steps after the 1,453-token prompt (1,965 of the 2,048 positions) without a reference comparison |
| Batched decode (4 sequences) | Supported | `test_model_accuracy[4-2048]` |
| On-device greedy sampling | Supported | `test_model_accuracy[1-2048]` and `[4-2048]` (`"all_greedy": true`). The serve smokes sent greedy (`temperature` 0) requests |
| Plugin entry point and config class (`pip install -e`, no remote code) | Supported | The serve smoke: the server ran after the install and without `--trust-remote-code`, and resolved `HCXVisionForCausalLM`; `test/unit/test_registration.py` on CPU |
| Segmented (chunked) prefill | Implemented, untested on a device | `test/unit/test_tiny_model_cpu.py` on CPU (two 512-token chunks) |
| Model lengths above 2048 | Untested | None |
| TP 1, 2 and 8 | Accepted, untested on a device | `test/unit/test_weight_mapping.py` (loaders) and `test/unit/test_config.py` (TP check) |
| Asynchronous scheduling | Untested | None; the logit test and the serve smoke both turn it off |
| Image input | Not implemented | None |
| Quantization, FP8 KV cache, prefix caching, LoRA, speculative decoding | Not supported or untested | None |

## Parallelism

The text decoder supports the TP degrees that `check_tp_degree` in
`model.py` accepts; for HyperCLOVAX-SEED-Vision-Instruct-3B these are 1, 2, 4
and 8:

- 24 query heads divide by 1, 2, 3, 4, 6, 8, 12 and 24.
- The 8 KV heads must divide by the TP degree, or the TP degree must be a
  multiple of 8 (each KV head is then replicated). This removes 3, 6, 12 and
  24.
- The intermediate size (7168) and the vocabulary (110592) divide by 1, 2, 4
  and 8.

At TP 4, each rank has 6 query heads and 2 KV heads.

Prefill uses sequence parallelism: the embedding scatters the tokens over the
ranks, each attention and MLP all-gathers them and reduce-scatters the
result, and the final norm output is all-gathered. The prompt length (after
bucketing) must be larger than the TP degree and divisible by it. Decode uses
all-reduce. Attention, MLP, embedding and LM head data parallelism and decode
context parallelism are not implemented, and the factory rejects them.

## Kernels

On a Neuron device, each main attention and MLP operation runs in an NKI
kernel of the plugin:

| Path | Operation | Kernel |
|------|-----------|--------|
| Prefill | QKV with RoPE | `NF.qkv_proj` |
| Prefill | Attention | `NF.flash_attention`, or `NF.segmented_attention` with segmented prefill |
| Prefill | O projection | `NF.o_proj` |
| Decode | QKV, RoPE, attention, KV write and O projection | `NF.attention_decode` (fused block) |
| Decode | Attention mask | `NF.gen_attention_decode_mask`, built once for each step |
| Prefill and decode | SwiGLU MLP | `NF.mlp` |

The LM head is `vllm_neuron.nn.ColumnParallelLinear`, and the embedding is
`VocabDimShardedEmbedding`. In CPU mode the same functions run their torch
fallback paths.

### Row-parallel precision

The O projection and the MLP kernels round each rank partial sum to BF16. The
attention and the MLP cast the partial sum to FP32 and reduce it in FP32, and
the decoder layer adds the residual in FP32 and rounds to BF16 one time.

### KV cache writes

The prefill writes K and V into the paged cache with `index_put_`, through
`paged_slot_indices` of `vllm_neuron/model/kv_cache.py`, which sends a
padding slot (-1) to the null block. The decode passes vLLM's block table and
write slots (cast to uint32) to `NF.attention_decode` with
`update_cache=True`; at 2 KV heads per rank `NF.attention_decode` converts
them to the per-head table and slots of the kernel.
`test/unit/test_tiny_model_cpu.py` checks that the padding slots of a
prefill do not write the last KV block.

The decode mask comes from `NF.gen_attention_decode_mask` with the KV head
count of the cache, once for each decode step, and every layer uses it (all
layers have the same block table and KV layout).

## Prefill chunking

A prefill without segmented prefill attends only to the tokens of its step.
The factory therefore rejects a `max_num_batched_tokens` smaller than
`max_model_len` unless `kv_segment_size_buckets` is set in `neuron_config`.
