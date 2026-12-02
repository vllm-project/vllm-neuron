# Phi-4-reasoning-vision text decoder (`Phi4ForCausalLMV`)

This directory holds the native (`neuron_native`) implementation of the text
decoder of `microsoft/Phi-4-reasoning-vision-15B` (revision
`c3e4fac79ddace21976ced56fbf1564b8bd8c89f`) for vLLM Neuron 0.32.0.1.3.0. The
checkpoint config has `model_type` `phi4-siglip` and the architecture
`Phi4ForCausalLMV`.

The checkpoint is a SigLIP2 vision tower, an `mlp2x_gelu` projector and a
Phi-3 dense decoder. This directory implements the decoder only. It builds no
vision tower or projector and reads none of their weights
(`model.vision_tower.*`, `model.mm_projector.*`), and the factory does not
declare vLLM's multimodal interface, so vLLM serves the architecture as a
text-only model.

## Files

| File | Content |
|---|---|
| `plugin.py` | `register()`: the `vllm.general_plugins` entry point. Registers the HF config class and the factory. |
| `hf_config.py` | `Phi4SiglipHFConfig`, a `Phi3Config` for the `phi4-siglip` model type, and `register_hf_config()`. |
| `config.py` | `Phi4SiglipTextConfig`: the text decoder fields of the checkpoint config. |
| `factory.py` | `Phi4ForCausalLMV`: the class that vLLM resolves. Validates the config and the engine settings and builds the model. |
| `model.py` | The decoder: attention, MLP, decoder layer, embedding, LM head, sampler, KV spec and weight loading. |
| `weight_loaders.py` | Per-rank loaders of the fused QKV and gate/up checkpoint weights. |

## Architecture

| Item | Value (Phi-4-reasoning-vision-15B) |
|---|---|
| Registry name | `Phi4ForCausalLMV` |
| Decoder layers | 40 |
| Hidden size | 5120 |
| Attention | GQA, 40 Q heads, 10 KV heads, head dimension 128, fused QKV projection, no bias, no QK norm |
| MLP | SwiGLU `down(silu(gate(x)) * up(x))`, intermediate size 17920, fused gate/up projection, no bias |
| Normalization | RMSNorm (eps 1e-5), computed in FP32 |
| Position embedding | Default RoPE over the full head dimension, theta 500000, 32768 positions |
| Vocabulary | 100352, untied LM head |
| Dtype | BF16 |

## HF config

The checkpoint's `config.json` points `AutoConfig` at its remote code
(`modeling_phi4_visionr.Phi4VisionR`), and that module does not import on
transformers 5.17 (`hf_config.py` gives the reason). `Phi4SiglipHFConfig` is a
`Phi3Config` subclass for the `phi4-siglip` model type. A config class that
is registered with `AutoConfig` and does not come from the transformers
package takes precedence over the remote code, so vLLM reads the config with
it and runs no checkpoint code.

The class drops `vision_config`. vLLM Neuron's
`NeuronPlatform.check_and_update_config` configures a vision encoder for every
model config with a `vision_config` attribute, and this directory has no
vision encoder. `config.py` reads the text fields, and copies `rope_theta` and
`partial_rotary_factor` from the transformers 5 `rope_parameters` back to the
top level.

## Weights

The checkpoint fuses `self_attn.qkv_proj.weight` (`[q | k | v]` rows) and
`mlp.gate_up_proj.weight` (`[gate | up]` rows). A contiguous row slice would
give rank 0 only Q (or only gate), so `weight_loaders.py` takes the head slice
of Q, K and V, and the intermediate slice of the gate half and of the up half,
for each rank. The
other weights use the shared `sharding_weight_loader` and
`sharding_weight_loader_with_padding` of `vllm_neuron.utils.weight_loader`.

## KV cache

- Prefill writes K/V into the paged cache through `paged_slot_indices` of
  `vllm_neuron.model.kv_cache`, so a padding slot (-1) goes to the null block.
- Decode passes vLLM's shared 2D block table and the slots to
  `NF.attention_decode`, which builds the per-head mapping of the kernel
  (5 KV heads per rank at TP 2). The kernel writes the new K/V into the cache
  itself (`update_cache=True`) and makes the causal mask from the positions
  (`pos_ids`).
- Prefill has two attention paths. With segmented prefill
  (`kv_segment_size_buckets` set), each prefill step attends to the earlier
  steps of its prompt through the paged cache (`NF.segmented_attention`).
  Without it, a step attends only to its own tokens (`NF.flash_attention`), so
  the factory refuses a configuration where a prompt can prefill in more than
  one step (`max_num_batched_tokens < max_model_len`).

## Parallelism

| Part | Sharding |
|---|---|
| Attention | Q and KV heads on the TP group. Prefill uses sequence parallelism (all-gather before, reduce-scatter after). Decode uses the fused decode kernel and an all-reduce. |
| MLP | Intermediate dimension on the TP group, with the same prefill and decode collectives. |
| Embedding and LM head | Vocabulary dimension on the TP group. |

A TP size must divide the 40 Q heads, the 10 KV heads, the 17920 MLP columns
and the 100352 vocabulary entries: TP 1 or TP 2. TP 1 does not fit the BF16
text weights (about 29 GB) in one logical NeuronCore; TP 2 holds about 15 GB
per rank and needs LNC 2 (24 GiB per logical NeuronCore).

## Feature Status

| Feature | Status |
|---|---|
| Backend | `neuron_native` only. |
| Text generation | The integration test (TP 2, LNC 2, model length 4096, two short prompts, batch 1 and 4) has device results pending. The CPU tiny end-to-end test runs the full pipeline at TP 2. |
| Image input | Not supported. The vision tower and the projector are not part of this directory. |
| Tensor parallelism | TP 2 at LNC 2 is the integration test configuration (device results pending). TP 1 is only built in the CPU tests. |
| Context length | The integration test uses two prompts of 6 and 11 tokens at a 4096-token model length; the long-prompt serve smoke (device results pending) sends a prompt of up to 3008 tokens. Contexts past 4096 tokens, up to the 32768 positions of the config, are untested. |
| Single-step prefill | The integration test configuration. Runs in the CPU tiny end-to-end test. |
| Chunked prefill with segmented prefill | The code path is present. No test covers it. |
| Weight dtype | BF16. Quantization is refused. |
| KV cache dtype | BF16. The FP8 KV cache is refused. |
| On-device sampling | Greedy sampling (`all_greedy`) in the integration test and the CPU tiny end-to-end test. Non-greedy sampling is untested. |
| Prefix caching, speculative decoding | Untested. |
| LoRA, pipeline parallelism | Not implemented. |
