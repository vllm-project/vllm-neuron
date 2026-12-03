# GLM-5.3-Flash text model

BF16 Neuron implementation of the text model of `zai-org/GLM-5.3-Flash`
(`Glm5NextForConditionalGeneration`). The `text_config` of the checkpoint is
a `glm5_next_text` config: a hybrid MoE decoder of Kimi delta attention (KDA)
layers and multi-head latent attention (MLA) layers with
manifold-constrained hyper-connections (mHC). The model README
(`../README.md`) has the usage, the tests and the validation report.

## Supported inputs

| Modality | Status |
|----------|--------|
| Text | Supported |
| Image | Not supported. The model does not load `model.visual.*` |
| Video | Not supported |

The factory class does not declare a multimodal interface, so vLLM serves the
model as a text-only model. vLLM 0.32 ships its own
`Glm5NextForConditionalGeneration`, which takes images and video; with this
folder installed, the Neuron class replaces it. The checkpoint also has a
multi-token-prediction layer (layer 45); the model does not load it.

## Architecture

| Parameter | Value |
|-----------|-------|
| num_hidden_layers | 45 |
| hidden_size | 4096 |
| Layer pattern | 3 KDA layers, then 1 MLA layer (MLA at layers 3, 7, ..., 43) |
| KDA mixer | 64 heads of dim 128, short causal conv of kernel 4 on q, k and v, per-channel forget gate with a lower bound of -5, sigmoid update gate, sigmoid-gated RMSNorm on the output |
| Recurrent state of a KDA layer | conv state (model dtype), KDA state (FP32) |
| MLA | 64 heads, q_lora_rank 1536, kv_lora_rank 512, key and value head dim 256, no positional encoding |
| Sparse-attention indexer | `index_topk` 2048 with 4-token key pools. Not run: see below |
| MLP | Dense SwiGLU (intermediate 12288) in layers 0 to 2; MoE in layers 3 to 44: 288 experts, top-8 sigmoid routing with a correction bias, renormalized and scaled by 2.5, expert intermediate 2048, one shared expert of 2048; SwiGLU inputs clamped at 10 |
| mHC | 4 residual streams. Each site (attention and MLP) collapses the streams with learned weights, and mixes them with a Sinkhorn-normalized 4 x 4 matrix (20 iterations). The final collapse is the stream mean |
| vocab_size | 154880, untied LM head |
| Weights | FP8 E4M3 with 128 x 128 block scales for the MLA projections (except `kv_b_proj`), the dense MLPs, the shared experts and the routed experts; BF16 and FP32 for the other tensors (about 328 GB with the vision tower and the MTP layer) |

The indexer selects `index_topk` keys for each query from pools of 4 keys and
the pool tail. With at most `index_topk` tokens of context it selects every
causal key, and MLA is equal to dense causal attention. The model therefore
runs dense causal attention, does not load the indexer weights, and the
factory refuses a `max_model_len` above `index_topk`.

## Numerics

The model follows the HF reference in BF16. The residual streams, the
projections and the block outputs are BF16. The norms, the mHC weights, the
router, the KDA gates and recurrence, and the attention softmax compute in
FP32, as the HF code does. The conv weight, `A_log`, `dt_bias` and the router
correction bias are FP32 parameters (the HF model keeps these modules in
FP32); the other parameters are BF16. A tensor-parallel partial sum adds in
FP32 and rounds to BF16 once.

The loader dequantizes each FP8 block with its scale to BF16 once, at load
time. The forward pass has no FP8 operation.

## Recurrent state and KV cache

vLLM marks the model as hybrid (`is_hybrid`), and vLLM Neuron serves a hybrid
model on Model Runner V2, which keeps the recurrent state in its own cache.

- `get_kv_spec` returns a key-only `LayerSpec` for each MLA layer (one
  512-wide BF16 latent vector per token, the same on each rank) and a
  `RecurrentLayerSpec` for each KDA layer, with two states per rank: `conv`
  `[3 * 128 * 64 / TP, 3]` in BF16 and `recurrent` `[64 / TP, 128, 128]` in
  FP32 (`config.kda_state_layout`). At TP 64 a state page is 2,304 + 65,536 =
  67,840 bytes. The factory gives the platform the same geometry
  (`get_mamba_specs_from_config`), and the platform sets the KV block size so
  that an attention page holds one state page.
- `bind_kv_cache` binds the latent caches of the MLA layers and prepares the
  state pages of the KDA layers with `prepare_mamba_state_cache_access`.
- Each KDA step reads the state page of each request with
  `read_mamba_state_pages` (`recurrent_state_read_page_ids`; a cold request
  reads zeros) and writes the new state with `write_mamba_state_pages`
  (`recurrent_state_write_page_ids`; the null page 0 is not written).
- The MLA layers write the latent cache through `paged_slot_indices` from
  `vllm_neuron.model.kv_cache`, so a padding slot (-1) goes to the null
  block. They read the latents of the context one slot at a time from the
  block table, mask the null block and the sentinel entries, expand them to
  keys and values with `kv_b_proj`, and attend with a causal mask.
- Real tokens are the tokens with a KV slot in a real block of the MLA group
  (`slot_mapping >= block_size`). A pad token gets zero KDA gates and zero
  keys and values, so it does not change the state, and a pad decode row
  keeps its state.
- The prefill of a request is padded to the prefill bucket and runs the
  chunked KDA form (64-token chunks); a decode step runs the one-token
  recurrence. The new conv state is the last 3 real inputs of the request.
- Prefix caching (`mamba_cache_mode="align"`) and speculative decoding are not
  supported: the KDA layers do not save intermediate state checkpoints.

## Parallelism

- TP only. Each rank keeps whole KDA heads (the q, k, v, gate and output
  projections, the convolution and the per-head parameters) and whole MLA
  query heads (`q_b_proj`, the key and value rows of `kv_b_proj`, the
  columns of `o_proj`). `f_a_proj`, `g_a_proj`, `q_a_proj` and
  `kv_a_proj_with_mqa` are replicated. The KDA and MLA output projections are
  row-parallel with an FP32 all-reduce.
- MoE: the routed experts form `gcd(TP, 288)` groups; each rank keeps the
  experts of its group and a slice of their intermediate dim. At TP 64: 32
  groups of 9 experts, and each of the 2 ranks of a group keeps 1,024 of the
  2,048 intermediate rows. Each rank runs its experts on all tokens and
  weights them with the router output of those experts; the routed and
  shared-expert partial sums share one FP32 all-reduce. The router runs on
  each rank in FP32. Expert parallelism (`--enable-expert-parallel`) is
  refused.
- The embedding and the LM head are sharded on the vocabulary.
- The TP degree must divide the 64 MLA heads, the 64 KDA heads, the
  vocabulary, the dense MLP and shared-expert intermediate dims, and the
  expert intermediate dim among the ranks of a group. Other degrees raise a
  `ValueError`.

## Kernels

The model code calls no NKI kernel: the KDA and MLA mixers, the MLPs, the
MoE and the hyper-connections run PyTorch operations, which the Neuron
compiler lowers. The embedding, the LM head and the sampler are the
`vllm_neuron.nn` modules of the plugin. On CPU the same code runs eagerly.

## Files

| File | Content |
|------|---------|
| `config.py` | `Glm5NextConfig` (the dataclass of the model, read from the `text_config` of the HF config) and the KDA state layout |
| `factory.py` | Config and engine checks, the TP check, the vLLM hybrid interface, model selection |
| `model.py` | FP8 dequantizing loaders, KDA, MLA, MLP, MoE, mHC, decoder, LM head, KV and state declaration, weight loading |
| `plugin.py` | `vllm.general_plugins` entry point: registers the architecture |

## Feature status

| Feature | Status |
|---------|--------|
| Text generation, BF16, TP 64, LNC 2, two short prompts with 16 generated tokens, batch 1 and 4, model length 2,048 | `test/integration/test_model.py` (device results pending) |
| FP32 equivalence with the HF `Glm5NextTextModel` (two requests prefilled in one step each, decode with a pad row) at TP 1, TP 2 and TP 4 | `test/unit/test_model_cpu.py` (CPU) |
| BF16 at TP 2 within 5x the HF BF16 error | `test/unit/test_model_cpu.py` (CPU) |
| vLLM engine on Model Runner V2, TP 2, batch 1 and 2 | `test/unit/test_tiny_e2e.py` (CPU) |
| KDA chunked and one-token forms, short conv, mHC, gated norm, router against the HF functions | `test/unit/test_components.py` (CPU) |
| FP8 block dequantization and the TP 4 weight shards | `test/unit/test_loading.py` (CPU) |
| Longer prompts, up to the 2,048-token model length | Untested for accuracy |
| Model lengths above `index_topk` (2,048) | Not supported (refused) |
| Prefix caching, segmented prefill, speculative decoding (including the MTP layer) | Not supported (refused) |
| Expert parallelism, quantization in `neuron_config`, FP8 KV cache, other recurrent state dtypes | Not supported (refused) |
| Images and video | Not supported |
