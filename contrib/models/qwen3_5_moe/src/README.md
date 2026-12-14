# Qwen3.5 MoE text model (Qwen3.5-35B-A3B)

BF16 Neuron implementation of the text model of `Qwen/Qwen3.5-35B-A3B`
(`Qwen3_5MoeForConditionalGeneration`). The `text_config` of the checkpoint
is a `qwen3_5_moe_text` config: a hybrid MoE decoder of gated-delta-net (GDN)
linear-attention layers and gated full-attention layers. The model README
(`../README.md`) has the usage, the tests and the validation report.

## Supported inputs

| Modality | Status |
|----------|--------|
| Text | Supported |
| Image | Not supported. The model does not load `model.visual.*` |
| Video | Not supported |

The factory class does not declare a multimodal interface, so vLLM serves the
model as a text-only model. vLLM 0.32 ships its own
`Qwen3_5MoeForConditionalGeneration`, which takes images and video; with this
folder installed, the Neuron class replaces it. The checkpoint also has a
multi-token-prediction head (`mtp.*`); the model does not load it.

## Architecture

| Parameter | Value |
|-----------|-------|
| num_hidden_layers | 40 |
| hidden_size | 2048 |
| Layer pattern | 3 GDN layers, then 1 full-attention layer (full attention at layers 3, 7, ..., 39) |
| Full attention | 16 query heads, 2 KV heads, head_dim 256, QK-norm, partial RoPE on 64 of 256 dims (theta 1e7), sigmoid output gate |
| GDN mixer | 16 key heads, 32 value heads, head dim 128, causal conv kernel 4, gated RMSNorm on the output |
| Recurrent state of a GDN layer | conv state (model dtype), delta-rule state (fp32) |
| MoE | 256 experts, top-8 (softmax, then renormalized), expert intermediate 512, sigmoid-gated shared expert of 512 |
| Norms | RMSNorm that scales by `1 + weight`, except the GDN output norm |
| vocab_size | 248320, untied LM head |
| Weights | BF16, with `A_log` and the GDN output norm weight in fp32 (about 72 GB with the vision tower and the MTP head) |

The checkpoint declares M-RoPE (`mrope_section` [11, 11, 10], interleaved).
For text tokens the three position components are equal, so the model applies
1-D RoPE to the 64 rotary dims.

## Recurrent state and KV cache

vLLM marks the model as hybrid (`is_hybrid`), and vLLM Neuron serves a hybrid
model on Model Runner V2, which keeps the recurrent state in its own cache.

- `get_kv_spec` returns a `LayerSpec` for each attention layer and a
  `RecurrentLayerSpec` for each GDN layer, with two states per rank:
  `conv` `[conv_dim / TP, 3]` in BF16 and `ssm` `[32 / TP, 128, 128]` in fp32
  (`config.gdn_state_layout`). At TP 16 a state page is 3,072 + 131,072 =
  134,144 bytes. The factory gives the platform the same geometry
  (`get_mamba_specs_from_config`), and the platform sets the KV block size so
  that an attention page holds one state page.
- `bind_kv_cache` binds the K/V caches of the attention layers and prepares
  the state pages of the GDN layers with `prepare_mamba_state_cache_access`.
- Each GDN step reads the state page of each request with
  `read_mamba_state_pages` (`recurrent_state_read_page_ids`; a cold request
  reads zeros) and writes the new state with `write_mamba_state_pages`
  (`recurrent_state_write_page_ids`; the null page 0 is not written).
- The attention layers write the KV cache through `paged_slot_indices` from
  `vllm_neuron.model.kv_cache`, so a padding slot (-1) goes to the null block.
- Real tokens are the tokens with a KV slot in a real block of the attention
  group (`slot_mapping > 0`). A pad token gets zero GDN gates, so it does not
  change the state, and a pad decode row keeps its state.
- The prefill of a request is padded to the prefill bucket. The new conv
  state is the last 3 real inputs of the request.
- Prefix caching (`mamba_cache_mode="align"`) and speculative decoding are not
  supported: the GDN layers do not save intermediate state checkpoints.

## Parallelism

- TP: query heads and GDN key and value heads are sharded; the 2 KV heads are
  replicated when TP > 2. The attention o_proj and the GDN out_proj are
  row-parallel with an all-reduce. The embedding and the LM head are sharded
  on the vocabulary.
- EP inside the TP group (`--enable-expert-parallel`): at TP 16, EP 16 gives
  each rank 16 experts with the full intermediate dim of 512. The router and
  the shared-expert gate are replicated; the shared expert is sharded on its
  intermediate dim. The routed and shared partial sums share one fp32
  all-reduce.
- The TP degree must divide the 16 attention heads, the 16 GDN key heads, the
  32 GDN value heads, the expert and shared-expert intermediate dims and the
  vocabulary, and be a divisor or a multiple of the 2 KV heads. Other degrees
  raise a `ValueError`.

## Kernels

| Layer | Prefill | Decode |
|-------|---------|--------|
| Full attention (head_dim 256) | `NF.qkv_proj` (q, gate, k, v), torch path of `NF.flash_attention` over the paged context with per-query bounds, `NF.o_proj` | the same |
| GDN mixer | `NF.qkv_proj` (qkv, z, b, a), `gdn_conv1d`, `gdn_prefill` (gdn_cte), `NF.o_proj` | `NF.qkv_proj`, `gdn_conv1d`, `gdn_decode` (gdn_tkg, which also does the L2 norm, the gates and the gated RMSNorm), `NF.o_proj` |
| MoE routed experts (EP) | `NF.router`, `NF.build_blockwise_mapping`, `NF.moe_cte` | `NF.moe_block_tkg` (post-attention norm, router and experts in one kernel), for up to 128 tokens |
| MoE shared expert | `NF.mlp`, and `NF.qkv_proj` for the sigmoid gate | the same |

- The GDN functions come from `vllm_neuron.functional.gated_delta_net`. Each
  has a reject-reason check; a shape or dtype that the kernel does not take
  runs the torch implementation of the same math (`chunked_gated_delta_rule`,
  `recurrent_gated_delta_rule` and a depthwise conv in fp32).
- The attention_cte wrapper of vLLM Neuron 0.32 takes head dims up to 128, so
  full attention runs the torch path of `NF.flash_attention`. The config
  refuses a head_dim of 128 or less: a decode step would then take the
  kernel, which reads the per-query bounds in tiles of 128 query rows.
- The MoE kernels need an expert intermediate dim per rank that is a multiple
  of 128. Without EP, TP 16 gives 32, and the routed experts run a dense torch
  path. A decode step with more than 128 tokens uses the prefill MoE path.
- The vLLM Neuron 0.32 wrappers run `moe_cte` (shard_on_block) and
  `moe_block_tkg` with BF16 weights only at LNC 2. At LNC 1, the tested
  setup, each wrapper logs a `[lnc1-fallback]` warning and runs its torch
  implementation of the same math.
- With `skip_router_logits`, `moe_block_tkg` returns the `[T, H]` output
  alone; the decode MoE uses it as returned, one row per token.
- The fused GDN input projection and the shared-expert gate weight have zero
  columns up to a multiple of 128; the model drops their outputs.
- The decode router of `moe_block_tkg` runs in fp32, as the prefill router
  does.
- On CPU each layer runs its torch path. With `NKI_SIMULATOR=1` in CPU mode,
  the NKI kernels that accept the shapes run in the simulator.

## Files

| File | Content |
|------|---------|
| `config.py` | `Qwen35MoeConfig` (the dataclass of the model, read from the `text_config` of the HF config) and the GDN state layout |
| `factory.py` | Config and engine checks, the vLLM hybrid interface, model selection |
| `model.py` | Attention, GDN, MoE, decoder, LM head, KV and state declaration, weight loading |
| `plugin.py` | `vllm.general_plugins` entry point: registers the architecture |

## Feature status

| Feature | Status |
|---------|--------|
| Text generation, BF16, TP 16 with EP 16, LNC 1, two short prompts (6 and 11 tokens) with 16 generated tokens, batch 1 and 4, model length 2,048 | `test/integration/test_model.py`, passed on vLLM Neuron 0.32.0.1.3.0 on `trn2.48xlarge` (on the aggregate score, with prompt 2 outside the two-way bounds; see the validation report) |
| Serving through `vllm serve`: three short prompts one at a time and in one request, and a 1,456-token prompt with 512 generated tokens (1,968 positions) | `vllm serve` smoke and long-prompt smoke on vLLM Neuron 0.32.0.1.3.0 (outputs and token counts only, no reference check) |
| NKI MoE kernels (`moe_cte`, `moe_block_tkg`) on device | Untested: at LNC 1 the vLLM Neuron 0.32 wrappers run their torch implementation for BF16 weights |
| FP32 equivalence with HF `Qwen3_5MoeForCausalLM` (prefill in one step and in two chunks, decode with a pad row) at TP 1, TP 2, TP 2 with EP 2 | `test/unit/test_model_cpu.py` (CPU) |
| FP32 equivalence on the MoE kernel paths (`moe_cte`, `moe_block_tkg`) at TP 2 with EP 2, batch 1 and 4 | `test/unit/test_model_cpu.py` (CPU) |
| BF16 NKI kernels in the simulator and the torch paths at TP 2 | `test/unit/test_model_cpu.py` (CPU) |
| vLLM engine on Model Runner V2, TP 2 with and without EP, batch 2 | `test/unit/test_tiny_e2e.py` (CPU) |
| Logit accuracy beyond 27 positions, and model lengths above 2,048 (the config allows 262,144 positions) | Untested |
| Chunked prefill with segmented prefill | Untested on Neuron and through vLLM; the model-level state hand-off between two prefill chunks runs in `test_model_cpu.py` |
| Prefix caching, speculative decoding (including the MTP head) | Not supported (refused) |
| Quantized checkpoints, FP8 KV cache, other recurrent state dtypes | Not supported (refused) |
| Images and video | Not supported |
| Dense Qwen3.5 checkpoints (`Qwen3_5ForConditionalGeneration`, `qwen3_5_text`) | Not supported (another architecture; the factory refuses a `qwen3_5_text` text config) |
