# Qwen3-Next (Qwen3-Coder-Next)

BF16 Neuron implementation of `Qwen3NextForCausalLM`, the architecture of
`Qwen/Qwen3-Coder-Next`: a hybrid MoE decoder of gated-delta-net (GDN)
linear-attention layers and gated full-attention layers. The model README
(`../README.md`) has the usage, the tests and the validation report.

## Architecture

| Parameter | Value |
|-----------|-------|
| num_hidden_layers | 48 |
| hidden_size | 2048 |
| Layer pattern | 3 GDN layers, then 1 full-attention layer (full attention at layers 3, 7, ..., 47) |
| Full attention | 16 query heads, 2 KV heads, head_dim 256, QK-norm, partial RoPE on 64 of 256 dims (theta 5e6), sigmoid output gate |
| GDN mixer | 16 key heads, 32 value heads, head dim 128, causal conv kernel 4, gated RMSNorm on the output |
| Recurrent state of a GDN layer | conv state (model dtype), delta-rule state (fp32) |
| MoE | 512 experts, top-10 (softmax, then renormalized), expert intermediate 512, sigmoid-gated shared expert of 512, in every layer |
| Norms | RMSNorm that scales by `1 + weight`, except the GDN output norm |
| vocab_size | 151936, untied LM head |
| Weights | BF16, about 159 GB |

The checkpoint fuses the GDN input projection per key head:
`in_proj_qkvz` has one `[q | k | v | z]` row group for each key head (`v` and
`z` cover the 2 value heads of that key head) and `in_proj_ba` one `[b | a]`
group. The loader regroups the rows of each rank into `[q | k | v | z | b | a]`,
where `[q | k | v]` is the channel order of `conv1d`. The routed experts are
stored as one `gate_proj`, `up_proj` and `down_proj` tensor for each expert.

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
- Real tokens are the tokens with a KV slot in a real block of the attention
  group (`slot_mapping > 0`). A pad token gets zero GDN gates, so it does not
  change the state, and a pad decode row keeps its state.
- The prefill of a request is padded to the prefill bucket. The new conv
  state is the last 3 real inputs of the request.
- The attention layers write K and V with `index_put_` at the block and
  position that `paged_slot_indices` (`vllm_neuron.model.kv_cache`) gives; a
  pad slot (-1) goes to the null block. Each step reads the whole paged
  context of the request, so a prefill chunk also attends to the tokens of the
  earlier chunks.
- Prefix caching (`mamba_cache_mode="align"`) and speculative decoding are not
  supported: the GDN layers do not save intermediate state checkpoints.

## Parallelism

- TP: query heads and GDN key and value heads are sharded; the 2 KV heads are
  replicated when TP > 2. The attention o_proj and the GDN out_proj are
  row-parallel with an all-reduce. The embedding and the LM head are sharded
  on the vocabulary.
- EP inside the TP group (`--enable-expert-parallel`): at TP 16, EP 16 gives
  each rank 32 experts with the full intermediate dim of 512, and each rank
  reads only the tensors of its own experts. The router and the shared-expert
  gate are replicated; the shared expert is sharded on its intermediate dim.
  The routed and shared partial sums share one fp32 all-reduce.
- The TP degree must divide the 16 attention heads, the 16 GDN key heads, the
  512 experts, the expert and shared-expert intermediate dims and the
  vocabulary, and be a divisor or a multiple of the 2 KV heads. Other degrees
  raise a `ValueError`, so TP 16 is the largest degree.
- At TP 16 with EP 16 a rank holds about 10 GB of BF16 weights.

## Kernels

| Layer | Prefill | Decode |
|-------|---------|--------|
| Full attention (head_dim 256) | `NF.qkv_proj` (q, gate, k, v), torch path of `NF.flash_attention` over the paged context with per-query bounds, `NF.o_proj` | the same |
| GDN mixer | `NF.qkv_proj` (qkv, z, b, a), `gdn_conv1d`, `gdn_prefill` (gdn_cte), `NF.o_proj` | `NF.qkv_proj`, `gdn_conv1d`, `gdn_decode` (gdn_tkg, which also does the L2 norm, the gates and the gated RMSNorm), `NF.o_proj` |
| MoE router | torch (the HF precision) | the same |
| MoE routed experts (EP) | `NF.build_blockwise_mapping`, `NF.moe_cte` | `NF.moe_tkg` (all-expert), for up to 128 tokens |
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
  of 128, and for BF16 weights they need LNC 2: at LNC 1 they run their torch
  paths. Without EP, TP 16 gives an intermediate dim of 32, and the routed
  experts run a dense torch path. A decode step with more than 128 tokens uses
  the prefill MoE path.
- The fused GDN input projection and the shared-expert gate weight have zero
  columns up to a multiple of 128; the model drops their outputs.
- The router follows HF `Qwen3NextTopKRouter`: logits in BF16, softmax over
  the 512 experts, top-10 and renormalization in fp32, and the weights
  rounded to BF16. It runs in torch: the router_topk kernel, which
  `moe_block_tkg` also uses, takes a top-k of at most 8. A decode step runs
  the expert MLPs of all local experts (32 at EP 16) in `moe_tkg`; an expert
  that the router does not select has weight 0.
- On CPU each layer runs its torch path. With `NKI_SIMULATOR=1` in CPU mode,
  the NKI kernels that accept the shapes run in the simulator.

## Files

| File | Content |
|------|---------|
| `config.py` | `Qwen3NextConfig` (the dataclass of the model), the GDN state layout and its `RecurrentLayerSpec` |
| `factory.py` | Config and engine checks, the vLLM hybrid interface, model selection |
| `model.py` | Attention, GDN, MoE, decoder, LM head, KV and state declaration, weight loading |
| `plugin.py` | `vllm.general_plugins` entry point: registers the architecture |

## Feature status

| Feature | Status |
|---------|--------|
| Text generation, BF16, TP 16 with EP 16, LNC 2, two short prompts (6 and 11 tokens) with 16 generated tokens, batch 1 and 4, model length 2,048 | `test/integration/test_model.py` on one `trn2.48xlarge` with vLLM Neuron 0.32.0.1.3.0 (both cases passed) |
| `vllm serve` through the plugin entry point, TP 16 with EP 16, LNC 2, up to 4 sequences | The serve smoke on one `trn2.48xlarge` after `pip install -e`: three short prompts with 32 generated tokens, and one 1,447-token prompt with 512 generated tokens. The outputs are not checked against a reference |
| FP32 equivalence with HF `Qwen3NextForCausalLM` (prefill in one step and in two chunks, decode with a pad row) at TP 1, TP 2, TP 2 with EP 2 | `test/unit/test_model_cpu.py` (CPU) |
| BF16 NKI kernels in the simulator and the torch paths at TP 2 with EP 2 and LNC 2, top-2 and top-10 routing | `test/unit/test_model_cpu.py` (CPU) |
| vLLM engine on Model Runner V2, TP 2 with and without EP, batch 2 | `test/unit/test_tiny_e2e.py` (CPU) |
| Checkpoint layout (the 74,391 tensor names of the pinned checkpoint), the mappings at TP 16 with and without EP | `test/unit/test_loading.py` (CPU) |
| Prompts longer than the two short prompts | Untested for accuracy, up to the 2,048-token model length. The long-prompt serve smoke (1,447 prompt tokens and 512 completion tokens) checks only the token counts |
| Model lengths above 2,048 | Untested (the config allows 262,144 positions) |
| Chunked prefill with segmented prefill | Untested on Neuron and through vLLM; the model-level state hand-off between two prefill chunks runs in `test_model_cpu.py` |
| Prefix caching, speculative decoding | Not supported (refused) |
| Quantized checkpoints (for example `Qwen/Qwen3-Coder-Next-FP8`), FP8 KV cache, other recurrent state dtypes | Not supported (refused) |
| Dense MLP layers (`mlp_only_layers`, `decoder_sparse_step` > 1) | Not supported (refused) |
| LoRA, data parallelism, Trn3 | Not tested |
