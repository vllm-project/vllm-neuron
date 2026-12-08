# Qwen3.6-35B-A3B text model (`Qwen3_5MoeForConditionalGeneration`)

The text decoder of `Qwen/Qwen3.6-35B-A3B-FP8` on the native Neuron backend
of vLLM Neuron 0.32.0.1.3.0. The tests pin revision
`c653bba46dfa06e9658dcc0b0dc87fe4685f14a2`.

| File | Contents |
|---|---|
| `config.py` | `Qwen36MoeConfig`: reads `text_config` and the FP8 block size of the quantization config, and refuses another quantization method |
| `factory.py` | `Qwen36MoeForConditionalGeneration`, the registered class: the model and engine checks, then the model build |
| `model.py` | The decoder (`Qwen36Model`), the LM head and the sampler (`Qwen36MoeForCausalLM`), the KV cache spec, the linear-attention state and the weight mappings |
| `attention.py` | The gated full attention |
| `linear_attention.py` | The Gated DeltaNet linear attention and its state |
| `moe.py` | The sparse MoE block with the shared expert |
| `layers.py` | The PyTorch building blocks (the CPU path of each module) |
| `weights.py` | The FP8 block-scale weight loaders |
| `attention_cte.py` | Prefill attention with the nkilib `attention_cte` kernel at head dimension 256 (see "Adapted plugin code") |
| `router.py` | The MoE router with the nkilib `router_topk` kernel enabled (see "Adapted plugin code") |
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point |

## Architecture

| Item | Value (Qwen3.6-35B-A3B text decoder) |
|---|---|
| Registry name | `Qwen3_5MoeForConditionalGeneration` |
| Decoder layers | 40: 10 gated full-attention layers (3, 7, ..., 39) and 30 Gated DeltaNet layers |
| Hidden size | 2048 |
| Full attention | 16 Q heads, 2 KV heads, head dimension 256. `q_proj` gives a query and an output gate for each head; the output is `attention * sigmoid(gate)` before `o_proj`. Per-head q and k RMSNorm. Partial RoPE on the first 64 dims (theta 10,000,000) |
| Linear attention | 16 key heads and 32 value heads of dimension 128. A causal depthwise convolution (kernel 4) and SiLU, an l2 norm of q and k, the gated delta rule (chunked in prefill, one recurrent step in decode), a gated RMSNorm with `z`, then `out_proj` |
| MoE | 256 experts, top 8 with a softmax over all experts and a renormalization, SiLU-gated, intermediate size 512; one shared expert (intermediate size 512) scaled by `sigmoid(shared_expert_gate(x))` |
| Normalization | RMSNorm with the `(1 + weight)` scale, eps 1e-6 |
| Vocabulary | 248,320; the LM head is separate from the embedding |
| Positions | 1-D. The checkpoint declares interleaved M-RoPE; for text input every M-RoPE axis has the same position, which gives the 1-D rotation |
| Weights | FP8 e4m3 with one scale for each 128 x 128 block on the attention, linear-attention and expert projections; BF16 elsewhere. The model dequantizes them to BF16 at load time and computes in BF16 |

Not implemented: the vision tower (`model.visual.*`) and the multi-token
prediction head (`mtp.*`). The loader does not read their tensors.

### Numerics

- The residual stream between the decoder layers is FP32. Each mixer and each
  MoE block gives an FP32 partial output, so the TP all-reduce and
  reduce-scatter add the rank partials in FP32.
- The router weight is FP32 and the router computes its logits, the softmax,
  the top 8 and the renormalization in FP32 from the FP32 normed input. A BF16
  logit can change the top-8 selection of a token near a selection boundary.
- The prefill delta rule runs in FP32 (`gdn_cte` with FP32 inputs). The
  recurrent state is FP32; the conv state is BF16.

### RoPE in kernel order

The fused RoPE of `NF.qkv_proj` (prefill) and of `NF.attention_decode`
(decode) rotates the dim pairs (i, i + 128) of a 256-dim head. The checkpoint
rotates the pairs (i, i + 32) of the first 64 dims. The loader therefore reads
the q rows, the k rows and the q and k norm weights of each head in a kernel
order (`rope_head_ranges` in `layers.py`) that puts the 64 rotated dims at the
start of each half of the head, and `rope_cos_sin` gives cos 1 and sin 0 for
the other dims. The order is the same for q and k, so the attention scores do
not change, and V keeps its order. The K cache holds K in the kernel order.

## Parallelism

- Tensor parallelism: the factory accepts TP 1, 2, 4, 8 and 16. Each module
  also checks that TP divides its heads and the 256 experts, and the model
  that it divides the vocabulary. The integration test runs TP 16 at LNC 2;
  the CPU tests run TP 2 with a tiny model.
- At TP 16 a rank holds 1 query head and 1 KV head (each KV head is
  replicated on 8 ranks), 1 key head and 2 value heads of the linear
  attention, and 16 complete experts (`16r` to `16r + 15` on rank `r`).
- The experts are split over the TP group (expert parallelism over the same
  ranks, without `--enable-expert-parallel`). Each rank runs its experts on all
  tokens; the combine weight of an expert that a token did not select is 0.
- Each rank holds the full shared expert. Prefill runs it on the
  sequence-parallel slice of the rank, decode on all tokens, and the module
  adds it after the TP collective.
- Prefill: all-gather (sequence parallel) before each mixer and each MoE
  block, reduce-scatter after. Decode: all-reduce after each.
- Pipeline parallelism is not supported; the factory refuses it.

## KV cache and linear-attention state

- `get_kv_spec` declares the 10 full-attention layers only. vLLM sees a text
  model with an attention KV cache; the factory does not declare vLLM's hybrid
  interface.
- The model owns the linear-attention state: for each Gated DeltaNet layer, a
  conv state of the last 3 conv inputs and an FP32 recurrent state
  `[value heads, 128, 128]`, with one row for each KV block plus one scratch
  row. A request uses the row of the first block of its block table, so a
  block must belong to one request only: the factory refuses prefix caching.
- One row is 4,024,320 bytes on each rank at TP 16, so the state needs about
  1.9 GiB on each rank for 512 KV blocks. `bind_kv_cache` allocates the state
  and refuses more than 8 GiB. vLLM sizes the KV cache without this state, so
  set the KV block count with `--num-gpu-blocks-override` (512 in the tested
  setup).
- A KV write maps a padding slot (-1) to the null block through
  `paged_slot_indices`.
- A prefill step that continues a request (chunked prefill) attends to the
  cached K and V of the earlier steps and continues the saved conv and
  recurrent state. The CPU tests run it; the device test does not.

## Kernel paths

On Neuron, the main paths use NKI kernels. Each module takes its PyTorch path
when the kernel predicate is False, for example on CPU.

| Component | Prefill | Decode |
|---|---|---|
| Full attention projections (qkv with q/k norm and RoPE, gate, o) | `NF.qkv_proj`, `NF.o_proj` | `NF.qkv_proj` (gate), `NF.o_proj` |
| Full attention | nkilib `attention_cte` (`attention_cte.py`) | `NF.attention_decode` (projection, q/k norm, RoPE and paged attention) |
| Linear attention projections (fused in_proj, out_proj) | `NF.qkv_proj`, `NF.o_proj` | `NF.qkv_proj`, `NF.o_proj` |
| Linear attention conv | nkilib `gdn_conv1d_prefill` | nkilib `gdn_conv1d_decode` |
| Gated delta rule | nkilib `gdn_cte` (FP32) | nkilib `gdn_tkg` (with the gated norm, eps 1e-6) |
| Router and shared expert gate | nkilib `router_topk` (`router.py`) | nkilib `router_topk` (`router.py`) |
| Routed experts | `NF.build_blockwise_mapping`, `NF.moe_cte` (shard_on_block) | `NF.moe_tkg` (all experts) |
| Shared expert | `NF.mlp` | `NF.mlp` |

The embedding, the final norm, the LM head and the sampler stay in PyTorch.
The plugin runs the non-MX `moe_cte` kernel at LNC 2 only; at LNC 1 its
predicate is False and the prefill experts run in PyTorch. The tested setup is
LNC 2.

## Adapted plugin code

Two files adapt functions of vLLM Neuron 0.32.0.1.3.0. They call the plugin's
own kernels; only the predicate that selects the kernel differs.

- `attention_cte.py` is adapted from `_can_use_flash_attention_kernel` and the
  kernel branch of `flash_attention` in
  `vllm_neuron/functional/attention/attention_cte.py`. The plugin's predicate
  accepts a head dimension up to 128, so `NF.flash_attention` would run its
  PyTorch path for the 256-dim heads of this model; the nkilib kernel accepts
  up to 512. The copy checks the kernel's limit and calls the plugin's jitted
  kernel with the plugin's arguments.
- `router.py` is adapted from `router` and `_can_use_kernel` in
  `vllm_neuron/functional/moe/router.py`. There the kernel check returns False
  before it tests the constraints (an open compile issue on Trn3), so
  `NF.router` always runs its PyTorch path. The copy tests the same
  constraints and calls the plugin's `_nki_router_impl`. It is tested on Trn2
  only.

## Weight loading

`load_weights` reads the checkpoint format from the tensors: a
`weight_scale_inv` tensor under `model.language_model` selects the FP8
loaders, and a checkpoint without one loads as BF16. The serve command hides
the quantization config from vLLM (`--hf-overrides '{"quantization_config":
{}}'`), so the model does not read the format from the config.

- Each loader reads only the rows and columns of the rank's shard and the
  matching scale blocks, and dequantizes them to BF16 (`weight * scale` in
  FP32, rounded to BF16), as the FP8 dequantization of transformers does. A
  scale that is not one value for each 128 x 128 block raises.
- The full attention fuses the query rows of `q_proj` and `k_proj` (in the
  kernel order) and `v_proj` into one `[H, q + 2 kv]` weight, and reads the
  gate rows of `q_proj` into a separate weight.
- The linear attention fuses `in_proj_qkv`, `in_proj_z`, `in_proj_b` and
  `in_proj_a` (BF16) into one weight, padded with zero columns to a multiple
  of 128.
- The experts of a rank are stacked into `[E_local, H, 2, I]` (gate, up) and
  `[E_local, I, H]` (down), the layout of the MoE kernels. The router weight
  is read as FP32.

## Feature status

| Feature | Status |
|---|---|
| Text generation | Supported. On vLLM Neuron 0.32.0.1.3.0, the integration test validates the logits at TP 16 and LNC 2 on Trn2, and the serve smoke runs `vllm serve` with the same setup. |
| Image and video input | Not supported. The vision tower is not implemented, and the factory does not declare vLLM's multimodal interface, so vLLM serves the checkpoint as a text model. |
| FP8 checkpoint | Supported: dequantized to BF16 at load time. The serve command needs `--hf-overrides '{"quantization_config": {}}'`. The integration test and the serve smoke load the pinned FP8 checkpoint; the CPU tests compare the dequantized weights with transformers and run an FP8 tiny checkpoint end to end. |
| BF16 checkpoint of the architecture | The CPU tests run a BF16 tiny checkpoint end to end. No BF16 checkpoint runs on device. |
| Tensor parallelism | TP 16 in the integration test and the serve smoke; TP 2 in the CPU tests. TP 1, 2, 4 and 8 are accepted and untested on device. |
| Context length | The integration test validates the logits of two short prompts (6 and 11 tokens) and 16 generated tokens each, up to 27 positions, at a 2048-token model length. The long-prompt serve smoke reaches 1,968 positions (1,456 prompt tokens and 512 generated tokens) with no reference check. Logit accuracy at longer contexts and model lengths above 2048 are untested (the config allows 262,144 positions). |
| Prefill | One step per prompt in the integration test and the serve smoke. Chunked prefill runs in the CPU tests only. |
| Batch size | Batch 1 and batch 4 in the integration test (the same prompt in every row); one serve request with three different prompts; a batch of two different prompts in the CPU tests. |
| On-device sampling | Greedy (`all_greedy`) in the tests and the serve command. Other sampling settings are untested. |
| Prefix caching | Not supported: the factory refuses it. |
| Speculative decoding, pipeline parallelism | Not supported: the factory refuses them. |
| FP8 KV cache, LoRA | Not supported: the factory refuses them. |
| LNC | LNC 2 in the integration test and the serve smoke, set with `NEURON_LOGICAL_NC_CONFIG=2` and `"logical_nc_config": 2`. LNC 1 is untested; the prefill experts run in PyTorch at LNC 1. |
