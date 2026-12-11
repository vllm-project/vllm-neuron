# AliceAI: architecture and feature status

This card describes the implementation in this folder and the tests under
`../test/` that cover it.

## Architecture

`AliceAIForCausalLM` is the layout of `yandex/AliceAI-Foundation-80B-A3B-Base`
(pinned revision `6feae06f7971c4e3c739c9630f3d22a058030643`): 48 layers,
hidden size 2,048, a vocabulary of 129,024 and a separate LM head. Layer `i`
has a gated full attention mixer when `(i + 1) % 4 == 0` (12 layers); the
other 36 have a Kimi Delta Attention (KDA) mixer (`layer_types`). The layers
form blocks of 4 (`block_attn_res_block_size`). Each layer is:

```text
x = RMSNorm_zc(mix(completed blocks, partial block))   # layer 0: the embeddings
partial = partial + mixer(x)
x = RMSNorm_zc(mix(completed blocks, partial))
partial = partial + MoE(x)
```

- **Block attention residual.** `mix` stacks the embeddings, the output of
  each completed block and the partial sum of the current block, normalizes
  each with an RMSNorm, scores each with a learned `[1, 2048]` query, and
  takes the softmax over depth as the weights of a sum. After the last layer,
  the same mix and a final zero-centered RMSNorm feed the LM head.
- **Zero-centered RMSNorm** (`RMSNorm_zc`) scales by `1 + weight`.
- **Gated full attention.** 16 query heads and 2 KV heads of 256. `q_proj`
  gives a query and an output gate for each head. Q and K get a zero-centered
  RMSNorm, then a rotate-half RoPE on their first 64 dims (`partial_rotary_factor`
  0.25, `rope_theta` 1,000,000). The attention output is multiplied by
  `sigmoid(gate)` before `o_proj`.
- **KDA.** 32 heads with 128-wide keys and values. Q, K and V each get a
  depthwise causal conv of 4 taps and SiLU. Q and K are L2-normalized (Q also
  scaled by `128^-0.5`). The per-key-dim decay is
  `g = -exp(a_log_bias) * softplus(f_b(f_a(x)) + dt_bias)` and the write
  strength is `beta = sigmoid(b_proj(x))`. The delta rule
  `S = exp(g) * S; S = S + k (beta (v - k^T S))^T; o = q^T S` runs over a
  `128 x 128` FP32 state per head. An RMSNorm over each head output and a
  `sigmoid(g_b(g_a(x)))` gate precede `o_proj`.
- **MoE.** A sigmoid router over 512 experts. The top 10 are selected by
  score plus `e_score_correction_bias`, and their scores (without the bias)
  are normalized to sum to 1. SiLU-gated experts with an intermediate size of
  512. A SiLU-gated shared expert (intermediate size 512) runs on every token
  with a `sigmoid(shared_expert_gate(x))` gate, and its output is added.

| File | Contents |
| --- | --- |
| `config.py` | `AliceAIConfig` dataclass and `from_configs`, which accepts a `PretrainedConfig`, a `config.json` path or a dict; `rank_geometry`, the heads and experts of one rank; and `kda_state_geometry`, the recurrent state page of one KDA layer on one rank. |
| `factory.py` | The `AliceAIForCausalLM` factory that vLLM resolves. It declares the hybrid interface (`is_hybrid`, `has_inner_state`, `get_mamba_specs_from_config`), validates the configs, the engine settings and the TP size, and builds the implementation. |
| `model.py` | The per-rank checkpoint transforms, the shared numerics (norms, the depth mix, RoPE, the causal conv, the chunked and the token KDA, the MoE partials), the attention, the KDA mixer, the MoE block, the decoder layer, the backbone, and the `AliceAIForCausalLM` with `forward`, `get_kv_spec`, `bind_kv_cache`, `checkpoint_mappings` and `load_weights`. |
| `plugin.py` | The `vllm.general_plugins` entry point that registers the factory with vLLM in every process. |

### Recurrent state

The model runs on Model Runner V2, which vLLM Neuron 0.32 selects for a hybrid
model. `get_kv_spec` declares a K/V cache (`LayerSpec`, one KV head of 256 on
each rank at TP 16) for each attention layer and a recurrent state
(`RecurrentLayerSpec`, `GDN_ATTN`) for each KDA layer. The state of one rank
is two FP32 tensors: the conv history `[3, channels]` (the last 3 inputs of the
fused q, k and v channels; 768 channels at TP 16) and the delta-rule state
`[heads, 128, 128]` (2 heads at TP 16), 140,288 bytes per page at TP 16. The
conv inputs are BF16 values, so their FP32 storage is exact.

- The runner keeps one state page for each request and gives each KDA layer
  the read page, the write page and the cold flag of each request row
  (`read_mamba_state_pages`, `write_mamba_state_pages` from
  `vllm_neuron.functional.recurrent_state`). A cold row (a new request) and an
  invalid page read zeros. A pad row writes the null page, and that write is
  dropped.
- `get_mamba_specs_from_config` of the factory declares the same state page.
  The platform sizes the attention block from it, so that one attention page
  holds one state page: 160 tokens at TP 16.
- A prefill step has one request. A token is real when its KV slot is outside
  the null block. A pad token gets `g = 0` and `beta = 0`, so it leaves the
  state unchanged, and the new conv history is the last 3 inputs up to the
  last real token.
- The prefill runs the chunked form of the delta rule (64-token chunks, a
  log-depth inverse of the triangular system of each chunk); decode runs one
  recurrence step for each row. Both give the token recurrence of the HF model.
- The attention of a step writes the new K/V and then reads the whole cached
  context of each request row from the paged KV cache, and each KDA layer
  continues from the state page of the step before.
- A prompt prefills in one step: without segmented prefill, Model Runner V2
  stops on a prefill step that follows an earlier chunk of the same prompt,
  so the factory refuses a `max_num_batched_tokens` below `max_model_len`.
  Each KDA layer writes only the final state of a step, so the factory also
  refuses prefix caching and speculative decoding.

### Parallelism

| Component | Sharding at TP 16 |
| --- | --- |
| Full attention | 1 query head on each rank, with a copy of its KV head (query heads 0-7 use KV head 0, 8-15 use KV head 1); `o_proj` row-parallel. |
| KDA | 2 heads (768 conv channels) on each rank; `f_a`, `g_a` and the output norm on every rank; `o_proj` row-parallel. |
| MoE | 32 of the 512 experts on each rank, each for all tokens; the router and the correction bias on every rank. |
| Shared expert | Intermediate size split (32 on each rank); the shared expert gate on every rank. |
| Embedding and LM head | Vocabulary split (8,064 rows on each rank). |

Every rank holds the full hidden state of each token; there is no sequence
parallelism. Each mixer gives an FP32 partial output, and the MoE gives the
routed and the shared partial sums in FP32. One FP32 all-reduce sums the
partials of each sublayer, and the sum is rounded to BF16 once. The global
index of the local experts uses the rank tensor, so all ranks trace one graph.
vLLM needs a TP size that divides the 16 query heads; the model refuses a TP
size that does not divide the KDA heads, the experts, the shared expert and
the vocabulary.

### Kernels and numerics

Every operation is a torch operation; the folder has no NKI kernel. The
attention head dim (256) is larger than the 128 limit of the fused attention
kernels of the plugin. The attention computes FP32 scores and softmax over the
paged context with a causal mask, and a BF16 product with the values. The MoE
runs each local expert on every token in one batched matmul, and an
unselected expert gets a zero routing weight.

The weights and the activations are BF16, as in the HF reference loaded in
BF16. FP32 is used where the HF reference uses it: the RMSNorm statistics, the
depth-mix scores and softmax, the attention scores and softmax, the router
sigmoid and top-k, the L2 norms, gates and state of KDA. The conv sums its taps
in FP32, rounds to BF16, and the SiLU runs in BF16. Each weighted expert output
is rounded to BF16, as in HF, and the experts are summed in FP32. The routed
sum, the shared expert output, its gated value and the MoE output are rounded
to BF16 in the order of HF.

## Feature status

"Covered by" names a test in `../test/` that runs the feature. The README's
validation report has the results on vLLM Neuron 0.32.0.1.3.0.

| Feature | Status |
| --- | --- |
| Registration through the plugin entry point | Covered by `test/unit/test_loading.py` (`test_registration_contract`). |
| Config parsing and the factory checks | Covered by `test/unit/test_loading.py` (the pinned `config.json`, the HF config class of the tiny checkpoint and the refused settings). |
| TP sizes and the per-rank geometry | Covered by `test/unit/test_loading.py`: TP 1, 2, 4, 8 and 16 accepted, TP 3, 32 and 64 refused, and the heads, KV head copy and experts of each rank at TP 16. |
| K/V cache and recurrent state declaration and binding | Covered by `test/unit/test_loading.py` (`test_kv_spec_and_state_binding`, TP 16 on the meta device). |
| Checkpoint mappings and the loaders | Covered by `test/unit/test_loading.py`: every tensor of the pinned layout and its TP 16 parameter shape, and the TP 2 shards of every loader. |
| `load_weights` | Covered by `test/unit/test_loading.py` (`test_full_model_load`, TP 2 on CPU), and run by the model runner in `test/unit/test_tiny_e2e.py`. |
| Causal conv and chunked KDA | Covered on CPU by `test/unit/test_components.py` (against `conv1d` and the token recurrence). |
| Full attention, KDA and MoE at TP 1 and TP 2 | Covered on CPU by `test/unit/test_components.py` (FP32, against the reference, through the paged KV cache and the state pages, with a prefill split over two steps, two decode rows next to a pad row and pad slots). |
| Full prefill, decode and the logits | Covered on CPU by `test/unit/test_components.py` (TP 1, FP32) and `test/unit/test_tiny_e2e.py` (TP 2, Model Runner V2, BF16), and on device by `test/integration/test_model.py` (TP 16 and LNC 2, model length 256, two short prompts with 16 decoded tokens each, batch 1 and batch 4). |
| Prompts longer than the two short prompts | Untested for accuracy on device, up to the 256-token model length. The long-prompt serve smoke (a 106-token prompt and 64 generated tokens) checks only the token counts. |
| Model lengths other than 256 | Untested. The checkpoint config allows 262,144 positions. The tests keep 256 tokens to bound the compile time of the one prefill graph, whose KDA chunk loop unrolls one step per 64 tokens. |
| Full-vocabulary logprobs (`max_logprobs=-1`, `raw_logits`) and greedy on-device sampling | Covered on CPU by `test/unit/test_tiny_e2e.py`, and used on device by `test/integration/test_model.py`. |
| Prefix caching, speculative decoding, chunked and segmented prefill | Not supported. The factory refuses them. The multi-token prediction head (`mtp.*`) is not loaded. |
| Prompt embeddings | Untested. |
| LoRA | Not supported. |
| Non-greedy on-device sampling | Untested. |
| Quantization, FP8 KV cache, a serving dtype other than BF16 | Not supported. The factory refuses them. |
| Tied embeddings, other layer types, other router or activation functions | Not supported. The factory refuses them. |
| Data parallelism | Not implemented. |
| Trn3 | Not tested. |

## Configurations the factory rejects

`_validate_config` raises `ValueError` for a checkpoint dtype other than BF16
(a config without a dtype, as the pinned one, is accepted), a
`quantization_config`, a `neuron_config` quantization other than `bf16`,
`tie_word_embeddings=True`, a `layer_types` list whose length is not
`num_hidden_layers`, layer types other than `linear_attention` and
`full_attention`, a model without both layer types, different KDA key and
value head counts, a `router_score_function` other than `sigmoid`, a
`hidden_act` other than `silu`, and an odd rotary dimension.
`_validate_engine_config` raises `ValueError` for a KV cache dtype other than
`auto` and `bfloat16`, prefix caching, `kv_segment_size_buckets`, a speculative
config, a serving dtype other than bfloat16, a `max_num_batched_tokens` below
`max_model_len`, and a TP size that does not divide the sharded sizes
(`check_tp_size`, see Parallelism).
