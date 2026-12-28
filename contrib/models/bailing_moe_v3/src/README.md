# BailingMoeV3 (Ling 3.0): architecture and feature status

This card describes the implementation in this folder and the tests under
`../test/` that cover it.

## Architecture

`inclusionAI/Ling-3.0-tiny` (`BailingMoeV3ForCausalLM`, HF `model_type`
`bailing_hybrid`) is a text decoder of 24 layers, hidden size 1,536, a
vocabulary of 157,184 and an LM head separate from the token embeddings. The
layers come in groups of four: three Kimi delta attention (KDA) layers, then
one multi-latent attention (MLA) layer, so layers 3, 7, 11, 15, 19 and 23 are
MLA and the other 18 are KDA. Each layer is an RMSNorm, the mixer, a residual
add, a second RMSNorm, the MLP and a residual add. Layer 0 has a dense SiLU-gated
MLP (intermediate size 4,608); layers 1 to 23 have a mixture of experts.

- **MLA layer.** 16 heads. The query goes through a low-rank projection
  (`q_a_proj` to 256, RMSNorm, `q_b_proj`) to 128 no-RoPE and 64 RoPE
  channels for each head. `kv_a_proj_with_mqa` gives a 512-wide latent and a
  64-wide rotary key that all heads share; the RMS-normed latent goes through
  `kv_b_proj` to the 128 no-RoPE key channels and the 128 value channels of
  each head. Default RoPE (theta 6,000,000) on the 64 rotary channels with the
  interleaved weight layout. The attention output of each head is multiplied
  by `sigmoid(g_proj(x))`, one gate per head, before `dense`.
- **KDA layer.** 16 heads of width 128. `q_proj`, `k_proj` and `v_proj` each
  go through a causal depthwise convolution (4 taps) and SiLU. The decay of
  each channel is `-5 * sigmoid(exp(A_log) * (f_proj(x) + dt_bias))`, and the
  update gate of each head is `beta = sigmoid(b_proj(x))`. The gated delta
  rule runs on the L2-normed q and k (query scale `128 ** -0.5`) and keeps a
  `[128, 128]` FP32 state for each head. `rmsnorm(o) * w * sigmoid(g_proj(x))`
  on each head comes before `o_proj`.
- **MoE.** 128 routed experts (intermediate size 512) and one shared expert
  (512). The router scores are `sigmoid` in FP32; the routing adds the expert
  bias, keeps the 4 of 8 expert groups with the largest sum of their two best
  scores and selects the top 8 experts; the weights are the selected scores
  without the bias, renormalized and multiplied by 2.5.

| File | Contents |
| --- | --- |
| `config.py` | `BailingMoeV3Config` dataclass and `from_configs`, which accepts an HF config object, a `config.json` path or a dict; the HF layer-type rule; `check_tp_size`; `kda_state_layout`, the per-rank KDA state of one layer. |
| `factory.py` | The `BailingMoeV3ForCausalLM` factory that vLLM resolves. It declares the hybrid interface (`is_hybrid`, `get_mamba_specs_from_config`), validates the configs and the engine settings, and builds the implementation. |
| `model.py` | The norms, the RoPE, the MLA layer, the KDA layer with the chunked and the recurrent delta rule, the router and the experts, the decoder, and `BailingMoeV3ForCausalLM` with `forward`, `get_kv_spec`, `bind_kv_cache`, `checkpoint_mappings` and `load_weights`. |
| `plugin.py` | The `vllm.general_plugins` entry point that registers the factory with vLLM in every process. |

The folder vendors no plugin code: the cache helpers and the recurrent state
page access come from `vllm_neuron.model.kv_cache` and
`vllm_neuron.functional.recurrent_state` of vLLM Neuron 0.32.0.1.3.0.

### Caches

`get_kv_spec` declares one entry for each layer, in layer order:

- An MLA layer has a key-only `LayerSpec` (`key_only=True`): one 576-wide
  BF16 vector for each token, `[kv_a_layernorm(latent) | rotary key]`, the
  same on each rank. Each read applies `kv_b_proj` to the cached latents. The
  model writes the vector of each token itself; `paged_slot_indices`
  (`vllm_neuron.model.kv_cache`) sends a padding slot (-1, or the null block 0)
  to the null block. A decode step reads the whole blocks of each row and
  zeroes the rows that the query does not see, because such a row can hold the
  bytes of an earlier request or memory that no request wrote.
- A KDA layer has a `RecurrentLayerSpec` with two states
  (`kda_state_layout`): the conv state `[3, 3, heads / TP * 128]` in BF16
  (the last three inputs of the q, k and v convolutions) and the recurrent
  state `[heads / TP, 128, 128]` in FP32. At TP 8 a state page is 135,680
  bytes. The factory reports the same page to vLLM
  (`get_mamba_specs_from_config`), and the platform aligns the block size so
  that one MLA page holds one state page.

Model Runner V2 keeps one state page for each request, and gives each KDA
layer the read page, the write page and the cold flag of each request row in
the layer metadata. The layer reads the states with `read_mamba_state_pages`
(a cold row, a new request, reads zeros) and writes them with
`write_mamba_state_pages`; a padding row has the null page, which it reads as
zeros and does not write.

A prefill step has one request (the Neuron scheduler admits one prefill per
step), right-padded to the prefill bucket. The prefill attends to the tokens
of the step only, so the factory refuses the settings in which a prompt
prefills in more than one step (see the last section). In a KDA layer a
padding token gets `k = 0`, `beta = 0` and a zero decay, so it keeps the
recurrent state, and the new conv state is the last three inputs up to the
last real token.

### Parallelism

TP shards the heads of both mixers (the MLA `q_b_proj`, `kv_b_proj` and
`g_proj` rows and the `dense` columns; the KDA projections, convolutions,
`A_log`, `dt_bias` and `b_proj` rows and the `o_proj` columns), the
intermediate size of the dense MLP, of each expert and of the shared expert,
and the vocabulary of the embedding and the LM head. The MLA low-rank
projections and their norms, and the router, stay whole on each rank. The
prefill runs sequence parallel: the embedding scatters the tokens, each mixer
and MLP all-gathers its input and reduce-scatters its output, and the final
norm output is all-gathered. The decode all-reduces the output of each mixer
and MLP. `check_tp_size` accepts a TP degree that divides the 16 heads, the
MLP sizes and the vocabulary (1, 2, 4, 8 and 16 for Ling-3.0-tiny) and raises
`ValueError` otherwise. At TP 8 a rank has 2 heads of each mixer and 64
columns of each expert.

### Numerics

Every operation runs in torch; the model calls no NKI kernel of its own.

- The weights are BF16, except `A_log`, `dt_bias`, the router weight and the
  expert bias, which are FP32 parameters. The norm statistics, the RoPE
  tables, the MLA scores and softmax, the KDA gates, the KDA recurrent state
  and the router run in FP32. The KDA conv state is BF16, as its inputs are.
- The KDA prefill runs the delta rule in the chunked form (64-token chunks,
  16-token sub-blocks): the intra-chunk terms in closed form and the state
  carried from one chunk to the next. Each exponent of the chunked form is
  zero or less, which the lower bound of the decay keeps finite. The decode
  runs one recurrent step for each row.
- The experts run as two dense matmuls over all experts on each rank, with
  the routing weights applied to the activations; the router selects the
  experts with comparisons and one `topk`.

## Feature status

"Covered by" names a test in `../test/` that runs the feature. The README's
validation report has the results on vLLM Neuron 0.32.0.1.3.0.

| Feature | Status |
| --- | --- |
| Registration through the plugin entry point, the hybrid interface | Covered by `test/unit/test_loading.py` (`test_registration_contract`). |
| Config parsing and the factory checks | Covered by `test/unit/test_loading.py` (the pinned config and the refused settings). |
| TP sharding of every layer | Covered by `test/unit/test_loading.py` on the meta device at TP 1, 2, 4, 8 and 16, and refused at TP 3 and 32; `test/unit/test_components.py` checks that the TP 2 shards of each component sum to the TP 1 output. |
| Cache declaration and binding | Covered by `test/unit/test_loading.py` (`test_kv_spec` at TP 2 and 8, `test_bind_kv_cache`). |
| Checkpoint mappings and the fused expert loaders | Covered by `test/unit/test_loading.py`: every parameter has checkpoint tensors and every tensor of the pinned checkpoint is read, and a TP 2 `load_weights` of a tiny random-weight checkpoint gives each rank its shard of each tensor. |
| KDA layer: chunked prefill with padding tokens on a cold page, batched decode with a padding row, the state pages | Covered on CPU by `test/unit/test_components.py` (TP 1, FP32, against the torch reference). |
| MLA layer: prefill with padding tokens, batched decode with a `-1` padding slot, the key cache writes | Covered on CPU by `test/unit/test_components.py` (the same setup). |
| MoE router and experts | Covered on CPU by `test/unit/test_components.py`. |
| Full prefill, decode and the logits | Covered on CPU by `test/unit/test_tiny_e2e.py` (TP 2, Model Runner V2, batch 1 and 2, a 150-token prompt that crosses two KDA chunk boundaries), and on device by `test/integration/test_model.py` (TP 8 and LNC 1, two short prompts and one prompt of 1,980 tokens, 16 decoded tokens each, batch 1 and batch 4). |
| Prompts up to 1,980 tokens at a 2,048-token model length | Covered on device by the long prompt of `test/integration/test_model.py`. Longer prompts are untested. |
| Model lengths other than 2,048, up to the 131,072 positions of the config | Untested. |
| Full-vocabulary logprobs (`max_logprobs=-1`, `raw_logits`) and greedy on-device sampling | Covered on CPU by `test/unit/test_tiny_e2e.py`, and used on device by `test/integration/test_model.py`. |
| Prefix caching, chunked or segmented prefill, speculative decoding | Not supported. The factory refuses them. |
| Prompt embeddings | Not supported. `forward` raises `NotImplementedError`. |
| Non-greedy on-device sampling | Untested. |
| Quantization, FP8 KV cache, a serving dtype other than BF16 | Not supported. The factory refuses them. |
| LoRA, data parallelism, expert parallelism, pipeline parallelism | Not implemented. |
| Trn3 | Not tested. |

## Configurations the factory rejects

`_validate_config` raises `ValueError` for a `quantization_config`, a
`neuron_config` quantization other than `bf16`, a checkpoint dtype other than
BF16, tied embeddings, a projection bias (`use_qkv_bias`, `use_bias`), a
`hidden_act` other than `silu`, a RoPE type other than `default`,
`rope_interleave=False`, `q_lora_rank=None`, an attention gate other than
`head_wise`, low-rank KDA gates (`no_kda_lora=False`), no `kda_lower_bound`, a
router other than `sigmoid`, a `num_experts` that `n_group` does not divide, a
non-zero SwiGLU clamp (`expert_swiglu_limit_list`,
`share_expert_swiglu_limit_list`), MTP layers (`num_nextn_predict_layers`) and
a layer stack without an MLA layer or without a KDA layer.
`_validate_engine_config` raises `ValueError` for a serving dtype other than
BF16, a KV cache dtype other than `auto` and `bfloat16`, a
`--mamba-cache-dtype` other than `auto` and `bfloat16`, a
`--mamba-ssm-cache-dtype` other than `auto` and `float32`, prefix caching, a
speculative config, `kv_segment_size_buckets` in `neuron_config`, and a
`--max-num-batched-tokens` smaller than `--max-model-len`. The model raises
`ValueError` for a TP degree that does not divide the heads, the MLP sizes and
the vocabulary.
