# GraniteMoeHybrid: architecture and feature status

This card describes the implementation in this folder and the tests under
`../test/` that cover it.

## Architecture

`GraniteMoeHybridForCausalLM` is the layout of
`ibm-granite/granite-4.0-tiny-preview` (pinned revision
`4ec5f963443b2e15e9be82595289e96ff082e280`): 40 layers, hidden size 1,536, a
vocabulary of 49,160 and an LM head tied to the token embeddings. Layers 5,
15, 25 and 35 have an attention mixer; the other 36 have a Mamba-2 mixer
(`layer_types`). Each layer is:

```text
h = h + residual_multiplier * mixer(RMSNorm(h))
x = RMSNorm(h)
h = h + residual_multiplier * (MoE(x) + shared_mlp(x))
```

- **Embedding.** The token embedding times `embedding_multiplier` (12).
- **Attention mixer.** Grouped-query attention with 12 Q heads and 4 KV heads
  of 128, no position encoding (`position_embedding_type` `nope`), no bias, and
  the softmax scale `attention_multiplier` (1/128).
- **Mamba-2 mixer.** `in_proj` gives the gate `z` (3,072), the conv input
  `xBC` (3,072 `x` channels and the 128-wide `B` and `C` of one group) and the
  time step `dt` of the 48 heads. A causal depthwise conv with 4 taps and a
  bias, then SiLU, runs on `xBC`. The SSD scan runs the recurrence
  `state = exp(dt * A) * state + dt * B x`, `y = C . state + D * x` with
  `A = -exp(A_log)` and `dt = softplus(dt + dt_bias)`, over 48 heads of 64 with
  a 128-wide state. A gated RMSNorm (`norm(y * silu(z))` over all 3,072
  channels) and `out_proj` give the output.
- **MoE.** A linear router over 62 experts, the top 6 logits, a softmax over
  those 6, and SiLU-gated experts with an intermediate size of 512. A shared
  SiLU-gated MLP (intermediate size 1,024) runs on every token, and its output
  is added to the MoE output.
- **Output.** A final RMSNorm, the tied LM head, and the logits divided by
  `logits_scaling` (6).

| File | Contents |
| --- | --- |
| `config.py` | `GraniteMoeHybridConfig` dataclass and `from_configs`, which accepts a `PretrainedConfig`, a `config.json` path or a dict, maps the transformers layer-type names back to `mamba` and `attention`, and gives the per-rank Mamba state shapes. |
| `factory.py` | The `GraniteMoeHybridForCausalLM` factory that vLLM resolves. It declares the hybrid interface (`is_hybrid`, `has_inner_state`, `get_mamba_specs_from_config`), validates the configs and the engine settings, and builds the implementation. |
| `model.py` | The RMSNorm, the attention, the Mamba-2 mixer, the MoE block with the shared MLP, the decoder layer, the backbone, and the `GraniteMoeHybridForCausalLM` with `forward`, `get_kv_spec`, `bind_kv_cache`, `checkpoint_mappings` and `load_weights`. |
| `mamba_ops.py` | The SSD scan and the causal conv of the Mamba-2 mixer: the NKI kernels of `kernels/` when they can run, and torch paths with the same math otherwise. |
| `kernels/causal_conv1d_prefill.py` | NKI kernel of the prefill conv: channels on the partitions, the taps and the bias summed in FP32. |
| `kernels/ssd_scan.py` | NKI kernel of the chunked SSD scan. It keeps the state of a head in SBUF and applies the causal mask before the `exp` of the segment decay, so a large decay does not overflow. The launch grid splits the heads. |
| `plugin.py` | The `vllm.general_plugins` entry point that registers the factory with vLLM in every process. |

### Recurrent state

The model runs on Model Runner V2, which vLLM Neuron 0.32 selects for a hybrid
model. `get_kv_spec` declares a K/V cache (`LayerSpec`) for each attention
layer and a recurrent state (`RecurrentLayerSpec`, `MAMBA2`) for each Mamba
layer. The state of one rank is two FP32 tensors: the conv state
`[conv channels, 3]` (the last 3 conv inputs; 1,792 channels at TP 2) and the
SSM state `[heads, 128, 64]` (24 heads at TP 2), 807,936 bytes per page at
TP 2. The conv inputs are BF16 values, so their FP32 storage is exact.

- The runner keeps one state page for each request and gives each Mamba layer
  the read page, the write page and the cold flag of each request row
  (`read_mamba_state_pages`, `write_mamba_state_pages` from
  `vllm_neuron.functional.recurrent_state`). A cold row (a new request) and an
  invalid page read zeros. A pad row writes the null page, and that write is
  dropped.
- `get_mamba_specs_from_config` of the factory declares the same state page.
  The platform sizes the attention block from it: the smallest multiple of
  the requested `--block-size` whose page holds one state page (789 tokens at
  TP 2). The decode attention kernel reads the decode context in 128-token
  tiles on each logical core, so the model refuses a context that is not a
  multiple of 128 × LNC tokens. The tests and the serve command request
  1,024-token blocks; the default request gives 800-token blocks.
- A prefill step has one request. Its pad tokens (position 0, after the last
  real token) get `dt = 0`, so they leave the SSM state unchanged, and the new
  conv state is the last 3 inputs up to the last real token.
- A prompt prefills in one step: the attention of a prefill reads only the
  tokens of the step, and the factory refuses chunked and segmented prefill.
  Each Mamba layer writes only the final state of a step, so the factory also
  refuses prefix caching and speculative decoding.

### Parallelism

| Component | Sharding at TP 2 |
| --- | --- |
| Attention | 6 Q heads and 2 KV heads on each rank; `o_proj` row-parallel. |
| Mamba-2 mixer | 24 heads, 1,536 `x` and `z` channels on each rank; `B` and `C` on every rank. The gated RMSNorm all-reduces its sum of squares; `out_proj` is row-parallel. |
| MoE | All 62 experts on each rank, with the expert intermediate size split (256 on each rank); the router on every rank. |
| Shared MLP | Intermediate size split (512 on each rank). |
| Embedding and LM head | Vocabulary split (24,580 rows on each rank). |

Prefill uses sequence parallelism: the embedding scatters the tokens, each
mixer all-gathers them and reduce-scatters its output, and the backbone
all-gathers the final hidden states. Decode all-reduces each mixer and MoE
output. The decode kernel of the attention needs at least 2 KV heads on a
rank, so the model refuses TP 4 and above (and any TP degree that does not
divide the head, expert and vocabulary sizes).

### Kernels and numerics

| Phase | Operation | API |
| --- | --- | --- |
| Prefill | Attention | `NF.qkv_proj`, `NF.flash_attention`, `NF.o_proj` |
| Decode | Attention, with the K/V write | `NF.attention_decode` with a per-head block table, `scatter_new_kv` |
| Prefill and decode | Mamba projections | `NF.o_proj` |
| Prefill | Causal conv | `causal_conv1d_prefill` (`mamba_ops.py`), NKI kernel `kernels/causal_conv1d_prefill.py` |
| Decode | Causal conv | `causal_conv1d_decode` (`mamba_ops.py`), torch |
| Prefill and decode | SSD scan | `ssd_scan` (`mamba_ops.py`), NKI kernel `kernels/ssd_scan.py` |
| Prefill | MoE | `NF.router`, `NF.build_blockwise_mapping`, `NF.moe_cte` |
| Decode | MoE | `NF.moe_block_tkg` (the post-mixer RMSNorm fused) |
| Prefill and decode | Shared MLP | `NF.mlp` |

The kernel grid of the conv and SSD scan kernels is the configured LNC
degree. The BF16 paths of `moe_block_tkg` and `moe_cte` need LNC 2; at LNC 1
the plugin runs their fallbacks. Without NKI kernels (CPU mode without the
NKI simulator), the attention decode runs in torch in `model.py`, because the
torch fallback of `NF.attention_decode` does not take a per-head block table.

The weights and the activations are BF16, as in the HF reference loaded in
BF16. FP32 is used where the HF reference uses it: the RMSNorm statistics, the
router softmax, the SSD scan and its state, and the gated RMSNorm after the
scan. The conv sums its taps and the bias in FP32 and rounds to BF16, then the
SiLU runs in BF16. `dt + dt_bias` and its softplus are BF16, as in HF. The LM
head and the logit scaling are BF16.

## Feature status

"Covered by" names a test in `../test/` that runs the feature. The README's
validation report has the results on vLLM Neuron 0.32.0.1.3.0.

| Feature | Status |
| --- | --- |
| Registration through the plugin entry point | Covered by `test/unit/test_loading.py` (`test_registration_contract`), and used on device by the `vllm serve` smoke (TP 2 and LNC 2, after `pip install -e`). |
| Config parsing and the factory checks | Covered by `test/unit/test_loading.py` (the pinned `config.json`, the transformers config class and the refused settings). |
| TP sharding of every layer | Covered by `test/unit/test_loading.py` on the meta device at TP 1 and 2, and refused at TP 3, 4 and 8. |
| K/V cache and recurrent state declaration and binding | Covered by `test/unit/test_loading.py` (`test_kv_spec_and_state_binding`, TP 2). |
| Checkpoint mappings and the TP 2 shards of every loader | Covered by `test/unit/test_loading.py` (`test_weight_shards_reconstruct_checkpoint`). |
| `load_weights` | Covered by `test/unit/test_loading.py` (`test_full_model_load`, TP 2 on CPU), and run by the model runner in `test/unit/test_tiny_e2e.py`. |
| SSD scan and causal conv | Covered on CPU by `test/unit/test_components.py` (torch paths, and the NKI kernels in the NKI simulator). |
| Mamba-2 mixer prefill and decode through state pages | Covered on CPU by `test/unit/test_components.py` (TP 1, against the transformers mixer in FP32 and BF16, with a cold read, a pad row and a page that is not written). |
| MoE block and shared MLP | Covered on CPU by `test/unit/test_components.py` (prefill and decode, against the transformers modules). |
| Attention K/V write with pad slots | Covered on CPU by `test/unit/test_components.py`. |
| Decode context check (a multiple of 128 tokens per logical core) | Covered on CPU by `test/unit/test_components.py` (`test_decode_context_check`). |
| Full prefill, decode and the logits | Covered on CPU by `test/unit/test_tiny_e2e.py` (TP 2 and LNC 2, Model Runner V2, through the NKI kernels in the simulator and through the torch fallbacks), and on device by `test/integration/test_model.py` (TP 2 and LNC 2, two short prompts with 16 decoded tokens each, batch 1 and batch 4). |
| Prompts longer than the two short prompts | Untested for accuracy on device, up to the 2,048-token model length. The long-prompt serve smoke (1,448 prompt tokens and 512 completion tokens) checks only the token counts. |
| Model lengths other than 2,048 | Untested. The checkpoint config allows 131,072 positions. |
| Full-vocabulary logprobs (`max_logprobs=-1`, `raw_logits`) and greedy on-device sampling | Covered on CPU by `test/unit/test_tiny_e2e.py`, and used on device by `test/integration/test_model.py`. |
| Prefix caching, speculative decoding, chunked and segmented prefill | Not supported. The factory refuses them. |
| Prompt embeddings, LoRA | Not supported. `forward` raises `ValueError`. |
| Non-greedy on-device sampling | Untested. |
| Quantization, FP8 KV cache, a serving dtype other than BF16 | Not supported. The factory refuses them. |
| RoPE attention, more than one Mamba B/C group, biases, a `time_step_limit` | Not supported. The factory refuses them. |
| Data parallelism | Not implemented. |
| Trn3 | Not tested. |

## Configurations the factory rejects

`_validate_config` raises `ValueError` for a checkpoint dtype other than BF16
(a config without a dtype, like the pinned one, is accepted), layer types
other than `mamba` and `attention`, a model without both layer types, a
`position_embedding_type` other than `nope`, `mamba_n_groups` other than 1,
`mamba_proj_bias=True`, `mamba_conv_bias=False`, a `time_step_limit` other
than `(0.0, inf)`, `attention_bias=True`, a `hidden_act` other than `silu`, no
experts, a `quantization_config`, and a `neuron_config` quantization other
than `bf16`.
`_validate_engine_config` raises `ValueError` for a KV cache dtype other than
`auto` and `bfloat16`, a serving dtype other than bfloat16, prefix caching, a
speculative config, `kv_segment_size_buckets`, and a `max_num_batched_tokens`
below `max_model_len`. The model raises `ValueError` for a TP degree that does
not divide the head, expert and vocabulary sizes or that leaves one KV head on
a rank (see Parallelism).
