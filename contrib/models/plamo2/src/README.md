# PLaMo-2: architecture and feature status

This card describes the implementation in this folder and the tests under
`../test/` that cover it.

## Architecture

`Plamo2ForCausalLM` is the layout of `pfnet/plamo-2-1b`: 16 decoder layers,
hidden size 2,048, a vocabulary of 100,000 and an LM head tied to the token
embeddings. It is a hybrid decoder. With `mamba_step` 2, the even layers have
a Mamba-2 mixer and the odd layers have an attention mixer (the rule of the
HF `is_mamba` function).

- **Mamba-2 mixer.** `in_proj` gives the gate `z` and the input `x` (32 heads
  of 128 channels). `x` goes through a depthwise causal conv with 4 taps and
  SiLU. `bcdt_proj` gives `B` and `C` (64 wide, one group shared by all
  heads) and a 128-wide time step, each with a weightless RMS norm and a norm
  weight. `dt_proj` maps the time step to one value per head, and
  `softplus(dt + dt_bias)` is the step. The selective scan keeps a
  `[heads, 128, 64]` state, and the output is
  `out_proj((state . C + D * x) * silu(z))`.
- **Attention.** 16 query heads and 1 KV head of size 128, a weightless RMS
  norm on Q and K multiplied by a per-head weight (`q_weight`, `k_weight`),
  RoPE with `rope_local_theta` (10,000), causal attention, no bias.
- **MLP.** SwiGLU, `down(silu(gate) * up)`, from one fused `gate_up_proj`.
- **Norms.** Each layer has four RMS norms with an offset added to the
  weight: 1 before the mixer and the MLP, 1/5 after the mixer and 1/5**1.5
  after the MLP. The final norm has offset 1.
- **Attention window.** The config has a 2,048-token `attention_window_size`
  (and `sliding_window`). Within the window a window mask has no effect, so
  the attention layers apply none, and the factory refuses a `max_model_len`
  above the window.

| File | Contents |
| --- | --- |
| `config.py` | `Plamo2Config` dataclass and `from_configs`, which accepts a `PretrainedConfig`, a `config.json` path or a dict, maps `hidden_size_per_head`, and serves a float32 checkpoint in bfloat16. `is_mamba` gives the layer kind. |
| `factory.py` | The `Plamo2ForCausalLM` factory that vLLM resolves. It declares the hybrid model to vLLM (`is_hybrid`, `get_mamba_specs_from_config`), validates the configs and the engine settings, and builds the implementation. |
| `model.py` | The offset RMS norm, RoPE, attention (prefill and decode), the Mamba-2 mixer and its weight loaders, MLP, decoder layer, backbone, and the `Plamo2ForCausalLM` with `forward`, `get_kv_spec`, `bind_kv_cache`, `weight_mappings` and `load_weights`. |
| `ssm.py` | The Mamba-2 operations in torch: the causal depthwise conv with a carried state, the prefill SSD scan and the one-token decode step. |
| `plugin.py` | The `vllm.general_plugins` entry point that registers the factory with vLLM in every process. |

### Parallelism

Attention shards the 16 query heads across the tensor-parallel ranks, and
each rank keeps a copy of the one KV head. The Mamba mixer shards its heads:
each rank takes the `z`, `x`, conv, `dt`, `A_log`, `D` and `dt_bias` channels
of its heads. `bcdt_proj` is row-parallel, so its `[T, 256]` output is
all-reduced: `B`, `C` and the time step are shared by all heads. `out_proj` is
row-parallel. The MLP shards its intermediate dimension, and the embedding
and the LM head shard the vocabulary. The TP degree must divide the 16 query
heads, the 32 Mamba heads, the 8,192 MLP columns and the vocabulary, be a
multiple or a divisor of the KV head count, and leave an even query head
count on each rank for the decode kernel; `check_tp_size` raises
`ValueError` otherwise. At TP 8 a rank holds 2 query heads, the KV head,
4 Mamba heads (512 conv channels), 1,024 MLP columns and 12,500 LM head rows.

Prefill is sequence-parallel: the embedding gives each rank its slice of the
prompt, each mixer and MLP all-gathers the sequence, and a reduce-scatter
returns the sequence-parallel layout. Decode does one all-reduce after each
mixer and each MLP. Each collective adds the BF16 partial sums in FP32 and
rounds the sum to BF16 once.

### Numerics

The weights and the activations are BF16, as in the HF model loaded in
BF16; the float32 checkpoint weights round to BF16 at load. FP32 is used
where the HF code uses it: the RMS norm statistics, the SSM state and the
scan (`softplus`, the decay and the state update). The conv and the scan
compute in FP32 inside the operation and round to BF16 at the points where
the HF code rounds: after the conv SiLU and after the `silu(z)` gate.

### Recurrent state

Each Mamba layer declares a `RecurrentLayerSpec` (`vllm_neuron.model.kv_cache`)
with two FP32 states per rank: the conv state `[512, 3]` (the last 3 conv
inputs) and the SSM state `[4, 128, 64]` at TP 8, a 137,216-byte page. Model
Runner V2 serves hybrid models: it gives each request one state page per
Mamba layer and passes the read page, the write page and the cold flag of each
request row in the layer metadata. The mixer reads and writes its page with
`read_mamba_state_pages` and `write_mamba_state_pages`
(`vllm_neuron.functional.recurrent_state`). A cold row (a new request) reads
zeros. The conv state holds BF16 values, so its FP32 storage is exact.

vLLM sizes the attention block so that one attention page holds one state
page, from `get_mamba_specs_from_config`, which gives the same geometry as the
`RecurrentLayerSpec` entries. One attention token at TP 8 is 512 bytes (K and
V of one 128-wide BF16 head), so `--block-size 512` holds a state page.

### Kernels

| Phase | Operation | API |
| --- | --- | --- |
| Prefill | QKV projection | `NF.qkv_proj` |
| Prefill | Attention, one step per prompt | `NF.flash_attention` |
| Prefill | Attention output projection | `NF.o_proj` |
| Decode | Attention mask | `NF.gen_attention_decode_mask` |
| Decode | RoPE, KV cache write, attention over the paged cache and output projection, from the normed Q, K and V | `NF.attention_decode` (identity `W_qkv`, `update_cache=True`) |
| Prefill and decode | MLP (SwiGLU) | `NF.mlp` |
| Prefill and decode | Mamba-2 conv, SSD scan, decode step | `ssm.py` (torch) |

The Q/K norm of PLaMo-2 has one weight for each head, and the decode kernel
norm has one weight for all heads. Decode thus computes the QKV projection
and the Q/K norm in torch, and the kernel gets the normed `[q | k | v]` row
and an identity `W_qkv`, which leaves the row unchanged. The layer norms, the
RoPE tables, the Mamba projections, the decode QKV projection and the LM head
input are torch ops. The embedding and the LM head use
`VocabDimShardedEmbedding` and `ColumnParallelLinear` from `vllm_neuron.nn`,
and on-device sampling uses `vllm_neuron.nn.sampler.Sampler`.

### Cache writes

Prefill writes K and V into the paged cache with `index_put_`. The block and
position of each token come from `paged_slot_indices`
(`vllm_neuron.model.kv_cache`), which sends a padding slot (-1) to the null
block. Decode writes K and V in the kernel at `kv_cache_update_idx`. A pad
token of a prefill has `dt = 0` and `x = 0`, so it leaves the SSM state as it
is, and the conv state ends at the last real token. A pad decode row writes
the null state page, which the runner discards.

## Feature status

"Covered by" names a test in `../test/` that runs the feature. The README's
validation report has the results on vLLM Neuron 0.32.0.1.3.0.

| Feature | Status |
| --- | --- |
| Registration through the plugin entry point | Covered by `test/unit/test_loading.py` (`test_registration_contract`), and used on device by the serve smoke in the README's validation report (after `pip install -e`). |
| Config parsing and the factory checks | Covered by `test/unit/test_loading.py` (the pinned `config.json` and the refused settings). |
| TP sharding of every layer | Covered by `test/unit/test_loading.py` on the meta device at TP 1, 2, 4 and 8, and refused at TP 3 and 16. |
| KV cache and recurrent state declaration, state page size | Covered by `test/unit/test_loading.py` (`test_kv_spec_and_state_binding`) at TP 8. |
| Checkpoint mappings | Covered by `test/unit/test_loading.py`: every parameter has a mapping, and every tensor of the pinned checkpoint layout is read. |
| `load_weights` | Covered by `test/unit/test_loading.py` (`test_full_model_load`, TP 2 on CPU, every shard against the safetensors file), and run by the model runner in `test/unit/test_tiny_e2e.py`. |
| Mamba-2 operations | Covered by `test/unit/test_components.py` against a step-by-step recurrence and `F.conv1d`. |
| Mamba mixer on state pages, pad tokens and pad rows | Covered by `test/unit/test_components.py` (`test_mamba_mixer_state_pages`, TP 1 on CPU). |
| Attention prefill with pad slots | Covered by `test/unit/test_components.py` (`test_attention_prefill_pad_slots`). |
| Full prefill, decode and the logits | Covered on CPU by `test/unit/test_tiny_e2e.py` (TP 2 and LNC 1 with the KV head replicated, batch 1 and batch 2, through the NKI kernels in the simulator and through the torch fallbacks), and on device by `test/integration/test_model.py` (TP 8 and LNC 1, prompts of 6 and 8 tokens with 16 decoded tokens each, batch 1 and batch 4 with the same prompt in every row). |
| Prompts longer than the two short prompts | Logits untested, up to the 2,048-token model length. The long-prompt serve smoke in the README's validation report prefills a 1,472-token prompt in one step and decodes 512 tokens (1,984 of the 2,048 positions) at TP 8 and LNC 1, without a logit check. |
| Full-vocabulary logprobs (`max_logprobs=-1`, `raw_logits`) and greedy on-device sampling | Covered on CPU by `test/unit/test_tiny_e2e.py`, and used on device by `test/integration/test_model.py`. |
| Multi-step (chunked) prefill, segmented prefill, prefix caching | Not supported. The factory refuses them. |
| Model lengths above the 2,048-token attention window | Not supported. The factory refuses them. |
| Speculative decoding, prompt embeddings | Not supported. `forward` raises `ValueError`. |
| Different prompts in flight together | Covered on CPU by `test/unit/test_tiny_e2e.py` (batch 2: a 37-token and a 20-token prompt that decode together). On device only the 3-prompt serve request in the README's validation report runs them, without a logit check. |
| Non-greedy on-device sampling, asynchronous scheduling | Untested. |
| Quantization, FP8 KV cache | Not implemented. The factory refuses them (see below). |
| Full-attention layers (`full_attention_idx`), the image projector | Not implemented. The factory refuses them. |
| LoRA, data parallelism | Not implemented. |
| Trn3 | Not tested. |

## Configurations the factory rejects

`_validate_config` raises `ValueError` for a checkpoint dtype other than
float32 and bfloat16, `mamba_enabled=False`, a non-empty `full_attention_idx`,
`eval_attention_n_bit` or `eval_mlp_n_bit`, an `image_feature_size`, a
`quantization_config`, and a `neuron_config` quantization other than `bf16`.
`_validate_engine_config` raises `ValueError` for a KV cache dtype other than
`auto` and `bfloat16`, and `_validate_serving_config` raises `ValueError` for
a `max_model_len` above `attention_window_size`, prefix caching,
`kv_segment_size_buckets`, and a `max_num_batched_tokens` below
`max_model_len`: a prefill step attends to its own tokens only.
`check_tp_size` in `model.py` raises `ValueError` for a TP degree that does
not shard the model evenly (see Parallelism). `bind_kv_cache` raises
`ValueError` for a state view or a KV cache with another shape or dtype.
