# Mamba-2: architecture and feature status

This card describes the implementation in this folder and the tests under
`../test/` that cover it.

## Architecture

`Mamba2ForCausalLM` is the layout of `mistralai/Mamba-Codestral-7B-v0.1`: 64
layers, hidden size 4,096, a vocabulary of 32,768 and an LM head that is not
tied to the token embeddings. The model has no attention, no MLP and no
position encoding. Each layer is an RMSNorm, a Mamba-2 mixer and a residual
add in FP32 (`residual_in_fp32`). A final RMSNorm (`norm_f`) comes before the
LM head.

The mixer of each layer has 128 heads of 64 channels (an intermediate width
of 8,192) in 8 SSM groups, and a state size of 128:

1. **Input projection.** `in_proj` gives the gate `z` (8,192), `x` (8,192),
   `B` and `C` (8 × 128 each) and the time step `dt` (one for each head).
2. **Causal depthwise convolution.** `conv1d` runs over `[x | B | C]` with
   `conv_kernel` (4) taps and a bias, followed by SiLU. It reads the last 3
   inputs before the step (the conv state) and the inputs of the step.
3. **Selective scan.** `dt = softplus(dt + dt_bias)`, and for each SSM group
   the scan runs `state = exp(dt * A) * state + dt * x * B`,
   `y = C . state + D * x`, with one scalar `A = -exp(A_log)` and one `D` for
   each head. The heads of a group share its `B` and `C`. The FP32 state of a
   head is `[64, 128]` (the SSM state).
4. **Gated group RMSNorm.** `norm(y * silu(z))` over each of the 8 groups of
   1,024 channels, then the norm weight. This is the norm of the Mamba-2
   reference implementation and of vLLM's `Mixer2RMSNormGated`. The
   transformers 5.17 `MambaRMSNormGated` normalizes the full 8,192-wide
   intermediate instead.
5. **Output.** `out_proj`.

| File | Contents |
| --- | --- |
| `config.py` | `Mamba2Config` dataclass and `from_configs`, which accepts a `PretrainedConfig`, a `config.json` path or a dict. The serving dtype is BF16. |
| `factory.py` | The `Mamba2ForCausalLM` factory that vLLM resolves. It validates the configs and the engine settings, and builds the implementation with the engine's block size. |
| `model.py` | RMSNorm, the mixer (one forward for prefill and decode, and its weight loaders), the block, the backbone, and the `Mamba2ForCausalLM` with `forward`, `get_kv_spec`, `bind_kv_cache`, `checkpoint_key_mappings` and `load_weights`. |
| `state_cache.py` | The layout of the conv and SSM states in the paged cache: the head count of a state block, the state block of each request, and the reads and writes. |
| `ssm_ops.py` | The selective scan and the causal depthwise convolution: the nkilib NKI kernels when their predicates accept the inputs, and torch paths otherwise. |
| `checkpoint.py` | `IndexedSafetensorsCheckpoint`, a `SafetensorsCheckpoint` (`vllm_neuron.utils.checkpoints`) that reads only the shards that `model.safetensors.index.json` names. |
| `plugin.py` | The `vllm.general_plugins` entry point that registers the factory with vLLM in every process. |

### State in the paged cache

On vLLM Neuron 0.32, Model Runner V2 keeps recurrent state pages only for a
model that also has an attention cache group, and stops with "Model Runner V2
needs at least one attention cache group" for a model without one; Model
Runner V1 has no recurrent state cache. So `get_kv_spec` declares one
ordinary paged cache (`LayerSpec`, K and V) for each mixer, and the model
runner plans, allocates and binds it like an attention KV cache. The factory
declares no vLLM recurrent-state interface (`IsAttentionFree`,
`HasInnerState`, `IsHybrid`). The mixer keeps the state of a request in the
first block of the request:

- The state of one rank is the SSM state `[heads, 64, 128]` and the conv state
  `[conv channels, 3]`, in FP32. At TP 8 (16 heads and 1,280 conv channels)
  that is 134,912 values.
- A block of one rank holds `heads x block_size x 128` values in K and the
  same in V. `heads` is the smallest count that holds one state: 1 at TP 8
  with `--block-size 2048`, 33 at TP 8 with 32-token blocks.
- The FP32 values are stored as a high BF16 part in the K block and a low
  BF16 part (`x - hi`) in the V block. `hi + lo` keeps about 16 mantissa bits
  of each value.
- The block is the first entry of the request's row in the block table.
  `mamba_state_page_ids` (`vllm_neuron.model.kv_cache`) maps a padding row
  (-1 or the null block 0) and an out-of-range block to the null block 0, so
  padding rows read and write only the null block.
- The runner gives each step a `[rows, seq]` token layout: a prefill step has
  one request row, and a decode step has one token in each row. A real token
  has a slot outside the null block 0; a pad token has slot 0 or -1. A row
  that starts at position 0 is a new request and starts from a zero state. A
  row that starts later (a decode token, or the next chunk of a chunked
  prefill) reads the state that the step before wrote. A pad token gets a
  zero time step and a zero conv input, so it leaves the state unchanged.

Only the first block of a request holds data. With `--block-size` equal to
the model length, each request takes one block (1 MiB in each layer on each
rank at TP 8); with 32-token blocks, the cache would take a 528 KiB block in
each layer for every 32 tokens of context. The layout needs a BF16 cache and
cannot share blocks between requests, so the factory refuses another KV cache
dtype and prefix caching.

### Parallelism

Each rank holds `8 / tp` complete SSM groups: `128 / tp` heads, their
channels of `z` and `x`, their `B` and `C`, and their `dt`. `in_proj` is
column-parallel over `[z | x | B | C | dt]`; `conv1d`, `A_log`, `D`,
`dt_bias` and the norm weight shard with the channels and heads. The gated
group norm needs no collective, because a group never spans two ranks.
`out_proj` is row-parallel, and an all-reduce adds the partial outputs. The
mixer has no sequence parallelism: each rank sees all tokens. The embedding
and the LM head shard the vocabulary. The TP degree must divide the 8 groups;
the model raises `ValueError` otherwise. At TP 8 a rank holds one group, 16
heads (1,024 channels), a fused `in_proj` of width 2,320 and 4,096 vocabulary
rows.

### Kernels and numerics

| Operation | API | Condition for the NKI path |
| --- | --- | --- |
| `in_proj` | `vllm_neuron.functional.qkv_proj` (NKI QKV projection kernel, no norm) | The predicate of `qkv_proj` accepts the shape |
| Causal conv | `ssm_ops.depthwise_conv1d`, nkilib `experimental.conv.depthwise_conv1d_implicit_gemm` | Same dtype for input and filter, channels divide by the LNC degree, kernel size not larger than the width |
| Selective scan | `ssm_ops.selective_scan`, nkilib `experimental.scan.selective_scan` | Channels of a group are a multiple of 128 (1,024 for Mamba-Codestral) and divide in 128-channel tiles by the LNC degree, FP32 `A` and state, `dt`/`B`/`C` in the dtype of `x`, state size not larger than 512 |
| `out_proj` | `vllm_neuron.functional.o_proj` (NKI output projection kernel) | The predicate of `o_proj` accepts the shape |

The kernel grid of the conv and the scan is the configured LNC degree
(`get_logical_nc_config`). A kernel runs when `can_run_kernel` allows it and
its condition holds; otherwise the torch path runs (a time-step loop for the
scan, `F.conv1d` for the conv). The scan runs once for each local SSM group.
The norms, the embedding and the LM head are torch ops; the embedding and the
LM head use `VocabDimShardedEmbedding` and `ColumnParallelLinear` from
`vllm_neuron.nn`, and on-device sampling uses `vllm_neuron.nn.sampler.Sampler`.

The projection, norm and embedding weights are BF16. `conv1d` (weight and
bias), `A_log`, `D` and `dt_bias` are FP32; the checkpoint stores them in BF16,
so the cast is exact. The conv runs in FP32, and its output after the SiLU is
rounded to BF16, as transformers runs it in the model dtype. `dt`, the scan
and its state are FP32. The gated norm computes in FP32 and returns BF16. The
residual stream between the layers is FP32.

### Checkpoint files

The Mamba-Codestral repository holds the weights twice: the three HF shards
that `model.safetensors.index.json` names, and `consolidated.safetensors`
(14.6 GB, Mistral tensor names). `SafetensorsCheckpoint` reads every
`.safetensors` file of a folder or a Hub repository, so `checkpoint.py`
restricts it to the files of the index; a checkpoint without an index keeps
all of its files. It is a subclass, not a copy of the shared loader.

## Feature status

"Covered by" names a test in `../test/` that runs the feature. The README's
validation report has the results on vLLM Neuron 0.32.0.1.3.0.

| Feature | Status |
| --- | --- |
| Registration through the plugin entry point | Covered by `test/unit/test_loading.py` (`test_registration_contract`), and used on device by the `vllm serve` smokes of the validation report (after `pip install --no-deps -e contrib/models/mamba2`). |
| Config parsing and the factory checks | Covered by `test/unit/test_loading.py` (the pinned `config.json`, the refused settings, the engine block size). |
| TP sharding of every layer | Covered by `test/unit/test_loading.py` on the meta device at TP 1, 2, 4 and 8, and refused at TP 3 and 16. |
| State cache declaration and binding | Covered by `test/unit/test_loading.py` (`test_kv_spec`, `test_bind_kv_cache_checks_the_block_shape`). |
| State layout: round trip, padding rows, whole-block writes | Covered by `test/unit/test_components.py`. |
| Checkpoint mappings, the `in_proj` and conv loaders, the index filter | Covered by `test/unit/test_loading.py`: every parameter has a checkpoint tensor, every HF tensor is read, the loaders rebuild the shard of each rank at TP 1, 2 and 8, and the checkpoint reads only the indexed shards. |
| `load_weights` | Covered by `test/unit/test_loading.py` (`test_full_model_load`, TP 2 on CPU, every shard against the safetensors files), and run by the model runner in `test/unit/test_tiny_e2e.py`. |
| Mixer prefill and decode with pad tokens and padding rows | Covered on CPU by `test/unit/test_components.py` (TP 1, against the HF mixer with the group norm in FP32 and BF16). |
| Full prefill, decode and the logits | Covered on CPU by `test/unit/test_tiny_e2e.py` (TP 2, Model Runner V2 compiled and Model Runner V1 eager), and on device by `test/integration/test_model.py` (TP 8 and LNC 1 on the V2 Neuron model runner, prompts of 7 and 12 tokens with 16 decoded tokens each, batch 1 and batch 4). |
| Selective scan and conv NKI kernels | Covered on CPU in the NKI simulator by `test/unit/test_components.py` and `test/unit/test_tiny_e2e.py`. On device, `test/integration/test_model.py` and the `vllm serve` smokes run the model at TP 8 and LNC 1. |
| Chunked prefill (the state hand-off between prefill steps) | Covered on CPU by `test/unit/test_tiny_e2e.py` on Model Runner V1 (a 100-token prompt in two 64-token steps). Untested on device; Model Runner V2 runs a chunked prefill only with segmented prefill. |
| Prompts longer than the two short prompts | Untested for accuracy on device, up to the 2,048-token model length. The long-prompt serve smoke (a 1,462-token prompt in one prefill step and 512 greedy tokens) checks only the token counts and the finish reason. |
| Full-vocabulary logprobs (`max_logprobs=-1`, `raw_logits`) and greedy on-device sampling | Covered on CPU by `test/unit/test_tiny_e2e.py`, and used on device by `test/integration/test_model.py`. |
| Model lengths other than 2,048, block sizes other than 2,048 on device | Untested. |
| Prefix caching, speculative decoding | Not supported. The factory refuses them. |
| Prompt embeddings | Not supported. `forward` raises `ValueError`. |
| Non-greedy on-device sampling | Untested. |
| Quantization, FP8 KV cache, a serving dtype other than BF16 | Not supported. The factory refuses them. |
| `use_bias=True`, `use_conv_bias=False`, an activation other than SiLU | Not supported. The factory refuses them. |
| LoRA, data parallelism | Not implemented. |
| Trn3 | Not tested. |

## Configurations the factory rejects

`_validate_config` raises `ValueError` for a checkpoint dtype other than
BF16, a `quantization_config`, a `neuron_config` quantization other than
`bf16`, `num_heads * head_dim` other than `expand * hidden_size`, a
`hidden_act` other than `silu`, `use_bias=True` and `use_conv_bias=False`.
`_validate_engine_config` raises `ValueError` for a serving dtype other than
BF16, a KV cache dtype other than `auto` and `bfloat16`, prefix caching and a
speculative config. The model raises `ValueError` for a TP degree that does
not divide the 8 SSM groups (see Parallelism).
