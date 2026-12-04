# Mamba-1: architecture and feature status

This card describes the implementation in this folder and the tests under
`../test/` that cover it.

## Architecture

`MambaForCausalLM` is the layout of `state-spaces/mamba-130m-hf`: 24 layers,
hidden size 768, a vocabulary of 50,280 and an LM head tied to the token
embeddings. The model has no attention and no position encoding. Each layer
is an RMSNorm, a selective state space mixer and a residual add in FP32
(`residual_in_fp32`). A final RMSNorm (`norm_f`) comes before the LM head.

The mixer of each layer:

- **Input projection.** `in_proj` gives `x` and the gate `z`, each of width
  `intermediate_size` (1,536).
- **Causal depthwise convolution.** `conv1d` has `conv_kernel` (4) taps and a
  bias, followed by SiLU. It reads the last 3 inputs `x` before the step (the
  conv state) and the inputs of the step.
- **Selective scan.** `x_proj` gives the low-rank time step (`time_step_rank`
  48) and the input-dependent `B` and `C` (`state_size` 16). `dt_proj` and
  softplus give the time step `dt` of each channel. The scan runs the
  recurrence `state = exp(dt * A) * state + dt * x * B`,
  `y = C . state + D * x` with `A = -exp(A_log)`, and keeps a `[1536, 16]`
  FP32 state (the SSM state).
- **Output.** `out_proj(y * silu(z))`.

| File | Contents |
| --- | --- |
| `config.py` | `MambaConfig` dataclass and `from_configs`, which accepts a `PretrainedConfig`, a `config.json` path or a dict, and takes the serving dtype from the engine. |
| `factory.py` | The `MambaForCausalLM` factory that vLLM resolves. It validates the configs and the engine settings, and builds the implementation. |
| `model.py` | RMSNorm, the mixer (prefill, decode and its weight loaders), the block, the backbone, and the `MambaForCausalLM` with `forward`, `get_kv_spec`, `bind_kv_cache`, `checkpoint_mappings` and `load_weights`. |
| `state_cache.py` | The layout of the conv and SSM states in the paged cache: the head count of a state block, the state block of each request, and the reads and writes. |
| `selective_scan.py` | The selective scan: the nkilib NKI kernel `nkilib.experimental.scan.selective_scan` when it can run, and an FP32 torch loop otherwise. |
| `plugin.py` | The `vllm.general_plugins` entry point that registers the factory with vLLM in every process. |

### State in the paged cache

`get_kv_spec` declares one ordinary paged cache (`LayerSpec`, K and V) for
each mixer, so the model runner plans, allocates and binds it like an
attention KV cache. The mixer keeps the state of a request in the first block
of the request:

- A block of one rank holds `heads x 32 x 128` values in K and the same in V.
  The state of one rank is `channels x (16 + 3)` FP32 values (the SSM state
  and the conv state), so `heads` is 4 at TP 2 and 8 at TP 1.
- The FP32 values are stored as a high BF16 part in the K block and a low
  BF16 part (`x - hi`) in the V block. `hi + lo` keeps about 16 mantissa bits
  of each value.
- The block is the first entry of the request's row in the block table.
  `mamba_state_page_ids` (`vllm_neuron.model.kv_cache`) maps a padding row
  (-1 or the null block 0) and an out-of-range block to the null block 0, so
  padding rows read and write only the null block.
- A prefill step has one request (the Neuron scheduler admits one prefill per
  step). A prefill that starts at position 0 starts from a zero state; a
  prefill that starts later (the next chunk of a chunked prefill) reads the
  state that the step before wrote. A padding token of a prefill (slot -1 or
  a slot in the null block) gets a zero time step, so it leaves the state
  unchanged, and a zero output. A decode token at position 0 starts from a
  zero state.

The layout needs 32-token blocks (`--block-size 32`, the Neuron default) and
a BF16 cache, and it cannot share blocks between requests, so the factory
refuses prefix caching.

### Parallelism

The mixer shards its 1,536 channels across tensor-parallel ranks. `in_proj`
is column-parallel on the `x` half and on the `z` half; `conv1d`, `dt_proj`,
`A_log` and `D` shard on the channel dimension. `x_proj` and `out_proj` are
row-parallel: each rank computes its partial sum in FP32, and an FP32
all-reduce adds them before one rounding to the output dtype. The embedding
and the LM head shard the vocabulary. The TP degree must divide the 1,536
channels and the vocabulary; the model raises `ValueError` otherwise. At TP 2
a rank holds 768 channels and 25,140 vocabulary rows.

### Kernels and numerics

| Phase | Operation | API |
| --- | --- | --- |
| Prefill and decode | Selective scan | `selective_scan` (`src/selective_scan.py`), NKI kernel `nkilib.experimental.scan.selective_scan` |

The kernel grid is the configured LNC degree (`get_logical_nc_config`). The
kernel runs when `can_run_kernel` allows it and the shapes match; otherwise the
FP32 torch loop runs. The convolution, the projections, the norms, the
embedding and the LM head are torch ops; the embedding and the LM head use
`VocabDimShardedEmbedding` and `ColumnParallelLinear` from `vllm_neuron.nn`,
and on-device sampling uses `vllm_neuron.nn.sampler.Sampler`.

The weights are BF16, except `A_log` and `D`, which keep the FP32 values of the
checkpoint because the kernel loads them into FP32 buffers. The RMSNorm
outputs, the `in_proj` outputs `x` and `z`, the conv sum, the `dt` bias add,
the scan state and the mixer output stay in FP32; the conv output (after its
bias), `B`, `C`, the scan output `y` and the LM head input are BF16.

## Feature status

"Covered by" names a test in `../test/` that runs the feature. The README's
validation report has the results on vLLM Neuron 0.32.0.1.3.0.

| Feature | Status |
| --- | --- |
| Registration through the plugin entry point | Covered by `test/unit/test_loading.py` (`test_registration_contract`), and used on device by the `vllm serve` smoke after `pip install -e`. |
| Config parsing and the factory checks | Covered by `test/unit/test_loading.py` (the pinned `config.json` and the refused settings). |
| TP sharding of every layer | Covered by `test/unit/test_loading.py` on the meta device at TP 1, 2, 4 and 8, and refused at TP 5 and 16. |
| State cache declaration and binding | Covered by `test/unit/test_loading.py` (`test_kv_spec` at TP 1, 2, 4 and 8, `test_bind_kv_cache_checks_the_block_shape`). |
| State layout: round trip, padding rows, whole-block writes | Covered by `test/unit/test_state_cache.py`. |
| Checkpoint mappings and the `in_proj` loader | Covered by `test/unit/test_loading.py`: every parameter has a checkpoint tensor, every HF tensor is read, and the loader rebuilds the shard of each rank at TP 1, 2 and 4. |
| `load_weights` | Covered by `test/unit/test_loading.py` (`test_full_model_load`, TP 2 on CPU, every shard against the safetensors file), and run by the model runner in `test/unit/test_tiny_e2e.py`. |
| Mixer prefill and decode with padding tokens and padding rows | Covered on CPU by `test/unit/test_components.py` (TP 2, against the HF mixer in FP32 and BF16). |
| Full prefill, decode and the logits | Covered on CPU by `test/unit/test_tiny_e2e.py` (TP 2, Model Runner V1 eager and Model Runner V2 compiled, through the NKI kernel in the simulator and through the torch loop), and on device on vLLM Neuron 0.32.0.1.3.0 by `test/integration/test_model.py` (Model Runner V2, TP 2 and LNC 1, two short prompts of 6 and 11 tokens with 16 decoded tokens each, batch 1 and batch 4). |
| Selective scan NKI kernel | Covered on CPU in the NKI simulator by `test/unit/test_components.py` and `test/unit/test_tiny_e2e.py`. On device, `test/integration/test_model.py` and the `vllm serve` smoke run it at TP 2 and LNC 1 (grid 1). |
| Chunked prefill (the state hand-off between prefill steps) | Covered on CPU by `test/unit/test_components.py` and `test/unit/test_tiny_e2e.py` (a 150-token prompt in three 64-token steps). Untested on device. |
| Prompts longer than the two short prompts | Untested for accuracy on device, up to the 2,048-token model length. The long-prompt serve smoke (1,465 prompt tokens and 512 generated, 1,977 positions) checks only the token counts. |
| Full-vocabulary logprobs (`max_logprobs=-1`, `raw_logits`) and greedy on-device sampling | Covered on CPU by `test/unit/test_tiny_e2e.py`, and used on device by `test/integration/test_model.py`. |
| Model lengths other than 2,048 | Untested. The config sets no maximum length. |
| Prefix caching, speculative decoding | Not supported. The factory refuses them. |
| Prompt embeddings | Not supported. `forward` raises `ValueError`. |
| Non-greedy on-device sampling | Untested. |
| Quantization, FP8 KV cache, a serving dtype other than BF16 | Not supported. The factory refuses them. |
| `use_bias=True`, an activation other than SiLU | Not supported. The factory refuses them. |
| LoRA, data parallelism | Not implemented. |
| Trn3 | Not tested. |

## Configurations the factory rejects

`_validate_config` raises `ValueError` for `use_bias=True`, a `hidden_act`
other than `silu`, a `quantization_config`, and a `neuron_config` quantization
other than `bf16`. `_validate_engine_config` raises `ValueError` for a block
size other than 32, a KV cache dtype other than `auto` and `bfloat16`, prefix
caching and a speculative config, and `_select_implementation` raises
`ValueError` for a serving dtype other than bfloat16. The model raises
`ValueError` for a TP degree that does not divide the channels or the
vocabulary (see Parallelism).
