# FalconMamba: architecture and feature status

This card describes the implementation in this folder and the tests under
`../test/` that cover it.

## Architecture

`FalconMambaForCausalLM` is the layout of `tiiuae/falcon-mamba-7b`: 64 layers,
hidden size 4,096, 8,192 mixer channels, a vocabulary of 65,024 and an LM head
with its own weight (`tie_word_embeddings` is false). The model has no
attention and no position encoding. Each layer is an RMSNorm, a selective
state space mixer and a residual add in FP32 (`residual_in_fp32`). A final
RMSNorm (`norm_f`) comes before the LM head.

The mixer of each layer is a Mamba-1 mixer with three extra norms:

- **Input projection.** `in_proj` gives `x` and the gate `z`, each of width
  `intermediate_size` (8,192).
- **Causal depthwise convolution.** `conv1d` has `conv_kernel` (4) taps and a
  bias, followed by SiLU. It reads the last 3 inputs `x` before the step (the
  conv state) and the inputs of the step.
- **Time step, B and C.** `x_proj` gives the low-rank time step
  (`time_step_rank` 256) and the input-dependent `B` and `C` (`state_size`
  16). A weightless RMSNorm (`mixer_rms_eps` 1e-6) applies to each of the
  three. `dt_proj`, its bias and softplus give the time step `dt` of each
  channel.
- **Selective scan.** The scan runs the recurrence
  `state = exp(dt * A) * state + dt * B * x` with `A = -exp(A_log)`, keeps a
  `[8192, 16]` FP32 state (the SSM state), and gives
  `y = C . state + D * x`.
- **Output.** `out_proj(y * silu(z))`.

| File | Contents |
| --- | --- |
| `config.py` | `FalconMambaConfig` dataclass and `from_configs`, which accepts a `PretrainedConfig`, a `config.json` path or a dict, and takes the serving dtype from the engine. |
| `factory.py` | The `FalconMambaForCausalLM` factory that vLLM resolves. It validates the configs and the engine settings, and builds the implementation. |
| `model.py` | The RMSNorms, the mixer (prefill, decode and its weight loaders), the block, the backbone, and the `FalconMambaForCausalLM` with `forward`, `get_kv_spec`, `bind_kv_cache`, `checkpoint_mappings` and `load_weights`. |
| `state_cache.py` | The layout of the conv and SSM states in the paged cache: the head count of a state block, the state block of each request, and the reads and writes. |
| `mamba_ops.py` | The scan pieces: the decay `exp(dt * A)`, the time-step softplus, the operands of the recurrence, and the recurrence itself on the nkilib NKI kernel `nkilib.experimental.scan.linear_scan` or a torch loop. |
| `plugin.py` | The `vllm.general_plugins` entry point that registers the factory with vLLM in every process. |

### State in the paged cache

`get_kv_spec` declares one ordinary paged cache (`LayerSpec`, K and V) for
each mixer, so the model runner plans, allocates and binds it like an
attention KV cache. The mixer keeps the state of a request in the first block
of the request:

- A block of one rank holds `heads x 32 x 128` values in K and the same in V.
  The state of one rank is `channels x (16 + 3)` FP32 values (the SSM state
  and the conv state), so `heads` is 5 at TP 8 (1,024 channels per rank).
- The FP32 values are stored as a high BF16 part in the K block and a low
  BF16 part (`x - hi`) in the V block. `hi + lo` keeps about 16 mantissa bits
  of each value. The conv state holds BF16 values, which the high part keeps
  exactly.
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

The mixer shards its 8,192 channels across tensor-parallel ranks. `in_proj`
is column-parallel on the `x` half and on the `z` half; `conv1d`, `dt_proj`,
`A` and `D` shard on the channel dimension. `x_proj` and `out_proj` are
row-parallel: each rank computes its partial sum in FP32, and an FP32
all-reduce adds them before one rounding to BF16, as one unsharded BF16
matmul rounds. The embedding and the LM head shard the vocabulary. The TP
degree must divide the 8,192 channels and the vocabulary of 65,024; the model
raises `ValueError` otherwise. At TP 8 a rank holds 1,024 channels and 8,128
vocabulary rows.

### Kernels and numerics

| Phase | Operation | API |
| --- | --- | --- |
| Prefill | Linear recurrence of the scan | `linear_recurrence` (`src/mamba_ops.py`), NKI kernel `nkilib.experimental.scan.linear_scan` |
| Decode | One step of the scan | torch (`forward_decode` in `src/model.py`) |

The kernel grid is the configured LNC degree (`get_logical_nc_config`). The
kernel runs when `can_run_kernel` allows it and the prefill has more than one
step; otherwise the FP32 torch loop runs. The convolution, the projections,
the norms, the scan operands, the contraction with `C`, the embedding and the
LM head are torch ops; the embedding and the LM head use
`VocabDimShardedEmbedding` and `ColumnParallelLinear` from `vllm_neuron.nn`,
and on-device sampling uses `vllm_neuron.nn.sampler.Sampler`.

The serving dtype is BF16, and the weights are BF16 as in the checkpoint.
`A = -exp(A_log)` is computed in FP32 on the host at load time. The mixer
rounds to BF16 where the HF `FalconMambaMixer` in BF16 rounds: the `in_proj`
outputs `x` and `z`, the conv output (after its bias), the `x_proj` output,
the three norm outputs, the `dt_proj` output, the time step after its bias
and after the softplus, the scan state before the contraction with `C`, the
contraction, the gated output and the `out_proj` output. In a decode step it
also rounds `D * x` and the sum and the product of the gate, as the HF
single-step update does. The matmuls and the conv sum in FP32 and round one
time. The norms, the softplus, the decay, the recurrence and the residual
stream compute in FP32, as in HF. `exp_nonpositive` computes the decay with a
Taylor series for `|dt * A| < 0.25`, and `time_step_softplus` computes the
softplus with a series for its `log1p` term, so that a small decay exponent
and a small time step keep FP32 accuracy on a device.

## Feature status

"Covered by" names a test in `../test/` that runs the feature. The README's
validation report has the results on vLLM Neuron 0.32.0.1.3.0.

| Feature | Status |
| --- | --- |
| Registration through the plugin entry point | Covered by `test/unit/test_loading.py` (`test_registration_contract`), and used on device by the `vllm serve` smokes of the validation report (after `pip install --no-deps -e contrib/models/falcon_mamba`). |
| Config parsing and the factory checks | Covered by `test/unit/test_loading.py` (the pinned `config.json` and the refused settings). |
| TP sharding of every layer | Covered by `test/unit/test_loading.py` on the meta device at TP 1, 2, 4, 8 and 16, and refused at TP 127 and 1024. |
| State cache declaration and binding | Covered by `test/unit/test_loading.py` (`test_kv_spec` at TP 1, 2, 4 and 8, `test_bind_kv_cache_checks_the_block_shape`). |
| State layout: round trip, padding rows, whole-block writes | Covered by `test/unit/test_state_cache.py`. |
| Checkpoint mappings and the `in_proj` and `A` loaders | Covered by `test/unit/test_loading.py`: every parameter has a checkpoint tensor, every HF tensor is read (untied and tied), the parameters map onto the 643 tensors of the checkpoint index, and the loaders give the shard of each rank. |
| `load_weights` | Covered by `test/unit/test_loading.py` (`test_full_model_load`, TP 2 on CPU, every shard against the safetensors file), and run by the model runner in `test/unit/test_tiny_e2e.py`. |
| Mixer prefill and decode with padding tokens and padding rows | Covered on CPU by `test/unit/test_components.py` (TP 2, against the HF mixer in FP32 and BF16 through its cache). |
| Full prefill, decode and the logits | Covered on CPU by `test/unit/test_tiny_e2e.py` (TP 2, Model Runner V1 eager and Model Runner V2 compiled, through the NKI kernel in the simulator and through the torch loop), and on device by `test/integration/test_model.py` (TP 8 and LNC 1 on the V2 Neuron model runner, prompts of 6 and 11 tokens with 16 decoded tokens each, batch 1 and batch 4). |
| Linear scan NKI kernel | Covered on CPU in the NKI simulator by `test/unit/test_components.py` and `test/unit/test_tiny_e2e.py`. On device, `test/integration/test_model.py` and the `vllm serve` smokes run it at TP 8 and LNC 1. |
| Decay and softplus accuracy | Covered on CPU by `test/unit/test_components.py` against FP64. |
| Chunked prefill (the state hand-off between prefill steps) | Covered on CPU by `test/unit/test_components.py` and `test/unit/test_tiny_e2e.py` (a 150-token prompt in three 64-token steps). Untested on device. |
| Prompts longer than the two short prompts | Untested for accuracy on device, up to the 2,048-token model length. The long-prompt serve smoke (a 1,450-token prompt in one prefill step and 512 greedy tokens) checks only the token counts and the finish reason. |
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
