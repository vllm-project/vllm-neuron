# Zamba2: architecture and feature status

This card describes the implementation in this folder and the tests under
`../test/` that cover it.

## Architecture

`Zamba2ForCausalLM` is the layout of `Zyphra/Zamba2-7B-Instruct`: 81 layers,
hidden size 3,584, a vocabulary of 32,000 and an LM head tied to the token
embeddings. Each layer is an RMSNorm, a Mamba2 mixer and a residual add. 13 of
the layers (`hybrid_layer_ids` 6, 11, 17, ..., 77) first run a shared
transformer block:

- **Shared block.** The block reads `cat([h, embed])` (width 7,168: the
  hidden state and the token embedding of the same position), applies an
  RMSNorm, causal attention with 32 heads of 224 and RoPE (`rope_theta`
  10,000; the softmax scale is `(224 / 2) ** -0.5`), an RMSNorm, and a gated
  GELU MLP (intermediate size 14,336). There is no residual around the block.
  Two weight sets (`num_mem_blocks` 2) alternate over the hybrid layers:
  hybrid layer `j` uses the set of hybrid layer `j % 2`, and its own LoRA
  adapter (rank 128) on the gate and up projections.
- **Per-layer linear.** A `[3584, 3584]` linear maps the block output, and
  the result is added to the mixer input (not to the residual).

The Mamba2 mixer of each layer:

- **Input projection.** `in_proj` gives the gate `z` (7,168), the conv input
  `x | B | C` (7,168 + 2 x 2 x 64) and the time step `dt` (112 heads).
- **Causal depthwise convolution.** 4 taps with a bias, then SiLU. It reads
  the last 3 conv inputs before the step (the conv state).
- **SSD scan.** 112 heads of 64 in 2 groups of `B` and `C` (state size 64):
  `state = exp(dt * A) * state + dt * B (outer) x`, `y = C . state + D * x`,
  with `A = -exp(A_log)` and `dt = softplus(dt + dt_bias)`, clamped at
  `time_step_min` (0.001) in prefill. The state of a head is `[64, 64]` FP32.
- **Output.** A grouped RMSNorm of `y * silu(z)` (2 groups), then `out_proj`.

| File | Contents |
| --- | --- |
| `config.py` | `Zamba2Config` dataclass and `from_configs`, which accepts a `PretrainedConfig`, a `config.json` path or a dict. |
| `factory.py` | The `Zamba2ForCausalLM` factory that vLLM resolves. It validates the configs and the engine settings, builds the implementation, and passes the engine's `--revision` to it. |
| `model.py` | The norms, RoPE, the shared attention and MLP, the Mamba2 mixer (prefill, decode and the weight loaders), the layers, and `Zamba2ForCausalLM` with `forward`, `get_kv_spec`, `bind_kv_cache`, `weight_mappings` and `load_weights`. |
| `state_cache.py` | The layout of the conv and SSM states in the paged cache: the block-size arithmetic, the state block of each request, and the reads and writes. |
| `mamba2_ssm.py` | The conv1d and SSD functions of one rank: the nkilib `depthwise_conv1d_implicit_gemm` kernel for the conv and the NKI kernels of `kernels/` for the SSD scan when they can run, and torch paths otherwise. The FP32 time-step softplus. |
| `kernels/` | NKI kernels: `ssd_prefill.py` (chunked SSD scan, 128-token chunks), `ssd_decode.py` (one recurrence step per sequence). |
| `attention.py` | Causal prefill attention for the 256-dim padded head: the nkilib `attention_cte` kernel, which tiles a head dimension above 128, or the torch path of `vllm_neuron.functional.flash_attention`. |
| `checkpoint.py` | `IndexedSafetensorsCheckpoint`, a `SafetensorsCheckpoint` that reads only the shards that `model.safetensors.index.json` names (see below). |
| `plugin.py` | The `vllm.general_plugins` entry point that registers the factory with vLLM in every process. |

### Load-time folds

- The adapter of hybrid layer `j` is added into its gate and up weights in
  FP32 (`W + A1_j @ A0_j`), and each hybrid layer holds its own folded copy of
  the shared block. The per-layer linear is folded into the down projection
  (`W_linear @ W_down`). The folded weights are rounded to BF16 once.
- The attention head of 224 is zero-padded to 256: dims 0-111 stay, dims
  112-223 move to 128-239, so RoPE keeps its split-half layout and a pad
  dimension (zero Q, K and V, cos 1, sin 0) changes no score or output.
- `A_log`, `D` and `dt_bias` are BF16 in the checkpoint and are kept in FP32
  (an exact cast).

With the folds and the padding, the BF16 weights of one rank are about 2.9 GB
at TP 8 (23.5 GB over the 8 ranks; the checkpoint is 14.8 GB).

### Checkpoint files

The repository of `Zyphra/Zamba2-7B-Instruct` has two shard sets: the
`*-of-00003` set that `model.safetensors.index.json` names (786 tensors, no
`lm_head.weight`), and a `*-of-00004` set with other tensor names and an
`lm_head.weight`. HF `from_pretrained` reads the indexed set only.
`IndexedSafetensorsCheckpoint` does the same: a Hub id resolves to a snapshot
of the requested revision with the index and its shards, and the reader skips
every shard that the index does not name. vLLM finds the `lm_head.weight` of
the second set and unties the embeddings in the config; `weight_mappings`
ties the LM head to the embedding when the indexed shards have no
`lm_head.weight`, as HF does.

### State in the paged cache

`get_kv_spec` declares one ordinary paged cache (`LayerSpec`, K and V) for
each of the 94 cache layers (13 attention layers and 81 mixers), all with the
attention layout of one rank: `32 / TP` KV heads of size 256. They share one
cache group and one block table. A mixer keeps the state of a request in the
first block of the request:

- The FP32 SSM state is stored as a high BF16 part in the K block and a low
  BF16 part (`s - hi`) in the V block; `hi + lo` keeps about 16 mantissa bits.
  The BF16 conv state follows the high part in the K block.
- At TP 8 the state of one request is `14 x 64 x 64` SSM values and
  `1,024 x 3` conv values, and a 64-token block holds `4 x 64 x 256` values in
  K. The state of one request fits a 64-token block at every TP degree that
  the model accepts (1, 2, 4, 8, 16), and not a 32-token block, so the model
  needs `--block-size 64`. The factory and `bind_kv_cache` refuse a block that
  is too small.
- `mamba_state_page_ids` (`vllm_neuron.model.kv_cache`) maps a padding row
  (-1 or the null block 0) and an out-of-range block to the null block 0, so
  padding rows read and write only the null block.
- A prefill step has one request (the Neuron scheduler admits one prefill per
  step) and starts from a zero state. A padding token of a prefill (slot -1 or
  a slot in the null block) gets a zero time step and a zero conv input, so it
  leaves the state unchanged. The conv state is the conv input of the last 3
  real tokens. A decode token at position 0 starts from a zero state.
- The attention writes K and V through `paged_slot_indices` (prefill) and
  `scatter_new_kv` (decode), which send padding slots to the null block.

The layout cannot share blocks between requests, so the factory refuses prefix
caching. A prefill step attends to its own tokens only and starts the state
from zero, so the factory refuses a `max_num_batched_tokens` below
`max_model_len` (a prompt prefilled in more than one step).

### Parallelism

TP shards the attention heads (`32 / TP` Q and KV heads per rank), the MLP
intermediate dimension, the Mamba heads (`112 / TP`) with their `x`, `z`,
`dt`, `A_log`, `D` and norm channels, and the vocabulary. A rank holds the
`B` and `C` columns of the group of its heads; at TP 8, 4 ranks share each of
the 2 groups, and the gated RMSNorm adds the sums of squares of its group over
the ranks. Prefill uses sequence parallelism: the embedding scatters the
tokens, each attention, MLP and mixer all-gathers its input and
reduce-scatters its output, and the backbone all-gathers after the final
norm. Decode all-reduces the outputs. The TP reductions add the BF16 partial
sums in FP32. The TP degree must divide the 32 heads, the 112 Mamba heads,
the intermediate size and the vocabulary, and must divide or be a multiple of
the 2 groups; the factory raises `ValueError` otherwise.

### Kernels and numerics

| Phase | Operation | API |
| --- | --- | --- |
| Prefill | QKV projection, mixer in/out projections | `NF.qkv_proj` |
| Prefill | Causal attention, head 256 | `attention.causal_prefill_attention` (nkilib `attention_cte`) |
| Prefill and decode | Attention output projection | `NF.o_proj` (each 256-dim head as two 128-dim heads) |
| Prefill and decode | Shared MLP (GELU) | `NF.mlp` |
| Decode | QKV projection, RoPE and attention | `NF.attention_decode` (`W_out=None`) |
| Prefill and decode | Causal conv1d | `mamba2_conv1d_prefill`, `mamba2_conv1d_decode` (nkilib `depthwise_conv1d_implicit_gemm` in FP32; bias and SiLU in torch) |
| Prefill | SSD scan | `mamba2_ssd_prefill` (`kernels/ssd_prefill.py`) |
| Decode | SSD step | `mamba2_ssd_decode` (`kernels/ssd_decode.py`) |

The kernel grid is the configured LNC degree (`get_logical_nc_config`); each
API runs its kernel when `can_run_kernel` allows it and the shapes match, and
its torch path otherwise. The model computes in BF16. FP32 is used where the
HF reference uses it: the RMSNorm statistics, the gated RMSNorm,
`A = -exp(A_log)`, the SSD scan and its state. The time step adds `dt_bias`
in BF16 and rounds the softplus to BF16 once, as the HF reference does; the
softplus itself is FP32 (`time_step_softplus` in `mamba2_ssm.py`), with a
series of multiply and add operations for its `log1p` term, so that a time
step near 1e-3 keeps its digits on a device. The conv accumulates in FP32 and
rounds its output to BF16.

## Feature status

"Covered by" names a test in `../test/` that runs the feature. The README's
validation report has the results on vLLM Neuron 0.32.0.1.3.0.

| Feature | Status |
| --- | --- |
| Registration through the plugin entry point | Covered by `test/unit/test_loading.py` (`test_registration_contract`). On device, the serve smoke of the README validation report ran `vllm serve` with the folder installed. |
| Config parsing and the factory checks | Covered by `test/unit/test_loading.py` (the pinned `config.json` and the refused settings). |
| TP sharding of every layer | Covered by `test/unit/test_loading.py` on the meta device at TP 1, 2, 4, 8 and 16, and refused at TP 3 and 32. |
| Cache declaration, binding and block size | Covered by `test/unit/test_loading.py` (`test_kv_spec`, `test_bind_kv_cache_checks_the_block_shape`, `test_required_block_size`). |
| State layout: round trip, padding rows, whole-block writes | Covered by `test/unit/test_state_cache.py`. |
| Checkpoint mappings, folds and padding | Covered by `test/unit/test_loading.py` (every parameter maps to indexed tensors and every indexed tensor is read; the attention, MLP and mixer loaders against mock slices; `test_full_model_load` at TP 2 on CPU). |
| Indexed shard set only | Covered by `test/unit/test_loading.py` (`test_checkpoint_reader_reads_indexed_shards`) and by the decoy shard set of the tiny checkpoint in `test/unit/test_tiny_e2e.py`. |
| Mixer prefill and decode with padding tokens and padding rows | Covered on CPU by `test/unit/test_components.py` (TP 1 against the HF mixer and its cache, FP32). |
| Time-step softplus (FP32, one BF16 rounding) | Covered on CPU by `test/unit/test_components.py` (`test_time_step_softplus`). |
| Full prefill, decode and the logits | Covered on CPU by `test/unit/test_tiny_e2e.py` (TP 2 and LNC 1, Model Runner V1 eager and Model Runner V2 compiled, the Mamba2 kernels in the simulator and the torch paths, one and two Mamba2 groups), and on device by `test/integration/test_model.py` (TP 8 and LNC 1, two short prompts with 16 decoded tokens each, batch 1 and batch 4). |
| Kernels: the nkilib conv1d (`depthwise_conv1d_implicit_gemm`) and wide-head attention (`attention_cte`) kernels, and the SSD prefill and decode kernels of `kernels/` | Covered on CPU in the NKI simulator by `test/unit/test_kernels_simulator.py` (TP 8 shapes, LNC 1 and 2) and `test/unit/test_tiny_e2e.py`. On device, `test/integration/test_model.py` runs them at TP 8 and LNC 1. |
| SSD chunk boundaries (prompts over 128 tokens) | Covered on CPU by `test/unit/test_kernels_simulator.py` (200 tokens) and `test/unit/test_tiny_e2e.py` (a 300-token prompt). Untested for accuracy on device: the long-prompt serve smoke prefills 1,462 tokens on device and checks no logits. |
| Prompts longer than the two short prompts | Untested for accuracy on device, up to the 2,048-token model length. The long-prompt serve smoke (1,462 prompt tokens and 512 generated tokens) checks only the token counts and the finish reason. |
| Model lengths other than 2,048 | Untested. The checkpoint config sets `max_position_embeddings` 4,096. |
| Full-vocabulary logprobs (`max_logprobs=-1`, `raw_logits`) and greedy on-device sampling | Covered on CPU by `test/unit/test_tiny_e2e.py`, and used on device by `test/integration/test_model.py`. |
| Prefix caching, chunked prefill, speculative decoding | Not supported. The factory refuses them. |
| Prompt embeddings | Not supported. `forward` raises `ValueError`. |
| Non-greedy on-device sampling | Untested. |
| Quantization, FP8 KV cache, a serving dtype other than BF16 | Not supported. The factory refuses them. |
| LoRA, data parallelism | Not implemented. |
| Trn3 | Not tested. |

## Configurations the factory rejects

`_validate_config` raises `ValueError` for a dtype other than bfloat16, a
`quantization_config`, a `neuron_config` quantization other than `bf16`, a TP
degree that does not divide the heads, the Mamba heads, the intermediate size
or the vocabulary, or that does not align with the Mamba groups, an odd
attention head dimension or one above 256, an empty `hybrid_layer_ids`,
`hidden_act` other than `gelu`, `use_mem_rope` false, `use_long_context` true,
`use_shared_attention_adapter` true, `use_shared_mlp_adapter` false,
`add_bias_linear` true and `use_conv_bias` false. `_validate_engine_config`
raises `ValueError` for a KV cache dtype other than `auto` and `bfloat16`, a
block size that does not hold the state of one request, prefix caching, a
speculative config, and `max_num_batched_tokens` below `max_model_len`.
