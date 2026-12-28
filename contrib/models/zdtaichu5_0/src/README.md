# ZDTaichu5.0: architecture and feature status

This card describes the implementation in this folder and the tests under
`../test/` that cover it.

## Architecture

`TaichuAI/ZDTaichu5.0-9B` is a vision-language checkpoint: a C-RADIO vision
encoder and a projector in front of a Qwen3.5 text decoder. The checkpoint
config keeps the text decoder config in `llm_config` (`qwen3_5_text`), and
the text decoder weights under the `language_model.` key prefix. This
implementation serves the text decoder only; the vision tensors stay unread.

The text decoder has 32 layers, hidden size 4,096, a vocabulary of 248,320
and an LM head separate from the token embeddings. Every fourth layer (3, 7,
..., 31) is full attention; the other 24 layers are gated delta net (GDN)
linear attention. Each layer is a zero-centered RMSNorm (`norm(x) * (1 + w)`),
the mixer, a residual add, a second zero-centered RMSNorm, a SiLU-gated MLP
(intermediate size 12,288) and a residual add.

- **Attention layer.** 16 Q heads and 4 KV heads of width 256. `q_proj` gives
  a `[q | gate]` pair for each Q head. A zero-centered RMSNorm on each Q and K
  head, then RoPE (theta 10,000,000) on the first 64 of the 256 dims of each
  head. The checkpoint config sets interleaved mRoPE; for text tokens the
  three position components are equal, so it is standard RoPE. The attention
  output is multiplied by `sigmoid(gate)` before `o_proj`.
- **GDN layer.** `in_proj_qkv` gives `[q | k | v]` (16 key heads and 32 value
  heads of width 128, 8,192 channels), followed by a causal depthwise
  convolution (4 taps, no bias) and SiLU. `in_proj_a` and `in_proj_b` give
  the log decay `g = -exp(A_log) * softplus(a + dt_bias)` and the update gate
  `beta = sigmoid(b)` of each value head. The gated delta rule runs on the
  L2-normalized `q` and `k` (each key head serves two value heads) and keeps a
  `[128, 128]` FP32 state for each value head. A gated RMSNorm
  (`w * norm(o) * silu(z)`, `z` from `in_proj_z`) on each value head comes
  before `out_proj`.

| File | Contents |
| --- | --- |
| `config.py` | `ZDTaichu5_0Config` dataclass and `from_configs`, which accepts the wrapper config object, a `config.json` path, a dict or the text decoder config alone; `check_tp_size`; `gdn_state_layout`, the per-rank GDN state of one layer. |
| `factory.py` | The `ZDTaichu5_0_ForConditionalGeneration` factory that vLLM resolves. It declares the hybrid interface (`is_hybrid`, `get_mamba_specs_from_config`), validates the configs and the engine settings, and builds the implementation. |
| `model.py` | The norms, the partial RoPE, the attention layer, the GDN mixer, the MLP, the decoder, and `ZDTaichu5_0ForCausalLM` with `forward`, `get_kv_spec`, `bind_kv_cache`, `checkpoint_mappings` and `load_weights`. |
| `plugin.py` | The `vllm.general_plugins` entry point that registers the factory with vLLM in every process. |

The folder vendors no plugin code: the kernels, the cache helpers and the
recurrent state page access come from `vllm_neuron.functional`,
`vllm_neuron.functional.gated_delta_net`, `vllm_neuron.functional.recurrent_state`
and `vllm_neuron.model.kv_cache` of vLLM Neuron 0.32.0.1.3.0.

### Caches

`get_kv_spec` declares one entry for each layer, in layer order:

- An attention layer has a `LayerSpec`: a paged BF16 K/V cache with the KV
  heads of the rank, head size 256. The model writes the K and V of each
  token itself; `paged_slot_indices` (`vllm_neuron.model.kv_cache`) sends a
  padding slot (-1, or the null block 0) to the null block.
- A GDN layer has a `RecurrentLayerSpec` with two states (`gdn_state_layout`):
  the conv state `[conv channels / TP, 3]` in BF16 (the last three inputs of
  the convolution) and the recurrent state `[value heads / TP, 128, 128]` in
  FP32. At TP 8 a state page is 268,288 bytes. The factory reports the same
  page to vLLM (`get_mamba_specs_from_config`), and vLLM makes the attention
  block large enough that one attention page holds one state page.
- The KV block size must be a power of two: `attention_block_tkg` splits each
  block so that every core reads a multiple of 128 blocks, and the split
  length must be at most 8 or a multiple of 8. `bind_kv_cache` refuses
  another block size. Without `--block-size`, vLLM picks 288 tokens at TP 8,
  so the tested configuration passes `--block-size 512`: 512 is the smallest
  power of two whose attention page (524,288 bytes at TP 8) holds the
  268,288-byte state page, and vLLM pads the state page to the attention
  page. The kernel can split the context across the cores of the logical
  NeuronCore, so the decode block table is padded with block 0 to a multiple
  of LNC blocks and to a context of a multiple of 128 * LNC tokens.

Model Runner V2 keeps one state page for each request, and gives each GDN
layer the read page, the write page and the cold flag of each request row in
the layer metadata. The mixer reads the states with `read_mamba_state_pages`
(a cold row, a new request, reads zeros) and writes them with
`write_mamba_state_pages`; a padding row has the null page, which it reads as
zeros and does not write.

A prefill step has one request (the Neuron scheduler admits one prefill per
step), right-padded to the prefill bucket. A padding token gets the gates
`g = 0` and `beta = 0`, so it keeps the recurrent state, and the new conv
state is the last three inputs up to the last real token. A prefill step
attends to its own tokens only, so the factory refuses the settings in which a
prompt prefills in more than one step (see the last section).

### Parallelism

TP shards the attention Q heads (each rank keeps a copy of one KV head when
the TP size is a multiple of 4), the GDN key and value heads with the
convolution channels of their `[q | k | v]`, the MLP intermediate size and
the vocabulary of the embedding and the LM head. The prefill runs sequence
parallel: the embedding scatters the tokens, each mixer and MLP all-gathers
its input and reduce-scatters its output, and the final norm output is
all-gathered. The decode all-reduces the output of each mixer and MLP.
`check_tp_size` accepts TP 1, 2, 4, 8 and 16 for the 9B config and raises
`ValueError` otherwise. At TP 8 a rank has 2 Q heads, a copy of one KV head,
2 GDN key heads and 4 GDN value heads.

### Kernels and numerics

| Phase | Operation | API |
| --- | --- | --- |
| Prefill and decode | Input projections | `NF.qkv_proj` with no norm |
| Prefill and decode | Output projections, MLP | `NF.o_proj`, `NF.mlp` |
| Prefill | Attention | `NF.flash_attention`; the QK norm and the partial RoPE run in torch before it |
| Decode | Attention | `NF.attention_decode` (nkilib `attention_block_tkg`) with the QKV projection, the QK norm and the partial RoPE in the kernel; `scatter_new_kv` writes the new K and V |
| Prefill and decode | GDN convolution | `gdn_conv1d` (nkilib `gdn_conv1d`) |
| Prefill | Gated delta rule | `gdn_prefill` (nkilib `gdn_cte`) |
| Decode | Gated delta rule and gated norm | `gdn_decode` (nkilib `gdn_tkg`) |

Each call takes the NKI kernel when the kernel accepts the shapes (on Neuron,
or on CPU with the NKI simulator) and the torch path otherwise. The torch
paths are those of the `NF` functions, the reference functions
`chunked_gated_delta_rule` and `recurrent_gated_delta_rule` of
`vllm_neuron.functional.gated_delta_net`, and, in `model.py`, the causal
convolution and the decode attention: the torch path of `NF.attention_decode`
rotates the whole head, so it does not apply the 64-dim partial RoPE. The
prefill attention of `NF.flash_attention` takes its torch path at head width
256 (the wrapper sends a head wider than 128 to torch).

The weights are BF16, except `A_log` and `dt_bias`, which are FP32
parameters (the checkpoint stores them in BF16). The norm statistics, the
gates `g` and `beta`, the recurrent state and the softmax are FP32. The conv
state is BF16, as its inputs are.

## Feature status

"Covered by" names a test in `../test/` that runs the feature. The README's
validation report has the results on vLLM Neuron 0.32.0.1.3.0.

| Feature | Status |
| --- | --- |
| Registration through the plugin entry point, the hybrid interface | Covered by `test/unit/test_loading.py` (`test_registration_contract`). The `vllm serve` smokes of the validation report load the model through the entry point. |
| Config parsing and the factory checks | Covered by `test/unit/test_loading.py` (the pinned config and the refused settings). |
| TP sharding of every layer | Covered by `test/unit/test_loading.py` on the meta device at TP 1, 2, 4, 8 and 16, and refused at TP 3 and 32. |
| Cache declaration and binding | Covered by `test/unit/test_loading.py` (`test_kv_spec` at TP 2 and 8, `test_bind_kv_cache`). |
| Checkpoint mappings and the fused loaders | Covered by `test/unit/test_loading.py`: every parameter has checkpoint tensors, every HF text decoder tensor is read, and the attention and GDN loaders rebuild the shard of each rank at TP 2 and 8. |
| `load_weights` | Covered by `test/unit/test_loading.py` (`test_full_model_load`, TP 2 on CPU, against the safetensors files), and run by the model runner in `test/unit/test_tiny_e2e.py`. |
| GDN mixer: prefill with padding tokens, batched decode with a padding row, the state pages | Covered on CPU by `test/unit/test_components.py` (TP 1, against the HF layer in FP32 and BF16, through the torch paths and through the NKI kernels in the simulator). |
| Attention layer: prefill, batched decode, KV writes with padding slots | Covered on CPU by `test/unit/test_components.py` (the same setup). |
| Full prefill, decode and the logits | Covered on CPU by `test/unit/test_tiny_e2e.py` (TP 2, Model Runner V2, 256-token KV blocks, batch 1 and 2, through the NKI kernels in the simulator and through the torch paths), and on device by `test/integration/test_model.py` on vLLM Neuron 0.32.0.1.3.0 (TP 8, LNC 1 and 512-token KV blocks, prompts of 6 and 11 tokens with 16 decoded tokens each, batch 1 and batch 4, each batch row with the same prompt). |
| Prompts longer than the two short prompts | Untested for accuracy on device, up to the 2,048-token model length. The long-prompt serve smoke (1,456 prompt tokens, 512 generated tokens) checks only the token counts and the finish reason. |
| Different prompts in one decode batch on device | Run only in the serve smoke request with three prompts, without a reference comparison. |
| Model lengths other than 2,048, up to the 262,144 positions of the config | Untested. |
| Full-vocabulary logprobs (`max_logprobs=-1`, `raw_logits`) and greedy on-device sampling | Covered on CPU by `test/unit/test_tiny_e2e.py`, and used on device by `test/integration/test_model.py`. |
| Image and video inputs | Not implemented. The vision encoder and the projector are not part of this implementation. |
| Prefix caching, chunked or segmented prefill, speculative decoding | Not supported. The factory refuses them. |
| Prompt embeddings | Not supported. `forward` raises `NotImplementedError`. |
| Non-greedy on-device sampling | Untested. |
| Quantization, FP8 KV cache, a serving dtype other than BF16 | Not supported. The factory refuses them. |
| LoRA, data parallelism | Not implemented. |
| LNC 2 | The decode block-table padding is covered by `test/unit/test_loading.py` at LNC 1 and 2. Untested on device. |
| Trn3 | Not tested. |

## Configurations the factory rejects

`_validate_config` and `ZDTaichu5_0Config` raise `ValueError` for a
`quantization_config`, a `neuron_config` quantization other than `bf16`, a
text decoder dtype other than BF16, tied embeddings, an attention bias, a RoPE
type other than `default`, a `hidden_act` other than `silu`, and a
`layer_types` list without an attention layer or without a GDN layer.
`_validate_engine_config` raises `ValueError` for a serving dtype other than
BF16, a KV cache dtype other than `auto` and `bfloat16`, a
`--mamba-cache-dtype` other than `auto` and `bfloat16`, a
`--mamba-ssm-cache-dtype` other than `auto` and `float32`, prefix caching, a
speculative config, `kv_segment_size_buckets` in `neuron_config`, and a
`--max-num-batched-tokens` smaller than `--max-model-len`. The model raises
`ValueError` for a TP degree that does not divide the heads (see
Parallelism).
