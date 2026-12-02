# Step1 on vLLM Neuron

This directory holds the `Step1ForCausalLM` implementation for the native
route (`neuron_native`) of vLLM Neuron 0.32.0.1.3.0. The target checkpoint is
the LLM of `stepfun-ai/Step-Audio-EditX` (`model_type: step1`). The model
takes token IDs and returns next-token logits. Step-Audio-EditX feeds it text
tokens and discrete audio tokens (the `<audio_N>` ids of the tokenizer); the audio
tokenizer and the audio decoder of Step-Audio-EditX are not part of this
folder, and the tests send text prompts only.

| File | Content |
|---|---|
| `__init__.py` | Exports the factory and the config. |
| `plugin.py` | `register()`, the `vllm.general_plugins` entry point. |
| `factory.py` | The registered class. It validates the model and engine configs and builds `model.py`. |
| `config.py` | `Step1Config.from_configs(hf_config, neuron_config)`. |
| `model.py` | ALiBi bias, attention, MLP, decoder layer, backbone, LM head, KV spec, weight loading. |
| `attention_bias_kernel.py` | Flash attention with a dense position-bias input, adapted from `vllm_neuron/functional/attention/attention_cte.py` (see below). |

## Architecture

| Parameter | Step-Audio-EditX |
|---|---|
| Layers | 32 |
| Hidden size | 3072 |
| Attention | GQA: 48 Q heads, 4 KV heads (`num_attention_groups`), head dim 64 |
| MLP | SwiGLU (`down(silu(gate) * up)`), intermediate size 8192 |
| Norm | Pre-norm RMSNorm with weight, epsilon 1e-5 |
| Position | Square-root ALiBi, no RoPE |
| Bias | None on any projection |
| LM head | Not tied to the embedding |
| Vocabulary | 74,752, with 9,216 audio tokens (`<audio_0>` to `<audio_9215>`) |
| Context in `config.json` | `max_seq_len` 32,768 |
| Compute dtype | BF16 (the checkpoint stores BF16) |

The ALiBi bias of head `h` for query position `i` and key position `j <= i`
is `-slope[h] * sqrt(i - j)`, added to the scaled score. The 48 slopes come
from the formula of `build_alibi_cache` in the checkpoint's
`modeling_step1.py`: 32 slopes `2^(-8k/32)` and 16 slopes `2^(-4(2k-1)/32)`.
vLLM's own `Step1ForCausalLM` uses the same slopes (`use_alibi_sqrt=True`).

## Attention with a position bias

The plugin's fused decode kernel (`NF.attention_decode`) and its segmented
prefill kernel have no bias input, and `NF.flash_attention` does not pass one.
The NKI `attention_cte` kernel that `NF.flash_attention` calls has a
`position_bias` input. `attention_bias_kernel.py` adds the bias path on top of
the plugin module; it imports the jitted kernel and the kernel limits from
`vllm_neuron/functional/attention/attention_cte.py` and copies no other
function of it:

- `flash_attention_with_bias` computes `softmax(scale * Q @ K^T + bias) @ V`
  with no causal mask. The model builds one bias per step, in FP32 from the
  slopes of the rank, cast to BF16. The bias holds the ALiBi term and the
  mask: a masked score gets `-30000`, a finite value, because the kernel needs
  finite inputs.
- The kernel path needs a query length that is a multiple of 128 and a bias
  whose shape matches Q and K. It keeps every real query row out of the first
  128-row query tile of a kernel batch item: each 128-row query group goes to
  rows 128-255 of its own kernel batch item, after a zero pad group, and the
  pad rows are dropped from the output. This doubles the kernel work of the
  bias path. It is the layout that the integration test runs; the kernel with
  real query rows in the first tile is not tested.
- The kernel runs on the grid of the process's LNC degree
  (`get_logical_nc_config()`), as the plugin's `NF.flash_attention` does.
- Other inputs, and CPU mode, use a PyTorch fallback that keeps the scores,
  the bias add and the softmax in FP32, as the kernel does
  (`softmax_dtype=float32`), and the product with V in BF16.

Prefill passes the bias `[heads, T, T]` of the bucket. Two tokens see each
other only when the key comes first and both are in the same sequence, which
the bias tests with the positions. A bucket pad token repeats the last
position and sees only itself. The size of the prefill bias grows with the
square of the prefill bucket: at TP 8 and a 2,048-token bucket it is
`6 x 2048 x 2048` BF16 values (48 MiB) per rank, and the kernel path packs it
to twice that size.

Decode gathers the paged K and V cache of each request and calls the same
kernel. Each kernel batch item is one (request, KV head) pair; its query rows
are the Q heads of that KV head, padded to 128. The decode bias
`[requests x KV heads, 128, context]` masks the keys after the position of the
request, which also masks the null block (-1 entries of the block table).

## Parallelism and paths

- Tensor parallelism shards the Q heads, the MLP width (8192) and the
  vocabulary. With TP larger than 4, each KV head is on `TP / 4` ranks. The
  ALiBi slopes are sharded with the Q heads. The model rejects a TP degree
  that does not divide the 48 heads, the MLP width or the vocabulary, or that
  neither divides nor is a multiple of the 4 KV heads: for Step-Audio-EditX
  the valid degrees are 1, 2, 4, 8 and 16.
- Prefill uses sequence parallelism: each rank holds `T / TP` tokens, and the
  padded prefill length must be larger than TP and divisible by it.
- The projections use `NF.qkv_proj`, `NF.o_proj` and `NF.mlp`. The TP partial
  sums of the output projection and of the MLP are reduced in FP32 and cast
  back to BF16 once, so the sum is rounded once, as in an unsharded
  projection.
- The LM head is column parallel. With on-device sampling, the sampler runs
  on the vocabulary shards and the logits are gathered when logprobs are
  requested.

## KV cache writes and prefill

- Prefill and decode write the new K and V into the paged cache through
  `paged_slot_indices` of `vllm_neuron.model.kv_cache`, which sends a pad slot
  (-1) to the null block.
- The prefill path attends only to the tokens of its own step, and Step1 has
  no segmented prefill (the segmented kernel has no bias input). So every
  prompt must prefill in one step: `factory.py` rejects an engine whose
  `max_num_batched_tokens` is smaller than `max_model_len`, and a Neuron
  config with `kv_segment_size_buckets`. The plugin needs segmented prefill
  for prefix caching, so prefix caching must be off.

## Feature status

"CPU unit tests" means a test in `test/unit/` that ran in CPU mode
(`VLLM_NEURON_CPU_MODE=1`) on vLLM Neuron 0.32.0.1.3.0, through the PyTorch
fallbacks of the kernels. The NKI kernels do not run in CPU mode. "Device
integration test" means both cases of `test/integration/test_model.py`
(batch 1 and batch 4, 2,048-token model length, prompts of 7, 12 and 2,002
tokens with 16 generated tokens each) at TP 8 and LNC 1 on one
`trn2.48xlarge` with vLLM Neuron 0.32.0.1.3.0. "Serve smoke" means the
`vllm serve` requests of the validation report in `../README.md`, on the
same instance and version.

| Feature | Status | Covered by |
|---|---|---|
| BF16 compute, BF16 checkpoint | Implemented | Device integration test, serve smoke, CPU unit tests (`test_tiny_model.py`) |
| Square-root ALiBi bias (prefill, decode, padding) | Implemented | Device integration test (query-key distances up to 2,016), CPU unit tests (`test_alibi.py`, `test_tiny_model.py`) |
| Bias path of the `attention_cte` kernel | Implemented | Device integration test and serve smoke (the kernel itself runs only on device); CPU unit tests of the eligibility rules and the query group packing with a stand-in kernel (`test_attention_bias_kernel.py`) |
| TP 8 at LNC 1 | Implemented | Device integration test, serve smoke |
| TP 1, 2 and 4 | Implemented | CPU unit tests only (tiny model) |
| TP 16 | Implemented | Not tested |
| Batch 1 and batch 4 | Implemented | Device integration test (batch 1 and batch 4); serve smoke at `--max-num-seqs 4` (one request of 3 prompts); batch 2 decode in the CPU unit tests |
| Context up to 2,048 tokens | Implemented | Device integration test (a 2,002-token prompt and 16 generated tokens at a 2,048-token model length); serve long-prompt smoke (1,855 prompt tokens and 128 generated tokens, not checked against a reference) |
| Context above 2,048 tokens | Accepted up to 32,768 | Not tested |
| Pad slots (-1) in prefill and decode | Implemented | CPU unit tests (`test_pad_slots_keep_live_kv`) |
| Split prefill, segmented prefill, prefix caching | Rejected at construction | CPU unit tests (`test_config.py`) |
| Quantized checkpoints, bias, tied embeddings, non-BF16 checkpoints | Rejected at construction | CPU unit tests (`test_config.py`) |
| FP8 KV cache | Not implemented | Not tested |
| Speculative decoding | Rejection-sampler branch present | Not tested |
| `inputs_embeds` | Rejected in `forward` | Not tested |
| Pipeline parallelism, LoRA | Not implemented | Not tested |
| Audio input and output (Step-Audio-EditX tokenizer and decoder) | Not in this folder | Not tested |
