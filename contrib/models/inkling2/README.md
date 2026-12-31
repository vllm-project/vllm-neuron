# Contrib Model: Inkling 2 Mini (text)

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (architecture
`Inkling2LoopForConditionalGeneration`) is a looped mixture-of-experts transformer: 24 decoder layers, of which the
middle 12 (layers 6 to 17) run three times with shared weights, so a token visits 48 layers. Layers 5, 11, 17 and 23
attend the whole context; the other 20 attend a 1024-token sliding window. There is no RoPE: position comes from a
learned, input-dependent relative-position bias over distances 0 to 1023, short causal convolutions on the keys,
values and sublayer outputs, and a log scaling of the queries in the full-attention layers. Each layer also has
per-token attention sinks, a sigmoid output gate, attention residuals across depth (learned queries over block
states), and an MoE of 128 experts (top 8) with a softcapped SwiGLU. From the second pass on, each core layer's
inputs are gated with messages read from the previous pass.

This folder serves the text decoder with vLLM on AWS Trainium2 through the `vllm-neuron` plugin, on one
`trn2.3xlarge` (TP=8, one rank per physical NeuronCore). The checkpoint stores the experts in NVFP4 (layers 0 to 19)
and MXFP8 (20 to 23); this model dequantizes them to bf16 when it loads them, as Hugging Face transformers does, and
runs bf16 activations. Images are served when an `encoder_neuron_config` is given (see [Images](#images); validated
in CPU mode only so far). The speculative-decoding draft is not loaded.

> **Note:** Contrib models are community contributions and may have limited testing or performance optimization
> compared to the officially-supported models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Use a Neuron environment with `vllm-neuron` 0.29.0.1.2.0, for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.29.0.1.2.0-neuronx-py314-sdk2.33.0-ubuntu26.04`, then
install this model. The install adds a `vllm.general_plugins` entry point that registers the architecture (and the
`inkling2_loop` config class, which the image's transformers 5.17 predates) in every vLLM process:

```bash
pip install -e contrib/models/inkling2
```

Download the checkpoint at the revision this model was tested with (`7a67ae2`; the repository has changed several
times since its release, the later revisions in its README and evaluation files only):

```bash
hf download thinkingmachines/Inkling-2-Mini --revision 7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6 --local-dir /models/Inkling-2-Mini
```

The checkpoint declares ModelOpt NVFP4 quantization, which vLLM would try to apply. Serve a view of it without the
quantization metadata (symlinks; the original directory is not modified):

```bash
contrib/models/inkling2/examples/prepare_checkpoint.sh /models/Inkling-2-Mini /models/Inkling-2-Mini-bf16
```

Serve at logical NeuronCore config 1, one rank per physical core:

```bash
export NEURON_LOGICAL_NC_CONFIG=1 NEURON_SKIP_EFA_AFFINITY=1
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.10
vllm serve /models/Inkling-2-Mini-bf16 --served-model-name inkling \
  --tensor-parallel-size 8 --max-model-len 16384 --max-num-seqs 2 --max-num-batched-tokens 256 \
  --block-size 256 --gpu-memory-utilization 0.90 --no-enable-prefix-caching --optimization-level 3 \
  --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [256], "num_seqs_buckets": [2],
                        "on_device_sampling_config": {"all_greedy": true}}}'
```

- `--no-enable-prefix-caching` is kept in these flags because prefix caching with this model has not been measured.
  The default and `hybrid` layouts address each request's convolution windows by the block of its last token, so
  `factory.py` refuses prefix caching only for `state_mode: "wide"`.

### `state_mode`: prefill-optimized or decode-optimized

The short-convolution windows can be stored three ways, chosen with `"state_mode"` in the `neuron_config` (or the
`INKLING2_STATE_MODE` environment variable). The three layouts give the same outputs. They trade decode latency
against KV-pool size and prefix caching. Measured on one trn2.3xlarge, 4k context (`--max-model-len 4096
--max-num-seqs 8`, `num_seqs_buckets: [2, 4, 8]`), random 1024-token prompts and 1024 output tokens:

| `state_mode` | `--block-size` | TPOT, 1 / 2 / 8 clients | output tokens/s, 8 clients | KV pool (cap 0.10) | prefix caching |
|---|---|---|---|---|---|
| `sliding` (default) | 128 | 62.1 / 62.7 / 104.7 ms | 72.2 | 76,747 tokens | allowed |
| `hybrid` | 256 | 30.6 / 30.6 / 82.8 ms | 91.5 | 38,400 tokens | allowed |
| `wide` | 256 | as `hybrid` | as `hybrid` | 38,400 tokens | refused |

- `sliding` declares the 40 sliding-window layer visits as sliding-window KV layers, so the runner frees their
  blocks outside the 1024-token window. This doubles the KV pool. The windows are split over narrow state layers,
  one scatter each a step, which is what makes its decode slower.
- `hybrid` and `wide` keep the windows in one wide state layer (two scatters a step). vLLM gives every KV-cache
  group one page size, and a page that wide would push the block size past what the plugin's sliding-window path
  supports, so these modes declare every attention visit full-attention: no blocks are freed. Run them at
  `--block-size 256`.
- `sliding` and `hybrid` address a request's windows by the block of its last token, so two requests that share a
  cached prefix never share a window. `wide` addresses them by the request's first block, and `factory.py` refuses
  it with prefix caching.

```bash
vllm serve /models/Inkling-2-Mini-bf16 --served-model-name inkling \
  --tensor-parallel-size 8 --max-model-len 4096 --max-num-seqs 8 --max-num-batched-tokens 256 \
  --block-size 256 --gpu-memory-utilization 0.90 --no-enable-prefix-caching --optimization-level 3 \
  --additional-config '{"neuron_config": {"state_mode": "hybrid", "num_batched_tokens_buckets": [256],
                        "kv_segment_size_buckets": [512], "num_seqs_buckets": [2, 4, 8],
                        "on_device_sampling_config": {"all_greedy": true}}}'
```

### `swa_state`: sliding-window KV at decode speed (experimental)

A fourth layout keeps the 40 sliding-window visits as sliding-window KV layers (as `sliding`) and stores the
short-convolution windows as recurrent-state pages (`RecurrentLayerSpec`), read and written in place with the plugin's
recurrent-state row kernels instead of per-layer scatters. It needs vLLM's hybrid-model interface, which vLLM reads
from the registered class, so it has its own architecture name:

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve /models/Inkling-2-Mini-bf16 --served-model-name inkling \
  --hf-overrides '{"architectures": ["Inkling2SwaStateForCausalLM"]}' \
  --tensor-parallel-size 8 --max-model-len 4096 --max-num-seqs 64 --max-num-batched-tokens 256 \
  --block-size 128 --gpu-memory-utilization 0.90 --no-enable-prefix-caching --optimization-level 3 \
  --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [256], "kv_segment_size_buckets": [512],
                        "num_seqs_buckets": [2, 4, 8, 16, 32, 64], "on_device_sampling_config": {"all_greedy": true}}}'
```

Model Runner V2 only, `--block-size 128`, no prefix caching (one state record per request). With the plugin change
below, add `VLLM_NEURON_SHARED_STATE_PAGES=1` and use a KV cap of 0.30 (`VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION`;
0.40 does not leave room for the prefill graph's scratchpad). Measured on one trn2
device (TP=8, LNC=1, fp8 experts, random 1024-token prompts, 1024 output tokens):

| plugin | KV cap | KV pool | TPOT, 1 client | output tokens/s (clients) | GSM8K-100 |
|---|---|---|---|---|---|
| vLLM Neuron 0.32.0.1.4.0 | 0.40 | 51,732 tokens | 22.5 ms | 135.6 (8; 12 requests fit) | 0.910 |
| with shared recurrent/attention buffers (below) | 0.30 | 271,769 tokens | 24.9 ms | 202.5 (64) | 0.900 |
| for comparison: `hybrid` | 0.40 | 154,368 tokens | 24.6 ms | 180.4 (32) | 0.920 |

On the released plugin the platform gives every attention layer that shares a pool buffer with a recurrent layer its
own dense K/V buffer, which cuts the KV pool to a third. A plugin change that lets such a layer keep the shared
buffer when its page equals the state page (`NeuronModelRunnerV2._attention_layers_matching_recurrent_pages`, opt-in
with `VLLM_NEURON_SHARED_STATE_PAGES=1`; not yet in a release, available on the `inkling2-swa-state-plugin` branch of
`jimburtoft/vllm-neuron`) gives the larger pool.
With it, the model writes the new K and V rows of those layers into the shared buffer with the same in-place row
kernel (one call per buffer a decode step, `INKLING2_KV_DEFER=0` for one a layer): a torch indexed write into an
overlapping view of the shared storage costs a whole-buffer copy (347 ms a token measured). The model detects the
shared buffers itself and falls back to its plain K/V writes on the released plugin.

### `fp8_experts`: half the expert memory

`"fp8_experts": true` in the `neuron_config` (or `INKLING2_FP8_EXPERTS=1`) stores the MoE experts as e4m3, requantized
at load from the dequantized checkpoint. Expert memory drops from 6.5 to 3.4 GB a core at TP=8, which leaves room
for a larger KV pool. The scales never touch the weights:

- gate/up has one scale per output column, applied to the `[tokens, 2 I]` result of `x @ codes` (`x @ (codes * s) =
  (x @ codes) * s`);
- down has one scale per input row, folded into the activation together with the routing weight (`(a * s) @ codes
  = a @ (s * codes)`), so the token's 8 experts still sum in one PSUM accumulator.

So the decode kernel moves the e4m3 codes (one byte a weight) and feeds them to the tensor engine as they are (bf16
activations, e4m3 weights); no bf16 copy of the experts is formed. `INKLING2_FP8_DIRECT=0` widens the codes to bf16
in SBUF first (0.9 ms a token slower). The codes are kept within +-240, where `float8_e4m3fn` and the IEEE e4m3 encoding that trn2 reads
are the same bits. Decode buckets above 2 rows run the kernel in 2-row chunks (one kernel shape).

`hybrid`, `--block-size 256`, same benchmark as above:

| experts | `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION` | KV pool | TPOT, 1 / 2 / 8 clients | output tokens/s, 8 clients | GSM8K-100 |
|---|---|---|---|---|---|
| bf16 | 0.10 | 38,400 tokens | 30.6 / 30.6 / 82.8 ms | 91.5 | 0.940 |
| fp8 | 0.20 | 77,056 tokens | 31.0 / 31.7 / 83.8 ms | 90.4 | 0.920 |

**Throughput ceiling.** At 4k the scheduler admits `KV pool / 4096` requests and queues the rest, and past that
limit throughput falls (the admitted requests run in the next, larger graph). Same benchmark, doubling clients until
two steps gain under 5 %, `num_seqs_buckets: [2, 4, 8, 16, 32]`, `--max-num-seqs 32`:

| experts | KV cap | KV pool | peak output tokens/s (clients) | 32 clients | GSM8K-100 |
|---|---|---|---|---|---|
| bf16 | 0.10 | 38,400 tokens | 94.7 (8; 9 requests fit) | 60.3 | 0.940 |
| fp8 | 0.20 | 77,056 tokens | 98.1 (16; 18 fit) | 62.9 | 0.920 |
| fp8 | 0.30 | 115,712 tokens | 98.6 (16; 28 fit) | 90.8 | 0.920 |
| fp8 | 0.40 | 154,368 tokens | **101.4** (32; flat through 64 clients) | 101.4 | 0.920 |

With fp8 experts, a KV cap of 0.40 holds 37 worst-case 4k requests and the plateau is set by the decode graph (about
9.1 ms a row at 16 and 32 rows), not by the KV pool; the single-client TPOT is unchanged (31.0 ms). This is the
recommended throughput configuration: `fp8_experts`, `hybrid`, `--block-size 256`, KV cap 0.40, `--max-num-seqs 32`,
`num_seqs_buckets: [2, 4, 8, 16, 32]`. bf16 experts take twice the expert HBM; caps above 0.10 were not measured with
them.

The fp8 MoE output has a cosine of 0.9991 to 0.9992 to the bf16 MoE on every layer of the checkpoint. The two
GSM8K questions are inside the spread of greedy runs (the bf16 `sliding` run also scored 0.920); the greedy goldens
diverge from bf16 only at near-ties.

- `--optimization-level 3` compiles both graphs at `-O3` (without the flag, `Inkling2ForCausalLM.compiler_args_for`
  compiles the decode graph at `-O3` and the prefill graph at the runner's base level, `-O2`; measured TTFT 2.09 s
  either way). At `-O1` the modular flow wraps each of the decode step's 96 all-reduces
  (measured: 42.97 ms a token with `--optimization-level 1`, 31.27 with the decode graph at `-O3`, both torch).
- `num_seqs_buckets: [2]` runs a single request padded to two rows, which decodes faster than the one-row graph
  (31.3 against 61.6 ms a token, see Results).
- The KV cap of 0.10 (1.08 GiB a core, 38,400 tokens) is what fits beside the weights (6.17 GiB a core) and the
  compiled graphs' scratchpad (4.0 GB); see Limitations.
- The first launch compiles the prefill and decode graphs (17 to 30 minutes on a trn2.3xlarge in these runs); a
  relaunch with the same flags and code reuses the compile cache (about 10 minutes to serve).

## Images

The vision tower (a 23-layer ViT with a class token, an axial 2D RoPE and a learned position grid, then a 2 x 2
merger / projector to the text width) is served when `additional_config` has an `encoder_neuron_config`. Without one,
the engine serves text only, exactly as above: `register()` sets the engine language-model-only, so no tower, encoder
graph or encoder cache is built.

```bash
vllm serve /models/Inkling-2-Mini-bf16 --served-model-name inkling \
  --tensor-parallel-size 8 --max-model-len 16384 --max-num-seqs 2 --max-num-batched-tokens 256 \
  --block-size 256 --gpu-memory-utilization 0.90 --no-enable-prefix-caching --optimization-level 3 \
  --limit-mm-per-prompt '{"image": 4}' \
  --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [256], "num_seqs_buckets": [2],
                        "on_device_sampling_config": {"all_greedy": true}},
                        "encoder_neuron_config": {"num_encoder_input_buckets": [4096],
                        "encoder_attention_block_size": 4096, "tp_size": 8}}'
```

- **Prompt format** (as Hugging Face's chat template writes it): `<|content_image|>` (200005) then ONE
  `<|unused_200054|>` (200054, `image_token_id`) per image, e.g. `... <|content_image|><|unused_200054|><|end_message|>`.
  The processor (`src/processing.py`, vendored: vLLM 0.32 has no Inkling 2 class) replaces each 200054 by
  `rows x cols` copies, one per 40 x 40 px cell; only those positions receive image features. The processor needs
  no tokenizer. Tested with token-id prompts (`TokensPrompt(prompt_token_ids=..., multi_modal_data={"image": ...})`) and
  with `/v1/chat/completions` requests carrying `image_url` parts (the server's prompt token counts equal Hugging
  Face's expanded prompts).
- **Pixels**: Hugging Face's `Inkling2ImageProcessor` (`src/vision_preprocessing.py`): RGB (alpha composited onto
  its checkerboard), padded to a multiple of 40 px with -1, normalized on the host as `(x / 255 - 0.5) / 0.5`. The
  model sets `supports_mm_device_do_normalize = False`.
- **Merge point**: the image rows replace the token embeddings at the 200054 positions after the embedding RMSNorm,
  as Hugging Face's `masked_scatter`; the encoder cache is read only in prefill steps.
- **Encoder graph** (`src/multimodal.py`): images are packed whole into `[blocks, encoder_attention_block_size]`
  rows (first-fit decreasing, the plugin's Qwen3-VL helpers) and run through `NF.flash_attention(causal_mask=False)`
  with per-image bounds. An image of `rows x cols` tokens is `4 x rows x cols + 1` ViT rows, so an
  `encoder_attention_block_size` of 4096 takes images up to 1023 tokens (for example 1240 x 1240 px, 31 x 31 cells).
  A larger image is refused at request time (`get_max_encoder_embed_budget`; not exercised by the tests) and needs a
  larger block (the attention kernel takes up to 32K rows; 16384 gives 4095 tokens). Several images of one step share
  blocks (tested); a step that needs more than the largest bucket is encoded in several runs (not exercised).
  `tp_size` shards the tower's heads / MLP / projector over the encoder TP group (`tp_size` x encoder `dp_size` =
  world size). The encoder cache holds one 2304-wide bf16 row per image token (`encoder_cache_block_size` 1).
- The encoder graph compiles at the base optimization level; `INKLING2_ENCODER_O=<n>` overrides it.
- Runners: the architecture is added to Model Runner V2's multimodal list, so `VLLM_USE_V2_MODEL_RUNNER=1` serves
  images; the default runner for this MoE model stays V1. Both pass the CPU test below.

**Validation on trn2** (TP=8, LNC=1, `state_mode=hybrid`, bf16 experts, the flags above with `--max-model-len 4096`;
the same on the default runner and on V2). Hugging Face `Inkling2LoopForConditionalGeneration` in bf16 on CPU is the
reference: greedy, 48 tokens, chat-template prompts with synthetic images.

| Prompt | Image cells (tokens) | Leading tokens equal to HF | First difference |
|---|---|---|---|
| shapes and colors | 6 x 8 (48) | 48/48 | -- |
| read the text | 15 x 21 (315) | 34/48 | HF top-2 tie (logit gap 0.07) |
| count bars, read the word | 25 x 25 (625) | 24/48 | HF top-2 tie (logit gap 0.09) |
| two images | 48 + 315 | 48/48 | -- |

Both differences are a choice between near-equal tokens, and the generated text answers the questions correctly
(red circle and blue square; "HELLO 42"; "FIVE" above five green rectangles). The chat endpoint produced the same
text. Text-only prompts through the image engine match the text-only engine's goldens, except one prompt that
diverges at a three-way near tie (logits 27.11 / 27.06 / 27.02). A warm image request (prefill up to 659 tokens plus
48 decode steps) takes 1.8-2.3 s offline.

**Validation on CPU.** `test/unit/test_tiny_e2e_mm.py` runs the whole path
(processor, encoder cache sizing, encoder warmup, `embed_multimodal`, chunked prefill with the merge, decode) on a
random 24-layer checkpoint with a 2-layer vision tower, TP=2, 32-token prefill chunks, against Hugging Face's
`Inkling2LoopForConditionalGeneration` in fp32 with the same pixels (raw logits, teacher forced, 8 steps):

| Prompt | Tokens | max \|logit diff\| / range | argmax |
|---|---|---|---|
| one 5 x 7-cell image (its 35 tokens cross a chunk boundary; past the 64-token window) | 106 | 0.0081 | 8/8 |
| two images (3 x 4 and 2 x 5 cells, the second with alpha) | 79 | 0.0111 | 8/8 |
| text only, same engine | 90 | 0.0324 | 8/8 |

The same on the default runner and on V2. With the merge skipped the image prompts go to 1.17 / 0.98 and 0/8, so the
test sees the image features. The packed encoder graph alone matches Hugging Face's tower to 2.6e-7 (fp32, four
images sharing blocks).

## How it is built

- `src/ops.py`: the arithmetic of one TP rank in plain torch (layers, the 3-pass loop schedule, convolutions with their
  windows, relative bias, sinks, depth attentions, message gates, the MoE), with the caches behind a small interface.
  The unit tests run it against Hugging Face's implementation.
- `src/model.py`: the vLLM side. Every layer visit has its own cache layer (24 + 2 x 12 = 48), one KV head of 128 a
  rank at TP=8 (TP 1, 2 and 4 put several KV heads on a rank). Each layer reads its own KV-cache group's block table
  and slots. With `state_mode: "sliding"` the 40 sliding-window visits are sliding-window KV layers, and the runner
  frees their blocks outside the window. The short-convolution windows (3 tokens for each of 4 convolutions per
  cache layer) live in state layers, written to the block of each request's last token (see `state_mode`).
- `src/weights.py`: this rank's share of each checkpoint tensor. Attention splits by head (3 query heads and 1 KV
  head a rank); the MoE keeps all 128 experts on every rank and splits their intermediate dim (144 of 1152 a rank),
  so a decode step reads only each token's 8 experts. NVFP4 / MXFP8 dequantization and the `w13` gate/up
  de-interleave follow Hugging Face's load ops.
- The relative-position bias is built with the Transformer-XL relative shift (pad and reshape) rather than an
  element gather, which on Neuron is an indirect copy per element.
- `src/kernels/moe_decode_hw.py`: the decode MoE as one NKI kernel (on by default; `INKLING2_NKI_MOE=0` runs the
  torch one). In the torch decode graph the routed experts' weights are gathered with `index_select`, which the
  compiler lowers to a software-generated DMA with one descriptor per 576-byte row of an expert's `gate_up` slice
  (a device profile counted 1.9 M descriptors a step, the GpSimd engine generating them for 20 ms). The kernel reads
  an expert's `gate_up` as `[128, 18 x 288]` (one contiguous 10 KB run a partition) and its `down` rows with hardware
  descriptor generation, the expert id in a register; gate/up, the softcapped activation, the routing weight and
  down run in SBUF / PSUM, the token's 8 experts accumulating in PSUM. Rows the runner padded skip their loads.
  Two variants in one file: `inkling2_moe_decode_ws` (the default) keeps each expert's weight tile stationary and
  streams the token column, `inkling2_moe_decode_hw` (`INKLING2_MOE_WS=0`) keeps the token column stationary. At one
  row the weight-stationary one cut the decode step from 20.9 to 19.85 ms (device profile).
- `src/kernels/moe_decode_grouped.py` (on by default from 8 decode rows; `INKLING2_NKI_MOE_GROUPED=0` turns it off,
  `INKLING2_NKI_MOE_GROUPED_MIN_ROWS` sets the threshold): the decode MoE grouped by expert. Each expert any row
  routed to is loaded once a call and multiplies all rows together (rows it was not routed to get weight 0), instead
  of once per (row, expert) slot; the fp8 codes stay the matmul's moving tile. At 32 rows it cut the decode step from
  294 to 190 ms (device profile). Below 8 rows the 2-row `moe_decode_hw` chunks are faster.
- `src/kernels/attn_decode.py` (on by default at one KV head a rank, i.e. TP=8; `INKLING2_NKI_ATTN=0` turns it off): the decode attention core as one NKI kernel:
  logits, the relative-position bias row read at a runtime offset, the causal and window mask (`range_select`
  against per-row bounds), the softmax with the per-token sink, and the value sum. The bias row's DMA uses software
  descriptors: with hardware ones, this kernel and the MoE kernel in one decode graph hung on the dynamic DMA
  queues. With the batched relative-bias gather and the grouped MoE it measured 28.6 -> 24.6 ms a token at one client
  and 140.7 -> 180.5 output tokens/s at 32 clients (the torch core's per-row relative-bias gather was the largest
  remaining cost at 32 rows).
  By default the kernel also computes the relative bias itself (`INKLING2_ATTN_RELFOLD=1`; `=0` for the bias-table
  form): it takes the clipped relative states `[B, hq, 16]` and a flipped, zero-padded copy of `r_proj` built once
  at load time, and per row runs one `[16, L]` offset DMA and one small matmul instead of the torch `r @ r_proj`, the
  `[B, hq, E + 2L]` table and its DMA. Measured on one trn2 device (hybrid, 1024/1024): 24.6 -> 20.9 ms a token at
  one client (device step 24.61 -> 20.92 ms), device step at 32 rows 139.3 -> 136.5 ms, GSM8K-100 0.92 (unchanged).
- `src/kernels/moe_prefill_grouped.py` (experimental, off; `INKLING2_NKI_MOE_PREFILL=1`): the prefill MoE grouped by
  expert (each expert over its routed tokens in tiles of 32, a gather and a scatter-add); see Limitations.

## Results

One trn2.3xlarge, TP=8, bf16, the configuration above, greedy.

**Accuracy.**
- Teacher-forced against Hugging Face on CPU (transformers 5.24, experts dequantized to bf16), 24 steps on each of
  four prompts of 5, 759, 2021 and 4863 tokens (the last two past the sliding window): 94 of 96 steps with the same
  argmax. At each of the 2 others the server's token is Hugging Face's second choice, with a top-1 to top-2 gap of
  0.000 and 0.105.
- GSM8K, first 100 questions, five-shot completions at temperature 0: 0.890, none unparsed.
- A code hidden at 10, 50 and 90 percent of filler text is answered exactly at 2147 and at 12122 tokens of prompt
  (6 of 6), and, served with `--max-model-len 32768` (otherwise the same flags), at 29972 tokens (3 of 3).

**Speed**, `vllm bench serve` with random prompts of 1024 tokens and 1024 output tokens (`--ignore-eos`):

| Clients | TTFT p50 | TPOT p50 | Output tokens/s |
| --- | --- | --- | --- |
| 1 | 2.09 s | 29.9 ms | 31.3 |
| 2 | 3.14 s | 30.8 ms | 59.2 |

The same with the torch decode MoE (`INKLING2_NKI_MOE=0`): TPOT 31.3 / 32.1 ms, 30.0 / 57.0 tokens/s; with the NKI
attention core as well (`INKLING2_NKI_ATTN=1`): 32.2 / 33.4 ms, 29.2 / 54.9 tokens/s. With a one-row decode graph
(`num_seqs_buckets: [1, 2]`, torch MoE) a single client decodes at 61.6 ms a token. With `--optimization-level 1`
(torch MoE): TTFT 1.61 s, TPOT 43.0 ms at one client. At `--max-model-len 32768`, a 16384-token prompt and 512
output tokens: TTFT 49.6 s, TPOT 37.0 ms.

With vLLM's short flag `-O1` in place of `--optimization-level 3`, the prefill graph compiles at `-O1` while the
decode graph stays at `-O3` (the plugin treats only the long flag as an explicit level, so the model's per-graph
policy still applies to decode): TTFT 1.61 / 2.42 s, TPOT 29.95 / 30.54 ms, 31.8 / 60.9 tokens/s at 1 / 2 clients;
teacher-forced 94 of 96, as above. This depends on how the plugin detects an explicit level, so the flags above stay
the reference configuration.

**More clients at a shorter context.** The KV pool holds 38,400 tokens, so a 16k context leaves room for two
requests. With `--max-model-len 4096 --max-num-seqs 8` and `num_seqs_buckets: [2, 4, 8]` (otherwise the same flags;
the 4- and 8-row graphs run the torch decode MoE), same benchmark:

| Clients | TTFT p50 | TPOT p50 | Output tokens/s |
| --- | --- | --- | --- |
| 1 | 2.04 s | 24.6 ms | 37.6 |
| 2 | 3.06 s | 25.4 ms | 70.4 |
| 4 | 5.08 s | 40.1 ms | 88.9 |
| 8 | 9.14 s | 67.4 ms | 104.9 |

Without the 4-row bucket (`[2, 8]`), four clients run in the 8-row graph: TPOT 64.1 ms, 58.0 tokens/s. The greedy
outputs of the three reference prompts that fit 4k (5, 759 and 2021 tokens) are the same as with the 16k
configuration.

**Steadiness.** 64 requests at 2 clients with random lengths (410 to about 7800 prompt tokens, 51 to 972 output
tokens): 64 completed, none failed; TTFT p50 8.10 s, TPOT p50 39.0 ms, p99 114.2 ms (chunks of other requests'
prefills run between decode steps).

## Limitations

- Two requests at a 16k context, or one at 32k (the KV pool holds 38,400 tokens); longer contexts not tested. A 512-token prefill chunk, more rows or a larger KV pool do not leave room to load
  the graphs: the largest graph's scratchpad is 4.0 GB a core. Not investigated further.
- With `state_mode: "hybrid"` / `"wide"` the sliding-window layers keep the whole context in the KV cache although
  they read only the window (the price of the single wide state layer); `"sliding"` frees those blocks.
- The grouped prefill MoE kernel is correct on the chip (max |diff| 1.8e-3 against the torch MoE, largest value
  0.44) but slower: 6.07 against 2.65 ms for a 256-token chunk of one layer on one core (compiled at -O1). The
  prefill MoE is the torch one by default (every expert on every token of a chunk).
- Where the decode step's time goes is not fully attributed. On one core at the server's compiler flags, the whole
  decoder (48 visits, no all-reduce, static caches) takes 21.5 ms at two rows with either MoE (torch or the kernel);
  the server's step is about 30 ms, so roughly 9 ms is outside that measurement (the 96 all-reduces, the paged KV
  and convolution-state reads and writes, the LM head and sampling, the runner).
- The one-row decode graph is slower than the two-row one (61.6 against 31.3 ms a token, torch MoE); not explained.
  The configuration above avoids it.
- The prefill graph is faster at `-O1` (TTFT 1.61 against 2.09 s), the decode graph at `-O3`; the runner applies a
  level to the prefill graph only through `--optimization-level`, which also sets the decode graph.
- Images are validated in CPU mode only (the encoder graph's NKI attention, its compile time and the encoder cache's
  HBM on trn2 are not measured). Not served: the DSpark speculative decoding draft, EPD (separate encoder / language
  pools). Prefix caching (allowed with `sliding` / `hybrid`) and sampling other than greedy were not tested.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vllm-neuron 0.32.0.1.4.0) | 2.33       | 2.32 and earlier |
| ---------------------- | ------------------------------- | ---------- | ---------------- |
| Trn3                   | Not tested                      | Not tested | Not tested       |
| Trn2                   | Working                         | Working    | Not tested       |

## Example Checkpoints

- <https://huggingface.co/thinkingmachines/Inkling-2-Mini>, tested at revision
  [`7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6`](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6)

## Testing

The integration test serves the checkpoint view and checks a factual answer, greedy determinism, batch invariance,
and two continuations checked against Hugging Face, inside and past the sliding window:

```bash
INKLING2_MODEL_PATH=/models/Inkling-2-Mini-bf16 NEURON_LOGICAL_NC_CONFIG=1 NEURON_SKIP_EFA_AFFINITY=1 \
    pytest contrib/models/inkling2/test/integration/test_model.py -v -s
```

The unit tests run on CPU and need a transformers with `inkling2_loop` (5.24 or later) for the reference:

```bash
pytest contrib/models/inkling2/test/unit/
```

- `test_ops_vs_hf.py`: `ops.py` against `Inkling2LoopForCausalLM` on a small random configuration with the real
  architecture (window and bias extent shorter than the prompt, log scaling active): a whole-prompt prefill, a
  prefill followed by one-token decode steps through the caches, and a chunked prefill plus decode with the sliding
  layers reading only their window (max |diff| 1.2e-4 in fp32, argmax 100 percent); the relative shift and the window
  block selection against their brute-force forms.
- `test_tiny_e2e.py` (`VLLM_NEURON_CPU_MODE=1`): the whole serving path in vLLM-Neuron CPU mode on a random
  24-layer checkpoint with the real structure, against Hugging Face fp32: chunked prefill past the window, decode,
  batch 1 and 2, for every `state_mode`, bf16 and fp8 experts (max |logit diff| / logit range 0.012 to 0.036, argmax
  12 of 12 on every prompt). Zeroing the convolution windows makes it fail, so the state path is exercised.
  `swa_state` on Model Runner V2: 0.0111 / 0.0112, 0.0124 / 0.0139 (batch 1 / batch 2 / 20 tokens), argmax 12 of 12;
  dropping the state-page write fails it (0.750), and with the shared-buffer plugin dropping the K/V row writes fails
  it too (1.09).
- `test_tiny_e2e_mm.py` (`VLLM_NEURON_CPU_MODE=1`): images through vLLM against Hugging Face (see
  [Images](#images)), on the default runner and V2; a negative control without the merge; the multimodal checkpoint
  without an `encoder_neuron_config` serves text only on both runners.
- `test_weights_vs_hf.py`: the experts' dequantization and sharding against Hugging Face's load ops on the real
  checkpoint (`INKLING2_CKPT`), one NVFP4 and one MXFP8 layer: bit-identical.
- `test_kernels_sim.py`: the three NKI kernels in the NKI CPU simulator (`nki.simulate`, logical NeuronCore config
  1) against `ops.py`: the decode MoE at 1 and 2 rows (bf16 and fp8 experts), with padding rows and with every row padding; the decode
  attention core for a sliding (window 1024) and a full-attention layer; the grouped prefill MoE.
