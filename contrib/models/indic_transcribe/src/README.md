# IndicCanary on vLLM Neuron: implementation notes

## Architecture

`bodhan-ai/indic-transcribe-core` is a NeMo Canary-style speech recognition
model:

- **Features:** 128-bin log-mel features of 16 kHz audio (10 ms hop), with
  per-feature normalization over the valid frames (`feature_extractor.py`, a
  NumPy/Torch port of the checkpoint's `feature_extraction_indic_canary.py`).
- **Encoder:** FastConformer, 32 layers. A depthwise-striding subsampling of
  8x (three stride-2 stages) gives about 12.5 encoder rows per second of
  audio. Each layer is a macaron FFN pair, relative-position (Transformer-XL)
  self-attention and a convolution module with BatchNorm (`encoder.py`).
- **Decoder:** 24 Transformer layers, pre-LayerNorm, with self-attention,
  cross-attention to the encoder rows and a ReLU MLP; learned absolute
  position table from the checkpoint (1,024 positions), no RoPE; output layer
  tied to the token embedding, with its own bias (`model.py`).
- **Prompt:** a fixed 10-token task prompt that names the language and the
  output mode; generation is greedy to EOS.

## How the model is served

vLLM Neuron has no encoder-decoder runner, so the model runs as a decoder
with an audio prefix (`model.py`, module docstring):

1. The processor (`processor.py`) computes the mel features on the host and
   inserts `N` placeholder tokens at the start of the prompt, one per valid
   encoder row.
2. The encoder runs once per clip in the smallest bucket that holds it (one
   graph per entry of `encoder_graph_shapes`, in blocks of 32 rows). Its
   output goes to the platform's encoder cache.
3. Prefill computes the cross-attention K/V of every decoder layer from the
   encoder rows and writes them to KV rows `[0, N)` of the request, next to
   the self-attention K/V of the prompt.
4. Decode reads rows `[0, N)` for cross-attention and rows `[N, pos]` for
   self-attention.

`N` differs per request. The graph reads it from the M-RoPE position channel
of Model Runner V2: `get_mrope_input_positions` gives text positions `p - N`
and a decode delta of `-N`, so the graph recovers both the decoder position
and `N` from the two position inputs. The architecture is in
`V2_MULTIMODAL_ARCHITECTURES` (`vllm_neuron/vllm/model_runner_v2_policy.py`)
for this reason.

The longest clip is `max_encoder_rows` = 384 rows (30.7 s), so every prefill
token bucket must be at least 384.

## Encoder cache

The device encoder cache stores each clip in whole 32-row blocks; vLLM's
scheduler-side `EncoderCacheManager` counts exact rows. Without a fix the
device cache fills before the scheduler evicts anything, and the engine stops
with "Encoder cache full". `encoder_cache_manager.py` provides
`BlockEncoderCacheManager`, which charges `ceil(rows / 32) * 32` per clip;
enable it with `ec_manager_config` (see the top-level README). The same
mismatch would affect any model whose encoder items are not multiples of the
block size, so a platform-side fix may be preferable.

## Numerics

- Weights and most compute are BF16.
- Encoder: the relative-position attention logits reach about 2.5k, so the
  attention score path (bias adds, both score matmuls, rel-shift, scale, mask,
  softmax) and every LayerNorm run in FP32 (`encoder.py`, module docstring).
  BatchNorm is folded into the depthwise convolution at load time, in FP32.
- Decoder output layer: the final LayerNorm and the logits run in FP32 (BF16
  weights cast to FP32), so near-tied tokens are not decided by BF16 rounding
  of the logits.
- Compiler arguments per graph (`compiler_args_for` in `model.py`): encoder
  `--auto-cast=none -O1 --model-type transformer`, decode at `-O3`, prefill
  with the runner's base arguments.

## Feature status

| Feature | Status |
|---|---|
| TP 1, LNC 2, BF16, greedy on device | Tested |
| Decode batch up to 16, decode context buckets 256/512 | Tested |
| Async scheduling | Tested |
| Encoder buckets of 1 to 12 blocks (up to 30.7 s) | Tested |
| Languages hi, bn, ta, te, mr, kn, en (native mode) | Tested |
| TP > 1 | Untested (heads, MLP and vocabulary are checked for divisibility) |
| ITN and romanized output modes, other prompt languages | Untested |
| Non-greedy sampling | Untested |
| `vllm serve` | Starts, but no endpoint takes audio for this model (see the top-level README) |
| Clips longer than 30.7 s | Not supported (the processor rejects them) |
| Language identification, long-form splitting | Not included (host-side helpers of the checkpoint) |
| Prompt embeddings | Not supported |
| Speculative decoding | Not supported (decode takes one token per sequence) |
| Quantization other than BF16 | Not supported |
| Prefix caching, chunked prefill | Untested; the examples disable prefix caching and prefill one prompt per step |

## Files

| File | Contents |
|---|---|
| `__init__.py` | `register()` (the `vllm.general_plugins` entry point: the HF config class and the factory) and the factory export |
| `hf_config.py` | `IndicCanaryHFConfig`, registered with `AutoConfig` for `model_type` `indic_canary` |
| `config.py` | Decoder and encoder configs from the HF config and the Neuron configs |
| `factory.py` | `IndicCanaryForConditionalGeneration`: checks the engine settings, builds `model.py` |
| `model.py` | Decoder, KV layout, prefill/decode, weight loading, encoder dispatch |
| `encoder.py` | FastConformer encoder and the encoder row arithmetic |
| `feature_extractor.py` | Log-mel features |
| `processor.py` | vLLM multimodal processor: features and placeholders |
| `encoder_cache_manager.py` | `BlockEncoderCacheManager` |
| `weight_loaders.py` | Fused QKV head-shard loader |
