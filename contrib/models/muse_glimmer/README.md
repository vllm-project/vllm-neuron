# Contrib Model: Muse-Glimmer-30B (text, image, video)

[Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B) is a multimodal language model that accepts text, images, and video. The text decoder has 52 layers in a repeating pattern of three sliding-window layers (window 2048, RoPE) and one global layer (no positional encoding), with gated attention and 2 KV heads. The vision encoder is a windowed-attention ViT that merges 2x2 patches into one embedding. The model writes its reasoning in a separate `to=self` channel before the answer.

This folder serves it with vLLM through the `vllm-neuron` plugin on Model Runner V1, with two implementations:

- **Reference** (default, `src/`): BF16, plain PyTorch over the paged KV cache (no NKI kernels), validated on Trainium3.
- **Optimized** (opt-in, `src/optimized/`, `MUSE_GLIMMER_IMPL=optimized`): NKI kernels (decode attention with the output gate fused in, FP8 MLP), FP8 MLP weights, an FP8 or BF16 KV cache and bucketed vision, validated on Trainium2. See [Serving the optimized implementation](#serving-the-optimized-implementation-trn2).

See [src/README.md](src/README.md) for the architecture and feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Use a Neuron environment with `vllm-neuron` 0.29.0.1.2.0 (for example the Neuron Deep Learning Container `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.29.0.1.2.0-neuronx-py314-sdk2.33.0-ubuntu26.04`), then install this model. The install adds a `vllm.general_plugins` entry point that registers Muse-Glimmer in every vLLM process, so `vllm serve` and `LLM(...)` find it with no other setup:

```bash
pip install -e contrib/models/muse_glimmer
```

The validated configuration runs at logical NeuronCore config 2. vLLM Neuron sets 1 when the variable is unset, which leaves too little HBM per core for the 30B weights:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
```

### Serve with the OpenAI-compatible server

```bash
vllm serve meta-models/Muse-Glimmer-30B \
    --served-model-name Muse-Glimmer-30B \
    --tensor-parallel-size 2 \
    --max-model-len 2048 \
    --max-num-seqs 1 \
    --max-num-batched-tokens 1024 \
    --num-gpu-blocks-override 512 \
    --limit-mm-per-prompt '{"image": 1, "video": 1}' \
    --media-io-kwargs '{"video": {"num_frames": -1}}' \
    --no-enable-prefix-caching \
    --reasoning-parser muse_glimmer \
    --default-chat-template-kwargs '{"reasoning_strength": "low"}' \
    --additional-config '{
        "neuron_config": {
            "num_batched_tokens_buckets": [1024],
            "num_seqs_buckets": [1]
        },
        "encoder_neuron_config": {
            "encoder_attention_block_size": 1024,
            "num_encoder_input_buckets": [1024, 1564, 1632, 2080],
            "encoder_cache_num_blocks": 16
        }
    }'
```

The first start compiles the text and vision graphs (about 15 minutes). The settings:

- **`num_encoder_input_buckets`**: one vision graph per fixed shape, in patches. Each input is resized to the shape with the closest aspect ratio:

  | Input | Shape | Patches | Vision tokens |
  |---|---|---|---|
  | Square image | 448x448 | 1024 | 256 |
  | Landscape image (for example 640x480) | 644x476 | 1564 | 391 |
  | Portrait image (for example 480x640) | 476x672 | 1632 | 408 |
  | Video | 8 frames at 480x368, real timestamps | 2080 | 520 |

- **`encoder_cache_num_blocks: 16`**: encoder-cache blocks hold 256 tokens (`encoder_attention_block_size` / 4), and each item pads its last block (a 520-token video takes 3 blocks, a 391-token image 2). The default size counts tokens only, so a video and an image together can fill it; 16 blocks leave room.
- **`--no-enable-prefix-caching`**: in vLLM Neuron 0.29.0.1.2.0, a prefix-cache hit can leave only an image's end marker to prefill; the runner then requires the image in the encoder cache and stops the engine (fixed in later vLLM Neuron releases).
- **`--media-io-kwargs '{"video": {"num_frames": -1}}'`**: vLLM passes all decoded frames and their timestamps; the processor picks 8 frames and writes the real timestamps into the prompt.
- **`--reasoning-parser muse_glimmer`**: puts the `to=self` reasoning in `reasoning_content`, so `content` holds only the final answer.
- **`--default-chat-template-kwargs '{"reasoning_strength": "low"}'`**: the chat template defaults to `high`. A request can set its own strength with a system message such as `Reasoning strength: high`.
- **`--num-gpu-blocks-override 512`**: vLLM makes 4 KV-cache groups (sliding-window and full layers), so one 2048-token sequence needs 4 x 64 blocks of 32 tokens.

Then send a request (the reasoning is in `reasoning_content`):

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Muse-Glimmer-30B",
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
        "max_tokens": 128
    }'
```

Images and videos go in as OpenAI `image_url` / `video_url` content parts (URLs or base64 data URLs).

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="meta-models/Muse-Glimmer-30B",
    tensor_parallel_size=2,
    max_model_len=2048,
    max_num_seqs=1,
    max_num_batched_tokens=1024,
    num_gpu_blocks_override=512,
    limit_mm_per_prompt={"image": 1, "video": 1},
    media_io_kwargs={"video": {"num_frames": -1}},
    enable_prefix_caching=False,
    additional_config={
        "neuron_config": {"num_batched_tokens_buckets": [1024], "num_seqs_buckets": [1]},
        "encoder_neuron_config": {
            "encoder_attention_block_size": 1024,
            "num_encoder_input_buckets": [1024, 1564, 1632, 2080],
            "encoder_cache_num_blocks": 16,
        },
    },
)
outputs = llm.chat(
    [[{"role": "user", "content": "What is the capital of France?"}]],
    SamplingParams(temperature=0.0, max_tokens=128),
    chat_template_kwargs={"reasoning_strength": "low"},
)
# Offline output holds both channels; the answer follows "to=user".
print(outputs[0].outputs[0].text.rsplit("to=user", 1)[-1].strip())
```

Without `pip install`, call `muse_glimmer_neuron.register()` before `LLM(...)` (with `src/` on the path as `muse_glimmer_neuron`); this works for TP=1 only, because TP worker processes register through the installed entry point.

## Serving the optimized implementation (Trn2)

`src/optimized/` is a second implementation of the same model for Trn2 throughput: FP8 MLP weights quantized at load time, an FP8 KV cache, NKI decode kernels with the output gate fused in, and bucketed vision (any image size up to `max_image_tokens`, and video). Select it with `MUSE_GLIMMER_IMPL=optimized` in every process. It needs vLLM Neuron 0.32.0.1.3.0 (Neuron SDK 2.34) and runs on Model Runner V1 like the reference implementation.

Validated on one `trn2.3xlarge` (4 logical NeuronCores at LNC=2, TP=4) with the Neuron SDK 2.34 DLAMI (*Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0*), vLLM 0.32.0, vLLM Neuron 0.32.0.1.3.0:

```bash
export NEURON_LOGICAL_NC_CONFIG=2 MUSE_GLIMMER_IMPL=optimized
export MUSE_GLIMMER_FP8=mlp                          # FP8 (ROW) MLP weights, quantized at load
export MUSE_GLIMMER_KV_SCALES=/path/to/kv_scales.json # per-layer V scales, required for the FP8 KV cache
export MUSE_GLIMMER_VIS_SMALL_BLOCK=1 MUSE_GLIMMER_VIS_MLP=nki MUSE_GLIMMER_VIS_LN=fused
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.21
export MUSE_GLIMMER_SWA_MODEL_TRIM=3072              # sliding-window decode table trimmed to the window (see below)
export VLLM_NEURON_BARRIER_TIMEOUT=28800             # FP8 graphs compile slowly

vllm serve meta-models/Muse-Glimmer-30B --served-model-name muse \
    --tensor-parallel-size 4 --max-model-len 8192 --max-num-batched-tokens 8192 \
    --max-num-seqs 64 --kv-cache-dtype fp8 --max-logprobs 0 --no-enable-prefix-caching \
    --limit-mm-per-prompt '{"image": 1, "video": 0}' --mm-processor-kwargs '{"max_image_tokens": 1024}' \
    --reasoning-parser muse_glimmer --disable-hybrid-kv-cache-manager \
    --additional-config '{
        "neuron_config": {"num_batched_tokens_buckets": [128, 256, 512, 1024, 2048, 4096, 8192],
                          "num_seqs_buckets": [1, 2, 4, 8, 16, 32, 64],
                          "decode_context_length_buckets": [4096],
                          "on_device_sampling_config": {"all_greedy": true}},
        "encoder_neuron_config": {"encoder_attention_block_size": 4096,
                                  "num_encoder_input_buckets": [1024, 2048, 3072, 4096],
                                  "encoder_cache_num_blocks": 8193, "tp_size": 4}}'
```

The first start compiles about 45 minutes of graphs (cold cache). Results with this command, greedy, `vllm bench serve` random dataset with `--ignore-eos`, concurrency doubled until throughput stopped growing:

| Metric | Result |
|---|---|
| Single-stream TPOT | 18.8 ms |
| TTFT at 1k / 4k / 8k prompt tokens | 126 / 462 / 913 ms |
| 128 in / 128 out, output tok/s at concurrency 32 / 64 / 128 | 770 / **796** / 777 |
| 1024 in / 1024 out, output tok/s at concurrency 32 / 64 / 128 | 963 / **994** / 975 |
| GSM8K (200 questions, chat, greedy) | 93.5 % |

No request failed in any run.

**`--disable-hybrid-kv-cache-manager`** gives every layer one full-attention KV group, so the sliding-window and global layers no longer share pooled buffers with operands of different shapes. That makes each decode step faster and lets the in-kernel KV write update the cache in place. It does not reduce KV memory for the sliding-window layers, which vLLM Neuron 0.32 does not do for this model anyway.

**`MUSE_GLIMMER_SWA_MODEL_TRIM=3072`.** With one KV group the runner no longer trims the sliding-window layers' decode block table to the 2048-token window, so each of those layers reads the whole 4096-token context bucket. The model trims the table itself: the window's blocks, ending at the newest token, padded with the DMA-skip sentinel to 3072 tokens. It cuts the decode step by about 1 ms at 32 concurrent requests and 2.3 ms at 64 (median inter-token latency 30.3 to 29.4 ms and 41.7 to 39.4 ms) and raises output throughput by 3-5 % (same instance, A/B against the setting off: 128/128 at concurrency 64 760 to 796 tok/s, 1024/1024 at concurrency 64 946 to 994 tok/s). The width matters: the decode kernel splits the KV blocks when the table width does not divide well into its tiles. 2304 tokens (the window rounded up) was 11 % slower than no trim, and 4096 is the same as no trim. The setting has no effect when the runner already trims the table (hybrid KV cache manager on).

**Accuracy against HF transformers BF16** (66 prompts: 43 text, 17 image, 6 video; 16 greedy tokens each): the first generated token is equal on all 66 prompts, and all 16 tokens are equal on 58. All 8 divergences are near-ties (HF's top two logits within the FP8 noise). FP8 is close to BF16 but not identical; run a task-level eval before relying on it.

**FP8 KV cache.** K is stored after the weight-less Q/K norm, so it is bounded by `sqrt(head_dim)` and uses an analytic scale. V needs per-layer scales: a JSON with `{"head_dim": 128, "layers": [{"v_absmax": ...}, ...]}`, one entry per layer, measured from a calibration run of the BF16 model. With `--kv-cache-dtype fp8`:

- `MUSE_GLIMMER_KV_SCALES` is required; the model refuses to start without it.
- `--max-num-batched-tokens` must be at least `--max-model-len`. vLLM Neuron 0.32 has no chunked prefill over this FP8 cache layout, so the model raises at startup otherwise.

Without `--kv-cache-dtype fp8` the KV cache is BF16 and `MUSE_GLIMMER_KV_SCALES` is not needed. BF16 KV was validated at `--max-num-seqs` 1 only.

### Producing kv_scales.json

`tools/calibrate_kv_scales.py` runs the Hugging Face transformers model (BF16, CPU, no Neuron device needed) on calibration prompts and records each layer's V absolute maximum. The default set is 28 general text prompts and 4 synthetic images. Pass `--prompts prompts.json` (a JSON list of strings) to calibrate on text from your own workload. It also checks that K stays within the `sqrt(head_dim)` bound. The 30B BF16 model needs about 70 GB of host memory.

```bash
pip install "transformers>=5.17" pillow numpy
python contrib/models/muse_glimmer/tools/calibrate_kv_scales.py \
    --model meta-models/Muse-Glimmer-30B --out kv_scales.json
# check an existing file:
python contrib/models/muse_glimmer/tools/calibrate_kv_scales.py \
    --model meta-models/Muse-Glimmer-30B --check kv_scales.json
```

### Video

The optimized processor and vision encoder support video. The command above sets `"video": 0`. To accept videos:
- set `"video": 1` in `--limit-mm-per-prompt`;
- make the largest `num_encoder_input_buckets` entry hold the largest video, in patches. The processor samples 2 frames per second (at most 96 frames, `num_frames`), pairs them into temporal groups of 2, and each group is up to 144 merged tokens (576 patches). An 8-second clip is 8 groups = 1152 merged tokens = 4608 patches. Add 8192 (up to 14 groups, 28 frames) to the bucket list, as the integration test does, and keep the video's tokens within `--max-model-len`. To cap longer videos, pass `--mm-processor-kwargs '{"max_image_tokens": 1024, "num_frames": 28}'`.

Video was checked on CPU with a tiny model (matches HF) and on Trn2 in the 66-prompt comparison above (6 video prompts).

### Switches

Environment variables, read at startup:

| Variable | Default | Effect |
|---|---|---|
| `MUSE_GLIMMER_IMPL` | `reference` | `optimized` selects `src/optimized/` |
| `MUSE_GLIMMER_FP8` | unset | `mlp`: FP8 (ROW) MLP weights, quantized at load. Any other value raises |
| `MUSE_GLIMMER_KV_SCALES` | unset | Path of the per-layer V scales JSON. Required with `--kv-cache-dtype fp8` |
| `MUSE_GLIMMER_KV_V_MARGIN` | `2.0` | Multiplier on the calibrated V absmax (headroom against FP8 clipping) |
| `MUSE_GLIMMER_KV_INKERNEL` | `1` with FP8 KV, `0` with BF16 KV | Write the decode K/V inside the attention kernel instead of a scatter after the layer loop. Applies only to decode batch buckets <= `MUSE_GLIMMER_KV_INKERNEL_MAX_BS` |
| `MUSE_GLIMMER_KV_INKERNEL_MAX_BS` | `8` | Largest decode batch bucket that uses the in-kernel KV write (`0` = no limit) |
| `MUSE_GLIMMER_DECODE_FUSE` | `gate` | Decode fusions, comma list of `gate`, `early_gate`, `norm`, `ffn` (`off` = none). `gate`: sigmoid gate and `o_proj` inside the decode attention kernel, only for decode batch buckets >= `MUSE_GLIMMER_DECODE_FUSE_GATE_MIN_BS` with B x S <= 128 |
| `MUSE_GLIMMER_DECODE_FUSE_GATE_MIN_BS` | `16` | Smallest decode batch bucket that takes the in-kernel gate |
| `MUSE_GLIMMER_DECODE_OPT` | `3` | neuronx-cc `-O` level of the decode graph only (`off` = engine level) |
| `MUSE_GLIMMER_DECODE_TORCH` | `0` | `1`: decode attention through the PyTorch reference instead of the NKI kernel (debugging) |
| `MUSE_GLIMMER_MLP_TKG_MAX_T` | `128` | FP8 decode batches of up to this many rows (96 to 128) use the TKG MLP kernel |
| `MUSE_GLIMMER_FP8_CTE_CHUNK` | `512` | The FP8 prefill MLP runs in row chunks of this size when the row count is a multiple of it (the CTE kernel does not validate at 1024 or more rows); `0` disables chunking |
| `MUSE_GLIMMER_PREFILL_QUANT_BEFORE_AG` | `1` | With FP8 MLP and TP > 1: quantize each rank's prefill rows to FP8 before the MLP all-gather |
| `MUSE_GLIMMER_PREFILL_FUSED_ADD_NORM` | `0` | `1`: fuse each prefill residual add with the following norm (nkilib `rmsnorm_residual_prefill`) |
| `MUSE_GLIMMER_SWA_MODEL_TRIM` | `0` | With the hybrid KV cache manager off: trim the sliding-window decode block table to the window in the model, padded to this many tokens (multiple of 256; `3072` in the recipe). `0` = off |
| `MUSE_GLIMMER_SWA_TABLE_TOKENS` | `256` | Pad the trimmed sliding-window decode block table to at least this many tokens (multiple of 256) |
| `MUSE_GLIMMER_ENC_CACHE_BLOCK` | `1` | Tokens per encoder-cache block. vLLM Neuron 0.32 needs each image / video frame to fill whole blocks |
| `MUSE_GLIMMER_VIS_SMALL_BLOCK` | `0` | `1`: a one-block vision request runs the smallest bucket that holds it |
| `MUSE_GLIMMER_VIS_MLP` | `torch` | Vision MLP: `torch` (erf GELU), `nki` (NKI MLP kernel), `fp32gelu` |
| `MUSE_GLIMMER_VIS_LN` | `torch` | `fused`: vision LayerNorms fused into the QKV and MLP kernels |
| `MUSE_GLIMMER_VIS_OPT` | `off` | neuronx-cc `-O` level of the vision encoder graph only |
| `MUSE_GLIMMER_VIS_WIN_SPLIT` | `0` | `1`: vision window layers attend in 1024-row sub-blocks |
| `MUSE_GLIMMER_VIS_ROPE` | `fp32` | `bf16`: vision RoPE rotation in the compute dtype |
| `MUSE_GLIMMER_COMPUTE_DTYPE` | `bfloat16` | `float32`: CPU-mode test knob (pair with `dtype="float32"`) |
| `MUSE_GLIMMER_STRICT_CONFIG` | auto | Check every text-config value against the released checkpoint (default: on for the 52-layer geometry only) |

Not supported by the optimized implementation: prefix caching, chunked prefill with the FP8 KV cache, speculative decoding, multi-image prompts, Model Runner V2.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 (vLLM Neuron 0.29.0.1.2.0) | 2.32 and earlier |
| ---------------------- | ------------------------------- | ------------------------------- | ---------------- |
| Trn3 (`trn3-dev1.48xlarge`, 2 devices at LNC=2, TP=2) | Not tested | Working (reference) | Not tested |
| Trn2 (`trn2.3xlarge`, LNC=2, TP=4) | Working (optimized) | Not tested | Not tested |

- **Reference**: tested on Trn3, TP=2, with the Neuron DLC `pytorch-inference-vllm-neuronx:0.29.0.1.2.0-neuronx-py314-sdk2.33.0-ubuntu26.04` as shipped (vLLM 0.29.0, vLLM Neuron 0.29.0.1.2.0, transformers 5.17.0 with the `muse_glimmer` model), with only this folder installed.
- **Optimized**: tested on `trn2.3xlarge`, TP=4, LNC=2, with the Neuron SDK 2.34 DLAMI (*Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0*), vLLM 0.32.0, vLLM Neuron 0.32.0.1.3.0.

| Feature | Reference | Optimized |
|---|---|---|
| Text; single image + text; video + text | ✅ (fixed image and video shapes) | ✅ (images of any size up to `max_image_tokens`; video) |
| Multi-image + text | ❌ | ❌ |
| BF16 | ✅ | ✅ |
| FP8 MLP weights | ❌ | ✅ (`MUSE_GLIMMER_FP8=mlp`) |
| FP8 KV cache | ❌ | ✅ (`--kv-cache-dtype fp8` + `MUSE_GLIMMER_KV_SCALES`) |
| BF16 KV cache | ✅ | ✅ |
| MXFP8 | ❌ | ❌ |
| Tensor parallelism | ✅ TP=2 (TP above 2 replicates the 2 KV heads; not validated) | ✅ TP=4 |
| Encoder parallelism, EPD, segmented prefill, speculative decoding | ❌ | ❌ |
| On-device greedy sampling | ✅ | ✅ |
| Prefix caching | ❌ on vLLM Neuron 0.29.0.1.2.0 (see Usage) | ❌ |
| Model Runner V2 | ❌ (runs on MRv1) | ❌ (runs on MRv1) |

## Accuracy

**POPE** (Polling-based Object Probing Evaluation): Yes/No questions about object presence in COCO images, in three subsets (popular, adversarial, random), with the [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) `@fd3884b` request and Yes/No rule, `--max-tokens 256`, reasoning strength `low`, Trn3 BF16, TP=2.

This folder, on vLLM Neuron 0.29.0.1.2.0 (DLC as shipped), on a fixed 800-question subset: the 400 "yes" questions, which are the same in all three subsets, and 400 adversarial "no" questions (seed 0, `scripts/pope_subset.py` in [yahavb/Muse-Glimmer-30B](https://github.com/yahavb/Muse-Glimmer-30B)):

| Metric | Muse-Glimmer-30B |
|---|---|
| F1 | 85.99 |
| Precision / Recall | 94.33 / 79.00 |
| Accuracy | 87.12 |

All 800 answers were Yes or No (none empty or unparsed); the server logged no errors.

Full POPE (5,000 questions) on an earlier revision of this model (every image resized to 448x448; the last prompt token attended to the prefill padding, both fixed here): overall F1 85.35; adversarial / popular / random F1 84.86 / 85.15 / 86.05; precision 97.22, recall 76.07.

Reproduce the full run, with the server from [Usage](#serve-with-the-openai-compatible-server) running:

```bash
git clone https://github.com/open-compass/VLMEvalKit.git
cd VLMEvalKit && git checkout fd3884b && pip install . && cd ..
python VLMEvalKit/run.py --data POPE --model Muse-Glimmer-30B \
    --base-url http://localhost:8000/v1 --max-tokens 256 --judge exact_matching
```

With `--max-num-seqs 1`, the 5,000 questions take about 9 hours.

## Example Checkpoints

- <https://huggingface.co/meta-models/Muse-Glimmer-30B> (gated; set `HF_TOKEN`)

## Testing

Install the package first, so that TP worker processes register the model:

```bash
pip install -e contrib/models/muse_glimmer
```

The integration test serves the checkpoint on Trn3 with the reference implementation and checks text, image, and video answers:

```bash
NEURON_LOGICAL_NC_CONFIG=2 pytest contrib/models/muse_glimmer/test/integration/test_model.py \
    -v -s --timeout=3600
```

The optimized implementation has its own integration test (Trn2, TP=4). It compares greedy tokens with Hugging Face transformers BF16 on 10 prompts stored in `test/integration/data/hf_greedy_goldens.json`: text, tool calls, a 3k-token retrieval prompt, synthetic images and synthetic videos. The first 4 tokens of every prompt must match. A later divergence is accepted only at a near-tie in HF's logits. The test then checks the same known answers as the reference test:

```bash
MUSE_GLIMMER_KV_SCALES=$PWD/kv_scales.json NEURON_LOGICAL_NC_CONFIG=2 \
    pytest contrib/models/muse_glimmer/test/integration/test_model_optimized.py -v -s --timeout=7200
```

### Unit tests

CPU-mode tests (no Neuron hardware):
- the fixed shapes, the encoder sizing hooks, the registration and the processor lookup;
- for the optimized implementation: FP8 weight and activation quantization, the FP8 ROW MLP fallback, the FP8 KV scales and the encoder-cache layout hooks;
- a tiny random-weight model compared with HF transformers for both implementations at TP=1 and TP=2 (near-greedy: every vLLM token within 0.05 logit of HF's best). The optimized implementation runs its PyTorch paths here: the NKI CPU simulator does not reproduce one kernel's Q/K norm without RoPE, while Trn2 does.

```bash
VLLM_NEURON_CPU_MODE=1 pytest contrib/models/muse_glimmer/test/unit/ -v --forked
```
