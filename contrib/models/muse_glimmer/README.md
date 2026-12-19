# Contrib Model: Muse-Glimmer-30B and Muse-Glimmer-1.5-30B (text, image, video)

[Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B) is a multimodal language model that accepts text, images, and video. The text decoder has 52 layers in a repeating pattern of three sliding-window layers (window 2048, RoPE) and one global layer (no positional encoding), with gated attention and 2 KV heads. The vision encoder is a windowed-attention ViT that merges 2x2 patches into one embedding. The model writes its reasoning in a separate `to=self` channel before the answer.

[Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) has the same text decoder (the `text_config` differs only in `max_position_embeddings` and `pad_token_id`). Its vision encoder reads the position table in row-major `(h, w)` order (`use_ij_pos_encoding`), which this folder follows, and it pools video patch grids (`video_compression_ratio: 4`), which this folder does not support yet (see the feature table).

> **Muse-Glimmer-30B (1.0) changes too:** the 1.0 position table is now read at `(w, h)`, the
> order the model was trained with and the one HF transformers uses since PR #50847. Earlier
> revisions of this folder followed transformers 5.17, which reads it at `(h, w)`; the POPE
> numbers below were measured with that earlier order (square images are not affected).
> On Trn2 (vLLM Neuron main, TP=4) the 640x480 COCO image of the test, with Muse-Glimmer-30B,
> is closer to HF (transformers 5.28) with the `(w, h)` order: mean |Neuron − FP32| 0.074
> against 0.149 with the earlier order (the earlier code plus only the fixes it needs to start
> on main; HF BF16: 0.138), and the greedy sequence follows FP32
> for 28 steps instead of 21. Text output is the same with both.

This folder serves both models with vLLM on AWS Trainium3 (1.0) and Trainium2 (1.5) through the `vllm-neuron` plugin, in BF16 on Model Runner V1. The model is plain PyTorch over the paged KV cache, except decode attention at TP ≥ 2, which runs in the NKI `attention_decode` kernel (validated on Trn2 only); see [src/README.md](src/README.md) for the architecture and feature status.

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

## Compatibility Matrix

| Instance / model | 2.33 (vLLM Neuron 0.29.0.1.2.0, vLLM 0.29.0) | vLLM Neuron main (0.32.0.1.4.0, vLLM 0.32.0) | 2.32 and earlier |
| ---------------- | --------------------------------------------- | ---------------------------------------------- | ---------------- |
| Trn3 (`trn3-dev1.48xlarge`, 2 devices at LNC=2, TP=2), Muse-Glimmer-30B text, image, video | Working with the plain-PyTorch decode attention; the NKI decode attention (TP ≥ 2) is not validated on Trn3 | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`, LNC=2, TP=4), Muse-Glimmer-1.5-30B text and image | Working, logit-validated | Working, logit-validated (text and image) with the plain-PyTorch decode attention; the NKI decode attention is validated on 0.29.0.1.2.0 only | Not tested |
| Trn2, Muse-Glimmer-1.5-30B text, TP=8 and TP=16 | Working (throughput measured; logits not validated) | Not tested | Not tested |
| Trn2 (TP=4), Muse-Glimmer-30B text and image | Not tested | Working (image prompts compared with HF; see the note at the top) | Not tested |

Tested on the Neuron DLC `pytorch-inference-vllm-neuronx:0.29.0.1.2.0-neuronx-py314-sdk2.33.0-ubuntu26.04` as shipped (vLLM 0.29.0, vLLM Neuron 0.29.0.1.2.0, transformers 5.17.0 with the `muse_glimmer` model), with only this folder installed.

| Feature | Status |
|---|---|
| Text; single image + text; video + text; image + video + text in one prompt | ✅ (Muse-Glimmer-30B) |
| Muse-Glimmer-1.5: text; single image + text | ✅ |
| Muse-Glimmer-1.5: video (`video_compression_ratio` > 1) | ❌ (rejected by the processor) |
| Multi-image + text | ❌ |
| BF16 | ✅ |
| MXFP8 | ❌ |
| Tensor parallelism | ✅ TP=2 on Trn3; TP=4 on Trn2 (logit-validated); TP=8, 16 on Trn2 run, logits not validated (TP above 2 replicates the 2 KV heads) |
| Encoder parallelism, EPD, segmented prefill, speculative decoding | ❌ |
| On-device greedy sampling | ✅ |
| Prefix caching | ❌ on vLLM Neuron 0.29.0.1.2.0 (see Usage) |
| Model Runner V2 | ❌ (runs on MRv1) |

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

### Muse-Glimmer-1.5-30B on Trn2

Logit validation against a HuggingFace CPU reference (FP32 and BF16, transformers with the
Muse-Glimmer 1.5 changes, PR #52262), 32 greedy steps per prompt (`test/integration/test_logits.py`).
Trn2, TP=4, LNC=2, vLLM Neuron 0.29.0.1.2.0, `max_model_len` 4096, prefill chunk 1024. The
two-way check is `multi_prompt_logit_validation` with the contrib tolerances (rtol K5 0.03 /
K50 0.05 / K1000 0.08 / all 0.09); the errors are taken up to the first greedy split from FP32.

| Prompt (tokens) | Greedy = FP32 | max / mean \|Neuron − FP32\| | max / mean \|HF BF16 − FP32\| | Two-way check (K5 / K50 / K1000 / all) | HF BF16 on the same check |
|---|---|---|---|---|---|
| en_short (6) | 32/32 | 0.185 / 0.021 | 0.201 / 0.026 | PASS (0.009 / 0.009 / 0.012 / 0.016) | PASS (0.009 / 0.009 / 0.009 / 0.011) |
| ja_short (7) | split at step 7 ¹ | 0.188 / 0.025 | 0.384 / 0.033 | PASS (0.012 / 0.013 / 0.019 / 0.023) | PASS (0.011 / 0.011 / 0.019 / 0.022) |
| chat_en (162) | split at step 20 ¹ | 0.273 / 0.031 | 0.349 / 0.039 | PASS (0.013 / 0.023 / 0.024 / 0.028) | PASS (0.026 / 0.026 / 0.044 / 0.039) |
| passkey_3k (3013) | 32/32, answers the key | 2.367 / 0.133 | 3.002 / 0.125 | FAIL (0.055 / 0.055 / 0.087 / 0.099) ² | FAIL (0.095 / 0.130 / 0.131 / 0.154) |
| img_shapes (424, 448x448 image) | split at step 24 | 1.235 / 0.058 | 1.840 / 0.086 | — ³ | — |
| img_coco_cats (558, 640x480 image) | split at step 18 | 4.247 / 0.110 | 3.030 / 0.108 | — ³ | — |

On vLLM Neuron main (0.32.0.1.4.0, vLLM 0.32.0; same TP and lengths) `test_logits.py` passes
as well (text and image): the short prompts pass the two-way check, passkey_3k exceeds it as on
0.29 (all 0.095) while passing the BF16-relative checks, and the errors are within the same
range (passkey_3k max / mean 2.52 / 0.141; img_shapes 1.109 / 0.053; img_coco_cats 5.051 /
0.151, 1.67x HF BF16's). The greedy sequences split at the same steps, except chat_en (step 19).

¹ The greedy sequence splits where FP32's top-1 and top-2 are a near tie: ja_short step 7 (gap
0.014), chat_en steps 19 / 20 (gaps 0.021 / 0.019; vLLM Neuron main splits at step 19); HF
BF16 itself has them tied (gap 0). The validation counts these as acceptable divergences and
continues teacher-forced.

² Over the 3k-token context HF BF16 itself exceeds the short-prompt tolerances, by more than
Neuron does. Relative to FP32 (the three-way metrics), the largest per-step L-inf error is
0.149 for Neuron and 0.155 for HF BF16, and the largest L2 error 0.078 and 0.067. The test
therefore holds every prompt to the BF16-relative checks (largest L-inf ≤ 1.5x and L2 ≤ 2x
of HF BF16's) and only the short prompts to the absolute tolerances. The pass key sits ~2980
tokens before the question, outside the 2048-token sliding window, so the answer also checks
the global (NoPE) layers.

³ Image prompts: the processor gives the HF reference's pixel values and prompt ids exactly;
the test bounds the largest error before the first split at 2x HF BF16's (img_coco_cats is
1.4x). Both answers keep the meaning of the FP32 one (img_coco_cats: "two cats tabby sleeping
on pink couch blanket" vs "two tabby cats sleeping on pink blanket on couch").

Throughput (vLLM Neuron 0.29.0.1.2.0, Trn2, LNC=2, 105-token prompt, 128 output tokens,
`ignore_eos`, no logprobs). Decode attention runs in the NKI `attention_decode` kernel
(paged K/V read by DMA, causal / sliding-window mask on chip, K/V written in the kernel) when
each rank holds one KV head, that is at TP ≥ 2; at TP=1 decode keeps the plain-PyTorch path:

| TP | Devices | Batch | Decode tok/s, all sequences (inter-token latency, computed ¹) | Output tok/s, all sequences (wall, incl. prefill) | Time to first token |
|---|---|---|---|---|---|
| 4 | 1 | 1 | 39.7 (25.2 ms) | 36.8 | 280 ms |
| 8 | 2 | 1 | 65.9 (15.2 ms) | 60.9 | 175 ms |
| 16 | 4 | 1 | 91.8 (10.9 ms) | 85.6 | 111 ms |
| 8 | 2 | 4 | 208.4 (19.2 ms) | 163.5 | 693 ms |

¹ Inter-token latency = (wall time of the 128-token run − time of a 1-token run) / 127; decode
tok/s = batch / inter-token latency.

Before the kernel (plain-PyTorch attention gathering each layer's whole paged block table),
the decode step was ~100 ms at every TP size (9.1 / 10.0 / 10.1 output tok/s at TP=4 / 8 /
16). A device profile of one TP=8 rank (taken before the K/V write moved into the kernel,
16.6 ms per step then) spends 7.5 of the 16.7 ms step in the weight
matmuls, about the HBM floor for its 6.8 GB of weights; the rest is per-op synchronization,
idle time around the all-reduces, and the attention kernel's fixed cost (52 calls of ~66 us).
The accuracy table above was measured with the plain-PyTorch decode attention. With the
kernel (same test, same setup; `test_logits.py` 2 passed) the results stay in the same range:
en_short 32/32, max / mean 0.198 / 0.024; ja_short splits at step 7; chat_en splits at step 19
(as on vLLM Neuron main); passkey_3k 32/32 and answers the key, 2.04 / 0.138; img_shapes splits
at step 24, 1.220 / 0.059; img_coco_cats at step 18, 4.122 / 0.111; aggregate sigma ratio
1.17 (1.12 with the plain attention).

## Example Checkpoints

- <https://huggingface.co/meta-models/Muse-Glimmer-30B> (gated; set `HF_TOKEN`)
- <https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B> (BF16, Apache-2.0)

## Testing

Install the package first, so that TP worker processes register the model:

```bash
pip install -e contrib/models/muse_glimmer
```

The integration test serves the checkpoint on Trn3 and checks text, image, and video answers:

```bash
NEURON_LOGICAL_NC_CONFIG=2 pytest contrib/models/muse_glimmer/test/integration/test_model.py \
    -v -s --timeout=3600
```

The logit test serves Muse-Glimmer-1.5-30B on Trn2 at TP=4 and compares 32 greedy steps of four
prompts with a HuggingFace CPU reference (see [Accuracy](#muse-glimmer-15-30b-on-trn2)). The
reference is computed on the host CPU on the first run (FP32 + BF16, about 2 hours) and cached;
`MUSE_GLIMMER_GOLDENS` can point at a precomputed file with the same layout (`torch.save` of
`input_ids`, `fp32_logits`, `dtype_logits`, as `vllm_neuron.accuracy.get_cached_reference_goldens`
returns):

```bash
NEURON_LOGICAL_NC_CONFIG=2 MUSE_GLIMMER_MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B \
    pytest contrib/models/muse_glimmer/test/integration/test_logits.py -v -s --timeout=14400
```

`test_image_logits` in the same file also runs when `MUSE_GLIMMER_VISION_GOLDENS` points at
HF goldens for image prompts, made on the host CPU with
`test/integration/make_image_goldens.py` (about an hour on 96 cores). It checks that the
pixel values and the expanded prompt ids equal HF's, and bounds the logit error until the
first greedy split at 2x the BF16 HF reference's:

```bash
python contrib/models/muse_glimmer/test/integration/make_image_goldens.py \
    --model /path/to/Muse-Glimmer-1.5-30B --out /path/to/vision_goldens
NEURON_LOGICAL_NC_CONFIG=2 MUSE_GLIMMER_MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B \
    MUSE_GLIMMER_VISION_GOLDENS=/path/to/vision_goldens/goldens.pt \
    pytest contrib/models/muse_glimmer/test/integration/test_logits.py -v -s --timeout=14400
```

The vision position-encoding unit test needs no device and no vLLM; it compares the host-side
metadata with the HF patch embedder of the installed transformers (the 1.5 cases need
transformers with PR #52262):

```bash
pytest --noconftest contrib/models/muse_glimmer/test/unit/test_vision_pos_encoding.py
```

### Trn2 example (Muse-Glimmer-1.5-30B, text)

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="meta-models/Muse-Glimmer-1.5-30B",
    tensor_parallel_size=4,  # one Trn2 device at LNC=2
    max_model_len=4096,
    max_num_seqs=1,
    max_num_batched_tokens=1024,
    num_gpu_blocks_override=1024,
    limit_mm_per_prompt={"image": 1, "video": 0},
    enable_prefix_caching=False,
    additional_config={
        "neuron_config": {"num_batched_tokens_buckets": [1024], "num_seqs_buckets": [1]},
        # the vision graphs are compiled with the model, also for text-only use
        "encoder_neuron_config": {
            "encoder_attention_block_size": 1024,
            "num_encoder_input_buckets": [1024, 1564, 1632, 2080],
            "encoder_cache_num_blocks": 16,
        },
    },
)
out = llm.generate(["The capital of France is"], SamplingParams(temperature=0.0, max_tokens=32))
print(out[0].outputs[0].text)  # " Paris. The capital of Italy is Rome. ..."
```

With several vLLM processes on one host, pick the cores with `NEURON_VISIBLE_DEVICES` (logical
core ids, e.g. `0-3` for the first device at LNC=2); `NEURON_RT_VISIBLE_CORES` is rejected with
multi-process execution.

### Unit tests

CPU-mode tests (no Neuron hardware): the fixed shapes, the encoder sizing hooks, the registration, the processor lookup, and a tiny random-weight model compared with HF transformers at TP=1 and TP=2 (near-greedy: every vLLM token within 0.05 logit of HF's best):

```bash
VLLM_NEURON_CPU_MODE=1 pytest contrib/models/muse_glimmer/test/unit/ -v --forked
```
