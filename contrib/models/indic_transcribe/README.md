# indic-transcribe-core (bodhan-ai/indic-transcribe-core)

Serve the speech recognition model `bodhan-ai/indic-transcribe-core`
with vLLM on AWS Trainium through the `vllm-neuron` plugin. The checkpoint's
architecture is called IndicCanary (`IndicCanaryForConditionalGeneration`),
so the classes in `src/` keep that name. The model is a NeMo Canary-style
encoder-decoder: a 32-layer FastConformer audio encoder and a 24-layer
Transformer decoder with cross-attention, 7,152 tokens of vocabulary. A
request takes one 16 kHz mono clip and a language and returns the transcript
tokens. The implementation is in `src/`, and `src/README.md` describes the
architecture and the feature status.

vLLM Neuron has no encoder-decoder runner, so the port serves the model as a
decoder with an audio prefix: the encoder output of a clip fills the first
`N` positions of the request's KV cache, and the decoder's cross-attention
reads them there (`src/README.md`, "How the model is served").

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder. The package registers the
architecture with vLLM in every process (front end, engine core, workers)
through a `vllm.general_plugins` entry point, and the engine needs the
package importable by name for its encoder-cache manager:

```bash
pip install -e contrib/models/indic_transcribe
```

The checkpoint is gated: accept its licence on the Hub and log in
(`huggingface-cli login`) before you download it.

### Serve with the OpenAI-compatible server

`vllm serve` starts with this configuration, but no OpenAI endpoint takes
audio for this model:
- `/v1/audio/transcriptions` is not registered (404). The model does not
  implement vLLM's transcription interface.
- Chat completions need a tokenizer and a chat template, and the checkpoint
  has neither in a form vLLM loads (the engine runs with
  `--skip-tokenizer-init`).
- `/v1/completions` accepts the token prompt, but it cannot carry audio.

Use the Python API below for transcription. The server command that was
checked (it starts, and `/v1/models` lists the model) is:

```bash
NEURON_LOGICAL_NC_CONFIG=2 vllm serve <checkpoint dir> --host 127.0.0.1 \
    --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 1024 \
    --max-num-batched-tokens 512 --max-num-seqs 16 --block-size 32 \
    --max-logprobs 0 --no-enable-prefix-caching --async-scheduling \
    --skip-tokenizer-init --limit-mm-per-prompt '{"audio": 1}' \
    --additional-config '{"logical_nc_config": 2, "encoder_neuron_config": {"tp_size": 1, "dp_size": 1, "encoder_attention_block_size": 32, "encoder_graph_shapes": [[32, 1], [32, 2], [32, 4], [32, 6], [32, 8], [32, 12]], "encoder_cache_num_blocks": 8192}, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [512], "num_seqs_buckets": [1, 2, 4, 8, 16], "decode_context_length_buckets": [256, 512]}}' \
    --ec-manager-config '{"encoder_cache_manager_cls": "indic_transcribe_neuron.encoder_cache_manager.BlockEncoderCacheManager"}'
```

### Offline inference with the Python API

The prompt is the checkpoint's 10-token task prompt for the language. The
checkpoint's `tokenizer_config.json` lists it per language
(`prompt_ids_by_lang`); the engine itself needs no tokenizer. The processor
inserts the audio placeholders in front of the prompt.

```python
import json
import os

import soundfile as sf
from huggingface_hub import snapshot_download
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

model_dir = snapshot_download(
    "bodhan-ai/indic-transcribe-core",
    revision="e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537",
)
prompts_by_lang = json.load(open(os.path.join(model_dir, "tokenizer_config.json")))[
    "prompt_ids_by_lang"
]

llm = LLM(
    model=model_dir,
    tensor_parallel_size=1,
    dtype="bfloat16",
    max_model_len=1024,
    max_num_batched_tokens=512,
    max_num_seqs=16,
    block_size=32,
    max_logprobs=0,
    enable_prefix_caching=False,
    async_scheduling=True,
    skip_tokenizer_init=True,
    limit_mm_per_prompt={"audio": 1},
    additional_config={
        "logical_nc_config": 2,
        "encoder_neuron_config": {
            "tp_size": 1,
            "dp_size": 1,
            "encoder_attention_block_size": 32,
            # Encoder buckets in 32-row blocks: 2.55 / 5.11 / 10.23 / 15.35 /
            # 20.47 / 30.71 s of audio.
            "encoder_graph_shapes": [
                [32, 1],
                [32, 2],
                [32, 4],
                [32, 6],
                [32, 8],
                [32, 12],
            ],
            "encoder_cache_num_blocks": 8192,
        },
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [512],
            "num_seqs_buckets": [1, 2, 4, 8, 16],
            "decode_context_length_buckets": [256, 512],
        },
    },
    # Required: the scheduler must charge the encoder cache in whole 32-row
    # device blocks (see src/README.md, "Encoder cache").
    ec_manager_config={
        "encoder_cache_manager_cls": "indic_transcribe_neuron.encoder_cache_manager.BlockEncoderCacheManager",
    },
)

wav, sr = sf.read("clip.wav", dtype="float32")  # 16 kHz mono, at most 30.7 s
assert sr == 16000 and wav.ndim == 1
prompt = TokensPrompt(
    prompt_token_ids=prompts_by_lang["hi"], multi_modal_data={"audio": (wav, sr)}
)
params = SamplingParams(
    temperature=0, max_tokens=512, stop_token_ids=[3], detokenize=False
)
out = llm.generate([prompt], params)
token_ids = out[0].outputs[0].token_ids
```

`token_ids` are the transcript tokens, ending with EOS (id 3). To get text,
decode them with the checkpoint's own tokenizer
(`tokenization_indic_canary.py` in the checkpoint folder:
`IndicCanaryTokenizer.from_pretrained(model_dir).decode(token_ids[:-1])`).

Run it with the logical core count the configuration expects:

```bash
NEURON_LOGICAL_NC_CONFIG=2 python my_script.py
```

If the engine stops with "No EFA device found", also set
`NEURON_SKIP_EFA_AFFINITY=1` (see Testing). This applies to every command here
that starts the engine.

The first run compiles the encoder, prefill and decode graphs (one LNC 2
core, TP 1). Later runs read them from the compile cache.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.4.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 1, LNC 2; `trn2.48xlarge`) | Not tested |

The code in this folder has run on the configuration above only; everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/bodhan-ai/indic-transcribe-core/tree/e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537>
  — the checkpoint the port was validated on, at revision
  `e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537`. The repository's default
  branch has moved since then; later revisions are untested.

**Licence.** The checkpoint is gated and published under the Indic Open Model
License v1.0 (the model card's licence field is `other`), not under
Apache-2.0. The licence gives no-cost use, including commercial self-hosting.
Among its terms:
- a product or service that makes the model available to others must show
  the notice "Built with [Model Name] from Bodhan AI / AI4Bharat."
  (Section 2);
- third-party hosting (hosted or API access for others) needs Bodhan AI's
  prior written approval;
- derivatives carry the same licence;
- very large-scale product use needs a separate licence (Section 14);
- a defined set of harmful uses is prohibited (Section 10).

The model card also notes that the base model, `nvidia/canary-1b-v2`, carries
its own licence terms. Read both on the model card before you use or
redistribute the weights.

This folder contains no weights and no audio. Its code is a reimplementation
for vLLM Neuron that follows the checkpoint's modeling code (whose file headers
say Apache-2.0) and NVIDIA NeMo (Apache-2.0); the copyright notices are kept
in the source files.

## Testing

The integration test serves the model through vLLM on Neuron and compares
the generated tokens with the checkpoint's own inference code
(`IndicTranscribe.transcribe`) in FP32 on the host CPU. It needs one logical
NeuronCore at LNC 2 on a `trn2` instance, the package installed as above,
and access to the gated checkpoint:

```bash
NEURON_LOGICAL_NC_CONFIG=2 \
    pytest contrib/models/indic_transcribe/test/integration/test_model.py \
    -v -s --timeout=10800
```

It downloads 14 public FLEURS test clips at run time (`google/fleurs`,
CC-BY-4.0): for each of `hi`, `bn`, `ta`, `te`, `mr`, `kn` and `en`, the
first two clips of 2 to 8 seconds in file-name order. It submits them all at
once and passes when every clip's tokens equal the FP32 reference, except at
most one clip that is a near tie: at the first differing step the reference's
two best logits are less than 0.1 apart and the device picked the second.
On the `trn2.48xlarge` used for validation, the engine stopped with
"RuntimeError: No EFA device found at /sys/bus/pci/devices/<BDF>/infiniband"
until `NEURON_SKIP_EFA_AFFINITY=1` was set. vLLM Neuron's message describes
EFA affinity as "a CPU performance optimization, not a correctness
requirement". The validation runs below set it.
Set `INDIC_TRANSCRIBE_CHECKPOINT_DIR` to a local snapshot of the pinned revision
to skip the checkpoint download.

### Unit tests

`test/unit/` needs no Neuron device:

- `test_config.py`: the HF config view and its round trip, the `AutoConfig`
  registration, `IndicCanaryConfig.from_configs` and its limits, the encoder
  row count and the mel frame count against reference computations, the
  M-RoPE side channel that carries `N`, and the package entry point.
- `test_features_and_weights.py`: the mel normalization and padding, the
  too-short clip error, BatchNorm folding into the depthwise convolution, and
  parity with the checkpoint's feature extractor (only when
  `INDIC_TRANSCRIBE_CHECKPOINT_DIR` is set).
- `test_encoder_cache_manager.py`: a random schedule simulation of
  `BlockEncoderCacheManager` against a device cache of whole blocks, with the
  stock manager as the control that overflows.

```bash
VLLM_NEURON_CPU_MODE=1 pytest contrib/models/indic_transcribe/test/unit -v
```

### Module tests

This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.4.0, Neuron SDK 2.34 (final commit)

The runs used one `trn2.48xlarge`. The software was:
- vLLM 0.32.0, with vLLM Neuron 0.32.0.1.4.0 from a clean clone of this
  branch on upstream main;
- neuronx-cc 2.29.16866.0, Python 3.12.3.

The model ran with the configuration of the usage example:
- one LNC 2 core, TP 1;
- BF16 weights and compute, with an FP32 output layer;
- greedy sampling on the device;
- Model Runner V2, chosen by the allowlist and not by an environment variable;
- `NEURON_SKIP_EFA_AFFINITY=1`.

The checkpoint was at revision `e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537`.
Only the benchmark's own processes held a Neuron device during the timing
runs.

| Test | Result |
|---|---|
| Unit tests, `test/unit` | 24 passed, 1 skipped (the checkpoint feature-extractor parity test); 25 passed with `INDIC_TRANSCRIBE_CHECKPOINT_DIR` set |
| Integration test, `test/integration/test_model.py` | PASSED: 14 of 14 clips token-exact, no near ties (12 min 15 s) |
| 62 clips (accuracy) | Token-exact on 62/62 at batch 16 and with all 62 at once, 61/62 at batch 1 (see Accuracy) |
| 700 FLEURS clips (accuracy) | See Accuracy |
| 5 s and 10 s timing | See Latency and throughput |

#### Accuracy

The set is the FLEURS test split, 700 clips: for each language, the first 100
clips in file-name order that fit the 30.7 s limit. They ran in decode
batches of up to 16. The reference is the checkpoint's
`IndicTranscribe.transcribe` in FP32 on the host CPU. Before WER and CER, the
text is normalized:
- NFC and lower case;
- Unicode format characters deleted;
- other punctuation and symbols replaced by a space.

| Language | Clips | Tokens equal to FP32 | WER device | WER FP32 | CER device | CER FP32 |
|---|---|---|---|---|---|---|
| All | 700 | 688 | 0.1425 | 0.1426 | 0.0555 | 0.0554 |
| bn | 100 | 99 | 0.1343 | 0.1348 | 0.0413 | 0.0414 |
| en | 100 | 94 | 0.0783 | 0.0778 | 0.0486 | 0.0476 |
| hi | 100 | 100 | 0.0829 | 0.0829 | 0.0329 | 0.0329 |
| kn | 100 | 99 | 0.1480 | 0.1480 | 0.0388 | 0.0386 |
| mr | 100 | 98 | 0.1823 | 0.1828 | 0.0572 | 0.0573 |
| ta | 100 | 99 | 0.2354 | 0.2348 | 0.1056 | 0.1054 |
| te | 100 | 99 | 0.1797 | 0.1803 | 0.0571 | 0.0574 |

Of the 12 clips whose tokens differ:
- 7 are near ties. At the first differing step the device picked the
  reference's second token, and the two best FP32 logits were at most 0.061
  apart.
- 3 are English clips that reached the 512-token cap with different lengths.
- 2 differ after the 64 steps whose reference logits were kept, so their
  margin was not checked.

There is also a set of 62 shorter clips:
- 49 FLEURS clips of 2 to 10 s (7 per language);
- 5 code-switched Hindi-English clips from the MUCS 2021 blind test;
- 8 FLEURS clips of 12 to 30.7 s.

On these 62 clips the tokens equal the FP32 reference:
- on 62/62 at batch 16 and with all 62 submitted at once;
- on 61/62 at batch 1. One Kannada clip (`kn_10342535942444179345`) flips a
  near tie at step 75 (FP32 margin 0.0033).

The 5 Hindi-English clips give the same text as the FP32 reference (WER 0.6727
on both). Five clips are too few for a WER claim.

#### Latency and throughput

The clips are FLEURS clips of about 5 and 10 s, one per language. Latency is
measured in-process, from submit to the last token. It includes the mel
features, the encoder, prefill and decode.

| | 5 s | 10 s |
|---|---|---|
| Batch 1, p50 / p95 latency (ms) | 186.0 / 498.8 | 313.8 / 877.2 |
| Batch 1, Indic clips p50 / p95 (ms) | 180.6 / 194.3 | 313.6 / 409.6 |
| Batch 1, English clip p50 / p95 (ms) | 498.7 / 500.4 | 877.0 / 877.7 |
| Batch 8, p50 / p95 latency (ms) | 495.5 / 820.6 | 762.2 / 1370.0 |
| 8 concurrent clients, audio seconds per second | 67.4 | 73.6 |

English transcripts have 3 to 5 times as many tokens per second of audio as
the Indic ones, so the English clip sets the batch-1 p95.

#### Development build on vLLM Neuron 0.32.0.1.3.0 (not rerun on the final commit)

These numbers come from the same model code and configuration on vLLM Neuron
0.32.0.1.3.0 (SDK 2.34), before the folder was renamed and the diagnostic
switches were removed. The final commit gave the same 5 s and 10 s numbers
within 1.3 ms.

| Clip length | 20 s | 30 s |
|---|---|---|
| Batch 1, p50 / p95 latency (ms) | 513.5 / 1109.1 | 1127.7 / 1720.8 |
| Best audio seconds per second (batch or concurrency up to 16) | 115.4 | 103.9 |

### Known limits

- **Clip length:** at most 30.7 s per request (384 encoder rows, the largest
  encoder bucket). Longer audio must be split by the caller. The prefill
  token bucket must be at least 384 for that reason.
- **Language:** the language must be given in the prompt. The checkpoint's
  own language identification (`lid.py`) and long-form splitting
  (`long_form.py`) are host-side helpers that this port does not include.
- **English is slower** than the Indic languages (more tokens per second of
  audio).
- **Token differences:** BF16 compute flips some near-tie tokens against the
  FP32 reference (see Accuracy).
- **Configuration:** the `ec_manager_config` above is required. With the
  stock encoder-cache manager the scheduler counts exact rows while the
  device cache holds whole blocks, and a full device cache fails the request
  ("Encoder cache full").
- **`vllm serve`:** the server starts, but no endpoint takes audio for this
  model (see Usage).
- **Not tested:** TP above 1, LNC 1, Trn3, other SDK or vLLM Neuron versions,
  non-greedy sampling, prefix caching, chunked prefill, the ITN
  and romanized output modes, timestamps, other checkpoints.
