# Fun-ASR-Nano (text decoder, Fun-ASR-Nano-2512-vllm)

This folder serves the text path of Fun-ASR-Nano with vLLM on AWS Trainium
through the `vllm-neuron` plugin: the text decoder and the tied `lm_head` of
`allendou/Fun-ASR-Nano-2512-vllm`, in BF16. The decoder is a dense Qwen3
decoder with the Qwen3-0.6B geometry: 28 layers, hidden size 1024, GQA
attention (16 Q heads, 8 KV heads, head_dim 128) with a per-head RMSNorm on Q
and K before RoPE, no bias, a SiLU gated MLP, 1D RoPE (theta 1e6) and an
`lm_head` tied to the token embedding. The SenseVoice audio encoder and the
audio adaptor are not implemented: the model takes text in and gives text
out, and it does not transcribe audio. The decoder of this checkpoint is
trained for transcription, so its completions of plain text prompts are not
useful text (see Exceptions). `src/README.md` describes the architecture and
the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/fun_asr
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `FunASRForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `FunASRForConditionalGeneration`, a
transcription-only model (`supports_transcription_only = True`) that takes
audio through `/v1/audio/transcriptions`. This registration replaces it while
the package is installed. The differences from vLLM's class:

- The model takes text input only and serves text generation
  (`/v1/completions`). The factory does not implement vLLM's multimodal or
  transcription interfaces, so vLLM creates no multimodal config for the
  model and serves the checkpoint as a text model. The transcription endpoint
  is not available while the package is installed.
- The weight loading reads the `llm.model.*` text decoder tensors and skips
  the `audio_encoder.*` and `audio_adaptor.*` tensors. The `lm_head` reads the
  token embedding, because `tie_word_embeddings` is true in the checkpoint's
  config; the separate `llm.lm_head.weight` of the checkpoint holds the same
  values at the pinned revision.

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 1 on one `trn2.48xlarge`: 8 logical NeuronCores (8
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 16 Q heads and 8 KV heads give each rank 2 Q heads and 1 KV head. From
the parameter shapes, the BF16 text decoder, embedding and `lm_head` shards
take about 0.19 GB of the 12 GiB of HBM of each rank. The model length is
2048 tokens, and a prompt prefills in one step (`--max-num-batched-tokens`
equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve allendou/Fun-ASR-Nano-2512-vllm \
    --host 127.0.0.1 --port 8000 \
    --revision e718b36e2578203ec893e9b488239225f8d668e2 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on
  (`kv_segment_size_buckets`), because a later chunk would not see the
  earlier ones. Segmented prefill is untested on a device.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the Hub's default
  branch (it downloads them without a revision). To serve the weights of the
  pinned revision, download that revision and pass its local directory as the
  model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "allendou/Fun-ASR-Nano-2512-vllm",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="allendou/Fun-ASR-Nano-2512-vllm",
    revision="e718b36e2578203ec893e9b488239225f8d668e2",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
for output in llm.generate(["The capital of France is"], sampling_params):
    print(output.outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Device results pending (TP 8, LNC 1)  | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/allendou/Fun-ASR-Nano-2512-vllm/tree/e718b36e2578203ec893e9b488239225f8d668e2>
  — the checkpoint that the tests use, at revision
  `e718b36e2578203ec893e9b488239225f8d668e2`, which the tests pin. Its
  `config.json` is a flat Qwen3 config (`model_type` `qwen3`) with an
  `audio_encoder_conf` entry, and its weights are one `model.safetensors`
  file. The model card at this revision names no license; check the terms of
  the checkpoint before you use it.

Other Fun-ASR checkpoints are untested. The config and the factory reject a
model type other than `qwen3`, a sliding window, an attention bias, an
activation other than SiLU, a RoPE type other than `default`, a quantization
other than BF16, an `encoder_neuron_config`, a TP degree that does not divide
the heads, the intermediate size or the vocabulary, and a chunked prefill
without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `FUN_ASR_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 1 and validates its logits against the HF reference of the text
decoder (the HF `Qwen3ForCausalLM` with the checkpoint's `llm.model.*`
tensors and the tied `lm_head`), with two short prompts and 16 generated
tokens each at a 2048-token model length, batch 1 and batch 4. It asserts
`result.passed` of `multi_prompt_logit_validation`. It needs 8 NeuronCores of
one `trn2.48xlarge`. The test registers the architecture in its own process
and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/fun_asr/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, vLLM's own class for the
  architecture, the lazy and repeatable `register()`, and vLLM's view of the
  factory (a text generation model, not a pooling, multimodal or transcription
  model).
- `test_config.py`: the config of the pinned checkpoint from each config form,
  the rejected configurations, the tied and untied head settings, the TP head
  layout, and the pinned revision in the tests and this README.
- `test_weight_mapping.py`: the weight mappings against the tensor names of
  the pinned revision (the tied `lm_head` reads the embedding, and the audio
  tensors stay unread).
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the head geometry of
  Fun-ASR-Nano-2512 on 8 CPU ranks (TP 8). It checks that the shards of the
  production `load_weights` put back together give the checkpoint (and the
  embedding for the tied `lm_head`), and that the logits match the HF
  reference (FP32 and BF16, three-way) for a padded prefill, a two-chunk
  segmented prefill and batch-2 decode steps.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/fun_asr/test/unit -v --timeout=1800
```

Result on vLLM Neuron 0.32.0.1.3.0 (CPU mode, `FUN_ASR_CHECKPOINT_DIR` set):
19 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending: three short `/v1/completions` prompts with
`max_tokens` 32 and `temperature` 0, and one long prompt of 1,280 to 1,472
tokens with `max_tokens` 512, against the serve command in Usage.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `FunASRForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Text decoder and tied `lm_head`, BF16 |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test uses two short prompts |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/fun_asr` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 8 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees and LNC 2 are untested on a device.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers only the two short prompts (plus 16 generated
  tokens). Longer contexts are untested by the logit test: the
  long-prompt serve smoke checks only the generated text of one prompt of
  1,280 to 1,472 tokens. Model lengths above 2048 tokens are untested. The
  checkpoint's `max_position_embeddings` is 40960.
- Audio input and `/v1/audio/transcriptions` are not implemented. vLLM Neuron
  0.32.0.1.3.0 reads the encoder budget and the encoder-cache layout of a
  model through its own model list (`vllm_neuron/model/registry.py`), which a
  contrib folder does not change, so this folder serves the text path only.
  Speech recognition, the purpose of the checkpoint, needs that path.
- The decoder of the checkpoint is trained to write transcripts after the
  audio embeddings, and its completions of plain text prompts are not useful
  text. With the HF reference of the tests (BF16, greedy, 32 tokens),
  `The capital of France is` and `def fibonacci(n):` end at once with
  `<|im_end|>`, so vLLM returns an empty completion for them, and
  `The color of the sky is` continues with ` are are are …`. The logit test
  compares the logits of the model with those of the reference, not the
  quality of the text.
- Only `/v1/completions` is exercised. The chat template of the checkpoint and
  `/v1/chat/completions` are untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, decode context-length buckets, LoRA,
  speculative decoding, non-greedy on-device sampling, and a dataset accuracy
  evaluation.
- The offline `LLM(...)` example in Usage was not run as written. The
  integration test builds its engine with the same TP, LNC, lengths and
  buckets, plus the logit-validation arguments and its own registration.
- Other Fun-ASR checkpoints are untested.
