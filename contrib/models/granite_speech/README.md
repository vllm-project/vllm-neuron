# Granite Speech (text decoder, granite-speech-3.3-8b)

Serve the text path of Granite Speech (`ibm-granite/granite-speech-3.3-8b`)
with vLLM on AWS Trainium through the `vllm-neuron` plugin: the Granite text
decoder and the tied `lm_head`, in BF16. The Conformer CTC audio encoder and
the QFormer projector are not implemented, so the model takes text in and
gives text out. `src/README.md` describes the architecture and the kernel
paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/granite_speech
```

The install adds `src/` as the package `granite_speech_neuron` and a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`GraniteSpeechForConditionalGeneration`, the architecture in the checkpoint's
`config.json`, in every vLLM process. `vllm serve` and `LLM(...)` then find
the architecture with no other setup.

vLLM has its own class for `GraniteSpeechForConditionalGeneration`, which
takes audio and text input. This registration replaces it while the package is
installed. The differences:

- **Text input only.** The factory does not implement vLLM's multimodal
  interface, so vLLM serves the checkpoint as a text model. The audio encoder
  and projector tensors of the checkpoint are not loaded.
- **The base weights, no LoRA adapter.** The checkpoint has a LoRA adapter on
  `q_proj` and `v_proj` (`adapter_model.safetensors`). The HF model enables it
  only for a prompt with audio (`GraniteSpeechForConditionalGeneration.generate`
  in transformers 5.17), so a text prompt runs the base weights. This model
  loads the base weights only and does not read the adapter.
- **The logits are not divided by `logits_scaling` (16).** The model returns
  `lm_head(hidden)`, as the HF `GraniteSpeechForConditionalGeneration.forward`
  (transformers 5.17) does; vLLM's class uses `GraniteForCausalLM` as its
  language model, which divides by `logits_scaling`. Greedy decoding picks
  the same tokens either way; the logprobs and the sampling at a temperature
  above 0 differ.
- **The weights come from `--revision`.** For a Hub id, the model downloads
  the safetensors files at `--revision` (`resolve_checkpoint_dir` in
  `src/model.py`), so the weights and the config are of the same revision. The
  shared safetensors loader of vLLM Neuron reads the Hub's default branch.

The commands below are the configuration of the integration test: TP 8 at LNC
1 on one `trn2.48xlarge` (8 of its 128 logical NeuronCores at LNC 1; 4 Q heads
and 1 KV head per rank), a 2,048-token model length, and
`--max-num-batched-tokens` equal to `--max-model-len`, so a prompt prefills in
one step. The BF16 text weights are about 16.7 GB with the `lm_head` (a
second copy of the embedding), about 2.1 GB per rank at TP 8, within the 12
GiB of HBM that a rank has at LNC 1.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve ibm-granite/granite-speech-3.3-8b \
    --host 127.0.0.1 --port 8000 \
    --revision 5670dcfae4a296e6993ac53eb25f638c6aaa54d0 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

`--host 127.0.0.1` keeps the server on the loopback interface. The
model-specific arguments:

- `--revision` pins the config, the tokenizer and the weights (see above).
- `--max-num-batched-tokens 2048`: the factory rejects a value below
  `--max-model-len` unless segmented prefill is on, because a later prefill
  chunk would not attend to the earlier ones. Segmented prefill is untested.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "ibm-granite/granite-speech-3.3-8b",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="ibm-granite/granite-speech-3.3-8b",
    revision="5670dcfae4a296e6993ac53eb25f638c6aaa54d0",
    dtype="bfloat16",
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | TP 8, LNC 1: device results pending | Not tested   |

The code in this folder has run on 0.32.0.1.3.0 only; everything outside the
tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/ibm-granite/granite-speech-3.3-8b/tree/5670dcfae4a296e6993ac53eb25f638c6aaa54d0>
  at revision `5670dcfae4a296e6993ac53eb25f638c6aaa54d0`, the revision that
  the tests and the commands above pin (BF16, nine safetensors files, about
  17.3 GB with the audio encoder and the projector; Apache License 2.0).

Other Granite Speech checkpoints are untested. The config (`src/config.py`),
the factory (`src/factory.py`) and the model (`src/model.py`) raise a
`ValueError` for a RoPE scaling (only the default RoPE is implemented), an
attention or MLP bias, an activation other than SiLU, a checkpoint dtype or a
quantization other than BF16, an FP8 KV cache, a config without
`text_config`, an `encoder_neuron_config`, and a `max_num_batched_tokens`
below `max_model_len` with segmented prefill off. The model refuses a TP size
that does not divide the 32 Q heads, the 12,800 MLP intermediate size or the
49,160-id vocabulary, or that the 8 KV heads and the TP size do not divide one
into the other, which leaves TP 1, 2, 4 and 8.

## Testing

The integration test builds a vLLM engine with `LLM(...)` at TP 8 and LNC 1
and validates its logits against the HF
`GraniteSpeechForConditionalGeneration` on text input: two prompts,
`"The color of the sky is"` (6 tokens) and `"A short summary of the history of
the printing press:"` (11 tokens; the tokenizer adds no BOS token), 16
generated tokens each, a 2,048-token model length, batch 1 and batch 4 (each
prompt in all 4 rows). The test compares the raw logits with FP32 and BF16
passes of the HF model on the host CPU through
`multi_prompt_logit_validation`, with the template's BF16 tolerance map
(top-K bounds 0.03, 0.05, 0.08 and 0.09 for K=5, 50, 1000 and all; argmax
bound 1e-5). It asserts `result.passed`: every prompt passes the two-way
check, or the aggregate σ-ratio is at most 1.0, or the aggregate
Bhattacharyya check passes. The tokenizer reports 49,152 ids as `vocab_size`
and has 8 added tokens, and the model scores all 49,160, so the test requests
the logprobs of all 49,160 ids at each step. It needs 8 NeuronCores of one
`trn2.48xlarge`:

```bash
VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/granite_speech/test/integration/test_model.py \
    -v -s --timeout=7200 > /tmp/test_output.txt 2>&1
```

The integration test does not need the `pip install`: it registers the
architecture in its own process, and vLLM's engine core and workers inherit
the registration because they are forked. It fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.

Every test reads the pinned checkpoint from `GRANITE_SPEECH_CHECKPOINT_PATH`
(a local snapshot of the pinned revision) when it is set, and from the
HuggingFace Hub otherwise. From the Hub, the integration test downloads the
JSON and tokenizer files and the nine safetensors files (about 17.3 GB), not
the LoRA adapter files, so the HF reference also runs the base weights.

### Unit tests

`test/unit/` needs no Neuron device and no checkpoint weights. It covers the
entry point and vLLM's view of the factory (a text generation model, not a
multimodal one), the text config and the rejected configurations, the prefill
check of the factory, the TP head layout and the vocabulary check, the weight
mappings against the checkpoint index and the safetensors headers, the TP 8
weight shards, the KV write of a padding slot, and a tiny random checkpoint in
the layout of the real one, served by vLLM on 2 CPU ranks (4 Q heads and 1 KV
head per rank, as at TP 8) and compared three-way with the HF model, once
through the NKI kernels in the simulator and once through the torch
fallbacks. `test_loading.py` also checks the pinned revision and the prompt
lengths that this README states.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/granite_speech/test/unit -v --timeout=1800
```

This folder has no module tests.

The tests load `src/` by file location through `test/_local_src.py`, so they
need neither the repository root on `sys.path` nor a particular working
directory. `test/conftest.py` puts `test/` on `sys.path` for `_local_src.py`
and `test/granite_speech_test_utils.py`, and shuts down the plugin's
`MPExecutor` worker pool at the end of the session. Every contrib model names
its integration test `test_model.py`, so collect one model per pytest
invocation, or pass `--import-mode=importlib`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` | Device results pending (CPU container: 18 passed, 0 failed, 0 skipped) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048; prompts of 6 and 11 tokens, 16 greedy tokens each | Device results pending |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | Device results pending |
| `vllm serve` smoke | The serve command under Usage, `/v1/completions`, `temperature` 0, `max_tokens` 32 | Device results pending |
| `vllm serve` long-prompt smoke | The same server, one prompt of about 1,470 tokens, `max_tokens` 512, `temperature` 0, `ignore_eos` | Device results pending |

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending. `/v1/completions`, `temperature` 0, `max_tokens` 32,
one request per raw prompt (`The capital of France is`, `1, 2, 3, 4, 5,` and
`def fibonacci(n):`); the first 60 characters of each output.

### Model configuration

The architecture class is `GraniteSpeechForConditionalGeneration` (the
`architectures` field of the checkpoint), registered by the
`vllm.general_plugins` entry point, not in `vllm_neuron/model/registry.py`. It
runs the text decoder and the tied `lm_head` in BF16 at TP 8 and LNC 1 (4 Q
heads and 1 KV head per rank), with `--max-model-len 2048` and
`--max-num-batched-tokens 2048` (one prefill step per prompt), prefill bucket
`[2048]`, and decode batch bucket `[1]` or `[4]` in the test and `[4]` in the
server.

### Exceptions

- **Audio input is not implemented.** Text only; the LoRA adapter of the
  checkpoint is not applied. The chat template and `/v1/chat/completions` are
  untested.
- **Context.** Logits are validated up to 27 tokens (an 11-token prompt and 16
  generated tokens) at a 2,048-token model length; the long-prompt serve smoke
  checks lengths only. Longer contexts and other model lengths (the config
  allows 131,072) are untested.
- **Shapes and versions:** TP 1, 2 and 4 (TP 2 runs only in the CPU unit
  tests, on a tiny checkpoint), LNC 2, multi-node, batch sizes other than 1
  and 4, Trn3, other vLLM Neuron versions.
- **Features:** quantization and the FP8 KV cache (rejected), prefix caching,
  segmented (chunked) prefill, prompt embeddings, decode context-length
  buckets.
- **Not run:** LoRA, speculative decoding, non-greedy sampling, a dataset
  accuracy evaluation, latency and throughput, the offline `LLM(...)` example.
- **Checkpoints:** other Granite Speech checkpoints are untested.
