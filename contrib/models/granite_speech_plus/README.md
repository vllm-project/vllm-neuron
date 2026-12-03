# Granite Speech Plus (text decoder, granite-speech-4.1-2b-plus)

Serve the text path of Granite Speech Plus
(`ibm-granite/granite-speech-4.1-2b-plus`) with vLLM on AWS Trainium through
the `vllm-neuron` plugin: the Granite text decoder and the tied `lm_head`, in
BF16. The Conformer audio encoder and the QFormer projector are not
implemented, so the model takes text in and gives text out. `src/README.md`
describes the architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/granite_speech_plus
```

The install adds `src/` as the package `granite_speech_plus_neuron` and a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`GraniteSpeechPlusForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process. `vllm serve` and `LLM(...)`
then find the architecture with no other setup.

vLLM has its own class for `GraniteSpeechPlusForConditionalGeneration`, which
takes audio and text input. This registration replaces it while the package is
installed. The differences:

- **Text input only.** The factory does not implement vLLM's multimodal
  interface, so vLLM serves the checkpoint as a text model. The audio encoder
  and projector tensors of the checkpoint are not loaded.
- **The logits are not divided by `logits_scaling` (8).** The model returns
  `lm_head(hidden)`, as the HF `GraniteSpeechPlusForConditionalGeneration`
  (transformers 5.17) does; vLLM's class divides by `logits_scaling`. Greedy
  decoding picks the same tokens either way; the logprobs and the sampling at
  a temperature above 0 differ.
- **The weights come from `--revision`.** For a Hub id, the model downloads
  the safetensors files at `--revision` (`resolve_checkpoint_dir` in
  `src/model.py`), so the weights and the config are of the same revision. The
  shared safetensors loader of vLLM Neuron reads the Hub's default branch,
  which has other weights (see Example Checkpoints).

The commands below are the tested configuration: TP 16 at LNC 1 on one
`trn2.48xlarge` (1 Q head and 1 KV head per rank, each KV head on 4 ranks), a
2,048-token model length, and `--max-num-batched-tokens` equal to
`--max-model-len`, so a prompt prefills in one step.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve ibm-granite/granite-speech-4.1-2b-plus \
    --host 127.0.0.1 --port 8000 \
    --revision 1454e6e1e33845ca9280ff65f52cf1141ba6e6e2 \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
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
        "model": "ibm-granite/granite-speech-4.1-2b-plus",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="ibm-granite/granite-speech-4.1-2b-plus",
    revision="1454e6e1e33845ca9280ff65f52cf1141ba6e6e2",
    dtype="bfloat16",
    tensor_parallel_size=16,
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
| Trn2                   | Working (TP 16, LNC 1)          | Not tested       |

A cell marked "Not tested" is untested, not known to fail.

## Example Checkpoints

- <https://huggingface.co/ibm-granite/granite-speech-4.1-2b-plus/tree/1454e6e1e33845ca9280ff65f52cf1141ba6e6e2>
  — the only checkpoint with recorded runs, at revision
  `1454e6e1e33845ca9280ff65f52cf1141ba6e6e2`, which the tests pin. The model
  card gives the Apache License 2.0.

The default branch of the repository is at a later commit (`e69efe37`, "Model
weights and configuration updates"), with other weights and YaRN RoPE scaling
in `text_config.rope_parameters` (`rope_type` `yarn`, `factor` 4). The config
of this folder rejects that revision, because the model applies the default
RoPE. Other Granite Speech checkpoints are untested.

The config and the factory also reject an activation other than SiLU, an
attention or MLP bias, a checkpoint dtype or a quantization other than BF16, an
FP8 KV cache, a config without `text_config`, an `encoder_neuron_config`, a TP
degree that does not divide the Q heads or the intermediate size (or that the
KV heads and the TP degree do not divide one into the other), and chunked
prefill without segmented prefill.

## Testing

The integration test builds a vLLM engine with `LLM(...)` at TP 16 and LNC 1
and validates its logits against the HF
`GraniteSpeechPlusForConditionalGeneration` on text input: two prompts (6 and
11 tokens; the tokenizer adds no BOS token), 16 generated tokens each, a
2,048-token model length, batch 1 and batch 4. The tokenizer reports 100,352
ids and the model scores 100,353, so the test requests the logprobs of all
100,353 ids at each step. It needs 16 NeuronCores of one `trn2.48xlarge`:

```bash
pytest contrib/models/granite_speech_plus/test/integration/test_model.py \
    -v -s --timeout=7200
```

The integration test does not need the `pip install`: it registers the
architecture in its own process, and vLLM's engine core and workers inherit
the registration because they are forked. It fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.

Every test reads the pinned checkpoint from
`GRANITE_SPEECH_PLUS_CHECKPOINT_PATH` (a local snapshot of the pinned
revision) when it is set, and from the HuggingFace Hub otherwise.

### Unit tests

`test/unit/` needs no Neuron device. It covers the entry point and vLLM's view
of the factory (a text generation model, not a multimodal one), the text
config and the rejected configurations, the prefill check of the factory and
the TP head layout, the FP32-output projections (torch paths, and kernel paths
in the NKI simulator), the weight mappings and the TP 16 shards, and a tiny
random checkpoint in the layout of the real one, served by vLLM on 2 CPU ranks
and compared three-way with the HF model, once through the NKI kernels in the
simulator and once through the torch fallbacks. `test_loading.py` also checks
the pinned revision and the prompt lengths that this README states.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/granite_speech_plus/test/unit -v --timeout=1800
```

This folder has no module tests.

The tests load `src/` by file location through `test/_local_src.py`, so they
need neither the repository root on `sys.path` nor a particular working
directory. `test/conftest.py` puts `test/` on `sys.path` for `_local_src.py`
and `test/granite_speech_plus_test_utils.py`, and shuts down the plugin's
`MPExecutor` worker pool at the end of the session. Every contrib model names
its integration test `test_model.py`, so collect one model per pytest
invocation, or pass `--import-mode=importlib`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint revision `1454e6e1e33845ca9280ff65f52cf1141ba6e6e2`: the
integration test read a local snapshot of it, and the server got the Hub id
with `--revision`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` | 24 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 16, LNC 1, BF16, batch 1, model length 2,048; prompts of 6 and 11 tokens, 16 greedy tokens each | PASSED, 2/2 prompts |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, 2/2 prompts |
| `vllm serve` smoke | The serve command under Usage (installed with `pip install --no-deps -e`), `/v1/completions`, `temperature` 0, `max_tokens` 32 | Passed, 3 of 3 prompts (3, 32 and 19 completion tokens). One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, one 1,452-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 1,452 prompt tokens, 512 completion tokens, `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` (6 tokens) | PASSED | 0.0132 at token 1 (`'.'`) | 0.0132 at token 1 | 0.0132 at token 1 | 0.0132 at token 1 | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` (11 tokens) | PASSED | 0.0113 at token 13 (`' Gutenberg'`) | 0.0164 at token 13 | 0.0164 at token 13 | 0.0192 at token 13 | at token 15 (`'<\|end_of_text\|>'`), gap 0.0000 |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0179 at row 2, token 7 (`'<\|fim_middle\|>'`) | 0.0179 at row 2, token 7 | 0.0179 at row 2, token 7 | 0.0179 at row 2, token 7 | none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0121 at row 1, token 9 (`'th'`) | 0.0170 at row 1, token 13 (`' Gutenberg'`) | 0.0170 at row 1, token 13 | 0.0186 at row 1, token 13 | none |

Neuron against the CPU BF16 reference (token N is the N-th generated token, 0
the first; the quoted text is the FP32 greedy token at that step). Both cases
pass on the per-prompt two-way check (2/2 prompts within every `TOL_MAP`
bound), while the aggregate σ-ratios are 1.0511 and 1.0372 (> 1.0) and
`agg_bc` is FAIL in both; `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in
both cases.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris.'` (the whole output) |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' #function to find fibonacci series\ndef fibonacci_series(n):'` |

The long-prompt smoke (a synthetic ledger of 52 trade records) checks the
lengths and the finish reason only; its completion starts
`' Record 1: On day 126, the depot in Quito weighed 955 units '` and later
emits the `<|fim_prefix|>`, `<|fim_suffix|>` and `<|fim_middle|>` tokens.

### Model configuration

The architecture class is `GraniteSpeechPlusForConditionalGeneration` (the
`architectures` field of the checkpoint), registered by the
`vllm.general_plugins` entry point, not in `vllm_neuron/model/registry.py`. It
runs the text decoder and the tied `lm_head` in BF16 at TP 16 and LNC 1 (1 Q
head and 1 KV head per rank), with `--max-model-len 2048` and
`--max-num-batched-tokens 2048` (one prefill step per prompt), prefill bucket
`[2048]`, and decode batch bucket `[1]` or `[4]` in the test and `[4]` in the
server.

### Exceptions

- **Audio input is not implemented.** Text only; the chat template and
  `/v1/chat/completions` are untested.
- **Context.** Logits are validated up to 27 tokens (13 of the 16 of prompt 1
  follow the FP32 `<|end_of_text|>`); the 1,452-token smoke checks lengths only.
- **Shapes and versions:** TP 1, 2, 4 and 8, LNC 2, model lengths other than
  2,048, batch sizes other than 1 and 4, Trn3, other vLLM Neuron versions.
- **Features:** quantization and the FP8 KV cache (rejected), prefix caching,
  segmented (chunked) prefill, prompt embeddings, decode context-length buckets.
- **Not run:** LoRA, speculative decoding, non-greedy sampling, a dataset
  accuracy evaluation, latency and throughput, the offline `LLM(...)` example.
- **Checkpoints:** the default branch of the repository and other Granite
  Speech checkpoints are untested.
