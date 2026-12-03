# Fun-Audio-Chat (text decoder, Fun-Audio-Chat-8B)

Serve the text path of `FunAudioLLM/Fun-Audio-Chat-8B` with vLLM on AWS
Trainium through the `vllm-neuron` plugin: the dense Qwen3 text decoder
(Qwen3-8B geometry: 36 layers, hidden size 4096, 32 Q heads, 8 KV heads,
head_dim 128, QK norm) and its separate `lm_head`, in BF16. The audio towers
of the checkpoint are not implemented: the model takes text in and gives text
out. The implementation is in `src/`, and `src/README.md` describes the
architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/funaudiochat
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `FunAudioChatForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process. `vllm serve` and `LLM(...)`
then find the architecture with no other setup.

vLLM has its own class for `FunAudioChatForConditionalGeneration`, a
multimodal model that takes audio and text input. While this package is
installed, the registration replaces it: vLLM still reads the nested
`config.json` with its own `FunAudioChatConfig`, but serves the checkpoint as
a text model and does not accept audio input. The weight loading reads the
`language_model.model.*` decoder tensors and `language_model.lm_head.weight`,
and skips the `continuous_audio_tower.*`, `audio_tower.*` and
`audio_invert_tower.*` tensors.

### Serve with the OpenAI-compatible server

These are the flags of the tested serve run. `--host 127.0.0.1` keeps the
server local to the host. The first start compiles the model graphs, which
can take longer than the default timeouts of vLLM and of the Neuron compiler.
The integration test raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve FunAudioLLM/Fun-Audio-Chat-8B \
    --host 127.0.0.1 --port 8000 \
    --revision 7bf72dc7c705493f817178a0859efff91e9cf73c \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. Without segmented prefill (`kv_segment_size_buckets`,
  untested on a device) the factory rejects a smaller value, because a later
  chunk would not see the earlier ones.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader downloads the safetensors files of a Hub id from the default branch,
  without a revision. To serve the weights of the pinned revision, download
  that revision and pass its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "FunAudioLLM/Fun-Audio-Chat-8B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="FunAudioLLM/Fun-Audio-Chat-8B",
    revision="7bf72dc7c705493f817178a0859efff91e9cf73c",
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
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)                 | Not tested       |

"Not tested" means untested, not known to fail.

## Example Checkpoints

- <https://huggingface.co/FunAudioLLM/Fun-Audio-Chat-8B/tree/7bf72dc7c705493f817178a0859efff91e9cf73c>
  — the only checkpoint with recorded runs, at revision
  `7bf72dc7c705493f817178a0859efff91e9cf73c`, which the tests pin. Its
  `config.json` nests the Qwen3 decoder config under `text_config` and the
  audio tower config under `audio_config`. The model card gives the Apache
  License 2.0.

Other Fun-Audio-Chat checkpoints are untested. The config and the factory
reject what this implementation does not cover, for example a text model type
other than `qwen3`, a sliding window, an attention bias, RoPE scaling, a
quantization other than BF16, an FP8 KV cache or a TP degree that does not fit
the heads; `src/README.md` lists every check under Limits.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 and validates its logits against a HuggingFace reference of the text
decoder: the HF `Qwen3ForCausalLM` built from the checkpoint's `text_config`,
with the `language_model.*` tensors. It runs two short prompts (6 and 11
tokens) with 16 generated tokens each, at batch 1 and batch 4 and a 2048-token
model length, and asserts `result.passed` of `multi_prompt_logit_validation`.
It needs 8 NeuronCores of one `trn2.48xlarge`:

```bash
pytest contrib/models/funaudiochat/test/integration/test_model.py \
    -v -s --timeout=10800
```

The integration test does not need the `pip install`: it registers the
factory itself, and vLLM's engine core and workers inherit the registration
through the default `fork` start method, so the test fails early if
`VLLM_WORKER_MULTIPROC_METHOD` is anything else.

The tests read the pinned checkpoint from `FUNAUDIOCHAT_CHECKPOINT_PATH` (a
local snapshot) when it is set, and from the HuggingFace Hub otherwise. They
load this folder's code by file location through `test/_local_src.py`, so
nothing needs to be on `sys.path`. Collect one contrib model per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device and reads only the configs, the index and
the tokenizer of the checkpoint, not its weights:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory as a text generation model.
- `test_config.py`: the text config from each config form, the rejected
  configurations, the TP head layout, and the pinned revision and prompt token
  counts in the tests and this README.
- `test_weight_mapping.py`: the weight mappings against the tensor names of
  the pinned revision; the audio tower tensors stay unread.
- `test_prefill_attention.py`: `src/prefill_attention.py` against a float64
  reference, in the NKI simulator and through the torch fallback.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the 8B head layout
  at TP 8 on CPU: weight sharding, and logits against the HF reference
  (three-way) for a padded prefill, a two-chunk segmented prefill and batch-2
  decode.
- `test_tiny_e2e.py`: a tiny checkpoint with the nested config, served by
  vLLM at TP 2 on CPU, with logits against the HF reference (three-way) in
  the NKI simulator and through the torch fallbacks.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/funaudiochat/test/unit -v --timeout=3600
```

This folder has no module tests; the two tiny-model tests check the assembled
decoder on the CPU paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

One run of the code and the tests in this folder on one `trn2.48xlarge`, at
TP 8 and LNC 1: the CPU unit tests, the integration test, then the serve
command under Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1` and `NEURON_LOGICAL_NC_CONFIG=1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint revision `7bf72dc7c705493f817178a0859efff91e9cf73c`. The tests
read a local snapshot of it through `FUNAUDIOCHAT_CHECKPOINT_PATH`. The server
read the Hub id with `--revision`; the Hub's default branch was at that
revision at the time of the run, so the weights it downloaded were the pinned
ones. The integration test and the server ran with
`VLLM_NEURON_BACKEND=neuron_native NEURON_LOGICAL_NC_CONFIG=1 VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600`,
and pytest with `--timeout=14400`. Every worker logs `trn2, LNC 1`, 12.00 GiB
of HBM per logical NeuronCore and 1.91 GiB of model weights; vLLM logs a KV
cache of 192,928 tokens.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native`, host CPU of the instance, `FUNAUDIOCHAT_CHECKPOINT_PATH` set | 26 passed, 0 failed, 0 skipped (59.624 s) |
| `test_model_accuracy[1-2048]` | batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts × 16 greedy tokens, on-device greedy sampling | PASSED (159.698 s) |
| `test_model_accuracy[4-2048]` | the same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (201.887 s) |
| `vllm serve` smoke | the serve command under Usage, after `pip install --no-deps -e contrib/models/funaudiochat` | Passed, 3 of 3 prompts |
| `vllm serve` long-prompt smoke | the same server, one 1,447-token prompt, `max_tokens` 512 | Passed (token counts only) |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0056 at token 2 | 0.0103 at token 11 | 0.0103 at token 11 | 0.0103 at token 11 | 0.0000, none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0105 at token 5 | 0.0105 at token 5 | 0.0105 at token 5 | 0.0108 at token 7 | 0.0000, none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0063 at token 3 | 0.0087 at token 15 | 0.0087 at token 15 | 0.0087 at token 15 | 0.0000, none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0096 at token 2 | 0.0098 at token 3 | 0.0098 at token 3 | 0.0100 at token 7 | 0.0000, none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Both cases pass on the per-prompt two-way check: every generated
token of every prompt is within every `TOL_MAP` bound (16 per prompt in
`[1-2048]`, 64 per prompt in `[4-2048]`, whose 4 rows have the same maxima),
and the Neuron greedy tokens equal the FP32 greedy tokens at all 16 positions
in every batch row. Informational aggregate checks (not asserted): σ-ratio
0.8773 (`[1-2048]`) and 0.8973 (`[4-2048]`) ≤ 1.0; `agg_bc` FAIL in both, the
cross-prompt Bhattacharyya coefficient being below 0.99 at token 7 in
`[1-2048]` (0.9633) and at tokens 6 and 7 in `[4-2048]` (0.9859, 0.9838).

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; batch row 0 for `[4-2048]`):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0092 | 0.0082 | 0.89x | 0.0165 | 0.0162 | 0.98x |
| `[1-2048]` | 2/2 | 0.0118 | 0.0131 | 1.11x | 0.0211 | 0.0161 | 0.76x |
| `[4-2048]` | 1/2 | 0.0092 | 0.0073 | 0.79x | 0.0165 | 0.0150 | 0.91x |
| `[4-2048]` | 2/2 | 0.0118 | 0.0131 | 1.11x | 0.0211 | 0.0179 | 0.85x |

`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both cases. Token by
token, the largest L-inf ratio is 1.68x in `[1-2048]` (prompt 1, token 11)
and 1.49x in `[4-2048]` (prompt 2, token 0), so `pp_tok_linf_1.5x` is 1/2 in
`[1-2048]` and 2/2 in `[4-2048]`; `pp_tok_l2_1.5x` is 2/2 in both. The test
does not assert these.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt,
32 completion tokens each; one request with all 3 prompts at `max_tokens` 16
returned a prefix of each output. The smoke checks only that each output is
not empty. First 60 characters of each output as a Python string literal:

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. What is the capital of Italy?\n\nThe capital of Italy '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return []\n    elif n == 1:\n        r'` |

Long-prompt smoke: a 1,447-token prompt (a synthetic ledger of 46 trade
records and a question), `max_tokens` 512, `temperature` 0, `ignore_eos`. It
returned 512 completion tokens (1,959 of the 2,048 positions, the prompt
prefilled in one step), `finish_reason` `length`, in 5.2 s. It checks the
token counts only (at least 1,280 prompt tokens, all 512 completion tokens).
The completion starts
`' \n\n**Depot in Quito:**\n- **Day 126:** Weighed 955 units of t'`.

### Model configuration

The architecture class is `FunAudioChatForConditionalGeneration`
(`src/factory.py` validates the config and builds `src/model.py`), a dense
model run with tensor parallelism only. TP 8 at LNC 1 gives each rank 4 Q
heads and 1 KV head and uses 8 of the 128 logical NeuronCores of the
instance; the BF16 weights (about 16.4 GB) take 1.91 GiB of the 12 GiB of HBM
of each rank. The tested serving configuration is a 2,048-token model length
with `--max-num-batched-tokens 2048` (one prefill step per prompt), one
prefill bucket and one decode bucket (`--max-num-seqs` 4 for the server, 1 or
4 in the integration test), prefix caching off and `"logical_nc_config": 1`.

### Exceptions

- **One tested setup.** TP 8 at LNC 1 on one `trn2.48xlarge`, with vLLM Neuron
  0.32.0.1.3.0. Other TP degrees, LNC 2, Trn3 and other vLLM Neuron versions
  are untested.
- **Short logit test.** Logits are validated only for the two short prompts
  (6 and 11 tokens plus 16 generated tokens each). Accuracy at later
  positions and model lengths above 2048 tokens (the checkpoint's
  `max_position_embeddings` is 262144) are untested.
- **No audio.** Audio input and the speech output path
  (`audio_invert_tower`) are not implemented: vLLM Neuron 0.32.0.1.3.0 reads
  the encoder budget and encoder-cache layout of a multimodal model from
  `vllm_neuron.model.registry.get_models()`, which a contrib folder does not
  change.
- **Completions only.** The chat template of the checkpoint and
  `/v1/chat/completions` are untested.
- **Not tested:** quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, decode context-length buckets, LoRA,
  speculative decoding, non-greedy on-device sampling, a dataset accuracy
  evaluation, and other Fun-Audio-Chat checkpoints.
- **Offline example not run as written.** The integration test builds
  `LLM(...)` with the same TP, LNC, model length and prefill bucket, but from
  a local snapshot, with its own registration, one decode bucket per case and
  the logit-validation arguments.
