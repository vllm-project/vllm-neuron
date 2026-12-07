# MOSS-Audio (text decoder, MOSS-Audio-4B-Instruct)

Serve the text path of `OpenMOSS-Team/MOSS-Audio-4B-Instruct` with vLLM on AWS
Trainium through the `vllm-neuron` plugin: the dense Qwen3 text decoder
(Qwen3-4B geometry: 36 layers, hidden size 2560, 32 Q heads, 8 KV heads,
head_dim 128, QK norm) and its separate `lm_head`, in BF16. The audio encoder,
the audio adapter and the DeepStack mergers of the checkpoint are not
implemented: the model takes text in and gives text out. The implementation
is in `src/`, and `src/README.md` describes the architecture and the kernel
paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/moss_audio
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `MossAudioModel`, the architecture in the checkpoint's
`config.json`, in every vLLM process. `vllm serve` and `LLM(...)` then find
the architecture with no other setup.

vLLM has its own class for `MossAudioModel`, a multimodal model that takes
audio and text input. While this package is installed, the registration
replaces it: vLLM serves the checkpoint as a text model and does not accept
audio input. The weight loading reads the `language_model.*` decoder tensors
and `lm_head.weight`, and skips the `audio_encoder.*`, `audio_adapter.*` and
`deepstack_audio_merger_list.*` tensors.

The checkpoint's `config.json` names its own config class
(`configuration_moss_audio.py`, through `auto_map`), and transformers has no
built-in class for `model_type` `moss_audio`, so vLLM needs
`--trust-remote-code` (`trust_remote_code=True`) to read the config. The
checkpoint has no remote model code: the model is the one in `src/`.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. The first start compiles the model graphs, which can take
longer than the default timeouts of vLLM and of the Neuron compiler. The
integration test raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve OpenMOSS-Team/MOSS-Audio-4B-Instruct \
    --host 127.0.0.1 --port 8000 \
    --revision 3d06de33e750be89cf13630274d90fcee81d128f \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--trust-remote-code` lets vLLM load the checkpoint's config class (see
  above).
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
        "model": "OpenMOSS-Team/MOSS-Audio-4B-Instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="OpenMOSS-Team/MOSS-Audio-4B-Instruct",
    revision="3d06de33e750be89cf13630274d90fcee81d128f",
    trust_remote_code=True,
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

"Not tested" means untested, not known to fail. The code in this folder
targets vLLM Neuron 0.32.0.1.3.0 only.

## Example Checkpoints

- <https://huggingface.co/OpenMOSS-Team/MOSS-Audio-4B-Instruct/tree/3d06de33e750be89cf13630274d90fcee81d128f>
  — the target checkpoint, at revision
  `3d06de33e750be89cf13630274d90fcee81d128f`, which the tests pin. Its
  `config.json` nests the Qwen3 decoder config under `language_config` and the
  audio encoder config under `audio_config`, and keeps `tie_word_embeddings`
  (false) and `dtype` (`bfloat16`) at the top level. The model card gives the
  Apache License 2.0.

Other MOSS-Audio checkpoints are untested. The config and the factory reject
what this implementation does not cover, for example a text model type other
than `qwen3`, a sliding window, an attention bias, RoPE scaling, a
quantization other than BF16, an FP8 KV cache or a TP degree that does not fit
the heads; `src/README.md` lists every check under Limits.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 and validates its logits against a HuggingFace reference of the text
decoder: the HF `Qwen3ForCausalLM` built from the checkpoint's
`language_config`, with the `language_model.*` tensors and `lm_head.weight`.
It runs two short prompts (6 and 11 tokens) with 16 generated tokens each, at
batch 1 and batch 4 and a 2048-token model length, and asserts
`result.passed` of `multi_prompt_logit_validation`. It needs 8 NeuronCores of
one `trn2.48xlarge`:

```bash
pytest contrib/models/moss_audio/test/integration/test_model.py \
    -v -s --timeout=10800
```

The integration test does not need the `pip install`: it registers the
factory itself, and vLLM's engine core and workers inherit the registration
through the default `fork` start method, so the test fails early if
`VLLM_WORKER_MULTIPROC_METHOD` is anything else.

The tests read the pinned checkpoint from `MOSS_AUDIO_CHECKPOINT_PATH` (a
local snapshot) when it is set, and from the HuggingFace Hub otherwise. They
load this folder's code by file location through `test/_local_src.py`, so
nothing needs to be on `sys.path`. Collect one contrib model per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device and reads only the configs (with the
remote-code config file), the index and the tokenizer of the checkpoint, not
its weights:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory as a text generation model.
- `test_config.py`: the text config from each config form, the rejected
  configurations, the TP head layout, and the pinned revision and prompt token
  counts in the tests and this README.
- `test_weight_mapping.py`: the weight mappings against the tensor names of
  the pinned revision; the audio tensors stay unread.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the 4B head layout
  at TP 8 on CPU: weight sharding, and logits against the HF reference
  (three-way) for a padded prefill, a two-chunk segmented prefill and batch-2
  decode.
- `test_tiny_e2e.py`: a tiny checkpoint with the nested config and the
  remote-code config class, served by vLLM at TP 2 on CPU, with logits
  against the HF reference (three-way) in the NKI simulator and through the
  torch fallbacks.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/moss_audio/test/unit -v --timeout=3600
```

This folder has no module tests; the two tiny-model tests check the assembled
decoder on the CPU paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-04)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `OpenMOSS-Team/MOSS-Audio-4B-Instruct` at the pinned revision
`3d06de33e750be89cf13630274d90fcee81d128f`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native` | 24 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, one-step prefill, 2 prompts (6 and 11 tokens) × 16 greedy tokens | PASSED, 2/2 prompts |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, 2/2 prompts |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32 | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, a 1,447-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0065 at token 1 | 0.0066 at token 11 | 0.0073 at token 12 | 0.0089 at token 10 | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0072 at token 3 | 0.0098 at token 9 | 0.0131 at token 9 | 0.0128 at token 9 | at token 0, gap 0.2500 (within 1 ULP) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0065 at token 1 | 0.0066 at token 11 | 0.0073 at token 12 | 0.0089 at token 10 | none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0072 at token 3 | 0.0098 at token 9 | 0.0131 at token 9 | 0.0128 at token 9 | at token 0 in all 4 rows, gap 0.2500 (within 1 ULP) |

Both cases passed on the per-prompt two-way check against the CPU BF16
reference (2/2 prompts within every bound over the 16 generated tokens, token
0 being the first; all 4 rows of `[4-2048]` give the same values). The
aggregate criterion did not pass: `agg_sigma_ratio` is 1.2085 (`[1-2048]`)
and 1.2084 (`[4-2048]`) against 1.0, `agg_bc` failed in both, and
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 1/2 in both. At generated token 0
of prompt 2, Neuron's argmax differs from the reference's; the two competing
Neuron logits are 0.2500 apart, within 1 BF16 ULP at their magnitude, and the
validation continues along the reference tokens.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. Paris is the most visited city in the world. It is a'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n<0: \n        print("Incorrect input") \n    # First'` |

The long-prompt smoke checks only the token counts and the finish reason; its
completion starts `' The ledger above contains trade records from a network of d'`.

### Model configuration

The architecture class is `MossAudioModel` (`src/factory.py` validates the
config and builds `src/model.py`), a dense model with tensor parallelism only:
TP 8 at LNC 1 gives each rank 4 Q heads and 1 KV head, on 8 of the 128 logical
NeuronCores of the instance. The BF16 text decoder and `lm_head` are 4.41
billion parameters (8.8 GB). The tested serving configuration is a 2,048-token
model length with `--max-num-batched-tokens 2048`, one prefill bucket, one
decode bucket and prefix caching off.

### Exceptions

- **Other setups untested:** TP degrees other than 8, LNC 2, Trn3, plugin
  versions other than 0.32.0.1.3.0, and logit-test batch sizes other than 1
  and 4.
- **Context length.** Logit accuracy is validated up to 27 positions (11 + 16);
  the long-prompt smoke reaches 1,959 with no reference check, and model
  lengths above 2,048 (the config allows 40,960) are untested.
- **Not supported:** quantization other than BF16 and the FP8 KV cache (the
  factory rejects both). **Untested:** prefix caching, segmented (chunked)
  prefill on a device, decode context-length buckets, LoRA, speculative
  decoding and non-greedy on-device sampling.
- **No dataset evaluation and no performance figures.** The serve outputs are
  not checked against a reference.
- **No audio input.** The audio encoder, adapter and DeepStack mergers are not
  implemented: vLLM Neuron 0.32.0.1.3.0 sizes an encoder cache row without a
  `vision_config` as the text hidden size, while a MOSS-Audio row holds 4 ×
  2560 values (`src/README.md`, Limits).
- **Completions only.** The chat template, `/v1/chat/completions`, other
  MOSS-Audio checkpoints and the offline example as written (the integration
  test builds `LLM(...)` from a local snapshot) are untested.
