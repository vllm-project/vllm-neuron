# Qwen2.5-Omni (thinker text decoder, Qwen2.5-Omni-7B)

Serve the text path of Qwen2.5-Omni (`Qwen/Qwen2.5-Omni-7B`) with vLLM on AWS
Trainium through the `vllm-neuron` plugin: the thinker text decoder, a dense
Qwen2 decoder with a QKV bias and M-RoPE, and the thinker `lm_head`, in BF16.
The vision encoder, the audio encoder, the talker and the token2wav stages are
not implemented: the model takes text in and gives text out. `src/README.md`
describes the architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/qwen2_5_omni
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Qwen2_5OmniModel`, the architecture in the checkpoint's
`config.json`, in every vLLM process. `vllm serve` and `LLM(...)` then find
the architecture with no other setup.

vLLM has its own class for `Qwen2_5OmniModel` (its multimodal Qwen2.5-Omni
thinker), and this registration replaces it while the package is installed.
The factory does not implement vLLM's multimodal interface, so vLLM serves the
checkpoint as a text model, with 1D text positions (for text input the three
M-RoPE sections get the same position). `Qwen2_5OmniForConditionalGeneration`,
the other architecture string that vLLM maps to its thinker, keeps vLLM's
class.

The commands below use the tested configuration: TP 4 at LNC 1 on one
`trn2.48xlarge` (7 Q heads and 1 KV head per rank), a 2048-token model length
and one-step prefill.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve Qwen/Qwen2.5-Omni-7B \
    --host 127.0.0.1 --port 8000 \
    --revision ae9e1690543ffd5c0221dc27f79834d0294cba00 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. Unless segmented prefill is on
  (`kv_segment_size_buckets`), the factory rejects a smaller value, because a
  later chunk would not see the earlier ones.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer. The weight loader reads the
  safetensors files of a Hub id from the Hub's default branch, so to serve the
  weights of the pinned revision, download that revision and pass its local
  directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen2.5-Omni-7B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen2.5-Omni-7B",
    revision="ae9e1690543ffd5c0221dc27f79834d0294cba00",
    tensor_parallel_size=4,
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
| Trn2                   | Working (TP 4, LNC 1)                 | Not tested       |

## Example Checkpoints

- <https://huggingface.co/Qwen/Qwen2.5-Omni-7B/tree/ae9e1690543ffd5c0221dc27f79834d0294cba00>
  — the only checkpoint with recorded runs, at the revision that the tests
  pin. Its `LICENSE` file is the Apache License 2.0 (the model card's license
  field says `other` and names `apache-2.0`).

Other Qwen2.5-Omni checkpoints are untested. The config and the factory reject
tied embeddings (the model loads the separate `thinker.lm_head.weight`), a
sliding window, an activation other than SiLU, a RoPE type other than
`default`, a quantization other than BF16, an `encoder_neuron_config`, and a
TP degree that does not divide the heads, the intermediate size or the
vocabulary.

## Testing

The integration test builds a vLLM engine with `LLM(...)` at TP 4 and LNC 1
and validates its logits against the HF reference of the thinker text model:
two short prompts (6 and 11 tokens), 16 generated tokens each, batch 1 and
batch 4, at a 2048-token model length. It needs 4 NeuronCores of one
`trn2.48xlarge`:

```bash
pytest contrib/models/qwen2_5_omni/test/integration/test_model.py \
    -v -s --timeout=7200
```

The test registers the architecture in its own process, so it does not need
the `pip install`. vLLM's engine-core and worker processes inherit that
registration through the `fork` start method, and the test fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.

The tests read the pinned checkpoint from `QWEN2_5_OMNI_CHECKPOINT_DIR` (a
local snapshot) when it is set, and from the HuggingFace Hub otherwise. They
load this folder's code by file location, through `test/_local_src.py`, so
they need neither the repository root on `sys.path` nor a particular working
directory. Every contrib model has a `test/integration/test_model.py`, so
collect one model per pytest invocation, or pass `--import-mode=importlib`.

### Unit tests

`test/unit/` checks the entry point and vLLM's view of the factory (a text
generation model, not a pooling or multimodal model), the config of the pinned
checkpoint in each config form, the rejected configurations, the TP head
layout, the MLP chunks, the weight mappings against the checkpoint index, and
the pinned revision in the tests and this README. `test_tiny_model_cpu.py`
builds a tiny random checkpoint with the head geometry of the 7B model on 4
CPU ranks (TP 4), checks that the shards of `load_weights` put back together
give the checkpoint, and compares the logits with the HF thinker text model
(FP32 and BF16, three-way) for a padded prefill, a two-chunk segmented prefill
and batch-2 decode steps. It needs no Neuron hardware:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen2_5_omni/test/unit -v --timeout=1800
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: the pinned revision `ae9e1690543ffd5c0221dc27f79834d0294cba00`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | The command under Testing, on the host CPU | 15 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 4, LNC 1, BF16, batch 1, model length 2,048, one-step prefill, 2 prompts × 16 greedy tokens, on-device greedy sampling | PASSED, per-prompt two-way check 2/2 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, per-prompt two-way check 2/2 |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/qwen2_5_omni`; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, one 1,447-token prompt (a synthetic ledger of 46 trade records), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0216 at token 2 (`' the'`) | 0.0370 at token 15 (`' violet'`) | 0.0565 at token 2 (`' the'`) | 0.0794 at token 8 (`' of'`) | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0178 at token 14 (`' century'`) | 0.0178 at token 14 (`' century'`) | 0.0178 at token 14 (`' century'`) | 0.0376 at token 4 (`' invented'`) | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0216 at token 2 (`' the'`) | 0.0370 at token 15 (`' violet'`) | 0.0565 at token 2 (`' the'`) | 0.0794 at token 8 (`' of'`) | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0178 at token 14 (`' century'`) | 0.0178 at token 14 (`' century'`) | 0.0178 at token 14 (`' century'`) | 0.0376 at token 4 (`' invented'`) | 0.0000 (none) |

Neuron against the CPU BF16 reference over the 16 generated tokens of each
prompt (token 0 is the first, shown with the FP32 greedy token at that step).
Both cases pass on the per-prompt two-way check (2/2 prompts); in both, the
aggregate σ-ratio is 1.7372 (> 1.0), `agg_bc` is FAIL, `pp_max_linf_1.5x` is
0/2 and `pp_max_l2_1.5x` is 1/2.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. Is this statement true or false?\nA. True\nB. The capi'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 1: \n        return n \n    else: \n        retur'` |

The long-prompt smoke checks only the lengths and the finish reason; its
completion starts `' The ledger above contains a detailed record of trade activi'`.

### Model configuration

The architecture class is `Qwen2_5OmniModel`, the `architectures` field of the
checkpoint (`src/factory.py` validates the config and builds `src/model.py`).
It is a dense model, so there is no expert parallelism. Every run used TP 4 at
LNC 1, a 2048-token model length and batched-token limit (one-step prefill),
`--max-num-seqs` 4 (1 or 4 in the integration test), single-entry buckets and
prefix caching off.

### Exceptions

Not tested or not supported:

- **Text only.** Image, video and audio input and speech output are not
  implemented.
- TP 1 and TP 2 (the model accepts them), LNC 2, Trn3, and vLLM Neuron versions
  other than 0.32.0.1.3.0.
- Logit checks of longer prompts or beyond 16 tokens; a sequence that fills all
  2,048 positions; model lengths above 2048 (the checkpoint has 32768).
- Quantization, the FP8 KV cache, prefix caching, LoRA, speculative decoding,
  decode context-length buckets, and segmented (chunked) prefill on a device.
- Non-greedy on-device sampling, asynchronous scheduling (the serve smokes check
  it only as text), and dataset accuracy evaluation.
- Other Qwen2.5-Omni checkpoints, `/v1/chat/completions` with the chat
  template, and the offline `LLM(...)` example as written.
