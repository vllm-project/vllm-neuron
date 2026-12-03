# Mistral-Small-3.1 (Text)

Serve the text path of `mistralai/Mistral-Small-3.1-24B-Instruct-2503`
(`Mistral3ForConditionalGeneration`) with vLLM on AWS Trainium through the
`vllm-neuron` plugin: the 40-layer Mistral text decoder and its separate
`lm_head`, in BF16. The Pixtral vision tower and the multimodal projector are
not implemented. The implementation is in `src/`, and `src/README.md`
describes the architecture, the kernel paths and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/mistral3
```

The install adds `src/` as the package `mistral3_neuron` and a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`Mistral3ForConditionalGeneration`, the architecture in the checkpoint's
`config.json`, in every vLLM process. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `Mistral3ForConditionalGeneration`, which also
takes images; this registration replaces it while the package is installed.
The differences from vLLM's class:

- Text input only. The factory does not implement vLLM's multimodal
  interface, so vLLM serves the checkpoint as a text model and rejects a
  request with an image (`ValueError: Multi-modal processor not available for
  text-only models`).
- The weight loading reads the text decoder and the `lm_head` from the
  HuggingFace-format shards listed in `model.safetensors.index.json`. It skips
  the vision tower and the projector tensors, and it does not read
  `consolidated.safetensors`, the Mistral-format copy of the weights.
- A prompt prefills in one step. The factory rejects segmented prefill, a
  `--max-num-batched-tokens` below `--max-model-len`, and prefix caching,
  because the prefill attention sees only the tokens of its own step.

The commands below are the tested configuration: TP 16 at LNC 1 on one
`trn2.48xlarge` (16 of its 128 logical NeuronCores), which gives each rank 2 Q
heads and 1 KV head.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=10800 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve mistralai/Mistral-Small-3.1-24B-Instruct-2503 \
    --host 127.0.0.1 --port 8000 \
    --revision 6422280d08bb8453a133c022ef110d6fdef41559 \
    --config-format hf --tokenizer-mode hf \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--config-format hf --tokenizer-mode hf` read the HuggingFace config and
  tokenizer. The repository also has the Mistral-format files (`params.json`,
  `tekken.json`, `consolidated.safetensors`); the model implements the
  HuggingFace format.
- `--max-num-batched-tokens` equal to `--max-model-len` and
  `--no-enable-prefix-caching` are required (see above). `--max-model-len` up
  to 131072 (`max_position_embeddings`) is accepted; above 2048 is untested.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer; for a Hub id, the weight
  loading downloads the index shards at the same revision.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="mistralai/Mistral-Small-3.1-24B-Instruct-2503",
    revision="6422280d08bb8453a133c022ef110d6fdef41559",
    config_format="hf",
    tokenizer_mode="hf",
    dtype="bfloat16",
    tensor_parallel_size=16,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    async_scheduling=False,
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 16, LNC 1)          | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only.

## Example Checkpoints

- <https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/tree/6422280d08bb8453a133c022ef110d6fdef41559>
  — the only checkpoint with recorded runs, at revision
  `6422280d08bb8453a133c022ef110d6fdef41559`, which the tests pin. The model
  card lists the license as Apache 2.0.

Other Mistral3 checkpoints are untested. The config rejects a text config
with a sliding window, a RoPE type other than the default, an activation
other than SiLU, a projection bias, a tied `lm_head` or a quantized
checkpoint.

## Testing

The tests load this folder's code by file location through
`test/_local_src.py`, so they need neither the `pip install` nor the
repository root on `sys.path`. They read the checkpoint from
`MISTRAL3_CHECKPOINT_DIR` (a local snapshot of the pinned revision) when it is
set, and from the HuggingFace Hub at the pinned revision otherwise. Collect
one contrib model per pytest invocation, or pass `--import-mode=importlib`.

The integration test builds a vLLM engine with `LLM(...)` at TP 16 and LNC 1
on one `trn2.48xlarge` and validates its logits against the `transformers`
`Mistral3ForConditionalGeneration` on the host CPU (FP32 and BF16): two short
prompts with 16 generated tokens each, at batch 1 and batch 4, with a
2048-token model length. The FP32 reference needs about 100 GB of host memory.
The test registers the architecture in its own process, so it fails early
unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/mistral3/test/integration/test_model.py \
    -v -s --timeout=18000
```

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device. Unless `MISTRAL3_CHECKPOINT_DIR` is set,
it downloads the index, config and tokenizer files of the pinned revision (no
weights).

- `test_registration.py`: the entry point, `register()`, an import-free
  `src/__init__.py`, vLLM's view of the factory (a text generation model in
  place of vLLM's own class), and the revision pinned by the tests and READMEs.
- `test_config.py`: the config of the pinned checkpoint, the rejected
  configurations, the head split at TP 16 and the factory's engine checks.
- `test_weights.py`: the weight mappings against the pinned index, and the
  selection of the index shards next to `consolidated.safetensors`.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the per-rank head
  geometry of TP 16 (2 Q heads and 1 KV head per rank) on 4 CPU ranks. The
  weight shards put back together give the checkpoint, and the logits of a
  padded prefill and two decode steps match the HF reference (three-way),
  with the padding writes kept out of the KV cache.
- `test_tiny_e2e_cpu.py`: the same tiny checkpoint served through vLLM on CPU
  at TP 2: two text requests whose raw logits match the HF reference, and a
  rejected request with an image.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/mistral3/test/unit -v --timeout=1800
```

This folder has no module tests; `test_tiny_model_cpu.py` checks the
assembled decoder on the CPU paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint revision `6422280d08bb8453a133c022ef110d6fdef41559`, for the tests
and the server.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` and `VLLM_NEURON_BACKEND=neuron_native` on the host CPU | 35 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 16, LNC 1, BF16, batch 1, model length 2,048, single-step prefill, 2 prompts of 7 and 12 tokens × 16 greedy tokens, on-device greedy sampling | PASSED, 2/2 prompts within every `TOL_MAP` bound |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, 2/2 prompts within every `TOL_MAP` bound |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/mistral3`; `/v1/completions`, `temperature` 0, `max_tokens` 32 | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, a 1,444-token prompt (a synthetic ledger of 46 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,444 prompt tokens, 512 completion tokens (1,956 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0100 at token 12 | 0.0100 at token 12 | 0.0100 at token 12 | 0.0100 at token 12 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0086 at token 9 | 0.0246 at token 12 | 0.0246 at token 12 | 0.0246 at token 12 | 0.0000 at tokens 9 and 13, accepted |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0100 at token 12 | 0.0100 at token 12 | 0.0100 at token 12 | 0.0100 at token 12 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0086 at token 9 | 0.0246 at token 12 | 0.0246 at token 12 | 0.0246 at token 12 | 0.0000 at tokens 9 and 13 in each of the 4 rows, accepted |

Neuron against the CPU BF16 reference (FP32 baseline), 16 generated tokens
per prompt (token 0 is the first), with the same maxima in every batch row of
`[4-2048]`. Both cases pass on the per-prompt two-way check, 2/2 prompts
within every bound; the aggregate σ-ratio, 0.9591 in both cases, is also
≤ 1.0, `agg_bc` fails, and `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2.

#### Serve smoke

| Prompt | Start of the completion (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. It is the most populous city in France and the admin'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' # n is the number of terms\n    fib_sequence = [0, 1]\n    wh'` |

The long-prompt smoke checks only the token counts and the finish reason; its
completion starts `' Below is a detailed report summarizing the ledger by depot,'`.

### Exceptions

- **Image input:** not implemented (no Pixtral vision tower or multimodal
  projector); vLLM rejects a request with an image.
- **Device:** TP 16, LNC 1, one `trn2.48xlarge` (TP 2 and 4 only in CPU tests on
  a tiny checkpoint). LNC 2, multi-node, Trn3 and other plugin versions untested.
- **Context:** accuracy on two short prompts (same prompt in every batch row) at
  model length 2,048 only. Lengths above 2,048 (up to 131,072) are untested.
- **Rejected by the factory:** chunked and segmented prefill, prefix caching,
  quantization other than BF16, an FP8 KV cache, speculative decoding and LoRA.
- **Untested:** non-greedy sampling, async scheduling, chat-template prompts,
  other checkpoints, and the offline `LLM(...)` example as written.
- **No dataset evaluation (accuracy-benchmark score) and no performance figures.**
