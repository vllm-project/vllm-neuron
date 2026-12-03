# HyperCLOVAX-SEED-Vision (text decoder, HyperCLOVAX-SEED-Vision-Instruct-3B)

Serve the text path of `naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B`
(the Llama text decoder and its tied `lm_head`, in BF16) with vLLM on AWS
Trainium through the `vllm-neuron` plugin. The SigLIP vision tower, the
C-Abstractor projector and the image newline embedding are not implemented:
the model takes text in and gives text out. The implementation is in `src/`,
and `src/README.md` describes the architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/hyperclovax_vision
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
runs in every vLLM process and registers two things:

- The factory of this folder for `HCXVisionForCausalLM`, the architecture in
  the checkpoint's `config.json`. vLLM has no class of its own for it.
- The config class of `src/hf_config.py` for the model type `hyperclovax_vlm`,
  with `transformers.AutoConfig`. The checkpoint names its config class
  through `auto_map` (remote code); `AutoConfig` prefers the registered class,
  so `--trust-remote-code` is not needed.

`vllm serve` and `LLM(...)` then find the architecture with no other setup.
The factory does not implement vLLM's multimodal interface, so vLLM serves the
checkpoint as a text model, and the weight loading skips the vision tensors.

The tested configuration is TP 4 at LNC 1 on one `trn2.48xlarge` (6 Q heads
and 2 KV heads per rank), a 2048-token model length, and one-step prefill.
The checkpoint stores FP32 tensors; the model serves them in BF16.

### Serve with the OpenAI-compatible server

The first start compiles the graphs before the engine reports ready. The
integration test raises these timeouts unless they are set, and the tested
serve run used the same values:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B \
    --host 127.0.0.1 --port 8000 \
    --revision a78900bdac94cabc4648fe42c9ed31c3f4d522bd \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--dtype bfloat16` serves the FP32 checkpoint in BF16. The config rejects
  another text dtype.
- `--max-num-batched-tokens` equal to `--max-model-len` prefills a prompt in
  one step. Without segmented prefill (`kv_segment_size_buckets`), the
  factory rejects a smaller token budget.
- `"logical_nc_config": 1` sets LNC 1 explicitly. It is the default of vLLM
  Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer only: the vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the default branch. To
  serve the pinned weights, download that revision and pass its local
  directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B",
    revision="a78900bdac94cabc4648fe42c9ed31c3f4d522bd",
    dtype="bfloat16",
    tensor_parallel_size=4,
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
| Trn2                   | Working (TP 4, LNC 1)           | Not tested       |

## Example Checkpoints

- <https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B/tree/a78900bdac94cabc4648fe42c9ed31c3f4d522bd>
  — the only checkpoint with recorded runs, at revision
  `a78900bdac94cabc4648fe42c9ed31c3f4d522bd`, which the tests pin. The model
  card lists the license as `other` (`license_name: hyperclovax-seed`) and
  links to the repository's `LICENSE` file. Read it before use.

Other HyperCLOVAX-SEED-Vision checkpoints are untested. The config and the
factory reject a text model type other than `llama`, an activation other than
SiLU, RoPE scaling, projection bias, an untied `lm_head`, a `logits_scaling`
other than 1.0, a dtype or quantization other than BF16, an FP8 KV cache, data
or decode context parallelism, and a TP degree that does not shard the heads,
the intermediate size and the vocabulary.

## Testing

The integration test builds a vLLM engine with `LLM(...)` at TP 4 and LNC 1
and validates its logits against a HuggingFace reference: `transformers`'
`LlamaForCausalLM` with the checkpoint's `language_model.*` tensors and the
`lm_head` tied to the token embedding, which is what the checkpoint's own
model runs on a text-only prompt. It runs two short prompts with 16 generated
tokens each at a 2048-token model length, batch 1 and batch 4, and asserts
`result.passed` of `multi_prompt_logit_validation`. It needs 4 NeuronCores of
one `trn2.48xlarge`:

```bash
VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hyperclovax_vision/test/integration/test_model.py \
    -v -s --timeout=10800
```

The test registers the config class and the architecture in its own process,
so it does not need the `pip install`. vLLM's engine core and workers inherit
that registration through the `fork` start method; the test fails early when
`VLLM_WORKER_MULTIPROC_METHOD` is set to anything else.

The tests read the pinned checkpoint from `HCX_VISION_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
at the pinned revision otherwise. They load `src/` by file location through
`test/_local_src.py`, so they need no particular working directory. Collect
one contrib model per pytest invocation, or pass `--import-mode=importlib`,
because every contrib model has a `test/integration/test_model.py`.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device:

- `test_registration.py`: the entry point, `register()`, the config parse
  without remote code (through `transformers` and through vLLM), vLLM's view
  of the factory as a text generation model, and the pinned revision.
- `test_config.py`: the config of the pinned checkpoint in each form, the
  rejected configurations, the TP degrees and the factory's vLLM config checks.
- `test_weight_mapping.py`: the weight mapping against the tensor names and
  shapes of the pinned checkpoint, and the attention loaders at TP 1, 2, 4
  and 8.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the 3B text decoder
  geometry on 4 CPU ranks. It checks that the weight shards reassemble the
  checkpoint and that the logits match the HF reference (three-way) for a
  padded prefill, a two-chunk segmented prefill and batch-2 decode.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hyperclovax_vision/test/unit -v --timeout=1800
```

This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1` and `NEURON_LOGICAL_NC_CONFIG=1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint revision `a78900bdac94cabc4648fe42c9ed31c3f4d522bd`. The tests read
a local snapshot of it through `HCX_VISION_CHECKPOINT_DIR`; the server loaded
the Hub id with `--revision` (see the `--revision` note under Usage). The
workers logged `Neuron HBM: 1.68 GiB used, 10.32 GiB free (trn2, LNC 1)`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `HCX_VISION_CHECKPOINT_DIR` set | 35 passed, 0 failed, 0 skipped (57.52 s) |
| `test_model_accuracy[1-2048]` | TP 4, LNC 1, BF16, batch 1, model length 2,048, token budget 2,048, 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (173.165 s): 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Aggregate σ-ratio 0.7766 ≤ 1.0; `agg_bc` FAIL |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (172.613 s): 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Aggregate σ-ratio 0.7766 ≤ 1.0; `agg_bc` FAIL |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/hyperclovax_vision` | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,453-token prompt (a synthetic ledger of 54 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,453 prompt tokens, 512 completion tokens (1,965 of the 2,048 positions), `finish_reason` `length`, 5.9 s |

The integration test took 346.72 s for both cases, including the HuggingFace
reference (65.19 s, computed once) and the compilation of each case (54.70 s
for batch 1, 50.72 s for batch 4). The server ran without
`--trust-remote-code`, logged `Resolved architecture: HCXVisionForCausalLM`,
and compiled in 54.71 s.

The long-prompt smoke checks the lengths and the finish reason only. Its
completion (`' \nDepot in Quito: On day 126, the depot weighed 955 units of'`)
continues the ledger instead of writing the requested report.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0113 at token 10 | 0.0113 at token 10 | 0.0130 at token 1 | 0.0130 at token 1 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0161 at token 0 | 0.0161 at token 0 | 0.0161 at token 0 | 0.0179 at token 0 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0113 at token 10 | 0.0113 at token 10 | 0.0130 at token 1 | 0.0130 at token 1 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0161 at token 0 | 0.0161 at token 0 | 0.0161 at token 0 | 0.0179 at token 0 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token 0 is the first generated token.
In `[4-2048]` all 4 batch rows have the same maxima. `agg_bc` (not asserted)
fails because the cross-prompt Bhattacharyya coefficient is below 0.99 at
generated tokens 0 to 14 (0.9619 to 0.9863) and 0.9929 at token 15.

Error against the FP32 reference (max over the 16 generated tokens, batch
row 0; the same in both cases):

| Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|
| 1/2 | 0.0111 | 0.0071 | 0.64x | 0.0142 | 0.0118 | 0.83x |
| 2/2 | 0.0174 | 0.0108 | 0.62x | 0.0250 | 0.0194 | 0.78x |

The other informational checks (`pp_max_*`, `pp_tok_*`, `pp_static_*`,
`agg_linf_*`, `agg_l2_*`) all pass in both cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. Paris is a city of culture, art, and history. It is '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' # 첫 n개 피보나치 수 반환\n    if n <= 0:\n        return []\n    elif '` |

The comment in the third output is Korean ("return the first n Fibonacci
numbers").

### Exceptions

- **Image input** is not implemented.
- **Untested on a device:** TP 1, 2 and 8 (only the CPU loader tests build
  them), more than one node, LNC 2, Trn3, and vLLM Neuron versions other than
  0.32.0.1.3.0.
- **Context.** The logit test covers prompts of 6 and 11 tokens with 16
  generated tokens; logit accuracy for longer sequences is untested. The
  long-prompt smoke reaches 1,965 of the 2,048 positions without a reference
  comparison. Model lengths above 2,048, up to the checkpoint's 131,072
  positions, are untested.
- **Prefill.** Every device run prefills each prompt in one step. Segmented
  prefill runs only in the CPU test; without it, the factory rejects
  `max_num_batched_tokens` below `max_model_len`.
- **Not exercised:** prefix caching, asynchronous scheduling, non-greedy
  sampling, batch sizes other than 1 and 4, more than 4 concurrent
  sequences, `/v1/chat/completions` with the chat template, LoRA,
  speculative decoding, and dataset evaluation.
- **Quantization.** BF16 only; the factory rejects an FP8 KV cache.
- **The offline `LLM(...)` example** was not run as written. The integration
  test builds `LLM(...)` with the same parallelism, length, prefill, dtype and
  LNC arguments, from a local snapshot, with its own registration and the
  logit-capture arguments.
