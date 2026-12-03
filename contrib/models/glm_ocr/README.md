# GLM-OCR (Text)

Serve the text path of GLM-OCR (`zai-org/GLM-OCR`) with vLLM on AWS Trainium
through the `vllm-neuron` plugin: the text decoder and the LM head, in BF16.
The decoder is a dense GLM decoder with 16 layers, GQA attention (16 Q heads,
8 KV heads, head_dim 128), a SiLU gated MLP, four RMSNorms per layer and
M-RoPE, which is equal to 1-D RoPE for text input. The vision encoder is not
implemented: the model takes text in and gives text out. `src/README.md`
describes the architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/glm_ocr
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `GlmOcrForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process. `vllm serve` and
`LLM(...)` then find the architecture with no other setup.

vLLM has its own class for `GlmOcrForConditionalGeneration`, which takes
image and video input. This registration replaces it while the package is
installed. The differences from vLLM's class:

- Text input only. The factory does not implement vLLM's multimodal
  interface, so vLLM serves the checkpoint as a text model, and the vision
  encoder weights are not loaded.
- 1-D text positions. For text input the three M-RoPE sections get the same
  position, so the result is the same as M-RoPE.
- The multi-token prediction layer is not loaded, and speculative decoding is
  not implemented.

The tested configuration is TP 8 at LNC 1 on one `trn2.48xlarge` (2 Q heads
and 1 KV head per rank), a 2048-token model length, and one-step prefill
(`--max-num-batched-tokens` equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

`--host 127.0.0.1` keeps the server local to the host; it listens on port
8000.

```bash
vllm serve zai-org/GLM-OCR \
    --host 127.0.0.1 --port 8000 \
    --revision 2e85a62840ccac27daa451df36c736c4636b8628 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. Unless segmented prefill is on (untested on a device),
  the factory rejects a smaller value, because a later chunk would not see
  the earlier ones.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--no-async-scheduling` matches the integration test, which needs it for
  the logprobs.
- `--revision` pins the config and the tokenizer only: the vLLM Neuron weight
  loader reads the safetensors file of a Hub id from the default branch. To
  serve the weights of the pinned revision, download that revision and pass
  its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "zai-org/GLM-OCR",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="zai-org/GLM-OCR",
    revision="2e85a62840ccac27daa451df36c736c4636b8628",
    dtype="bfloat16",
    tensor_parallel_size=8,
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
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

## Example Checkpoints

- <https://huggingface.co/zai-org/GLM-OCR/tree/2e85a62840ccac27daa451df36c736c4636b8628>
  — the checkpoint that the tests pin, at revision
  `2e85a62840ccac27daa451df36c736c4636b8628`. The model card gives the MIT
  license.

Other GLM-OCR checkpoints are untested. The config and the factory reject a
configuration that the model does not implement; `src/README.md` (Limits)
lists the checks.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and
LNC 1 and validates its logits against the HuggingFace reference of
`GlmOcrForConditionalGeneration` with text input: two short prompts, 16
generated tokens each, a 2048-token model length, batch 1 and batch 4. It
needs 8 logical NeuronCores at LNC 1 on one `trn2.48xlarge`:

```bash
pytest contrib/models/glm_ocr/test/integration/test_model.py \
    -v -s --timeout=7200
```

The test reads the checkpoint from `GLM_OCR_CHECKPOINT_DIR` (a local snapshot
of the pinned revision) when it is set, and otherwise downloads the pinned
revision from the HuggingFace Hub. It registers the architecture in its own
process, so it fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or
`fork`.

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device and no download. It
checks the entry point and vLLM's view of the factory (a text generation
model, not a pooling or multimodal model); the config of the pinned
checkpoint, the rejected configurations, the TP degrees and the pinned
revision; the weight mappings, the RoPE column permutation and the QKV and
`gate_up_proj` loaders against HF; and, in `test_tiny_model_cpu.py`, a tiny
random checkpoint with the head geometry of GLM-OCR on 8 CPU ranks (TP 8):
the rank shards put back together give the checkpoint, and the logits match
the HF model (FP32 and BF16, three-way) for a padded prefill, a two-chunk
segmented prefill and batch-2 decode steps.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/glm_ocr/test/unit -v --timeout=1800
```

This folder has no module tests; `test_tiny_model_cpu.py` checks the
assembled decoder on the CPU paths of the kernels.

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, so collect one model per pytest invocation, or pass
`--import-mode=importlib`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `zai-org/GLM-OCR` at the pinned revision (a local snapshot in the
integration test; the server's weight loader read the default branch, which is
at the same revision).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` | 21 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, one-step prefill, 2 prompts × 16 greedy tokens | PASSED, 2/2 prompts within every `TOL_MAP` bound |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, 2/2 prompts within every `TOL_MAP` bound |
| `vllm serve` smoke | The serve command under Usage, `/v1/completions`, `temperature` 0, `max_tokens` 32 | Passed, 3 of 3 prompts, 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,456-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: one prefill step, 512 completion tokens (1,968 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0232 at token 3 | 0.0232 at token 3 | 0.0232 at token 3 | 0.0248 at token 3 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0076 at token 8 | 0.0111 at token 0 | 0.0141 at token 0 | 0.0137 at token 0 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0232 at token 3 | 0.0232 at token 3 | 0.0232 at token 3 | 0.0248 at token 3 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0076 at token 8 | 0.0133 at token 15 | 0.0141 at token 0 | 0.0137 at token 0 | 0.0000 (none) |

Against the CPU BF16 reference (token N is the N-th generated token, 0 the
first; the maxima are the same in all 4 rows of `[4-2048]`), both cases pass
on the per-prompt two-way check (2/2 prompts), and also on the aggregate
σ-ratio alone (0.9172 and 0.9116, ≤ 1.0), while `agg_bc` is FAIL in both (the
cross-prompt Bhattacharyya coefficient is 0.9721 at generated token 5).
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both cases.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `'____. A. Paris B. C. Paris C. Paris B. C. Paris B. C. Paris '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'    # fibonacci(n)를 반환하는 함수\n    if n == 0:\n        return 0\n'` |

The long-prompt smoke (a synthetic ledger of 42 trade records) checks the
lengths and the finish reason only; its completion starts
`' The ledger above summarizes the operations of a network of '`.

### Model configuration

The architecture class is `GlmOcrForConditionalGeneration` (`src/factory.py`
checks the config, then builds the BF16 text decoder and LM head of
`src/model.py`). At TP 8 each rank holds 2 Q heads and 1 KV head. The
model-specific serving arguments are listed under Usage.

### Exceptions

- **Parallelism and versions:** TP 1, 2, 4 and 16 (the model accepts them),
  LNC 2, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- **Context.** Logits are validated on the two short prompts and serving ran
  up to 1,968 positions; model lengths above 2048 (the config has 131072) are
  untested.
- **No image or video input.** The vision encoder is not implemented, so this
  folder does not serve OCR, the purpose of the checkpoint.
- **Features:** quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, asynchronous scheduling, LoRA, speculative
  decoding.
- **Not run:** non-greedy sampling, a dataset accuracy evaluation,
  `/v1/chat/completions` with the chat template, and the `curl` and offline
  `LLM(...)` examples as written (the serve smoke sent the same request body).
