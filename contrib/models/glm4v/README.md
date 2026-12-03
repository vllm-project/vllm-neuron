# GLM-4.6V (text decoder, GLM-4.6V-Flash)

Serve the text path of GLM-4.6V (`zai-org/GLM-4.6V-Flash`, a
`Glm4vForConditionalGeneration` checkpoint) in BF16 with vLLM on AWS Trainium
through the `vllm-neuron` plugin. The text decoder is dense: 40 layers, GQA
attention (32 Q heads, 2 KV heads, head_dim 128) with a bias on Q, K and V,
four RMSNorms in each layer (sandwich norms), a SiLU gated MLP, an untied LM
head and a partial M-RoPE (the first 64 of 128 head dims), which is equal to
1D RoPE for text input. The vision tower is not implemented: the model takes
text in and gives text out. `src/README.md` describes the architecture and the
kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/glm4v
```

The install adds `src/` as the `glm4v_neuron` package and a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`Glm4vForConditionalGeneration`, the architecture in the checkpoint's
`config.json`, in every vLLM process. `vllm serve` and `LLM(...)` then find
the architecture with no other setup.

vLLM has its own `Glm4vForConditionalGeneration` (in
`vllm/model_executor/models/glm4_1v.py`, which takes image and video input).
While the package is installed, this registration replaces it for every
checkpoint with that architecture. The differences from vLLM's class:

- Text input only. The factory does not implement vLLM's multimodal
  interface, so vLLM creates no multimodal processor and serves the checkpoint
  as a text model. The vision tower tensors (`model.visual.*`) are not loaded.
- 1D text positions. For text input the three M-RoPE sections get the same
  position, so the result is the same as M-RoPE.

The commands below use the tested configuration: TP 8 at LNC 1 on one
`trn2.48xlarge` (4 Q heads and 1 KV head per rank), a 2,048-token model length,
and each prompt prefilled in one step (`--max-num-batched-tokens` equals
`--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve zai-org/GLM-4.6V-Flash \
    --host 127.0.0.1 --port 8000 \
    --revision 411bb4d77144a3f03accbf4b780f5acb8b7cde4e \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `"logical_nc_config": 1` is the tested LNC degree. It is the vLLM Neuron
  0.32 default; the command sets it so that the environment does not change it.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. Unless segmented prefill (`kv_segment_size_buckets`,
  untested) is on, the factory rejects a smaller value, because a later chunk
  would not see the earlier ones.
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
        "model": "zai-org/GLM-4.6V-Flash",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="zai-org/GLM-4.6V-Flash",
    revision="411bb4d77144a3f03accbf4b780f5acb8b7cde4e",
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)                 | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/zai-org/GLM-4.6V-Flash/tree/411bb4d77144a3f03accbf4b780f5acb8b7cde4e>
  — the checkpoint that the tests use, pinned at revision
  `411bb4d77144a3f03accbf4b780f5acb8b7cde4e`. The model card gives the license
  as MIT. The checkpoint is a vision-language model; this folder serves only
  its text path.

Other `Glm4vForConditionalGeneration` checkpoints are untested. The factory
rejects a dtype other than bfloat16, an activation other than SiLU, a RoPE
type other than `default`, a rotary dimension that is odd or larger than
`head_dim`, M-RoPE sections that do not cover the rotary frequencies, a
quantized checkpoint (`quantization_config`), a quantization other than BF16,
a TP degree that does not divide the heads, the MLP or the vocabulary, and a
chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model has test files with
the same names, so collect one model per pytest invocation, or pass
`--import-mode=importlib`. The tests read the pinned checkpoint from
`GLM4V_CHECKPOINT_PATH` (a local snapshot of the pinned revision) when it is
set, and from the HuggingFace Hub otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 1 and validates its logits against the HuggingFace reference
(`Glm4vForConditionalGeneration` with text-only input): two short prompts, 16
generated tokens each, at a 2048-token model length, batch 1 and batch 4. It
needs 8 logical NeuronCores at LNC 1 of one `trn2.48xlarge`. The test
registers the architecture in its own process, which reaches vLLM's child
processes only through `fork`, so it fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/glm4v/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not a
  pooling or multimodal model).
- `test_config.py`: the text config from each config form, the rejected
  configurations, the prefill chunking check, the TP degrees that the model
  accepts and rejects, and the pinned revision in the tests and the READMEs.
- `test_components.py`: the Q/K RoPE permutation against the HF M-RoPE for
  text positions, the RoPE frequencies, the RMSNorm, the fused QKV and gate/up
  loaders at TP 8, the weight mapping against the checkpoint index, the
  prefill KV write of a padding slot, and the segmented-prefill block table.
- `test_tiny_e2e.py`: a tiny random `Glm4vForConditionalGeneration`
  checkpoint served through vLLM in CPU mode at TP 4 (4 Q heads and 1 KV head
  per rank, as the real model at TP 8): prefill and decode logits of two
  batched prompts against HF in FP32 and BF16, and a check that the
  incremental HF decode of the golden reference matches one full HF forward.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/glm4v/test/unit -v --timeout=1800
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_e2e.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: the pinned revision `411bb4d77144a3f03accbf4b780f5acb8b7cde4e`;
the default branch of the Hub repository is at that revision, so the server,
which reads the weights by Hub id, ran the same weights.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` and `VLLM_NEURON_BACKEND=neuron_native`, with `GLM4V_CHECKPOINT_PATH` set | 49 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, each prompt prefilled in one step, 2 prompts of 6 and 11 tokens × 16 greedy tokens | PASSED, per-prompt two-way check 2/2 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, per-prompt two-way check 2/2 |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server: a 1,455-token prompt (a synthetic ledger of 52 trade records), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,455 prompt tokens, prefilled in one step, and 512 completion tokens (1,967 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0087 at token 6 | 0.0087 at token 6 | 0.0112 at token 6 | 0.0138 at token 0 | at token 6, gap 0.0625 |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0086 at token 7 | 0.0168 at token 11 | 0.0168 at token 11 | 0.0249 at token 11 | at token 11, gap 0.0625 |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0087 at token 6 | 0.0087 at token 6 | 0.0112 at token 6 | 0.0138 at token 0 | at token 6 in all 4 rows, gap 0.0625 |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0086 at token 7 | 0.0168 at token 11 | 0.0168 at token 11 | 0.0249 at token 11 | at token 11 in all 4 rows, gap 0.0625 |

The table compares Neuron with the CPU BF16 reference over the 16 generated
tokens of each prompt (token 0 is the first): both cases pass on the per-prompt
two-way check (2/2 prompts), while the aggregate σ-ratio is 1.0025 (above 1.0)
and `agg_bc` is FAIL in both, with `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x`
2/2 in each case. Both argmax divergences have a gap of 0.0625,
within one BF16 ULP at the larger of the two logits: at token 6 of prompt 1
Neuron keeps the FP32 token `' almost'` where the CPU BF16 argmax differs, and
at token 11 of prompt 2 the Neuron token differs from the FP32 token
`' Europe'` and from the CPU BF16 argmax.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. The capital of the United Kingdom is London. The cap'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' # n is the number of terms\n    if n <= 0:\n        return []'` |

The long-prompt smoke checks lengths and the finish reason only; its
completion starts `' \nOkay, I need to write a detailed report summarizing the le'`.

### Model configuration

The architecture class is `Glm4vForConditionalGeneration` (the `architectures`
field of the checkpoint); this folder implements its text decoder and untied LM
head in BF16. The tested configuration is TP 8 at LNC 1 on one `trn2.48xlarge`
(4 Q heads and 1 KV head per rank), `--max-model-len 2048` with each prompt
prefilled in one step (`--max-num-batched-tokens 2048`), and prefix caching and
asynchronous scheduling off. The `vllm.general_plugins` entry point registers
the model; it is not in `vllm_neuron/model/registry.py`.

### Exceptions

Not tested or not supported:

- TP other than 8 on Neuron (CPU mode covers TP 4), LNC 2, more than one node,
  Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- Logit checks past 16 tokens of two short prompts, batch sizes other than 1 and
  4, and context past the 1,967 positions of the long-prompt smoke (checkpoint: 131072).
- Image and video input (not implemented), and `/v1/chat/completions` with the
  checkpoint's chat template (only `/v1/completions` ran).
- Quantization, the FP8 KV cache, prefix caching, segmented (chunked) prefill,
  decode context-length buckets, LoRA and speculative decoding.
- Non-greedy on-device sampling, asynchronous scheduling, and dataset evaluation
  (for example GSM8K or MMLU).
- Other `Glm4vForConditionalGeneration` checkpoints, and the offline `LLM(...)`
  example as written (the test builds it with its own registration).
