# Intern-S1 (text decoder, Intern-S1-mini)

Serve the text path of Intern-S1 (`internlm/Intern-S1-mini`) with vLLM on AWS
Trainium through the `vllm-neuron` plugin: the text decoder and the `lm_head`,
in BF16. The decoder is a dense Qwen3 decoder (36 layers, GQA with 32 Q heads
and 8 KV heads, per-head RMSNorm on Q and K before RoPE). The InternViT vision
tower and the multimodal projector are not implemented, so the model takes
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
pip install -e contrib/models/interns1
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `InternS1ForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process. `vllm serve` and `LLM(...)`
then find the architecture with no other setup.

vLLM has its own multimodal Intern-S1 class for
`InternS1ForConditionalGeneration`, and this registration replaces it while the
package is installed. The factory does not implement vLLM's multimodal
interface, so vLLM serves the checkpoint as a text model, and the weight
loading skips the vision tower and the projector.
`InternVLForConditionalGeneration`, the other architecture string of vLLM's
class, is not registered and keeps vLLM's class.

The config and the tokenizer of the checkpoint are remote code, so the
commands below pass `--trust-remote-code`; the checkpoint's modeling code is
not used.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs. The tested serve run raised the
start, compile and execution timeouts of vLLM and the Neuron compiler to the
values that the integration test sets:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve internlm/Intern-S1-mini \
    --host 127.0.0.1 --port 8000 \
    --revision 0f25c8f60f4190a18dd6620c94bdccedbebc208d \
    --trust-remote-code \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

`--host 127.0.0.1` keeps the server on the loopback interface. The
model-specific arguments:

- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. Without segmented prefill (`kv_segment_size_buckets`)
  the factory rejects a smaller value, because a later chunk would not see the
  earlier ones.
- `"logical_nc_config": 1` sets LNC 1 explicitly. It is the vLLM Neuron 0.32
  default, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the default branch, so
  to serve the weights of the pinned revision, download that revision and pass
  its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "internlm/Intern-S1-mini",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="internlm/Intern-S1-mini",
    revision="0f25c8f60f4190a18dd6620c94bdccedbebc208d",
    trust_remote_code=True,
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

The integration test builds `LLM(...)` with these arguments (`max_num_seqs`
and the decode bucket set to its batch size) plus its logit-capture settings;
this example was not run as written.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)                 | Not tested       |

## Example Checkpoints

- <https://huggingface.co/internlm/Intern-S1-mini/tree/0f25c8f60f4190a18dd6620c94bdccedbebc208d>
  — the only checkpoint with a recorded run, at revision
  `0f25c8f60f4190a18dd6620c94bdccedbebc208d`, which the tests pin. The model
  card's license is Apache 2.0.

Other Intern-S1 checkpoints are untested. The config and the factory reject a
text model type other than `qwen3`, tied embeddings, a sliding window, an
attention bias, an activation other than SiLU, a RoPE type other than
`default`, a quantization other than BF16, an `encoder_neuron_config`, a TP
degree that does not divide the heads, the intermediate size or the
vocabulary, and a chunked prefill without segmented prefill.

## Testing

The tests read the pinned checkpoint from `INTERNS1_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise. They load this folder's code by file location through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor the `pip install`. Every contrib model has a
`test/integration/test_model.py`, so collect one model per pytest invocation,
or pass `--import-mode=importlib`.

The integration test builds a vLLM engine with `LLM(...)` at TP 8 and LNC 1
and validates its logits against a HuggingFace reference, with two short
prompts and 16 generated tokens each, at batch 1 and batch 4. It needs 8
NeuronCores of one `trn2.48xlarge`:

```bash
pytest contrib/models/interns1/test/integration/test_model.py \
    -v -s --timeout=7200
```

The test registers the architecture in its own process, so it fails early
unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`. The HF reference is
transformers' `Qwen3ForCausalLM` with the checkpoint's text decoder and
`lm_head` tensors, because the installed transformers has no `interns1` model
type. The model scores 153,216 ids and the tokenizer has 152,971 tokens, so the
test packs the logits with its own `_full_vocab_generate_fn` instead of the
plugin's `create_offline_vllm_generate_fn`; the comparison and the tolerance
map are the plugin's.

### Unit tests

`test/unit/` needs no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not a
  pooling or multimodal model).
- `test_config.py`: the config of the pinned checkpoint from each config form,
  the rejected configurations, the TP head layout, and the pinned revision in
  the tests and this README.
- `test_weight_mapping.py`: the weight mappings against the checkpoint index
  of the pinned revision.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the head geometry of
  Intern-S1-mini on 8 CPU ranks (TP 8). It checks that the loaded shards put
  back together give the checkpoint, and that the logits match the HF
  reference (FP32 and BF16, three-way) for a padded prefill, a two-chunk
  segmented prefill and batch-2 decode steps.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/interns1/test/unit -v --timeout=1800
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `internlm/Intern-S1-mini` at the pinned revision for the tests and
the server (the server read the Hub's default branch, at the same revision).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, no Neuron device | 17 passed |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, batch 1, model length 2,048, one-step prefill, 2 prompts (6 and 11 tokens) × 16 greedy tokens | PASSED, 2/2 prompts within the bounds |
| `test_model_accuracy[4-2048]` | The same at batch 4 (each prompt in all 4 rows) | PASSED, 2/2 prompts within the bounds |
| `vllm serve` smoke | The serve command under Usage, `/v1/completions`, `temperature` 0, `max_tokens` 32 | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, a 1,447-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 512 completion tokens, `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0132 at token 0 | 0.0132 at token 0 | 0.0132 at token 0 | 0.0132 at token 0 | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0081 at token 9 | 0.0081 at token 9 | 0.0081 at token 9 | 0.0081 at token 9 | 0.2500 at token 10 (within 1 ULP) |
| `[4-2048]` | 1/2 | PASSED | 0.0132 at token 0 | 0.0132 at token 0 | 0.0132 at token 0 | 0.0132 at token 0 | none |
| `[4-2048]` | 2/2 | PASSED | 0.0081 at token 9 | 0.0081 at token 9 | 0.0081 at token 9 | 0.0081 at token 9 | 0.2500 at token 10 in each of the 4 rows (within 1 ULP) |

Neuron against the CPU BF16 reference (FP32 baseline), 16 generated tokens per
prompt (token 0 is the first; the `[4-2048]` maxima are the same in all 4
rows): both cases pass on the per-prompt two-way check, 2/2 prompts within
every bound. The aggregate σ-ratio, 0.8553 (`[1-2048]`) and 0.8552
(`[4-2048]`), is also ≤ 1.0; `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2
and `agg_bc` fails in both cases. At prompt 2, token 10, Neuron's greedy token
is not the CPU BF16 reference's top token; the two are 0.2500 apart in the
Neuron logits, within 1 BF16 ULP, and the validator teacher-forces the FP32
tokens from there.

#### Serve smoke

| Prompt | Start of the completion (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. The capital of France is Paris. The capital of Franc'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 0: \n        return "Input should be positive i'` |

The long-prompt smoke checks only the token counts and the finish reason; its
completion starts `' \n\nQuito: On day 126, the depot weighed 955 units of tea, an'`.

### Model configuration

The architecture class is `InternS1ForConditionalGeneration` (`src/factory.py`
validates the config and builds `src/model.py`), a dense BF16 model. The tested
configuration is TP 8 at LNC 1 on one `trn2.48xlarge` (8 of its 128 logical
NeuronCores), a 2,048-token model length with a 2,048-token batched-token limit
(one-step prefill), one prefill bucket, one decode batch bucket (1 or 4 in the
test, 4 in the server) and prefix caching off.

### Exceptions

- **Not implemented:** image and video input (vLLM Neuron 0.32.0.1.3.0 sizes its
  encoder cache from its own model list), quantized weights, FP8 KV cache, LoRA.
- **Device:** TP 8 at LNC 1 only (CPU unit tests check the TP 1, 4 and 16 head
  layouts); LNC 2, Trn3, other vLLM Neuron and Neuron SDK versions untested.
- **Context and batches:** logit checks for two short prompts at model length
  2,048, batch 1 and 4; longer contexts (to 65536), other batch sizes untested.
- **Untested on Neuron:** prefix caching, segmented (chunked) prefill (CPU unit
  tests only), decode context buckets, non-greedy sampling, speculative decoding.
- **Also untested:** other checkpoints, `/v1/chat/completions` and the chat
  template, and logit accuracy with async scheduling.
- **No dataset evaluation (accuracy-benchmark score) and no performance figures.**
