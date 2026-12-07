# Ultravox (Text)

Serve the text path of `fixie-ai/ultravox-v0_4` (its Llama-3.1-8B-Instruct
text decoder and `lm_head`, in BF16) with vLLM on AWS Trainium through the
`vllm-neuron` plugin. The Whisper audio encoder and the projector are not
implemented: the model takes text in and gives text out. The implementation is
in `src/`, and `src/README.md` describes the architecture and the kernel
paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/ultravox
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `UltravoxModel`, the architecture in the checkpoint's `config.json`,
in every vLLM process. `vllm serve` and `LLM(...)` then find the architecture
with no other setup.

vLLM has its own `UltravoxModel`, which takes audio input. While this package
is installed, the registration replaces it with a text-only model: the factory
does not implement vLLM's multimodal interface, so vLLM serves the checkpoint
as a text model that takes no audio input, and the weight loading reads the text
decoder and the `lm_head` and skips the projector. vLLM loads the checkpoint
config with its own `UltravoxConfig`, so no `--trust-remote-code` is needed;
that config class also reads the config of `audio_model_id`
(`openai/whisper-medium`) from the HuggingFace Hub at startup.

The commands below use the tested configuration: TP 8 at LNC 1 on one
`trn2.48xlarge` (4 Q heads and 1 KV head per rank, 8 of the 128 logical
NeuronCores), a 2048-token model length, and one prefill step per prompt.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve fixie-ai/ultravox-v0_4 \
    --host 127.0.0.1 --port 8000 \
    --revision 335521c44228935b20fd87e43b4453ae93f30658 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--dtype bfloat16`: the factory rejects any other dtype. The checkpoint
  stores BF16 weights.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a smaller value unless segmented
  prefill is on (`kv_segment_size_buckets`), because a later chunk would not
  see the earlier ones. Segmented prefill is untested on a device.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the Hub's default
  branch, which is the pinned revision for this checkpoint. To pin the
  weights as well, download that revision and pass its local directory as the
  model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "fixie-ai/ultravox-v0_4",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="fixie-ai/ultravox-v0_4",
    revision="335521c44228935b20fd87e43b4453ae93f30658",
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

The code in this folder has run on 0.32.0.1.3.0 only; everything outside the
tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/fixie-ai/ultravox-v0_4/tree/335521c44228935b20fd87e43b4453ae93f30658>
  — the checkpoint of the integration test, at revision
  `335521c44228935b20fd87e43b4453ae93f30658`, which the tests pin. It holds
  its text decoder under `language_model.*`. The model card gives the MIT
  license; the text decoder is the Llama-3.1-8B-Instruct backbone, which the
  model card says stays frozen in Ultravox training, and Meta releases those
  weights under the Llama 3.1 Community License.
- Untested: `fixie-ai/ultravox-v0_5-llama-3_2-1b` and the other Ultravox
  checkpoints with a Llama text decoder and `text_model_id` set. The model
  loads their text weights from the checkpoint of `text_model_id` (for this
  one, `meta-llama/Llama-3.2-1B-Instruct`, a gated repository whose license
  must be accepted on the Hub before vLLM can read its config); the CPU unit
  tests cover that layout with a tiny checkpoint.

The config and the factory reject a configuration the model does not
implement (see `src/README.md`, Limits): for example the Ultravox checkpoints
with a Mistral, Gemma, Qwen or GLM text decoder, a text LoRA, a quantized text
decoder, or a RoPE type other than `default` and `llama3`.

## Testing

The tests load this folder's code by file location through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, so collect one model per pytest invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `ULTRAVOX_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and download the pinned
revision from the HuggingFace Hub otherwise.

The integration test builds `LLM(...)` at TP 8 and LNC 1 and validates its
logits against the HF reference of the text decoder (the HF
`LlamaForCausalLM` with the checkpoint's `language_model.*` tensors): two
short prompts, 16 generated tokens each, a 2048-token model length, batch 1
and batch 4. It needs 8 NeuronCores of one `trn2.48xlarge`. The test
registers the architecture in its own process, so it fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/ultravox/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not a
  pooling or multimodal model).
- `test_config.py`: the config of the pinned checkpoint from each config form,
  a config with `text_model_id`, the rejected configurations, the factory and
  engine checks, the tokenizer, and the pinned revision in the tests and this
  README.
- `test_weight_mapping.py`: the weight mappings against the checkpoint index
  of the pinned revision, and the mappings of the `text_model_id` layout.
- `test_tiny_model_cpu.py`: two tiny random BF16 checkpoints with 32 Q heads
  and 8 KV heads on 8 CPU ranks (TP 8): one with the ultravox-v0_4 layout
  (head_dim 128, separate `lm_head`) and one with the `text_model_id` layout
  (head_dim 64, tied embeddings). The reassembled shards of `load_weights`
  equal the checkpoint tensors, and the logits match the HF reference (FP32
  and BF16, three-way) for a padded prefill, a two-chunk segmented prefill and
  batch-2 decode steps, and for a prefill and decode steps of the
  `text_model_id` layout.
- `test_tiny_engine_cpu.py`: the first tiny checkpoint with the tokenizer files
  of the pinned checkpoint, served by `LLM(...)` at TP 2 in CPU mode, from
  vLLM's `UltravoxConfig` and the registry replacement through prefill, decode
  and greedy sampling, with the raw logits compared with the HF reference
  three-way.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/ultravox/test/unit -v
```

This folder has no module tests; `test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-04)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `fixie-ai/ultravox-v0_4` at the pinned revision
`335521c44228935b20fd87e43b4453ae93f30658`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` | 25 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, single-step prefill, 2 prompts (7 and 12 tokens) × 16 greedy tokens | PASSED, 2/2 prompts |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, 2/2 prompts |
| `vllm serve` smoke | The serve command under Usage, `/v1/completions`, `temperature` 0, `max_tokens` 32 | Passed, 3 of 3 prompts, 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,454-token prompt (a synthetic ledger of 54 trade records), `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 1,454 prompt tokens, 512 completion tokens (1,966 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0080 at token 9 | 0.0088 at token 12 | 0.0105 at token 15 | 0.0105 at token 15 | 0.0000 (no divergence) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0072 at token 15 | 0.0075 at token 11 | 0.0120 at token 12 | 0.0146 at token 12 | 0.0000 (no divergence) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0080 at token 9 | 0.0088 at token 12 | 0.0105 at token 15 | 0.0105 at token 15 | 0.0000 (no divergence) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0072 at token 15 | 0.0075 at token 11 | 0.0120 at token 12 | 0.0146 at token 12 | 0.0000 (no divergence) |

Against the CPU BF16 reference (token N is the N-th generated token, 0 the
first; the maxima are the same in all 4 rows of `[4-2048]`), both cases pass
on the per-prompt two-way check (2/2 prompts), while the aggregate σ-ratio is
1.0393 (> 1.0) and `agg_bc` is FAIL. `pp_max_linf_1.5x` is 2/2 and
`pp_max_l2_1.5x` is 1/2 in both cases.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' a city of romance, art, fashion, and cuisine. Paris is a mu'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' \n    """Return the nth Fibonacci number."""\n    if n <= 0: '` |

The long-prompt smoke checks the lengths and the finish reason only; its
completion starts `' \nDepot in Quito:\n- On day 126, the depot in Quito weighed 9'`
and lists records under depot headings, some copied from the prompt and some
with an altered day or depot.

### Model configuration

The architecture class is `UltravoxModel` (`src/factory.py` validates the
config and builds the BF16 text decoder of `src/model.py`). It is a dense
model, run with tensor parallelism only: TP 8 at LNC 1, a 2048-token model
length and batched-token limit, `--max-num-seqs` 1 or 4, and prefix caching
off. The BF16 text weights are about 16 GB.

### Exceptions

- **Audio input is not implemented.** vLLM's Ultravox processor puts token id
  128256 (the vocabulary size) in audio prompts, which the model runner rejects.
- **Not supported (raises an error):** quantization other than BF16, the FP8 KV
  cache, speculative decoding, a text LoRA, prompt embeddings, and chunked
  prefill without segmented prefill.
- **Untested on a device:** segmented (chunked) prefill, prefix caching (which
  needs segmented prefill), vLLM LoRA adapters, and non-greedy sampling.
- **Context:** logits are validated up to 28 positions and the long-prompt smoke
  reached 1,966; longer contexts and other model lengths are untested.
- **Parallelism and versions:** TP other than 8 on a device, LNC 2, Trn3, more
  than one node, data parallelism, and other vLLM Neuron versions.
- **Not run:** `/v1/chat/completions`, the `LLM(...)` example as written, a
  dataset evaluation, performance, and `text_model_id` checkpoints on a device.
