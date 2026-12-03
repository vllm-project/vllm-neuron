# Isaac (Text)

Serve the text path of `PerceptronAI/Isaac-0.2-2B-Preview` (the dense Qwen3
text decoder and the `lm_head`, in BF16) with vLLM on AWS Trainium through the
`vllm-neuron` plugin. The SigLIP2 vision tower and the pixel-shuffle projector
are not implemented: the model takes text in and gives text out. The
implementation is in `src/`, and `src/README.md` describes the architecture and
the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/isaac
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `IsaacForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process. `vllm serve` and `LLM(...)`
then find the architecture with no other setup.

vLLM has its own `IsaacForConditionalGeneration`, which takes image input.
While this package is installed, the registration replaces it with a
text-only model: the factory does not implement vLLM's multimodal interface,
so vLLM serves the checkpoint as a text model, and the weight loading reads the
text decoder and the `lm_head` and skips the vision tower and the projector.
For text input the model computes the RoPE angles from the sequence positions,
which gives the same angles as Isaac's M-RoPE. vLLM loads the checkpoint
config with its own `IsaacConfig`, and the tokenizer is a `Qwen2Tokenizer`, so
no `--trust-remote-code` is needed.

The commands below use the tested configuration: TP 8 at LNC 1 on one
`trn2.48xlarge` (2 Q heads and 1 KV head per rank), a 2048-token model length,
and one prefill step per prompt.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve PerceptronAI/Isaac-0.2-2B-Preview \
    --host 127.0.0.1 --port 8000 \
    --revision 938e8b6db01f37fe4c13ff240e14151085923ca0 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--dtype bfloat16`: the factory rejects any other dtype. `auto` resolves to
  BF16 for the FP32 checkpoint.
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
  branch. To serve the weights of the pinned revision, download that revision
  and pass its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "PerceptronAI/Isaac-0.2-2B-Preview",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="PerceptronAI/Isaac-0.2-2B-Preview",
    revision="938e8b6db01f37fe4c13ff240e14151085923ca0",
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

## Example Checkpoints

- <https://huggingface.co/PerceptronAI/Isaac-0.2-2B-Preview/tree/938e8b6db01f37fe4c13ff240e14151085923ca0>
  — the checkpoint with recorded runs, at revision
  `938e8b6db01f37fe4c13ff240e14151085923ca0`, which the tests pin. The model
  card's license is CC BY-NC 4.0 (non-commercial use).

Other Isaac checkpoints are untested. The config and the factory reject a
configuration the model does not implement (see `src/README.md`, Limits): for
example a text model type other than `qwen3`, tied embeddings, a sliding
window, an attention bias or RoPE scaling.

## Testing

The tests load this folder's code by file location through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, so collect one model per pytest invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `ISAAC_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and download the pinned
revision from the HuggingFace Hub otherwise.

The integration test builds `LLM(...)` at TP 8 and LNC 1 and validates its
logits against the HF reference of the text decoder (the HF
`Qwen3ForCausalLM` with the checkpoint's text decoder and `lm_head` tensors):
two short prompts, 16 generated tokens each, a 2048-token model length, batch
1 and batch 4. It needs 8 NeuronCores of one `trn2.48xlarge`. The test
registers the architecture in its own process, so it fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/isaac/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not a
  pooling or multimodal model).
- `test_config.py`: the config of the pinned checkpoint from each config form
  (including the top-level config that vLLM loads), the tokenizer, the
  rejected configurations, the TP head layout, and the pinned revision in the
  tests and this README.
- `test_weight_mapping.py`: the weight mappings against the checkpoint index
  of the pinned revision.
- `test_tiny_model_cpu.py`: a tiny random FP32 checkpoint with the head
  geometry of Isaac-0.2-2B-Preview on 8 CPU ranks (TP 8). The reassembled
  shards of `load_weights` equal the checkpoint in BF16, and the logits match
  the HF reference (FP32 and BF16, three-way) for a padded prefill, a
  two-chunk segmented prefill and batch-2 decode steps.
- `test_tiny_engine_cpu.py`: the same tiny checkpoint with the tokenizer files
  of the pinned checkpoint, served by `LLM(...)` at TP 2 in CPU mode, from
  vLLM's `IsaacConfig` and the registry replacement through prefill, decode
  and greedy sampling, with the raw logits compared with the HF reference
  three-way.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/isaac/test/unit -v
```

This folder has no module tests; `test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint revision `938e8b6db01f37fe4c13ff240e14151085923ca0` in every run.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `neuron_native` backend | 23 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, batch 1, model length 2,048, 2 prompts of 6 and 11 tokens × 16 greedy tokens | PASSED (per-prompt: 2/2 prompts) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (per-prompt: 2/2 prompts) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/isaac` | Passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server; a 1,447-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 1,447 prompt tokens, 512 completion tokens, `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0184 at token 12 | 0.0191 at token 12 | 0.0284 at token 0 | 0.0250 at token 5 | 0.0000, none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0118 at token 3 | 0.0133 at token 15 | 0.0197 at token 5 | 0.0208 at token 14 | 0.0000, none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0184 at token 12 | 0.0191 at token 12 | 0.0284 at token 0 | 0.0250 at token 5 | 0.0000, none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0118 at token 3 | 0.0133 at token 15 | 0.0197 at token 5 | 0.0208 at token 14 | 0.0000, none |

Against the CPU BF16 reference (token 0 is the first generated token; in
`[4-2048]` the maxima are the same in all 4 batch rows), both cases pass on
the per-prompt two-way check (2/2 prompts). In both, the aggregate σ-ratio is
0.9924 against 1.0, `agg_bc` is FAIL (below 0.99 at 11 of the 16 generated
tokens, lowest 0.9297 at token 7), and `pp_max_linf_1.5x` and
`pp_max_l2_1.5x` are 2/2.

#### Serve smoke

| Prompt (`/v1/completions`, `temperature` 0, `max_tokens` 32) | First 60 characters of the output |
|---|---|
| `The capital of France is` | `'awayawayawayawayawayawayawayawayawayawayawayawayawayawayaway'` |
| `1, 2, 3, 4, 5,` | `'atsatsatsatsatsatsatsatsatsatsatsatsatsatsatsatsatsatsatsats'` |
| `def fibonacci(n):` | `' shoppers sou sou sou sou sou sou sou sou sou sou sou sou so'` |

The long-prompt smoke checks only the token counts, not the text, which is
`el` repeated: `'elelelelelelelelelelelelelelelelelelelelelelelelelelelelelel'`.

### Model configuration

The architecture class is `IsaacForConditionalGeneration` (`src/factory.py`
validates the config and builds the BF16 text decoder of `src/model.py` from
the FP32 checkpoint). It is a dense model, run with tensor parallelism only:
TP 8 at LNC 1 on one `trn2.48xlarge`, a model length of 2048 with a matching
2048-token batched-token limit (one prefill step per prompt), `--max-num-seqs`
1 or 4 with one decode bucket of that size, and prefix caching off.

### Exceptions

- **Not implemented:** image input (vLLM Neuron 0.32.0.1.3.0 sizes the encoder
  cache from its own model registry) and quantization other than BF16.
- **Lengths:** logits are validated only on prompts of 6 and 11 tokens plus 16
  generated tokens; model lengths other than 2,048 (up to 40,960) are untested.
- **Untested setups:** TP other than 8 on Neuron, LNC 2, Trn3, more than one
  node, data parallelism, vLLM Neuron versions other than 0.32.0.1.3.0.
- **Untested features:** the FP8 KV cache, prefix caching, chunked or segmented
  prefill on a device, LoRA, speculative decoding, non-greedy sampling.
- **Not run:** `/v1/chat/completions` and the chat template, the `LLM(...)`
  example as written, a dataset accuracy evaluation, latency and throughput.
- **Repetitive text:** on the logit-test prompts the FP32 greedy output is one
  token repeated (48735 `' shoppers'`, 24660 `' polar'`); Neuron's is identical.
