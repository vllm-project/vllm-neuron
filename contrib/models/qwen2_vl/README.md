# Qwen2-VL (text decoder, MinerU2.5-Pro-2605-1.2B)

Serve the text path of a Qwen2-VL checkpoint
(`opendatalab/MinerU2.5-Pro-2605-1.2B`, whose `config.json` declares
`Qwen2VLForConditionalGeneration`) with vLLM on AWS Trainium through the
`vllm-neuron` plugin: the 24-layer Qwen2 text decoder and the tied LM head, in
BF16. The vision encoder is not implemented, so the model takes text in and
gives text out. `src/README.md` describes the architecture and the kernel
paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/qwen2_vl
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Qwen2VLForConditionalGeneration` in every vLLM process: the front
end, the engine core and each Neuron worker. `vllm serve` and `LLM(...)` then
find the architecture with no other setup.

vLLM has its own class for `Qwen2VLForConditionalGeneration`, which takes
image and video input. While this package is installed, the registration
replaces it for every checkpoint with that architecture:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal processor and serves the
  checkpoint as a text model. The vision tower tensors (`visual.*`) are not
  loaded.
- The positions are 1D text positions. For text input the three M-RoPE
  sections get the same position, so the result is the same as M-RoPE.

The commands below and the tests use TP 2 at LNC 2 on one `trn2.48xlarge` (2
of its 64 logical NeuronCores; 7 Q heads and 1 KV head per rank), a 2048-token
model length, and a one-step prefill (`--max-num-batched-tokens` equals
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
vllm serve opendatalab/MinerU2.5-Pro-2605-1.2B \
    --host 127.0.0.1 --port 8000 \
    --revision 08aaea840498d49ce16247b6263196cf02814885 \
    --tensor-parallel-size 2 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `"logical_nc_config": 2` sets the tested LNC degree. vLLM Neuron 0.32
  defaults to LNC 1, which is untested on a device for this model.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a smaller value unless segmented
  prefill is on (`kv_segment_size_buckets`), because a later chunk would not
  see the earlier ones. Segmented prefill is untested on a device.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer only: the vLLM Neuron weight
  loader downloads the safetensors files of a Hub id from the default branch.
  To serve the weights of the pinned revision, download that revision and pass
  its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "opendatalab/MinerU2.5-Pro-2605-1.2B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="opendatalab/MinerU2.5-Pro-2605-1.2B",
    revision="08aaea840498d49ce16247b6263196cf02814885",
    tensor_parallel_size=2,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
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
| Trn2                   | Working (TP 2, LNC 2)                 | Not tested       |

## Example Checkpoints

- <https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B/tree/08aaea840498d49ce16247b6263196cf02814885>
  — the only checkpoint with recorded runs; the tests pin revision
  `08aaea840498d49ce16247b6263196cf02814885`. The model card gives the license
  as Apache 2.0. The checkpoint is a document-parsing vision-language model;
  this folder serves only its text path.

Other Qwen2-VL checkpoints are untested. The config and the factory reject a
sliding window (`use_sliding_window`), an activation other than SiLU, a RoPE
type other than `default`, M-RoPE sections that do not cover
`head_dim / 2`, a quantization other than BF16, a TP degree that does not
divide the heads or the vocabulary, and a chunked prefill without segmented
prefill.

## Testing

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 2
and LNC 2 and validates its logits against the HF reference
(`Qwen2VLForConditionalGeneration` with text-only input): two short prompts (6
and 11 tokens), 16 generated tokens each, a 2048-token model length, batch 1
and batch 4. It needs 2 logical NeuronCores at LNC 2 of one `trn2.48xlarge`:

```bash
pytest contrib/models/qwen2_vl/test/integration/test_model.py \
    -v -s --timeout=7200
```

The test registers the architecture in its own process and fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`. All tests read the pinned
checkpoint from `QWEN2_VL_CHECKPOINT_DIR` (a local snapshot of the pinned
revision) when it is set, and from the HuggingFace Hub otherwise.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device. `test_registration.py` checks the entry
point, the lazy and repeatable `register()` and that vLLM sees a text
generation model (not a pooling or multimodal one). `test_config.py` checks
the config parse, the rejected configurations, the TP head layout, the
hidden-dim padding at LNC 1 and LNC 2 and the pinned revision in the tests and
this README. `test_weight_mapping.py` checks the weight mappings and shapes
against the safetensors header of the pinned revision. `test_tiny_model_cpu.py`
runs a tiny random checkpoint with the text head geometry of the 1.2B model on
2 CPU ranks (TP 2) at LNC 1 and LNC 2: the shards of the production
`load_weights` reassemble the checkpoint, and the logits match the HF
`Qwen2VLForConditionalGeneration` (FP32 and BF16, three-way) for a padded
prefill, a two-chunk segmented prefill and batch-2 decode steps.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen2_vl/test/unit -v --timeout=1800
```

This folder has no module tests; `test_tiny_model_cpu.py` checks the assembled
decoder on the CPU fallback paths.

### Test layout

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model has a
`test/integration/test_model.py`, so collect one model per pytest invocation,
or pass `--import-mode=importlib`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 2 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The tests read a local snapshot of revision
`08aaea840498d49ce16247b6263196cf02814885`; the server pinned it with
`--revision`, which covers the config and the tokenizer but not the weights
(see Usage).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU | 19 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 2, LNC 2, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED, per-prompt two-way check 2/2 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED, per-prompt two-way check 2/2 |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/qwen2_vl`; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server; one 1,447-token prompt (a synthetic ledger of 46 trade records and a question), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens, `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0166 at token 14 | 0.0199 at token 1 | 0.0199 at token 1 | 0.0199 at token 1 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0103 at token 7 | 0.0158 at token 6 | 0.0177 at token 6 | 0.0186 at token 6 | none (max 0.0000) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0184 at token 5 | 0.0199 at token 1 | 0.0199 at token 1 | 0.0211 at token 14 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0118 at token 6 | 0.0144 at token 4 | 0.0180 at token 10 | 0.0201 at token 10 | none in any of the 4 rows (max 0.0000) |

Both cases pass on the per-prompt two-way check (2/2 prompts), not on the
aggregate score: the aggregate σ-ratio is 1.0482 (`[1-2048]`) and 1.0388
(`[4-2048]`), above 1.0, and `agg_bc` failed in both cases, with
`pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2. The table compares Neuron
with the CPU BF16 reference (token 0 is the first generated token; the maxima
are the same in all 4 rows of `[4-2048]`), and the Neuron greedy tokens equal
the FP32 greedy tokens at all 16 positions of both prompts, in every row.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' is is is is is is is is is is is is is is is is is is is is'` (the output is `' is'` 32 times) |
| `1, 2, 3, 4, 5,` | `' 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5'` (the whole output) |
| `def fibonacci(n):` | `'11111111111111111111111111111111'` (the whole output) |

The long-prompt completion starts
`' Write a detailed report that summarizes the ledger above, d'` and repeats
the question line of the prompt until the 512-token limit.

### Model configuration

The architecture class is `Qwen2VLForConditionalGeneration` (the text decoder
and the tied LM head, BF16), served at TP 2 and LNC 2 on one `trn2.48xlarge`
(7 Q heads and 1 KV head per rank) with `--max-model-len 2048`, a one-step
prefill (`--max-num-batched-tokens 2048`), prefix caching and async scheduling
off, and the bucket lists in `--additional-config`.

### Exceptions

- **Not tested on device:** TP other than 2, LNC 1 (CPU unit tests only), the LNC key
  without `NEURON_LOGICAL_NC_CONFIG=2`, multi-node, Trn3, other plugin versions.
- **Context and batch:** logits are validated for 2 short prompts at batch 1 and 4 (same
  prompt in all rows); other model lengths and mixed-prompt batches are untested.
- **Not supported:** image and video input (`visual.*` is not loaded); quantization (the
  config accepts only BF16).
- **Not tested:** prefix caching, segmented (chunked) prefill (CPU unit tests only), FP8 KV
  cache, LoRA, speculative decoding, pipeline parallelism, non-greedy sampling, async scheduling.
- **Output quality:** no dataset evaluation or performance figures; the serve outputs, which
  repeat a token or phrase as the FP32 HF reference does on the test prompts, are not checked.
- **Not run:** `/v1/chat/completions`, other Qwen2-VL checkpoints, `vllm serve` with the
  pinned weights, the `LLM(...)` example as written (`[4-2048]` builds an equivalent engine).
