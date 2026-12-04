# Granite 4 Vision (text decoder, granite-vision-4.1-4b)

Serve the text path of Granite 4 Vision (`ibm-granite/granite-vision-4.1-4b`)
with vLLM on AWS Trainium through the `vllm-neuron` plugin: the Granite text
decoder and the tied `lm_head`, in BF16. The SigLIP vision tower and the
window-QFormer projectors are not implemented, so the model takes text in and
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
pip install -e contrib/models/granite4_vision
```

The install adds `src/` as the package `granite4_vision_neuron` and a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`Granite4VisionForConditionalGeneration`, the architecture in the checkpoint's
`config.json`, in every vLLM process. `vllm serve` and `LLM(...)` then find
the architecture with no other setup.

vLLM has its own class for `Granite4VisionForConditionalGeneration`, which
takes image and text input. This registration replaces it while the package is
installed. The differences:

- **Text input only.** The factory does not implement vLLM's multimodal
  interface, so vLLM serves the checkpoint as a text model. The vision tower,
  projector and image newline tensors of the checkpoint are not loaded. The
  Neuron platform adds an `encoder_neuron_config` for a checkpoint config with
  a `vision_config`; the factory does not use it.
- **The weights come from `--revision`.** For a Hub id, the model downloads
  the safetensors files at `--revision` (`resolve_checkpoint_dir` in
  `src/model.py`), so the weights and the config are of the same revision.
  The shared safetensors loader of vLLM Neuron reads the Hub's default
  branch.

As in vLLM's class and the HF model, the logits are divided by
`text_config.logits_scaling` (10). The checkpoint config is native to
transformers 5.17, so no `--trust-remote-code` is needed.

The commands below are the tested configuration: TP 8 at LNC 1 on one
`trn2.48xlarge` (8 of its 128 logical NeuronCores at LNC 1; 5 Q heads and 1 KV
head per rank), a 2,048-token model length, and `--max-num-batched-tokens`
equal to `--max-model-len`, so a prompt prefills in one step.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve ibm-granite/granite-vision-4.1-4b \
    --host 127.0.0.1 --port 8000 \
    --revision 12e928afb004ac65a44effbf50ca3a70375fa0bd \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

`--host 127.0.0.1` keeps the server on the loopback interface. The
model-specific arguments:

- `--revision` pins the config, the tokenizer and the weights (see above).
- `--max-num-batched-tokens 2048`: the factory rejects a value below
  `--max-model-len` unless segmented prefill is on, because a later prefill
  chunk would not attend to the earlier ones. Segmented prefill is untested.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "ibm-granite/granite-vision-4.1-4b",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="ibm-granite/granite-vision-4.1-4b",
    revision="12e928afb004ac65a44effbf50ca3a70375fa0bd",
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
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

Everything outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/ibm-granite/granite-vision-4.1-4b/tree/12e928afb004ac65a44effbf50ca3a70375fa0bd>
  — the checkpoint that the tests pin, at revision
  `12e928afb004ac65a44effbf50ca3a70375fa0bd`. The model card gives the Apache
  License 2.0.

Other Granite Vision checkpoints are untested. The config and the factory
reject RoPE scaling, an activation other than SiLU, an attention or MLP bias,
a checkpoint dtype or a quantization other than BF16, an FP8 KV cache, a
config without `text_config`, a TP degree that does not divide the Q heads or
the intermediate size (or that the KV heads and the TP degree do not divide
one into the other), and chunked prefill without segmented prefill.

## Testing

The integration test builds a vLLM engine with `LLM(...)` at TP 8 and LNC 1
and validates its logits against the HF `Granite4VisionForConditionalGeneration`
on text input: two prompts (6 and 11 tokens; the tokenizer adds no BOS token),
16 generated tokens each, a 2,048-token model length, batch 1 and batch 4. It
needs 8 NeuronCores of one `trn2.48xlarge`:

```bash
pytest contrib/models/granite4_vision/test/integration/test_model.py \
    -v -s --timeout=7200
```

The test loads the HF reference through `test/granite4_vision_reference.py`,
which wraps the model from the plugin's `init_hf_model` and gives its first
step a `DynamicCache`. `Granite4VisionTextModel.forward` of transformers 5.17
creates no cache when it gets `use_cache=True` without one (HF `generate()`
creates it), so the golden decode loop of `get_cached_reference_goldens` would
otherwise run each decode step without the prompt.

The integration test does not need the `pip install`: it registers the
architecture in its own process, and vLLM's engine core and workers inherit
the registration because they are forked. It fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.

Every test reads the pinned checkpoint from `GRANITE4_VISION_CHECKPOINT_PATH`
(a local snapshot of the pinned revision) when it is set, and from the
HuggingFace Hub otherwise.

### Unit tests

`test/unit/` needs no Neuron device. It covers the entry point and vLLM's view
of the factory (a text generation model, not a multimodal one), the text
config and the rejected configurations, the prefill check of the factory and
the TP head layout, the FP32-output projections (torch paths, and kernel paths
in the NKI simulator), the weight mappings and the TP 8 shards, the golden
reference loader (its cached decode equals one forward pass over the whole
sequence), and a tiny random checkpoint in the layout of the real one, served
by vLLM on 2 CPU ranks and compared three-way with the HF model, once through
the NKI kernels in the simulator and once through the torch fallbacks.
`test_loading.py` also checks the pinned revision and the prompt lengths that
this README states.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/granite4_vision/test/unit -v
```

This folder has no module tests.

The tests load `src/` by file location through `test/_local_src.py`, so they
need neither the repository root on `sys.path` nor a particular working
directory. `test/conftest.py` puts `test/` on `sys.path` for `_local_src.py`
and the helpers `test/granite4_vision_test_utils.py` and
`test/granite4_vision_reference.py`, and shuts down the plugin's
`MPExecutor` worker pool at the end of the session. Every contrib model names
its integration test `test_model.py`, so collect one model per pytest
invocation, or pass `--import-mode=importlib`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-04)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `ibm-granite/granite-vision-4.1-4b` at the pinned revision
`12e928afb004ac65a44effbf50ca3a70375fa0bd`. Each rank holds 0.85 GiB of
weights of the 12 GiB of HBM of a logical NeuronCore at LNC 1.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU | 24 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048; prompts of 6 and 11 tokens, 16 greedy tokens each | PASSED (137.0 s), two-way validation 2/2 prompts |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (268.2 s), two-way validation 2/2 prompts |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,452-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 512 completion tokens (1,964 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0151 at token 8 | 0.0164 at token 15 | 0.0193 at token 4 | 0.0274 at token 4 | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0094 at token 11 | 0.0100 at token 6 | 0.0107 at token 0 | 0.0107 at token 0 | 0.0000 (one divergence, at token 5) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0190 at token 4 (row 0) | 0.0197 at token 4 (row 1) | 0.0279 at token 4 (row 1) | 0.0300 at token 4 (row 1) | none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0144 at token 7 (row 0) | 0.0144 at token 7 (row 0) | 0.0144 at token 7 (row 0) | 0.0144 at token 7 (row 0) | 0.0000 (one divergence in each row, at token 5) |

Both cases passed on the per-prompt two-way check against the CPU BF16
reference: 2/2 prompts within `TOL_MAP` and the 1 ULP divergence bound (token
0 is the first generated token). At token 5 of prompt 2, Neuron's logits for
its own token and for the reference token are equal (gap 0.0000), and the
validation continues along the reference tokens. The aggregate σ-ratio, 0.9281
(`[1-2048]`) and 0.9030 (`[4-2048]`), is also at most 1.0; `agg_bc` is FAIL in
both cases. `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both cases; the
test does not assert them.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens of batch row 0):

| Case | Prompt | CPU BF16 L∞ | Neuron L∞ | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0264 | 0.0177 | 0.67x | 0.0326 | 0.0222 | 0.68x |
| `[1-2048]` | 2/2 | 0.0091 | 0.0084 | 0.92x | 0.0140 | 0.0165 | 1.18x |
| `[4-2048]` | 1/2 | 0.0264 | 0.0213 | 0.81x | 0.0326 | 0.0254 | 0.78x |
| `[4-2048]` | 2/2 | 0.0091 | 0.0094 | 1.03x | 0.0140 | 0.0152 | 1.09x |

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per raw
prompt; the first 60 characters of each output:

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris.\n\n**Question:** What is the capital of France?\n\n**Ans'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return 0\n    elif n == 1:\n        re'` |

The long-prompt completion starts
`'\n\n1. Quito Depot:\n   - On day 126, weighed 955 units of tea.'`.

### Model configuration

The architecture class is `Granite4VisionForConditionalGeneration` (the
`architectures` field of the checkpoint), registered by the
`vllm.general_plugins` entry point, not in `vllm_neuron/model/registry.py`. It
runs the text decoder and the tied `lm_head` in BF16 at TP 8 and LNC 1 (5 Q
heads and 1 KV head per rank), with `--max-model-len 2048` and
`--max-num-batched-tokens 2048` (one prefill step per prompt), prefill bucket
`[2048]`, and decode batch bucket `[1]` or `[4]` in the test and `[4]` in the
server.

### Exceptions

- **Image input is not implemented.** Text only: the vision tower, the
  projectors and the image-feature injection are not in this folder. The chat
  template and `/v1/chat/completions` are untested.
- **Context.** Logits are validated up to 27 positions (11 + 16). The
  long-prompt smoke reaches 1,964 positions but checks only the token counts.
  Model lengths above 2,048 tokens are untested.
- **Not tested on a device:** TP 1, 2 and 4 (TP 2 runs only in the CPU unit
  tests, on a tiny random checkpoint), LNC 2, model lengths other than 2,048,
  batch sizes other than 1 and 4, Trn3, other vLLM Neuron versions.
- **Not tested:** prefix caching, segmented (chunked) prefill, prompt
  embeddings, decode context-length buckets. Quantization and the FP8 KV cache
  are rejected.
- **Not run:** LoRA, speculative decoding, non-greedy sampling, a dataset
  accuracy evaluation, latency and throughput, the offline `LLM(...)` example.
- **Checkpoints:** other Granite Vision checkpoints are untested.
