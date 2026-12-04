# Cohere Compass (Text)

Serve the text decoder of Cohere Compass
([`CohereLabs/North-Micro-Vision-Instruct`](https://huggingface.co/CohereLabs/North-Micro-Vision-Instruct),
architecture `CohereCompassForConditionalGeneration`) with vLLM on AWS
Trainium2 through the `vllm-neuron` plugin, in BF16. The decoder has 28
parallel-residual layers with hybrid attention: three sliding-window layers (a
4,096-token window, M-RoPE) for every full-attention layer (no position
embedding). Its LM head is tied to the embedding and scales the logits by 0.25.
The vision tower of the checkpoint is not implemented: the model takes text in
and gives text out. The implementation is in `src/`, and `src/README.md`
describes the architecture, the kernel paths and the status of each feature.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install vLLM Neuron 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/cohere_compass
```

The install makes `src/` importable as the `cohere_compass_neuron` package and
adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`CohereCompassForConditionalGeneration` in every vLLM process. `vllm serve`
and `LLM(...)` then find the architecture with no other setup.

vLLM has its own class for `CohereCompassForConditionalGeneration`, which
takes image input. While this package is installed, the registration replaces
that class for every checkpoint with this architecture: vLLM serves the
checkpoint as a text model, and the vision tower tensors (`model.visual.*`)
are not loaded. The checkpoint config declares M-RoPE; this model takes 1-D
text positions, which give the same rotation as M-RoPE for text input.
`pip uninstall vllm-neuron-contrib-cohere-compass` removes the registration.

The tested configuration is tensor parallelism 8 at LNC 1 on one
`trn2.48xlarge`: 8 physical NeuronCores with 12 GiB of HBM each, and 2 Q
heads, 1 KV head and about 0.62 GB of BF16 weights on each rank (the LM head
is a separate vocabulary-sharded copy of the tied embedding). LNC 1 is the
default of vLLM Neuron 0.32.0.1.3.0; the commands set it with the top-level
`"logical_nc_config": 1` key of `--additional-config` so that an inherited
`NEURON_LOGICAL_NC_CONFIG` does not change it.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and the Neuron compiler. The integration test uses
these values unless they are already set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve CohereLabs/North-Micro-Vision-Instruct \
    --revision fa548d9aa62c1220bfd21fc6cfc465f1bd2a1a40 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 8192 \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [8192], "num_seqs_buckets": [4]}}'
```

`--host 127.0.0.1` keeps the server local to the host; it listens on port
8000. The other flags:

- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the default branch, so
  to serve the weights of the pinned revision after the default branch moves,
  download that revision and pass its local directory as the model.
- `--max-model-len 8192` is the tested model length; the config allows
  500,000 positions, and longer lengths are untested.
- `--max-num-batched-tokens 8192` equals the model length, so every prompt
  prefills in one step and segmented prefill stays off. The factory refuses a
  smaller value while segmented prefill is off. The two bucket lists compile
  one prefill graph (8192 tokens) and one decode graph (4 sequences).
- `--no-enable-prefix-caching`: vLLM Neuron needs segmented prefill for prefix
  caching. `--no-async-scheduling` and `all_greedy` match the integration
  test; with `all_greedy` every request samples greedily.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "CohereLabs/North-Micro-Vision-Instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the three timeouts above for the first, compiling run):

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="CohereLabs/North-Micro-Vision-Instruct",
    revision="fa548d9aa62c1220bfd21fc6cfc465f1bd2a1a40",
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=8192,
    max_num_batched_tokens=8192,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [8192],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("CohereCompassForConditionalGeneration",
CohereCompassForConditionalGeneration)` before you construct `LLM(...)`
(option 1 in [contrib/README.md](../../README.md)). That registration reaches
vLLM's engine-core and worker processes only through the default `fork` start
method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/CohereLabs/North-Micro-Vision-Instruct/tree/fa548d9aa62c1220bfd21fc6cfc465f1bd2a1a40>
  at revision `fa548d9aa62c1220bfd21fc6cfc465f1bd2a1a40`, the revision that
  the tests and the commands above pin (BF16, one `model.safetensors` of about
  5.0 GB with 577 tensors, including the vision tower). The model card gives
  the license as Apache 2.0.

Other `CohereCompassForConditionalGeneration` checkpoints are untested. The
config (`src/config.py`) and the factory (`src/factory.py`) raise a
`ValueError` for a dtype or quantization other than BF16 (including a
`quantization_config` and `--kv-cache-dtype`), attention bias, a `hidden_act`
other than `silu`, a RoPE type other than `default`, M-RoPE sections that do
not add up to `head_dim / 2`, different RoPE parameters for two layer types, a
layer type without a `rope_parameters` entry, an unknown or wrong-length
`layer_types`, a `head_dim` other than `hidden_size / num_attention_heads`,
and a `max_num_batched_tokens` below `max_model_len` with segmented prefill
off. The model refuses a TP size that does not divide the 16 Q heads, the
6144 MLP columns or the vocabulary, or that is neither a divisor nor a
multiple of the 8 KV heads. That leaves TP 1, 2, 4, 8 and 16, of which only
TP 8 runs on device.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from
`COHERE_COMPASS_CHECKPOINT_PATH` (a local snapshot of the pinned revision), or
downloads the pinned revision from the Hub (about 5 GB).

```bash
COHERE_COMPASS_CHECKPOINT_PATH=/path/to/North-Micro-Vision-Instruct VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/cohere_compass/test/integration/test_model.py \
    -v -s --timeout=10800 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-8192]` and
`test_model_accuracy[4-8192]`: batch 1 and batch 4 (each prompt in all 4
rows) at an 8192-token model length, with three prompts: `"The color of the
sky is"`, `"A short summary of the history of the printing press:"`, and a
long prompt built in the test file (a weather station log with a question
about its first readings; 4,602 tokens with the pinned tokenizer, and the test
checks that it has 4,480 to 4,736). The long prompt crosses the 4,096-token
window of the sliding layers in prefill and in every decode step: from its
last positions, only the 7 full-attention layers attend to the first lines of
the log.

The test decodes 16 greedy tokens per prompt and compares the raw logits over
the 262,144 model ids with FP32 and BF16 passes of the transformers
`CohereCompassForConditionalGeneration` on the host CPU through
`multi_prompt_logit_validation`, with the template's BF16 tolerance map
(top-K bounds 0.03, 0.05, 0.08 and 0.09 for K=5, 50, 1000 and all; argmax
bound 1e-5). It asserts `result.passed`: every prompt passes the two-way
check, or the aggregate σ-ratio is at most 1.0, or the aggregate
Bhattacharyya check passes. The reference loads the checkpoint config without
its `fusion_config`, because a second load of the fused vision patch
embedding in one process raises; the fusion does not change the text logits
(`test/unit/test_tiny_e2e.py`).

The test registers the factory itself, so it needs no `pip install`. vLLM's
engine-core and worker processes inherit that registration only through the
default `fork` start method, so the test stops early when
`VLLM_WORKER_MULTIPROC_METHOD` names another method. Collect one contrib model
folder per pytest invocation, or pass `--import-mode=importlib`. `--timeout`
comes from the `pytest-timeout` plugin.

### Unit tests (CPU mode)

The unit tests need no Neuron hardware and no weight download. They read
`config.json` and the safetensors header of the pinned revision from
`COHERE_COMPASS_CHECKPOINT_PATH`, or from the Hub.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/cohere_compass/test/unit -v
```

- `test_registration.py` (4 tests): the entry point, `register()`, vLLM's
  view of the factory as a text model, and the pinned revision.
- `test_config.py` (20 tests): config parsing, the HF defaults and the
  refusals, the factory checks, the model built at TP 8 on the meta device,
  and the TP checks.
- `test_weight_mapping.py` (3 tests): mapping coverage and shapes against the
  checkpoint header, the TP 8 loaders, and `load_weights` on a tiny
  checkpoint with the tied LM head.
- `test_components.py` (6 tests): the M-RoPE frequencies and cos/sin at text
  positions, the LayerNorm, and a sliding and a full decoder layer against the
  transformers Cohere Compass classes; the prefill KV write of padding slots.
- `test_tiny_e2e.py` (5 tests): the full vLLM pipeline at TP 2 and LNC 1 on a
  tiny checkpoint with a 256-token window (single-step prefill, two-step
  segmented prefill and a batch of two, each with decode), checked against
  HF; the HF reference path of the integration test, and its equality with
  the default fused load.

`test/_local_src.py` loads `src/` by file location (module name
`contrib_cohere_compass_src`), so the tests need neither the repository root
on `sys.path` nor the install. `test/cohere_compass_test_utils.py` holds the
pinned revision, the checkpoint resolution and the reference config,
`test/cohere_compass_tiny.py` writes the tiny checkpoint, and
`test/conftest.py` shuts down the plugin's `MPExecutor` worker pool at the end
of the session.

### Module tests

This folder has no `test/module/`; the per-component comparisons against HF
are in `test/unit/test_components.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-04)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `CohereLabs/North-Micro-Vision-Instruct` at the pinned revision
`fa548d9aa62c1220bfd21fc6cfc465f1bd2a1a40`. TP 8 at LNC 1 uses 8 of the 128
logical NeuronCores; each rank holds 0.58 GiB of weights of its 12 GiB of
HBM.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU | 38 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-8192]` | TP 8, LNC 1, BF16, batch 1, model length 8,192; prompts of 6, 11 and 4,602 tokens, 16 greedy tokens each, each prompt prefilled in one step | PASSED (237.0 s), two-way validation 3/3 prompts |
| `test_model_accuracy[4-8192]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (504.4 s), two-way validation 3/3 prompts |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 7,082-token prompt, `max_tokens` 1024, `temperature` 0, `ignore_eos` | passed: 1,024 completion tokens (8,106 of the 8,192 positions) in 17.1 s, `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-8192]` | 1/3, `The color of the sky is` | PASSED | 0.0156 at token 9 | 0.0156 at token 9 | 0.0156 at token 9 | 0.0157 at token 10 | none |
| `[1-8192]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0108 at token 4 | 0.0190 at token 1 | 0.0275 at token 1 | 0.0285 at token 1 | 0.0625 (one divergence, at token 1) |
| `[1-8192]` | 3/3, the 4,602-token weather station log | PASSED | 0.0082 at token 5 | 0.0107 at token 8 | 0.0332 at token 5 | 0.0332 at token 5 | 0.0000 (two divergences, at tokens 5 and 9) |
| `[4-8192]` | 1/3, `The color of the sky is` | PASSED | 0.0156 at token 9 (every row) | 0.0156 at token 9 (every row) | 0.0156 at token 9 (every row) | 0.0157 at token 10 (every row) | none |
| `[4-8192]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0109 at token 4 (every row) | 0.0187 at token 1 (every row) | 0.0273 at token 1 (every row) | 0.0296 at token 1 (every row) | 0.0625 (one divergence in each row, at token 1) |
| `[4-8192]` | 3/3, the 4,602-token weather station log | PASSED | 0.0080 at token 5 (every row) | 0.0080 at token 5 (every row) | 0.0333 at token 5 (every row) | 0.0333 at token 5 (every row) | none |

Both cases passed on the per-prompt two-way check against the CPU BF16
reference: 3/3 prompts within `TOL_MAP` and the 1 ULP divergence bound (token
0 is the first generated token). The divergence value is the gap between
Neuron's logits for its own token and for the reference token; after a
divergence the validation continues along the reference tokens. The aggregate
σ-ratio, 0.9838 (`[1-8192]`) and 0.9821 (`[4-8192]`), is also at most 1.0;
`agg_bc` is FAIL in both cases. `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are
2/3 in both cases; the test does not assert them. The prompt outside them is
the long prompt, at generated token 5: there Neuron's error against FP32 is
2.35x that of the CPU BF16 reference in L∞, and 2.37x (`[1-8192]`) or 2.40x
(`[4-8192]`) in L2. The CPU BF16 error at that token is also the largest of
the prompt. On the other 15 tokens of the long prompt the ratio is at most
1.46x.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens of batch row 0):

| Case | Prompt | CPU BF16 L∞ | Neuron L∞ | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-8192]` | 1/3 | 0.0229 | 0.0147 | 0.64x | 0.0245 | 0.0157 | 0.64x |
| `[1-8192]` | 2/3 | 0.0270 | 0.0337 | 1.25x | 0.0302 | 0.0317 | 1.05x |
| `[1-8192]` | 3/3 | 0.0218 | 0.0512 | 2.35x | 0.0172 | 0.0407 | 2.37x |
| `[4-8192]` | 1/3 | 0.0229 | 0.0147 | 0.64x | 0.0245 | 0.0157 | 0.64x |
| `[4-8192]` | 2/3 | 0.0270 | 0.0336 | 1.24x | 0.0302 | 0.0319 | 1.06x |
| `[4-8192]` | 3/3 | 0.0218 | 0.0513 | 2.35x | 0.0172 | 0.0412 | 2.40x |

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per raw
prompt; the first 60 characters of each output:

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' located in the capital of France,er France is located in th'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' return n\n\nergebnis = 0\nergebnis = 0\n = 0\n = 0\n = 0\n = 0\nwhi'` |

The long-prompt completion starts
`' On day 273, the depot in Lima returned 1, the depot in Trom'`.

The requests send the raw prompt without the chat template, and the
tokenizer adds no `<BOS_TOKEN>` (`add_bos_token` is false in
`tokenizer_config.json`). The FP32 HF reference of the integration test
continues its prompts in the same way, for example
`' blue.er, the sky is blue.er, the sky is blue.'` for `The color of the sky
is`.

### Model configuration

| Item | Value |
|---|---|
| Implementation | Text decoder and tied LM head of `CohereCompassForConditionalGeneration`, BF16 |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (8 of the 128 logical NeuronCores; 2 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 8192`; in the integration test, prompts of 6, 11 and 4,602 tokens, plus 16 generated tokens each |
| Prefill | One step per prompt (segmented prefill off) |
| Sampling | Greedy on-device sampling (`all_greedy`) |
| Registration | `pip install -e contrib/models/cohere_compass` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |

### Exceptions

- **Text only.** No image or video input: the vision tower is not loaded, and
  the factory does not implement vLLM's multimodal interface.
- **Parallelism and hardware.** Only TP 8 at LNC 1 on Trn2 runs on device.
  Other TP sizes (TP 2 only in the CPU tests), LNC 2, more than one node, Trn3
  and other vLLM Neuron versions are untested.
- **Context length.** Logits are validated up to 4,618 positions (the
  4,602-token prompt and 16 generated tokens) at an 8,192-token
  `max_model_len`. The long-prompt smoke reaches 8,106 positions but checks
  only the token counts. Longer contexts and other model lengths (the config
  allows 500,000) are untested.
- **Prefill and caching.** The device test prefills each prompt in one step;
  chunked and segmented prefill run only in the CPU tests. Prefix caching is
  untested.
- **Features.** BF16 weights and KV cache only (no quantization, no FP8 KV
  cache); no LoRA. Speculative decoding, non-greedy sampling and asynchronous
  scheduling are untested.
- **No dataset evaluation and no performance figures.** Batch sizes other than
  1 and 4, the chat template and `/v1/chat/completions`, and the offline
  `LLM(...)` example as written (the test builds it with its own registration
  and a local snapshot) are untested.
