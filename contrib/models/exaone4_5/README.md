# EXAONE 4.5 (Text)

Serve the text decoder of EXAONE 4.5
([`LGAI-EXAONE/EXAONE-4.5-33B`](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B),
architecture `Exaone4_5_ForConditionalGeneration`) with vLLM on AWS Trainium2
through the `vllm-neuron` plugin, in BF16. The decoder has 64 layers with
hybrid attention: three sliding-window layers (a 4,096-token window, llama3
RoPE) for every full-attention layer (no position embedding). The vision tower
and the multi-token-prediction head of the checkpoint are not implemented: the
model takes text in and gives text out. The implementation is in `src/`, and
`src/README.md` describes the architecture, the kernel paths and the status of
each feature.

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
pip install -e contrib/models/exaone4_5
```

The install makes `src/` importable as the `exaone4_5_neuron` package and adds
a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`Exaone4_5_ForConditionalGeneration` in every vLLM process. `vllm serve` and
`LLM(...)` then find the architecture with no other setup.

vLLM has its own class for `Exaone4_5_ForConditionalGeneration`, which takes
image and video input. While this package is installed, the registration
replaces that class for every checkpoint with this architecture: vLLM serves
the checkpoint as a text model, and the vision tower (`model.visual.*`) and
multi-token-prediction (`mtp.*`) tensors are not loaded.
`pip uninstall vllm-neuron-contrib-exaone4-5` removes the registration.

The tested configuration is tensor parallelism 8 at LNC 1 on one
`trn2.48xlarge`: 8 physical NeuronCores with 12 GiB of HBM each, and 5 Q
heads, 1 KV head and 7.57 GiB of BF16 weights on each rank. LNC 1 is the
default of vLLM Neuron 0.32.0.1.3.0; the commands set it with the top-level
`"logical_nc_config": 1` key of `--additional-config` so that an inherited
`NEURON_LOGICAL_NC_CONFIG` does not change it.

### Serve with the OpenAI-compatible server

The first start compiles the graphs of the 64-layer decoder, which takes
longer than the default timeouts of vLLM and the Neuron compiler. The
integration test uses these values unless they are already set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve LGAI-EXAONE/EXAONE-4.5-33B \
    --revision 570aa4b15a4f45ba1133072b45f50198f6e3b4fd \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 8192 \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 4 \
    --gpu-memory-utilization 0.8 \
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
- `--max-num-batched-tokens 8192` equals the model length, so every prompt
  prefills in one step and segmented prefill stays off. The factory refuses a
  smaller value while segmented prefill is off. The two bucket lists compile
  one prefill graph (8192 tokens) and one decode graph (4 sequences).
- `--gpu-memory-utilization 0.8` gives a KV cache budget of 2.03 GiB per rank
  (66,174 tokens) and leaves about 2.4 GiB for the compiled graphs. At the
  default of 0.92 the graphs would have 1.1 GiB.
- `--no-enable-prefix-caching`: vLLM Neuron needs segmented prefill for prefix
  caching. `--no-async-scheduling` and `all_greedy` match the integration
  test; with `all_greedy` every request samples greedily.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "LGAI-EXAONE/EXAONE-4.5-33B",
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
    model="LGAI-EXAONE/EXAONE-4.5-33B",
    revision="570aa4b15a4f45ba1133072b45f50198f6e3b4fd",
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=8192,
    max_num_batched_tokens=8192,
    max_num_seqs=4,
    gpu_memory_utilization=0.8,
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
`ModelRegistry.register_model("Exaone4_5_ForConditionalGeneration",
Exaone4_5_ForConditionalGeneration)` before you construct `LLM(...)` (option 1
in [contrib/README.md](../../README.md)). That registration reaches vLLM's
engine-core and worker processes only through the default `fork` start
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

## Example Checkpoints

- <https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B/tree/570aa4b15a4f45ba1133072b45f50198f6e3b4fd>
  at revision `570aa4b15a4f45ba1133072b45f50198f6e3b4fd`, the revision that
  the tests and the commands above pin (BF16, two safetensors files, about
  68.7 GB, with the vision tower and the multi-token-prediction head).

The checkpoint is under the EXAONE AI Model License Agreement 1.2 - NC, not an
open-source license: it permits research and educational use only and
prohibits commercial use. Read the `LICENSE` file of the checkpoint repository
before you download or serve it. Other `Exaone4_5_ForConditionalGeneration`
checkpoints are untested.

The config (`src/config.py`) and the factory (`src/factory.py`) raise a
`ValueError` for a dtype or quantization other than BF16 (including a
`quantization_config` and `--kv-cache-dtype`), a `hidden_act` other than
`silu`, a RoPE type other than `llama3` or `default`, an unknown or
wrong-length `layer_types`, and a `max_num_batched_tokens` below
`max_model_len` with segmented prefill off. The model refuses a TP size that
does not divide the 40 Q heads, the 27392 MLP columns or the vocabulary, or
that is neither a divisor nor a multiple of the 8 KV heads. That leaves TP 1,
2, 4 and 8.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from
`EXAONE4_5_CHECKPOINT_PATH` (a local snapshot of the pinned revision), or
downloads the pinned revision from the Hub (about 69 GB).

```bash
EXAONE4_5_CHECKPOINT_PATH=/path/to/EXAONE-4.5-33B VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/exaone4_5/test/integration/test_model.py \
    -v -s --timeout=14400 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-8192]` and
`test_model_accuracy[4-8192]`: batch 1 and batch 4 (each prompt in all 4
rows) at an 8192-token model length, with three prompts: `"The color of the
sky is"`, `"A short summary of the history of the printing press:"`, and a
long prompt of 4,480 to 4,736 tokens built in the test file (a ledger of seed
packets with a question about its first entries). The long prompt crosses the
4,096-token window of the sliding layers in prefill and in every decode step,
and its answer is reachable only through the full-attention layers.

The test decodes 16 greedy tokens per prompt and compares the raw logits with
FP32 and BF16 passes of the transformers `Exaone4_5_ForConditionalGeneration`
on the host CPU (about 140 GB of host memory) through
`multi_prompt_logit_validation`, with the template's BF16 tolerance map (top-K
bounds 0.03, 0.05, 0.08 and 0.09 for K=5, 50, 1000 and all; argmax bound
1e-5). It asserts `result.passed`: every prompt passes the two-way check, or
the aggregate σ-ratio is at most 1.0, or the aggregate Bhattacharyya check
passes.

The test registers the factory itself, so it needs no `pip install`. vLLM's
engine-core and worker processes inherit that registration only through the
default `fork` start method, so the test stops early when
`VLLM_WORKER_MULTIPROC_METHOD` names another method. Collect one contrib model
folder per pytest invocation, or pass `--import-mode=importlib`. `--timeout`
comes from the `pytest-timeout` plugin.

### Unit tests (CPU mode)

The unit tests need no Neuron hardware and no weight download. They read
`config.json` and `model.safetensors.index.json` of the pinned revision from
`EXAONE4_5_CHECKPOINT_PATH`, or from the Hub.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/exaone4_5/test/unit -v
```

- `test_registration.py` (4 tests): the entry point, `register()`, vLLM's
  view of the factory as a text model, and the pinned revision.
- `test_config.py` (20 tests): config parsing and refusals, the factory
  checks, the model built at TP 8 on the meta device, and the MLP chunks.
- `test_weight_mapping.py` (4 tests): mapping coverage against the weight
  index, the TP 8 and TP 4 loaders, and `load_weights` on a tiny checkpoint.
- `test_components.py` (5 tests): RoPE, RMSNorm, and a sliding and a full
  decoder layer against the transformers Exaone4 classes; the prefill KV write
  of padding slots.
- `test_tiny_e2e.py` (4 tests): the full vLLM pipeline at TP 2 and LNC 1 on a
  tiny checkpoint with a 256-token window (single-step prefill, two-step
  segmented prefill and a batch of two, each with decode), checked against
  HF; and the HF reference path of the integration test.

`test/_local_src.py` loads `src/` by file location (module name
`contrib_exaone4_5_src`), so the tests need neither the repository root on
`sys.path` nor the install. `test/exaone4_5_test_utils.py` holds the pinned
revision and the checkpoint resolution, `test/exaone4_5_tiny.py` writes the
tiny checkpoint, and `test/conftest.py` shuts down the plugin's `MPExecutor`
worker pool at the end of the session. There is no `test/module/`; the
per-component comparisons against HF are in `test/unit/test_components.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The tests read a local snapshot of revision
`570aa4b15a4f45ba1133072b45f50198f6e3b4fd`, and the server the Hub id at the
same revision.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance | 37 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-8192]` | TP 8, LNC 1, batch 1, model length 8,192, 3 prompts (5, 8 and 4,589 tokens) × 16 greedy tokens | PASSED, 3/3 prompts |
| `test_model_accuracy[4-8192]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, 3/3 prompts |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/exaone4_5` | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server: a 7,080-token prompt (a synthetic ledger of 234 trade records), `max_tokens` 1024, `temperature` 0, `ignore_eos` | passed: 1,024 completion tokens (8,104 of the 8,192 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-8192]` | 1/3, `The color of the sky is` | PASSED | 0.0072 at token 14 | 0.0072 at token 14 | 0.0072 at token 14 | 0.0072 at token 14 | none (max 0.0000) |
| `[1-8192]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0099 at token 13 | 0.0099 at token 13 | 0.0099 at token 13 | 0.0099 at token 13 | 0.0000 at token 0 (within 1 ULP) |
| `[1-8192]` | 3/3, 4,589-token seed-packet ledger | PASSED | 0.0202 at token 6 | 0.0202 at token 6 | 0.0233 at token 6 | 0.0233 at token 6 | none (max 0.0000) |
| `[4-8192]` | 1/3 | PASSED | 0.0076 at token 12 | 0.0076 at token 12 | 0.0076 at token 12 | 0.0076 at token 12 | none (max 0.0000) |
| `[4-8192]` | 2/3 | PASSED | 0.0091 at token 9 | 0.0091 at token 9 | 0.0091 at token 9 | 0.0091 at token 9 | 0.0000 at token 0 in each row (within 1 ULP) |
| `[4-8192]` | 3/3 | PASSED | 0.0240 at token 6 | 0.0240 at token 6 | 0.0240 at token 6 | 0.0272 at token 6 | none (max 0.0000) |

Neuron against the CPU BF16 reference over the 16 generated tokens (token 0
is the first); in `[4-8192]` all 4 batch rows give the same maxima. Both cases
pass on the per-prompt two-way check (3/3 prompts), the aggregate σ-ratio is
also ≤ 1.0 (0.7042 in `[1-8192]`, 0.6366 in `[4-8192]`), `pp_max_linf_1.5x`
is 3/3 in both, `pp_max_l2_1.5x` is 2/3 in `[1-8192]` and 3/3 in `[4-8192]`,
and `agg_bc` is FAIL in both (lowest cross-prompt Bhattacharyya coefficient
0.5635 and 0.6928, below 0.99).

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per raw
prompt (no chat template); first 60 characters of each output.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.  \nThe capital of Germany is Berlin.  \nThe capital of'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    """\n    Helper function to calculate the nth Fibonacci'` |

The long-prompt smoke runs prefill and decode past the 4,096-token window and
checks only the token counts and the finish reason.

### Exceptions

- **Text only.** No image or video input and no multi-token prediction: the vision
  tower and the `mtp.*` head are not loaded.
- **Parallelism and hardware.** Only TP 8 at LNC 1 on Trn2 ran on device. Other TP sizes
  (TP 2 only in CPU tests), LNC 2, multi-node, Trn3 and other vLLM Neuron versions are untested.
- **Context length.** Logits are validated up to 4,605 positions at an 8,192-token
  `max_model_len`; other model lengths (the config allows 262,144) are untested.
- **Prefill and caching.** Every device run prefills each prompt in one step; chunked and
  segmented prefill run only in the CPU tests. Prefix caching is untested.
- **Features.** BF16 weights and KV cache only (no quantization, no FP8 KV cache); no LoRA.
  Speculative decoding, non-greedy sampling and async scheduling are untested.
- **No dataset evaluation and no performance figures.** Batch sizes other than 1 and 4, the
  chat template and the offline `LLM(...)` example as written are untested.
