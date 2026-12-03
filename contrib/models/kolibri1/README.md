# Kolibri 1 (Kolibri-1)

Serve [`Aleph-Alpha/Kolibri-1`](https://huggingface.co/Aleph-Alpha/Kolibri-1)
(architecture `Kolibri1ForCausalLM`) with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin. The model is a 78B mixture-of-experts decoder: 50
layers, hidden size 2560, 48 Q heads and 4 KV heads of size 128 with a
per-head QK-norm, 384 routed SwiGLU experts (top 6, sigmoid router with a
selection bias) and one shared expert in each layer, sandwich norms and a
128000-token vocabulary. Four of every five layers use sliding-window
attention (a 513-token window, RoPE); every fifth layer uses full attention
without positional encoding. The checkpoint stores the linear weights in
block FP8 (E4M3, one float32 scale for each 128 x 128 block); the model
converts them to BF16 when it loads them and computes in BF16, with a float32
router and LM head. The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the kernel paths
and the status of each feature.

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
pip install -e contrib/models/kolibri1
```

The install makes `src/` importable as the `kolibri1_neuron` package and adds
a `vllm.general_plugins` entry point (`src/plugin.py`) that runs in every vLLM
process (the API server, the engine core and each tensor-parallel worker). It
registers the Hugging Face config class of `model_type` `kolibri1` with
`AutoConfig` (the transformers 5.17 of the image has none, and the checkpoint
has no remote code) and registers `Kolibri1ForCausalLM`, so `vllm serve` and
`LLM(...)` find the model with no other setup. vLLM itself has no
`Kolibri1ForCausalLM`. `pip uninstall vllm-neuron-contrib-kolibri1` removes
both registrations.

The tested configuration is tensor parallelism 16 with expert parallelism 16
at LNC 2 on one `trn2.48xlarge`: 16 of the 64 logical NeuronCores, each with
24 GiB of HBM. Each rank holds 3 Q heads, one KV head (4 ranks share each KV
head), 24 of the 384 routed experts and about 9.4 GiB of BF16 weights. The
default of vLLM Neuron 0.32.0.1.3.0 is LNC 1, with 12 GiB per rank; the
commands set LNC 2 with the top-level `"logical_nc_config": 2` key of
`--additional-config`.

### Serve with the OpenAI-compatible server

The first start compiles the 50-layer prefill and decode graphs, which takes
longer than the default timeouts of vLLM and the Neuron compiler. The
integration test uses these values unless they are already set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
```

```bash
vllm serve Aleph-Alpha/Kolibri-1 \
    --revision 59859a13334b0de9ba328799db7ea49f5161f460 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --enable-expert-parallel \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --hf-overrides '{"quantization_config": {}}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

`--host 127.0.0.1` keeps the server local to the host; it listens on port
8000. The model-specific flags:

- `--hf-overrides '{"quantization_config": {}}'` is required. The checkpoint
  declares `quant_method` `fp8`, and without the override vLLM sets up its
  FP8 quantization method, which the Neuron platform rejects
  (`fp8 quantization is currently not supported in neuron`). The model
  converts the FP8 weights to BF16 at load time and reads the block size
  from the config class, so the override loses nothing.
- `--tensor-parallel-size 16 --enable-expert-parallel` with
  `"logical_nc_config": 2`: the experts are split over the 16 TP ranks
  (EP 16). Without expert parallelism each rank would hold all 384 experts.
  The factory refuses data parallelism.
- `--max-num-batched-tokens 2048` equals the model length, so every prompt
  prefills in one step. The factory refuses a smaller value, segmented
  prefill and prefix caching, because the prefill attention sees only the
  tokens of its step. The two bucket lists compile one prefill graph (2,048
  tokens) and one decode graph (4 sequences).
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the default branch, so
  to serve the weights of the pinned revision after the default branch moves,
  download that revision and pass its local directory as the model.
- `--no-async-scheduling` and `all_greedy` match the integration test; with
  `all_greedy` every request samples greedily.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Aleph-Alpha/Kolibri-1",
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
    model="Aleph-Alpha/Kolibri-1",
    revision="59859a13334b0de9ba328799db7ea49f5161f460",
    dtype="bfloat16",
    tensor_parallel_size=16,
    enable_expert_parallel=True,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    hf_overrides={"quantization_config": {}},
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package, call its
`register_hf_config()` (`src/hf_config.py`) and
`ModelRegistry.register_model("Kolibri1ForCausalLM", Kolibri1ForCausalLM)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). That registration reaches vLLM's
engine-core and worker processes only through the default `fork` start
method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True`; `test/unit/test_kolibri1_tiny_e2e.py` shows a complete
CPU-mode configuration.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | TP 16 + EP 16, LNC 2: device results pending | Not tested |

The code in this folder has run on 0.32.0.1.3.0 only; everything outside the
tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/Aleph-Alpha/Kolibri-1/tree/59859a13334b0de9ba328799db7ea49f5161f460>
  at revision `59859a13334b0de9ba328799db7ea49f5161f460`, the revision that
  the tests and the commands above pin (block FP8 with BF16 router, norms,
  embedding and LM head, 32 safetensors files, about 79 GB, Apache 2.0).

Other checkpoints with the `kolibri1` model type are untested. The config
(`src/config.py`), the factory (`src/factory.py`) and the model
(`src/model.py`) raise a `ValueError` for a quantization method other than
block FP8, a 2-D block size that is missing, a `neuron_config.quantization`
other than `bf16`, a non-BF16 `--kv-cache-dtype`, a dtype other than BF16,
attention bias, tied embeddings, a `hidden_act` other than `silu`, a RoPE
type other than `default`, unknown or wrong-length `layer_types`, prefix
caching, a `max_num_batched_tokens` below `max_model_len`, segmented prefill,
data parallelism and speculative decoding. The model refuses a TP size that
is not a multiple of the 4 KV heads, or that does not divide the 48 Q heads,
the 512 rows of the shared expert or the vocabulary, which leaves TP 4, 8
and 16, and an EP degree other than the TP size.

## Testing

The integration test serves the model through vLLM on Neuron at TP 16 with
EP 16 and LNC 2 on one `trn2.48xlarge` and validates its per-token logits
against an independent CPU reference. It reads the checkpoint from
`KOLIBRI1_CHECKPOINT_DIR` (a local snapshot of the pinned revision), or
downloads the pinned revision from the Hub (about 79 GB).

```bash
KOLIBRI1_CHECKPOINT_DIR=/path/to/Kolibri-1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/kolibri1/test/integration/test_model.py \
    -v -s --timeout=21600 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]`: batch 1 and batch 4 (each prompt in all 4
rows) at a 2,048-token model length, with three prompts: `"The color of the
sky is"`, `"A short summary of the history of the printing press:"`, and a
long prompt of 960 to 1,088 tokens built in the test file (a weather station
log with a question about its first entries). The long prompt crosses the
513-token window of the sliding-window layers in prefill and in every decode
step, and its answer is reachable only through the full-attention layers.

The test decodes 16 greedy tokens per prompt and compares the raw logits with
FP32 and BF16 passes of `test/reference_model.py` on the host CPU through
`multi_prompt_logit_validation`, with the template's BF16 tolerance map
(top-K bounds 0.03, 0.05, 0.08 and 0.09 for K=5, 50, 1000 and all; argmax
bound 1e-5). The transformers 5.17 of the image has no Kolibri 1 class, so
the reference is an independent torch transcription of the Hugging Face
modeling code; it reads the FP8 checkpoint, dequantizes each weight in
float32 and computes the LM head in float32 (the `head_dtype` of the config).
It holds about 10 GB of dense weights and reads the selected experts from
the checkpoint files in each step. The test asserts `result.passed`: every
prompt passes the two-way check, or the aggregate σ-ratio is at most 1.0, or
the aggregate Bhattacharyya check passes.

The test registers the config class and the factory itself, so it needs no
`pip install`. vLLM's engine-core and worker processes inherit that
registration only through the default `fork` start method, so the test stops
early when `VLLM_WORKER_MULTIPROC_METHOD` names another method. Collect one
contrib model folder per pytest invocation, or pass `--import-mode=importlib`.
`--timeout` comes from the `pytest-timeout` plugin.

### Unit tests (CPU mode)

No Neuron hardware and no weight download are needed. The tests build a tiny
random-weight checkpoint in the published block FP8 layout in a temporary
directory:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/kolibri1/test/unit -v --timeout=1800
```

- `test_kolibri1_config.py` (10 tests): the plugin entry point, the config
  class and the vLLM model protocol; the config parse of the published
  `config.json` (also through `AutoConfig` and after the
  `quantization_config` override); vLLM's `ModelConfig` with and without the
  override; the factory, engine and TP-size guards; the weight map at TP 16
  with EP 16 against the 116,303 keys of the published checkpoint; the
  dequantized TP 16 shards of the loaders, with the KV head replication and
  the expert stacking; the block FP8 view against a full dequantization; and
  the router's biased top-6 selection and weights against the reference
  router, with and without `norm_topk_prob` (2 tests).
- `test_kolibri1_tiny_e2e.py` (2 tests): the full vLLM pipeline at TP 4 with
  EP 4 on the tiny checkpoint: the `quantization_config` override, load with
  the FP8 conversion, prefill, 8 decode steps past the 16-token window,
  on-device greedy sampling, and the raw logits of the full vocabulary
  against the reference with teacher forcing; and the reference's KV-cache
  decode against one full forward pass. The router bias of the tiny
  checkpoint selects the same 4 experts for every token with a wide gap, so a
  rounding difference cannot flip the selection; the router weights still
  depend on the token.

`test/_local_src.py` loads `src/` by file location (module name
`contrib_kolibri1_src`) and the test helpers under unique names, so the tests
need neither the repository root on `sys.path` nor the install.
`test/kolibri1_test_utils.py` holds the pinned revision, the published
config, the tiny checkpoint writer and the FP8 helpers;
`test/reference_model.py` is the reference; `test/conftest.py` shuts down the
plugin's `MPExecutor` worker pool at the end of the session. There is no
`test/module/`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 16 (EP 16) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` | Device results pending (CPU container: 12 passed, 0 failed) |
| `test_model_accuracy[1-2048]` | TP 16, EP 16, LNC 2, batch 1, model length 2,048, 3 prompts × 16 greedy tokens | Device results pending |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | Device results pending |
| `vllm serve` smoke | The serve command under Usage | Device results pending |
| `vllm serve` long-prompt smoke | The same server: a prompt of about 1,470 tokens, `max_tokens` 512, `temperature` 0, `ignore_eos` | Device results pending |

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending. `/v1/completions`, `temperature` 0, `max_tokens` 32,
one request per raw prompt (`The capital of France is`, `1, 2, 3, 4, 5,` and
`def fibonacci(n):`); the first 60 characters of each output.

### Exceptions

- **Text only.** The checkpoint is a text model; no multimodal input.
- **Parallelism and hardware.** Only TP 16 with EP 16 at LNC 2 on Trn2 runs on
  device. Other TP sizes (TP 4 with EP 4 only in the CPU tests), TP without
  expert parallelism, data parallelism, LNC 1, multi-node, Trn3 and other
  vLLM Neuron versions are untested.
- **Context length.** Logits are validated on prompts of up to 1,088 tokens
  (1,104 positions with the 16 generated tokens) at a 2,048-token
  `max_model_len`, and the long-prompt serve smoke checks only token counts.
  Other model lengths (the config allows 262,144) are untested.
- **Prefill and caching.** Every run prefills each prompt in one step;
  chunked and segmented prefill and prefix caching are refused.
- **Features.** Block FP8 weights converted to BF16 at load, a BF16 KV cache;
  no FP8 compute, no FP8 KV cache, no LoRA. A BF16 checkpoint without a
  `quantization_config` is untested. Speculative decoding is refused;
  non-greedy sampling and async scheduling are untested.
- **No dataset evaluation and no performance figures.** Batch sizes other
  than 1 and 4, the chat template, the tool and reasoning parsers, and the
  offline `LLM(...)` example as written are untested.
