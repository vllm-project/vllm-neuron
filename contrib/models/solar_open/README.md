# Contrib Model: Solar-Open-100B (Text, MoE)

[Solar-Open-100B](https://huggingface.co/upstage/Solar-Open-100B) is a sparse
mixture-of-experts decoder-only language model with 102.65B parameters: 48
layers, hidden size 4096, grouped-query attention with 64 query heads and 8 KV
heads (head dimension 128) and YaRN RoPE, and in every layer a MoE block of 128
SiLU-gated routed experts (top-8, sigmoid router with a selection bias) plus
one shared expert. The vocabulary has 196608 ids and an untied LM head. This
folder serves it (architecture `SolarOpenForCausalLM`, `model_type:
solar_open`) with vLLM on AWS Trainium2 through the `vllm-neuron` plugin, in
BF16 with tensor parallelism and expert parallelism on one `trn2.48xlarge`.
The implementation is in `src/`, and [src/README.md](src/README.md) describes
the architecture, the parallel layout, the kernel paths and the per-feature
status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

The checkpoint is released under the Upstage Solar License
(`license: other`, `license_name: upstage-solar-license` on the model card).
The license adopts the Apache License 2.0 and adds conditions for a derivative
AI model in its Section 4(e): the name of the model must begin with "Solar",
its documentation must show "Built with Solar", and a copy of the license must
ship with it. Read the license before you use or redistribute the weights.
The code in this folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/solar_open
```

The install adds a `vllm.general_plugins` entry point (`solar_open_neuron`,
in `src/plugin.py`) that registers `SolarOpenForCausalLM` in every vLLM
process (the front end, the engine core and each Neuron worker), so `vllm
serve` and `LLM(...)` with tensor parallelism find it with no other setup.
vLLM 0.32.0 has no class for this architecture, so the install adds it.
`pip uninstall vllm-neuron-contrib-solar-open` removes the registration.

### Serve with the OpenAI-compatible server

The configuration below is the batch-4 configuration of the integration test:
one trn2.48xlarge node, TP 32 at LNC 2 (32 of the 64 logical NeuronCores, that
is 64 of the 128 physical NeuronCores, 24 GiB of HBM per rank) with expert
parallelism over the same 32 ranks (4 complete experts per rank), a 2048-token
model length, each prompt prefilled in one step, and up to 4 sequences. The
first start compiles the 48-layer graphs, which can take longer than the
default engine-start (600 s) and per-graph compile (600 s) timeouts, so raise
them:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=10800
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600

vllm serve upstage/Solar-Open-100B \
    --revision 1f591439b14055004d1a5d1a975608953a022fea \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 32 \
    --enable-expert-parallel \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

What each model-specific argument does:

- `"logical_nc_config": 2` sets LNC 2. vLLM Neuron 0.32.0.1.3.0 uses LNC 1 by
  default. The blockwise prefill MoE kernel needs 2 physical NeuronCores, and
  at LNC 1 it runs its PyTorch fallback, which the tests do not run. Setting
  `NEURON_LOGICAL_NC_CONFIG=2` in the environment has the same effect.
- `--enable-expert-parallel` is required: the model holds complete experts
  with an EP degree equal to the TP size, and raises an error without it.
- `--max-num-batched-tokens 2048` equal to `--max-model-len` makes each prompt
  prefill in one step, and the plugin then leaves segmented prefill off. The
  factory refuses a smaller step budget while segmented prefill is off,
  because a second prefill step of the same prompt would not attend to the
  earlier tokens (see [src/README.md](src/README.md)).
- `--no-enable-prefix-caching` is required with this step budget: prefix
  caching needs segmented prefill.
- `num_batched_tokens_buckets` and `num_seqs_buckets` compile one prefill
  graph (2048 tokens) and one decode graph (4 sequences). A shorter prompt
  pads to the 2048-token prefill graph.
- Prefill is sequence-parallel, so the prefill bucket must be a multiple of
  the TP size larger than it. 2048 is 64 × 32.

The 2048-token model length is the tested one. The logit test validates two
short one-sentence prompts, and the long-prompt serve smoke sends one prompt
of at most 1472 tokens and generates 512 tokens (see "Validation report").
Longer prompts are untested. The checkpoint config has 131072 positions, and
every model length above 2048 is untested.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "upstage/Solar-Open-100B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the three timeouts above in the environment for the first, compiling run):

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="upstage/Solar-Open-100B",
    revision="1f591439b14055004d1a5d1a975608953a022fea",
    tensor_parallel_size=32,
    enable_expert_parallel=True,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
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
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, register the factory from your own script before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)), as
`test/integration/test_model.py` does:

```python
from vllm import ModelRegistry

# Your copy of contrib/models/solar_open/src/, under whatever name you gave it.
from your_package.factory import SolarOpenForCausalLM

ModelRegistry.register_model("SolarOpenForCausalLM", SolarOpenForCausalLM)
```

That registration reaches vLLM's engine-core and worker processes only because
the offline path starts them with the `fork` start method, the default for a
Python script. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a child re-imports
from scratch and does not find the architecture. Use the package install in
that case, and for `vllm serve`.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md)
for the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2                   | Device results pending (TP 32, LNC 2, one trn2.48xlarge) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/upstage/Solar-Open-100B>, revision
  `1f591439b14055004d1a5d1a975608953a022fea`, the revision that the tests pin.

No other `SolarOpenForCausalLM` checkpoint was tested. A checkpoint with a
different head count, expert count or hidden size changes the parallel layout
(the query heads and the 128 experts must divide by the TP size). The factory
rejects a non-BF16 or quantized checkpoint, group-limited routing (`n_group`
or `topk_group` other than 1), dense layers (`first_k_dense_replace` other than
0), tied embeddings, partial RoPE, an attention bias, a `hidden_act` other than
`silu`, a RoPE type other than `default` or `yarn`, and an FP8 KV cache.

## Testing

The integration test reads the checkpoint from `SOLAR_OPEN_CHECKPOINT_DIR`, a
local copy of the pinned revision. Without it, the test downloads the pinned
revision (about 205 GB) from the HuggingFace hub. The unit tests build tiny
random-weight checkpoints and download nothing.

The integration test serves the model through vLLM on Neuron at single-node
TP 32 with expert parallelism and LNC 2, with the offline `LLM(...)` API, in
the configuration of the serve example above (with `max_num_seqs` equal to the
batch size): a 2048-token model length, one-step prefill (one 2048-token
prefill graph), BF16 and on-device greedy sampling. The two prompts are
defined in the test file: the one-sentence prompts "The Amazon rainforest is
the largest tropical rainforest in the world, ..." and "The human genome
contains approximately three billion base pairs of DNA, ...". The test
validates the raw logits of 16 decoded tokens per prompt against a
HuggingFace reference (FP32 baseline and BF16 teacher-forced pass), at batch
1 and batch 4 (four copies of each prompt), cases `[1-2048]` and `[4-2048]`.
The tolerance map is the bf16 dense-golden map of the template (argmax bound
1e-5; top-5 0.03, top-50 0.05, top-1000 0.08, all 0.09). The test asserts
`result.passed`, which is true when every prompt passes the two-way check
against the tolerance map, or when the aggregate sigma-ratio is at most 1.0,
or when the aggregate Bhattacharyya check passes. It needs 32 logical
NeuronCores at LNC 2:

```bash
SOLAR_OPEN_CHECKPOINT_DIR=/path/to/Solar-Open-100B \
NEURON_LOGICAL_NC_CONFIG=2 \
    pytest contrib/models/solar_open/test/integration/test_model.py \
    -v -s --timeout=21600
```

A first run computes the HuggingFace references on the host CPU: the FP32
model (about 410 GB of host memory) and then the BF16 model, one at a time.
The run then compiles the TP 32 graphs for each case. The test sets
`VLLM_ENGINE_READY_TIMEOUT_S=10800`,
`NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600` and
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600` unless they are already set. The
golden cache directory is `VLLM_NEURON_GOLDEN_CACHE_DIR`.

The test packs the vLLM logits with its own `_greedy_generate_fn` instead of
the plugin's `create_offline_vllm_generate_fn`. It sets `ignore_eos`, because
the HF reference always decodes 16 tokens and the checkpoint's generation
config stops at three end ids, and it gives every logits row the 196608-id
width of the reference. The comparison and the tolerance map are the plugin's.

### Unit tests (CPU mode)

No Neuron hardware and no download are needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/solar_open/test/unit/ -v --timeout=1800
```

- `test_loading.py` (7 tests): the registration contract (architecture
  string, the plugin entry point in `pyproject.toml`, vLLM's model protocol),
  the config parse of the pinned `config.json`, the factory checks, the
  prefill step-budget check, the weight mapping of the 48-layer, 128-expert
  model at TP 32 / EP 32 against a fingerprint of every tensor name in the
  pinned checkpoint index (18963 names), the expert loader layout, and a TP 2
  / EP 2 load of a tiny random-weight checkpoint through `load_weights`
  against slices that the test takes from the checkpoint.
- `test_components.py` (4 tests): the YaRN RoPE tables against transformers
  up to 131072 positions, the RoPE build on the meta device, the sigmoid
  router with the selection bias against the transformers
  `SolarOpenTopkRouter`, and the prefill KV write with padding slots (-1).
- `test_tiny_model.py` (2 tests): the whole model of `src/` on 2 ranks with EP
  2 (load, paged KV cache, prefill and 3 decode steps through the model's own
  forward) on a 2-layer random-weight checkpoint with 2 query heads, 1 KV head
  and 4 experts per rank, as the real model has at TP 32. It compares the
  logits of every prompt token and of each decode step three-way with the
  transformers `SolarOpenForCausalLM`, for one-step prefill of a 160-token
  prompt (a 256-token bucket) and for segmented prefill in two 128-token
  chunks.

On vLLM Neuron 0.32.0.1.3.0 (CPU mode, in the
`pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`
image): 13 passed, 0 failed.

In CPU mode (without `NKI_SIMULATOR=1`) every NKI op runs its PyTorch
fallback, so the unit tests check the model code and the layouts, not the NKI
kernels.

All test modules reach the implementation through `test/_local_src.py`, which
loads `src/` by file location under the unique module name
`contrib_solar_open_src`, so the folder keeps working when it is copied into an
application. Each test module loads `_local_src.py` by file location too, under
a name prefixed for this model. `test/solar_open_test_utils.py` holds the
pinned checkpoint metadata and the tiny-checkpoint helpers, and
`test/conftest.py` shuts down the plugin's `MPExecutor` worker pool at the end
of the session. Every contrib folder has a `test/integration/test_model.py`,
so collect one model folder per pytest invocation, or pass
`--import-mode=importlib`.

### Optional: module tests

This folder has no `test/module/` tests. The component checks against
transformers run in CPU mode in `test/unit/test_components.py` and
`test/unit/test_tiny_model.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending. The device run covers the CPU unit tests, the two
integration cases `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]`, and, with the serve command above, a `vllm
serve` smoke (`/v1/completions`, `temperature` 0, `max_tokens` 32, the prompts
`The capital of France is`, `1, 2, 3, 4, 5,` and `def fibonacci(n):`) and a
long-prompt serve smoke (one prompt of 1280 to 1472 tokens, 512 generated
tokens, no logit check).

### Exceptions

- Tensor-parallel degrees other than 32, LNC 1, and more than one node.
- Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- Model lengths other than 2048, including the YaRN range past
  `original_max_position_embeddings` (65536) up to the 131072 positions of the
  config.
- Logit validation of prompts longer than the two short prompts of the test.
  The long-prompt serve smoke checks only that a prompt of at most 1472 tokens
  and 512 generated tokens complete.
- Batch sizes other than 1 and 4 on device.
- Segmented (chunked) prefill on device; CPU mode covers it with a tiny model.
- Prefix caching (it needs segmented prefill).
- Quantization and the FP8 KV cache (the factory rejects both).
- LoRA and speculative decoding (neither is implemented).
- Non-greedy on-device sampling.
- Logits beyond the first 16 generated tokens of each prompt, and dataset
  evaluation.
- Checkpoints other than `upstage/Solar-Open-100B` at the pinned revision.
