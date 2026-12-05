# GraniteMoeHybrid (Granite 4.0 Tiny Preview)

Serve [granite-4.0-tiny-preview](https://huggingface.co/ibm-granite/granite-4.0-tiny-preview)
(`GraniteMoeHybridForCausalLM`) with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, in BF16 with tensor parallelism. GraniteMoeHybrid is a
hybrid decoder: 36 of its 40 layers have a Mamba-2 mixer and 4 have a NoPE
grouped-query attention mixer, and every layer has a top-6 mixture of 62
experts and a shared MLP. The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the recurrent
state, the kernels and the feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/granitemoehybrid
```

The install adds a `vllm.general_plugins` entry point that registers
`GraniteMoeHybridForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM ships its own
`GraniteMoeHybridForCausalLM`; while this folder is installed, the entry point
replaces vLLM's class for that architecture, and
`pip uninstall vllm-neuron-contrib-granitemoehybrid` removes the replacement.
This implementation differs from vLLM's class: it runs on Model Runner V2 with
one recurrent state page per request, keeps both Mamba states (conv and SSM)
in FP32, prefills each prompt in one step, and refuses prefix caching,
speculative decoding, segmented prefill and a TP degree other than 1 or 2.

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 2 at LNC 2 on one `trn2.48xlarge` (2 of
its 64 logical NeuronCores), a 2048-token model length, up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
vllm serve ibm-granite/granite-4.0-tiny-preview \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 4ec5f963443b2e15e9be82595289e96ff082e280 \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --block-size 1024 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the config and the tokenizer. The plugin's checkpoint
  loader downloads the safetensors files of a Hub id from its default branch;
  to pin the weights as well, pass the directory that
  `huggingface_hub.snapshot_download("ibm-granite/granite-4.0-tiny-preview", revision="4ec5f963443b2e15e9be82595289e96ff082e280")`
  returns as the model.
- `--dtype bfloat16` is required: the checkpoint config gives no dtype, and
  the factory refuses a serving dtype other than BF16.
- `"logical_nc_config": 2` sets LNC 2. The BF16 MoE kernels (`moe_block_tkg`
  in decode, `moe_cte` in prefill) run on two physical cores; at LNC 1 the
  plugin runs their fallback paths. vLLM Neuron 0.32 defaults to LNC 1.
- `--block-size 1024` is required. Model Runner V2 makes the attention block
  the smallest multiple of the requested block whose page holds one Mamba
  state page (789 tokens at TP 2), so 1024 gives a 1,024-token block. The
  decode attention kernel needs a decode context (block-table width times
  block size) that is a multiple of 256 tokens at LNC 2. The default request
  gives an 800-token block and, at a 2,048-token model length, a 2,400-token
  context, which the model refuses when it compiles the decode graph.
- `--no-enable-prefix-caching` is required: the factory refuses prefix
  caching.
- `--max-num-batched-tokens` equals the model length, so every prompt is
  prefilled in one step; the factory refuses a smaller value.
- The two bucket lists compile one prefill graph (2048 tokens; shorter
  prompts are padded to it) and one decode graph (batch 4).
- `all_greedy` selects greedy on-device sampling, which the tests use.
- The first start compiles the Neuron graphs. The two environment variables
  raise vLLM's engine startup timeout and the per-graph compile timeout (600 s
  each by default) for a cold compile.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "ibm-granite/granite-4.0-tiny-preview",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/granitemoehybrid),
# the plugin entry point registers GraniteMoeHybridForCausalLM in every vLLM
# process.
llm = LLM(
    model="ibm-granite/granite-4.0-tiny-preview",
    revision="4ec5f963443b2e15e9be82595289e96ff082e280",
    dtype="bfloat16",
    tensor_parallel_size=2,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    block_size=1024,
    enable_prefix_caching=False,
    async_scheduling=False,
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

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("GraniteMoeHybridForCausalLM", GraniteMoeHybridForCausalLM)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). That registration reaches vLLM's
engine-core and worker processes only through the default `fork` start method;
with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` (see
`test/unit/test_tiny_e2e.py`). `vllm_neuron/envs.py` lists the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 2, LNC 2) | Not tested |

The code in this folder has run on 0.32.0.1.3.0 only, in the Neuron Deep
Learning Container named under Usage: vLLM 0.32.0, transformers 5.17.0, torch
2.13.0, Python 3.14. Everything outside the tested cell is untested, not
known-broken.

## Example Checkpoints

- <https://huggingface.co/ibm-granite/granite-4.0-tiny-preview> at revision
  `4ec5f963443b2e15e9be82595289e96ff082e280`, the revision the tests pin. The
  checkpoint is licensed Apache-2.0.

No other `GraniteMoeHybridForCausalLM` checkpoint was run. The factory refuses
a checkpoint dtype other than BF16, layer types other than `mamba` and
`attention` (or a model without both), RoPE attention, an attention bias, more
than one Mamba B/C group, a Mamba projection bias, a Mamba conv without bias,
a `time_step_limit` other than the default, an activation other than SiLU, a
model without MoE layers, a `quantization_config` and a `neuron_config`
quantization other than `bf16`. It also refuses a serving dtype other than
BF16, a KV cache dtype other than BF16, prefix caching, speculative decoding,
segmented prefill and a `--max-num-batched-tokens` below `--max-model-len`.
When it compiles the decode graph, the model refuses a decode context that is
not a multiple of 128 tokens per logical core (see `--block-size` under
Usage).
The model refuses a TP degree that does not divide its head, expert and
vocabulary sizes or that leaves one KV head on a rank: of TP 1, 2, 4 and 8,
only TP 1 and TP 2 build the pinned checkpoint.

## Testing

### Integration test

The integration test reads the checkpoint from
`GRANITE_4_TINY_PREVIEW_CHECKPOINT` (a local directory with the pinned
revision), or downloads the JSON and safetensors files of the pinned revision
from the HuggingFace Hub (about 13.3 GB). It serves the model through vLLM on
Neuron at TP 2 and LNC 2 on one `trn2.48xlarge`, batch 1 and batch 4 at a
2048-token model length, and validates the raw logits of 16 decoded tokens for
each of two short prompts against a HuggingFace reference
(`multi_prompt_logit_validation`, FP32 and BF16 HF against Neuron) with the
template's BF16 tolerance map. Batch 4 runs four copies of each prompt. Each
prompt is prefilled in one step. The test asserts `result.passed`: every
prompt passes the two-way check, or the aggregate three-way score passes.
Longer prompts, up to the 2,048-token model length, are untested for
accuracy.

```bash
GRANITE_4_TINY_PREVIEW_CHECKPOINT=/data/granite-4.0-tiny-preview \
VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    pytest contrib/models/granitemoehybrid/test/integration/test_model.py \
    -v -s --timeout=7200
```

The test registers the factory itself (it does not need the `pip install`).
The registration reaches the engine processes through the `fork` start
method, so the test fails if `VLLM_WORKER_MULTIPROC_METHOD` selects another
one.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/granitemoehybrid/test/unit -v
```

- `test_loading.py`: the entry point and the `ModelRegistry` entry; the config
  parse of the pinned `config.json`, directly and through the transformers
  config class; the factory refusals of the checkpoint config and of the
  engine settings; the model built on the meta device at TP 1 and 2, and
  refused at TP 3, 4 and 8; the K/V cache and recurrent state declaration,
  the state page of the class hook and the binding; the checkpoint mappings
  and the TP 2 shards of every loader; a TP 2 CPU `load_weights` of a tiny
  random-weight checkpoint in two worker processes; and the pinned revision.
- `test_components.py`: the SSD scan against a token-by-token recurrence, the
  causal conv against `conv1d`, the conv and SSD scan NKI kernels in the NKI
  simulator against the torch paths, the Mamba-2 mixer against the
  transformers mixer over a padded prefill and three decode steps through
  recurrent state pages, the MoE block with the shared MLP against the
  transformers modules in prefill and in decode, the attention K/V write
  with pad slots, and the decode context check.
- `test_tiny_e2e.py`: a tiny random-weight checkpoint through `LLM(...)` at
  TP 2 and LNC 2 on Model Runner V2, with a requested 128-token block: one
  prompt, and two prompts in one decode batch, through the NKI kernels in the
  simulator and through the torch fallbacks.
  The raw logits of every vocabulary id are checked against FP32 and BF16
  transformers references.

This folder has no module tests.

### Test layout

Every test reaches the implementation through `test/_local_src.py`, which
loads `src/` by file location under the module name
`contrib_granitemoehybrid_src`, so no test needs the repository root on
`sys.path` or the folder installed. `test/granitemoehybrid_test_utils.py`
holds the shared helpers. `test/conftest.py` puts `test/` on `sys.path`,
registers the `integration` marker, and shuts down the plugin's `MPExecutor`
worker pool when the session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default `prepend` import mode gives
those files the same module name.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-05)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 2 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `ibm-granite/granite-4.0-tiny-preview` at the pinned revision
`4ec5f963443b2e15e9be82595289e96ff082e280`. The integration test and the
server also ran with `NEURON_LOGICAL_NC_CONFIG=2` in the environment. After
the weights load, each of the 2 ranks uses 6.31 GiB of its 24 GiB of HBM.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU, the default (`neuron_native`) backend | 56 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 2, LNC 2, BF16, batch 1, model length 2,048, 1,024-token KV blocks, one 2,048-token prefill bucket, 2 prompts (6 and 11 tokens) × 16 greedy tokens | PASSED in 403.9 s (with the graph compile), on the per-prompt two-way check (2/2 prompts) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED in 444.4 s (with the graph compile), on the per-prompt two-way check (2/2 prompts) |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,448-token prompt (a synthetic ledger of 39 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,448 prompt tokens, 512 completion tokens (1,960 of the 2,048 positions), `finish_reason` `length`, 20.8 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0197 at token 13 | 0.0322 at token 4 | 0.0386 at token 4 | 0.0466 at token 4 | 0.0000 (no divergence) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0227 at token 7 | 0.0325 at token 15 | 0.0500 at token 1 | 0.0601 at token 1 | 0.0000 (no divergence) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0203 at token 2 | 0.0275 at token 4 | 0.0402 at token 4 | 0.0514 at token 4 | 0.0000 (no divergence) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0243 at token 4 | 0.0364 at token 1 | 0.0643 at token 1 | 0.0643 at token 1 | 0.0000 (no divergence) |

Tokens are generated tokens (0 is the first). All 4 batch rows of `[4-2048]`
give the same values (64 tokens per prompt, 4 × 16). Both cases passed on the
per-prompt two-way check, with both prompts within every bound. The aggregate
`agg_sigma_ratio` is 0.9116 (`[1-2048]`) and 0.9189 (`[4-2048]`) against 1.0,
`agg_bc` failed in both, and `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2
in both; the test asserts only `result.passed`.

Error against the FP32 reference, max over the 16 generated tokens of batch
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0542 (token 4) | 0.0335 (token 13) | 0.62x | 0.0553 (token 13) | 0.0542 (token 13) | 0.98x |
| `[1-2048]` | 2/2 | 0.0866 (token 1) | 0.0733 (token 1) | 0.85x | 0.1327 (token 15) | 0.1052 (token 15) | 0.79x |
| `[4-2048]` | 1/2 | 0.0542 (token 4) | 0.0289 (token 4) | 0.53x | 0.0553 (token 13) | 0.0451 (token 6) | 0.82x |
| `[4-2048]` | 2/2 | 0.0866 (token 1) | 0.0662 (token 1) | 0.76x | 0.1327 (token 15) | 0.1163 (token 15) | 0.88x |

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris.\n\nThe capital of France is Paris.\n\nThe capital of Fra'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output, 32 characters) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return 0\n    elif n == 1:\n        re'` |

The first completion repeats the prompt and its answer until the 32 tokens
run out. The long-prompt completion starts
`' The ledger provides a comprehensive overview of trade activ'` and goes on
with a depot-by-depot summary of the records. The serve outputs are not
checked against a reference.

### Exceptions

- **Not tested on device:** TP 1 (CPU unit tests only), LNC 1, LNC 2 set
  through `"logical_nc_config"` alone (without `NEURON_LOGICAL_NC_CONFIG=2`),
  multi-node, Trn3 and vLLM Neuron versions other than 0.32.0.1.3.0.
- **Context length:** logit accuracy is validated up to 27 positions (11 +
  16) only. The long-prompt smoke reaches 1,960 positions with no reference
  check; logit accuracy at longer contexts under the 2,048-token model length
  is untested. Other model lengths are untested; the checkpoint config allows
  131,072 positions.
- **Not tested:** logit-test batch sizes other than 1 and 4, non-greedy
  sampling, checkpoints other than `ibm-granite/granite-4.0-tiny-preview` at
  the pinned revision, and the offline `LLM(...)` example as written.
- **Not supported:** prefix caching, speculative decoding, chunked and
  segmented prefill, quantization, the FP8 KV cache, prompt embeddings (all
  refused), LoRA and data parallelism.
- **No dataset evaluation (accuracy-benchmark score) and no performance
  figures.**
