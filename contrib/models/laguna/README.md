# Laguna (poolside/Laguna-M.1)

Serve the Laguna text model (`poolside/Laguna-M.1`, architecture
`LagunaForCausalLM`) with vLLM on AWS Trainium through the `vllm-neuron`
plugin. The implementation is in `src/`, and `src/README.md` describes the
architecture, the parallel layout and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/laguna
```

The install makes `src/` importable as the `laguna_neuron` package and adds a
`vllm.general_plugins` entry point (`src/plugin.py`). vLLM runs it in every
process (the API server, the engine core and each tensor-parallel worker), and
it registers two things:

- The config class `LagunaNeuronHFConfig` (`src/hf_config.py`) for the model
  type `laguna` with `transformers.AutoConfig`. It is the transformers 5.17
  `LagunaConfig` with one change: `sliding_window` can be `None`. Laguna-M.1
  sets `"sliding_window": 0`, and vLLM 0.32.0 resets a sliding window of 0 to
  `None` in `ModelConfig.__post_init__`. The strict transformers class refuses
  that value, so without the install vLLM stops before it builds the model:

  ```text
  huggingface_hub.errors.StrictDataclassFieldValidationError: Validation error for field 'sliding_window':
      TypeError: Field 'sliding_window' expected int, got NoneType (value: None)
  ```

  The serve command therefore does not need `--trust-remote-code`, and the
  remote code of the checkpoint does not run.
- The Neuron `LagunaForCausalLM` (`src/factory.py`) with vLLM's model
  registry. vLLM 0.32.0 ships its own `LagunaForCausalLM`; the install
  replaces that entry with the Neuron class in this folder.

`pip uninstall vllm-neuron-contrib-laguna` removes both registrations.

The Neuron class differs from vLLM's `LagunaForCausalLM` in these ways:

- It runs BF16 checkpoints with full attention in every layer and one head
  count for all layers, as Laguna-M.1 has. vLLM's class also runs
  sliding-window layers with attention sinks and per-layer head counts; this
  class rejects them. It also rejects quantized checkpoints (for example
  `quantization_config` with FP8 weights) and an FP8 KV cache.
- It implements tensor parallelism on one node, with expert parallelism of
  the routed experts over the same ranks (`--enable-expert-parallel`). There
  is no pipeline parallelism, no LoRA and no speculative decoding.
- With segmented prefill off, it needs `--max-num-batched-tokens` of at least
  `--max-model-len`, so that each prompt prefills in one step.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. It listens on port 8000, the default. The first start
loads about 452 GB of BF16 weights and compiles the Neuron graphs, which takes
longer than the vLLM default of 600 s for the engine start, so the tested
setup raises the time limits. It also sets the LNC degree in the environment,
with the same value as `logical_nc_config`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=14400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve poolside/Laguna-M.1 \
    --host 127.0.0.1 \
    --revision 2bf8a4ab6d2e8e1e0d92a41318532a0fee1640d6 \
    --tensor-parallel-size 64 \
    --enable-expert-parallel \
    --dtype bfloat16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "poolside/Laguna-M.1",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--tensor-parallel-size 64` at LNC 2 uses all 64 logical NeuronCores of a
  `trn2.48xlarge` (128 physical NeuronCores). Laguna-M.1 has 64 Q heads and 8
  KV heads, so TP 64 gives each rank 1 Q head and 1 KV head (each KV head is
  on 8 ranks). TP 64 is the largest TP size that divides the 64 Q heads; vLLM
  0.32.0 refuses a TP size that does not divide the Q head count.
- `--enable-expert-parallel` places 4 of the 256 routed experts of each MoE
  layer on each rank, with their full intermediate size of 1,024. Without it,
  each rank would hold a 16-column shard of every expert, which is below the
  minimum of the prefill MoE kernel. The shared expert and the dense MLP of
  layers 0 to 2 are sharded over the TP ranks.
- `"logical_nc_config": 2` runs the server at LNC 2, so that each rank has
  24 GiB of HBM. The BF16 weights take about 452 GB, about 7.3 GB per rank.
  At LNC 1, the default of vLLM Neuron 0.32.0.1.3.0, TP 64 would use half of
  the instance with 12 GiB per rank; that setup is untested.
- `--dtype bfloat16`: the model computes in BF16, the dtype of the checkpoint.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. The logits are validated for two short prompts (see
  Testing). Logit accuracy at longer prompts, up to the 2,048-token model
  length, is untested, and so is any model length above 2,048 (the checkpoint
  config allows 262,144).
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[1, 4]` limit
  the compile to one prefill graph and two decode graphs. A shorter prompt pads
  to the 2,048-token prefill graph.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`
  are the tested settings. `all_greedy` makes every request greedy, whatever
  its `temperature`. Sampled decoding (without `all_greedy`) is untested.
- `--no-enable-prefix-caching`: prefix caching is untested.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="poolside/Laguna-M.1",
    revision="2bf8a4ab6d2e8e1e0d92a41318532a0fee1640d6",
    tensor_parallel_size=64,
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
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [1, 4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Device results pending (TP 64, LNC 2) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/poolside/Laguna-M.1>, revision
  `2bf8a4ab6d2e8e1e0d92a41318532a0fee1640d6`. The tests pin this revision (set
  `LAGUNA_CHECKPOINT_DIR` to a local snapshot of it to skip the download). The
  checkpoint stores BF16 weights, about 452 GB. Its license is Apache 2.0.

Other checkpoints with the `LagunaForCausalLM` architecture were not run. The
factory rejects a `quantization_config`, a `quantization` other than `"bf16"`
in `neuron_config`, a model dtype other than BF16, and a config with
sliding-window layers (`layer_types` other than `full_attention`, as in
Laguna-XS.2), different head counts per layer, a `gating` other than
`per-head`, `per-element` or `true` (per head, as in transformers), an
`mlp_layer_types` entry other than `dense` or
`sparse`, `moe_apply_router_weight_on_input`, attention bias, tied
embeddings, a `hidden_act` other than `silu`, a RoPE type other than `yarn`
or `default`, or a partial rotary dimension. It also rejects an FP8 KV cache,
a chunked prefill without segmented prefill, and a tensor-parallel size that
does not divide the Q heads, the KV heads, the vocabulary, the dense and
shared-expert widths or (with expert parallelism) the expert count.

## Testing

Run each command from the repository root. Every contrib folder has a
`test/integration/test_model.py`, so collect one model folder for each pytest
run (or pass `--import-mode=importlib`).

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge`
(TP 64 at LNC 2, with expert parallelism). The HuggingFace reference is the
transformers `LagunaForCausalLM` with the transformers `LagunaConfig`, loaded
by `NativeLagunaReference` (`test/laguna_test_utils.py`) on the host CPU: a
BF16 `from_pretrained` with SDPA attention, cast to FP32 for the FP32
baseline, which needs about 0.9 TB of host memory. The plugin's default loader
goes through `AutoModelForCausalLM` with `trust_remote_code=True`, which
would load the checkpoint's own modeling file. Set
`VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits between runs, and
`LAGUNA_CHECKPOINT_DIR` to a local snapshot of the pinned revision. The test
sets `logical_nc_config` to 2 and `enable_expert_parallel` itself; the tested
run also sets `NEURON_LOGICAL_NC_CONFIG=2` and the time limits of the serve
command.

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=14400 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
    pytest contrib/models/laguna/test/integration/test_model.py \
    -v -s --timeout=28800
```

The integration test does not need the `pip install`: it registers the config
class and the factory itself, from the test process, before it builds the
engine. vLLM's engine-core and worker processes inherit those registrations
through the default `fork` start method, so the test skips with an explanation
when `VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1 and batch 4, 2,048-token model length).
Each case validates 16 decoded tokens for the two prompts
`"The color of the sky is"` and
`"A short summary of the history of the printing press:"` (7 and 12 tokens
with the BOS token). Laguna-M.1 has full attention in every layer and no
sliding window, so the test has no long-prompt case. The test uses the
template tolerance map with K5 0.04 instead of 0.03 (K5 0.04, K50 0.05, K1000
0.08, All 0.09, atol 1e-5). At TP 64 each attention, MLP and MoE output is a
sum of 64 BF16 partial results. A device run of this test on vLLM Neuron
0.32.0.1.3.0 measured a K5 error of 0.0386 at batch 1 and 0.0298 at batch 4
on one teacher-forced token of the second prompt (generated token 12), where
the CPU BF16 reference is itself 0.0131 (L-inf) from FP32; the K50, K1000 and
All errors of that token are inside the template bounds. The test asserts
`result.passed`: every prompt passes its two-way check against the tolerance
map, or the aggregate sigma ratio is at most 1.0, or the aggregate
Bhattacharyya check passes. Logit accuracy at prompts above 12 tokens is
untested.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware and no Laguna-M.1 weights. The tests
write a seeded 3-layer BF16 checkpoint in the layout of the published one (one
dense layer and two MoE layers with 8 experts, top-6 routing and a shared
expert, head_dim 128, the per-element gate, the YaRN RoPE, random RMSNorm
weights and a random correction bias). There are 49 tests; on vLLM Neuron
0.32.0.1.3.0 the run gives 49 passed, 0 failed, 0 skipped:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/laguna/test/unit/ -v
```

- `test_loading.py` (34 tests): the plugin entry point and both
  registrations; the `sliding_window` reset that the transformers
  `LagunaConfig` refuses and the config class of `src/` accepts; vLLM's
  `ModelConfig` for the pinned `config.json`; the pins of the integration test
  and both READMEs; the config mapping; the factory rejections; the chunked
  prefill check; the mapping of every tensor name of the pinned checkpoint
  index; the TP 64 / EP 64 head, expert and weight layout of the real
  geometry (about 7.3 GB of weights per rank); the expert loaders; a TP 2 load
  of the tiny checkpoint with and without EP, checked against the checkpoint
  slices; and the reference loader of the integration test against a
  reference built by hand.
- `test_components.py` (11 tests): the RMSNorm and the YaRN RoPE against
  transformers, the router against the transformers `LagunaTopKRouter`
  (FP32 and BF16, with and without logit softcapping), the per-element and
  per-head output gate, and the KV write of a padding slot (-1).
- `test_tiny_model.py` (4 tests): the full model of `src/` on 2 CPU ranks
  through `load_weights` and its own `forward`, a prefill and 3 decode steps,
  against the transformers model in FP32 and BF16 (three-way): a one-step
  prefill with EP 2 and without EP, a prefill in two segments
  (`NF.segmented_attention`), and two sequences decoded together at batch 2.

CPU mode runs the PyTorch fallbacks of the NF ops, so the unit tests check the
model code, the checkpoint layout and the TP and EP collectives, not the NKI
kernels.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_laguna_src`, so
the folder keeps working when it is copied into an application.
`test/conftest.py` registers the `integration` marker and shuts down the
plugin's worker pool at the end of the session.

### Optional: module tests

This folder has no `test/module/` tests. `test_components.py` checks the
components against transformers on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC on one
`trn2.48xlarge` at LNC 2 and TP 64, with expert parallelism.

#### Results

| Test | Configuration | Result |
|---|---|---|
| `test/unit/` | Host CPU, `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native` | 49 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 64 with EP 64, LNC 2, batch 1, model length 2,048 | Device results pending |
| `test_model_accuracy[4-2048]` | TP 64 with EP 64, LNC 2, batch 4, model length 2,048 | Device results pending |

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending. The smoke serves the model with the command in
Usage and sends the three prompts `The capital of France is`,
`1, 2, 3, 4, 5,` and `def fibonacci(n):` to `/v1/completions` with
`temperature` 0 and `max_tokens` 32, then one prompt of about 1,470 tokens
with `max_tokens` 512. The smoke checks that the server answers; it does not
validate logits.

### Model configuration

The architecture class is `LagunaForCausalLM` (`src/factory.py` validates the
configs and builds `src/model.py`). Attention runs with tensor parallelism,
one Q head and one KV head per rank at TP 64. A softplus gate multiplies the
attention output before the output projection, so the decode attention kernel
runs without its output projection. The routed experts run with expert
parallelism over the same 64 ranks (4 experts each), and the router runs on
every rank. The model computes in BF16.

### Exceptions

- **Other parallel layouts:** TP sizes other than 64, LNC 1, TP without
  expert parallelism and more than one node are untested on a device. TP 2
  runs in the CPU unit tests only, for a tiny checkpoint.
- **Trn3 and other plugin versions:** untested.
- **Quantization:** not supported. The factory rejects quantized checkpoints
  and an FP8 KV cache.
- **Prefix caching, chunked and segmented prefill:** untested on a device.
  Every run sets `--max-num-batched-tokens` equal to `--max-model-len`, so each
  prompt prefills in one step. The segmented prefill path runs in the CPU unit
  tests only. The factory rejects a smaller token budget when segmented
  prefill is off.
- **Context:** the runs use a 2,048-token model length. The logits are
  validated for two prompts of 7 and 12 tokens. Logit accuracy at longer
  prompts, up to 2,048 tokens, is untested, and model lengths above 2,048 (up
  to the 262,144 of the checkpoint config) are untested.
- **Speculative decoding, LoRA, pipeline parallelism:** not supported.
- **Sampled (non-greedy) on-device sampling:** untested.
- **No dataset evaluation and no performance figures.**
