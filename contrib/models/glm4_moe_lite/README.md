# Glm4MoeLite (GLM-4.7-Flash)

Serve the GLM-4.7-Flash text model (`zai-org/GLM-4.7-Flash`, architecture
`Glm4MoeLiteForCausalLM`) with vLLM on AWS Trainium through the
`vllm-neuron` plugin. The implementation is in `src/`, and `src/README.md`
describes the architecture and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/glm4_moe_lite
```

The install makes `src/` importable as the `glm4_moe_lite_neuron` package and
adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`Glm4MoeLiteForCausalLM` in every vLLM process. `vllm serve` and `LLM(...)`
then find the architecture with no other setup.

vLLM ships its own `Glm4MoeLiteForCausalLM` class, and the install replaces
that registry entry with the Neuron class in this folder. The Neuron class
keeps an expanded K/V cache (one K and one V head of 256 for each of the 20
query heads) instead of the compressed MLA latent, so serving needs
`VLLM_MLA_DISABLE=1`; the factory stops an engine that sizes the cache for the
latent. It also needs `--max-num-batched-tokens` of at least
`--max-model-len`, so that each prompt prefills in one step. It runs the BF16
checkpoint with tensor parallelism only, and does not load the multi-token
prediction (MTP) layer, so speculative decoding with vLLM's
`Glm4MoeLiteMTPModel` draft is not supported (see Exceptions).

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host; it listens on port 8000. The first start compiles the
graphs of 47 layers, which can take longer than vLLM's default limits of
600 s for the engine start and 300 s for one model execution, so the
environment raises them:

```bash
export VLLM_NEURON_BACKEND=neuron_native
export VLLM_MLA_DISABLE=1
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
vllm serve zai-org/GLM-4.7-Flash \
    --host 127.0.0.1 \
    --revision 7dd20894a642a0aa287e9827cb1a1f7f91386b67 \
    --tensor-parallel-size 4 \
    --dtype bfloat16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "zai-org/GLM-4.7-Flash",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--tensor-parallel-size 4` at LNC 2 uses 4 of the 64 logical NeuronCores
  of a `trn2.48xlarge` (8 physical NeuronCores, 24 GiB of HBM per rank). Each
  rank holds 5 of the 20 heads and all 64 experts, with the expert
  intermediate size of 1,536 split into 384 per rank. The model builds only at
  TP 1, 2 and 4.
- `"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2` set LNC 2. At
  LNC 1, the 0.32.0.1.3.0 default, a rank has 12 GiB of HBM, less than the
  14.14 GiB of model weights per rank that the workers log at TP 4.
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[4]` limit
  the compile to one prefill graph and one decode graph.
- `all_greedy` makes every request greedy, whatever its `temperature`.
  Sampled decoding is untested.
- `--no-enable-prefix-caching`: vLLM Neuron 0.32.0.1.3.0 refuses prefix
  caching without segmented prefill, which this model does not support.

### Offline inference with the Python API

```python
import os

# Size the KV cache from the K/V heads, not from the MLA latent.
os.environ["VLLM_MLA_DISABLE"] = "1"

from vllm import LLM, SamplingParams

llm = LLM(
    model="zai-org/GLM-4.7-Flash",
    revision="7dd20894a642a0aa287e9827cb1a1f7f91386b67",
    tensor_parallel_size=4,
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
            "num_seqs_buckets": [4],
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
| Trn2 | Working (TP 4, LNC 2) | Not tested |

## Example Checkpoints

- <https://huggingface.co/zai-org/GLM-4.7-Flash>, revision
  `7dd20894a642a0aa287e9827cb1a1f7f91386b67` (MIT license). The integration
  test pins this revision; set `GLM4_MOE_LITE_CHECKPOINT_PATH` to a local
  snapshot of it to skip the download.

Other checkpoints with the `Glm4MoeLiteForCausalLM` architecture were not
run. The factory rejects a checkpoint that is not BF16 or is quantized, and a
config with `q_lora_rank` unset, `attention_bias=True`, a RoPE type other
than `default`, `n_group` different from `topk_group`, a `topk_method` other
than `noaux_tc`, a `hidden_act` other than `silu`, or an `mlp_layer_types`
list that is not dense layers followed by sparse layers. The model also
rejects a Q/K head dimension that differs from the V head dimension.

## Testing

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference (the transformers
`Glm4MoeLiteForCausalLM`, run on the host CPU in FP32 and in BF16). It needs
one `trn2.48xlarge`. The test sets `VLLM_MLA_DISABLE=1` and
`logical_nc_config` 2 itself; set `NEURON_LOGICAL_NC_CONFIG=2` and the time
limits of the serve command as well:

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 \
    pytest contrib/models/glm4_moe_lite/test/integration/test_model.py \
    -v -s --timeout=14400
```

Set `GLM4_MOE_LITE_CHECKPOINT_PATH` to a local snapshot of the pinned
revision, and `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the reference logits
between runs.

The integration test does not need the `pip install`: it registers the factory
itself before it builds the engine, and vLLM's engine-core and worker
processes inherit that registration through the default `fork` start method.
The test fails early when `VLLM_WORKER_MULTIPROC_METHOD` is set to another
method.

The two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1 and batch 4, 2,048-token model length),
validate 16 decoded tokens for each of two short prompts with the template
tolerance map. The test asserts `result.passed`: every prompt passes its
two-way check, or the aggregate sigma ratio is at most 1.0, or the aggregate
Bhattacharyya check passes. The model has no sliding window, chunked
attention or position-dependent bias, so there is no long-prompt case.

Every contrib folder has a `test/integration/test_model.py`, so a pytest run
over several folders needs `--import-mode=importlib`.

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no GLM-4.7-Flash weights:

- `test_loading.py`: the entry point and registration, the config mapping, the
  factory and engine-setting rejections, the 47-layer model at TP 4 on the
  meta device (shapes, KV spec, and weight mappings against the 9,491 non-MTP
  tensor names of the published checkpoint), the weight loaders, and the RoPE
  row permutation and tables against transformers.
- `test_components.py`: the MLA attention (prefill, then paged decode), the
  MoE block, the dense MLP and the `noaux_tc` routing against transformers;
  the KV write with a padding slot; the kernel gates; and the decode
  attention, router logits and d-tiled `attention_cte` kernels on the NKI CPU
  simulator at the LNC 1 and LNC 2 launch grids, against their PyTorch paths.
- `test_tiny_e2e.py`: a random-weight tiny checkpoint loaded through the
  factory at TP 2 with `MPExecutor`, and served through vLLM in CPU mode at
  TP 2 and LNC 2 at batch 1 and batch 2, with the PyTorch paths and with the
  NKI kernels on the simulator, with the logits checked against transformers;
  and the factory stopping an engine that would split a prompt.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/glm4_moe_lite/test/unit/ -v --timeout=1800
```

The NKI CPU simulator checks the kernel calls against their PyTorch paths; it
does not measure device numerics or performance.

### Optional: module tests

This folder has no module tests. The unit tests check the components on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `zai-org/GLM-4.7-Flash` at the pinned revision
`7dd20894a642a0aa287e9827cb1a1f7f91386b67`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` | 62 passed: 34 in `test_loading.py`, 22 in `test_components.py`, 6 in `test_tiny_e2e.py` |
| `test_model_accuracy[1-2048]` | TP 4, LNC 2, batch 1, model length 2,048, 2 prompts of 6 and 11 tokens × 16 greedy tokens | PASSED, per-prompt two-way check 2/2 |
| `test_model_accuracy[4-2048]` | The same at batch 4 (each prompt in all 4 rows) | PASSED, per-prompt two-way check 2/2 |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/glm4_moe_lite` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, one 1,455-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 512 completion tokens, `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0092 at token 4 | 0.0092 at token 4 | 0.0134 at token 3 | 0.0146 at token 4 | 0.0000 (two divergences, at tokens 1 and 8) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0260 at token 14 | 0.0405 at token 14 | 0.0453 at token 14 | 0.0501 at token 14 | none (max 0.0000) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0080 at token 2 | 0.0108 at token 3 | 0.0133 at token 6 | 0.0133 at token 6 | 0.0000 (three divergences in each of the 4 rows, at tokens 1, 8 and 11) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0200 at token 14 | 0.0344 at token 14 | 0.0441 at token 14 | 0.0441 at token 14 | 0.0000 (one divergence in each of the 4 rows, at token 15) |

Neuron against the CPU BF16 reference over the 16 generated tokens (token 0 is
the first; in `[4-2048]` the 4 rows of each prompt have the same maxima, and
the table gives row 0). Both cases pass on the per-prompt two-way check (2/2
prompts, every argmax divergence a tie with gap 0.0000); the aggregate
σ-ratio, 1.5501 (`[1-2048]`) and 1.5010 (`[4-2048]`), is above 1.0
(`pp_max_linf_1.5x` 2/2, `pp_max_l2_1.5x` 1/2), and `agg_bc` is FAIL in both.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. It is located in the north-central part of the count'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `` " \n    if n <= `\n\nI'll complete the code and explain the Fibo" `` |

The long-prompt smoke checks the token counts and the finish reason only; its
completion starts `' Here is a detailed report summarizing the ledger records by'`.

### Model configuration

The architecture class is `Glm4MoeLiteForCausalLM` (`src/factory.py`
validates the config and the engine settings and selects `src/model.py`;
`src/README.md` describes the architecture and the kernels). The tested
configuration is TP 4 at LNC 2, a 2,048-token model length with a matching
batched-token limit, one 2,048-token prefill bucket, a decode bucket of the
batch size (1 or 4), greedy on-device sampling, and prefix caching and async
scheduling off.

### Exceptions

- **Untested:** TP other than 4 on Neuron (TP 1 and 2 run in CPU mode only),
  LNC 1, data parallelism, more than one node, Trn3, other vLLM Neuron versions.
- **Short prompts only:** logits are checked for 16 tokens of two short prompts
  at batch 1 and 4; model lengths other than 2,048 (up to 202,752) are untested.
- **Untested:** the FP8 KV cache (the decode kernel needs a BF16 cache), sampled
  decoding, asynchronous scheduling, dataset evaluation, and performance figures.
- **Not supported:** quantized checkpoints, expert and pipeline parallelism,
  prefix caching, chunked or segmented prefill, LoRA and prompt embeddings.
- **Not supported:** the MLA latent cache (serving needs `VLLM_MLA_DISABLE=1`),
  the MTP layer and speculative decoding.
- **`LLM(...)` example not run as written:** the `[4-2048]` case builds it from
  a local snapshot, with its own registration and logit arguments.
