# Contrib Model: Falcon-40B (Text)

[Falcon-40B](https://huggingface.co/tiiuae/falcon-40b) is a 40B parameter
dense decoder-only model with the Falcon "new decoder architecture": 60
layers, hidden size 8,192, grouped-query attention with 128 query heads and 8
KV heads of size 64, attention and MLP in parallel with a LayerNorm (with
bias) for each branch, a non-gated GELU MLP of size 32,768, default RoPE
(theta 10,000), no linear bias, and a 65,024-entry vocabulary with the LM head
tied to the token embeddings.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. See [src/README.md](src/README.md)
for the architecture, the kernels and the feature status.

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
pip install -e contrib/models/falcon
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `FalconForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM ships its own
`FalconForCausalLM`; while this folder is installed, its class replaces vLLM's
for that architecture, and `pip uninstall vllm-neuron-contrib-falcon` restores
it. vLLM's class also serves the other Falcon layouts (for example the
multi-query layout of Falcon-7B and ALiBi checkpoints); this folder serves
only the new decoder architecture.

### Serve with the OpenAI-compatible server

The tested configuration: TP 32 at LNC 1 on one `trn2.48xlarge` (32 of its
128 logical NeuronCores), a 2048-token model length, up to 4 sequences.
`--host 127.0.0.1` keeps the server on the local machine.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 \
vllm serve tiiuae/falcon-40b \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 05ab2ee8d6b593bdbab17d728de5c028a7a94d83 \
    --tensor-parallel-size 32 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--revision` pins the checkpoint; `load_weights` loads the safetensors
  files of the same revision.
- `"logical_nc_config": 1` sets LNC 1 whatever `NEURON_LOGICAL_NC_CONFIG` the
  environment holds. At LNC 1 a rank has 12 GiB of HBM.
- `--max-model-len 2048` is `max_position_embeddings` of the checkpoint.
  `--max-num-batched-tokens` equals it, so every prompt is prefilled in one
  step. The factory refuses a smaller value for which segmented prefill stays
  off, because full prefill does not attend to earlier prefill steps.
- `--no-enable-prefix-caching` is required: prefix caching needs segmented
  prefill, and the model runner refuses to start without it.
- The bucket lists compile one prefill graph (2048 tokens; shorter prompts are
  padded to it) and one decode graph (batch 4). Prefill is sequence-parallel,
  so the prefill bucket must be larger than the TP degree and a multiple of
  it.
- `all_greedy` selects greedy on-device sampling, the only mode tested.
- The two timeouts (vLLM's defaults are 600 and 300 seconds) give the first
  compile of the graphs time.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "tiiuae/falcon-40b",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/falcon), the
# plugin entry point registers FalconForCausalLM in every vLLM process.
llm = LLM(
    model="tiiuae/falcon-40b",
    revision="05ab2ee8d6b593bdbab17d728de5c028a7a94d83",
    tensor_parallel_size=32,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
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

Without the install, copy `src/` into your application as a package and
register the factory before you construct `LLM(...)`:
`ModelRegistry.register_model("FalconForCausalLM", FalconForCausalLM)`
(option 1 in [contrib/README.md](../../README.md)). That registration reaches
vLLM's engine-core and worker processes only through the default `fork` start
method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). `vllm_neuron/envs.py`
lists the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 32, LNC 1) | Not tested |

Tested in the Neuron Deep Learning Container named under Usage, as shipped
(versions in the validation report).

## Example Checkpoints

- <https://huggingface.co/tiiuae/falcon-40b> at revision
  `05ab2ee8d6b593bdbab17d728de5c028a7a94d83`, the revision the tests pin
  (Apache 2.0 license).

The checkpoint's `auto_map` remote code is not used: vLLM, the tests and the
HF reference use the `FalconConfig` and `FalconForCausalLM` of transformers.

No other checkpoint was run; `tiiuae/falcon-40b-instruct` declares the same
layout and geometry. The factory refuses the other Falcon layouts (for example
`tiiuae/falcon-7b`, `new_decoder_architecture=False`), ALiBi, linear bias, a
dtype other than bfloat16 and a `quantization_config`
([src/README.md](src/README.md) lists every check). The model refuses a TP
degree that does not divide the 128 query heads, the MLP size and the
vocabulary, or that is neither a multiple nor a divisor of the 8 KV heads.

## Testing

The device tests read the checkpoint from `FALCON_CHECKPOINT_PATH` (a local
directory). Without it, they download the JSON and safetensors files of the
pinned revision from the HuggingFace Hub (about 84 GB). The CPU unit tests
need no checkpoint and no download.

### Integration test

`test/integration/test_model.py` serves the model through vLLM on Neuron at
TP 32 and LNC 1 on one `trn2.48xlarge`, batch 1 and batch 4 at a 2048-token
model length. The two prompts ("The color of the sky is" and "A short summary
of the history of the printing press:", 6 and 11 tokens) are each prefilled in
one step, and the raw logits of 16 decoded tokens per prompt are validated
against FP32 and BF16 HuggingFace references (`multi_prompt_logit_validation`)
with the template's BF16 tolerance map (K5 0.03, K50 0.05, K1000 0.08, All
0.09). Batch 4 runs four copies of each prompt. The test asserts
`result.passed`: every prompt passes the two-way check (no argmax divergence
beyond 1 BF16 ULP, every top-K error within the map), or an aggregate
three-way check passes. The HF references run on the host CPU first.

```bash
FALCON_CHECKPOINT_PATH=/data/falcon-40b \
VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 \
    pytest contrib/models/falcon/test/integration/test_model.py \
    -v -s --timeout=14400
```

The test registers the factory itself, so it does not need the `pip install`.
The registration reaches the engine processes through the `fork` start
method; the test stops if `VLLM_WORKER_MULTIPROC_METHOD` selects another one.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/falcon/test/unit -v
```

- `test_registration.py`: the entry point and `register()`, the config
  parse, the factory checks, the refusal of chunked prefill without segmented
  prefill, and the revision of the weight files.
- `test_loading.py`: the grouped QKV loader at TP 32 and TP 4 against the HF
  `_split_heads`, and the checkpoint mappings of the Falcon-40B model (built
  on the meta device) against the HF tensor names.
- `test_tiny_model.py`: a tiny random-weight checkpoint with the Falcon-40B
  structure at TP 4: the shards of every rank after `load_weights`, then a
  250-token prefill with padding slots and 16 decode steps, three-way against
  FP32 and BF16 HF references.
- `test_tiny_e2e.py`: the same tiny checkpoint through `LLM(...)` (TP 4,
  `enforce_eager=True`) with the integration test's engine arguments, two
  prompts decoded together and checked three-way.

There are no module tests; the unit tests run the components on CPU ranks.

`test/_local_src.py` loads `src/` by file location under the module name
`contrib_falcon_src`, so no test needs the repository root on `sys.path` or
the folder installed. `test/falcon_test_utils.py` holds the shared helpers,
and `test/conftest.py` shuts down the plugin's `MPExecutor` worker pool at the
end of the session. Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`, because every contrib folder has a
`test/integration/test_model.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

One run on one `trn2.48xlarge` at TP 32 and LNC 1: the unit tests, the
integration test, then the serve command under Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 32 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [tiiuae/falcon-40b](https://huggingface.co/tiiuae/falcon-40b) at
revision `05ab2ee8d6b593bdbab17d728de5c028a7a94d83`. The integration test read
a local snapshot of that revision through `FALCON_CHECKPOINT_PATH`; the server
loaded it by its Hub id with `--revision`.

The environment had `NEURON_LOGICAL_NC_CONFIG=2`; the plugin warned that it
differs from `"logical_nc_config": 1` and ran at LNC 1. After the weights
load, the workers log `Neuron HBM: 2.53 GiB used, 9.47 GiB free (trn2, LNC 1)`,
and the engine reports a KV cache of 231,520 tokens.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` (the default `neuron_native` route), no checkpoint | 32 passed, 0 failed, 0 skipped (99.70 s) |
| `test_model_accuracy[1-2048]` | TP 32, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill graph, 2 prompts of 6 and 11 tokens × 16 greedy tokens | PASSED (512.753 s) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (437.522 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/falcon` | Passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server: one 1,450-token prompt (a synthetic ledger of 52 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 1,450 prompt tokens in one prefill step, 512 completion tokens (1,962 of the 2,048 positions), `finish_reason` `length`, 9.5 s |

The integration test took 951.19 s for both cases, including the HuggingFace
reference (computed once, in 117.71 s). Graph extraction, compilation and
warmup took 335.68 s for `[1-2048]`, 334.10 s for `[4-2048]` and 306.13 s for
the server, each with one prefill graph, `bucket_size=2048, kv_segment_size=0`.

The long-prompt smoke checks the token counts and the finish reason only. The
first 60 characters of the greedy completion are
`'\n\nDepot 1: Quito\n\nDepot 2: Lisbon\n\nDepot 3: Hobart\n\nDepot 4:'`, and
it continues with lines of the form `Depot <n>: <city>`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0240 at token 0 | 0.0240 at token 0 | 0.0253 at token 3 | 0.0090 at token 5 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0211 at token 11 | 0.0213 at token 5 | 0.0225 at token 0 | 0.0075 at token 15 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0240 at token 0 | 0.0251 at token 1 | 0.0262 at token 1 | 0.0131 at token 10 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0250 at token 14 | 0.0236 at token 4 | 0.0225 at token 0 | 0.0112 at token 4 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). In `[4-2048]` the per-row maxima are the same in all 4 rows. No token
diverges: the Neuron greedy tokens follow the FP32 greedy sequence for all 16
tokens of both prompts, in every batch row.

Both cases pass on the per-prompt two-way check, not on the aggregate score:
the aggregate σ-ratio is 1.1618 (`[1-2048]`) and 1.4294 (`[4-2048]`), above
1.0, and `agg_bc` is FAIL in both (the cross-prompt Bhattacharyya coefficient
is below 0.99 at 6 and 12 of the 16 generated tokens, lowest 0.8722 and
0.8229).

Error against the FP32 reference, per prompt (maximum over the 16 generated
tokens). The log prints these metrics for batch row 0 only:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0095 | 0.0086 | 0.91x | 0.0071 | 0.0069 | 0.97x |
| `[1-2048]` | 2/2 | 0.0061 | 0.0067 | 1.10x | 0.0036 | 0.0053 | 1.47x |
| `[4-2048]` | 1/2 | 0.0095 | 0.0107 | 1.13x | 0.0071 | 0.0078 | 1.10x |
| `[4-2048]` | 2/2 | 0.0061 | 0.0089 | 1.46x | 0.0036 | 0.0062 | 1.72x |

Informational checks, not asserted: `pp_max_linf_1.5x` (the Neuron maximum
below 1.5 × the CPU BF16 maximum) is 2/2 in both cases, and `pp_max_l2_1.5x`
is 2/2 in `[1-2048]` and 1/2 in `[4-2048]`, where prompt 2 is at 1.72x.
`agg_l2_1.2x`, `agg_l2_1.5x` and `agg_linf_1.2x` FAIL in both cases, and
`agg_linf_1.5x` passes in `[1-2048]` only.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. One request
with all 3 prompts at `max_tokens` 16 returned a prefix of each output.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' a city of romance, art, and history. It is a city of light,'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

### Exceptions

- Tensor-parallel degrees other than 32 on Neuron (TP 4 runs only in the CPU
  unit tests), LNC 2, more than one node, Trn3, and vLLM Neuron versions other
  than 0.32.0.1.3.0.
- Logit accuracy beyond the first 16 generated tokens of the two short
  prompts (sequences of at most 27 tokens), and batch sizes other than 1 and
  4. Longer prompts, up to the 2,048-token model length, are untested for
  accuracy; the long-prompt serve smoke checks the token counts, not the
  logits.
- Segmented (chunked) prefill: the `NF.segmented_attention` path exists, but
  no test sets `--max-num-batched-tokens` below `--max-model-len`. Prefix
  caching, which needs it, is off in every tested configuration.
- Model lengths above 2048. They need `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`, and
  RoPE runs past the trained length.
- Sampled (non-greedy) on-device sampling and asynchronous scheduling.
- Quantization, the FP8 KV cache, LoRA, speculative decoding, data
  parallelism and prompt embeddings.
- The offline `LLM(...)` example under Usage was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, from a local copy of the pinned revision and with
  its own registration and logit arguments.
- Checkpoints other than `tiiuae/falcon-40b` at the pinned revision.
- Dataset evaluation (for example GSM8K), latency and throughput.
