# Apertus (Apertus-8B-Instruct-2509)

[Apertus-8B-Instruct-2509](https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509)
(`ApertusForCausalLM`) is a dense decoder-only instruct model with about 8.05B
parameters: 32 layers, hidden size 4096, grouped-query attention with 32
query and 8 KV heads of size 128 and an RMSNorm on each Q and K head before
RoPE, an MLP of size 21504 with no gate projection and the xIELU activation
(four learned scalars in each layer), RMSNorm, RoPE with theta 12,000,000 and
Llama 3 scaling, no biases, and a 131072-entry vocabulary with an untied LM
head.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. `src/README.md` describes the
implementation, the kernels it uses and the status of each feature.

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
pip install -e contrib/models/apertus
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `ApertusForCausalLM` in every vLLM process (the front end, the
engine core and each Neuron worker), so `vllm serve` and `LLM(...)` find it
with no other setup. vLLM has its own `ApertusForCausalLM` class. While this
folder is installed, its Neuron implementation replaces that class for every
checkpoint with this architecture string.
`pip uninstall vllm-neuron-contrib-apertus` removes it.

The Neuron implementation accepts less than vLLM's class: BF16 checkpoints
only, no quantization, a BF16 KV cache, the `xielu` activation, QK-norm on, no
biases and no `post_norm`, an untied LM head, the `default` or `llama3` RoPE
type, and TP sizes that divide the 32 query heads, the 21504 MLP columns and
the vocabulary. The factory and the model raise a `ValueError` for any other
of these settings (see Example Checkpoints). The implementation has no code
for LoRA, prompt embeddings or pipeline parallelism.

### Serve with the OpenAI-compatible server

This configuration has the model length, the prefill step, the prefill
bucket and the LNC of the integration test (a 2048-token model length):

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve swiss-ai/Apertus-8B-Instruct-2509 \
    --revision b946d40447b2b597999b9c86d44bee0b452c919f \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048]}}'
```

- The three timeouts (engine start, graph compile, model execution) give the
  first start time to compile the 32-layer graphs. Their defaults are 600 s,
  600 s and 300 s.
- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--revision` pins the weights and the tokenizer files to the revision that
  the tests use (vLLM uses the model revision for the tokenizer when
  `--tokenizer-revision` is not set).
- `--tensor-parallel-size 8` with `"logical_nc_config": 1`: each rank holds 4
  of the 32 query heads, 1 of the 8 KV heads and 2688 of the 21504 MLP
  columns. At LNC 1 a `trn2.48xlarge` has 128 logical NeuronCores, and TP 8
  uses 8 of them (8 physical NeuronCores, 12 GiB of HBM per rank).
  Apertus-8B-Instruct-2509 has about 2 GB of BF16 weights per rank at TP 8.
  LNC 1 is the default of vLLM Neuron 0.32.0.1.3.0; the key sets it
  explicitly, because a Kubernetes Neuron device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-model-len 2048` is the model length of the integration test. It is
  below the 65536 positions of the config, so `VLLM_ALLOW_LONG_MAX_MODEL_LEN`
  is not needed. Model lengths other than 2048 are untested.
- `--max-num-batched-tokens 2048` equals the model length, so every prompt
  prefills in one step, and vLLM Neuron leaves segmented prefill off.
  `num_batched_tokens_buckets: [2048]` compiles one prefill graph, so a
  shorter prompt is padded to 2048 tokens. The decode graphs use the default
  batch buckets of `--max-num-seqs 4`. The factory refuses a
  `--max-num-batched-tokens` below `--max-model-len` when segmented prefill
  is off (no `kv_segment_size_buckets`, from the user or from the vLLM Neuron
  default), because a later prefill step would then not read the earlier
  ones.
- `--no-enable-prefix-caching`: prefix caching is on by default in vLLM, and
  vLLM Neuron needs segmented prefill for it. With segmented prefill off, the
  engine refuses to start with prefix caching on ("Automatic Prefix Caching
  (APC) requires segmented prefill to be enabled").
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`:
  synchronous scheduling and greedy sampling on the device, as in the
  integration test. With `all_greedy` the server samples greedily for every
  request.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "swiss-ai/Apertus-8B-Instruct-2509",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/apertus), the
# plugin entry point registers ApertusForCausalLM in every vLLM process.
llm = LLM(
    model="swiss-ai/Apertus-8B-Instruct-2509",
    revision="b946d40447b2b597999b9c86d44bee0b452c919f",
    tensor_parallel_size=8,
    dtype="bfloat16",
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
`ModelRegistry.register_model("ApertusForCausalLM", ApertusForCausalLM)`
(option 1 in [contrib/README.md](../../README.md), "How do I register a
custom model with vLLM?"). That registration reaches vLLM's engine-core and
worker processes only through the default `fork` start method. With
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 8, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only, on one
`trn2.48xlarge`. Everything outside the tested cell is untested, not known to
be broken.

## Example Checkpoints

- <https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509> at revision
  `b946d40447b2b597999b9c86d44bee0b452c919f`, the revision that the tests and
  the commands above pin (BF16, four safetensors files, about 16.1 GB). The
  model card lists the Apache 2.0 license, and the repository also ships an
  acceptable use policy (`USAGE_POLICY.md`).

Other `ApertusForCausalLM` checkpoints (for example other sizes, or the base
models) are untested.

The factory (`src/factory.py`) refuses, with a `ValueError`:

- a checkpoint dtype other than BF16, a `quantization_config`, or a
  `neuron_config` quantization other than `bf16`;
- a `hidden_act` other than `xielu`;
- `attention_bias: true`, `mlp_bias: true`, `post_norm: true` or
  `qk_norm: false`;
- tied word embeddings;
- a RoPE type other than `default` and `llama3`;
- a KV cache dtype other than BF16 (`--kv-cache-dtype`), or
  `fp8_packed_kv`;
- a `max_num_batched_tokens` below `max_model_len` with segmented prefill
  off (no `kv_segment_size_buckets`);
- the `neuron_config` data-parallel sizes (`attention_dp_size`,
  `mlp_dp_size`, `embedding_dp_size`, `lm_head_dp_size`) above 1, and decode
  context parallelism.

The model refuses a TP size that does not divide the 32 query heads, the
21504 MLP columns or the vocabulary, or that is neither a divisor nor a
multiple of the 8 KV heads.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from `APERTUS_CHECKPOINT_PATH`
(a local directory with the pinned revision). Without it, it downloads the
pinned revision from the HuggingFace hub (about 16 GB).

```bash
APERTUS_CHECKPOINT_PATH=/path/to/Apertus-8B-Instruct-2509 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/apertus/test/integration/test_model.py \
    -v -s --timeout=7200 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]`: batch 1 and batch 4 (each prompt in 4
sequences) at a 2048-token model length. It has two short prompts, defined
in the test file: `"The color of the sky is"` and
`"A short summary of the history of the printing press:"`. Each prompt
prefills in one step (`max_num_batched_tokens` 2048, segmented prefill off).
The test sets the vLLM engine-start, compile and model-execution timeouts to
5400 s, 2400 s and 3600 s unless they are already set.

The test validates the raw logits of 16 decoded tokens per prompt against the
HuggingFace reference (`multi_prompt_logit_validation`, three-way: FP32 HF,
BF16 HF and Neuron) with the template's BF16 tolerance map: top-K bounds 0.03
(K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09 (all), each with an atol of 1e-5.
It asserts only `result.passed`, which is true when every prompt passes the
two-way check against the tolerance map and the argmax bound, or when the
aggregate sigma-ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes. The HF reference is the transformers `ApertusForCausalLM` of
the installed transformers (5.17 in the 0.32.0.1.3.0 container), with no
remote code. The tokenizer decodes all 131072 ids that the model scores, so
the test uses the plugin's `create_offline_vllm_generate_fn` unchanged.

The test does not need the `pip install`: it registers the factory itself,
from the test process, before it builds the engine. vLLM's engine-core and
worker processes inherit that registration through the default `fork` start
method, so the test stops early when `VLLM_WORKER_MULTIPROC_METHOD` names
another method.

Every contrib folder has a `test_model.py`, so collect one model folder per
pytest invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no weight download. The tests read the metadata of
the pinned revision (the config, the weight index and the tokenizer files,
about 17 MB): from `APERTUS_CHECKPOINT_PATH` when it is set, otherwise from
the HuggingFace hub.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/apertus/test/unit/ -v --timeout=1800
```

On vLLM Neuron 0.32.0.1.3.0, on the host CPU of a `trn2.48xlarge` in the
0.32.0.1.3.0 Deep Learning Container (CPU mode): 71 passed, 0 failed, 0
skipped.

- `test_loading.py` (47 tests): the plugin entry point and vLLM's model
  protocol checks; the pinned `config.json`, weight index and tokenizer; the
  config parse of the pinned config (raw JSON, a dict, the transformers
  config, and a transformers 5 `rope_parameters` and `dtype` layout); the
  factory checks (dtype, quantization, activation, bias flags, `post_norm`,
  QK-norm, tied embeddings, RoPE type, `neuron_config` data-parallel sizes
  and `fp8_packed_kv`, KV cache dtype, decode context parallelism, and
  chunked prefill without segmented prefill); the TP head split and the
  weight shapes at TP 1, 2, 4, 8 and 16; the refused TP sizes; the
  checkpoint mapping coverage against the pinned weight index; the xIELU
  scalar loader and the light load of the compile step; and a TP 2 and a TP
  4 load of a tiny random-weight checkpoint through `load_weights`, checked
  against slices read from the safetensors files.
- `test_components.py` (22 tests): the RoPE tables against the transformers
  rotary embedding at positions 0 to 65535; the xIELU math against the
  transformers `XIELUActivation`; the two NKI kernels of `src/kernels/` in
  the NKI simulator (`NKI_SIMULATOR=1`) against their torch references at
  the per-rank shapes of Apertus-8B at TP 8; the prefill KV write of padding
  slots (-1) to the null block; and, against the transformers modules of
  layer 0 of the tiny checkpoint, the MLP at TP 2 (a 256-token prefill and a
  4-token decode), the attention at TP 1, 2 and 4 (a 256-token single-step
  prefill and 4 decode steps on the same paged KV cache) and a segmented
  prefill at TP 2 (1224 tokens in chunks of 512, the last chunk padded with
  padding slots, each chunk reading the earlier chunks from the KV cache,
  then 2 decode steps). Each MLP and attention case runs once through the
  NKI kernels in the simulator and once through the torch fallbacks. The
  rule: the L-inf error against FP32 is at most 5x that of the BF16
  transformers module (with a floor of 1% of the largest FP32 value).
- `test_tiny_e2e.py` (2 tests): the full vLLM offline pipeline at TP 2 on
  the tiny checkpoint (two prompts of 37 and 21 tokens in one batch,
  single-step prefill, 4 decode steps at batch 2), with the raw logits of
  every vocabulary id checked against the transformers `ApertusForCausalLM`
  by the same 5x rule. It runs once through the NKI kernels in the simulator
  and once through the torch fallbacks.

The tiny checkpoint has 2 layers, hidden size 1024, 8 query and 2 KV heads of
size 128, an MLP size of 5376, a 512-entry vocabulary and per-layer xIELU
scalars that differ from the HF initial values, and keeps the Llama 3 RoPE
settings, QK-norm and the untied LM head. At TP 2 each rank holds 4 query
heads, 1 KV head and 2688 MLP columns, as Apertus-8B-Instruct-2509 has at TP
8.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_apertus_src`, so no test needs the repository root on `sys.path` or
the folder installed. `test/apertus_test_utils.py` holds the shared helpers
(the pinned config, checkpoint resolution, the tiny checkpoint and the MLP
and attention harnesses). `test/conftest.py` puts the `test/` directory on
`sys.path`, provides the `dist_cleanup` fixture, and shuts down the plugin's
`MPExecutor` worker pool when the session ends.

### Optional: module tests

This folder has no `test/module/` directory. The per-component comparisons
against the transformers modules run in CPU mode in
`test/unit/test_components.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 8 and LNC 1: the CPU unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [swiss-ai/Apertus-8B-Instruct-2509](https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509)
at revision `b946d40447b2b597999b9c86d44bee0b452c919f`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `APERTUS_CHECKPOINT_PATH`. The server read the Hub id with
`--revision b946d40447b2b597999b9c86d44bee0b452c919f`.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance. The
integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1` in the
environment and set `"logical_nc_config": 1`. Every worker logs `trn2, LNC 1`,
12.00 GiB of HBM per logical NeuronCore and 1.88 GiB of model weights per
rank. TP 8 uses 8 of the 128 logical NeuronCores of the instance. vLLM logs a
KV cache of 217,024 tokens in both integration cases and in the server. The
integration test and the server ran with `VLLM_NEURON_BACKEND=neuron_native`
(the default route) and with the three timeouts under Usage, and pytest with
`--timeout=14400`. The first case computed the HuggingFace references on the
host CPU (in 22.65 s), and the second case read them back from the golden
cache.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (no `VLLM_NEURON_BACKEND`, so the default `neuron_native` route) | 71 passed, 0 failed, 0 skipped (42.31 s): 47 in `test_loading.py`, 22 in `test_components.py`, 2 in `test_tiny_e2e.py` |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket), 2 prompts of 7 and 12 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (177.644 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound. One argmax divergence (prompt 2, generated token 11) with a Neuron logit gap of 0.0000, within the 1-ULP bound. The aggregate σ-ratio is 0.8713 ≤ 1.0, so the σ-ratio rule also passes the case; `agg_bc` FAIL. `pp_max_l2_1.5x` 2/2 and `pp_max_linf_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (286.816 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound. The same divergence at generated token 11 of prompt 2 in each of the 4 rows, gaps 0.0000, 0.1250, 0.0000 and 0.0000 (rows 0 to 3), each within the 1-ULP bound. Aggregate σ-ratio 0.8676 ≤ 1.0; `agg_bc` FAIL. `pp_max_l2_1.5x` 2/2 and `pp_max_linf_1.5x` 2/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, with `VLLM_NEURON_BACKEND=neuron_native` and `NEURON_LOGICAL_NC_CONFIG=1`, after `pip install --no-deps -e contrib/models/apertus` (the entry point `apertus_neuron.plugin:register` registers the model, and the server traces the model from the installed `apertus_neuron` package) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,444-token prompt (a synthetic ledger of 46 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,444 prompt tokens in one prefill step; 512 completion tokens (1,956 of the 2,048 positions), `finish_reason` `length`, 8.0 s |

The integration test took 465.35 s for both cases. The engine start of each
case took 68.42 s and 68.80 s, mostly graph compilation (67.15 s and 67.52
s). The server warmed up one prefill bucket (2,048 tokens, no KV segments)
and three decode buckets (batch 1, 2 and 4), and its engine start took 71.49
s (compilation 70.08 s).

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`' Here is a detailed report summarizing the ledger above, dep'`. The
completion then lists records depot by depot under headings such as
`**Depot in Quito**` until the 512-token limit (the request sets
`ignore_eos`); the smoke does not check the content against the prompt.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0136 at token 6 | 0.0179 at token 14 | 0.0344 at token 14 | 0.0183 at token 0 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0233 at token 6 | 0.0444 at token 0 | 0.0444 at token 0 | 0.0386 at token 11 | 0.0000 (one divergence, at token 11) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0136 at row 2, token 6 | 0.0191 at row 3, token 6 | 0.0360 at row 2, token 14 | 0.0198 at row 2, token 14 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0239 at row 2, token 6 | 0.0444 at row 0, token 0 | 0.0444 at row 0, token 0 | 0.0431 at row 0, token 11 | 0.1250 at row 1 (one divergence in each row, at token 11) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed, token 11 of prompt 2
as an acceptable divergence: 16 per prompt in `[1-2048]` and 64 per prompt
(16 in each of 4 batch rows) in `[4-2048]`.
Before it compares, the validator removes a constant shift from the logits;
the largest shift was 0.325144 (prompt 1) and 0.629454 (prompt 2) in
`[1-2048]`, and 0.293560 and 0.629454 in `[4-2048]`. The FP32 reference
continues the prompts with
`" blue because of the way the Earth's atmosphere scatters sunlight. The atmosphere"`
and `' and its impact on society.\n\nThe printing press was invented by Johannes Gutenberg in'`.

The 4 rows of `[4-2048]` hold the same prompt, but they do not give the same
logits. The per-row maxima are:

| Prompt | Row | Max K5 | Max K50 | Max K1000 | Max All | Divergence gap at token 11 |
|---|---|---|---|---|---|---|
| 1/2 | 0 | 0.0124 | 0.0182 | 0.0289 | 0.0183 | (none) |
| 1/2 | 1 | 0.0128 | 0.0187 | 0.0273 | 0.0197 | (none) |
| 1/2 | 2 | 0.0136 | 0.0183 | 0.0360 | 0.0198 | (none) |
| 1/2 | 3 | 0.0127 | 0.0191 | 0.0261 | 0.0183 | (none) |
| 2/2 | 0 | 0.0230 | 0.0444 | 0.0444 | 0.0431 | 0.0000 |
| 2/2 | 1 | 0.0214 | 0.0444 | 0.0444 | 0.0356 | 0.1250 |
| 2/2 | 2 | 0.0239 | 0.0444 | 0.0444 | 0.0425 | 0.0000 |
| 2/2 | 3 | 0.0216 | 0.0444 | 0.0444 | 0.0251 | 0.0000 |

Row 0 of `[4-2048]` also differs from `[1-2048]`. The generated tokens that a
prefill step scores (token 0 of prompt 1, and tokens 0 and 1 of prompt 2, see
below) have the same error against FP32 in both cases; the decode steps do
not.

At generated token 11 of prompt 2 (in every batch row of `[4-2048]` too), the
token that Neuron picked greedily is not the argmax of the CPU BF16
reference. The validator measures the gap between Neuron's logits for the two
tokens. It is 0.0000 in `[1-2048]` and in rows 0, 2 and 3 of `[4-2048]`, so
the two tokens tie in Neuron's BF16 logits there, and 0.1250 in row 1. A gap
passes when it is at most 1 BF16 ULP of the larger of the two logits, so the
gap of 0.1250 passed only because that logit is at least 16 in magnitude (the
BF16 ULP is 0.125 from 16 to 32). The validator scores every token along the
FP32 reference sequence and prompts the engine again after the first token
where the Neuron greedy token differs from the FP32 token. For prompt 2 the
log shows two generate calls in each case, and vLLM's progress bar gives 12
prompt tokens per row for the first call and 13 for the second (in
`[1-2048]`, 0.93 input tokens/s over 12.84 s, then 0.97 over 13.41 s; in
`[4-2048]`, 0.96 over 50.22 s, then 1.06 over 49.10 s, for 4 rows). The
second call therefore starts after 1 FP32 token: in every row, the Neuron
greedy token first differs from the FP32 token at generated token 0, where
the FP32 reference picks `' and'` (id 1321). The validator reports no
divergence at token 0, so Neuron picked the CPU BF16 argmax there, and both
differ from the FP32 token. In the second call the Neuron greedy tokens equal
the FP32 tokens from token 1 to token 14 (a difference at the last token, 15,
would not start another call). So at token 11 Neuron picked the FP32 token
`' by'` (id 1536), and the CPU BF16 reference picked another token. The log
prints the gap but not the other token ids or their FP32 and CPU BF16
logits, so it does not show the BF16 ULP at either token. For prompt 1 the
log shows one generate call in each case (7 prompt tokens per row), so the
Neuron greedy tokens equal the FP32 tokens from token 0 to token 14 in every
batch row.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio, the RMS of the Neuron error
against FP32 over the RMS of the CPU BF16 error, is 0.8713 in `[1-2048]` and
0.8676 in `[4-2048]`. It is at most 1.0, so the σ-ratio rule passes both
cases as well. `agg_bc` is FAIL in both: the cross-prompt Bhattacharyya
coefficient (row 0 in `[4-2048]`) is below 0.99 at 14 of the 16 generated
tokens, all but tokens 12 and 14 in `[1-2048]` and all but tokens 12 and 15
in `[4-2048]` (lowest 0.8338 and 0.8123, both at token 1). The test asserts
only `result.passed`; the per-prompt FP32 checks `pp_max_linf_1.5x` and
`pp_max_l2_1.5x`, which the log prints for information, are 2/2 in both
cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are row
0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0268 (token 14) | 0.0141 (token 14) | 0.53x | 0.0434 (token 14) | 0.0458 (token 14) | 1.06x |
| `[1-2048]` | 2/2 | 0.0250 (token 1) | 0.0288 (token 11) | 1.15x | 0.1237 (token 1) | 0.1119 (token 1) | 0.90x |
| `[4-2048]` | 1/2 | 0.0268 (token 14) | 0.0102 (token 14) | 0.38x | 0.0434 (token 14) | 0.0458 (token 14) | 1.06x |
| `[4-2048]` | 2/2 | 0.0250 (token 1) | 0.0333 (token 11) | 1.33x | 0.1237 (token 1) | 0.1119 (token 1) | 0.90x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It
holds for both prompts in L-inf and in L2, in both cases; the largest ratio
above is 1.33x.

Token by token, the Neuron L2 error is below 1.5 × the CPU BF16 error at
every generated token of both prompts, in both cases; the largest ratio is
1.45x (`[1-2048]`, prompt 2, token 12: 0.0134 against 0.0093). The Neuron
L-inf error is 1.5 × the CPU BF16 error or more at some tokens of each
prompt, so `pp_tok_linf_1.5x` is 0/2 in both cases: in `[1-2048]` at tokens
6, 7 and 9 of prompt 1 (largest 2.05x, token 9: 0.0080 against 0.0039) and at
tokens 3, 5, 7, 11 and 12 of prompt 2 (largest 4.96x, token 12: 0.0112
against 0.0023); in row 0 of `[4-2048]` at tokens 4, 5, 9 and 15 of prompt 1
(largest 2.46x, token 15: 0.0069 against 0.0028) and at tokens 4, 7, 11 and
12 of prompt 2 (largest 3.59x, token 7: 0.0113 against 0.0032). The other
checks that the log prints for information are `pp_tok_l2_1.5x` 2/2,
`pp_static_0.05` 2/2, `pp_static_0.03` 2/2 in `[1-2048]` and 1/2 in
`[4-2048]` (prompt 2 reaches 0.0333), and, across prompts, `agg_l2_1.2x` and
`agg_l2_1.5x` PASS and `agg_linf_1.2x` and `agg_linf_1.5x` FAIL. The test
does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal, as the server
returned it. The smoke checks that each request returns a non-empty output;
it does not compare the text with a reference. Each request returned 32
completion tokens.

| Prompt | Output |
|---|---|
| `The capital of France is` | `" Paris, which is also the country's largest city. not only i"` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\r\n    if n == 0:\n        return 0\n    elif n == 1:\n        r'` |

One more request sent all 3 prompts at `max_tokens` 16. It returned a prefix
of each output above:
`" Paris, which is also the country's largest city. not only is Paris the"`,
`' 6, 7, 8, 9, 10,'` and `'\r\n    if n == 0:\n        return 0\n    elif'`.

### Exceptions

Not tested or not supported:

- TP sizes other than 8 on Neuron (TP 1, 2 and 4 run in the CPU unit tests,
  and TP 16 is only built there), LNC 2, more than one node, Trn3, and vLLM
  Neuron versions other than 0.32.0.1.3.0.
- Accuracy of prompts longer than the two short prompts of the integration
  test (7 and 12 tokens, each with 16 generated tokens). The long-prompt serve
  smoke (one 1,444-token prompt, 512 generated tokens) checks only the token
  counts and the finish reason, not the logits or the text. Model lengths
  other than 2048, up to 65536, and positions past the 8192-token original
  context of the Llama 3 RoPE scaling are untested on Neuron. The CPU RoPE
  test checks the tables to position 65535, but no Neuron run goes past 2048
  positions.
- Batch sizes other than 1 and 4 in the logit test, and batches that hold
  different prompts: the logit test puts the same prompt in every batch row,
  and the 3-prompt serve request is not compared with a reference.
- Chunked prefill with segmented prefill on Neuron (it runs only in the CPU
  unit tests).
- Quantization (refused), the FP8 KV cache (refused), prefix caching, LoRA,
  prompt embeddings, speculative decoding and pipeline parallelism.
- Non-greedy on-device sampling and asynchronous scheduling.
- The offline `LLM(...)` example under Usage was not run as written. The
  `[4-2048]` case of the integration test builds `LLM(...)` with the same
  parallelism, length, batch and LNC arguments and the same prefill bucket,
  but from a local snapshot of the pinned revision, with its own
  registration, one decode bucket (`num_seqs_buckets: [4]`) and the logit
  arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- Chat-template prompts. The tests send plain-text prompts.
- Dataset evaluation (for example GSM8K or MMLU), latency and throughput.
- Other checkpoints of the architecture.
