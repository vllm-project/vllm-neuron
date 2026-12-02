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
| Trn2 | Device results pending (TP 8, LNC 1, one `trn2.48xlarge`) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known to be broken.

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

On vLLM Neuron 0.32.0.1.3.0 (host CPU, CPU mode): 71 passed, 0 failed, 0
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

### vLLM Neuron 0.32.0.1.3.0

Device results pending. This section will report, from one `trn2.48xlarge`
with the 0.32.0.1.3.0 Deep Learning Container at TP 8 and LNC 1: the
environment (image, instance, LNC, TP and the versions of vLLM, vllm-neuron,
torch, transformers and neuronx-cc), the unit test counts, both cases of the
integration test with the per-prompt logit validation table and the criterion
that passed, and a `vllm serve` smoke run of the command above
(`/v1/completions`, `temperature` 0, `max_tokens` 32, the prompts
`The capital of France is`, `1, 2, 3, 4, 5,` and `def fibonacci(n):`), plus
one serve request with a prompt of 1280 to 1472 tokens and 512 generated
tokens, which checks only that the request completes with 512 tokens.

### Exceptions

Not tested or not supported:

- TP sizes other than 8 on Neuron (TP 1, 2 and 4 run in the CPU unit tests),
  LNC 2, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- Long prompts. The logit validation covers only the two short prompts at a
  2048-token model length, and the serve check sends one prompt of at most
  1472 tokens without a logit check. Longer prompts, model lengths other than
  2048 up to 65536, and positions past the 8192-token original context of the
  Llama 3 RoPE scaling are untested on Neuron. The CPU RoPE test checks the
  tables to position 65535, but no Neuron run goes past 2048.
- Batch sizes other than 1 and 4.
- Chunked prefill with segmented prefill on Neuron (it runs only in the CPU
  unit tests).
- Quantization (refused), the FP8 KV cache (refused), prefix caching, LoRA,
  prompt embeddings, speculative decoding and pipeline parallelism.
- Non-greedy on-device sampling and asynchronous scheduling. The integration
  test validates 16 generated tokens per prompt against the HF reference, not
  longer generations.
- Chat-template prompts. The tests send plain-text prompts.
- Dataset evaluation (for example GSM8K or MMLU).
- Other checkpoints of the architecture.
