# InternLM3 (internlm3-8b-instruct)

[internlm3-8b-instruct](https://huggingface.co/internlm/internlm3-8b-instruct)
(`InternLM3ForCausalLM`) is a dense decoder-only chat model with about 8.8B
parameters: 48 layers, hidden size 4096, grouped-query attention with 32
query and 2 KV heads of size 128, a SiLU gated MLP of size 10240, RMSNorm,
RoPE with theta 50,000,000 and dynamic NTK scaling over 32768 positions, no
biases, and a 128512-entry vocabulary with an untied LM head. It has the
Llama decoder layout.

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
pip install -e contrib/models/internlm3
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `InternLM3ForCausalLM` in every vLLM process (the front end, the
engine core and each Neuron worker), so `vllm serve` and `LLM(...)` find it
with no other setup. vLLM maps `InternLM3ForCausalLM` to its own Llama class.
While this folder is installed, its Neuron implementation replaces that class
for every checkpoint with this architecture string.
`pip uninstall vllm-neuron-contrib-internlm3` removes it.

The Neuron implementation accepts less than vLLM's class: BF16 checkpoints
only, no quantization, a BF16 KV cache, no biases, an untied LM head, the
`default` or `dynamic` RoPE type, a model length of at most 32768, and TP
sizes that divide the 32 query heads, the 10240 MLP columns and the
vocabulary. The factory and the model raise a `ValueError` for any other of
these settings (see Example Checkpoints). The implementation has no code for
LoRA, prompt embeddings or pipeline parallelism.

The checkpoint ships its own config and tokenizer code, so every command
below passes `--trust-remote-code` (`trust_remote_code=True`). Both run with
the transformers 5.17 of the 0.32.0.1.3.0 container.

### Serve with the OpenAI-compatible server

This configuration has the model length, the prefill step, the prefill
bucket and the LNC of the integration test (a 2048-token model length):

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve internlm/internlm3-8b-instruct \
    --revision 28c99415adaf61767bd1c619f4f99f308fdfd223 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048]}}'
```

- The three timeouts (engine start, graph compile, model execution) give the
  first start time to compile the 48-layer graphs. Their defaults are 600 s,
  600 s and 300 s.
- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--revision` pins the weights, the remote config and tokenizer code, and
  the tokenizer files to the revision that the tests use (vLLM uses the model
  revision for the tokenizer when `--tokenizer-revision` is not set).
- `--tensor-parallel-size 4` with `"logical_nc_config": 1`: each rank holds 8
  of the 32 query heads and 1 of the 2 KV heads, so each KV head is on 2
  ranks. At LNC 1 a `trn2.48xlarge` has 128 logical NeuronCores, and TP 4
  uses 4 of them (4 physical NeuronCores, 12 GiB of HBM per rank).
  internlm3-8b-instruct has about 4.5 GB of BF16 weights per rank at TP 4.
  LNC 1 is the default of vLLM Neuron 0.32.0.1.3.0; the key sets it
  explicitly, because a Kubernetes Neuron device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-model-len 2048` is the model length of the integration test. It is
  below the 32768 positions of the config, so `VLLM_ALLOW_LONG_MAX_MODEL_LEN`
  is not needed. Model lengths other than 2048 are untested. The factory
  refuses a model length above 32768, where the dynamic NTK scaling of the
  checkpoint would change the RoPE base (see `src/README.md`).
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
        "model": "internlm/internlm3-8b-instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/internlm3), the
# plugin entry point registers InternLM3ForCausalLM in every vLLM process.
llm = LLM(
    model="internlm/internlm3-8b-instruct",
    revision="28c99415adaf61767bd1c619f4f99f308fdfd223",
    trust_remote_code=True,
    tensor_parallel_size=4,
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
`ModelRegistry.register_model("InternLM3ForCausalLM", InternLM3ForCausalLM)`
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
| Trn2 | Device results pending (TP 4, LNC 1, one `trn2.48xlarge`) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known to be broken.

## Example Checkpoints

- <https://huggingface.co/internlm/internlm3-8b-instruct> at revision
  `28c99415adaf61767bd1c619f4f99f308fdfd223`, the revision that the tests and
  the commands above pin (BF16, two safetensors files, about 17.6 GB, Apache
  2.0 license, with remote config, tokenizer and modeling code).

Other `InternLM3ForCausalLM` checkpoints are untested.

The factory (`src/factory.py`) refuses, with a `ValueError`:

- a checkpoint dtype other than BF16, a `quantization_config`, or a
  `neuron_config` quantization other than `bf16`;
- a `hidden_act` other than `silu`;
- `qkv_bias: true` or `bias: true`;
- tied word embeddings;
- a RoPE type other than `default` and `dynamic`;
- a model length above 32768 with the `dynamic` RoPE type;
- a KV cache dtype other than BF16 (`--kv-cache-dtype`), or
  `fp8_packed_kv`;
- a `max_num_batched_tokens` below `max_model_len` with segmented prefill
  off (no `kv_segment_size_buckets`);
- the `neuron_config` data-parallel sizes (`attention_dp_size`,
  `mlp_dp_size`, `embedding_dp_size`, `lm_head_dp_size`) above 1, and decode
  context parallelism.

The model refuses a TP size that does not divide the 32 query heads, the
10240 MLP columns or the vocabulary, or that is neither a divisor nor a
multiple of the 2 KV heads.

## Testing

The integration test serves the model through vLLM on Neuron at TP 4 and LNC
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from
`INTERNLM3_CHECKPOINT_PATH` (a local directory with the pinned revision).
Without it, it downloads the pinned revision from the HuggingFace hub (about
18 GB).

```bash
INTERNLM3_CHECKPOINT_PATH=/path/to/internlm3-8b-instruct VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/internlm3/test/integration/test_model.py \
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
check passes.

The HF reference is the transformers `LlamaForCausalLM` on the checkpoint
weights, with the dynamic RoPE settings of the checkpoint, because the remote
modeling code of the checkpoint does not import with transformers 5.17 (it
imports `LossKwargs` from `transformers.utils`). The golden cache key has its
own variant for this reference. The unit test
`test_llama_reference_matches_remote_code` runs the remote modeling code with
a stand-in for that one type name and checks that it gives the logits of the
Llama reference.

The model scores 128512 ids, and the tokenizer decodes 128133. The test
therefore requests the logits of all 128512 ids (`_full_vocab_generate_fn`),
so that every row has the width of the HF reference, with `ignore_eos`, so
that vLLM decodes all 16 tokens as the HF reference does.

The test does not need the `pip install`: it registers the factory itself,
from the test process, before it builds the engine. vLLM's engine-core and
worker processes inherit that registration through the default `fork` start
method, so the test stops early when `VLLM_WORKER_MULTIPROC_METHOD` names
another method.

Every contrib folder has a `test_model.py`, so collect one model folder per
pytest invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no weight download. The tests read the metadata of
the pinned revision (the config, the weight index, the tokenizer and the
remote code, about 3 MB): from `INTERNLM3_CHECKPOINT_PATH` when it is set,
otherwise from the HuggingFace hub.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/internlm3/test/unit/ -v --timeout=1800
```

On vLLM Neuron 0.32.0.1.3.0 (host CPU, CPU mode): 61 passed, 0 failed, 0
skipped.

- `test_loading.py` (49 tests): the plugin entry point and vLLM's model
  protocol checks; the pinned `config.json` and weight index; the remote
  tokenizer; the config parse of the pinned config (raw JSON, a dict, the
  remote config class, and a transformers 5 `rope_parameters` and `dtype`
  layout); the factory checks (dtype, quantization, activation, bias flags,
  tied embeddings, RoPE type, `neuron_config` data-parallel sizes and
  `fp8_packed_kv`, KV cache dtype, decode context parallelism, the 32768
  model-length limit, and chunked prefill without segmented prefill); the TP
  head split and the weight shapes at TP 2, 4 and 8; the refused TP sizes;
  the checkpoint mapping coverage against the pinned weight index; the Llama
  reference config; and a TP 2 and a TP 4 load of a tiny random-weight
  checkpoint through `load_weights`, checked against slices read from the
  safetensors file.
- `test_components.py` (10 tests): the Llama reference against the remote
  modeling code (FP32 logits of random weights); the RoPE tables against the
  remote rotary embedding at positions 0 to 32767, and the change of the
  remote tables past 32768 positions; the prefill KV write of padding slots
  (-1) to the null block; and, against the HF Llama attention of layer 0 of
  the tiny checkpoint, the attention at TP 2 and TP 4 (a 256-token
  single-step prefill and 4 decode steps on the same paged KV cache) and a
  segmented prefill at TP 2 (1224 tokens in chunks of 512, the last chunk
  padded with padding slots, each chunk reading the earlier chunks from the
  KV cache, then 2 decode steps). Each attention case runs once through the
  NKI kernels in the simulator (`NKI_SIMULATOR=1`) and once through the torch
  fallbacks. The rule: the L-inf error against FP32 is at most 5x that of the
  BF16 HF attention (with a floor of 1% of the largest FP32 value).
- `test_tiny_e2e.py` (2 tests): the full vLLM offline pipeline at TP 4 on the
  tiny checkpoint with its remote config code (two prompts of 37 and 21
  tokens in one batch, single-step prefill, 4 decode steps at batch 2), with
  the raw logits of every vocabulary id checked against the HF Llama
  reference by the same 5x rule. It runs once through the NKI kernels in the
  simulator and once through the torch fallbacks.

The tiny checkpoint has 2 layers, hidden size 1024, 8 query and 2 KV heads of
size 128, an MLP size of 5120 and a 512-entry vocabulary, and keeps the
dynamic RoPE settings with theta 50,000,000 and the untied LM head. At TP 4
each rank holds 1 KV head and each KV head is on 2 ranks, as
internlm3-8b-instruct has at TP 4. At TP 2 a rank has 2560 MLP columns, the
per-rank size of internlm3-8b-instruct at TP 4.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_internlm3_src`, so no test needs the repository root on `sys.path` or
the folder installed. `test/internlm3_test_utils.py` holds the shared helpers
(the pinned config, checkpoint resolution, the HF reference, the tiny
checkpoint and the attention harness). `test/conftest.py` puts the `test/`
directory on `sys.path`, provides the `dist_cleanup` fixture, and shuts down
the plugin's `MPExecutor` worker pool when the session ends.

### Optional: module tests

This folder has no `test/module/` directory. The per-component comparisons
against HF run in CPU mode in `test/unit/test_components.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending. This section will report, from one `trn2.48xlarge`
with the 0.32.0.1.3.0 Deep Learning Container at TP 4 and LNC 1: the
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

- TP sizes other than 4 on Neuron (TP 2 and TP 4 run in the CPU unit tests),
  LNC 2, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- Long prompts. The logit validation covers only the two short prompts at a
  2048-token model length, and the serve check sends one prompt of at most
  1472 tokens without a logit check. Longer prompts, and model lengths other
  than 2048 up to 32768, are untested. The CPU RoPE test checks the tables to
  position 32767, but no Neuron run goes past 2048. Model lengths above 32768
  are refused.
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
