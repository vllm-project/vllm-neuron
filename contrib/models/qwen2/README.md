# Qwen2 (Text)

[Qwen2-7B-Instruct](https://huggingface.co/Qwen/Qwen2-7B-Instruct)
(`Qwen2ForCausalLM`) is a dense decoder-only chat model with about 7.6B
parameters: 28 layers, hidden size 3584, grouped-query attention with 28 query
and 4 KV heads of size 128 and a bias on the Q, K and V projections, a SiLU
gated MLP of size 18944, RMSNorm, default RoPE (theta 1,000,000, 32768
positions) and a 152064-entry vocabulary with an untied LM head.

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
pip install -e contrib/models/qwen2
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Qwen2ForCausalLM` in every vLLM process (the front end, the engine
core and each Neuron worker), so `vllm serve` and `LLM(...)` find it with no
other setup. vLLM ships its own `Qwen2ForCausalLM`. While this folder is
installed, its Neuron implementation replaces vLLM's class for every
checkpoint with this architecture string, which includes the Qwen2.5
checkpoints. `pip uninstall vllm-neuron-contrib-qwen2` removes it.

The Neuron implementation accepts less than vLLM's class: BF16 checkpoints
only, no quantization, a BF16 KV cache, no sliding window attention, no RoPE
scaling, an untied LM head, and TP sizes that divide the 28 query heads, the 4
KV heads (or a multiple of them), the 18944 MLP columns and the vocabulary (TP
1, 2 and 4). The factory and the model raise a `ValueError` for any other of
these settings (see Example Checkpoints). The implementation has no code for
LoRA or pipeline parallelism.

### Serve with the OpenAI-compatible server

This configuration has the model length, the prefill step, the prefill
bucket and the LNC of the integration test (a 2048-token model length):

```bash
vllm serve Qwen/Qwen2-7B-Instruct \
    --revision f2826a00ceef68f0f2b946d945ecc0477ce4450c \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--tensor-parallel-size 4` with `"logical_nc_config": 1`: each rank holds 7
  of the 28 query heads and 1 of the 4 KV heads. At LNC 1 a `trn2.48xlarge`
  has 128 logical NeuronCores, and TP 4 uses 4 of them (4 physical
  NeuronCores, 12 GiB of HBM per rank). Qwen2-7B-Instruct has about 3.8 GB of
  BF16 weights per rank at TP 4. LNC 1 is the default of vLLM Neuron
  0.32.0.1.3.0; the key sets it explicitly, because a Kubernetes Neuron device
  plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-model-len 2048` is the model length of the integration test. It is
  below the 32768 positions of the config, so `VLLM_ALLOW_LONG_MAX_MODEL_LEN`
  is not needed. Model lengths other than 2048 are untested.
- `--max-num-batched-tokens 2048` equals the model length, so every prompt
  prefills in one step, and vLLM Neuron leaves segmented prefill off.
  `num_batched_tokens_buckets: [2048]` compiles one prefill graph, so a
  shorter prompt is padded to 2048 tokens. The decode graphs use the default
  batch buckets of `--max-num-seqs 4`. The factory refuses a
  `--max-num-batched-tokens` below `--max-model-len` without
  `kv_segment_size_buckets`, because a later prefill step would then not read
  the earlier ones.
- `--no-enable-prefix-caching`: prefix caching is on by default in vLLM, and
  vLLM Neuron needs segmented prefill for it. With segmented prefill off, the
  engine refuses to start with prefix caching on.
- `--no-async-scheduling` and `on_device_sampling_config` with `all_greedy`:
  synchronous scheduling and greedy sampling on the device, as in the
  integration test. With `all_greedy` the server samples greedily for every
  request.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen2-7B-Instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/qwen2), the plugin
# entry point registers Qwen2ForCausalLM in every vLLM process.
llm = LLM(
    model="Qwen/Qwen2-7B-Instruct",
    revision="f2826a00ceef68f0f2b946d945ecc0477ce4450c",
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
`ModelRegistry.register_model("Qwen2ForCausalLM", Qwen2ForCausalLM)` (option 1
in [contrib/README.md](../../README.md), "How do I register a custom model
with vLLM?"). That registration reaches vLLM's engine-core and worker
processes only through the default `fork` start method. With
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

- <https://huggingface.co/Qwen/Qwen2-7B-Instruct> at revision
  `f2826a00ceef68f0f2b946d945ecc0477ce4450c`, the revision that the tests and
  the commands above pin (BF16, four safetensors files, about 15 GB, Apache
  2.0 license).

Other `Qwen2ForCausalLM` checkpoints are untested. `Qwen/Qwen2-7B` (the base
model) has the same geometry. The Qwen2.5 checkpoints use the same
architecture string; some of them differ in head counts, vocabulary or tied
embeddings, so check them against the list below. `Qwen/Qwen2-0.5B` and
`Qwen/Qwen2-1.5B` (and their instruct versions) tie the LM head to the
embedding, which the factory refuses. `Qwen2MoeForCausalLM` checkpoints are a
different architecture.

The factory (`src/factory.py`) refuses, with a `ValueError`:

- a checkpoint dtype other than BF16, a `quantization_config`, or a
  `neuron_config` quantization other than `bf16`;
- a `hidden_act` other than `silu`;
- sliding window attention (`use_sliding_window: true`, or a `layer_types`
  entry other than `full_attention`);
- tied word embeddings;
- a RoPE type other than `default`, for example the YaRN `rope_scaling`
  setting for long context;
- a KV cache dtype other than BF16 (`--kv-cache-dtype`);
- a `max_num_batched_tokens` below `max_model_len` without
  `kv_segment_size_buckets`.

The model refuses a TP size that does not divide the 28 query heads, the 4 KV
heads (or a multiple of them), the 18944 MLP columns and the vocabulary.

## Testing

The integration test serves the model through vLLM on Neuron at TP 4 and LNC
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from `QWEN2_CHECKPOINT_PATH` (a
local directory). Without it, it downloads the pinned revision from the
HuggingFace hub (about 15 GB).

```bash
QWEN2_CHECKPOINT_PATH=/path/to/Qwen2-7B-Instruct VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen2/test/integration/test_model.py \
    -v -s --timeout=7200 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]`: batch 1 and batch 4 (each prompt in 4
sequences) at a 2048-token model length. It has two short prompts, defined
in the test file: `"The color of the sky is"` and
`"A short summary of the history of the printing press:"`. Each prompt prefills in one step (`max_num_batched_tokens` 2048,
segmented prefill off).

The test validates the raw logits of 16 decoded tokens per prompt against the
HuggingFace reference (`multi_prompt_logit_validation`, three-way: FP32 HF,
BF16 HF and Neuron) with the template's BF16 tolerance map: top-K bounds 0.03
(K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09 (all), each with an atol of 1e-5.
It asserts only `result.passed`, which is true when every prompt passes the
two-way check against the tolerance map and the argmax bound, or when the
aggregate sigma-ratio is at most 1.0, or when the aggregate Bhattacharyya
check passes.

The model scores 152064 ids, and the tokenizer has 151646 tokens. The test
therefore requests the logits of all 152064 ids (`_full_vocab_generate_fn`),
so that every row has the width of the HF reference.

The test does not need the `pip install`: it registers the factory itself,
from the test process, before it builds the engine. vLLM's engine-core and
worker processes inherit that registration through the default `fork` start
method, so the test stops early when `VLLM_WORKER_MULTIPROC_METHOD` names
another method.

Every contrib folder has a `test_model.py`, so collect one model folder per
pytest invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen2/test/unit/ -v --timeout=1800
```

On vLLM Neuron 0.32.0.1.3.0 (host CPU, CPU mode): 57 passed, 0 failed, 0
skipped.

- `test_loading.py`: the plugin entry point and vLLM's model protocol checks,
  the config parse of the pinned `config.json` (and a transformers 5
  `rope_parameters` and `dtype` layout), the factory checks (dtype,
  quantization, activation, sliding window, tied embeddings, RoPE type, KV
  cache dtype, and chunked prefill without segmented prefill), the TP size
  checks (heads, KV heads, MLP columns, vocabulary), the MLP chunk sizes,
  checkpoint mapping coverage against the HF tensor names, the fused Q/K/V
  bias loader and the MLP chunk loader, and a TP 2 and a TP 4 load of a tiny
  random-weight checkpoint through `load_weights`.
- `test_components.py`: RoPE against HF with the real config (positions to
  32767); the prefill attention call of `src/attention.py` (the kernel gets the
  softmax scale and the unscaled Q) and, in the NKI simulator on Q and K with
  large offsets, its error against FP32 at most 1.05x that of BF16 SDPA; and,
  through the NKI kernels in the simulator (`NKI_SIMULATOR=1`), three-way
  checks against HF layer 0 at TP 4 and TP 2 on the tiny checkpoint: the MLP
  (a 256-token prefill and a 4-token decode), attention (a 1024-token
  single-step prefill and 4 decode steps on the same paged KV cache), and a
  segmented-prefill case of 1224 tokens in chunks of 512 (the last chunk
  padded, padding written to the null block as the model runner does), each
  chunk reading the earlier chunks from the KV cache, then 2 decode steps.
  The last test is a prefill step whose slot mapping ends in padding slots
  (-1), which must write the null block and leave the blocks of the sequence
  past its tokens unchanged. The torch fallbacks of the plugin compute
  single-step prefill attention, decode attention and the MLP in BF16, as the
  BF16 HF reference does, so the three-way rule is not a stable check of
  them; `test_tiny_e2e.py` runs them end to end.
- `test_tiny_e2e.py`: the full vLLM offline pipeline at TP 2 on the tiny
  checkpoint (a 37-token prompt, single-step prefill), with the raw logits of
  every vocabulary id checked against HF. It runs once through the NKI
  kernels in the simulator (`NKI_SIMULATOR=1`) and once through the torch
  fallbacks.

The tiny checkpoint has 2 layers, hidden size 1024, 8 query and 4 KV heads of
size 128, random Q/K/V biases, the real MLP size (18944) and a 512-entry
vocabulary, and keeps the default RoPE with theta 1,000,000 and the untied LM
head. At TP 4 it has 1 KV head per rank and the MLP chunks of 2432 and 2304
columns, as Qwen2-7B-Instruct has at TP 4. At TP 2 it has 2 KV heads per rank
and the MLP chunks of 3200, 3200 and 3072 columns, as Qwen2-7B-Instruct has at
TP 2.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_qwen2_src`, so no test needs the repository root on `sys.path` or the
folder installed. `test/qwen2_test_utils.py` holds the shared helpers (the
pinned config, checkpoint resolution, the tiny checkpoint, the HF references
and the component runners). `test/conftest.py` puts the `test/` directory on
`sys.path`, provides the `dist_cleanup` fixture, and shuts down the plugin's
`MPExecutor` worker pool when the session ends.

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
one serve request with a prompt of 1536 to 1728 tokens and 256 generated
tokens, which checks only that the request completes with 256 tokens.

### Exceptions

Not tested or not supported:

- TP sizes other than 4 on Neuron (TP 1 and TP 2 run only in the CPU unit
  tests), LNC 2, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- Long prompts. The logit validation covers only the two short prompts at a
  2048-token model length, and the serve check sends one prompt of at most
  1728 tokens without a logit check. Longer prompts, and model lengths other
  than 2048 up to the 32768 positions of the config, are untested. The CPU
  RoPE test checks the tables to position 32767, but no Neuron run goes past
  2048.
- Batch sizes other than 1 and 4.
- Chunked prefill with segmented prefill on Neuron (it runs only in the CPU
  unit tests).
- Quantization (refused), the FP8 KV cache (refused), sliding window
  attention (refused), RoPE scaling (refused), prefix caching, LoRA,
  speculative decoding and pipeline parallelism.
- Non-greedy on-device sampling and asynchronous scheduling. The integration
  test validates 16 generated tokens per prompt against the HF reference, not
  longer generations.
- Dataset evaluation (for example GSM8K or MMLU).
- Other checkpoints of the architecture, including `Qwen/Qwen2-7B` and the
  Qwen2.5 checkpoints.
