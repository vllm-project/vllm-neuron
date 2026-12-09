# K2 Horizon (K2-Horizon-7B)

Serve [K2-Horizon-7B](https://huggingface.co/IFM/K2-Horizon-7B)
(`K2HorizonForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. It is a dense decoder with about 9.0B
parameters: 36 layers, hidden size 4096, grouped-query attention with 32 query
and 8 KV heads of size 128, a SiLU gated MLP of size 12288, RMSNorm over 4
groups of the hidden vector, RoPE with theta 10,000,000 over the full head
dim, and a 250624-entry vocabulary with an untied LM head. `src/README.md`
describes the implementation, the kernels and the status of each feature.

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
pip install -e contrib/models/k2_horizon
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `K2HorizonForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM 0.32 has its own
`K2HorizonForCausalLM` class; while this folder is installed, the Neuron
implementation replaces that class for every checkpoint with this
architecture string. `pip uninstall vllm-neuron-contrib-k2-horizon` removes
it.

The vLLM class also implements the MoE layers, the MoVA attention, the
attention output gate, the Q/K norms and the partial RoPE of the K2 Horizon
config. This implementation covers only the dense configuration of
K2-Horizon-7B, and its factory raises a `ValueError` for a config that uses
any of those features (see Example Checkpoints).

transformers 5.17 has no `k2_horizon` model type, so the checkpoint's own
config code loads through `--trust-remote-code` (`trust_remote_code=True`) in
every command below.

### Serve with the OpenAI-compatible server

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve IFM/K2-Horizon-7B \
    --revision 4e551ff236eed827690a6804b6d360135347a835 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048]}}'
```

- The three timeouts (defaults 600 s, 600 s and 300 s) give the first start
  time to compile the 36-layer graphs.
- `--host 127.0.0.1` keeps the server local; it listens on port 8000.
- TP 8 at LNC 1 puts 4 query heads, 1 KV head and about 2.3 GB of BF16
  weights on each rank, and uses 8 of the 128 logical NeuronCores of a
  `trn2.48xlarge`. LNC 1 is the 0.32.0.1.3.0 default; it is set explicitly
  because a Kubernetes Neuron device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-num-batched-tokens` equals the model length, so every prompt
  prefills in one step into the single 2048-token prefill bucket. Without
  segmented prefill (`kv_segment_size_buckets`) the factory refuses a smaller
  value.
- The checkpoint config allows 524,288 positions. Only a 2048-token model
  length is tested; longer model lengths are untested.
- With `all_greedy` the server samples greedily for every request.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "IFM/K2-Horizon-7B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="IFM/K2-Horizon-7B",
    revision="4e551ff236eed827690a6804b6d360135347a835",
    trust_remote_code=True,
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

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("K2HorizonForCausalLM", K2HorizonForCausalLM)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). That registration reaches vLLM's
engine-core and worker processes only through the default `fork` start
method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 8, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only, on one
`trn2.48xlarge`. Everything outside the tested cell is untested, not known to
be broken.

## Example Checkpoints

- <https://huggingface.co/IFM/K2-Horizon-7B> at revision
  `4e551ff236eed827690a6804b6d360135347a835`, the revision that the tests and
  the commands above pin (BF16, about 18.0 GB in 36 safetensors files, Apache
  2.0 license).

Other `K2HorizonForCausalLM` checkpoints are untested. The factory
(`src/factory.py`) raises a `ValueError` for a non-BF16 or quantized
checkpoint, a `hidden_act` other than `silu`, MoE layers (`num_experts` above
0 for a layer that is not in `mlp_only_layers`, which also covers the MoVA
attention of those layers), `query_key_norm`, an `attention_gate_func`, a
`rope_head_dim` other than `head_dim`, `attention_bias`,
`use_sliding_window`, a `layernorm_num_groups` that does not divide the hidden
size, tied word embeddings, a RoPE type other than `default`, a KV cache dtype
other than BF16, `max_num_batched_tokens` below `max_model_len` without
segmented prefill, `neuron_config` data-parallel sizes above 1, and decode
context parallelism. The model refuses a TP size that does not divide the 32
query heads, the 12288 MLP columns or the vocabulary, or that is neither a
divisor nor a multiple of the 8 KV heads.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 and validates its per-token logits against a HuggingFace reference. It needs
8 NeuronCores. It reads the checkpoint from `K2_HORIZON_CHECKPOINT_PATH` (a
local copy of the pinned revision), or downloads the pinned revision from the
HuggingFace hub (about 18 GB).

```bash
K2_HORIZON_CHECKPOINT_PATH=/path/to/K2-Horizon-7B VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/k2_horizon/test/integration/test_model.py \
    -v -s --timeout=10800 > /tmp/test_output.txt 2>&1
```

`test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]` run batch 1
and batch 4 (each prompt in 4 sequences) at a 2048-token model length, with
two short prompts and 16 decoded tokens per prompt, and compare the raw
logits with FP32 and BF16 HuggingFace references using the template's BF16
tolerance map. The test asserts `result.passed`. It raises the three timeouts
under Usage unless they are already set.

The HuggingFace reference is the checkpoint's own modeling code, which runs
on transformers 5.17 with `trust_remote_code=True`. The tokenizer has a token
for each of the 250624 model ids, but its `vocab_size` counts only the 250000
ids of the base vocabulary, so the test requests the logits of all 250624 ids
itself.

The test does not need the `pip install`: it registers the factory itself,
and the engine-core and worker processes inherit that registration through
the default `fork` start method (the test fails early under another
`VLLM_WORKER_MULTIPROC_METHOD`). Collect one contrib folder per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

The unit tests need no Neuron hardware and no weight download. They read the
metadata of the pinned revision (the config, the weight index, the tokenizer
files and the remote code, about 21 MB) from `K2_HORIZON_CHECKPOINT_PATH`, or
from the HuggingFace hub.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/k2_horizon/test/unit/ -v --timeout=3600
```

- `test_loading.py`: the plugin entry point, the pinned config and weight
  index, the tokenizer size, the config parse, every factory check, the TP
  head split at TP 1 to 16, the checkpoint mapping coverage, and a TP 2 and
  TP 8 load of a tiny random-weight checkpoint.
- `test_components.py`: the grouped RMSNorm against the remote
  `K2HorizonRMSNorm` (bit-exact in FP32 and BF16), a check that a single norm
  group moves the tiny model's logits past the end-to-end bound, the RoPE
  tables against the remote rotary embedding at positions 0 to 32767, the
  prefill KV write of padding slots, and layer-0 attention against the remote
  attention at TP 2 and TP 8, including a segmented prefill at TP 2.
- `test_tiny_e2e.py`: the full vLLM offline pipeline at TP 8 on the tiny
  checkpoint, with the raw logits checked against the remote HF model.

The attention and end-to-end cases run through both the NKI kernels in the
simulator (`NKI_SIMULATOR=1`) and the torch fallbacks, and require the L-inf
error against FP32 to be at most 5x that of the BF16 HF reference. This folder
has no `test/module/` directory.

The tests load `src/` through `test/_local_src.py` (by file location, as
`contrib_k2_horizon_src`), so they do not need the repository root on
`sys.path`. `test/conftest.py` puts `test/` on `sys.path` for that loader and
`test/k2_horizon_test_utils.py`, and shuts down the plugin's `MPExecutor`
worker pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-08)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `IFM/K2-Horizon-7B` at revision `4e551ff236eed827690a6804b6d360135347a835`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU | 65 passed, 0 failed, 0 skipped: 51 in `test_loading.py`, 12 in `test_components.py`, 2 in `test_tiny_e2e.py` |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 short prompts × 16 greedy tokens | PASSED (133.8 s), on the per-prompt two-way check (2/2 prompts) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (177.8 s), on the per-prompt two-way check (2/2 prompts) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/k2_horizon`; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | Passed (3/3 prompts), 32 completion tokens each; one batched request of the three prompts (`max_tokens` 16) returned a prefix of each completion |
| `vllm serve` long-prompt smoke | The same server; a 1,465-token prompt (a synthetic ledger of 56 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 1,465 prompt tokens, 512 completion tokens (1,977 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0087 at token 12 | 0.0111 at token 12 | 0.0144 at token 6 | 0.0148 at token 6 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0065 at token 9 | 0.0130 at token 8 | 0.0168 at token 8 | 0.0176 at token 8 | 0.0000 at token 6 (a tie) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0085 at token 12 | 0.0103 at token 14 | 0.0103 at token 14 | 0.0115 at token 6 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0057 at token 1 | 0.0104 at token 10 | 0.0128 at token 0 | 0.0151 at token 8 | 0.0000 at token 9 (a tie, in each row) |

Both cases pass on the per-prompt two-way check, 2/2 prompts within every
bound (Neuron against the CPU BF16 reference, token 0 the first generated
token, the same maxima in all 4 rows of `[4-2048]`). The aggregate σ-ratio is
0.9914 in `[1-2048]` and 0.9689 in `[4-2048]` (both ≤ 1.0), `agg_bc` is FAIL
in both, and `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. The capital of Germany is Berlin. The capital of Ita'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` |
| `def fibonacci(n):` | `' \n    if n <= 1: \n        return n\n    else: \n        return'` |

The long-prompt completion starts
`' The following is a detailed report summarizing the ledger b'` and lists
records depot by depot with the ledger's quantities, items and notes, but
gives some of them their record number as the day.

### Exceptions

- TP sizes other than 8 on Neuron (TP 2 and TP 8 run in the CPU unit tests),
  LNC 2, more than one node, Trn3, and other vLLM Neuron versions.
- Logit accuracy past two short prompts and 16 generated tokens, at batch sizes
  other than 1 and 4, and for batches of different prompts or long prompts.
- Model lengths other than 2048 on Neuron (the config allows 524,288), prompts
  longer than 1,465 tokens, prefix caching, and chunked prefill with segmented
  prefill (CPU unit tests only).
- Not supported: quantization and the FP8 KV cache, the MoE, MoVA,
  attention-gate, Q/K-norm and partial-RoPE options of the K2 Horizon config
  (all refused by the factory), LoRA, prompt embeddings and pipeline
  parallelism.
- Untested: speculative decoding, non-greedy on-device sampling and
  asynchronous scheduling.
- Other checkpoints, the offline `LLM(...)` example as written, chat-template
  prompts, dataset evaluation, latency and throughput.
