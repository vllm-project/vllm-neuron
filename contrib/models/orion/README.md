# Orion (Orion-14B-Base)

Serve [Orion-14B-Base](https://huggingface.co/OrionStarAI/Orion-14B-Base)
(`OrionForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. It is a dense decoder with about
14.5B parameters: 40 layers, hidden size 5120, multi-head attention with 40
query and 40 KV heads of size 128, LayerNorm with a weight and a bias, a SiLU
gated MLP of size 15360, RoPE with theta 10000 over 4096 positions, and an
84608-entry vocabulary with an untied LM head. `src/README.md` describes the
implementation, the kernels and the status of each feature.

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
pip install -e contrib/models/orion
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `OrionForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM ships its own
`OrionForCausalLM` class; while this folder is installed, the Neuron
implementation replaces that class for every checkpoint with this
architecture string. `pip uninstall vllm-neuron-contrib-orion` removes it.

The checkpoint ships its own config and tokenizer code, so every command
below passes `--trust-remote-code` (`trust_remote_code=True`). Its weights are
PyTorch `.bin` shards, which `src/bin_checkpoint.py` reads (see
`src/README.md`, "Weight loading").

### Serve with the OpenAI-compatible server

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve OrionStarAI/Orion-14B-Base \
    --revision b988a511e9c880a465e704c57e3f297a3e7ef282 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [4096]}}'
```

- The three timeouts (defaults 600 s, 600 s and 300 s) leave headroom for
  the first compile of the 40-layer graphs, which took about 100 s per engine
  start in the validation run.
- `--host 127.0.0.1` keeps the server local; it listens on port 8000.
- TP 8 at LNC 1 puts 5 query heads and 5 KV heads on each rank and uses 8
  logical NeuronCores (8 physical cores) of the 128 logical cores that a
  `trn2.48xlarge` has at LNC 1. LNC 1 is the 0.32.0.1.3.0 default; it is set
  explicitly because a Kubernetes Neuron device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-model-len 4096` is the context length of the checkpoint
  (`max_position_embeddings`). `--max-num-batched-tokens` equals it, so every
  prompt prefills in one step into the single 4096-token prefill bucket.
  Without segmented prefill (`kv_segment_size_buckets`) the factory refuses a
  smaller value.
- With `all_greedy` the server samples greedily for every request.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "OrionStarAI/Orion-14B-Base",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="OrionStarAI/Orion-14B-Base",
    revision="b988a511e9c880a465e704c57e3f297a3e7ef282",
    trust_remote_code=True,
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=4096,
    max_num_batched_tokens=4096,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [4096],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("OrionForCausalLM", OrionForCausalLM)` before
you construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)).
That registration reaches vLLM's engine-core and worker processes only
through the default `fork` start method; with
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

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

- <https://huggingface.co/OrionStarAI/Orion-14B-Base> at revision
  `b988a511e9c880a465e704c57e3f297a3e7ef282`, the revision that the tests and
  the commands above pin (BF16, about 29.0 GB in two `.bin` shards). The model
  weights are under the Orion-14B Series Models Community License Agreement,
  which requires a registration with the licensor for commercial use; the
  checkpoint's code files are Apache 2.0.

Other `OrionForCausalLM` checkpoints are untested. The factory
(`src/factory.py`) raises a `ValueError` for a non-BF16 or quantized
checkpoint, a `hidden_act` other than `silu`, `attention_bias` set, tied word
embeddings, any `rope_scaling`, `pretraining_tp` other than 1, a KV cache
dtype other than BF16, `max_num_batched_tokens` below `max_model_len` without
segmented prefill, `neuron_config` data-parallel sizes above 1, and decode
context parallelism. The model refuses a TP size that does not divide the 40
heads, the 15360 MLP columns or the 84608-entry vocabulary, or that leaves
fewer than 2 KV heads on a rank; TP 1, 2, 4 and 8 pass these checks. The
weight loader reads `pytorch_model*.bin` shards only.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 and validates its per-token logits against a reference on the host CPU. It
needs 8 NeuronCores. It reads the checkpoint from `ORION_CHECKPOINT_PATH` (a
local copy of the pinned revision), or downloads the pinned revision from the
HuggingFace hub (about 29 GB).

```bash
ORION_CHECKPOINT_PATH=/path/to/Orion-14B-Base VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/orion/test/integration/test_model.py \
    -v -s --timeout=10800 > /tmp/test_output.txt 2>&1
```

`test_model_accuracy[1-4096]` and `test_model_accuracy[4-4096]` run batch 1
and batch 4 (each prompt in 4 sequences) at a 4096-token model length, with
two short prompts (`The color of the sky is` and
`A short summary of the history of the printing press:`) and 16 decoded
tokens per prompt, and compare the raw logits with FP32 and BF16 references
using the template's BF16 tolerance map. The test asserts `result.passed`. It
raises the three timeouts under Usage unless they are already set.

The remote modeling code does not import with transformers 5.17 (it imports
`is_flash_attn_available` from `transformers.utils`), and transformers has no
built-in Orion model. The reference is therefore `OrionReference` in
`test/orion_test_utils.py`, a PyTorch transcription of the HF modeling code
of the pinned revision (LayerNorm with bias, `rotate_half` RoPE, FP32
softmax), with its own golden cache key. The tokenizer decodes all 84608 ids
that the model scores.

The test does not need the `pip install`: it registers the factory itself,
and the engine-core and worker processes inherit that registration through
the default `fork` start method (the test fails early under another
`VLLM_WORKER_MULTIPROC_METHOD`). Collect one contrib folder per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

The unit tests need no Neuron hardware and no weight download. They read the
metadata of the pinned revision (about 3 MB) from `ORION_CHECKPOINT_PATH`, or
from the HuggingFace hub.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/orion/test/unit/ -v --timeout=1800
```

- `test_loading.py`: the plugin entry point, the pinned config and weight
  index, the remote tokenizer, the config parse, every factory check, the TP
  head split, the weight shapes at TP 2, 4 and 8, the checkpoint mapping
  coverage, the `.bin` reader, and a TP 2 load of a tiny random-weight
  checkpoint.
- `test_components.py`: the LayerNorm against `torch.nn.LayerNorm`, the RoPE
  tables at positions 0 to 4095, the prefill KV write of padding slots, and
  layer-0 attention against the reference at TP 2 (5 query and 5 KV heads
  per rank, the per-rank head count of TP 8), including a segmented prefill.
- `test_tiny_e2e.py`: the full vLLM offline pipeline at TP 2 on the tiny
  checkpoint, with the raw logits checked against the reference.

The attention and end-to-end cases run through both the NKI kernels in the
simulator (`NKI_SIMULATOR=1`) and the torch fallbacks, and require the L-inf
error against FP32 to be at most 5x that of the BF16 reference. This folder
has no `test/module/` directory.

The tests load `src/` through `test/_local_src.py` (by file location, as
`contrib_orion_src`), so they do not need the repository root on `sys.path`.
`test/conftest.py` puts `test/` on `sys.path` for that loader and
`test/orion_test_utils.py`, and shuts down the plugin's `MPExecutor` worker
pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `OrionStarAI/Orion-14B-Base` at revision `b988a511e9c880a465e704c57e3f297a3e7ef282`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU | 55 passed, 0 failed, 0 skipped (60.7 s) |
| `test_model_accuracy[1-4096]` | TP 8, LNC 1, BF16, batch 1, model length 4,096, 2 short prompts × 16 greedy tokens, single-step prefill | PASSED in 227.6 s, on the per-prompt two-way check (2/2 prompts) |
| `test_model_accuracy[4-4096]` | The same, batch 4 (each prompt in all 4 rows) | PASSED in 206.5 s, on the per-prompt two-way check (2/2 prompts) |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | Passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server; a 3,001-token prompt (a synthetic ledger of 104 trade records and a request for a report), `max_tokens` 1024, `temperature` 0, `ignore_eos` | Passed: 3,001 prompt tokens, 1,024 completion tokens (4,025 of the 4,096 positions), `finish_reason` `length`, 16.6 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2, `The color of the sky is` | PASSED | 0.0058 at token 15 | 0.0062 at token 0 | 0.0062 at token 0 | 0.0067 at token 15 | 0.0000 (none) |
| `[1-4096]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0052 at token 8 | 0.0061 at token 7 | 0.0061 at token 7 | 0.0068 at token 7 | 0.0000 at token 7 (a tie) |
| `[4-4096]` | 1/2, `The color of the sky is` | PASSED | 0.0057 at token 13 | 0.0062 at token 0 | 0.0062 at token 0 | 0.0065 at token 11 | 0.0000 (none) |
| `[4-4096]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0074 at token 1 | 0.0074 at token 1 | 0.0078 at token 9 | 0.0078 at token 9 | 0.0000 at token 7 (a tie, in each row) |

Neuron against the CPU BF16 reference; token 0 is the first generated token.
At token 7 of prompt 2, Neuron's greedy token differs from the reference's,
and the Neuron logits of the two tokens are equal (gap 0.0000, within the
1-ULP bound); validation continues along the reference tokens. Every
generated token is within the bounds (16 per prompt at batch 1, 64 at batch
4), and in `[4-4096]` the per-row maxima are the same in all 4 rows. Both
cases pass on the per-prompt two-way check (2/2 prompts). The aggregate
σ-ratio is 0.7458 in `[1-4096]` and 0.9539 in `[4-4096]` (both ≤ 1.0), and
`agg_bc` is FAIL in both.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, batch row 0). The test asserts only `result.passed`; the reported
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both cases:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2 | 0.0060 | 0.0053 | 0.88x | 0.0100 | 0.0091 | 0.91x |
| `[1-4096]` | 2/2 | 0.0055 | 0.0039 | 0.71x | 0.0085 | 0.0061 | 0.72x |
| `[4-4096]` | 1/2 | 0.0060 | 0.0072 | 1.20x | 0.0100 | 0.0090 | 0.90x |
| `[4-4096]` | 2/2 | 0.0055 | 0.0047 | 0.85x | 0.0085 | 0.0081 | 0.95x |

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris.\nThe capital of France is Paris.\nThe capital of Franc'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,'` |
| `def fibonacci(n):` | `'\n if n <= 1:\n return n\n else:\n return fibonacci(n-1) + fibon'` |

One more request with all three prompts (`max_tokens` 16) returned the start
of each output above. The long-prompt completion starts
`'\nThe ledger above contains a record of trade activity at var'`, and its
last 200 characters list records in ledger order with the ledger's day
numbers, but give each one as `inspected 193 units of timber`.

### Exceptions

- **Untested on Neuron:** TP 1, 2 and 4 (TP 2 runs in the CPU unit tests, and
  TP 4 is only built there), LNC 2, more than one node, Trn3, and vLLM Neuron
  versions other than 0.32.0.1.3.0.
- **Lengths and batches:** only a 4096-token model length on Neuron. Logit
  accuracy covers two short prompts and 16 generated tokens at batch 1 and 4,
  with the same prompt in every row; the 1,024-token long-prompt completion
  and the three-prompt request have no reference check, and prompts longer
  than 3,001 tokens are untested.
- **Prefill:** single-step prefill only on Neuron; chunked prefill with
  segmented prefill runs in the CPU unit tests only.
- **Not supported:** quantization and the FP8 KV cache (both refused), LoRA,
  prompt embeddings, pipeline parallelism and `.safetensors` checkpoints.
- **Untested:** prefix caching, speculative decoding, non-greedy on-device
  sampling and asynchronous scheduling.
- **Not run:** the offline `LLM(...)` example as written (the integration test
  builds its own), other checkpoints, dataset evaluation, latency and
  throughput.
