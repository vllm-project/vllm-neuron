# InternLM3 (internlm3-8b-instruct)

Serve [internlm3-8b-instruct](https://huggingface.co/internlm/internlm3-8b-instruct)
(`InternLM3ForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. It is a dense decoder with about 8.8B
parameters and the Llama layout: 48 layers, hidden size 4096, grouped-query
attention with 32 query and 2 KV heads of size 128, a SiLU gated MLP of size
10240, RoPE with theta 50,000,000 and dynamic NTK scaling over 32768
positions, and a 128512-entry vocabulary with an untied LM head.
`src/README.md` describes the implementation, the kernels and the status of
each feature.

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
registers `InternLM3ForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM maps `InternLM3ForCausalLM` to
its own Llama class; while this folder is installed, the Neuron
implementation replaces that class for every checkpoint with this
architecture string. `pip uninstall vllm-neuron-contrib-internlm3` removes it.

The checkpoint ships its own config and tokenizer code, so every command
below passes `--trust-remote-code` (`trust_remote_code=True`).

### Serve with the OpenAI-compatible server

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

- The three timeouts (defaults 600 s, 600 s and 300 s) give the first start
  time to compile the 48-layer graphs.
- `--host 127.0.0.1` keeps the server local; it listens on port 8000.
- TP 4 at LNC 1 puts 8 query heads and 1 KV head on each rank. LNC 1 is the
  0.32.0.1.3.0 default; it is set explicitly because a Kubernetes Neuron
  device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-num-batched-tokens` equals the model length, so every prompt
  prefills in one step into the single 2048-token prefill bucket. Without
  segmented prefill (`kv_segment_size_buckets`) the factory refuses a smaller
  value, and the engine refuses to start with prefix caching on.
- With `all_greedy` the server samples greedily for every request.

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

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("InternLM3ForCausalLM", InternLM3ForCausalLM)`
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
| Trn2 | Working (TP 4, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only, on one
`trn2.48xlarge`. Everything outside the tested cell is untested, not known to
be broken.

## Example Checkpoints

- <https://huggingface.co/internlm/internlm3-8b-instruct> at revision
  `28c99415adaf61767bd1c619f4f99f308fdfd223`, the revision that the tests and
  the commands above pin (BF16, about 17.6 GB, Apache 2.0 license).

Other `InternLM3ForCausalLM` checkpoints are untested. The factory
(`src/factory.py`) raises a `ValueError` for a non-BF16 or quantized
checkpoint, a `hidden_act` other than `silu`, `qkv_bias` or `bias` set, tied
word embeddings, a RoPE type other than `default` and `dynamic`, a model
length above 32768 (see `src/README.md`, "RoPE"), a KV cache dtype other than
BF16, `max_num_batched_tokens` below `max_model_len` without segmented
prefill, `neuron_config` data-parallel sizes above 1, and decode context
parallelism. The model refuses a TP size that does not divide the 32 query
heads, the 10240 MLP columns or the vocabulary, or that is neither a divisor
nor a multiple of the 2 KV heads.

## Testing

The integration test serves the model through vLLM on Neuron at TP 4 and LNC
1 and validates its per-token logits against a HuggingFace reference. It needs
4 NeuronCores. It reads the checkpoint from `INTERNLM3_CHECKPOINT_PATH` (a
local copy of the pinned revision), or downloads the pinned revision from the
HuggingFace hub (about 18 GB).

```bash
INTERNLM3_CHECKPOINT_PATH=/path/to/internlm3-8b-instruct VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/internlm3/test/integration/test_model.py \
    -v -s --timeout=7200 > /tmp/test_output.txt 2>&1
```

`test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]` run batch 1
and batch 4 (each prompt in 4 sequences) at a 2048-token model length, with
two short prompts and 16 decoded tokens per prompt, and compare the raw
logits with FP32 and BF16 HuggingFace references using the template's BF16
tolerance map. The test asserts `result.passed`. It raises the three timeouts
under Usage unless they are already set.

The remote modeling code does not import with transformers 5.17 (it imports
`LossKwargs` from `transformers.utils`), so the HuggingFace reference is the
transformers `LlamaForCausalLM` on the same weights and RoPE settings;
`test_llama_reference_matches_remote_code` checks on CPU that both give the
same logits. The model scores 128512 ids and the tokenizer decodes 128133, so
the test requests the logits of all 128512 ids.

The test does not need the `pip install`: it registers the factory itself,
and the engine-core and worker processes inherit that registration through
the default `fork` start method (the test fails early under another
`VLLM_WORKER_MULTIPROC_METHOD`). Collect one contrib folder per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

The unit tests need no Neuron hardware and no weight download. They read the
metadata of the pinned revision (about 3 MB) from `INTERNLM3_CHECKPOINT_PATH`,
or from the HuggingFace hub.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/internlm3/test/unit/ -v --timeout=1800
```

- `test_loading.py`: the plugin entry point, the pinned config and weight
  index, the remote tokenizer, the config parse, every factory check, the TP
  head split at TP 2, 4 and 8, the checkpoint mapping coverage, and a TP 2 and
  TP 4 load of a tiny random-weight checkpoint.
- `test_components.py`: the Llama reference against the remote modeling
  code, the RoPE tables against the remote rotary embedding at positions 0 to
  32767, the prefill KV write of padding slots, and layer-0 attention against
  HF at TP 2 and TP 4, including a segmented prefill at TP 2.
- `test_tiny_e2e.py`: the full vLLM offline pipeline at TP 4 on the tiny
  checkpoint, with the raw logits checked against the HF Llama reference.

The attention and end-to-end cases run through both the NKI kernels in the
simulator (`NKI_SIMULATOR=1`) and the torch fallbacks, and require the L-inf
error against FP32 to be at most 5x that of the BF16 HF reference. This folder
has no `test/module/` directory.

The tests load `src/` through `test/_local_src.py` (by file location, as
`contrib_internlm3_src`), so they do not need the repository root on
`sys.path`. `test/conftest.py` puts `test/` on `sys.path` for that loader and
`test/internlm3_test_utils.py`, and shuts down the plugin's `MPExecutor`
worker pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint `internlm/internlm3-8b-instruct` at revision
`28c99415adaf61767bd1c619f4f99f308fdfd223`: a local snapshot through
`INTERNLM3_CHECKPOINT_PATH` for the tests, and the Hub id with `--revision`
for the server. The integration test and the server ran with
`VLLM_NEURON_BACKEND=neuron_native` and the three timeouts under Usage, and
pytest with `--timeout=14400`. The environment had
`NEURON_LOGICAL_NC_CONFIG=2`; `"logical_nc_config": 1` took precedence, and
every worker logs LNC 1, 12.00 GiB of HBM per logical NeuronCore and 4.15 GiB
of model weights per rank. vLLM logs a KV cache of 144,672 tokens.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, default `neuron_native` route | 61 passed, 0 failed, 0 skipped (80.25 s): 49 in `test_loading.py`, 10 in `test_components.py`, 2 in `test_tiny_e2e.py` |
| `test_model_accuracy[1-2048]` | TP 4, LNC 1, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts of 7 and 13 tokens × 16 greedy tokens | PASSED (154.474 s), 2/2 prompts within every `TOL_MAP` bound |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (132.615 s), 2/2 prompts within every `TOL_MAP` bound |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/internlm3` | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, a 1,454-token prompt (a synthetic ledger of 42 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: one prefill step, 512 completion tokens, `finish_reason` `length`, 9.2 s |

Engine start took 76.94 s and 71.26 s in the two integration cases and
76.72 s for the server, mostly graph compilation.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0061 at token 15 | 0.0063 at token 10 | 0.0068 at token 5 | 0.0068 at token 5 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0062 at token 11 | 0.0068 at token 4 | 0.0084 at token 10 | 0.0097 at token 10 | 0.0000 (one divergence, at token 7) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0061 at token 15 | 0.0063 at token 10 | 0.0068 at token 5 | 0.0068 at token 5 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0062 at token 11 | 0.0068 at token 4 | 0.0084 at token 10 | 0.0097 at token 10 | 0.0000 (one divergence, at token 7, in each row) |

Neuron against the CPU BF16 reference; token is the generated token (0 is the
first), and the per-row maxima are the same in all 4 rows of `[4-2048]`. At
generated token 7 of prompt 2, Neuron's greedy token is not the CPU BF16
argmax, but Neuron's logits for the two tokens tie (gap 0.0000), within the
1-ULP bound.

Aggregate σ-ratio 0.9965 ≤ 1.0 in both cases. `agg_bc` FAIL in both: the
cross-prompt Bhattacharyya coefficient is below 0.99 at 7 of the 16 generated
tokens (lowest 0.9550, token 4). `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are
2/2 in both cases. The test asserts only `result.passed`.

Error against the FP32 reference (max over the 16 generated tokens of batch
row 0, with the token where it peaks; `[1-2048]` and `[4-2048]` give the same
values):

| Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|
| 1/2 | 0.0082 (token 1) | 0.0088 (token 1) | 1.07x | 0.0158 (token 14) | 0.0162 (token 1) | 1.03x |
| 2/2 | 0.0097 (token 10) | 0.0100 (token 10) | 1.03x | 0.0315 (token 10) | 0.0306 (token 10) | 0.97x |

Token by token, the Neuron error is below 1.5 × the CPU BF16 error at every
generated token; the largest ratios are 1.34x in L-inf (prompt 2, token 9)
and 1.45x in L2 (prompt 1, token 4).

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. One more
request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.Paris is the capital of France. It is a city that is '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\r\n    if n == 0:\r\n        return 0\r\n    elif n == 1:\r\n      '` |

The long-prompt completion starts
`' The ledger provides a detailed record of trade activities a'`; that smoke
checks only the token counts and the finish reason.

### Exceptions

- TP sizes other than 4 on Neuron (TP 2 and TP 4 run in the CPU unit tests,
  TP 8 is only built there), LNC 2, more than one node, Trn3, and vLLM Neuron
  versions other than 0.32.0.1.3.0 are untested.
- Logit accuracy is validated only for the two short prompts (7 and 13
  tokens). Model lengths other than 2048, up to 32768, are untested on Neuron;
  longer model lengths are refused.
- The logit test puts the same prompt in every batch row; batch sizes other
  than 1 and 4, and batches of different prompts, are not compared with a
  reference.
- Chunked prefill with segmented prefill runs only in the CPU unit tests.
- Not supported: quantization, the FP8 KV cache, LoRA, prompt embeddings and
  pipeline parallelism. Untested: prefix caching, speculative decoding,
  non-greedy on-device sampling and asynchronous scheduling.
- The offline `LLM(...)` example was not run as written; the `[4-2048]`
  integration case builds an equivalent engine with its own registration and
  the logit-capture arguments.
- Chat-template prompts, dataset evaluation, latency and throughput are not
  measured.
