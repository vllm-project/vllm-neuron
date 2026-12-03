# Apertus (Apertus-8B-Instruct-2509)

Serve [Apertus-8B-Instruct-2509](https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509)
(`ApertusForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. Apertus is a dense decoder with 32
layers, grouped-query attention (32 query and 8 KV heads of size 128) with an
RMSNorm on each Q and K head before RoPE, an MLP with no gate projection and
the xIELU activation (four learned scalars per layer), Llama 3 RoPE scaling
with theta 12,000,000, and an untied 131072-entry LM head. The implementation
is in `src/`, and `src/README.md` describes the kernels and the per-feature
status.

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
registers `ApertusForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM has its own `ApertusForCausalLM`
class; while this folder is installed, the Neuron implementation replaces it
for every checkpoint with this architecture string
(`pip uninstall vllm-neuron-contrib-apertus` removes it). The factory raises a
`ValueError` for settings it does not implement (see Example Checkpoints).

### Serve with the OpenAI-compatible server

This is the command of the tested serve run:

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

- The three timeouts (engine start, graph compile, model execution; defaults
  600 s, 600 s and 300 s) leave room for the first compile of the 32-layer
  graphs.
- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--revision` pins the weights and the tokenizer to the tested revision.
- TP 8 at `"logical_nc_config": 1` gives each rank 4 query heads, 1 KV head
  and 2688 of the 21504 MLP columns. LNC 1 is the 0.32.0.1.3.0 default; the
  key sets it explicitly because a Kubernetes Neuron device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-num-batched-tokens` equals `--max-model-len`, so every prompt
  prefills in one step, and `num_batched_tokens_buckets: [2048]` compiles one
  prefill graph. Without segmented prefill (`kv_segment_size_buckets`) the
  factory refuses a smaller `--max-num-batched-tokens`, and the engine
  refuses prefix caching, hence `--no-enable-prefix-caching`.
- `all_greedy` makes the server sample greedily for every request.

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

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("ApertusForCausalLM", ApertusForCausalLM)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). The registration reaches the engine
core and the workers only through the default `fork` start method.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 8, LNC 1) | Not tested |

## Example Checkpoints

- <https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509> at revision
  `b946d40447b2b597999b9c86d44bee0b452c919f`, which the tests and the commands
  above pin (BF16, about 16.1 GB). The model card lists the Apache 2.0
  license; the repository also ships an acceptable use policy
  (`USAGE_POLICY.md`).

Other `ApertusForCausalLM` checkpoints are untested. The factory refuses, with
a `ValueError`:

- a non-BF16 checkpoint, a `quantization_config`, or a `neuron_config`
  quantization other than `bf16`;
- a `hidden_act` other than `xielu`, `attention_bias`, `mlp_bias`,
  `post_norm`, `qk_norm: false` or tied word embeddings;
- a RoPE type other than `default` and `llama3`;
- a KV cache dtype other than BF16, or `fp8_packed_kv`;
- `max_num_batched_tokens` below `max_model_len` without segmented prefill;
- `neuron_config` data-parallel sizes above 1, and decode context
  parallelism.

The model also refuses a TP size that does not divide the 32 query heads, the
21504 MLP columns or the vocabulary, or that is neither a divisor nor a
multiple of the 8 KV heads.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 and validates its logits against a HuggingFace reference. It needs 8
NeuronCores on one `trn2.48xlarge`. It reads the checkpoint from
`APERTUS_CHECKPOINT_PATH` (a local copy of the pinned revision) or downloads
the pinned revision from the HuggingFace hub (about 16 GB):

```bash
APERTUS_CHECKPOINT_PATH=/path/to/Apertus-8B-Instruct-2509 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/apertus/test/integration/test_model.py \
    -v -s --timeout=7200 > /tmp/test_output.txt 2>&1
```

It has two cases, `[1-2048]` and `[4-2048]` (batch 1 and batch 4 at a
2048-token model length, each prompt prefilled in one step), and two prompts
defined in the test file. It validates the raw logits of 16 decoded tokens
per prompt with `multi_prompt_logit_validation` and the template's BF16
tolerance map, and asserts `result.passed` (every prompt within the map, or
an aggregate check passing). The reference is the transformers
`ApertusForCausalLM`, with no remote code. The test sets the three timeouts
under Usage unless they are already set.

The test does not need the `pip install`: it registers the factory itself
before it builds the engine, and the engine core and workers inherit the
registration through the default `fork` start method. It fails early when
`VLLM_WORKER_MULTIPROC_METHOD` names another method.

### Unit tests (CPU mode)

The unit tests need no Neuron hardware and no weight download. They read the
config, the weight index and the tokenizer of the pinned revision (about
17 MB) from `APERTUS_CHECKPOINT_PATH` or the HuggingFace hub.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/apertus/test/unit/ -v --timeout=1800
```

- `test_loading.py` (47 tests): plugin registration and vLLM's model
  protocol, the pinned config and tokenizer, the config parse, each factory
  refusal, the TP head split and weight shapes at TP 1, 2, 4, 8 and 16, the
  checkpoint mapping coverage, the xIELU scalar loader, and a TP 2 and TP 4
  load of a tiny random-weight checkpoint checked against the safetensors
  files.
- `test_components.py` (22 tests): the RoPE tables against transformers at
  positions 0 to 65535, the xIELU math, the two NKI kernels in the NKI
  simulator at the TP 8 per-rank shapes, the prefill KV write of padding
  slots, and the layer-0 MLP (TP 2), attention (TP 1, 2 and 4, prefill and
  decode) and segmented prefill (TP 2) against the transformers modules.
- `test_tiny_e2e.py` (2 tests): the full vLLM offline pipeline at TP 2 on the
  tiny checkpoint, with the raw logits checked against the transformers
  `ApertusForCausalLM`.

The MLP, attention and end-to-end cases run once through the NKI kernels in
the simulator and once through the torch fallbacks, and pass when the L-inf
error against FP32 is at most 5x that of the BF16 transformers module (with a
floor of 1% of the largest FP32 value). At TP 2 the tiny checkpoint has the
per-rank head split and MLP size of Apertus-8B at TP 8. There is no
`test/module/` directory; the component comparisons run in CPU mode in
`test_components.py`.

All tests reach `src/` through `test/_local_src.py`, which loads it by file
location under the module name `contrib_apertus_src`, so no test needs the
repository root on `sys.path`. `test/apertus_test_utils.py` holds the shared
helpers, and `test/conftest.py` puts `test/` on `sys.path` and shuts down the
plugin's `MPExecutor` worker pool at the end of the session. Collect one
contrib model folder per pytest invocation, or pass `--import-mode=importlib`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint revision `b946d40447b2b597999b9c86d44bee0b452c919f`: a local
snapshot through `APERTUS_CHECKPOINT_PATH` for the tests, the Hub id with
`--revision` for the server. `neuron-ls` reports LNC 2 for the instance; the
integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1`, and
every worker logs LNC 1, 12.00 GiB of HBM per logical NeuronCore and 1.88 GiB
of model weights per rank. vLLM logs a KV cache of 217,024 tokens. Both ran
with `VLLM_NEURON_BACKEND=neuron_native` and the timeouts under Usage.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, host CPU of the instance | 71 passed, 0 failed, 0 skipped (42.31 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts of 7 and 12 tokens × 16 greedy tokens | PASSED (177.644 s) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (286.816 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/apertus` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, one 1,444-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: one prefill step, 512 completion tokens, `finish_reason` `length`, 8.0 s |

Engine start took 68.42 s and 68.80 s for the two integration cases and
71.49 s for the server, almost all of it graph compilation.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0136 at token 6 | 0.0179 at token 14 | 0.0344 at token 14 | 0.0183 at token 0 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0233 at token 6 | 0.0444 at token 0 | 0.0444 at token 0 | 0.0386 at token 11 | 0.0000 (one divergence, at token 11) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0136 at row 2, token 6 | 0.0191 at row 3, token 6 | 0.0360 at row 2, token 14 | 0.0198 at row 2, token 14 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0239 at row 2, token 6 | 0.0444 at row 0, token 0 | 0.0444 at row 0, token 0 | 0.0431 at row 0, token 11 | 0.1250 at row 1 (one divergence in each row, at token 11) |

Neuron against the CPU BF16 reference (FP32 baseline), 16 generated tokens
per prompt and batch row; token 0 is the first generated token. Both cases
pass on the per-prompt two-way check. The divergence at token 11 of prompt 2
has a Neuron logit gap of 0.0000 between the two tokens in every row except
row 1 of `[4-2048]` (0.1250), each within 1 BF16 ULP. Aggregate σ-ratio
0.8713 (`[1-2048]`) and 0.8676 (`[4-2048]`), both ≤ 1.0. Informational, not
asserted: `pp_max_l2_1.5x` and `pp_max_linf_1.5x` 2/2 in both cases, `agg_bc`
FAIL in both.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt.
One request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output.

| Prompt | Start of the completion (first 60 characters) |
|---|---|
| `The capital of France is` | `" Paris, which is also the country's largest city. not only i"` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\r\n    if n == 0:\n        return 0\n    elif n == 1:\n        r'` |

The long-prompt smoke (a synthetic ledger of 46 records and a request for a
report) checks the token counts and the finish reason only. Its completion
starts `' Here is a detailed report summarizing the ledger above, dep'`.

### Exceptions

- **Tested on device:** TP 8 at LNC 1 on one `trn2.48xlarge`, model length
  2,048, batch 1 and 4. Other TP sizes run only in the CPU unit tests (TP 1,
  2 and 4; TP 16 is only built). LNC 2, multiple nodes, Trn3 and other vLLM
  Neuron versions are untested.
- **Context length:** logit accuracy is checked on the two short prompts
  only. Model lengths other than 2,048 (up to 65536) and positions past the
  8192-token original context of the Llama 3 RoPE scaling are untested on
  Neuron; the CPU unit tests check the RoPE tables to position 65535.
- **Batches:** the logit test puts the same prompt in every batch row; mixed
  batches and other batch sizes are not compared with a reference.
- **Segmented (chunked) prefill** runs only in the CPU unit tests.
- **Not supported:** quantization and the FP8 KV cache (both refused), LoRA,
  prompt embeddings, pipeline parallelism.
- **Untested:** prefix caching, speculative decoding, non-greedy sampling,
  asynchronous scheduling and chat-template prompts.
- **Offline example:** not run as written. The `[4-2048]` integration case
  builds `LLM(...)` with the same parallelism, length, batch, LNC and prefill
  bucket, plus its own registration, one decode bucket and the logit-capture
  arguments.
- **No accuracy-benchmark score and no performance figures.**
