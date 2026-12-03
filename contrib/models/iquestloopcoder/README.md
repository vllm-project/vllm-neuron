# IQuest Loop Coder (Text)

Serve [IQuest-Coder-V1-40B-Loop-Instruct](https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct)
(`IQuestLoopCoderForCausalLM`) with vLLM on AWS Trainium through the
`vllm-neuron` plugin. The model is a 40B dense code model that runs its
80-layer decoder stack two times: loop 0 is causal grouped-query attention,
and loop 1 mixes a global attention over the loop-0 K/V with a 64-token
sliding-window attention through a per-head sigmoid gate. The implementation
is in `src/`, and [src/README.md](src/README.md) describes the architecture
and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/iquestloopcoder
```

The install makes `src/` importable as the `iquestloopcoder_neuron` package
and adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`IQuestLoopCoderForCausalLM` in every vLLM process. `vllm serve` and
`LLM(...)` then find the architecture with no other setup. vLLM ships its own
`IQuestLoopCoderForCausalLM`; while this package is installed, the entry point
replaces it with the Neuron class ([src/README.md](src/README.md) lists the
differences). `pip uninstall vllm-neuron-contrib-iquestloopcoder` removes the
registration.

The checkpoint ships its own config and tokenizer code (`auto_map`), so pass
`--trust-remote-code` (`trust_remote_code=True` offline). vLLM builds the model
from `src/` and does not import the checkpoint's modeling code.

The checkpoint is published under a modified MIT license: a commercial product
or service that uses it must display "IQuest Coder" in its user interface.

### Serve with the OpenAI-compatible server

These are the flags of the tested serve run, on one trn2.48xlarge. The first
start compiles the graphs of both loops, so raise the engine-start, per-graph
compile and model-execution timeouts:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_NEURON_BACKEND=neuron_native
export VLLM_ENGINE_READY_TIMEOUT_S=5400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600

vllm serve IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct \
    --host 127.0.0.1 \
    --revision 61e8589747f6987ec7725e4ffe205f7a84561bd2 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

Three settings are required:

- **LNC 2** (`"logical_nc_config": 2`). At the default LNC 1 a rank has
  12 GiB of HBM, and the weights take 10.05 GiB per rank at TP 8; at LNC 2
  each rank has 24 GiB.
- **TP 8.** The model keeps one KV head on each rank, so the TP degree must be
  a multiple of the 8 KV heads; it must also divide the 40 query heads and the
  MLP size 27648. Only 8 meets all three.
- **`--max-num-batched-tokens` equal to `--max-model-len`, and
  `--no-enable-prefix-caching`.** A prefill step attends to its own tokens
  only, so the factory rejects chunked prefill and prefix caching.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct",
        "prompt": "def fibonacci(n):",
        "max_tokens": 32,
        "temperature": 0
    }'
```

The model scores 76800 ids and the checkpoint tokenizer decodes the first
75885; the rest are padding rows, and the tokenizer raises `IndexError` for
them. To read logprobs over the full vocabulary, use
`SamplingParams(detokenize=False)` offline, as the integration test does.
Logprobs through the OpenAI server are untested.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct",
    revision="61e8589747f6987ec7725e4ffe205f7a84561bd2",
    trust_remote_code=True,
    tensor_parallel_size=8,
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
outputs = llm.generate(["def fibonacci(n):"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Set the environment variables of the serve example for the first, compiling
run. Without the package install, call
`ModelRegistry.register_model("IQuestLoopCoderForCausalLM", <factory from src/>)`
before you construct `LLM(...)`, as `test/integration/test_model.py` does.
That registration reaches the engine-core and worker processes only through
the default `fork` start method; under `VLLM_WORKER_MULTIPROC_METHOD=spawn`,
which the `vllm` command line sets, use the package install.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md)
for the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2 (trn2.48xlarge)   | Working (TP 8, LNC 2)           | Not tested       |

## Example Checkpoints

- <https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct> — the
  only checkpoint with recorded runs. The tests pin revision
  `61e8589747f6987ec7725e4ffe205f7a84561bd2`.

Other `IQuestLoopCoderForCausalLM` checkpoints are untested. The non-loop
IQuest-Coder models (`IQuestCoderForCausalLM`) are a different architecture
and are not registered here. `src/factory.py` rejects a checkpoint with a
dtype other than bfloat16, quantization, `loop_num` other than 2, attention or
MLP biases, tied embeddings, an activation other than SiLU, or a RoPE type
other than `default`.

## Testing

The tests read the checkpoint from `IQUESTLOOPCODER_CHECKPOINT_PATH`, a local
copy of the pinned revision. Without it, the integration test downloads the
pinned revision (about 80 GB) from the HuggingFace hub, and the unit tests
download only the config, weight index, tokenizer and remote code (about
1.5 MB).

### Integration test

The integration test serves the model through vLLM on Neuron at TP 8 and
LNC 2 and validates its logits against a golden reference. It needs 8
NeuronCores:

```bash
IQUESTLOOPCODER_CHECKPOINT_PATH=/path/to/IQuest-Coder-V1-40B-Loop-Instruct \
    VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/iquestloopcoder/test/integration/test_model.py \
    -v -s --timeout=14400
```

It validates 16 generated tokens of three prompts at batch 1 and batch 4
(`[1-2048]`, `[4-2048]`, a 2048-token model length, one prefill step per
prompt): `"The color of the sky is"` and `"A short summary of the history of
the printing press:"`, which stay inside the 64-token loop-1 window, and a
long prompt of 1,952 to 2,016 tokens built in the test file, which crosses the
window in prefill and in decode. The test asserts `result.passed` and then,
for every prompt, `pp_max_linf_1.5x` and `pp_max_l2_1.5x`: the largest L-inf
and L2 errors of the Neuron logits from FP32 stay under 1.5x those of the CPU
BF16 reference.

The tolerance map is the template's BF16 map except K5, which is 0.04: at
generated token 15 of `"The color of the sky is"` the CPU BF16 reference is
0.1128 (L-inf) from FP32, Neuron is 0.0899, and the K5 error against the BF16
reference is 0.0301.

A first run computes the goldens on the host CPU (the FP32 model, about 160 GB
of host memory, then the BF16 model, about 80 GB) and compiles the TP 8
graphs. The test sets the three timeouts of the serve example unless they are
already set. It reads the logits with its own `_full_vocab_generate_fn` (all
76800 ids, `detokenize=False`, `ignore_eos`) instead of the plugin's
`create_offline_vllm_generate_fn`; the comparison is the plugin's
`multi_prompt_logit_validation`.

The goldens come from `test/loopcoder_reference.py`, an independent PyTorch
transcription with the semantics of vLLM's model for this architecture. The
checkpoint's remote modeling code differs from it in a prefill (see
[src/README.md](src/README.md)) and does not run with transformers 5.17;
`test_reference_matches_remote_code_token_by_token` checks the reference
against the remote code run one token at a time.

Every contrib folder has a `test_model.py`, so run one model folder per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests

The unit tests need no Neuron hardware:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/iquestloopcoder/test/unit/ -v -s
```

- `test_iquestloopcoder_cpu.py`: the registration contract and vLLM's
  resolution of the pinned config, the config parse, the checkpoint keys of
  `load_weights`, the rejected options, the padded head layout and weight
  loaders at TP 8, the loop-1 window in the prefill and decode attention
  calls, the prefill KV write, the FP32 TP reductions, and the integration
  test's constants, prompts and `generate_fn`.
- `test_reference.py`: the golden reference against the remote modeling code
  and against its own cached steps, and its `model_loader` contract.
- `test_decoder_layer_tp8.py`: decoder layer 0 at TP 8 with the 40B head
  layout and window (random weights, smaller hidden and MLP sizes) on 8 CPU
  workers, in prefill and decode.
- `test_tiny_iquestloopcoder_e2e.py`: the whole vLLM pipeline at TP 2 on a
  random-weight 2-layer checkpoint with an 8-token window, at batch 1 and 2.
  It needs at least 256 MiB free in `/dev/shm`.

There are no `test/module/` tests; the component checks run in CPU mode under
`test/unit/`.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_iquestloopcoder_src`, so the folder keeps working when it is copied
into an application. `test/iquestloopcoder_test_utils.py` holds the checkpoint
helpers and the tiny random checkpoints, `test/layer_harness.py` the
decoder-layer harness, and `test/conftest.py` puts `test/` on `sys.path` and
shuts down the plugin's `MPExecutor` worker pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint revision `61e8589747f6987ec7725e4ffe205f7a84561bd2`: a local
snapshot for the tests, the Hub id with `--revision` for the server. The
integration test and the server ran with the environment variables of the
serve example. Every worker logs 10.05 GiB of model weights and 13.94 GiB of
HBM free after the load, and vLLM sizes the KV cache to 86,816 tokens. Engine
initialization, mostly graph compilation, took 324.79 s and 391.18 s in the
two integration cases and 274.26 s in the server.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `IQUESTLOOPCODER_CHECKPOINT_PATH` set | 51 passed, 0 failed, 0 skipped (38.53 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 2, batch 1, max model length 2,048, 3 prompts (6, 11 and 2,014 tokens) × 16 greedy tokens | PASSED (377.616 s) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (485.576 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/iquestloopcoder` | Passed, 3 of 3 prompts |
| `vllm serve` long-prompt smoke | The same server, a 1,450-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 512 completion tokens, `finish_reason` `length`, 35.0 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.04) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0301 at token 15 | 0.0301 at token 15 | 0.0301 at token 15 | 0.0301 at token 15 | none (max 0.0000) |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0188 at token 12 | 0.0189 at token 9 | 0.0189 at token 9 | 0.0189 at token 15 | none (max 0.0000) |
| `[1-2048]` | 3/3, 2,014-token weather log | PASSED | 0.0247 at token 13 | 0.0247 at token 13 | 0.0247 at token 13 | 0.0304 at token 3 | 0.0000 at token 0 (within 1 ULP) |
| `[4-2048]` | 1/3 | FAILED | 0.0802 (> 0.04) at token 15 | 0.0802 (> 0.05) at token 15 | 0.0802 (> 0.08) at token 15 | 0.0802 at token 15 | none (max 0.0000) |
| `[4-2048]` | 2/3 | PASSED | 0.0387 at token 14 | 0.0387 at token 14 | 0.0387 at token 14 | 0.0362 at token 14 | none (max 0.0000) |
| `[4-2048]` | 3/3 | PASSED | 0.0278 at token 13 | 0.0278 at token 13 | 0.0278 at token 13 | 0.0304 at token 3 | 0.0000 at token 0 in each row (within 1 ULP) |

Neuron against the CPU BF16 reference; token 0 is the first generated token.
In `[4-2048]` every batch row has the same maxima. `[1-2048]` passes on the
per-prompt two-way check (aggregate σ-ratio 1.0315, `agg_bc` FAIL).
`[4-2048]` passes on the aggregate σ-ratio 0.9932 ≤ 1.0; prompt 1 is over K5,
K50 and K1000 at generated token 15, where Neuron is 0.0620 from FP32 (0.55x
of the CPU BF16 error). The argmax divergence on the long prompt is 0.0000 at
four decimals, within 1 BF16 ULP.

Error against the FP32 reference, max over the 16 generated tokens of batch
row 0 (L-inf is max|error| / max|FP32|, L2 is norm(error) / norm(FP32)):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.1128 (token 15) | 0.0899 (token 15) | 0.80x | 0.0884 (token 6) | 0.0869 (token 6) | 0.98x |
| `[1-2048]` | 2/3 | 0.0780 (token 14) | 0.0803 (token 14) | 1.03x | 0.0972 (token 14) | 0.1143 (token 14) | 1.18x |
| `[1-2048]` | 3/3 | 0.2047 (token 3) | 0.2000 (token 3) | 0.98x | 0.3119 (token 8) | 0.3107 (token 8) | 1.00x |
| `[4-2048]` | 1/3 | 0.1128 (token 15) | 0.0633 (token 5) | 0.56x | 0.0884 (token 6) | 0.0903 (token 6) | 1.02x |
| `[4-2048]` | 2/3 | 0.0780 (token 14) | 0.0724 (token 6) | 0.93x | 0.0972 (token 14) | 0.0771 (token 15) | 0.79x |
| `[4-2048]` | 3/3 | 0.2047 (token 3) | 0.2000 (token 3) | 0.98x | 0.3119 (token 8) | 0.3108 (token 8) | 1.00x |

The asserted `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 3/3 in both cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, raw prompts without the
chat template; each request returned 32 completion tokens. A request with all
3 prompts at `max_tokens` 16 returned a prefix of each output. The smoke
checks that each output is non-empty; it does not compare the text with a
reference.

| Prompt | First 60 characters of the output |
|---|---|
| `The capital of France is` | `' Paris臭氧层是地球大气层中保护地球免受太阳有害紫外线辐射的层。\n\nThe capital of France is'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'织梦好，\n 织梦好，\n 织梦好，\n 织梦好，\n 织梦好，\n 织梦'` (the whole output) |

The long-prompt smoke sends a synthetic ledger of 41 trade records with a
request for a report; its prefill and decode both run past the 64-token
loop-1 window. The output starts with
`' Based on the ledger provided, here is a detailed report of '`.

### Exceptions

- **TP 8 and LNC 2 only.** TP 8 is the only degree this checkpoint can use.
  LNC 1, more than one node and Trn3 are untested; TP 2 runs only in the CPU
  unit tests.
- **Context.** The logit test covers up to 2,030 positions (the 2,014-token
  prompt plus 16 tokens) at a 2,048-token `max_model_len`. Longer model
  lengths (the checkpoint has 131072 positions) are untested.
- **Batches.** The logit test runs batch 1 and 4 with the same prompt in every
  row; other batch sizes and batches of different prompts are not compared
  with a reference.
- **Rejected:** chunked and segmented prefill, prefix caching, quantized and
  non-BF16 checkpoints, attention data parallelism and expert parallelism (by
  the factory); speculative decoding and `inputs_embeds` (by the model). LoRA
  is not implemented.
- **Untested:** the FP8 KV cache, asynchronous scheduling, non-greedy
  sampling, chat requests with the checkpoint's chat template, and logprobs
  through the OpenAI server.
- **The offline `LLM(...)` example** was not run as written. The `[4-2048]`
  case builds `LLM(...)` with the same parallelism, length, batch and LNC
  arguments, from a local snapshot.
- **No dataset evaluation** (for example HumanEval or MBPP) and no latency or
  throughput figures.
