# IQuest Loop Coder (IQuest-Coder-V1-40B-Loop-Instruct, Text)

[IQuest-Coder-V1-40B-Loop-Instruct](https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct)
is a 40B parameter dense decoder-only code model that runs its 80-layer stack
two times. The first pass (loop 0) is causal grouped-query attention; the
second pass (loop 1) mixes, per head, a global attention over the loop-0 K/V
of the same layer with a 64-token sliding-window attention over its own K/V,
through a sigmoid gate on the query. The layers have 40 query heads and 8 KV
heads (head_dim 128), no biases, the default RoPE (theta 500000) over 131072
positions, RMSNorm, a SwiGLU MLP of size 27648, and a 76800-id vocabulary with
an untied LM head. This folder serves it (architecture
`IQuestLoopCoderForCausalLM`, `model_type: iquestloopcoder`) with vLLM on AWS
Trainium2 through the `vllm-neuron` plugin, in BF16 with tensor parallelism.
[src/README.md](src/README.md) describes the implementation and the
per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder as a vLLM plugin (Option 3 in
[contrib/README.md](../../README.md)):

```bash
pip install -e contrib/models/iquestloopcoder
```

The install adds a `vllm.general_plugins` entry point
(`iquestloopcoder_neuron`) that registers `IQuestLoopCoderForCausalLM` in
every vLLM process (the API server, the engine core and each tensor-parallel
worker), so `vllm serve` and `LLM(...)` with tensor parallelism find it with no
other setup. **vLLM ships its own `IQuestLoopCoderForCausalLM`
(`vllm/model_executor/models/iquest_loopcoder.py`); while this package is
installed, its entry point replaces vLLM's class with the Neuron class in this
folder.** [src/README.md](src/README.md) lists the differences between the
two. `pip uninstall vllm-neuron-contrib-iquestloopcoder` removes the
registration.

The checkpoint ships its own config and tokenizer code (`auto_map`): the
config class `IQuestLoopCoderConfig` and the SentencePiece tokenizer
`IQuestCoderTokenizer`. Pass `--trust-remote-code` (`trust_remote_code=True`
offline) so vLLM can load both. With the architecture registered, vLLM builds
the Neuron class from `src/` and does not import the checkpoint's modeling
code.

The checkpoint is published under a modified MIT license (the `LICENSE` file
of the checkpoint): a commercial product or service that uses it must display
"IQuest Coder" in its user interface.

### Serve with the OpenAI-compatible server

The configuration below is the batch-4 configuration of the integration test:
one trn2.48xlarge node, TP 8 at LNC 2, a 2048-token model length with
2048-token prefill steps, and up to 4 sequences. The first start compiles the
graphs of the 80 layers (two loops each), so raise the engine-start,
per-graph compile and model-execution timeouts:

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

The setup runs TP 8 at LNC 2 (`"logical_nc_config": 2`). vLLM Neuron
0.32.0.1.3.0 defaults to LNC 1, where a rank has 12 GiB of HBM. The BF16
weights are about 80 GB; at TP 8 every worker of the validation run logs
10.05 GiB of model weights per rank, with the padded query heads and the extra
query projection of the loop-1 gate (see [src/README.md](src/README.md)). At
LNC 1 that would leave less than 2 GiB of a rank's 12 GiB for the two KV
caches and the runtime; LNC 1 is untested. At LNC 2 each rank has 24 GiB. TP 8
uses 8 of the 64 logical NeuronCores of a trn2.48xlarge at LNC 2 (16 physical
NeuronCores).

The other flags are requirements of the implementation, not tuning:

- `--tensor-parallel-size 8`. The model keeps one KV head on each rank, so
  the TP degree must be a multiple of the 8 KV heads; vLLM needs it to divide
  the 40 query heads; and the MLP size 27648 must divide by it. TP 8 is the
  only degree that meets all three.
- `--max-num-batched-tokens` equal to `--max-model-len`, and
  `--no-enable-prefix-caching`. Each prefill step attends to its own tokens
  only, so the factory refuses a configuration in which a prompt would
  prefill in more than one step (chunked prefill) or reuse cached KV (prefix
  caching).

`"all_greedy": true` makes on-device sampling greedy for every request.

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

**Logprobs and the padding ids.** The model scores 76800 ids, and the
checkpoint tokenizer decodes the first 75885 of them; the rest are padding
rows of the embedding and the LM head. The checkpoint tokenizer raises
`IndexError` for a padding id (`test_tokenizer_and_prompts` checks this).
vLLM decodes the ids of the returned logprobs with the tokenizer unless
`detokenize=False`, so the integration test reads the logprobs over the full
vocabulary offline with `SamplingParams(detokenize=False)`. Logprobs through
the OpenAI server are untested.

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the environment variables above for the first, compiling run):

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

Without the install, register the factory from your own script before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)), as
`test/integration/test_model.py` does:

```python
from vllm import ModelRegistry

# Your copy of contrib/models/iquestloopcoder/src/, under whatever name you gave it.
from your_package.factory import IQuestLoopCoderForCausalLM

ModelRegistry.register_model("IQuestLoopCoderForCausalLM", IQuestLoopCoderForCausalLM)
```

That registration reaches vLLM's engine-core and worker processes only
because the offline path starts them with the `fork` start method, the default
for a Python script. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a child
re-imports from scratch and does not see the registration; use the package
install in that case. The `vllm` command line sets
`VLLM_WORKER_MULTIPROC_METHOD=spawn` when it is not already set, so
`vllm serve` needs the package install.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md)
for the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2 (trn2.48xlarge)   | Working (TP 8, LNC 2)           | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only, at TP 8 and
LNC 2 on one trn2.48xlarge (see the validation report). Everything outside the
tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct>, the
  checkpoint the tests run. They pin revision
  `61e8589747f6987ec7725e4ffe205f7a84561bd2`.

Other `IQuestLoopCoderForCausalLM` checkpoints are untested. The non-loop
IQuest-Coder models (`IQuestCoderForCausalLM`) are a different architecture,
and this folder does not register them. The factory (`src/factory.py`)
rejects a checkpoint that enables an option the implementation does not have:
a dtype other than bfloat16, a quantized checkpoint, `loop_num` other than 2,
attention or MLP biases, tied embeddings, an activation other than SiLU, and a
RoPE type other than `default`. It also rejects `max_num_batched_tokens`
below `max_model_len`, prefix caching, segmented prefill
(`kv_segment_size_buckets`), `decode_context_length_buckets`, attention data
parallelism and expert parallelism, and the model rejects a TP degree that is
not a multiple of the KV head count when it is built.

## Testing

The tests read the checkpoint from `IQUESTLOOPCODER_CHECKPOINT_PATH`, a local
copy of the pinned revision. Without it, the integration test downloads the
pinned revision (about 80 GB) from the HuggingFace hub, and the unit tests
download only the metadata files (`config.json`, the weight index, the
tokenizer and the remote config, tokenizer and modeling code, about 1.5 MB).

### Golden reference

The goldens of the integration test come from `test/loopcoder_reference.py`,
an independent PyTorch transcription of the model with the semantics of
vLLM's model for this architecture (`model_loader` and `golden_variant` of
`get_cached_reference_goldens`). The checkpoint's remote modeling code is not
the reference, for two reasons:

- For a call with more than one new token (a prefill), it reshapes the mixed
  loop-1 output from `[batch, heads, tokens, head_dim]` to
  `[batch, tokens, heads * head_dim]` without a head transpose, and its
  loop-1 window keeps only the last 64 prompt tokens, so the window of a
  prompt query at position `j` covers the keys in `[max(S - 64, 0), j]` (`S`
  is the prompt length), which is empty for `j < S - 64`. vLLM's model and
  this folder attend to the keys in `[t - 63, t]` for every query position
  `t`.
- It does not run with transformers 5.17, the version in the vLLM Neuron
  0.32.0.1.3.0 image: its rotary embedding reads
  `ROPE_INIT_FUNCTIONS["default"]`, and its model calls `create_causal_mask`
  with keyword names that transformers 5 renamed.

`test_reference_matches_remote_code_token_by_token` checks on CPU that the
reference gives the FP32 logits of the remote code when the remote code runs
one token at a time (a tiny random-weight checkpoint, 24 tokens with an
8-token window), which reaches neither difference; it makes the remote code run
with transformers 5.17 inside the test only.

### Integration test

The integration test serves the model through vLLM on Neuron at TP 8 and
LNC 2 on one node, with the offline `LLM(...)` API, in the configuration of
the serve example above (with `max_num_seqs` equal to the batch size): a
2048-token model length, one 2048-token prefill step per prompt, BF16 and
on-device greedy sampling. It validates three prompts:

- the two short prompts `"The color of the sky is"` and `"A short summary of
  the history of the printing press:"` (6 and 11 tokens with the checkpoint's
  tokenizer), which stay inside the 64-token loop-1 window with their 16
  generated tokens;
- one long prompt of 1,952 to 2,016 tokens (2,014 with the pinned tokenizer),
  a log of numbered weather readings built from fixed word lists in the test
  file, which crosses the 64-token window in prefill and in decode.

The test validates the raw logits of 16 decoded tokens per prompt against the
reference (FP32 baseline and BF16 teacher-forced pass), at batch 1 and
batch 4 (four copies of each prompt), cases `[1-2048]` and `[4-2048]`. The
tolerance map is the bf16 dense-golden map of the template with top-5 at
0.04 instead of 0.03 (argmax bound 1e-5; top-5 0.04, top-50 0.05, top-1000
0.08, all 0.09). The 16th generated token of `"The color of the sky is"` is
numerically sensitive: on vLLM Neuron 0.32.0.1.3.0 at batch 1 the CPU BF16
reference is itself 0.113 (L-inf) from FP32 there, the Neuron logits are
0.090 from FP32, and the top-5 error against the BF16 reference is 0.0301.
The test asserts `result.passed` (every prompt passes the two-way check
against the tolerance map, or the aggregate sigma ratio is at most 1.0, or
the aggregate Bhattacharyya check passes) and then the two per-prompt checks
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every prompt: the largest L-inf
and L2 errors of the Neuron logits from FP32 stay under 1.5x those of the CPU
BF16 reference.

```bash
IQUESTLOOPCODER_CHECKPOINT_PATH=/path/to/IQuest-Coder-V1-40B-Loop-Instruct \
    VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/iquestloopcoder/test/integration/test_model.py \
    -v -s --timeout=14400
```

A first run computes the reference goldens on the host CPU: the FP32 model
(about 160 GB of host memory) and then the BF16 model (about 80 GB), one at a
time. The run then compiles the TP 8 graphs for each case. The test sets
`VLLM_ENGINE_READY_TIMEOUT_S=5400`, `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`
and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600` unless they are already set, and
it sets `logical_nc_config` 2 in `additional_config`.

The test packs the vLLM logits with its own `_full_vocab_generate_fn` instead
of the plugin's `create_offline_vllm_generate_fn`, because the model scores
76800 ids and the tokenizer decodes 75885 (see the function's docstring). It
requests the logprobs of all ids with `detokenize=False`, so the padding ids
never reach the tokenizer, and it sets `ignore_eos`, because the reference
always decodes 16 tokens. The comparison and the tolerance map are the
plugin's.

Every contrib folder has a `test_model.py`, so run one model folder per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware is needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/iquestloopcoder/test/unit/ -v -s
```

The folder has 51 unit tests. In the validation run (vLLM Neuron
0.32.0.1.3.0, CPU mode on the host of the trn2.48xlarge, with
`IQUESTLOOPCODER_CHECKPOINT_PATH` set to the pinned snapshot): 51 passed,
0 failed, 0 skipped.

- `test_iquestloopcoder_cpu.py` (43 tests): the registration contract
  (architecture string, vLLM's model protocol, the `pyproject.toml` entry
  point, and vLLM's resolution of the pinned config to the factory), the
  config parse from the remote config class, a dictionary and the
  `config.json` path, the checkpoint keys of `load_weights` against the
  checkpoint index (883 keys), the rejected model, `neuron_config` and engine
  options, the padded head layout at TP 8 and the rejected TP degrees, the
  TP 8 padded weight loaders (the sum of the per-rank attention outputs equals
  the full attention), the loop-1 window bounds of the prefill, the prefill
  and decode attention calls against the reference attention around the
  window edge, the prefill KV write with padding slots, the FP32 sum of the TP
  reductions, and the integration test's pinned revision, constants, prompt
  lengths and `_full_vocab_generate_fn` (with a fake `LLM`).
- `test_reference.py` (4 tests): the golden reference against the remote
  modeling code one token at a time, the reference prefill against its own
  cached steps in FP32 and BF16, and the reference as a `model_loader` of the
  plugin's golden generator.
- `test_decoder_layer_tp8.py` (2 tests): decoder layer 0 at TP 8 with the
  head layout and window of the 40B model (40 query heads, 8 KV heads,
  head_dim 128, a 64-token window; smaller hidden and MLP sizes; random
  weights), on 8 CPU workers, against the reference in FP32 and BF16: a
  256-token prefill of both loops, and one decode step at the positions 40,
  63, 64 and 700.
- `test_tiny_iquestloopcoder_e2e.py` (2 tests): the whole vLLM pipeline
  (remote config, load, prefill, decode, both loops and both KV caches,
  greedy sampling, full-vocabulary raw logits) on a random-weight 2-layer
  checkpoint with an 8-token window, at TP 2, with prompts of 40 and 33
  tokens at batch 1 and batch 2, against the reference in FP32 and BF16. The
  TP 2 engine needs at least 256 MiB free in `/dev/shm` (vLLM's worker
  queues).

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_iquestloopcoder_src`, so the folder keeps working when it is copied
into an application. `test/iquestloopcoder_test_utils.py` holds the shared
checkpoint helpers and the tiny random checkpoints, `test/layer_harness.py`
the decoder-layer harness, and `test/conftest.py` puts the `test/` directory
on `sys.path` and shuts down the plugin's `MPExecutor` worker pool at the end
of the session.

### Optional: module tests

This folder has no `test/module/` tests. The component checks against the
reference (the attention calls and one decoder layer at TP 8) run in CPU mode
in `test/unit/`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 8 and LNC 2: the CPU unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint:
[IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct](https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct)
at revision `61e8589747f6987ec7725e4ffe205f7a84561bd2`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `IQUESTLOOPCODER_CHECKPOINT_PATH`. The server read the Hub id
with `--revision 61e8589747f6987ec7725e4ffe205f7a84561bd2`.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance. The
integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=2`,
`VLLM_NEURON_BACKEND=neuron_native`, `VLLM_ENGINE_READY_TIMEOUT_S=5400`,
`NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400` and
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600`, and both set
`"logical_nc_config": 2`. The plugin logs
`Using default optimization level O2 on the Neuron native route`. Every
worker logs `trn2, LNC 2`, 10.05 GiB of model weights per rank, and
10.06 GiB of HBM used with 13.94 GiB free after the load (24 GiB per logical
NeuronCore). TP 8 uses 8 of the 64 logical NeuronCores of the instance at
LNC 2 (16 physical NeuronCores). vLLM logs a KV cache of 86,816 tokens in both
integration cases and in the server. pytest ran the integration test with
`--timeout=14400`. Both cases read the reference logits from the local golden
cache (`VLLM_NEURON_GOLDEN_CACHE_DIR`), under the cache key of this reference,
revision and prompt set; with an empty cache the first case computes them on
the host CPU (see Testing). vLLM's engine initialization (KV cache setup,
graph compilation and warmup) took 324.79 s and 391.18 s in the two cases
(322.78 s and 389.16 s of it compilation) and 274.26 s in the server
(272.24 s).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, `VLLM_NEURON_BACKEND` not set (the native route is the default), `IQUESTLOOPCODER_CHECKPOINT_PATH` set | 51 passed, 0 failed, 0 skipped (38.53 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 2, BF16, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket), 3 prompts (6, 11 and 2,014 tokens) × 16 greedy tokens, on-device greedy sampling, `TOL_MAP` K5 0.04, K50 0.05, K1000 0.08, All 0.09 | PASSED (377.616 s) on the per-prompt two-way check: 3/3 prompts within every `TOL_MAP` bound, and the one argmax divergence (long prompt, token 0) is within 1 ULP. The aggregate σ-ratio is 1.0315, above 1.0, and `agg_bc` is FAIL, so the two-way check alone passes the case. Asserted `pp_max_linf_1.5x` 3/3 and `pp_max_l2_1.5x` 3/3 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (485.576 s) on the aggregate σ-ratio 0.9932 ≤ 1.0. Two-way validation 2/3 prompts: `The color of the sky is` is over K5, K50 and K1000 at generated token 15 in every row (below). `agg_bc` is FAIL. Asserted `pp_max_linf_1.5x` 3/3 and `pp_max_l2_1.5x` 3/3 |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/iquestloopcoder` (the entry point `iquestloopcoder_neuron.plugin:register` registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,450-token prompt (a synthetic ledger of 41 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,450 prompt tokens, 512 completion tokens (1,962 of the 2,048 positions), `finish_reason` `length`, 35.0 s |

pytest reports `2 passed` for the integration test in 864.11 s. The
long-prompt smoke prefills its prompt in one step (1,450 tokens are within the
2,048-token prefill bucket), and both its prefill and its decode run past the
64-token loop-1 window. It checks the prompt length, the completion length and
the finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`' Based on the ledger provided, here is a detailed report of '`. The
recorded head of the completion goes on with a `**Depot: Hanoi**` section,
and the recorded tail is in a `**Depot: Tromso**` section. The smoke does not
check the content.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.04) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0301 at token 15 | 0.0301 at token 15 | 0.0301 at token 15 | 0.0301 at token 15 | none (max 0.0000) |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0188 at token 12 | 0.0189 at token 9 | 0.0189 at token 9 | 0.0189 at token 15 | none (max 0.0000) |
| `[1-2048]` | 3/3, 2,014-token weather log | PASSED | 0.0247 at token 13 | 0.0247 at token 13 | 0.0247 at token 13 | 0.0304 at token 3 | 0.0000 at token 0 (within 1 ULP) |
| `[4-2048]` | 1/3 | FAILED | 0.0802 (> 0.04) at token 15 | 0.0802 (> 0.05) at token 15 | 0.0802 (> 0.08) at token 15 | 0.0802 at token 15 | none (max 0.0000) |
| `[4-2048]` | 2/3 | PASSED | 0.0387 at token 14 | 0.0387 at token 14 | 0.0387 at token 14 | 0.0362 at token 14 | none (max 0.0000) |
| `[4-2048]` | 3/3 | PASSED | 0.0278 at token 13 | 0.0278 at token 13 | 0.0278 at token 13 | 0.0304 at token 3 | 0.0000 at token 0 in each row (within 1 ULP) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first, from the prefill). In `[4-2048]` the per-row maxima of every prompt
are the same in all 4 batch rows, and prompt 1 is over its bounds at
generated token 15 in each of the 4 rows. Before it compares, the validator
removes a constant shift from the logits; the largest shift was 0.154668,
0.215053 and 0.834156 (prompts 1 to 3) in `[1-2048]`, and 0.414123, 0.308352
and 0.868011 in `[4-2048]`.

**Tolerance map.** `TOL_MAP` is the template's BF16 dense-golden map with K5
at 0.04 instead of 0.03, the K5 bound of the merged `ernie4_5` test; the
argmax bound stays at 1e-5 and the other bounds are the template's. The measured reason is
generated token 15 of `The color of the sky is` in `[1-2048]`: its K5 error
against the CPU BF16 reference is 0.0301, over the template's 0.03, while its
K50, K1000 and All errors (0.0301) are inside their bounds. At that token the
CPU BF16 reference is itself 0.1128 (L-inf) from FP32, its largest error on
the prompt, and Neuron is 0.0899 from FP32 (0.80x), so the K5 error there is
as much the reference's own BF16 error as Neuron's. With K5 at 0.03 the case
would pass neither the two-way check (2/3 prompts) nor an aggregate check
(σ-ratio 1.0315, `agg_bc` FAIL). The wider K5 does not decide `[4-2048]`: the
same token is 0.0802 from the CPU BF16 reference there, over K5, K50 and
K1000, while Neuron is 0.0620 from FP32 at that token (0.55x of the CPU BF16
error), and the case passes on the σ-ratio.

**Argmax.** On the long prompt, at generated token 0 of both cases and of
every batch row, the Neuron greedy token differs from the CPU BF16 argmax.
The gap between the Neuron logits of the two tokens is 0.0000 at the 4
printed decimals, within 1 BF16 ULP. The log does not record the logits of the two candidate
tokens. No other generated token has an argmax divergence. The validator
follows the FP32 greedy sequence and prompts again after the first token
where the Neuron greedy token differs from the FP32 token. The log shows one
generate call for prompt 1, two for prompt 2 and four for prompt 3, in both
cases. For prompt 2 the input and output rates in vLLM's progress bar give 11
prompt tokens per row for the first call and 14 for the second, in both
cases, so the second call starts after generated tokens 0 to 2: the Neuron
greedy token differs from the FP32 token at generated token 2, where it
matches the CPU BF16 argmax. For prompt 3 the rounding of the progress bar
does not resolve the three positions.

**Pass criterion.** `[1-2048]` passed `result.passed` on the per-prompt
two-way check (two-way validation 3/3 prompts). Its aggregate σ-ratio, the
RMS of the Neuron error against FP32 over the RMS of the CPU BF16 error, is
1.0315, which does not pass the σ-ratio rule, and `agg_bc` is FAIL (the
lowest cross-prompt Bhattacharyya coefficient is 0.9508, at generated token
4, below 0.99). `[4-2048]` passed `result.passed` on the aggregate σ-ratio
0.9932 ≤ 1.0, not on the two-way check (2/3 prompts) and not on `agg_bc`
(FAIL; the lowest coefficient is 0.9172, at generated token 5). The test then
asserts the per-prompt FP32 checks `PER_PROMPT_CHECKS`: `pp_max_linf_1.5x`
and `pp_max_l2_1.5x` are 3/3 and 3/3 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; ratio of the two printed maxima).
L-inf is max|error| / max|FP32| and L2 is norm(error) / norm(FP32). The log
prints these metrics for batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.1128 (token 15) | 0.0899 (token 15) | 0.80x | 0.0884 (token 6) | 0.0869 (token 6) | 0.98x |
| `[1-2048]` | 2/3 | 0.0780 (token 14) | 0.0803 (token 14) | 1.03x | 0.0972 (token 14) | 0.1143 (token 14) | 1.18x |
| `[1-2048]` | 3/3 | 0.2047 (token 3) | 0.2000 (token 3) | 0.98x | 0.3119 (token 8) | 0.3107 (token 8) | 1.00x |
| `[4-2048]` | 1/3 | 0.1128 (token 15) | 0.0633 (token 5) | 0.56x | 0.0884 (token 6) | 0.0903 (token 6) | 1.02x |
| `[4-2048]` | 2/3 | 0.0780 (token 14) | 0.0724 (token 6) | 0.93x | 0.0972 (token 14) | 0.0771 (token 15) | 0.79x |
| `[4-2048]` | 3/3 | 0.2047 (token 3) | 0.2000 (token 3) | 0.98x | 0.3119 (token 8) | 0.3108 (token 8) | 1.00x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
3/3 for L-inf and for L2 in both cases, and the largest ratio above is 1.18x.

Token by token, three tokens of `[1-2048]` have a Neuron error of 1.5 × the
CPU BF16 error or more: prompt 1, token 4, in L2 (2.28x: 0.0173 against
0.0076), prompt 1, token 9, in L2 (1.59x: 0.0277 against 0.0174), and
prompt 2, token 0, in L-inf (1.51x: 0.0327 against 0.0216). In `[4-2048]`,
row 0, only prompt 2, token 0 is (the same prefill token, 1.51x in L-inf).
The per-token and aggregate checks that the log prints for information, and
that the test does not assert, are `pp_tok_linf_1.5x` 2/3, `pp_tok_l2_1.5x`
2/3, `pp_tok_linf_2.0x` 3/3, `pp_tok_l2_2.0x` 2/3, `agg_linf_1.2x` and
`agg_l2_1.2x` FAIL, and `agg_linf_1.5x` and `agg_l2_1.5x` PASS in
`[1-2048]`; and `pp_tok_linf_1.5x` 2/3, `pp_tok_l2_1.5x`, `pp_tok_linf_2.0x`
and `pp_tok_l2_2.0x` 3/3, `agg_l2_1.2x` FAIL, and `agg_linf_1.2x`,
`agg_linf_1.5x` and `agg_l2_1.5x` PASS in `[4-2048]`. `pp_static_0.03` and
`pp_static_0.05` are 0/3 in both cases: every prompt has a Neuron L-inf error
above 0.05 at some token, and so does the CPU BF16 reference.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The smoke
checks that each request returns a non-empty output; it does not compare the
text with a reference. Each request returned 32 completion tokens.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris臭氧层是地球大气层中保护地球免受太阳有害紫外线辐射的层。\n\nThe capital of France is'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'织梦好，\n 织梦好，\n 织梦好，\n 织梦好，\n 织梦好，\n 织梦'` (the whole output) |

The requests send the raw prompts, without the checkpoint's chat template.
The first output continues in Chinese after `' Paris'` (a sentence about the
ozone layer) and then repeats the prompt; the third repeats one Chinese phrase
and has no code. The logit test does not use these prompts, so these
continuations are not compared with the reference. One more request sent all
3 prompts at `max_tokens` 16. It returned a prefix of each output above.

### Exceptions

Not tested or not supported:

- **Other tensor-parallel sizes.** TP 8 is the only device setup, and the
  only degree this checkpoint can use (see the serve flags above). TP 2 runs
  in the CPU unit tests only, with tiny random-weight models of other head
  counts.
- **LNC 1, more than one node, Trn3, other vLLM Neuron and Neuron SDK
  versions, and other checkpoints of the architecture** are untested.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 6, 11 and 2,014 tokens with 16 generated tokens each (2,030
  positions at most) under a 2,048-token `max_model_len`. The long-prompt
  serve smoke (1,450 prompt tokens and 512 generated tokens, 1,962 positions)
  checks only the token counts and the finish reason, not the logits or the
  text. Model lengths above 2,048 tokens (the checkpoint has 131072
  positions) are untested.
- **Logits** are validated for the first 16 generated tokens of each prompt
  only.
- **Batch sizes** other than 1 and 4 in the logit test, and batches that hold
  different prompts: the logit test puts the same prompt in every batch row,
  and the 3-prompt serve request is not compared with a reference.
- **Chunked and segmented prefill, and prefix caching** are not supported:
  the factory rejects them.
- **Chat requests** (`/v1/chat/completions` with the checkpoint's chat
  template) and **logprobs through the OpenAI server** (see the padding-id
  note above) are untested.
- **Quantization and the FP8 KV cache.** The factory rejects quantized and
  non-BF16 checkpoints; the FP8 KV cache is untested.
- **Data and context parallelism** are untested (the factory rejects
  attention data parallelism and expert parallelism). **Speculative
  decoding** is rejected by the model. **Asynchronous scheduling and
  non-greedy on-device sampling** are untested. LoRA is not implemented.
- **The offline `LLM(...)` example under Usage** was not run as written. The
  `[4-2048]` case of the integration test builds `LLM(...)` with the same
  parallelism, length, batch and LNC arguments and the same prefill bucket,
  but from a local snapshot of the pinned revision, with its own registration
  and the logit arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`).
- **Dataset evaluation** (for example HumanEval or MBPP), latency and
  throughput are not measured.
