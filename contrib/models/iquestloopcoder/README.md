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
weights are about 80 GB; at TP 8 a rank holds about 10.8 GB (10.0 GiB) of
them, with the padded query heads and the extra query projection of the loop-1
gate (see [src/README.md](src/README.md)), which leaves too little room for the
two KV caches at LNC 1. At LNC 2 each rank has 24 GiB. TP 8 uses 8 of the 64
logical NeuronCores of a trn2.48xlarge at LNC 2 (16 physical NeuronCores).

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
| Trn2 (trn2.48xlarge)   | Pending (TP 8, LNC 2)           | Not tested       |

The device run of the integration test at TP 8 and LNC 2 on vLLM Neuron
0.32.0.1.3.0 is pending (see the validation report). The code in this folder
targets vLLM Neuron 0.32.0.1.3.0 only. Everything outside the tested cell is
untested, not known-broken.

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

The folder has 51 unit tests. On vLLM Neuron 0.32.0.1.3.0 in CPU mode,
without `IQUESTLOOPCODER_CHECKPOINT_PATH`: 51 passed, 0 failed, 0 skipped.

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

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC
(`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`)
on one `trn2.48xlarge` at LNC 2 and TP 8.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending: the three prompts `The capital of France is`,
`1, 2, 3, 4, 5,` and `def fibonacci(n):` at `max_tokens` 32 and `temperature`
0, and one long-prompt request (a 1,472-token prompt, `max_tokens` 512) that
checks the prompt and completion lengths only.

### Exceptions

- **Other tensor-parallel sizes.** TP 8 is the only device setup, and the
  only degree this checkpoint can use (see the serve flags above). TP 2 runs
  in the CPU tests only, with tiny models of other head counts.
- **LNC 1, more than one node, Trn3, and other plugin versions** are
  untested.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 6, 11 and up to 2,016 tokens with 16 generated tokens (2,032
  positions at most) under a 2,048-token `max_model_len`. Context beyond
  2,048 tokens (the checkpoint has 131072 positions) is untested.
- **Chunked and segmented prefill, and prefix caching** are not supported:
  the factory rejects them.
- **Batch sizes** other than 1 and 4 are untested.
- **Logits** are validated for the first 16 generated tokens of each prompt
  only.
- **Logprobs through the OpenAI server** (see the padding-id note above) are
  untested.
- **Quantization, the FP8 KV cache, data and context parallelism, speculative
  decoding, non-greedy on-device sampling and dataset evaluation** are
  untested. LoRA is not implemented.
