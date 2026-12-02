# IQuestCoder (IQuest-Coder-V1-40B-Instruct, Text)

[IQuest-Coder-V1-40B-Instruct](https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Instruct)
is a 40B parameter dense decoder-only code model: 80 layers, hidden size 5120,
grouped-query attention with 40 query heads and 8 KV heads (head_dim 128) and
no biases, the default RoPE (theta 500000) over 131072 positions, RMSNorm, a
SwiGLU MLP of size 27648, and a 76800-id vocabulary with an untied LM head.
This folder serves it (architecture `IQuestCoderForCausalLM`,
`model_type: iquestcoder`) with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, in BF16 with tensor parallelism. IQuestCoder has the
Llama decoder layout and the Llama weight names, so the implementation in
`src/` is adapted from the BF16 path of the plugin's Llama3 model with the
classes renamed; [src/README.md](src/README.md) describes it and the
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
pip install -e contrib/models/iquestcoder
```

The install adds a `vllm.general_plugins` entry point (`iquestcoder_neuron`)
that registers `IQuestCoderForCausalLM` in every vLLM process (the API
server, the engine core and each tensor-parallel worker), so `vllm serve` and
`LLM(...)` with tensor parallelism find it with no other setup. vLLM has no
class of its own for this architecture: without the registration, vLLM
resolves the checkpoint's `auto_map` to its generic Transformers backend.
`pip uninstall vllm-neuron-contrib-iquestcoder` removes the registration.

The checkpoint ships its own config and tokenizer code (`auto_map`):
transformers 5.17 does not know `model_type: iquestcoder`, and the tokenizer
is the checkpoint's `IQuestCoderTokenizer` (SentencePiece). Pass
`--trust-remote-code` (`trust_remote_code=True` offline) so vLLM can load
both. With the architecture registered, vLLM builds the Neuron class from
`src/` and does not import the checkpoint's modeling code.

### Serve with the OpenAI-compatible server

The configuration below is the batch-4 configuration of the integration
test: one trn2.48xlarge node, TP 8 at LNC 2, a 2048-token model length with
2048-token prefill steps, and up to 4 sequences. The first start compiles the
80-layer graphs, so raise the engine-start, per-graph compile and
model-execution timeouts:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_NEURON_BACKEND=neuron_native
export VLLM_ENGINE_READY_TIMEOUT_S=5400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600

vllm serve IQuestLab/IQuest-Coder-V1-40B-Instruct \
    --host 127.0.0.1 \
    --revision 265a7cba7dc0a9cec7a9e8f3f1f7dc873acee206 \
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
weights are about 80 GB; at TP 8 each worker of the validation run below
logged 9.27 GiB of model weights, which leaves little room for the KV cache at
LNC 1. At LNC 2 each rank has 24 GiB. TP 8 uses 8 of the 64 logical
NeuronCores of a trn2.48xlarge at LNC 2 (16 physical NeuronCores).
`--max-num-batched-tokens` equals `--max-model-len`, so every prompt
prefills in one step. `"all_greedy": true` makes on-device sampling greedy
for every request.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "IQuestLab/IQuest-Coder-V1-40B-Instruct",
        "prompt": "def fibonacci(n):",
        "max_tokens": 32,
        "temperature": 0
    }'
```

**Logprobs and the padding ids.** The model scores 76800 ids, and the
checkpoint tokenizer decodes the first 75885 of them; the rest are padding
rows of the embedding and the LM head. The checkpoint tokenizer raises
`IndexError: piece id is out of range` for a padding id
(`test_tokenizer_and_padding_ids` checks this). vLLM decodes the ids of the
returned logprobs with the tokenizer unless `detokenize=False`, so the
integration test reads the logprobs over the full vocabulary offline with
`SamplingParams(detokenize=False)`. Logprobs through the OpenAI server are
untested.

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the environment variables above for the first, compiling run):

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="IQuestLab/IQuest-Coder-V1-40B-Instruct",
    revision="265a7cba7dc0a9cec7a9e8f3f1f7dc873acee206",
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

# Your copy of contrib/models/iquestcoder/src/, under whatever name you gave it.
from your_package.factory import IQuestCoderForCausalLM

ModelRegistry.register_model("IQuestCoderForCausalLM", IQuestCoderForCausalLM)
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
LNC 2 on one node with a 2048-token model length. Everything outside the
tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Instruct>, the
  checkpoint the tests run. They pin revision
  `265a7cba7dc0a9cec7a9e8f3f1f7dc873acee206`.

Other `IQuestCoderForCausalLM` checkpoints are untested. The Loop variants
(`IQuestLoopCoderForCausalLM`) are a different architecture, and this folder
does not register them. The config check in `src/config.py` rejects a
checkpoint that enables an option the implementation does not have:
attention or MLP biases, `clip_qkv`, a sliding window, a RoPE type other than
`default`, an activation other than SiLU, `pretraining_tp` other than 1, a
quantized checkpoint and a dtype other than bfloat16. The factory also
rejects `max_num_batched_tokens` below `max_model_len` unless segmented
prefill is on (`kv_segment_size_buckets`).

## Testing

The tests read the checkpoint from `IQUESTCODER_CHECKPOINT_PATH`, a local
copy of the pinned revision. Without it, the integration test downloads the
pinned revision (about 80 GB) from the HuggingFace hub, and the unit tests
download only the metadata files (`config.json`, the weight index, the
tokenizer and the remote config, tokenizer and modeling code, about 1.5 MB).

### HuggingFace reference

The checkpoint's remote modeling code does not run with transformers 5.17,
the version in the vLLM Neuron 0.32.0.1.3.0 image: its rotary embedding reads
`ROPE_INIT_FUNCTIONS["default"]`, which transformers 5 no longer has. The
tests therefore use the transformers `LlamaForCausalLM` on the checkpoint
weights as the reference (`model_loader` and `golden_variant` of
`get_cached_reference_goldens`). `test_llama_reference_matches_remote_code`
checks on CPU that the two give the same FP32 logits (a tiny random-weight
config, prefill and 4 cached decode steps): it runs the remote modeling code
with the transformers 4 definition of the default RoPE, inside the test only.

### Integration test

The integration test serves the model through vLLM on Neuron at TP 8 and
LNC 2 on one node, with the offline `LLM(...)` API, in the configuration of
the serve example above (with `max_num_seqs` equal to the batch size): a
2048-token model length, one 2048-token prefill step per prompt, BF16 and
on-device greedy sampling. It validates the two short prompts defined in the
test file, `"The color of the sky is"` and `"A short summary of the history
of the printing press:"` (6 and 11 tokens with the checkpoint's tokenizer).
IQuestCoder has no sliding window, ALiBi or chunked attention, so the test
has no long-prompt case. The test validates the raw logits of 16 decoded
tokens per prompt against the HuggingFace reference (FP32 baseline and BF16
teacher-forced pass), at batch 1 and batch 4 (four copies of each prompt),
cases `[1-2048]` and `[4-2048]`. The tolerance map is the bf16 dense-golden
map of the template (argmax bound 1e-5; top-5 0.03, top-50 0.05, top-1000
0.08, all 0.09). The test asserts `result.passed`: every prompt passes the
two-way check against the tolerance map, or the aggregate sigma ratio is at
most 1.0, or the aggregate Bhattacharyya check passes.

```bash
IQUESTCODER_CHECKPOINT_PATH=/path/to/IQuest-Coder-V1-40B-Instruct \
    VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/iquestcoder/test/integration/test_model.py \
    -v -s --timeout=14400
```

A first run computes the HuggingFace references on the host CPU: the FP32
model (about 160 GB of host memory) and then the BF16 model (about 80 GB),
one at a time, with SDPA attention. The run then compiles the TP 8 graphs for
each case. The test sets `VLLM_ENGINE_READY_TIMEOUT_S=5400`,
`NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400` and
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600` unless they are already set, and it
sets `logical_nc_config` 2 in `additional_config`.

The test packs the vLLM logits with its own `_full_vocab_generate_fn` instead
of the plugin's `create_offline_vllm_generate_fn`, because the model scores
76800 ids and the tokenizer decodes 75885 (see the function's docstring). It
requests the logprobs of all ids with `detokenize=False`, so the padding ids
never reach the tokenizer, and it sets `ignore_eos`, because the HF reference
always decodes 16 tokens. The comparison and the tolerance map are the
plugin's.

Every contrib folder has a `test_model.py`, so run one model folder per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware is needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/iquestcoder/test/unit/ -v -s --timeout=3600
```

The folder has 36 unit tests. 4 of them read the weights and skip unless
`IQUESTCODER_CHECKPOINT_PATH` is set. The validation report below gives the
result of the run.

- `test_iquestcoder_cpu.py` (23 tests): the registration contract
  (architecture string, vLLM's model protocol, the plugin entry point, and
  vLLM's resolution of the pinned config to the factory instead of the
  Transformers backend), the config parse from the remote config class, a
  dictionary and the `config.json` path, the rejected options, the factory's
  prefill check, the Llama reference against the remote modeling code, the
  RoPE tables against the transformers Llama RoPE, a tiny random-weight
  decoder layer at TP 2 (5 query heads and 1 KV head per rank, as the real
  model has at TP 8; prefill, then 64 decode steps through the KV cache)
  compared three-way with the HF `LlamaDecoderLayer`, once with the PyTorch
  functionals and once with the NKI kernels in the CPU simulator, the
  tokenizer's padding ids, that the two integration-test prompts and their
  16 generated tokens fit the model length, and the integration test's
  `_full_vocab_generate_fn` with a fake `LLM`.
- `test_iquestcoder_weight_loading.py` (9 tests): the weight mapping of the
  80-layer model against every tensor in the checkpoint index, the TP 8
  parameter shapes, and the TP 8 fused QKV, O, gate, up, down, embedding and
  LM head shards of ranks 0, 3 and 7 against independent slices of random
  tensors of the checkpoint shapes. With `IQUESTCODER_CHECKPOINT_PATH` set,
  also the same shards against the real layer-0, embedding and LM head
  tensors, and the TP 8 rank-7 load of every parameter (about 10 GB of host
  memory).
- `test_tiny_iquestcoder_e2e.py` (4 tests): the whole vLLM pipeline (remote
  config and tokenizer, load, prefill, decode, greedy sampling,
  full-vocabulary logprobs with `detokenize=False`) on a random-weight
  2-layer IQuestCoder checkpoint with the real 76800-id vocabulary, against
  HF, at TP 2 (5 query heads and 1 KV head per rank) and TP 1. It runs
  single-step prefill, and segmented (chunked) prefill of a 600-token prompt
  in two chunks of at most 512 tokens. The TP 2 engine needs at least
  256 MiB free in `/dev/shm` (vLLM's worker queues); in a container started
  with the docker default of 64 MiB the TP 2 cases skip, so start the
  container with `--shm-size` or `--ipc=host`.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_iquestcoder_src`, so the folder keeps working when it is copied into
an application. `test/iquestcoder_test_utils.py` holds the shared checkpoint
and reference helpers, and `test/conftest.py` puts the `test/` directory on
`sys.path` and shuts down the plugin's `MPExecutor` worker pool at the end of
the session.

### Optional: module tests

This folder has no `test/module/` tests. The component checks against
HuggingFace (the RoPE tables and one decoder layer) run in CPU mode in
`test/unit/test_iquestcoder_cpu.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code and tests in this
folder on one `trn2.48xlarge`, at TP 8 and LNC 2: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint:
[IQuestLab/IQuest-Coder-V1-40B-Instruct](https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Instruct)
at revision `265a7cba7dc0a9cec7a9e8f3f1f7dc873acee206`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `IQUESTCODER_CHECKPOINT_PATH`; the server loaded the same
revision by its Hub id with `--revision`.

The test and the server set `"logical_nc_config": 2`, and the environment of
the run also had `NEURON_LOGICAL_NC_CONFIG=2`, the same degree; the logs have
no LNC warning. The workers log `Neuron HBM: 9.27 GiB used, 14.73 GiB free
(trn2, LNC 2)` after the weights load, and a KV cache budget of 6.62 GiB from
24.00 GiB of HBM per logical NeuronCore and 9.27 GiB of model weights (a KV
cache of 173,632 tokens). TP 8 uses 8 of the 64 logical NeuronCores of the
instance at LNC 2 (16 physical NeuronCores).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (the default `neuron_native` route), with `IQUESTCODER_CHECKPOINT_PATH` set, so the 4 tests that read the weights ran | 36 passed, 0 failed, 0 skipped (176.92 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 2, BF16, batch 1, model length 2,048, each prompt prefilled in one 2,048-token step, 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (314.028 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. The aggregate σ-ratio, 1.1883, is above 1.0 and `agg_bc` is FAIL, so neither aggregate rule passed the case |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (177.819 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound in all 4 rows, no argmax divergence. The aggregate σ-ratio, 1.1179, is above 1.0 and `agg_bc` is FAIL, so neither aggregate rule passed the case |
| `vllm serve` smoke | The serve command under Usage (the default port 8000) with the environment variables above, after `pip install --no-deps -e contrib/models/iquestcoder`, which adds the `iquestcoder_neuron` entry point | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,450-token prompt (a synthetic list of 41 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,450 prompt tokens (below the 2,048-token prefill step, so one prefill step), 512 completion tokens (1,962 of the 2,048 positions), `finish_reason` `length`, 14.4 s |

The integration test took 492.75 s for both cases, including the HuggingFace
reference (computed once, in 132.53 s, then read from the cache) and the graph
compilation of each case (136.61 s for `[1-2048]` and 128.39 s for
`[4-2048]`). Both cases and the server warmed up one prefill graph,
`bucket_size=2048, kv_segment_size=0`, and one decode batch bucket (1 in
`[1-2048]`, 4 in `[4-2048]` and in the server). The server compiled its graphs
in 121.64 s. The serve log shows vLLM resolving the architecture
`IQuestCoderForCausalLM` and the factory building
`iquestcoder_neuron.model.IQuestCoderForCausalLM`, the installed package.

The long-prompt smoke checks the prompt and completion lengths and records
the finish reason; the logit test is the accuracy check, and the content of
the completion is not checked. The first 60 characters of the completion are
`' The model should group the records by depot and provide a s'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0123 at token 1 | 0.0123 at token 1 | 0.0123 at token 1 | 0.0123 at token 1 | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0082 at token 3 | 0.0082 at token 3 | 0.0084 at token 0 | 0.0106 at token 2 | none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0084 at token 14 | 0.0084 at token 14 | 0.0098 at token 12 | 0.0098 at token 12 | none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0072 at token 8 | 0.0105 at token 3 | 0.0119 at token 2 | 0.0119 at token 2 | none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the per-row maxima are the same in all 4 rows.
Before it compares, the validator removes a constant shift from the logits;
the largest shift was 0.197550 (prompt 1) and 0.172151 (prompt 2) in
`[1-2048]`, and 0.425821 and 0.164002 in `[4-2048]`.

The log shows one generate call per prompt in each case. The validator
generates again only after a Neuron greedy token that differs from the FP32
greedy token, so the Neuron greedy tokens follow the FP32 greedy sequence for
all 16 tokens of both prompts, in every batch row. The FP32 reference decodes
those 16 tokens as `'blue.\n\nThe color of the sky is blue.\n\nThe color'` and
`'\n\n1. **Invention of the Printing Press (c. '`. No generated token has an
argmax divergence: at every step the Neuron greedy token is also the argmax
of the CPU BF16 reference.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). Neither aggregate rule passed them: the aggregate
σ-ratio is 1.1883 in `[1-2048]` and 1.1179 in `[4-2048]`, above 1.0, and
`agg_bc` is FAIL in both, because the cross-prompt Bhattacharyya coefficient
is below 0.99 at 12 of the 16 generated tokens in `[1-2048]` (lowest 0.7565,
token 1) and at 9 in `[4-2048]` (lowest 0.8288, token 12). The accuracy
assertion of the test is `result.passed`. It does not assert the per-prompt
FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which the log prints for
information; they are 2/2 in both cases. Of the other cross-prompt checks the
log prints, `agg_linf_1.5x` is PASS and `agg_linf_1.2x`, `agg_l2_1.2x` and
`agg_l2_1.5x` are FAIL in both cases; none of them decides `result.passed`.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0166 | 0.0153 | 0.92x | 0.0313 | 0.0288 | 0.92x |
| `[1-2048]` | 2/2 | 0.0144 | 0.0163 | 1.13x | 0.0567 | 0.0583 | 1.03x |
| `[4-2048]` | 1/2 | 0.0166 | 0.0159 | 0.96x | 0.0313 | 0.0271 | 0.87x |
| `[4-2048]` | 2/2 | 0.0144 | 0.0163 | 1.13x | 0.0567 | 0.0583 | 1.03x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.13x.

Token by token, the largest L-inf ratio is 2.48x (prompt 1, token 11: CPU
BF16 0.0048, Neuron 0.0118) in `[1-2048]` and 2.00x (prompt 1, token 11: CPU
BF16 0.0048, Neuron 0.0095) in `[4-2048]`; the largest L2 ratio is 2.12x
(prompt 2, token 13: 0.0025 and 0.0053) and 2.38x (prompt 2, token 3: 0.0028
and 0.0067). The per-token checks that the log prints for information are
`pp_tok_linf_1.5x` and `pp_tok_l2_1.5x` 0/2, and `pp_tok_linf_2.0x` and
`pp_tok_l2_2.0x` 1/2, in both cases. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.\n\nThe capital of France is Paris.\n\nThe capital of Fra'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return 0\n    elif n == 1:\n'` (the whole output) |

### Exceptions

Not tested or not supported:

- TP sizes other than 8 on Neuron (CPU mode covers TP 1 and TP 2 with tiny
  models; TP 4 is untested), LNC 1, more than one node, Trn3, and vLLM Neuron
  versions other than 0.32.0.1.3.0.
- Logit accuracy beyond the first 16 generated tokens of the two short
  prompts (sequences of at most 27 tokens), and batch sizes other than 1 and 4
  in the logit test. Longer sequences run on Neuron only in the long-prompt
  smoke (a 1,450-token prompt and 512 generated tokens), whose completion is
  not checked against a reference.
- Context beyond the 1,962 positions that the long-prompt smoke reaches. The
  test and the serve command use a 2,048-token model length; the checkpoint
  has 131072 positions.
- Chunked and segmented prefill on Neuron. Every device test and request
  prefills each prompt in one step (`max_num_batched_tokens` equals
  `max_model_len`). The segmented prefill path runs in the CPU tests only.
  Without segmented prefill, the factory rejects `max_num_batched_tokens`
  below `max_model_len`.
- Logprobs through the OpenAI server (see the padding-id note above).
- Quantization, the FP8 KV cache, prefix caching, data and context
  parallelism, speculative decoding, non-greedy on-device sampling and
  asynchronous scheduling. Every smoke request set `temperature` 0. LoRA is
  not implemented.
- The offline `LLM(...)` example under Usage was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, but from a local copy of the pinned revision,
  with its own registration, the logit arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`) and one decode batch bucket per case.
- Dataset evaluation (for example HumanEval or MBPP).
- Other `IQuestCoderForCausalLM` checkpoints.
