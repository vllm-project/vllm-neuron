# GLM-4-0414 (Text)

Serve [GLM-4-32B-0414](https://huggingface.co/zai-org/GLM-4-32B-0414)
(`Glm4ForCausalLM`, `model_type: glm4`), a 32B dense decoder with 61 layers,
grouped-query attention (48 query heads, 2 KV heads), partial interleaved RoPE
and four RMSNorms per decoder layer, with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, in BF16 with tensor parallelism. The implementation is
in `src/`, and [src/README.md](src/README.md) describes the architecture, the
load-time RoPE permutation and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/glm4
```

The install adds a `vllm.general_plugins` entry point (`glm4_neuron`) that
registers `Glm4ForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` need no other setup. vLLM ships its own GPU `Glm4ForCausalLM`;
while this package is installed, its registration replaces that class
(`pip uninstall vllm-neuron-contrib-glm4` removes it). The Neuron class
computes the same forward pass as the transformers model, with these limits:

- BF16 only. The factory rejects a quantized or non-BF16 checkpoint, an
  attention bias, a RoPE type other than the default, and a
  `partial_rotary_factor` that does not give an even rotary dimension.
- Token-id input only: no `inputs_embeds` and no LoRA.
- A prompt longer than `--max-num-batched-tokens` needs segmented prefill (see
  below).

### Serve with the OpenAI-compatible server

This is the batch-4 configuration of the integration test: one trn2.48xlarge,
TP 8 at LNC 2 (8 of the 64 logical NeuronCores), a 9216-token model length,
1024-token prefill chunks and up to 4 sequences. The BF16 weights are about
65 GB, 7.72 GiB per worker at TP 8, which leaves little room for the KV cache
in the 12 GiB per rank of the LNC 1 default, so the command sets LNC 2 (24 GiB
per rank) with the top-level `"logical_nc_config": 2` key of
`--additional-config` (`NEURON_LOGICAL_NC_CONFIG=2` has the same effect). The
three timeouts leave room for the first compile of the 61-layer graphs (vLLM's
defaults for the engine start and one model execution are 600 s and 300 s):

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600

vllm serve zai-org/GLM-4-32B-0414 \
    --revision 077b5c2f5c43bd3239fd605a0600229e8facbd4a \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 9216 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"num_batched_tokens_buckets": [1024], "num_seqs_buckets": [4]}}'
```

With `--max-num-batched-tokens 1024` below `--max-model-len 9216`, prefill runs
as segmented (chunked) prefill with one 1024-token graph and KV segment; each
chunk after the first attends to the earlier chunks in the paged KV cache.
vLLM Neuron 0.32.0.1.3.0 turns segmented prefill on only for a supported KV
segment size (512, 1024, 2048, 4096 or 8192) below `--max-model-len`. With
another value below `--max-model-len` the factory stops the engine start,
because the full-prefill path attends only to the tokens of its own step. With
`--max-num-batched-tokens` at least `--max-model-len`, every prompt prefills in
one step.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "zai-org/GLM-4-32B-0414",
        "prompt": "The color of the sky is",
        "max_tokens": 32
    }'
```

### Offline inference with the Python API

With the package installed (and the three timeouts above set for the first,
compiling run):

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="zai-org/GLM-4-32B-0414",
    revision="077b5c2f5c43bd3239fd605a0600229e8facbd4a",
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=9216,
    max_num_batched_tokens=1024,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "num_batched_tokens_buckets": [1024],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The color of the sky is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, register the factory from your own script before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)), as
`test/integration/test_model.py` does:

```python
from vllm import ModelRegistry

# Your copy of contrib/models/glm4/src/, under whatever name you gave it.
from your_package.factory import Glm4ForCausalLM

ModelRegistry.register_model("Glm4ForCausalLM", Glm4ForCausalLM)
```

That registration reaches vLLM's engine-core and worker processes only because
the offline path forks them, the default for a Python script. Under
`VLLM_WORKER_MULTIPROC_METHOD=spawn` they resolve vLLM's own
`Glm4ForCausalLM`; use the package install then, as `vllm serve` requires.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md)
for the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2 (trn2.48xlarge)   | Working (TP 8, LNC 2)           | Not tested       |

The code in this folder has run on 0.32.0.1.3.0 only, at TP 8 and LNC 2 on one
node with a 9216-token model length. Everything outside the tested cell is
untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/zai-org/GLM-4-32B-0414> (MIT license), the checkpoint
  the tests run. They pin revision `077b5c2f5c43bd3239fd605a0600229e8facbd4a`.

Other `Glm4ForCausalLM` checkpoints are not tested. Besides the factory checks
under Usage, the TP size must divide the attention heads, the intermediate
size and the vocabulary, and be a multiple of the KV head count.

## Testing

The tests read the checkpoint from `GLM4_0414_CHECKPOINT_PATH`, a local copy
of the pinned revision. Without it, the integration test downloads the pinned
revision (about 65 GB), and the unit tests download only its metadata files
(`config.json`, the weight index and the tokenizer files).

The integration test runs the offline `LLM(...)` API in the serve
configuration above (`max_num_seqs` equal to the batch size) with on-device
greedy sampling. For two short prompts (6 and 11 tokens, each prefilled in one
chunk) it compares the raw logits of 16 decoded tokens with a HuggingFace
reference (FP32 baseline and BF16 teacher-forced pass) at batch 1 and batch 4
(four copies of each prompt): cases `[1-9216]` and `[4-9216]`. GLM-4-0414 has
no sliding window, ALiBi or chunked attention, so there is no long-prompt
case. The tolerance map is the bf16 dense-golden map (argmax bound 1e-5; top-5
0.03, top-50 0.05, top-1000 0.08, all 0.09). The test asserts
`result.passed`: every prompt passes the two-way check, or the aggregate sigma
ratio is at most 1.0, or the aggregate Bhattacharyya check passes.

```bash
GLM4_0414_CHECKPOINT_PATH=/path/to/GLM-4-32B-0414 \
    pytest contrib/models/glm4/test/integration/test_model.py \
    -v -s --timeout=14400
```

A first run computes the HuggingFace references on the host CPU (the FP32
model needs about 130 GB of host memory) and compiles the graphs of each case;
the test sets the three timeouts of the serve example unless they are already
set. It packs the logits with its own `_full_vocab_generate_fn`, because the
model scores 151552 ids and the tokenizer has 151329 base tokens, and sets
`ignore_eos`, because the HF reference always decodes 16 tokens.

Every contrib folder has a `test_model.py`, so run one model folder per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/glm4/test/unit/ -v -s --timeout=3600
```

22 tests; 3 read the weights and skip unless `GLM4_0414_CHECKPOINT_PATH` is
set.

- `test_glm4_cpu.py` (15): registration and plugin entry point, config parse,
  factory and prefill chunking checks, the prefill KV write of a -1 padding
  slot (to the null block), the RoPE permutation and frequencies against the
  HF GLM-4 RoPE at positions up to 9215, and a tiny random-weight decoder layer
  at TP 2 (prefill, then 64 decode steps) against the HF `Glm4DecoderLayer`.
- `test_glm4_weight_loading.py` (4): the weight mapping of the 61-layer model
  against the checkpoint index; with the weights, the TP 8 rank-7 load of every
  parameter, a meta-device build of the QKV loader, and the QKV, O, gate, up,
  down, embedding and LM head shards against independent slices of the
  checkpoint tensors (about 10 GB of host memory).
- `test_tiny_glm4_e2e.py` (3): the whole vLLM pipeline at TP 4 on a
  random-weight 2-layer GLM-4 with one KV head per rank (as at TP 8 on the
  real model) against HF, with full prefill and with segmented prefill of a
  600-token prompt in two chunks of at most 512 tokens; and the engine-start
  rejection of `max_num_batched_tokens` 384 below a 1024-token model length.
  These need at least 256 MiB free in `/dev/shm` and skip otherwise; with the
  docker default of 64 MiB, start the container with `--shm-size` or
  `--ipc=host`.

There are no `test/module/` tests; the RoPE and decoder-layer checks against
HuggingFace run in `test_glm4_cpu.py`. All test directories reach the
implementation through `test/_local_src.py`, which loads `src/` by file
location under the module name `contrib_glm4_src`, so the folder keeps working
when it is copied into an application. `test/glm4_test_utils.py` holds the
shared checkpoint helpers, and `test/conftest.py` puts `test/` on `sys.path`
and shuts down the plugin's `MPExecutor` worker pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

One run on one `trn2.48xlarge` at TP 8 and LNC 2: the unit tests, the
integration test, then the serve command under Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: the pinned revision `077b5c2f5c43bd3239fd605a0600229e8facbd4a`,
read by the tests from a local snapshot through `GLM4_0414_CHECKPOINT_PATH`
and by the server by its Hub id with `--revision`. The environment also set
`NEURON_LOGICAL_NC_CONFIG=2`. After the weights load, the workers log
`Neuron HBM: 7.73 GiB used, 16.27 GiB free (trn2, LNC 2)` and a KV cache
budget from 24.00 GiB of HBM per logical NeuronCore and 7.72 GiB of weights.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (the default `neuron_native` route), with `GLM4_0414_CHECKPOINT_PATH` set | 22 passed, 0 failed, 0 skipped (35.50 s) |
| `test_model_accuracy[1-9216]` | TP 8, LNC 2, BF16, batch 1, model length 9,216, one 1,024-token prefill graph (KV segment 1,024), 2 prompts × 16 greedy tokens | PASSED (322.193 s), per-prompt two-way check 2/2 |
| `test_model_accuracy[4-9216]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (492.375 s), per-prompt two-way check 2/2 |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/glm4` | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server: an 8,116-token prompt (a synthetic ledger of 293 trade records and a request for a report), `max_tokens` 1024, `temperature` 0, `ignore_eos` | passed: 8,116 prompt tokens (8 segmented prefill steps), 1,024 completion tokens (9,140 of the 9,216 positions), `finish_reason` `length`, 28.8 s |

The integration test took 815.46 s for both cases, including the HuggingFace
reference (45.60 s, computed once) and the graph compilation (208.06 s for
`[1-9216]`, 235.42 s for `[4-9216]`). Both cases and the server warmed up one
prefill graph (`bucket_size=1024, kv_segment_size=1024`) and one decode batch
bucket. The long-prompt smoke checks lengths and the finish reason only; its
completion starts `'Okay, here is a detailed report summarizing the trade record'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-9216]` | 1/2, `The color of the sky is` | PASSED | 0.0123 at token 14 | 0.0123 at token 14 | 0.0123 at token 14 | 0.0138 at token 11 | none |
| `[1-9216]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0124 at token 7 | 0.0187 at token 7 | 0.0203 at token 7 | 0.0230 at token 10 | at token 11, gap 0.0000 |
| `[4-9216]` | 1/2, `The color of the sky is` | PASSED | 0.0123 at token 14 | 0.0123 at token 14 | 0.0124 at token 6 | 0.0208 at token 5 | at token 11 in all 4 rows, gap 0.0000 |
| `[4-9216]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0129 at token 7 | 0.0156 at token 7 | 0.0205 at token 13 | 0.0277 at token 7 | none |

Neuron against the CPU BF16 reference; token 0 is the first generated token.
Every generated token is within every bound (16 per prompt, and in `[4-9216]`
the same maxima in all 4 rows). The FP32 reference continues the prompts with
`' blue because of the way the atmosphere scatters sunlight. The atmosphere is made up'`
and
`' The printing press was invented in the Holy Roman Empire by the German Johannes Gutenberg around'`.

Both argmax divergences are at generated token 11, where the FP32 reference
picks `' The'` (prompt 1) and `' the'` (prompt 2), and both are ties (gap
0.0000) between the Neuron logits of the Neuron greedy token and the CPU BF16
argmax. In `[1-9216]` the Neuron tokens follow the FP32 greedy sequence for all
16 tokens of both prompts. In `[4-9216]` the Neuron token at 11 differs from
the FP32 token for both prompts (it equals the CPU BF16 argmax for prompt 2 and
ties with it for prompt 1), and the validator continues along the FP32
sequence.

Both cases meet `result.passed` on the per-prompt two-way check; the aggregate
σ-ratio, 0.8863 (`[1-9216]`) and 0.8853 (`[4-9216]`), is also ≤ 1.0. `agg_bc`
is FAIL in both: the cross-prompt Bhattacharyya coefficient is below 0.99 at 4
generated tokens in `[1-9216]` (lowest 0.9643, token 14) and at 7 in
`[4-9216]` (lowest 0.9716, token 5).

Error against the FP32 reference (max over the 16 generated tokens; batch row
0 for `[4-9216]`, the only row the log prints):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-9216]` | 1/2 | 0.0183 | 0.0158 | 0.86x | 0.0174 | 0.0157 | 0.90x |
| `[1-9216]` | 2/2 | 0.0141 | 0.0172 | 1.22x | 0.0160 | 0.0148 | 0.93x |
| `[4-9216]` | 1/2 | 0.0183 | 0.0095 | 0.52x | 0.0174 | 0.0129 | 0.74x |
| `[4-9216]` | 2/2 | 0.0141 | 0.0192 | 1.36x | 0.0160 | 0.0181 | 1.13x |

The informational checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` (Neuron
maximum below 1.5 × the CPU BF16 maximum over every row and token) are 2/2 in
both cases. Per token, the largest L-inf ratio is 1.66x (prompt 2, token 1) in
`[1-9216]` and 1.43x (prompt 2, token 10) in `[4-9216]`, and the largest L2
ratio is 1.10x (prompt 2, token 4) and 1.13x (prompt 2, token 7).
`pp_tok_linf_1.5x` is 1/2 in `[1-9216]` and 2/2 in `[4-9216]`;
`pp_tok_l2_1.5x`, `pp_tok_linf_2.0x` and `pp_tok_l2_2.0x` are 2/2 in both. The
test asserts none of these.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. One request
with all 3 prompts at `max_tokens` 16 returned a prefix of each output.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. It is the largest city in France. It is located on t'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n<0: \n        print("Incorrect input") \n    # First'` |

### Exceptions

Not tested or not supported:

- TP sizes other than 8 on Neuron (CPU mode covers TP 2 and TP 4 with tiny
  models), LNC 1, more than one node, Trn3, and vLLM Neuron versions other
  than 0.32.0.1.3.0.
- Logit accuracy beyond the first 16 generated tokens of the two short
  prompts, and batch sizes other than 1 and 4 in the logit test. A prompt that
  spans several prefill chunks ran on Neuron only in the long-prompt smoke,
  without a reference comparison.
- Context beyond the 9,140 positions that the long-prompt smoke reaches; the
  checkpoint has 32,768 positions.
- Full prefill in one step on Neuron (CPU mode covers it with a tiny model).
- Quantization, the FP8 KV cache, prefix caching, LoRA, speculative decoding,
  disaggregated prefill and decode, and pipeline or data parallelism.
- Non-greedy on-device sampling and asynchronous scheduling.
- The offline `LLM(...)` example as written: the integration test builds
  `LLM(...)` with the same parallelism, length, prefill and LNC arguments, but
  from a local copy of the pinned revision, with its own registration, the
  logit arguments and one decode batch bucket per case.
- Dataset evaluation (for example GSM8K or MMLU) and other `Glm4ForCausalLM`
  checkpoints.
