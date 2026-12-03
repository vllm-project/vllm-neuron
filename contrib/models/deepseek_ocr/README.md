# DeepSeek-OCR (Text)

This folder serves the text path of DeepSeek-OCR with vLLM on AWS Trainium
through the `vllm-neuron` plugin: the text decoder and the LM head of
`deepseek-ai/DeepSeek-OCR`, in BF16. The decoder is a DeepseekV2 decoder
without multi-head latent attention: 12 layers, multi-head attention (10 Q
heads, 10 KV heads, head_dim 128), a dense SiLU MLP in layer 0 and a mixture
of experts in layers 1-11 (64 routed experts with top-6 softmax routing and 2
shared experts), and a separate LM head. The SAM and CLIP vision encoder is
not implemented: the model takes text in and gives text out. `src/README.md`
describes the architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/deepseek_ocr
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `DeepseekOCRForCausalLM`, the architecture in the checkpoint's
`config.json`, in every vLLM process: the front end, the engine core and each
Neuron worker. `vllm serve` and `LLM(...)` then find the architecture with no
other setup.

vLLM has its own class for `DeepseekOCRForCausalLM`, which takes image input.
This registration replaces it while the package is installed. The
differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal config for the model
  and serves the checkpoint as a text model. The vision encoder, projector
  and image separator weights of the checkpoint are not loaded.
- Expert parallelism is not implemented: the factory rejects
  `--enable-expert-parallel`. The experts shard on their intermediate
  dimension across the tensor parallel group.

vLLM reads the checkpoint's `config.json` (`model_type` `deepseek_vl_v2`)
with its own config class, and the tokenizer is a `LlamaTokenizerFast`, so
the commands below need no `--trust-remote-code`.

The configuration of the tests and of the commands below is tensor
parallelism 2 at LNC 1 on one `trn2.48xlarge`: 2 logical NeuronCores (2
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 10 Q heads and 10 KV heads give each rank 5 Q heads and 5 KV heads.
The BF16 text decoder and LM head weights are about 5.9 GB, so each rank
holds about 3 GB of the 12 GiB of HBM that a rank has at LNC 1. Each worker
of the validation run logged 2.73 GiB of model weights. The model length is
2048 tokens, and a prompt prefills in one step (`--max-num-batched-tokens`
equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

`--host 127.0.0.1` keeps the server local to the host; it listens on port
8000.

```bash
vllm serve deepseek-ai/DeepSeek-OCR \
    --host 127.0.0.1 --port 8000 \
    --revision 9f30c71f441d010e5429c532364a86705536c53a \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on, because a
  later chunk would not see the earlier ones. Segmented prefill is untested
  on a device.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--no-enable-prefix-caching` and `--no-async-scheduling` keep the setup of
  the integration test, which needs `--no-async-scheduling` for the
  logprobs.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors file of a Hub id from the Hub's default
  branch (it downloads it without a revision). To serve the weights of the
  pinned revision in any case, download that revision and pass its local
  directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "deepseek-ai/DeepSeek-OCR",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="deepseek-ai/DeepSeek-OCR",
    revision="9f30c71f441d010e5429c532364a86705536c53a",
    dtype="bfloat16",
    tensor_parallel_size=2,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
for output in llm.generate(["The capital of France is"], sampling_params):
    print(output.outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)      | 2.33 and earlier |
| ---------------------- | ------------------------------------ | ---------------- |
| Trn3                   | Not tested                           | Not tested       |
| Trn2                   | Working (TP 2, LNC 1)                | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/deepseek-ai/DeepSeek-OCR/tree/9f30c71f441d010e5429c532364a86705536c53a>
  — the checkpoint that the tests use, at revision
  `9f30c71f441d010e5429c532364a86705536c53a`, which the tests pin. The
  checkpoint's `LICENSE` file is the MIT license.

Other DeepSeek-OCR checkpoints are untested. The config and the factory
reject multi-head latent attention (`use_mla` true), Q or KV LoRA ranks, a
router other than the greedy top-k over softmax scores, group-limited
routing, top-k normalization, a routed scale other than 1.0, attention bias,
an activation other than SiLU, tied embeddings, a RoPE type other than
`default`, a dtype other than BF16, a quantization other than BF16, expert
parallelism, a TP degree that does not divide the heads, the intermediate sizes or the vocabulary (TP 1 and 2 fit), and a
chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `DEEPSEEK_OCR_CHECKPOINT_DIR` (a
local snapshot of the pinned revision) when it is set, and from the
HuggingFace Hub otherwise. The unit tests read only small files of the
checkpoint: the `model.safetensors.index.json` and the tokenizer files.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 2
and LNC 1 and validates its logits, with two short text prompts and 16
generated tokens each at a 2048-token model length, batch 1 and batch 4. The
checkpoint's HF modeling code is remote code with no `AutoModelForCausalLM`
entry, and the transformers `DeepseekV2ForCausalLM` implements only the
latent-attention variant, so the golden reference is the `model_loader` of
`test/deepseek_ocr_reference.py`: an independent PyTorch transcription of
the upstream DeepseekV2 text decoder without latent attention, which reads
the checkpoint directly. The goldens are an FP32 greedy baseline and a BF16
pass teacher-forced along it. The test asserts `result.passed` of
`multi_prompt_logit_validation`, which is true when every prompt passes the
two-way check against `TOL_MAP`, or when the aggregate σ-ratio is at most
1.0, or when the aggregate Bhattacharyya check passes. It does not assert the
per-prompt FP32 checks (`pp_max_linf_1.5x`, `pp_max_l2_1.5x`). It needs 2
logical NeuronCores at LNC 1 of one `trn2.48xlarge`. The test registers the
architecture in its own process and fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/deepseek_ocr/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not
  a pooling or multimodal model).
- `test_config.py`: the text config of the pinned checkpoint from each config
  form (vLLM's `DeepseekVLV2Config`, a dict, a path and a directory), the
  rejected configurations, the TP degrees, the prefill chunking rule, and
  the pinned revision in the tests and the READMEs.
- `test_weight_mapping.py`: the weight mappings against the checkpoint index
  of the pinned revision: every text tensor maps to one parameter, and only
  the vision tensors stay unmapped.
- `test_tiny_model_cpu.py`: a tiny random checkpoint in the DeepSeek-OCR
  layout with the attention geometry of the checkpoint (3 layers, 8 routed
  experts) on 2 CPU ranks (TP 2). It checks that the shards of the production
  `load_weights` put back together give the checkpoint, that the router gives
  the affinities of the reference gate bit for bit, and that the logits match
  the reference (FP32 and BF16, three-way) for a padded prefill (the padding
  slots of -1 do not reach the last KV block), a two-chunk segmented prefill
  and batch-2 decode steps. The ranks run with one CPU thread each, so the
  test runs the reference gate with the same thread count: the BLAS does not
  promise the same float32 GEMM bits at another thread count, and on some
  hosts the many-thread GEMM sums the gate logits in another order.
- `test_engine_cpu.py`: the tiny checkpoint with the full 129,280-id
  vocabulary and the tokenizer of the pinned checkpoint, served by a vLLM
  `LLM(...)` engine in CPU mode at TP 2 with the logit-test arguments. It
  checks that vLLM serves the checkpoint as a text model, and that the raw
  logits of 4 generated tokens for each of the two test prompts have the
  model's width and match the reference along the generated tokens (FP32 and
  BF16, three-way).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/deepseek_ocr/test/unit -v --timeout=1800
```

Result on the host CPU (vLLM Neuron 0.32.0.1.3.0): 31 passed, 0 failed, 0 skipped,
also on the host CPU of the `trn2.48xlarge` of the validation report (178.77 s).

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU paths of the kernels.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

Every result in this section comes from one run on one `trn2.48xlarge`, at
TP 2 and LNC 1, of the tests in this folder at this revision: the unit tests,
the integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 2 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint:
[deepseek-ai/DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR)
at revision `9f30c71f441d010e5429c532364a86705536c53a`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`DEEPSEEK_OCR_CHECKPOINT_DIR`. The server was started with the Hub id and
`--revision`; the default branch of the Hub repository is at the pinned
revision, so the weight loader read the same files (see the `--revision` note
under Usage).

The integration test and the server ran with
`VLLM_NEURON_BACKEND=neuron_native`, `NEURON_LOGICAL_NC_CONFIG=1`,
`VLLM_ENGINE_READY_TIMEOUT_S=5400`, `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`
and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600` in the environment, in addition
to `"logical_nc_config": 1`. In each integration case and in the server, every
HBM line that the workers logged reads
`Neuron HBM: 2.74 GiB used, 9.26 GiB free (trn2, LNC 1)`, with 2.73 GiB of
model weights in the 12.00 GiB of HBM of its logical core, and the engine
logged a KV cache of 115,744 tokens. TP 2 uses 2 of the 128 logical
NeuronCores of the instance. Each engine logged the `[lnc1-fallback]`
warnings for `moe_block_tkg` and `moe_cte.shard_on_block`: at LNC 1 the
decode MoE block and the prefill routed experts run on their PyTorch
fallbacks (see `src/README.md`).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` and `VLLM_NEURON_BACKEND=neuron_native`, on the host CPU of the same instance | 31 passed, 0 failed, 0 skipped (178.77 s): 23 in `test_config.py`, 1 in `test_engine_cpu.py`, 3 in `test_registration.py`, 3 in `test_tiny_model_cpu.py`, 1 in `test_weight_mapping.py` |
| `test_model_accuracy[1-2048]` | TP 2, LNC 1, BF16, batch 1, model length 2,048, one-step prefill (`max_num_batched_tokens` 2,048), 2 prompts (7 and 12 tokens) × 16 greedy tokens, on-device greedy sampling | PASSED (128.961 s). `result.passed` on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Aggregate σ-ratio 0.6895 ≤ 1.0; `agg_bc` FAIL. `pp_max_linf_1.5x` 1/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, 64 validated tokens per prompt) | PASSED (201.676 s). `result.passed` on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound in all 4 rows, no argmax divergence. Aggregate σ-ratio 0.6895 ≤ 1.0; `agg_bc` FAIL. `pp_max_linf_1.5x` 1/2 and `pp_max_l2_1.5x` 2/2 (not asserted). The maximum errors are the same in all 4 rows |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/deepseek_ocr` (the plugin entry point registers the model) | passed (3/3 prompts): a non-empty completion of 32 tokens each. One request with all 3 prompts at `max_tokens` 16 returned, for each prompt, a prefix of its 32-token output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,452-token text prompt (a synthetic ledger of 54 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,452 prompt tokens, 512 completion tokens (1,964 of the 2,048 positions), `finish_reason` `length`, 10.0 s |

The integration test took 331.54 s for both cases, including the engine start
of each case. The first case computed the CPU references on the host CPU and
stored them in the golden cache (`VLLM_NEURON_GOLDEN_CACHE_DIR`); the second
case read them from it.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`' The following is a detailed report that summarizes the ledg'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0105 at token 9 (`' for'`) | 0.0141 at token 1 (`' fascinating'`) | 0.0230 at token 1 (`' fascinating'`) | 0.0347 at token 1 (`' fascinating'`) | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0253 at token 8 (`' the'`) | 0.0392 at token 8 (`' the'`) | 0.0708 at token 5 (`' device'`) | 0.0744 at token 5 (`' device'`) | none |
| `[4-2048]` | 1/2 | PASSED | 0.0105 at token 9 (`' for'`) | 0.0141 at token 1 (`' fascinating'`) | 0.0230 at token 1 (`' fascinating'`) | 0.0347 at token 1 (`' fascinating'`) | none |
| `[4-2048]` | 2/2 | PASSED | 0.0253 at token 8 (`' the'`) | 0.0392 at token 8 (`' the'`) | 0.0708 at token 5 (`' device'`) | 0.0744 at token 5 (`' device'`) | none |

The K columns compare Neuron with the CPU BF16 reference. Token = generated
token (0 is the first), with the token of the FP32 greedy sequence at that
step. The 16-token FP32 greedy continuations of the two prompts are:

- `' a fascinating topic that has been studied by scientists for many years. The sky is'`
- `'The printing press is a device that revolutionized the way information was shared and disseminated in'`

In `[4-2048]` the maximum errors of each prompt are the same in all 4 batch
rows and the same as in `[1-2048]`, and so are the three-way metrics below.
Before it compares, the validator removes a constant shift from the logits;
the largest shift was 0.074771 (prompt 1) and 0.318885 (prompt 2) in both
cases.

Both cases passed `result.passed` on the per-prompt two-way check: both
prompts are within every `TOL_MAP` bound at every generated token, with no
argmax divergence (2/2 prompts). The aggregate σ-ratio, 0.6895 in both cases
(the RMS of the Neuron errors against FP32 over every prompt, batch row and
generated token, divided by the RMS of the CPU BF16 errors against FP32), is
also ≤ 1.0. `agg_bc`, which needs a Bhattacharyya coefficient of at least
0.99 at every generated token over the errors of both prompts, fails in both
cases (0.7336 at its lowest, token 5).

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0227 (token 2) | 0.0350 (token 1) | 1.54x | 0.0312 (token 2) | 0.0310 (token 1) | 0.99x |
| `[1-2048]` | 2/2 | 0.0770 (token 5) | 0.0299 (token 10) | 0.39x | 0.0635 (token 5) | 0.0324 (token 14) | 0.51x |
| `[4-2048]` | 1/2 | 0.0227 (token 2) | 0.0350 (token 1) | 1.54x | 0.0312 (token 2) | 0.0310 (token 1) | 0.99x |
| `[4-2048]` | 2/2 | 0.0770 (token 5) | 0.0299 (token 10) | 0.39x | 0.0635 (token 5) | 0.0324 (token 14) | 0.51x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token.
`pp_max_l2_1.5x` is 2/2 in both cases. `pp_max_linf_1.5x` is 1/2 in both
cases: prompt 1 has a Neuron L-inf of 0.0350 at generated token 1
(`' fascinating'`) against a CPU BF16 maximum of 0.0227, a ratio of 1.54x.
The test does not assert these checks, because both cases pass the per-prompt
two-way check. At that token, the Neuron errors against FP32 are 2.22x the
CPU BF16 errors for L-inf (0.0350 against 0.0158) and 2.15x for L2 (0.0310
against 0.0144), with a Bhattacharyya coefficient of 0.8821; it is also the
token of the largest K50, K1000 and All errors of prompt 1, all within their
bounds. The per-prompt and aggregate checks that the log prints for
information are `pp_max_linf_2.0x` and `pp_max_l2_2.0x` 2/2,
`pp_static_0.05` 2/2, `pp_static_0.03` 1/2, `pp_tok_linf_1.5x`,
`pp_tok_linf_2.0x`, `pp_tok_l2_1.5x` and `pp_tok_l2_2.0x` 1/2 (prompt 1, at
token 1), `agg_linf_1.5x` and `agg_l2_1.5x` PASS, and `agg_linf_1.2x` and
`agg_l2_1.2x` FAIL, in both cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The second
output has 39 characters, so its literal is the whole output.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. It is located in the north-central part of the count'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` |
| `def fibonacci(n):` | `'\r\n    if n <= 1:\r\n        return n\r\n    else:\r\n        retur'` |

The requests are raw text prompts. The serve smoke checks only that each
request returns a non-empty completion, not its content; the logit test is
the accuracy check.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `DeepseekOCRForCausalLM` (the `architectures` field of the checkpoint) |
| Implementation | Text decoder and LM head, BF16 |
| Parallelism | TP 2 at LNC 1 on one `trn2.48xlarge` (5 Q heads and 5 KV heads per rank; every rank holds all 64 experts with half of their intermediate dimension) |
| Context length | `--max-model-len 2048`; the integration test prompts have 7 and 12 tokens, plus 16 generated tokens; the long-prompt serve smoke sent a 1,452-token text prompt with 512 generated tokens and checks only the lengths and the finish reason; contexts beyond 28 tokens are untested by the logit test, and model lengths above 2048 are untested |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/deepseek_ocr` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 2 at LNC 1 on one `trn2.48xlarge` is the tested setup. TP 1 (the
  only other degree that the sizes allow) and LNC 2 are untested. Expert
  parallelism is not implemented.
- The run set `NEURON_LOGICAL_NC_CONFIG=1` as well as `"logical_nc_config": 1`,
  so it did not exercise an environment that presets
  `NEURON_LOGICAL_NC_CONFIG=2` with only `"logical_nc_config": 1` to override
  it.
- At LNC 1 the plugin runs the prefill MoE (`moe_cte`, `shard_on_block`) and
  the decode MoE block (`moe_block_tkg`) on their PyTorch fallbacks, because
  those kernels need 2 cores for BF16 weights; the run logged the
  `[lnc1-fallback]` warning for both. The kernel paths of these two calls are
  untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers only the two short prompts of 7 and 12 tokens (plus
  16 generated tokens, 28 tokens at most). Longer contexts are untested by
  the logit test: the long-prompt serve smoke (1,452 prompt tokens and 512
  generated tokens, 1,964 tokens) checks only the token counts and the
  finish reason. Model lengths above 2048 tokens are untested. The
  checkpoint's `max_position_embeddings` is 8192.
- Batch sizes other than 1 and 4 in the logit test are untested.
- The serve outputs, the server's request with 3 prompts and the long-prompt
  completion are not checked against a reference.
- Image input, and with it OCR, is not implemented: the SAM and CLIP vision
  encoder, the projector and the image separator tensors of the checkpoint
  are not part of this folder.
- Only `/v1/completions` is exercised (and `/tokenize`, which sized the long
  prompt). The checkpoint's prompt format for OCR and `/v1/chat/completions`
  are untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, decode context-length buckets, LoRA,
  speculative decoding, async scheduling, non-greedy on-device sampling, and
  a dataset accuracy evaluation. The run times above are not performance
  measurements.
- The offline `LLM(...)` example in Usage was not run as written. The
  integration test builds its engine with the same TP, LNC and lengths, the
  same buckets in `[4-2048]` (a decode batch bucket of 1 in `[1-2048]`), plus
  the logit-validation arguments and its own registration.
- Other DeepSeek-OCR checkpoints are untested.
