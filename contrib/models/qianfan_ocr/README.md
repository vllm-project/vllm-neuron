# Qianfan-OCR (text decoder, Qianfan-OCR)

This folder serves the text path of Qianfan-OCR with vLLM on AWS Trainium
through the `vllm-neuron` plugin: the text decoder and the LM head of
`baidu/Qianfan-OCR`, in BF16. The decoder is a dense Qwen3 decoder with 36
layers, hidden size 2560, GQA attention (32 Q heads, 8 KV heads, head_dim 128)
with a per-head RMSNorm on Q and K, a SiLU gated MLP of size 9728, 1D RoPE
(`rope_theta` 5e6) and a separate LM head over 153,678 ids. The checkpoint is
a document OCR model that reads images through an InternViT vision tower and a
pixel-shuffle projector. Those two parts are not implemented here: the model
takes text in and gives text out, so it does not do OCR. `src/README.md`
describes the architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/qianfan_ocr
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `QianfanOCRForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup. `pip uninstall vllm-neuron-contrib-qianfan-ocr`
removes the registration.

vLLM has its own class for `QianfanOCRForConditionalGeneration` (in
`vllm/model_executor/models/qianfan_ocr.py`, an InternVL-family model that
takes image input). This registration replaces it for every checkpoint with
that architecture while the package is installed. The differences from vLLM's
class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal processor for the model
  and serves the checkpoint as a text model. Image input is not supported.
  The vision tensors of the checkpoint (`vision_model.*` and `mlp1.*`) are
  not loaded.
- The KV cache is BF16 only. The factory rejects another `--kv-cache-dtype`.

transformers (5.17 in the vLLM Neuron 0.32.0.1.3.0 image) has the
configuration class of `model_type` `qianfan_ocr`, so vLLM reads `config.json`
without `--trust-remote-code`. The tokenizer is the `Qwen2Tokenizer` of
transformers, with 151,643 base ids and 1,045 added tokens; the model scores
153,678 ids.

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 1 on one `trn2.48xlarge`: 8 logical NeuronCores (8
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 32 Q heads and 8 KV heads give each rank 4 Q heads and 1 KV head. The
153,678 vocabulary ids do not divide by 8, so each rank holds 19,210 columns
of the embedding and of the LM head, and the last rank 2 zero pad columns,
which the model masks. The BF16 text weights (about 8.8 GB) take 1.03 GiB of
the 12 GiB of HBM of each rank in the worker log of the validation run. The
model length is 2048 tokens, and a prompt prefills in one step
(`--max-num-batched-tokens` equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve baidu/Qianfan-OCR \
    --host 127.0.0.1 --port 8000 \
    --revision 623bf5d20d446abdb36606aa4547cd0c18886fe5 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` when segmented prefill is off, because a
  later chunk would not see the earlier ones. Segmented prefill is untested
  on a device.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--no-enable-prefix-caching` and `--no-async-scheduling` keep the setup of
  the integration test.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the Hub's default
  branch (it downloads them without a revision). At the time of writing the
  default branch is the pinned revision. To serve the weights of the pinned
  revision in any case, download that revision and pass its local directory
  as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "baidu/Qianfan-OCR",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="baidu/Qianfan-OCR",
    revision="623bf5d20d446abdb36606aa4547cd0c18886fe5",
    dtype="bfloat16",
    tensor_parallel_size=8,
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/baidu/Qianfan-OCR/tree/623bf5d20d446abdb36606aa4547cd0c18886fe5>
  — the checkpoint that the tests use, at revision
  `623bf5d20d446abdb36606aa4547cd0c18886fe5`, which the tests pin. The model
  card lists the Apache-2.0 license.

Other Qianfan-OCR checkpoints are untested. The config and the factory reject
a `text_config` whose `model_type` is not `qwen3`, an activation other than
SiLU, an attention bias, a sliding window (`use_sliding_window` true), a RoPE
type other than the default, a RoPE scaling factor, tied embeddings
(`tie_word_embeddings` true), a quantized checkpoint (`quantization_config`),
a quantization other than BF16, a KV cache dtype other than BF16, a TP degree
that does not divide the Q heads or the intermediate size, a TP degree that
neither divides the KV heads nor is a multiple of them, and a chunked prefill
without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `QIANFAN_OCR_CHECKPOINT_DIR` (a
local snapshot of the pinned revision) when it is set, and from the
HuggingFace Hub otherwise. The unit tests read only small files of the
checkpoint: the `config.json`, the `model.safetensors.index.json` and the
tokenizer files.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 1 and validates its logits against the HF reference, with two short
text prompts and 16 generated tokens each at a 2048-token model length, batch
1 and batch 4. The reference is the `Qwen3ForCausalLM` class of transformers,
built from the checkpoint's `text_config`, with the text weights of the
checkpoint. For a text prompt that is the computation of the checkpoint's own
transformers class. The test asserts `result.passed` of
`multi_prompt_logit_validation`. It needs 8 NeuronCores of one
`trn2.48xlarge`. The test registers the architecture in its own process and
fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/qianfan_ocr/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory (a text generation model, with no
  multimodal interface), and the pinned revision in the tests and both
  READMEs.
- `test_config.py`: the text config of the pinned checkpoint from each config
  form (a dict, a path, and the transformers config of `qianfan_ocr`), the
  rejected configurations, the TP layout of the heads and of the padded
  vocabulary, and the prefill chunking rule.
- `test_weight_mapping.py`: the weight mappings against the checkpoint index
  of the pinned revision: every text tensor maps to one parameter, and only
  the vision tensors stay unmapped.
- `test_tiny_model_cpu.py`: a tiny random checkpoint in the Qianfan-OCR
  layout with the head geometry of the checkpoint and a 1022-id vocabulary
  that does not divide by 8, on 8 CPU ranks (TP 8). It checks that the shards
  of the production `load_weights` put back together give the checkpoint
  (with zero pad rows and columns), and that the logits match the transformers
  `Qwen3ForCausalLM` (FP32 and BF16, three-way) for a padded prefill (the
  padding slots of -1 do not reach the last KV block), a two-chunk segmented
  prefill and batch-2 decode steps.
- `test_engine_cpu.py`: a tiny random checkpoint with the full 153,678-id
  vocabulary and the tokenizer of the pinned checkpoint, served by a vLLM
  `LLM(...)` engine in CPU mode at TP 8 with the logit-test arguments. It
  checks that vLLM serves the checkpoint as a text model, and that the raw
  logits of 4 generated tokens for each of the two test prompts have the
  model's width and match the transformers `Qwen3ForCausalLM` along the
  generated tokens (FP32 and BF16, three-way).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qianfan_ocr/test/unit -v
```

Result on the host CPU of the `trn2.48xlarge` of the validation report, with
`QIANFAN_OCR_CHECKPOINT_DIR` set: 24 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code and tests in this
folder on one `trn2.48xlarge`, at TP 8 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [baidu/Qianfan-OCR](https://huggingface.co/baidu/Qianfan-OCR) at
revision `623bf5d20d446abdb36606aa4547cd0c18886fe5`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `QIANFAN_OCR_CHECKPOINT_DIR`; the server loaded the
checkpoint by its Hub id with `--revision`.

The integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1`,
`VLLM_NEURON_BACKEND=neuron_native`, `VLLM_ENGINE_READY_TIMEOUT_S=5400`,
`NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400` and
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600` in the environment, and with
`"logical_nc_config": 1`. `neuron-ls` on the instance reported a default
`logical-neuroncore-config` of 2; with these settings every worker logged
`Neuron HBM: 1.03 GiB used, 10.97 GiB free (trn2, LNC 1)`. The KV cache budget line gives 12.00
GiB of HBM per logical NeuronCore and 1.03 GiB of model weights per rank, and
the engine reported a KV cache of 192,928 tokens. TP 8 uses 8 of the 128
logical NeuronCores of the instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU of the instance, with `QIANFAN_OCR_CHECKPOINT_DIR` set | 24 passed, 0 failed, 0 skipped (102.35 s), including the CPU-mode vLLM engine run `test_engine_cpu.py::test_engine_logits_match_hf` (62.97 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, `max_num_batched_tokens` 2,048 (each prompt prefills in one step, segmented prefill off), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (118.940 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Aggregate σ-ratio 1.0633 > 1.0 and `agg_bc` FAIL |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (113.377 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Aggregate σ-ratio 0.9795 ≤ 1.0, which passes too; `agg_bc` FAIL |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/qianfan_ocr` (the package declares no dependencies), which adds the `qianfan_ocr_neuron.plugin:register` entry point to `vllm.general_plugins` | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,447-token prompt (a synthetic ledger of 46 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, prefilled in one step; 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length`, 4.7 s |

The integration test took 233.21 s for both cases. That includes the
HuggingFace references (computed once on the host CPU, in 14.96 s, then read
from the golden cache) and the engine start of each case. vLLM logs the
profile, KV cache and warmup step of the engine start as 67.23 s and 65.34 s,
of which 65.90 s and 64.06 s are graph compilation; for the server it logs
66.26 s, of which 64.96 s are compilation.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`' \n\n**Quito Depot:**\n- Day 126: Weighed 955 units of tea. The'`. The
completion lists records of the ledger depot by depot. The run kept its first
400 and last 200 characters. The six records in the first 400 characters (the
sixth cut off after `ti`) are records of the ledger, with the same depot,
day, action, quantity and item.
Of the three records in the last 200 characters, one (Perth, day 330) is in
the ledger and two (day 323, 437 units of timber; day 15, 365 units of
pepper) are not.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0182 at token 14 (`' scattered'`) | 0.0206 at token 10 (`' Short'`) | 0.0262 at token 10 (`' Short'`) | 0.0356 at token 10 (`' Short'`) | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0136 at token 5 (`'0'`) | 0.0136 at token 5 (`'0'`) | 0.0136 at token 5 (`'0'`) | 0.0136 at token 5 (`'0'`) | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0231 at token 10 (`' Short'`) | 0.0231 at token 10 (`' Short'`) | 0.0324 at token 10 (`' Short'`) | 0.0366 at token 10 (`' Short'`) | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0074 at token 1 (`' '`) | 0.0097 at token 4 (`'5'`) | 0.0108 at token 13 (`','`) | 0.0147 at token 3 (`'4'`) | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first), with its text in the FP32 reference sequence. Every generated token of
every prompt passed: 16 per prompt in `[1-2048]` and 64 per prompt (16 in each
of 4 batch rows) in `[4-2048]`. In `[4-2048]` the per-row maxima are the same
in all 4 rows; they differ from the `[1-2048]` values, which come from the
batch-1 graphs. Before it compares, the validator removes a constant shift
from the logits; the largest shift was 0.240903 (prompt 1) and 0.111232
(prompt 2) in `[1-2048]`, and 0.166274 and 0.124131 in `[4-2048]`. The FP32
reference continues the prompts with
`' determined by the scattering of sunlight by the atmosphere. Shorter wavelengths are scattered more'`
and
`' In 1450, Johannes Gutenberg invented the printing press, which revolution'`.
No generated token of either case has an argmax divergence: at every step,
Neuron's greedy token is the argmax of the CPU BF16 reference.

`[1-2048]` passed `result.passed` on the per-prompt two-way check alone
(two-way validation 2/2 prompts): its aggregate σ-ratio is 1.0633 (> 1.0),
and its `agg_bc` is FAIL, because the cross-prompt Bhattacharyya coefficient
is below 0.99 at generated tokens 4 (0.9476) and 14 (0.9739). `[4-2048]`
passed on the per-prompt two-way check (2/2 prompts) and on the aggregate
σ-ratio, 0.9795 ≤ 1.0; its `agg_bc` is FAIL (0.9772 at token 4 and 0.9888 at
token 12). The test asserts only `result.passed`; the per-prompt FP32 checks
`pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which the log prints for
information, are 2/2 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0236 | 0.0221 | 0.94x | 0.0347 | 0.0378 | 1.09x |
| `[1-2048]` | 2/2 | 0.0108 | 0.0106 | 0.98x | 0.0307 | 0.0296 | 0.96x |
| `[4-2048]` | 1/2 | 0.0236 | 0.0201 | 0.85x | 0.0347 | 0.0319 | 0.92x |
| `[4-2048]` | 2/2 | 0.0108 | 0.0104 | 0.96x | 0.0307 | 0.0297 | 0.97x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.09x.

Token by token, the largest ratios in `[1-2048]` are 1.44x (L-inf, prompt 1,
token 13), 1.49x (L2, prompt 1, token 14), 1.30x (L-inf, prompt 2, token 4)
and 1.61x (L2, prompt 2, token 4). In `[4-2048]` (row 0) they are 1.09x
(L-inf, prompt 1, tokens 1 and 3), 1.10x (L2, prompt 1, token 3), 1.28x
(L-inf, prompt 2, token 6) and 1.43x (L2, prompt 2, token 4). Of the
per-token checks that the log prints for information, `pp_tok_l2_1.5x` is 1/2
in `[1-2048]` and 2/2 in `[4-2048]`, and `pp_tok_linf_1.5x`,
`pp_tok_linf_2.0x` and `pp_tok_l2_2.0x` are 2/2 in both cases. The test does
not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' in Paris. Paris is located in the northwestern region of Fr'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n<=0: \n        return "Input should be a positive i'` |

The prompts are 5, 14 and 4 tokens long. The first output goes on to name
the Île-de-France region and the Seine. The third continues the function with
an `elif n==1:` branch that returns 0.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `QianfanOCRForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Text decoder and LM head, BF16 |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (4 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test uses two short prompts, and the long-prompt serve smoke reaches 1,959 positions |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/qianfan_ocr` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 8 at LNC 1 on one `trn2.48xlarge` ran on a device. Other TP
  degrees (the model also accepts TP 1, 2, 4, 16 and 32) and LNC 2 are
  untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- Logit accuracy beyond the first 16 generated tokens of the two short
  prompts (sequences of at most 27 tokens), and batch sizes other than 1 and
  4 in the logit test. The long-prompt serve smoke ran one 1,447-token prompt
  with 512 generated tokens (1,959 positions) and checks only the prompt
  length, the completion length and the finish reason, not the text against
  a reference. Model lengths above 2048 tokens are untested. The
  checkpoint's `max_position_embeddings` is 32768.
- Image input, and with it OCR, is not implemented: the vision tower and the
  projector of the checkpoint are not part of this folder.
- Only `/v1/completions` is exercised. The chat template of the checkpoint and
  `/v1/chat/completions` are untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, decode context-length buckets, LoRA,
  speculative decoding, async scheduling, non-greedy on-device sampling, and
  a dataset accuracy evaluation.
- The offline `LLM(...)` example in Usage was not run as written. The
  integration test builds its engine with the same TP, LNC, lengths and
  buckets, but from a local snapshot of the pinned revision, with its own
  registration, the logit-validation arguments and one decode batch bucket
  per case. The `curl` request in Usage was not run with `curl`: the serve
  smoke sent the same request body with a Python HTTP client.
- Other Qianfan-OCR checkpoints are untested.
- The integration test packs the logits with its own
  `_full_vocab_generate_fn` instead of the plugin's
  `create_offline_vllm_generate_fn`, because the model scores 153,678 ids and
  the tokenizer has 151,643 base ids; see the function's docstring. The
  comparison and the tolerance map are the plugin's.
