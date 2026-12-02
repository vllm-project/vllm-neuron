# Qwen2.5-VL (text decoder, Qwen2.5-VL-3B-Instruct)

This folder serves the text path of Qwen2.5-VL with vLLM on AWS Trainium
through the `vllm-neuron` plugin: the text decoder and the tied LM head of
`Qwen/Qwen2.5-VL-3B-Instruct`, in BF16. The decoder is a dense Qwen2 decoder
with 36 layers, GQA attention (16 Q heads, 2 KV heads, head_dim 128) with a
bias on Q, K and V, a SiLU gated MLP, tied embeddings and M-RoPE, which is
equal to 1D RoPE for text input. The vision encoder is not implemented: the
model takes text in and gives text out. `src/README.md` describes the
architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/qwen2_5_vl
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Qwen2_5_VLForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `Qwen2_5_VLForConditionalGeneration` (its
Qwen2.5-VL model, which takes image and video input). This registration
replaces it for every checkpoint with that architecture while the package is
installed. The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal processor for the
  model and serves the checkpoint as a text model. The vision tower tensors
  of the checkpoint (`visual.*`) are not loaded.
- The positions are 1D text positions. For text input, the three M-RoPE
  sections get the same position, so the result is the same as M-RoPE.

The configuration of the tests and of the commands below is tensor
parallelism 4 at LNC 1 on one `trn2.48xlarge`: 4 logical NeuronCores (4
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 16 Q heads and 2 KV heads give each rank 4 Q heads and 1 KV head (two
ranks share each KV head), and the workers of the validation run log 1.60 GiB
of model weights in the 12 GiB of HBM of each rank. The model length is 2048
tokens, and a prompt prefills in one step (`--max-num-batched-tokens` equals
`--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve Qwen/Qwen2.5-VL-3B-Instruct \
    --host 127.0.0.1 --port 8000 \
    --revision 66285546d2b821cf421d4f5eb2576359d3770cd3 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` when segmented prefill is off, because a
  later chunk would not see the earlier ones. Segmented prefill is untested
  on a device.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the Hub's default
  branch (it downloads them without a revision). To serve the weights of the
  pinned revision, download that revision and pass its local directory as the
  model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen2.5-VL-3B-Instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen2.5-VL-3B-Instruct",
    revision="66285546d2b821cf421d4f5eb2576359d3770cd3",
    tensor_parallel_size=4,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Working (TP 4, LNC 1)                 | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3>
  — the checkpoint that the tests use, at revision
  `66285546d2b821cf421d4f5eb2576359d3770cd3`, which the tests pin. The
  checkpoint is not under Apache-2.0: its model card names the Qwen Research
  License (`license_name: qwen-research`, with a `license_link` to the
  `LICENSE` file of the repository), and that `LICENSE` file, the "Qwen
  RESEARCH LICENSE AGREEMENT", holds the terms. Read them before you use the
  weights.

Other Qwen2.5-VL checkpoints are untested. The code also builds a checkpoint
with a separate `lm_head.weight` (`tie_word_embeddings` false) and a
checkpoint with the transformers 5.x key layout (`model.language_model.*`);
both paths run only in the CPU unit tests. The config and the factory reject
a sliding window (`use_sliding_window` true), an activation other than SiLU,
a RoPE type other than the Qwen2.5-VL M-RoPE, a checkpoint dtype other than
BF16, a quantization other than BF16, a TP degree that does not divide the
heads, the intermediate size or the vocabulary, and a chunked prefill
without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `QWEN2_5_VL_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 4
and LNC 1 and validates its logits against the HF reference, with two short
text prompts and 16 generated tokens each at a 2048-token model length, batch
1 and batch 4. It asserts `result.passed` of `multi_prompt_logit_validation`.
It needs 4 NeuronCores of one `trn2.48xlarge`. The test registers the
architecture in its own process and fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/qwen2_5_vl/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's own multimodal class for the architecture before the
  registration, and vLLM's view of the factory (a text generation model, not
  a pooling or multimodal model).
- `test_config.py`: the text config of the pinned checkpoint from each config
  form, the rejected configurations, the TP head layout, and the pinned
  revision in the tests and both READMEs.
- `test_weight_mapping.py`: the weight mappings against the checkpoint index
  of the pinned revision, and the two key layouts.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the head geometry
  of the 3B model on 4 CPU ranks (TP 4). It checks that the shards of the
  production `load_weights` put back together give the checkpoint, and that
  the logits match the HF model (FP32 and BF16, three-way) for a padded
  prefill, a two-chunk segmented prefill and batch-2 decode steps.
- `test_engine_cpu.py`: a tiny random checkpoint with the full vocabulary and
  the tokenizer of the pinned checkpoint, served by a vLLM `LLM(...)` engine
  in CPU mode at TP 4 with the logit-test arguments. It checks that vLLM
  serves the checkpoint as a text model, and that the raw logits of 4
  generated tokens for each of the two test prompts match the HF model along
  the generated tokens (FP32 and BF16, three-way).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen2_5_vl/test/unit -v --timeout=1800
```

Result on the host CPU of the `trn2.48xlarge` of the validation run: 28
passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code and the tests of
this folder on one `trn2.48xlarge`, at TP 4 and LNC 1: the CPU unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1` and `NEURON_LOGICAL_NC_CONFIG=1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3)
at revision `66285546d2b821cf421d4f5eb2576359d3770cd3`, the revision that the
tests pin. The unit tests and the integration test read a local snapshot of
that revision through `QWEN2_5_VL_CHECKPOINT_DIR`. The server read the Hub id
with `--revision`; its weights come from the default branch of the Hub
repository (see Usage), which is the pinned revision.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance. The
test and the server set LNC 1, and the workers log `trn2, LNC 1`, 12.00 GiB of
HBM per logical NeuronCore and 1.60 GiB of model weights per rank. TP 4 uses 4
of the 128 logical NeuronCores of the instance. vLLM logs a KV cache of
192,928 tokens in both test cases and in the server. The integration test and
the server ran with
`NEURON_LOGICAL_NC_CONFIG=1 VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600`,
and pytest with `--timeout=14400`. The first case computed the HuggingFace
references on the host CPU, and the second case read them back from the
golden cache.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU of the instance | 28 passed, 0 failed, 0 skipped (122.05 s) |
| `test_model_accuracy[1-2048]` | TP 4, LNC 1, BF16, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (187.466 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound at all 16 generated tokens, no argmax divergence. `agg_bc` PASS would also pass it; the aggregate σ-ratio 1.0115 is above 1.0 and does not. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (247.553 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound at all 64 generated tokens (16 in each of 4 rows), no argmax divergence. `agg_bc` PASS would also pass it; the aggregate σ-ratio 1.0065 is above 1.0 and does not. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, with the environment variables above, after `pip install --no-deps -e contrib/models/qwen2_5_vl` (the entry point `qwen2_5_vl_neuron.plugin:register` registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,447-token prompt (a synthetic ledger of 46 trade records and a request to summarize it), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens, `finish_reason` `length`, 4.1 s |

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`' To summarize the ledger of trade records from the network o'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0127 at token 3 (`' color'`) | 0.0127 at token 3 (`' color'`) | 0.0127 at token 3 (`' color'`) | 0.0134 at token 14 (`' sky'`) | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0080 at token 2 (`' press'`) | 0.0090 at token 9 (`' the'`) | 0.0116 at token 10 (`' '`) | 0.0116 at token 10 (`' '`) | none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0094 at token 0 (`' blue'`) | 0.0099 at token 15 (`' is'`) | 0.0121 at token 6 (`' ocean'`) | 0.0130 at token 14 (`' sky'`) | none in all 4 rows |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0079 at token 12 (`'5'`) | 0.0092 at token 15 (`'.'`) | 0.0115 at token 10 (`' '`) | 0.0117 at token 6 (`' Johannes'`) | none in all 4 rows |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first), with the FP32 greedy token at that position in parentheses. Every
generated token of every prompt is within every bound: 16 per prompt in
`[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in `[4-2048]`. In
`[4-2048]` the per-row maxima are the same in all 4 rows. Before it compares,
the validator removes a constant shift from the logits; the largest shift was
0.123790 (prompt 1) and 0.127386 (prompt 2) in `[1-2048]`, and 0.140875 and
0.127386 in `[4-2048]`. The FP32 reference continues the prompts with
`' blue. The color of the ocean is blue. The color of the sky is'` and
`' The printing press was invented by Johannes Gutenberg in the 15th century.'`.

No generated token of any batch row is an argmax divergence: the Neuron
greedy token is the argmax of the CPU BF16 reference at every position, and
the largest divergence the log prints is 0.0000 in every prompt. The validator
follows the FP32 greedy sequence and prompts again after the first token where
the Neuron greedy token differs from it; the log shows one generate call per
prompt in both cases.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). `agg_bc` is PASS in both cases (the cross-prompt
Bhattacharyya coefficient is at least 0.99 at every generated token; lowest
0.9962 at token 5 in `[1-2048]` and 0.9960 at token 15 in `[4-2048]`), and
that rule alone would also pass them. The aggregate σ-ratio is 1.0115 in
`[1-2048]` and 1.0065 in `[4-2048]`, above 1.0, so the σ-ratio rule does not
pass either case. The test asserts only `result.passed`; the per-prompt FP32
checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which the log prints for
information, are 2/2 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0310 | 0.0325 | 1.05x | 0.0489 | 0.0496 | 1.01x |
| `[1-2048]` | 2/2 | 0.0682 | 0.0718 | 1.05x | 0.0571 | 0.0570 | 1.00x |
| `[4-2048]` | 1/2 | 0.0310 | 0.0329 | 1.06x | 0.0489 | 0.0488 | 1.00x |
| `[4-2048]` | 2/2 | 0.0682 | 0.0717 | 1.05x | 0.0571 | 0.0569 | 1.00x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.06x.

Token by token, the largest L-inf ratio is 1.36x (prompt 1, token 12) in
`[1-2048]` and 1.36x (prompt 2, token 14) in `[4-2048]`; the largest L2 ratio
is 1.23x (prompt 2, token 15) and 1.33x (prompt 2, token 15). The other
checks that the log prints for information, and that the test does not
assert: `pp_tok_linf_1.5x`, `pp_tok_l2_1.5x`, `pp_tok_linf_2.0x` and
`pp_tok_l2_2.0x` are 2/2 in both cases; `agg_linf_1.5x`, `agg_l2_1.2x` and
`agg_l2_1.5x` are PASS; `agg_linf_1.2x` is FAIL (the largest cross-prompt
L-inf ratio is 1.36x in `[1-2048]` and 1.31x in `[4-2048]`, both at token 12);
`pp_static_0.03` is 0/2 and `pp_static_0.05` is 1/2 in both cases (fixed
bounds on the largest Neuron L-inf of a prompt, which is 0.0325 and 0.0718 in
`[1-2048]`, and 0.0329 and 0.0717 in row 0 of `[4-2048]`).

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The smoke
checks that each request returns its 32 tokens; it does not compare the text
with a reference. At start the server logs that the checkpoint's
`generation_config.json` overrides vLLM's default sampling parameters
(`{'repetition_penalty': 1.05, 'temperature': 1e-06}`); the requests set only
`temperature` and `max_tokens`.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of the United States is Washington, D.C.'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 1: \n        return n \n    else: \n        retur'` |

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `Qwen2_5_VLForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Text decoder and tied LM head, BF16 |
| Parallelism | TP 4 at LNC 1 on one `trn2.48xlarge` (4 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test uses two short prompts (6 and 11 tokens) with 16 generated tokens each, and the long-prompt serve smoke one 1,447-token prompt with 512 generated tokens |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/qwen2_5_vl` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 4 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees (the model also accepts TP 1, 2, 8 and 16) and LNC 2 are untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers only the two short prompts (6 and 11 tokens, plus 16
  generated tokens). The accuracy of longer contexts, up to the 2048-token
  model length, is untested: the long-prompt serve smoke (one 1,447-token
  prompt, 512 generated tokens) checks only that the server returns every
  token, not the logits or the text. Model lengths above 2048 tokens are
  untested. The checkpoint's `max_position_embeddings` is 128000.
- Image and video input are not implemented.
- Only `/v1/completions` is exercised. The chat template of the checkpoint and
  `/v1/chat/completions` are untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, decode context-length buckets, LoRA,
  speculative decoding, non-greedy on-device sampling, and a dataset accuracy
  evaluation.
- The offline `LLM(...)` example in Usage was not run as written. The
  integration test builds its engine with the same TP, LNC, lengths and
  buckets, plus the logit-validation arguments and its own registration.
- Other Qwen2.5-VL checkpoints are untested, including the checkpoints with a
  separate `lm_head.weight`.
