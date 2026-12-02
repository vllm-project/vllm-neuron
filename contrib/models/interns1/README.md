# Intern-S1 (text decoder, Intern-S1-mini)

This folder serves the text path of Intern-S1 with vLLM on AWS Trainium
through the `vllm-neuron` plugin: the text decoder and the `lm_head` of
`internlm/Intern-S1-mini`, in BF16. The decoder is a dense Qwen3 decoder with
36 layers, GQA attention (32 Q heads, 8 KV heads, head_dim 128) with a per-head
RMSNorm on Q and K before RoPE, no bias, a SiLU gated MLP and 1D RoPE (theta
1e6). The InternViT vision tower and the multimodal projector are not
implemented: the model takes text in and gives text out. `src/README.md`
describes the architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/interns1
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `InternS1ForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `InternS1ForConditionalGeneration` (its Intern-S1
model, which takes image and video input). This registration replaces it while
the package is installed. The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal config for the model and
  serves the checkpoint as a text model. The weight loading reads the text
  decoder and the `lm_head` and skips the vision tower and the projector.
- The install registers `InternS1ForConditionalGeneration` only.
  `InternVLForConditionalGeneration`, the other architecture string that vLLM
  maps to its Intern-S1 class, keeps vLLM's class.

The config and the tokenizer of the checkpoint are remote code
(`configuration_interns1.py`, `tokenization_interns1.py`), so the commands
below pass `--trust-remote-code`. The modeling code of the checkpoint is not
used.

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 1 on one `trn2.48xlarge`: 8 logical NeuronCores (8
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 32 Q heads and 8 KV heads give each rank 4 Q heads and 1 KV head. In
the validation run below, each rank logged 1.91 GiB of HBM in use for the
BF16 text decoder and `lm_head` weights, of the 12.00 GiB of a logical core.
The model length is 2048 tokens, and a prompt prefills in one step
(`--max-num-batched-tokens` equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs. The integration test raises the
start, compile and execution timeouts of vLLM and of the Neuron compiler to
these values unless they are set, and the serve run of the validation report
used the same values:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve internlm/Intern-S1-mini \
    --host 127.0.0.1 --port 8000 \
    --revision 0f25c8f60f4190a18dd6620c94bdccedbebc208d \
    --trust-remote-code \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--trust-remote-code` loads the config and the tokenizer classes of the
  checkpoint.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on
  (`kv_segment_size_buckets`), because a later chunk would not see the
  earlier ones. Segmented prefill is untested on a device.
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
        "model": "internlm/Intern-S1-mini",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="internlm/Intern-S1-mini",
    revision="0f25c8f60f4190a18dd6620c94bdccedbebc208d",
    trust_remote_code=True,
    tensor_parallel_size=8,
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
| Trn2                   | Working (TP 8, LNC 1)                 | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/internlm/Intern-S1-mini/tree/0f25c8f60f4190a18dd6620c94bdccedbebc208d>
  — the checkpoint that the tests use, at revision
  `0f25c8f60f4190a18dd6620c94bdccedbebc208d`, which the tests pin. The model
  card's license is Apache 2.0.

Other Intern-S1 checkpoints are untested. The config and the factory reject a
text model type other than `qwen3`, tied embeddings (the model loads the
separate `lm_head.weight`), a sliding window, an attention bias, an activation
other than SiLU, a RoPE type other than `default`, a quantization other than
BF16, an `encoder_neuron_config`, a TP degree that does not divide the heads,
the intermediate size or the vocabulary, and a chunked prefill without
segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `INTERNS1_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 1 and validates its logits against the HF reference of the text
decoder (the HF `Qwen3ForCausalLM` with the checkpoint's text decoder and
`lm_head` tensors), with two short prompts and 16 generated tokens each at a
2048-token model length, batch 1 and batch 4. It asserts `result.passed` of
`multi_prompt_logit_validation`. It needs 8 NeuronCores of one
`trn2.48xlarge`. The test registers the architecture in its own process and
fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/interns1/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not a
  pooling or multimodal model).
- `test_config.py`: the config of the pinned checkpoint from each config form
  (including the top-level config that the checkpoint's remote code builds),
  the rejected configurations, the TP head layout, and the pinned revision in
  the tests and this README.
- `test_weight_mapping.py`: the weight mappings against the checkpoint index
  of the pinned revision.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the head geometry of
  Intern-S1-mini on 8 CPU ranks (TP 8). It checks that the shards of the
  production `load_weights` put back together give the checkpoint, and that the
  logits match the HF reference (FP32 and BF16, three-way) for a padded
  prefill, a two-chunk segmented prefill and batch-2 decode steps.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/interns1/test/unit -v --timeout=1800
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code in this folder at
this revision on one `trn2.48xlarge`, at TP 8 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint: [internlm/Intern-S1-mini](https://huggingface.co/internlm/Intern-S1-mini)
at revision `0f25c8f60f4190a18dd6620c94bdccedbebc208d`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`INTERNS1_CHECKPOINT_DIR`. The server took the config and the tokenizer at
that revision from `--revision`, and the weights of the Hub id from the Hub's
default branch (see Usage), which is at the same revision.

`neuron-ls` on the instance reported `logical-neuroncore-config: 2`. The
integration test and the server ran with `VLLM_NEURON_BACKEND=neuron_native`,
`NEURON_LOGICAL_NC_CONFIG=1`, `VLLM_ENGINE_READY_TIMEOUT_S=5400`,
`NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400` and
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600` in the environment, in addition to
`"logical_nc_config": 1`. The integration test ran with the command under
Testing, with `--timeout=14400`. The workers of each integration case and of
the server logged `Neuron HBM: 1.91 GiB used, 10.09 GiB free (trn2, LNC 1)`,
which the plugin's KV cache budget counts as 1.91 GiB of model weights in the
12.00 GiB of HBM of the logical core. The engine sized the KV cache at 192,928
tokens in each case and in the server. TP 8 uses 8 of the 128 logical
NeuronCores of the instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU (the default `neuron_native` route), no Neuron device | 17 passed, 0 failed, 0 skipped (56.94 s): 11 in `test_config.py`, 3 in `test_registration.py`, 2 in `test_tiny_model_cpu.py`, 1 in `test_weight_mapping.py` |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, one-step prefill (`max_num_batched_tokens` 2,048), 2 prompts (6 and 11 tokens) × 16 greedy tokens, on-device greedy sampling | PASSED (166.645 s) on the per-prompt two-way check: 2/2 prompts within `TOL_MAP` and the 1-ULP divergence bound (below). Aggregate σ-ratio 0.8553 ≤ 1.0. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (printed, not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, 64 validated tokens per prompt = 4 × 16) | PASSED (225.809 s) on the per-prompt two-way check, 2/2 prompts, with the same maxima in all 4 rows. Aggregate σ-ratio 0.8552 ≤ 1.0. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (printed, not asserted) |
| `vllm serve` smoke | The serve command under Usage (port 8000), after `pip install --no-deps -e contrib/models/interns1` (the plugin entry point registers the model; the package has no dependencies) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,447-token prompt (a synthetic ledger of 46 depot records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length`, 4.7 s |

The integration test took 393.35 s for both cases, including the HuggingFace
reference (computed once, in 26.78 s, then read from the disk cache) and the
graph compilation of each case (engine start 68.36 s and 57.85 s, of which
compilation 66.98 s and 56.56 s). The server's engine start took 60.58 s
(compilation 59.22 s), for the graphs of one 2,048-token prefill bucket and
of decode at batch 4.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its output are
`' \n\nQuito: On day 126, the depot weighed 955 units of tea, an'`. The run kept
the first 400 and the last 200 characters of the output. They restate
records of the prompt depot by depot: the first 400 characters give five
records with the city, day, verb, quantity and item that the prompt gives
them, and the last 200 characters give one more such record and two records
with a day that the prompt does not give them. The output is not checked
against a reference.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0132 at token 0 | 0.0132 at token 0 | 0.0132 at token 0 | 0.0132 at token 0 | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0081 at token 9 | 0.0081 at token 9 | 0.0081 at token 9 | 0.0081 at token 9 | 0.2500 at token 10 (within 1 ULP) |
| `[4-2048]` | 1/2 | PASSED | 0.0132 at token 0 | 0.0132 at token 0 | 0.0132 at token 0 | 0.0132 at token 0 | none |
| `[4-2048]` | 2/2 | PASSED | 0.0081 at token 9 | 0.0081 at token 9 | 0.0081 at token 9 | 0.0081 at token 9 | 0.2500 at token 10 in each of the 4 rows (within 1 ULP) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). The argmax divergence is the gap between the Neuron logits of Neuron's
greedy token and of the CPU BF16 reference's top token, against 1 BF16 ULP at
their magnitude. In `[4-2048]` the maxima are the same in all 4 batch rows.
Before it compares, the validator removes a constant shift from the logits; the
largest shift was 0.037330 (prompt 1) and 0.034939 (prompt 2) in both cases.
The 16 greedy tokens of the FP32 reference are, for prompt 1,
`" a result of the scattering of sunlight by the Earth's atmosphere. The blue color"`,
and for prompt 2,
`' The printing press was invented by Johannes Gutenberg in the 15th century.'`.

The validator follows the FP32 reference's greedy tokens: when Neuron's greedy
token departs from them, it prompts the engine again with the FP32 tokens up to
that point. The log has one generate call for prompt 1 and two for prompt 2,
in both cases.

- Prompt 1: Neuron's greedy token is the CPU BF16 reference's top token at all
  16 tokens, and with one generate call Neuron's greedy tokens 0 to 14 are the
  FP32 reference's.
- Prompt 2, token 10 (FP32 token id 220, where the FP32 text continues
  `' 15th century.'`): Neuron's greedy token is not the CPU BF16 reference's
  top token, and the two are 0.2500 apart in the Neuron logits, within 1 ULP.
  Neuron's greedy sequence also leaves the FP32 tokens here: vLLM's progress
  line gives 22 input tokens for the second generate call, the 11 prompt
  tokens and FP32 tokens 0 to 10. There is no third call, so Neuron's greedy
  tokens 11 to 14 are the FP32 reference's again.

Both cases passed `result.passed` on the per-prompt two-way check (2/2
prompts). The aggregate σ-ratio (0.8553 and 0.8552) is also ≤ 1.0, and
`agg_bc` is FAIL in both. The test asserts only `result.passed`. The
per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which the log
prints for information, are 2/2 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0084 | 0.0088 | 1.05x | 0.0060 | 0.0068 | 1.13x |
| `[1-2048]` | 2/2 | 0.0089 | 0.0075 | 0.84x | 0.0139 | 0.0105 | 0.76x |
| `[4-2048]` | 1/2 | 0.0084 | 0.0088 | 1.05x | 0.0060 | 0.0068 | 1.13x |
| `[4-2048]` | 2/2 | 0.0089 | 0.0075 | 0.84x | 0.0139 | 0.0105 | 0.76x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.13x.

Token by token, the largest Neuron / CPU BF16 ratio is 1.84x for L-inf
(prompt 1, token 13) and 1.82x for L2 (prompt 1, token 1); for prompt 2 it is
1.24x for L-inf and 1.62x for L2, both at token 3. The per-prompt and
aggregate checks that the log prints for information, and that the test does
not assert, are `pp_tok_linf_1.5x` 1/2 (prompt 1, tokens 1 and 13),
`pp_tok_l2_1.5x` 0/2 (prompt 1, tokens 1 and 13; prompt 2, token 3),
`pp_tok_linf_2.0x`, `pp_tok_l2_2.0x`, `pp_max_linf_2.0x`, `pp_max_l2_2.0x`,
`pp_static_0.03` and `pp_static_0.05` 2/2, and `agg_linf_1.2x`,
`agg_linf_1.5x`, `agg_l2_1.2x`, `agg_l2_1.5x` and `agg_bc` FAIL, in both
cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of France is Paris. The capital of Franc'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 0: \n        return "Input should be positive i'` |

The first output repeats the sentence `The capital of France is Paris.` until
the 32 tokens end. The server ran with vLLM's default asynchronous scheduling
(the log names `NeuronAsyncScheduler`); the integration test sets
`async_scheduling=False`.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `InternS1ForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Text decoder and `lm_head`, BF16 |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (8 of the 128 logical NeuronCores; 4 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the logit test uses two short prompts (6 and 11 tokens) with 16 generated tokens, and the long-prompt serve smoke one 1,447-token prompt with 512 generated tokens |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/interns1` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--trust-remote-code`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

Not tested or not supported:

- Tensor parallel degrees other than 8 on Neuron (the CPU unit tests run TP 8
  on a tiny random-weight model, and check the head layout of TP 1, 4 and 16
  without running it), LNC 2, Trn3, and vLLM Neuron and Neuron SDK versions
  other than 0.32.0.1.3.0 and 2.34.
- The case of an environment that presets `NEURON_LOGICAL_NC_CONFIG` to 2: the
  run set it to 1 as well as `"logical_nc_config": 1`.
- Logit accuracy for prompts longer than the two short prompts of the
  integration test (6 and 11 tokens): the 1,447-token prompt of the
  long-prompt smoke checks only that the request completes. Model lengths
  above 2,048 tokens (the checkpoint's `max_position_embeddings` is 65536),
  and batch sizes other than 1 and 4 in the logit test.
- Image and video input are not implemented. vLLM Neuron 0.32.0.1.3.0 sizes
  the on-device encoder cache and the encoder budget from the models in its
  own model list (`vllm_neuron/model/registry.py`), which a contrib folder
  does not change, so this folder serves the text path only.
- Only `/v1/completions` is exercised. The chat template of the checkpoint and
  `/v1/chat/completions` are untested.
- Checkpoints other than `internlm/Intern-S1-mini` at the pinned revision.
- Prefix caching, segmented (chunked) prefill on a device (it runs only in the
  CPU unit tests), decode context-length buckets, and logit accuracy with
  asynchronous scheduling (the serve smoke ran with it).
- Non-greedy on-device sampling and speculative decoding.
- Not implemented: quantized weights, the FP8 KV cache and LoRA.
- The log does not record the FP32, CPU BF16 and Neuron logits of the two
  competing tokens at prompt 2, token 10, or name Neuron's token and the CPU
  BF16 reference's top token there, so this report does not give them or the
  ULP at that point.
- The serve outputs and the 512-token completion of the long-prompt smoke are
  not checked against a reference.
- The offline `LLM(...)` example in Usage was not run as written. The
  integration test builds `LLM(...)` with the same TP, LNC, lengths and
  prefill bucket, but from a local copy of the pinned revision, with its own
  registration, the logit-validation arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`, `async_scheduling=False`, on-device greedy
  sampling) and one decode batch bucket per case.
- The HF reference of the logit test is the transformers `Qwen3ForCausalLM`
  with the checkpoint's text decoder and `lm_head` tensors. The installed
  transformers has no `interns1` model type, and the test does not run the
  modeling code of the checkpoint.
- The integration test packs logits with its own `_full_vocab_generate_fn`
  instead of the plugin's `create_offline_vllm_generate_fn`, because the model
  scores 153,216 ids and the tokenizer has 152,971 tokens; see the function's
  docstring. The comparison and the tolerance map are the plugin's.
- Dataset evaluations and performance figures: none are stated.
