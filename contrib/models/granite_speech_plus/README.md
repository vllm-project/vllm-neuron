# Granite Speech Plus (text decoder, granite-speech-4.1-2b-plus)

This folder serves the text path of Granite Speech Plus with vLLM on AWS
Trainium through the `vllm-neuron` plugin: the text decoder and the `lm_head`
of `ibm-granite/granite-speech-4.1-2b-plus`, in BF16. The decoder is a Granite
decoder with 40 layers, GQA attention (16 Q heads, 4 KV heads, head_dim 128),
no attention or MLP bias, a SiLU gated MLP, the default RoPE with `rope_theta`
10000, tied embeddings, and the four scalar multipliers of Granite
(`embedding_multiplier` 12, `attention_multiplier` 1/128 as the softmax scale,
`residual_multiplier` 0.22, and `logits_scaling` 8, which the model does not
apply; see below). The Conformer audio encoder and the QFormer projector are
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
pip install -e contrib/models/granite_speech_plus
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `GraniteSpeechPlusForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `GraniteSpeechPlusForConditionalGeneration`, which
takes audio and text input. This registration replaces it while the package is
installed. The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal config for the model and
  serves the checkpoint as a text model. The audio encoder and projector
  tensors of the checkpoint are not loaded.
- The logits are `lm_head(hidden)`, not divided by `logits_scaling` (8). This
  is the output of the HF `GraniteSpeechPlusForConditionalGeneration`
  (transformers 5.17), the reference of the tests. vLLM's class computes its
  logits with the Granite language model of vLLM, which divides them by
  `logits_scaling`. Greedy decoding picks the same tokens either way; the
  logprobs and the sampling at a temperature above 0 differ.
- For a Hub id, the model downloads the safetensors files at `--revision`
  (`resolve_checkpoint_dir` in `src/model.py`), so the weights and the config
  are of the same revision. The shared safetensors loader of vLLM Neuron reads
  the files of the Hub's default branch, and the default branch of this
  repository has other weights (see Example Checkpoints).

The configuration of the tests and of the commands below is tensor
parallelism 16 at LNC 1 on one `trn2.48xlarge`: 16 logical NeuronCores (16
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 16 Q heads and 4 KV heads give each rank 1 Q head and 1 KV head; each KV
head is on 4 ranks. The workers of the validation run log 0.24 GiB of model
weights per rank (the text decoder shard, the embedding shard and the
`lm_head` shard), in the 12 GiB of HBM of each rank. The model length is
2048 tokens (the checkpoint's `max_position_embeddings` is 4096), and a
prompt prefills in one step (`--max-num-batched-tokens` equals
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
vllm serve ibm-granite/granite-speech-4.1-2b-plus \
    --host 127.0.0.1 --port 8000 \
    --revision 1454e6e1e33845ca9280ff65f52cf1141ba6e6e2 \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--revision` pins the config, the tokenizer and the weights (see above).
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on, because a
  later chunk would not see the earlier ones. Segmented prefill is
  untested.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "ibm-granite/granite-speech-4.1-2b-plus",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="ibm-granite/granite-speech-4.1-2b-plus",
    revision="1454e6e1e33845ca9280ff65f52cf1141ba6e6e2",
    dtype="bfloat16",
    tensor_parallel_size=16,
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 16, LNC 1)          | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/ibm-granite/granite-speech-4.1-2b-plus/tree/1454e6e1e33845ca9280ff65f52cf1141ba6e6e2>
  — the checkpoint that the tests use, at revision
  `1454e6e1e33845ca9280ff65f52cf1141ba6e6e2`, which the tests pin. The model
  card gives the Apache License 2.0.

The default branch of the repository is at a later commit (`e69efe37`, "Model
weights and configuration updates"), with other weights and YaRN RoPE scaling
in `text_config.rope_parameters` (`rope_type` `yarn`, `factor` 4). The config
of this folder rejects that revision, because the model applies the default
RoPE. Other Granite Speech checkpoints are untested.

The config and the factory reject a RoPE type other than `default`, an
activation other than SiLU, an attention or MLP bias, a checkpoint dtype other
than BF16, a config without `text_config`, a quantization other than BF16, an
FP8 KV cache, an `encoder_neuron_config`, a TP degree that does not divide the
Q heads or the intermediate size (or that the KV heads and the TP degree do not
divide one into the other), and a chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from
`GRANITE_SPEECH_PLUS_CHECKPOINT_PATH` (a local snapshot of the pinned
revision) when it is set, and from the HuggingFace Hub otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 16
and LNC 1 and validates its logits against the HF reference of
`GraniteSpeechPlusForConditionalGeneration` on text input, with two short
prompts (6 and 11 tokens; the tokenizer adds no BOS token) and 16 generated
tokens each at a 2048-token model length, batch 1 and batch 4. It asserts
`result.passed` of `multi_prompt_logit_validation`. The tokenizer reports
100,352 ids and the model scores 100,353, so the test requests the logprobs
of all 100,353 ids for each step. It needs 16 NeuronCores of one
`trn2.48xlarge`. The test registers the architecture in its own process and
fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/granite_speech_plus/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not a
  pooling or multimodal model).
- `test_config.py`: the text config of the pinned checkpoint from each config
  form, the rejected configurations (YaRN RoPE, bias, activation, dtype,
  quantization, `encoder_neuron_config`), the prefill check of the factory,
  and the TP head layout.
- `test_fp32_projections.py`: the FP32-output output projection and MLP of
  `src/fp32_projections.py` on their torch paths and, in the NKI simulator, on
  their kernel paths at 1, 4 and 128 tokens; and the vocabulary padding of the
  `lm_head`.
- `test_loading.py`: the weight mappings against the checkpoint index and the
  tensor shapes of the pinned revision, the TP 16 shards of the weight loaders
  (with each KV head on 4 ranks), the padding slot of the KV write, the
  checkpoint directory of a local path, and the pinned revision and the prompt
  lengths that this README states.
- `test_tiny_e2e.py`: a tiny random checkpoint with the tensor names, the
  files, the tied head, the Granite multipliers and head_dim 128 of the real
  checkpoint, served by vLLM on 2 CPU ranks (TP 2, with the one KV head on both
  ranks). It checks that HF loads every tensor of the tiny checkpoint, that the
  golden loader of the integration test runs the HF model on text input, and
  that the vLLM logits of a 37-token prompt and 4 decode steps match the HF
  model (FP32 and BF16, three-way), once through the NKI kernels in the
  simulator and once through the torch fallbacks.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/granite_speech_plus/test/unit -v --timeout=1800
```

On vLLM Neuron 0.32.0.1.3.0 (CPU mode, on the host CPU of the
`trn2.48xlarge` of the validation report): 24 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_e2e.py` checks the
assembled decoder on the CPU paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code and the tests
of this folder, as they are at this revision, on one `trn2.48xlarge` at TP 16
and LNC 1: the CPU unit tests, the integration test, then the serve command
under Usage with the requests described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint:
[ibm-granite/granite-speech-4.1-2b-plus](https://huggingface.co/ibm-granite/granite-speech-4.1-2b-plus/tree/1454e6e1e33845ca9280ff65f52cf1141ba6e6e2)
at revision `1454e6e1e33845ca9280ff65f52cf1141ba6e6e2`, the revision that
the tests pin. The integration test read a local snapshot of that revision
through `GRANITE_SPEECH_PLUS_CHECKPOINT_PATH`. The server read the Hub id
with `--revision`; before they loaded the weights, the workers fetched the 9
safetensors and JSON files of that revision (`resolve_checkpoint_dir`, see
Usage).

`neuron-ls` reports a logical NeuronCore config of 2 for the instance. The
integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1` in the
environment, and both set `"logical_nc_config": 1`. Every worker logs
`trn2, LNC 1`, 12.00 GiB of HBM per logical NeuronCore and 0.24 GiB of model
weights per rank. TP 16 uses 16 of the 128 logical NeuronCores of the
instance. vLLM logs a KV cache of 173,632 tokens in both test cases and in
the server. The integration test and the server ran on the plugin's native
route (the log reads "Using default optimization level O2 on the Neuron
native route", and the per-graph compiler-args policy of `compiler_args_for`
is on), with the three compile timeouts under Usage, and pytest ran the
integration test with `--timeout=14400`. The first case computed the
HuggingFace references on the host CPU (6.48 s), and the second case read
them back from the golden cache.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU of the instance, `--timeout=1800` | 24 passed, 0 failed, 0 skipped (15.56 s): 5 in `test_config.py`, 7 in `test_fp32_projections.py`, 6 in `test_loading.py`, 2 in `test_registration.py`, 4 in `test_tiny_e2e.py` |
| `test_model_accuracy[1-2048]` | TP 16, LNC 1, BF16, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket, one decode bucket of 1), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (220.838 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, one argmax divergence, within 1 ULP (prompt 2, generated token 15, gap 0.0000). The aggregate σ-ratio is 1.0511, above 1.0, so the σ-ratio rule does not pass this case; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (358.452 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence in any of the 4 rows. The aggregate σ-ratio is 1.0372, above 1.0; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, with `NEURON_LOGICAL_NC_CONFIG=1` and the three compile timeouts, after `pip install --no-deps -e contrib/models/granite_speech_plus` (the entry point `granite_speech_plus_neuron.plugin:register` registers the model) | passed (3/3 prompts), with 3, 32 and 19 completion tokens. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,452-token prompt (a synthetic ledger of 52 trade records and a request for a report on it), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,452 prompt tokens, 512 completion tokens, `finish_reason` `length`, 8.5 s |

The long-prompt smoke checks the prompt length, the completion length and
the finish reason only; the logit test, with its 6- and 11-token prompts, is
the accuracy check. The completion starts with
`' Record 1: On day 126, the depot in Quito weighed 955 units '`
(first 60 characters) and restates the first record of the ledger word for
word. The smoke records the first 400 and the last 200 characters of the
completion. After that record, the first 400 characters hold the
`<|fim_prefix|>`, `<|fim_suffix|>` and `<|fim_middle|>` tokens and one
repeated sentence that is not in the prompt
(`'The project is a 1.5% of the total cost of the project.'`), and the last
200 characters repeat that sentence. The request sets `ignore_eos`, so the
server generates all 512 tokens. The FP32 HuggingFace reference of the logit
test also continues past `<|end_of_text|>` with these tokens (prompt 1,
below).

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` (6 tokens) | PASSED | 0.0132 at token 1 (`'.'`) | 0.0132 at token 1 | 0.0132 at token 1 | 0.0132 at token 1 | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` (11 tokens) | PASSED | 0.0113 at token 13 (`' Gutenberg'`) | 0.0164 at token 13 | 0.0164 at token 13 | 0.0192 at token 13 | at token 15 (`'<\|end_of_text\|>'`), gap 0.0000 |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0179 at row 2, token 7 (`'<\|fim_middle\|>'`) | 0.0179 at row 2, token 7 | 0.0179 at row 2, token 7 | 0.0179 at row 2, token 7 | none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0121 at row 1, token 9 (`'th'`) | 0.0170 at row 1, token 13 (`' Gutenberg'`) | 0.0170 at row 1, token 13 | 0.0186 at row 1, token 13 | none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first), and the text in brackets is the FP32 greedy token at that step.
Every generated token of every prompt is within every bound: 16 per prompt
in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in `[4-2048]`.
The tokenizer adds no BOS token. Before it compares, the validator removes a
constant shift from the logits; the largest shift was 0.201905 and 0.225522
(prompts 1 and 2) in `[1-2048]`, and 0.262461 and 0.339553 in `[4-2048]`.
The FP32 reference continues the prompts with
`' blue.<|end_of_text|><|fim_prefix|><|fim_suffix|>e.<|fim_middle|>The color of the sky is blue.'`
and
`' The printing press was invented in the 15th century by Johannes Gutenberg.<|end_of_text|>'`.
So 13 of the 16 validated tokens of prompt 1 (tokens 3 to 15) come after
the `<|end_of_text|>` at token 2.

The 4 rows of `[4-2048]` hold the same prompt, but their maxima differ. Per
row (K5, K50, K1000, All), prompt 1 has 0.0153 at every K in rows 0, 1 and
3, and 0.0179 in row 2; prompt 2 has 0.0110, 0.0110, 0.0110, 0.0141 (row 0),
0.0121, 0.0170, 0.0170, 0.0186 (row 1), 0.0102, 0.0114, 0.0114, 0.0140
(row 2) and 0.0102, 0.0110, 0.0111, 0.0148 (row 3). The two cases compile
different decode graphs (one per `num_seqs_buckets` value). Generated token
0, the output of the prefill, has the same errors against FP32 in both cases
(row 0). So does token 3 of prompt 1, which is also the output of a prefill
(the second generate call of that prompt, below). Every other token has
different errors in the two cases.

The validator follows the FP32 greedy sequence: it generates again, along
that sequence, after the first token where the Neuron output differs from
it or ends. The log shows two generate calls for prompt 1 in each case and
one for prompt 2. By the token rates that the log prints for each call, the
first call of prompt 1 returns 3 of the 16 requested tokens in each row (the
FP32 reference has `<|end_of_text|>` at token 2), and the second call
prompts again with 9 tokens, the prompt and those 3 tokens. Prompt 2 needs
no second call, so the Neuron greedy tokens equal the FP32 greedy tokens at
generated tokens 0 to 14 of prompt 2, in both cases and in every row of
`[4-2048]`.

Argmax divergence in `[1-2048]`, prompt 2, generated token 15 (where the
FP32 reference ends the sentence with `<|end_of_text|>`): the greedy token
of Neuron is not the argmax of the CPU BF16 reference there. The logits of
Neuron for the two tokens differ by 0.0000 (the log prints 4 decimals),
within the bound of 1 BF16 ULP, so the token passes ("Acceptable
divergence"). It is the last validated token of the prompt. The log does
not print the two token ids or their FP32 and CPU BF16 logits, so this
report cannot say which reference Neuron agrees with at that token. In
`[4-2048]` the same prompt has no divergence in any of the 4 rows.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio is 1.0511 in `[1-2048]` and
1.0372 in `[4-2048]`, above 1.0, so the σ-ratio rule does not pass them.
`agg_bc` is FAIL in both: the cross-prompt Bhattacharyya coefficient is below
0.99 at 3 of the 16 generated tokens in `[1-2048]` (0.9800 at token 1,
0.9638 at token 4, 0.9595 at token 8) and at 2 in `[4-2048]` (0.9896 at
token 6, 0.9636 at token 8). The test asserts only `result.passed`; the
per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which the
log prints for information, are 2/2 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0128 | 0.0140 | 1.09x | 0.0228 | 0.0225 | 0.99x |
| `[1-2048]` | 2/2 | 0.0135 | 0.0150 | 1.11x | 0.0158 | 0.0198 | 1.25x |
| `[4-2048]` | 1/2 | 0.0128 | 0.0156 | 1.22x | 0.0228 | 0.0286 | 1.25x |
| `[4-2048]` | 2/2 | 0.0135 | 0.0138 | 1.02x | 0.0158 | 0.0157 | 0.99x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.25x.

Token by token, in row 0, the largest L-inf ratio is 1.72x (prompt 1, token
1) and the largest L2 ratio is 1.68x (prompt 2, token 8) in `[1-2048]`; in
`[4-2048]` they are 1.48x (prompt 1, tokens 6 and 8) and 1.78x (prompt 1,
token 8). The log also prints, for information: `pp_tok_linf_1.5x` 1/2 in
both cases (in `[4-2048]` the token over 1.5x is in rows 1 to 3, which the
log does not print), and `pp_tok_l2_1.5x` 0/2 in `[1-2048]` and 1/2 in
`[4-2048]`; `pp_tok_linf_2.0x`, `pp_tok_l2_2.0x`, `pp_static_0.03` and
`pp_static_0.05` 2/2 in both; the cross-prompt `agg_linf_1.5x` PASS in both,
`agg_l2_1.5x` PASS in `[1-2048]` and FAIL in `[4-2048]` (cross-prompt L2
ratio 1.78x at token 8), and `agg_linf_1.2x` and `agg_l2_1.2x` FAIL in
both. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The smoke
checks that each request returns non-empty text; it does not compare the
text with a reference.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.'` (the whole output, 3 completion tokens) |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' #function to find fibonacci series\ndef fibonacci_series(n):'` (19 completion tokens) |

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `GraniteSpeechPlusForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Text decoder and tied `lm_head`, BF16 |
| Parallelism | TP 16 at LNC 1 on one `trn2.48xlarge` (1 Q head and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test prompts have 6 and 11 tokens, and the long-prompt serve smoke has a 1,452-token prompt |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/granite_speech_plus` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--revision`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 16 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees (the model also accepts TP 1, 2, 4 and 8) and LNC 2 are untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers only the two short prompts (6 and 11 tokens, plus
  16 generated tokens each, so sequences of at most 27 tokens). Of the 16
  validated tokens of prompt 1, 13 follow the `<|end_of_text|>` of the FP32
  reference. Accuracy at longer contexts is untested: the long-prompt serve
  smoke (one 1,452-token prompt, 512 generated tokens) checks only that the
  server returns every token, not the logits or the text. Model lengths
  other than 2048, every context above 2048 tokens (the checkpoint's
  `max_position_embeddings` is 4096), and batch sizes other than 1 and 4 are
  untested.
- At the one argmax divergence of the logit test (`[1-2048]`, prompt 2,
  generated token 15), the log gives only the gap of the Neuron logits
  (0.0000). The two token ids and their FP32 and CPU BF16 logits were not
  recorded.
- Audio input (the audio encoder and the projector) is not implemented.
- Only `/v1/completions` is exercised. The chat template of the checkpoint
  and `/v1/chat/completions` are untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill, prompt embeddings, decode context-length
  buckets, LoRA, speculative decoding, non-greedy on-device sampling, a
  dataset accuracy evaluation, and latency and throughput.
- The offline `LLM(...)` example in Usage was not run as written. The
  integration test builds `LLM(...)` with the same TP, LNC, model length and
  prefill bucket, but from a local snapshot of the pinned revision, with its
  own registration, one decode bucket per case (1 or 4) and the logit
  arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`,
  `async_scheduling=False`, greedy on-device sampling).
- The default branch of the checkpoint repository and other Granite Speech
  checkpoints are untested.
