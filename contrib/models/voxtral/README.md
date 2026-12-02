# Voxtral (text decoder, Voxtral-Mini-3B-2507)

This folder serves the text path of Voxtral with vLLM on AWS Trainium through
the `vllm-neuron` plugin: the text decoder and the `lm_head` of
`mistralai/Voxtral-Mini-3B-2507`, in BF16. The decoder is a dense Llama
decoder with 30 layers, GQA attention (32 Q heads, 8 KV heads, head_dim 128,
so the Q width 4096 is larger than the hidden size 3072), no attention or MLP
bias, a SiLU gated MLP and 1D RoPE with `rope_theta` 1e8. The audio encoder
and the multimodal projector are not implemented: the model takes text in and
gives text out. `src/README.md` describes the architecture and the kernel
paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/voxtral
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `VoxtralForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `VoxtralForConditionalGeneration`, which takes
audio and text input. This registration replaces it while the package is
installed. The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal config for the model and
  serves the checkpoint as a text model. The audio encoder and projector
  tensors of the checkpoint are not loaded.
- The model reads the HF `config.json` and the two HF safetensors shards
  that `model.safetensors.index.json` names. It does not read the
  Mistral-format `params.json` or `consolidated.safetensors` of the
  checkpoint.

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 1 on one `trn2.48xlarge`: 8 logical NeuronCores (8
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 32 Q heads and 8 KV heads give each rank 4 Q heads and 1 KV head, and
the workers of the validation run log 0.93 GiB of model weights in the
12 GiB of HBM of each rank. The model length is 2048 tokens, and a prompt
prefills in one step (`--max-num-batched-tokens` equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve mistralai/Voxtral-Mini-3B-2507 \
    --host 127.0.0.1 --port 8000 \
    --revision 3060fe34b35ba5d44202ce9ff3c097642914f8f3 \
    --config-format hf --tokenizer-mode mistral \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--config-format hf` reads the HF `config.json`, which the model needs.
  The checkpoint also has a Mistral-format `params.json` and
  `consolidated.safetensors`, and with the default `--config-format auto`
  vLLM reads `params.json` for such a checkpoint.
- `--tokenizer-mode mistral` reads `tekken.json`, the only tokenizer file of
  the checkpoint, with `mistral_common`.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on, because a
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
        "model": "mistralai/Voxtral-Mini-3B-2507",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="mistralai/Voxtral-Mini-3B-2507",
    revision="3060fe34b35ba5d44202ce9ff3c097642914f8f3",
    config_format="hf",
    tokenizer_mode="mistral",
    dtype="bfloat16",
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

- <https://huggingface.co/mistralai/Voxtral-Mini-3B-2507/tree/3060fe34b35ba5d44202ce9ff3c097642914f8f3>
  — the checkpoint that the tests use, at revision
  `3060fe34b35ba5d44202ce9ff3c097642914f8f3`, which the tests pin. The
  model card gives the Apache License 2.0.

Other Voxtral checkpoints are untested. The config and the factory reject
tied embeddings (the model loads the separate
`language_model.lm_head.weight`), a sliding window, an activation other than
SiLU, an attention or MLP bias, a RoPE type other than `default`, a config
without `text_config`, a quantization other than BF16, an FP8 KV cache, an
`encoder_neuron_config`, a TP degree that does not divide the Q heads, the
intermediate size or the vocabulary (or that the KV heads and the TP degree
do not divide one into the other), and a chunked prefill without segmented
prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `VOXTRAL_CHECKPOINT_PATH` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 1 and validates its logits against the HF reference of
`VoxtralForConditionalGeneration` on text input, with two short prompts (7
and 12 tokens, the BOS token included) and 16 generated tokens each at a
2048-token model length, batch 1 and batch 4. It asserts `result.passed` of
`multi_prompt_logit_validation`. It needs 8 NeuronCores of one
`trn2.48xlarge`. The test registers the architecture in its own process and
fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/voxtral/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not a
  pooling or multimodal model).
- `test_config.py`: the text config of the pinned checkpoint from each config
  form, the rejected configurations, the TP head layout, and the prefill and
  KV cache checks of the factory.
- `test_loading.py`: the weight mappings against the checkpoint index and the
  tensor shapes of the pinned revision, the index filter that skips
  `consolidated.safetensors`, the TP 8 shards of the weight loaders, the
  padding slot of the prefill KV write, and the pinned revision and the prompt
  lengths that this README states.
- `test_tiny_e2e.py`: a tiny random checkpoint with the tensor names, the
  files and the head layout per rank of the 3B checkpoint, served by vLLM on
  2 CPU ranks (TP 2). It checks that HF loads every tensor of the tiny
  checkpoint, and that the vLLM logits of a 37-token prompt and 4 decode
  steps match the HF model (FP32 and BF16, three-way), once through the NKI
  kernels in the simulator and once through the torch fallbacks.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/voxtral/test/unit -v --timeout=1800
```

On vLLM Neuron 0.32.0.1.3.0 (CPU mode, on the host CPU of the
`trn2.48xlarge` of the validation run): 18 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_e2e.py` checks the
assembled decoder on the CPU paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code and the tests
of this folder, as they are at this revision, on one `trn2.48xlarge` at TP 8
and LNC 1: the CPU unit tests, the integration test, then the serve command
under Usage with the requests described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint:
[mistralai/Voxtral-Mini-3B-2507](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507)
at revision `3060fe34b35ba5d44202ce9ff3c097642914f8f3`, the revision that
the tests pin. The integration test read a local snapshot of that revision
through `VOXTRAL_CHECKPOINT_PATH`. The server read the Hub id with
`--revision`; its weights come from the default branch of the Hub repository
(see Usage), which points at the pinned revision.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance. The
integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1` in the
environment, and both set `"logical_nc_config": 1`. Every worker logs
`trn2, LNC 1`, 12.00 GiB of HBM per logical NeuronCore and 0.93 GiB of model
weights per rank. TP 8 uses 8 of the 128 logical NeuronCores of the
instance. vLLM logs a KV cache of 231,520 tokens in both test cases and in
the server. The integration test and the server ran on the plugin's native
route (the log reads "Using default optimization level O2 on the Neuron
native route"), with the three compile timeouts under Usage, and pytest ran
the integration test with `--timeout=14400`. The first case computed the
HuggingFace references on the host CPU (9.65 s), and the second case read
them back from the golden cache.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU of the instance, `--timeout=1800` | 18 passed, 0 failed, 0 skipped (45.80 s): 6 in `test_config.py`, 7 in `test_loading.py`, 2 in `test_registration.py`, 3 in `test_tiny_e2e.py` |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket, one decode bucket of 1), 2 prompts of 7 and 12 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (207.125 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. The aggregate σ-ratio is 1.0267, above 1.0, so the σ-ratio rule does not pass this case; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (243.273 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence in any of the 4 rows. The aggregate σ-ratio is 1.0267, above 1.0; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, with `NEURON_LOGICAL_NC_CONFIG=1` and the three compile timeouts, after `pip install --no-deps -e contrib/models/voxtral` (the entry point `voxtral_neuron.plugin:register` registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,444-token prompt (a synthetic ledger of 46 trade records and a request for a report on it), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,444 prompt tokens, 512 completion tokens, `finish_reason` `length`, 2.8 s |

The long-prompt smoke checks the prompt length, the completion length and
the finish reason only; the logit test, with its 7- and 12-token prompts, is
the accuracy check. The completion starts with
`'+++++\n\n**Depot in Quito:**\n\n- On day 126, the depot weighed '`
(first 60 characters). The first 400 and the last 200 characters of the
completion, which the smoke records, restate seven records of the ledger
with their day, action, quantity and item as the prompt gives them, and the
five in the first 400 characters are under the depot of their record.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` (7 tokens) | PASSED | 0.0076 at token 3 | 0.0106 at token 3 | 0.0106 at token 3 | 0.0106 at token 3 | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` (12 tokens) | PASSED | 0.0081 at token 6 | 0.0081 at token 6 | 0.0081 at token 6 | 0.0087 at token 6 | none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0076 at token 3 | 0.0106 at token 3 | 0.0106 at token 3 | 0.0106 at token 3 | none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0081 at token 6 | 0.0081 at token 6 | 0.0081 at token 6 | 0.0087 at token 6 | none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the per-row maxima are the same in all 4 rows, and
they equal the `[1-2048]` maxima. Before it compares, the validator removes a
constant shift from the logits; the largest shift was 0.077817 and 0.050643
(prompts 1 and 2) in `[1-2048]`, and 0.077817 and 0.050644 in `[4-2048]`.
The FP32 reference continues the prompts with
`" blue because of the way light interacts with the Earth's atmosphere. When sunlight reaches"`
and `' The printing press was invented in 1440 by Johannes Gutenberg.'`.

No token of either case has an argmax divergence: at every generated token
of both prompts, in every batch row, the Neuron argmax equals the CPU BF16
argmax. The validator generated each prompt in one call per case, so the
Neuron greedy tokens did not leave the FP32 greedy sequence before the last
generated token.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio is 1.0267 in both cases,
above 1.0, so the σ-ratio rule does not pass them. `agg_bc` is FAIL in both:
the cross-prompt Bhattacharyya coefficient is below 0.99 at 1 of the 16
generated tokens (0.9816, token 7). The test asserts only `result.passed`;
the per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which
the log prints for information, are 2/2 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0091 | 0.0079 | 0.87x | 0.0286 | 0.0286 | 1.00x |
| `[1-2048]` | 2/2 | 0.0081 | 0.0098 | 1.21x | 0.0136 | 0.0143 | 1.05x |
| `[4-2048]` | 1/2 | 0.0091 | 0.0079 | 0.87x | 0.0286 | 0.0286 | 1.00x |
| `[4-2048]` | 2/2 | 0.0081 | 0.0098 | 1.21x | 0.0136 | 0.0143 | 1.05x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.21x.

Token by token, the largest L-inf ratio is 1.33x and the largest L2 ratio is
1.30x (both prompt 1, token 7) in both cases. The log also prints, for
information: `pp_tok_linf_1.5x`, `pp_tok_l2_1.5x`, `pp_tok_linf_2.0x`,
`pp_tok_l2_2.0x`, `pp_static_0.03` and `pp_static_0.05` 2/2 in both cases;
the cross-prompt `agg_l2_1.2x`, `agg_l2_1.5x` and `agg_linf_1.5x` PASS; and
`agg_linf_1.2x` FAIL (cross-prompt L-inf ratio 1.32x at token 10 and 1.21x
at token 14). The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The smoke
checks that each request returns non-empty text; it does not compare the
text with a reference.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of France is Paris. The capital of Franc'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' """Return the nth Fibonacci number""" if n == 0: return 0 i'` |

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `VoxtralForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Text decoder and `lm_head`, BF16 |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (4 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test prompts have 7 and 12 tokens, and the long-prompt serve smoke has a 1,444-token prompt |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/voxtral` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--config-format hf`, `--tokenizer-mode mistral`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 8 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees (the model also accepts TP 1, 2, 4, 16 and 32) and LNC 2 are
  untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers only the two short prompts (7 and 12 tokens, plus
  16 generated tokens each, so sequences of at most 28 tokens). Accuracy at
  longer contexts is untested: the long-prompt serve smoke (one 1,444-token
  prompt, 512 generated tokens) checks only that the server returns every
  token, not the logits. Model lengths other than 2048 (every context above 2048 is
  untested) and batch sizes other than 1 and 4 are untested. The
  checkpoint's `max_position_embeddings` is 131072.
- Audio input (the audio encoder and the projector) is not implemented.
- Only `/v1/completions` is exercised. The chat template of the tokenizer and
  `/v1/chat/completions` are untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, prompt embeddings, decode context-length
  buckets, LoRA, speculative decoding, non-greedy on-device sampling, a
  dataset accuracy evaluation, and latency and throughput.
- The offline `LLM(...)` example in Usage was not run as written. The
  integration test builds `LLM(...)` with the same TP, LNC, model length and
  prefill bucket, but from a local snapshot of the pinned revision, with its
  own registration, one decode bucket per case (1 or 4) and the logit
  arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`,
  `async_scheduling=False`, greedy on-device sampling).
- Other Voxtral checkpoints are untested.
