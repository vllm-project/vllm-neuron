# GLM-OCR (Text)

This folder serves the text path of GLM-OCR with vLLM on AWS Trainium through
the `vllm-neuron` plugin: the text decoder and the LM head of
`zai-org/GLM-OCR`, in BF16. The decoder is a dense GLM decoder with 16 layers,
GQA attention (16 Q heads, 8 KV heads, head_dim 128), a SiLU gated MLP, four
RMSNorms per layer and M-RoPE, which is equal to 1-D RoPE for text input. The
vision encoder is not implemented: the model takes text in and gives text
out. `src/README.md` describes the architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/glm_ocr
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `GlmOcrForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `GlmOcrForConditionalGeneration`, which takes
image and video input. This registration replaces it while the package is
installed. The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal config for the model
  and serves the checkpoint as a text model. The vision encoder weights of
  the checkpoint are not loaded.
- The positions are 1-D text positions. For text input, the three M-RoPE
  sections get the same position, so the result is the same as M-RoPE.
- The multi-token prediction layer of the checkpoint is not loaded, and
  speculative decoding is not implemented.

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 1 on one `trn2.48xlarge`: 8 logical NeuronCores (8
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 16 Q heads and 8 KV heads give each rank 2 Q heads and 1 KV head, and
the workers of the validation run log 0.16 GiB of model weights (the BF16
text decoder and LM head) of the 12 GiB of HBM of each rank. The model length
is 2048 tokens, and a prompt prefills in one step (`--max-num-batched-tokens`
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
vllm serve zai-org/GLM-OCR \
    --host 127.0.0.1 --port 8000 \
    --revision 2e85a62840ccac27daa451df36c736c4636b8628 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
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
- `--no-async-scheduling` matches the integration test, which needs it for
  the logprobs.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors file of a Hub id from the Hub's default
  branch (it downloads it without a revision). To serve the weights of the
  pinned revision, download that revision and pass its local directory as the
  model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "zai-org/GLM-OCR",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="zai-org/GLM-OCR",
    revision="2e85a62840ccac27daa451df36c736c4636b8628",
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

- <https://huggingface.co/zai-org/GLM-OCR/tree/2e85a62840ccac27daa451df36c736c4636b8628>
  — the checkpoint that the tests use, at revision
  `2e85a62840ccac27daa451df36c736c4636b8628`, which the tests pin. The model
  card gives the MIT license.

Other GLM-OCR checkpoints are untested. The config and the factory reject
attention bias, an activation other than SiLU, tied embeddings, a RoPE type
other than `default`, partial rotation, M-RoPE sections that do not cover the
head, a quantization other than BF16, an `encoder_neuron_config`, a TP degree
that does not divide the heads, the intermediate size or the vocabulary, and
a chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

`test/integration/test_model.py` reads the pinned checkpoint from
`GLM_OCR_CHECKPOINT_DIR` (a local snapshot of the pinned revision) when it is
set, and otherwise downloads the pinned revision from the HuggingFace Hub. It
builds a vLLM engine with `LLM(...)` at TP 8 and LNC 1 and validates its
logits against the HF reference of `GlmOcrForConditionalGeneration` with text
input, with two short prompts and 16 generated tokens each at a 2048-token
model length, batch 1 and batch 4. It asserts `result.passed` of
`multi_prompt_logit_validation`. It needs 8 logical NeuronCores at LNC 1 of
one `trn2.48xlarge`. The test registers the architecture in its own process and
fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/glm_ocr/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device and no download:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not a
  pooling or multimodal model).
- `test_config.py`: the config of the pinned checkpoint from each config form,
  the rejected configurations, the TP degrees, and the pinned revision in the
  tests and the READMEs.
- `test_weight_mapping.py`: the weight mappings against the tensor names of
  the HF model of the pinned config, the RoPE column permutation and the RoPE
  values against HF, and the QKV and `gate_up_proj` loaders.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the head geometry of
  GLM-OCR on 8 CPU ranks (TP 8). It checks that the shards of the production
  `load_weights` put back together give the checkpoint, and that the logits
  match the HF model (FP32 and BF16, three-way) for a padded prefill, a
  two-chunk segmented prefill and batch-2 decode steps.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/glm_ocr/test/unit -v --timeout=1800
```

On vLLM Neuron 0.32.0.1.3.0 the CPU run gives 21 passed, 0 failed, 0 skipped
(the run in the validation report).

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU paths of the kernels.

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

Checkpoint: [zai-org/GLM-OCR](https://huggingface.co/zai-org/GLM-OCR/tree/2e85a62840ccac27daa451df36c736c4636b8628)
at revision `2e85a62840ccac27daa451df36c736c4636b8628`, the revision that the
tests pin. The integration test read a local snapshot of that revision
through `GLM_OCR_CHECKPOINT_DIR`. The server took the config and the tokenizer
at that revision through `--revision`, and the weight loader took
`model.safetensors` from the default branch of the Hub id (see Usage), whose
head is the same revision.

The integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1`,
`VLLM_ENGINE_READY_TIMEOUT_S=5400`, `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`
and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600` in the environment, and with
`"logical_nc_config": 1`. Each worker logged `Neuron HBM: 0.16 GiB used,
11.84 GiB free (trn2, LNC 1)`, and the KV cache budget line gives 12.00 GiB of
HBM per logical NeuronCore and 0.16 GiB of model weights per rank. TP 8 uses
8 of the 128 logical NeuronCores of the instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU of the instance | 21 passed, 0 failed, 0 skipped (10.96 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, one prefill bucket of 2,048 tokens with segmented prefill off (each prompt prefills in one step), 2 prompts × 16 greedy tokens, on-device greedy sampling | PASSED (119.762 s) on the per-prompt two-way check: 2/2 prompts with every generated token within every `TOL_MAP` bound and no argmax divergence. Aggregate σ-ratio 0.9172 ≤ 1.0 (passes too); `agg_bc` FAIL |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (148.999 s) on the per-prompt two-way check: 2/2 prompts with all 64 generated tokens of each prompt within every `TOL_MAP` bound and no argmax divergence. Aggregate σ-ratio 0.9116 ≤ 1.0 (passes too); `agg_bc` FAIL |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/glm_ocr`, which adds the `glm_ocr_neuron.plugin:register` entry point to `vllm.general_plugins` | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,456-token prompt (a synthetic ledger of 42 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,456 prompt tokens, which fit in one prefill step of at most 2,048 tokens; 512 completion tokens (1,968 of the 2,048 positions), `finish_reason` `length`, 2.1 s |

The integration test took 269.65 s for both cases, including the HuggingFace
reference (computed once, in 3.17 s, then read from the cache) and the engine
start of each case, mostly graph compilation (78.80 s and 74.03 s). The
server's engine start took 80.45 s (compilation: 79.36 s).

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`' The ledger above summarizes the operations of a network of '`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0232 at token 3 | 0.0232 at token 3 | 0.0232 at token 3 | 0.0248 at token 3 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0076 at token 8 | 0.0111 at token 0 | 0.0141 at token 0 | 0.0137 at token 0 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0232 at token 3 | 0.0232 at token 3 | 0.0232 at token 3 | 0.0248 at token 3 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0076 at token 8 | 0.0133 at token 15 | 0.0141 at token 0 | 0.0137 at token 0 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed: 16 per prompt in
`[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in `[4-2048]`. In
`[4-2048]` the per-row maxima are the same in all 4 rows. The two cases
compile different decode graphs (a decode batch bucket of 1 and of 4), and
the Neuron errors of the two cases differ slightly in the later generated
tokens: from token 8 of prompt 1 and token 9 of prompt 2 (error table
below). Before it compares, the validator removes a constant shift from the
logits; the largest shift was 0.038119 (prompt 1) and 0.022906 (prompt 2) in
`[1-2048]`, and 0.038119 and 0.019146 in `[4-2048]`. The FP32 reference
continues the prompts with
`' blue.<|user|>\nThe sky is blue.<|user|>\nYes, the sky is'` and
`' The printing press was invented in the 13th century by Johannes'`.
`<|user|>` (id 59253) is one of the two end-of-sequence ids of the
checkpoint. The HF reference does not stop at an end-of-sequence token, so
the test sets `ignore_eos` and Neuron decodes the same 16 tokens.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio is 0.9172 in `[1-2048]` and
0.9116 in `[4-2048]`, ≤ 1.0, so each case also passes on the σ-ratio alone.
`agg_bc` is FAIL in both: the cross-prompt Bhattacharyya coefficient is below
0.99 at generated token 5 (0.9721 in both cases) and at or above 0.99 at
every other token. The test asserts only `result.passed`; the per-prompt FP32
checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which the log prints for
information, are 2/2 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0324 | 0.0289 | 0.89x | 0.0284 | 0.0255 | 0.90x |
| `[1-2048]` | 2/2 | 0.0104 | 0.0087 | 0.84x | 0.0077 | 0.0069 | 0.90x |
| `[4-2048]` | 1/2 | 0.0324 | 0.0309 | 0.95x | 0.0284 | 0.0250 | 0.88x |
| `[4-2048]` | 2/2 | 0.0104 | 0.0094 | 0.90x | 0.0077 | 0.0082 | 1.06x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.06x.

Token by token (batch row 0), the largest L-inf ratio is 1.65x (prompt 1,
token 9) in `[1-2048]` and 1.57x (prompt 1, token 10) in `[4-2048]`; the
largest L2 ratio is 1.21x and 1.28x (prompt 1, token 10). For prompt 2 the
largest L-inf ratio is 1.09x (token 1) in both cases, and the largest L2
ratio 1.03x (token 0) and 1.07x (token 15). The per-token checks that the log
prints for information are `pp_tok_linf_1.5x` 1/2, `pp_tok_l2_1.5x` 2/2,
`pp_tok_linf_2.0x` 2/2 and `pp_tok_l2_2.0x` 2/2 in both cases, and the static
check `pp_static_0.03` is 2/2 in `[1-2048]` and 1/2 in `[4-2048]` (Neuron
L-inf 0.0309 at prompt 1, token 11). The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `'____. A. Paris B. C. Paris C. Paris B. C. Paris B. C. Paris '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'    # fibonacci(n)를 반환하는 함수\n    if n == 0:\n        return 0\n'` |

The first output does not state the answer as a sentence: it starts a
fill-in-the-blank question with lettered choices, and repeats `Paris` and the
letters up to the 32-token limit. The third opens the function body with a
Korean comment ("a function that returns fibonacci(n)") and the base cases.
GLM-OCR is an OCR model, and plain-text completion is not its purpose; the
smoke checks that the server answers, and the logit test is the accuracy
check.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `GlmOcrForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Text decoder and LM head, BF16 |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test uses two short prompts, and the long-prompt serve smoke one 1,456-token prompt |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/glm_ocr` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 8 at LNC 1 on one `trn2.48xlarge` ran on a device. Other TP
  degrees (the model also accepts TP 1, 2, 4 and 16; the CPU unit tests check
  the TP degrees and run a tiny random-weight model at TP 8) and LNC 2 are
  untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers only the two short prompts (plus 16 generated
  tokens), at batch 1 and batch 4. Longer contexts are untested by the logit
  test: the long-prompt serve smoke checks only that one 1,456-token prompt
  generates 512 tokens (1,968 of the 2,048 positions), with no reference
  comparison. Model lengths above 2048 tokens are untested. The checkpoint's
  `max_position_embeddings` is 131072.
- Image and video input are not implemented. OCR, the purpose of the
  checkpoint, needs image input, so this folder does not serve OCR.
- Only `/v1/completions` is exercised. The chat template of the checkpoint and
  `/v1/chat/completions` are untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, asynchronous scheduling, LoRA, speculative
  decoding, non-greedy on-device sampling, and a dataset accuracy evaluation.
- The offline `LLM(...)` example in Usage was not run as written. The
  `[4-2048]` case of the integration test builds its engine with the same TP,
  LNC, lengths and buckets, but from a local snapshot of the pinned revision,
  with the logit-validation arguments and its own registration. The `curl`
  request under Usage was sent with the same JSON body from a Python client,
  as the first request of the serve smoke.
- Other GLM-OCR checkpoints are untested.
