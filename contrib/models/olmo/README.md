# OLMo (Text)

Serve the original OLMo text model (`allenai/OLMo-1B-hf`, architecture
`OlmoForCausalLM`) with vLLM on AWS Trainium through the `vllm-neuron` plugin.
OLMo 2 (`Olmo2ForCausalLM`) is a separate architecture. The implementation is
in `src/`, and `src/README.md` describes the architecture and the per-feature
status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder as a vLLM plugin (Option 3 in
[contrib/README.md](../../README.md)):

```bash
pip install -e contrib/models/olmo
```

The install adds a `vllm.general_plugins` entry point (`olmo_neuron`). vLLM
calls it in every process it starts (the API server, the engine core and each
tensor-parallel worker), so `vllm serve` and `LLM(...)` find the model with no
other setup. `pip uninstall vllm-neuron-contrib-olmo` removes the
registration. vLLM 0.32.0 maps `OlmoForCausalLM` to its Transformers modeling
backend; the install replaces that entry with this Neuron implementation,
which rejects some configurations that backend accepts (see "Exceptions").

### Serve with the OpenAI-compatible server

```bash
vllm serve allenai/OLMo-1B-hf \
    --revision aee7752d9c08ee4775e9b0091426d8410e8f6a89 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --block-size 32 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}}}'
```

`--host 127.0.0.1` keeps the server local to the host; it listens on port
8000. `"logical_nc_config": 1` is the vLLM Neuron 0.32.0.1.3.0 default; the
flag keeps LNC 1 where the environment sets `NEURON_LOGICAL_NC_CONFIG=2`, for
example under the Kubernetes Neuron device plugin. TP 8 at LNC 1 uses 8 of the
128 logical NeuronCores of a trn2.48xlarge (one Trainium2 chip).
`--max-num-batched-tokens` equals `--max-model-len`, so every prompt prefills
in one step.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "allenai/OLMo-1B-hf",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

With the package installed, `LLM(...)` resolves the architecture by itself:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="allenai/OLMo-1B-hf",
    revision="aee7752d9c08ee4775e9b0091426d8410e8f6a89",
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    block_size=32,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {"on_device_sampling_config": {"all_greedy": True}},
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application and call
`ModelRegistry.register_model("OlmoForCausalLM", OlmoForCausalLM)` with the
factory from `src/factory.py` before you build the engine (Option 1 in
`contrib/README.md`), as the integration test does. The engine-core and worker
processes inherit that registration only under the default `fork` start
method, so do not set `VLLM_WORKER_MULTIPROC_METHOD=spawn` on that path.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the other
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

Everything outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/allenai/OLMo-1B-hf> at revision
  `aee7752d9c08ee4775e9b0091426d8410e8f6a89`, which the tests pin. The
  checkpoint is licensed Apache 2.0 and stores FP32 weights (about 4.7 GB).

Other `OlmoForCausalLM` checkpoints have the same architecture, but none was
run. The implementation rejects a checkpoint that sets `clip_qkv`, an
attention bias or a RoPE type other than the default, a checkpoint dtype other
than FP32 or BF16, and a TP size that does not give an even number of
attention heads per rank (the 16 heads of `allenai/OLMo-1B-hf` allow TP 1, 2,
4 and 8).

## Testing

Run each command from the repository root. Every contrib folder has a
`test_model.py`, so collect one model folder per pytest invocation (or pass
`--import-mode=importlib`). The tests read `OLMO_CHECKPOINT_PATH` when it
points at a local copy of the pinned revision, and otherwise download that
revision.

The integration test serves the model through vLLM on Neuron at TP 8 and
LNC 1 on one trn2.48xlarge and validates its raw logits against a HuggingFace
reference:

```bash
pytest contrib/models/olmo/test/integration/test_model.py \
    -v -s --timeout=7200
```

- Prompts: two short prompts (6 and 11 tokens), 16 greedy tokens each, at
  batch 1 and batch 4 with a 2,048-token `max_model_len`. The longest
  validated sequence is 27 tokens; logit accuracy at longer contexts is
  untested.
- Reference: an HF FP32 baseline and a BF16 pass teacher-forced along it,
  computed on the host CPU and cached by `get_cached_reference_goldens`.
- Tolerance: `TOL_MAP` is the template's BF16 map with K5 at 0.04 instead of
  0.03: at generated token 12 of prompt 2 the CPU BF16 reference is itself
  0.0606 (L∞) from FP32, and the Neuron K5 error there is 0.0330.
- Assertions: `result.passed`, then `pp_max_linf_1.5x` and `pp_max_l2_1.5x`
  for every prompt, because `result.passed` also accepts an aggregate score.
- The model has 50,304 vocabulary rows and the tokenizer 50,280 tokens, so
  the test requests the logit of every id and starts the engine with
  `skip_tokenizer_init=True`.

### Optional: unit tests

The 18 unit tests run in CPU mode with no Neuron hardware, in under a minute:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/olmo/test/unit/ -v --timeout=1800
```

- `test_loading.py` (12 tests): vLLM's model protocol, the plugin entry point,
  the config parse, the factory, engine and TP-size checks, the prefill KV
  write of a padding slot, the checkpoint mapping coverage, the TP 8
  weight-loader shards, the pinned revision of this README and the token
  counts of the integration prompts.
- `test_components.py` (4 tests): the non-parametric LayerNorm and RoPE
  against HF, including a bit-exact check of the RoPE rotation on BF16 q/k.
- `test_tiny_e2e.py` (2 tests): a random-weight tiny OLMo (FP32 checkpoint,
  tied embeddings, 4 KV heads per rank) served through `LLM(...)` at TP 2,
  through the NKI kernels in the simulator and through the torch fallback,
  compared with HF `OlmoForCausalLM`.

The unit tests never download the weights; they read the JSON files and the
safetensors header of the pinned revision. All tests load `src/` through
`test/_local_src.py`, by file location under the module name
`contrib_olmo_src`, so the folder keeps working when it is copied into an
application. `test/conftest.py` puts `test/` on `sys.path`, registers the
`integration` marker and shuts down the plugin's worker pool at the end of the
session.

### Optional: module tests

This folder has no `test/module/` tests. `test_components.py` compares the
LayerNorm and RoPE with HF on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

One run of the code and tests in this folder on one `trn2.48xlarge` at TP 8
and LNC 1: the unit tests, the integration test, then the serve command under
Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint: `allenai/OLMo-1B-hf` at the pinned revision
`aee7752d9c08ee4775e9b0091426d8410e8f6a89`. The tests read a local snapshot of
it through `OLMO_CHECKPOINT_PATH`; the server read the config and tokenizer
through `--revision` and the weights from the default branch, which is at the
same revision. The environment set `NEURON_LOGICAL_NC_CONFIG=2`; the test and
the server pass `"logical_nc_config": 1`, and both logged an LNC degree of 1.
Neither set `VLLM_NEURON_BACKEND`, so both ran on the default `neuron_native`
route.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU | 18 passed (28.97 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, 2 prompts × 16 greedy tokens | PASSED (123.227 s) on the per-prompt two-way check (2/2 prompts). Asserted `pp_max_linf_1.5x` 2/2, `pp_max_l2_1.5x` 2/2 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (129.936 s) on the per-prompt two-way check (2/2 prompts). Asserted `pp_max_linf_1.5x` 2/2, `pp_max_l2_1.5x` 2/2 |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/olmo` | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, a 1,465-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: one prefill step, 512 completion tokens (1,977 of the 2,048 positions), `finish_reason` `length`, 2.5 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.04) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0089 at token 4 | 0.0135 at token 11 | 0.0357 at token 11 | 0.0637 at token 11 | 0.0000 (one divergence, at token 1) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0330 at token 12 | 0.0330 at token 12 | 0.0542 at token 12 | 0.0729 at token 12 | none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0089 at token 4 | 0.0132 at token 11 | 0.0360 at token 11 | 0.0637 at token 11 | 0.0000 (one divergence in each row, at token 1) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0330 at token 12 | 0.0330 at token 12 | 0.0542 at token 12 | 0.0729 at token 12 | none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). In `[4-2048]` the four rows of a prompt give the same maxima. At the
divergence the two tokens tie in Neuron's BF16 logits (gap 0.0000, within
1 BF16 ULP), and the validator continues along the reference tokens.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; the validator prints batch row 0 only):

| Case | Prompt | CPU BF16 L∞ | Neuron L∞ | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0496 | 0.0322 | 0.65x | 0.0551 | 0.0357 | 0.65x |
| `[1-2048]` | 2/2 | 0.0606 | 0.0793 | 1.31x | 0.0634 | 0.0823 | 1.30x |
| `[4-2048]` | 1/2 | 0.0496 | 0.0320 | 0.65x | 0.0551 | 0.0354 | 0.64x |
| `[4-2048]` | 2/2 | 0.0606 | 0.0793 | 1.31x | 0.0634 | 0.0823 | 1.30x |

Informational checks, not asserted: the aggregate σ-ratio is 1.0342
(`[1-2048]`) and 1.0341 (`[4-2048]`), above 1.0; `agg_bc` is FAIL in both
(the cross-prompt Bhattacharyya coefficient is below 0.99 at generated tokens
7, 9 and 11); `agg_linf_1.2x` and `agg_l2_1.2x` are FAIL, `agg_linf_1.5x` and
`agg_l2_1.5x` PASS; `pp_tok_linf_1.5x` and `pp_tok_l2_1.5x` are 2/2;
`pp_static_0.03` and `pp_static_0.05` are 0/2 and 1/2 (the CPU BF16 reference
would get the same counts).

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. One request
with all three prompts at `max_tokens` 16 returned a prefix of each output.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' the city of Paris. The capital of France is the city of Par'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,'` (the whole output) |
| `def fibonacci(n):` | `'\n        if n == 0:\n            return 1\n        if n == 1:\n'` |

The long-prompt completion starts
`' On day 126, the depot in Quito weighed 955 units of tea. Th'`. The serve
smokes check only that each output is not empty and, for the long prompt, the
prompt and completion lengths; the logit test is the accuracy check.

### Exceptions

- **Not tested on device:** TP sizes other than 8 (TP 2 runs only in the CPU
  unit tests, on a tiny random checkpoint), LNC 2, Trn3, and vLLM Neuron
  versions other than 0.32.0.1.3.0.
- **Context length.** The logit test validates at most 27 positions (prompts
  of 6 and 11 tokens plus 16 generated tokens) at batch 1 and 4; logit
  accuracy for longer sequences, up to the 2,048-token `max_model_len`, is
  untested. The long-prompt serve smoke reaches 1,977 positions but checks
  only lengths. `max_position_embeddings` is 2,048; a larger `--max-model-len`
  needs `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` and is untested.
- **Chunked and segmented prefill.** Every test prefills each prompt in one
  step; the segmented prefill path is in the code but untested. Without
  segmented prefill, the factory rejects `max_num_batched_tokens` below
  `max_model_len`.
- **Not supported:** `clip_qkv`, an attention bias, a non-default RoPE type
  and an FP8 KV cache (the factory rejects them), `inputs_embeds`, weight
  quantization (the model computes in BF16) and LoRA.
- **Also untested:** prefix caching (every test turns it off), non-greedy
  on-device sampling, speculative decoding, data parallelism, multi-node
  serving, asynchronous scheduling, and checkpoints other than
  `allenai/OLMo-1B-hf`.
- **The offline `LLM(...)` example under Usage was not run as written.** The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, plus its own registration, its logit-capture
  settings and one batch bucket per case; the serve smoke sent the request of
  the `curl` example (from Python).
- **No dataset evaluation and no performance figures.**
