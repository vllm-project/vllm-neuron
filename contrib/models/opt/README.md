# OPT (facebook/opt-125m, Text)

Serve [facebook/opt-125m](https://huggingface.co/facebook/opt-125m)
(architecture `OPTForCausalLM`, the 125M-parameter member of the OPT family of
decoder-only language models) with vLLM on AWS Trainium through the
`vllm-neuron` plugin. The checkpoint stores float16 weights in a PyTorch
`pytorch_model.bin` file (no safetensors); the implementation reads that file,
casts the weights to BF16 at load and computes in BF16. The implementation is
in `src/`, and [src/README.md](src/README.md) describes the architecture, the
implementation and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder as a vLLM plugin (Option 3 in
[contrib/README.md](../../README.md)):

```bash
pip install -e contrib/models/opt
```

The install adds a `vllm.general_plugins` entry point (`opt_neuron`). vLLM
calls it in every process it starts (the API server, the engine core and each
tensor-parallel worker), so `vllm serve` and `LLM(...)` find the model with no
other setup. `pip uninstall vllm-neuron-contrib-opt` removes the
registration.

vLLM 0.32.0 ships its own `OPTForCausalLM`; the install replaces that entry
with this Neuron implementation. Unlike vLLM's class, it accepts only a BF16
model dtype and the checkpoint variants listed under "Example Checkpoints",
rejects an FP8 KV cache, a `max_model_len` above the 2,048 positions and a
`max_num_batched_tokens` below `max_model_len` (unless segmented prefill is
on), and supports neither pipeline parallelism nor prompt embeddings.

### Serve with the OpenAI-compatible server

```bash
VLLM_ENGINE_READY_TIMEOUT_S=3600 \
vllm serve facebook/opt-125m \
    --revision 27dcfa74d334bc871f3234de431e71c6eeba5dd6 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 1 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --block-size 32 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

`"logical_nc_config": 1` keeps LNC 1 (the default of vLLM Neuron
0.32.0.1.3.0) where the environment sets `NEURON_LOGICAL_NC_CONFIG=2`, for
example under the Kubernetes Neuron device plugin; TP 1 then uses 1 of the
128 logical NeuronCores of a trn2.48xlarge. `--dtype bfloat16` is required
(the checkpoint config says float16, and the factory accepts only bfloat16).
`--max-model-len` is the model's 2,048 positions, the largest length the
factory accepts, and `--max-num-batched-tokens` equals it so every prompt
prefills in one step. The buckets are the shapes of the two integration test
cases. The engine compiles its graphs before it reports ready, so the command
raises `VLLM_ENGINE_READY_TIMEOUT_S` (600 seconds by default).

Then send a request. OPT-125m is a base model with no chat template, so use
the completions endpoint:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "facebook/opt-125m",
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
    model="facebook/opt-125m",
    revision="27dcfa74d334bc871f3234de431e71c6eeba5dd6",
    tensor_parallel_size=1,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    block_size=32,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [1, 4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application and call
`ModelRegistry.register_model("OPTForCausalLM", OPTForCausalLM)` with the
factory from `src/factory.py` before you build the engine (Option 1 in
`contrib/README.md`). The engine-core and worker processes inherit that
registration only under the default `fork` start method, so do not set
`VLLM_WORKER_MULTIPROC_METHOD=spawn` on that path. The integration test uses
this option.

The model reads only `pytorch_model.bin` (about 250 MB) of the weight formats
in the Hub repository. With a Hub id, `--revision` pins the config and the
tokenizer, but the weight loader reads the weights from the default branch.
To pin the weights as well, download the revision and pass the local
directory (`./opt-125m`) as the model:

```bash
hf download facebook/opt-125m \
    --revision 27dcfa74d334bc871f3234de431e71c6eeba5dd6 \
    --include "*.json" "*.txt" "pytorch_model*.bin" \
    --local-dir ./opt-125m
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the other
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2 (`trn2.48xlarge`) | Working (TP 1, LNC 1)           | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only; everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/facebook/opt-125m> at revision
  `27dcfa74d334bc871f3234de431e71c6eeba5dd6`, which the tests pin. The
  checkpoint is released under the OPT-175B License Agreement (`LICENSE.md`
  in the repository), which grants use for non-commercial research purposes
  only. It stores float16 weights (one 250 MB `pytorch_model.bin`).

Other `OPTForCausalLM` checkpoints have the same architecture, but none was
run. The implementation rejects `do_layer_norm_before: false` (for example
`facebook/opt-350m`), a `word_embed_proj_dim` different from `hidden_size`
(the `project_in` and `project_out` layers), an activation other than ReLU,
`enable_bias: false`, `layer_norm_elementwise_affine: false`,
`tie_word_embeddings: false`, a model dtype other than BF16, a
`max_model_len` above `max_position_embeddings`, and a TP size that does not
divide the heads, the MLP size and the vocabulary or that gives an odd head
count per rank (the 12 heads and the 50,272-id vocabulary of
`facebook/opt-125m` allow TP 1 and 2).

## Testing

Run each command from the repository root, one model folder per pytest
invocation (every contrib folder has a `test_model.py`), or pass
`--import-mode=importlib`. The tests read the files of the pinned revision;
set `OPT_CHECKPOINT_PATH` to a local copy (see above) to run offline, or let
them download about 250 MB.

The integration test serves the model through vLLM on Neuron at TP 1 and
LNC 1 on one trn2.48xlarge and validates its raw logits against a HuggingFace
reference: two prompts (7 and 12 tokens), 16 generated tokens each, at batch
1 and batch 4, with a 2,048-token `max_model_len`. The longest validated
sequence is 28 tokens; logit accuracy at longer contexts is untested.

```bash
pytest contrib/models/opt/test/integration/test_model.py \
    -v -s --timeout=3600
```

The test asserts `result.passed`: every prompt passes the two-way check
against `TOL_MAP` (the template's BF16 map, atol 1e-5), or the aggregate
σ-ratio is at most 1.0, or the aggregate Bhattacharyya check passes. The
model scores 50,272 ids and the tokenizer has 50,265, so the test requests
the logits of every id with `detokenize=False` instead of using the plugin's
`create_offline_vllm_generate_fn`, which sizes each row from the tokenizer.

### Unit tests (CPU mode)

The 34 unit tests run in CPU mode with no Neuron hardware, in about one
minute:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/opt/test/unit/ -v --timeout=1800
```

- `test_loading.py` (24 tests): the registration contract (the architecture
  string, the exported factory, vLLM's text-generation model protocol and the
  plugin entry point), the factory checks of the OPT variants and of the
  engine settings, the config parse and the legal TP sizes, the prefill KV
  write of a padding slot, the `.bin` reader and the ReLU MLP path (each also
  asserts the plugin gap it fills), the TP 2 weight shards against the raw
  `torch.load` tensors, the TP 1 and TP 2 full-model logits (a 64-token
  prefill and 16 decode steps) against HF `OPTForCausalLM` in FP32 and BF16,
  the pinned revision in both READMEs, and the integration test constants.
- `test_components.py` (6 tests): layer-0 attention (a 1,024-token prefill,
  then 32 decode steps) and the MLP (a 2,048-token prefill and 64
  single-token decode calls) at TP 1 and TP 2, against reference math from
  the raw checkpoint tensors in FP32 and BF16.
- `test_e2e_cpu.py` (4 tests): full `LLM(...)` runs at TP 1 compared with HF
  `OPTForCausalLM` (teacher forced, FP32 and BF16): a random-weight tiny OPT
  through the NKI kernels in the simulator and through the torch fallbacks,
  one random-weight layer at the OPT-125m shapes through the NKI kernels with
  every torch fallback turned into an error, and the pinned checkpoint with
  the two integration prompts in one batch of 2 through the torch fallbacks.
  There are no module tests.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_opt_src`, so
the folder keeps working when it is copied into an application.
`test/conftest.py` puts `test/` on `sys.path` (for `_local_src` and
`opt_test_utils`), registers the `integration` marker, and shuts down the
plugin's worker pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 1 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `facebook/opt-125m` at the pinned revision
`27dcfa74d334bc871f3234de431e71c6eeba5dd6`. The tests read a local snapshot
of that revision through `OPT_CHECKPOINT_PATH`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `neuron_native` backend | 34 passed, 0 failed, 0 skipped (56 s) |
| `test_model_accuracy[1-2048]` | TP 1, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, one decode bucket of 1, 2 prompts of 7 and 12 tokens × 16 greedy tokens | PASSED in 58.0 s, two-way validation 2/2 prompts |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED in 54.9 s, two-way validation 2/2 prompts (64 tokens per prompt, 4 × 16) |
| `vllm serve` smoke | The serve command under Usage, with this folder installed; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server; a 1,717-token prompt (a synthetic ledger of 67 trade records and a request for a report), `max_tokens` 256, `temperature` 0, `ignore_eos` | passed: 1,717 prompt tokens, 256 completion tokens (1,973 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

Token indices count the generated tokens from 0.

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0073 at token 14 | 0.0084 at token 8 | 0.0084 at token 8 | 0.0078 at token 6 | 0.0625 at token 6 (within 1 ULP) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0064 at token 7 | 0.0127 at token 13 | 0.0127 at token 13 | 0.0084 at token 2 | 0.0000 |
| `[4-2048]` | 1/2 | PASSED | 0.0073 at token 14 | 0.0084 at token 8 | 0.0084 at token 8 | 0.0078 at token 6 | 0.0625 at token 6 (within 1 ULP) |
| `[4-2048]` | 2/2 | PASSED | 0.0064 at token 7 | 0.0127 at token 13 | 0.0127 at token 13 | 0.0084 at token 2 | 0.0000 |

Both cases passed on the per-prompt two-way check: 2/2 prompts are within
`TOL_MAP` and within 1 ULP of argmax divergence. The aggregate
`agg_sigma_ratio` is 0.7408 (≤ 1.0) and `agg_bc` fails in both cases;
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both (reported, not
asserted). At generated token 6 of prompt 1 the Neuron argmax differs from
the reference token by a logit gap of 0.0625, within 1 BF16 ULP, and the
validation continues from the reference token. Batch 4 gives the same maxima
in each of its 4 rows.

Error against the FP32 reference, max over the 16 generated tokens (the
`[4-2048]` rows are batch row 0):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0067 | 0.0043 | 0.64x | 0.0082 | 0.0064 | 0.78x |
| `[1-2048]` | 2/2 | 0.0074 | 0.0051 | 0.69x | 0.0091 | 0.0076 | 0.84x |
| `[4-2048]` | 1/2 | 0.0067 | 0.0043 | 0.64x | 0.0082 | 0.0064 | 0.78x |
| `[4-2048]` | 2/2 | 0.0074 | 0.0051 | 0.69x | 0.0091 | 0.0076 | 0.84x |

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' the capital of the French Republic.\n\nThe capital of France '` |
| `1, 2, 3, 4, 5,` | `' 6\nLet x(f) = -f**3 + 6*f**2 + 6*f + 6. Let m be x(7).'` (the whole output) |
| `def fibonacci(n):` | `'\n\ndef fibonacci(n):\n\ndef fibonacci(n):\n\ndef fibonacci(n):\n\nd'` |

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; its greedy completion repeats the question at the end of
the prompt.

### Exceptions

- **Not tested on device:** TP 2 (it passes the factory checks and runs in
  the CPU unit tests), LNC 2, more than one node, Trn3, and vLLM Neuron
  versions other than 0.32.0.1.3.0.
- **Context and batch:** the integration test validates logits up to 28
  positions (a 12-token prompt and 16 generated tokens) and at batch 1 and 4
  only. The long-prompt smoke reaches 1,973 positions but checks only the
  token counts. The factory rejects a `max_model_len` above the 2,048
  positions.
- **Not supported:** quantized weights, an FP8 KV cache, prompt embeddings
  and pipeline parallelism.
- **Not tested:** prefix caching, chunked and segmented prefill, LoRA,
  speculative decoding, non-greedy sampling and async scheduling.
- **No dataset evaluation and no performance figures.** The serve outputs are
  not compared with a reference.
- **Not run:** other `OPTForCausalLM` checkpoints, and the offline `LLM(...)`
  example as written (the integration test uses the same TP, LNC, model
  length, block size and prefill bucket).
