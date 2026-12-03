# Nemotron (nvidia/Minitron-8B-Base, Text)

Serve [nvidia/Minitron-8B-Base](https://huggingface.co/nvidia/Minitron-8B-Base)
(architecture `NemotronForCausalLM`) with vLLM on AWS Trainium through the
`vllm-neuron` plugin. Minitron-8B-Base is an 8B-parameter dense decoder-only
base model: 32 layers, hidden size 4096, grouped-query attention with 48 query
heads and 8 KV heads (head size 128), and a 256,000-token vocabulary with an
untied LM head. Compared with a Llama-style decoder it uses LayerNorm1P (a
LayerNorm with a bias that scales by `1 + weight`), partial RoPE (the first
half of each head) and a non-gated squared-ReLU MLP (`hidden_act: relu2`). The
checkpoint stores BF16 weights in one `pytorch_model.bin` file and has no
safetensors file. The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the implementation
and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder as a vLLM plugin (Option 3 in
[contrib/README.md](../../README.md)):

```bash
pip install -e contrib/models/nemotron
```

The install adds a `vllm.general_plugins` entry point (`nemotron_neuron`)
that vLLM runs in every process it starts, so `vllm serve` and `LLM(...)` find
the model with no other setup. vLLM 0.32.0 ships its own `NemotronForCausalLM`;
the entry point replaces that entry with this Neuron implementation, and
`pip uninstall vllm-neuron-contrib-nemotron` removes the registration. Unlike
vLLM's class, this implementation rejects some checkpoint variants and engine
settings (see "Example Checkpoints" and "Exceptions").

### Serve with the OpenAI-compatible server

```bash
VLLM_ENGINE_READY_TIMEOUT_S=7200 \
vllm serve nvidia/Minitron-8B-Base \
    --revision e2c30f2d4c8751f21b33be2b403d10d5f373ffc1 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

The command runs TP 8 at LNC 1 on 8 of the 128 logical NeuronCores of a
trn2.48xlarge. `"logical_nc_config": 1` (the default) keeps LNC 1 where the
environment sets `NEURON_LOGICAL_NC_CONFIG=2`, for example under the
Kubernetes Neuron device plugin. `--max-num-batched-tokens` equals
`--max-model-len`, so every prompt prefills in one step. The prefill bucket
(2,048 tokens) and the decode batch buckets (1 and 4) are the shapes of the
two integration test cases. The engine compiles each bucket before it reports
ready, so the command raises `VLLM_ENGINE_READY_TIMEOUT_S` (600 seconds by
default).

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "nvidia/Minitron-8B-Base",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Minitron-8B-Base is a base model, not a chat model, so use the completions
endpoint.

### Offline inference with the Python API

With the package installed, `LLM(...)` resolves the architecture by itself:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="nvidia/Minitron-8B-Base",
    revision="e2c30f2d4c8751f21b33be2b403d10d5f373ffc1",
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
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
`ModelRegistry.register_model("NemotronForCausalLM", NemotronForCausalLM)`
with the factory from `src/factory.py` before you build the engine (Option 1
in `contrib/README.md`; the integration test does this). The engine-core and
worker processes inherit that registration only under the default `fork`
start method, so do not set `VLLM_WORKER_MULTIPROC_METHOD=spawn` on that path.

The Hub repository holds the weights twice: as `pytorch_model.bin` (about
16.5 GB), which the model reads, and as a NeMo archive in `nemo/`, which it
does not read. To download only what the model reads:

```bash
hf download nvidia/Minitron-8B-Base \
    --revision e2c30f2d4c8751f21b33be2b403d10d5f373ffc1 \
    --include "*.json" "*.bin" "*.model" "*.txt" \
    --local-dir ./Minitron-8B-Base
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the other
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/nvidia/Minitron-8B-Base> at revision
  `e2c30f2d4c8751f21b33be2b403d10d5f373ffc1`, which the tests pin. The
  checkpoint is released under the NVIDIA Open Model License Agreement (the
  model card says it is for research and development only) and stores BF16
  weights in one `pytorch_model.bin` file.

Other `NemotronForCausalLM` checkpoints have the same architecture, but none
was run. The implementation accepts a BF16 checkpoint with `hidden_act`
`relu2`, no attention or MLP bias, default RoPE and a rotary dimension
(`head_dim × partial_rotary_factor`) that is an even integer. It rejects other
dtypes, a projection bias, RoPE scaling and other activations, and a TP size
that does not split the heads, the intermediate size and the vocabulary (the
48 query heads and 8 KV heads of Minitron-8B-Base allow TP 1, 2, 4, 8 and 16).
It also rejects an FP8 KV cache and `max_num_batched_tokens` below
`max_model_len` without segmented prefill.

## Testing

Run each command from the repository root. Every contrib folder has a
`test_model.py`, so collect one model folder per pytest invocation (or pass
`--import-mode=importlib`).

The integration test serves the model through vLLM on Neuron at TP 8 and
LNC 1 on one trn2.48xlarge, and validates its raw logits against a HuggingFace
reference (the transformers `NemotronForCausalLM`, FP32 baseline and BF16
reference): two prompts (6 and 11 tokens), 16 generated tokens each, at batch
1 and batch 4, with a 2,048-token `max_model_len`. Set
`MINITRON_CHECKPOINT_PATH` to a local copy of the pinned revision, or let the
test download it (about 16.5 GB):

```bash
pytest contrib/models/nemotron/test/integration/test_model.py \
    -v -s --timeout=10800
```

The test asserts `result.passed` with the template's BF16 `TOL_MAP` (atol
1e-5, upper bounds 0.03 / 0.05 / 0.08 / 0.09 for K = 5 / 50 / 1000 / all).

### Unit tests (CPU mode)

The unit tests run in CPU mode with no Neuron hardware:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/nemotron/test/unit/ -v --timeout=3600
```

- `test_factory.py` (30 tests): the registration contract and the plugin
  entry point (including that the registration replaces vLLM's own class for
  a Minitron-8B-Base `config.json`), the factory routing, the config and
  engine-setting checks, the config parse (dict, file, transformers 5
  `rope_parameters` layout and `PretrainedConfig`), the `config.json` of the
  pinned revision, the pinned revision in both READMEs and the token counts
  of the integration prompts.
- `test_components.py` (26 tests): partial RoPE against HF's formula, the
  fused and permuted QKV loader at TP 8, the prefill KV write of a padding
  slot, the LayerNorm1P fold, the squared-ReLU MLP on the torch path and on
  the NKI kernel path in the NKI simulator, the FP32 TP reduction of the MLP,
  `PytorchBinCheckpoint` and `open_checkpoint` on synthetic `.bin`
  checkpoints, and the checkpoint-mapping coverage. Random weights at the
  Minitron-8B shapes.
- `test_tiny_e2e.py` (1 test): the full vLLM pipeline at TP 2 on a
  random-weight tiny Nemotron saved as `pytorch_model.bin` (2 layers, 1 KV
  head per rank as in the real model at TP 8), compared with the HF reference
  by the three-way rule.
- `test_checkpoint.py` (3 tests): a full 8-rank CPU load of the real
  checkpoint, with weight coverage, the loaded transforms against the raw
  checkpoint tensors, and layer-0 LayerNorm1P and MLP (prefill and decode)
  against the HF modules. These 3 tests skip unless `MINITRON_CHECKPOINT_PATH`
  points at the 16.5 GB checkpoint.

`test_factory.py` reads the config and tokenizer files of the pinned revision
from `MINITRON_CHECKPOINT_PATH`, or downloads only those files (about 23 MB);
no unit test downloads the weights.

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_nemotron_src`,
so the folder keeps working when it is copied into an application.
`test/nemotron_test_utils.py` holds the shared constants and checkpoint
helpers, and `test/conftest.py` puts `test/` on `sys.path`, registers the
`integration` marker, and shuts down the plugin's worker pool at the end of
the session. There are no `test/module/` tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint revision `e2c30f2d4c8751f21b33be2b403d10d5f373ffc1`, for the tests
and the server. At TP 8 and LNC 1 the model uses 8 of the 128 logical
NeuronCores, and each rank holds 1.93 GiB of model weights in its 12 GiB of
HBM.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `MINITRON_CHECKPOINT_PATH` set to the pinned checkpoint | 60 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts of 6 and 11 tokens × 16 greedy tokens | PASSED in 272.1 s, on the per-prompt two-way check: 2/2 prompts within every bound |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED in 584.5 s, on the per-prompt two-way check: 2/2 prompts within every bound |
| `vllm serve` smoke | The serve command under Usage, `temperature` 0, `max_tokens` 32 | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, one 1,461-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 1,461 prompt tokens, 512 completion tokens, `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0084 at token 2 | 0.0084 at token 2 | 0.0087 at token 0 | 0.0109 at token 12 | 0.0000 (one divergence, at token 2) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0115 at token 1 | 0.0159 at token 1 | 0.0159 at token 1 | 0.0159 at token 1 | none (max 0.0000) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0113 at row 0, token 14 | 0.0113 at row 0, token 14 | 0.0113 at row 0, token 14 | 0.0121 at row 0, token 1 | 0.0000 (one divergence in each row, at token 2) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0096 at row 0, token 6 | 0.0111 at row 0, token 14 | 0.0111 at row 0, token 14 | 0.0114 at row 0, token 1 | none in any of the 4 rows (max 0.0000) |

Neuron against the CPU BF16 reference (FP32 baseline), 16 generated tokens
per prompt and batch row (token 0 is the first). The 4 rows of `[4-2048]`
have the same maximum errors. Both cases pass on the per-prompt two-way
check: 2/2 prompts within every bound. The aggregate σ-ratio is 0.9817 for
`[1-2048]` (≤ 1.0) and 1.0867 for `[4-2048]` (> 1.0, so it does not pass
that case); `agg_bc` fails in both cases. The argmax divergence at token 2 of
prompt 1 has a Neuron logit gap of 0.0000 between the two tokens, in every
row of both cases: Neuron gives its own top token and the reference's top
token the same logit, so the two picks differ only on a tie, within 1 BF16
ULP. The validation then continues along the reference tokens.

Error against the FP32 baseline: the largest value over the 16 generated
tokens of each prompt (L∞ = max |error| / max |FP32|, L2 = ‖error‖ /
‖FP32‖), for the CPU BF16 reference and for Neuron. The `[4-2048]` values are
those of row 0.

| Case | Prompt | CPU BF16 L∞ | Neuron L∞ | Ratio | CPU BF16 L2 | Neuron L2 | Ratio |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0070 (token 3) | 0.0091 (token 12) | 1.30 | 0.0073 (token 8) | 0.0108 (token 8) | 1.48 |
| `[1-2048]` | 2/2 | 0.0277 (token 1) | 0.0277 (token 1) | 1.00 | 0.0549 (token 1) | 0.0459 (token 1) | 0.84 |
| `[4-2048]` | 1/2 | 0.0070 (token 3) | 0.0095 (token 15) | 1.36 | 0.0073 (token 8) | 0.0099 (token 8) | 1.36 |
| `[4-2048]` | 2/2 | 0.0277 (token 1) | 0.0306 (token 1) | 1.10 | 0.0549 (token 1) | 0.0532 (token 1) | 0.97 |

Every Neuron maximum is within 1.5× the CPU BF16 maximum of the same prompt
(`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both cases). The test
asserts only `result.passed`, not these counts.

#### Serve smoke

| Prompt | Start of the completion (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris.\n\nThe French Republic is a unitary semi-presidential '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

A fourth request sends the three prompts together with `max_tokens` 16; each
of its completions is the start of the completion above. The long-prompt
smoke (a synthetic 46-record ledger and a request for a report) checks only
the token counts and the finish reason; its completion starts
`' Here is a detailed report that summarizes the ledger above,'`.

### Exceptions

- **Other tensor-parallel sizes.** TP 8 is the only device setup. TP 2 runs
  in the CPU tests only; TP 1, 4 and 16 are untested.
- **LNC 2, multi-node, Trn3, and other plugin versions** are untested.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 6 and 11 tokens with 16 generated tokens (27 positions at most)
  under a 2,048-token `max_model_len`. Logit accuracy for longer sequences, up
  to the 2,048 positions, is untested; the long-prompt serve smoke (1,461
  prompt tokens and 512 generated tokens) checks only the token counts, not
  the output.
- **Context beyond 2,048 tokens.** The checkpoint has
  `max_position_embeddings` 4096; a `--max-model-len` from 2,049 to 4,096 is
  untested.
- **Batches.** Batch 1, and batch 4 with the same prompt in every row. Logits
  of a batch of different prompts are untested; the serve smoke compares only
  the text of one three-prompt request.
- **Chunked and segmented prefill.** Every test sets `max_num_batched_tokens`
  to `max_model_len`, so each prompt prefills in one step. The segmented
  prefill path is in the code but untested. Without segmented prefill, the
  factory rejects `max_num_batched_tokens` below `max_model_len`.
- **Prefix caching** is untested; every test turns it off.
- **Quantization.** BF16 only. The factory rejects an FP8 KV cache.
- **Sampling.** The tests use greedy on-device sampling (`"all_greedy":
  true`); non-greedy on-device sampling is untested.
- **LoRA, speculative decoding, and dataset evaluation** are untested, and
  there are no performance figures.
- **`inputs_embeds`** is not supported; the model raises a `ValueError`.
