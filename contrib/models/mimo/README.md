# MiMo-7B-RL (Text)

Serve [MiMo-7B-RL](https://huggingface.co/XiaomiMiMo/MiMo-7B-RL) (architecture
`MiMoForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. MiMo-7B-RL is a 7B dense reasoning
model with a Qwen2 decoder stack (QKV bias, full causal attention on every
layer); its one multi-token prediction (MTP) layer is not called by the HF
forward and is not loaded here. The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the parallelism
and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

The checkpoint is released under the MIT license. The code in this folder is
Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/mimo
```

The install adds a `vllm.general_plugins` entry point (`mimo_neuron`) that
registers `MiMoForCausalLM` in every vLLM process (the front end, the engine
core and each Neuron worker), so `vllm serve` and `LLM(...)` find it with no
other setup. `pip uninstall vllm-neuron-contrib-mimo` removes it.

vLLM 0.32.0 has its own `MiMoForCausalLM` (`vllm/model_executor/models/mimo.py`).
While this package is installed, its registration replaces that entry.
Compared with vLLM's class, this implementation runs BF16 weights only (the
factory rejects quantized checkpoints and an FP8 KV cache), takes `input_ids`
only (no `inputs_embeds`), and has no LoRA, no pipeline parallelism and no MTP
speculative decoding.

### Serve with the OpenAI-compatible server

These are the flags of the tested serve run: one trn2.48xlarge at TP 8 and
LNC 1 (`"logical_nc_config": 1`, the default of vLLM Neuron 0.32.0.1.3.0, set
explicitly). `--host 127.0.0.1` keeps the server local to the host; it listens
on port 8000.

```bash
vllm serve XiaomiMiMo/MiMo-7B-RL \
    --revision 732bc55e9159c2f11dd049a700af0a3dbf916668 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048]}}'
```

- `--trust-remote-code` is required: the checkpoint's `config.json` has
  `model_type` `mimo`, which transformers does not define, so vLLM reads it
  through the checkpoint's `configuration_mimo.py` (a `Qwen2Config` subclass).
- `--max-num-batched-tokens` equals `--max-model-len`, so every prompt
  prefills in one step with flash attention, and `num_batched_tokens_buckets`
  `[2048]` keeps prefill to one 2048-token graph. The factory refuses a
  `--max-num-batched-tokens` below `--max-model-len` unless segmented prefill
  (`kv_segment_size_buckets`) is on, which is untested on device.
- The engine compiles its graphs at start. The validation report lists the
  timeout and LNC environment variables of the tested run.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "XiaomiMiMo/MiMo-7B-RL",
        "prompt": "The color of the sky is",
        "max_tokens": 32
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="XiaomiMiMo/MiMo-7B-RL",
    revision="732bc55e9159c2f11dd049a700af0a3dbf916668",
    trust_remote_code=True,
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {"num_batched_tokens_buckets": [2048]},
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The color of the sky is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, register the factory from your own script before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)), as
`test/integration/test_model.py` does:

```python
from vllm import ModelRegistry

# Your copy of contrib/models/mimo/src/, under whatever name you gave it.
from your_package.factory import MiMoForCausalLM

ModelRegistry.register_model("MiMoForCausalLM", MiMoForCausalLM)
```

That registration reaches the engine core and the workers only when they are
forked, the default for a Python script. Under
`VLLM_WORKER_MULTIPROC_METHOD=spawn` they resolve vLLM's own `MiMoForCausalLM`;
use the package install in that case.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 8, LNC 1) | Not tested |

Tested on one trn2.48xlarge in the Neuron Deep Learning Container listed in
the validation report.

## Example Checkpoints

- <https://huggingface.co/XiaomiMiMo/MiMo-7B-RL>, revision
  `732bc55e9159c2f11dd049a700af0a3dbf916668`, the only checkpoint with
  recorded runs. The tests pin this revision.

Other `MiMoForCausalLM` checkpoints, for example `XiaomiMiMo/MiMo-7B-Base`,
have the same architecture, but none was tested. The factory rejects
quantized or non-BF16 checkpoints, a `neuron_config` `quantization` other than
`bf16`, a config without the attention bias, a sliding window, a non-default
RoPE type, an activation other than SiLU and an FP8 KV cache. The TP size
must be a multiple of the 8 KV heads and split the query heads, the MLP size
and the vocabulary evenly (TP 8, 16 and 32 pass).

## Testing

The tests read the checkpoint from `MIMO_7B_RL_CHECKPOINT`, a local copy of
the pinned revision. Without it, the integration test downloads the pinned
revision (about 15.7 GB) from the HuggingFace hub. The unit tests need no
download. Every contrib folder has a `test/integration/test_model.py`, so run
one model folder per pytest invocation, or pass `--import-mode=importlib`.

### Integration test

The test serves the model through vLLM on Neuron with the offline `LLM(...)`
API at TP 8 and LNC 1, and validates the raw logits of 16 decoded tokens for 2
short prompts (6 and 11 tokens) against a HuggingFace FP32 baseline and a BF16
pass teacher-forced along the FP32 tokens. The reference is the
`Qwen2ForCausalLM` built into transformers with the checkpoint's weights (the
remote `MiMoForCausalLM` is that class plus the MTP layers). The cases are
`[1-2048]` (batch 1) and `[4-2048]` (batch 4, four copies of each prompt), each
with a 2048-token model length and prefill step. MiMo-7B-RL has full causal
attention on every layer, so there is no long-prompt case. With the template's
tolerance map, the test asserts `result.passed`, which can hold on an aggregate
score alone, and then `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every prompt:
the Neuron error against FP32 is below 1.5 × the CPU BF16 error, in L-inf and
in L2. It needs 8 NeuronCores at LNC 1:

```bash
MIMO_7B_RL_CHECKPOINT=/path/to/MiMo-7B-RL \
    pytest contrib/models/mimo/test/integration/test_model.py \
    -v -s --timeout=7200
```

The test does not need the `pip install`: it registers the factory itself, as
in the offline example above, and fails early under
`VLLM_WORKER_MULTIPROC_METHOD=spawn`. A first run computes the HuggingFace
references on the host CPU (the FP32 model alone takes about 31 GB of host
memory) and compiles the TP 8 graphs. The test raises
`VLLM_ENGINE_READY_TIMEOUT_S`, `NEURON_LIBTORCH_COMPILATION_TIMEOUT` and
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` unless they are already set. Set
`VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the references for later runs.

### Unit tests (CPU mode)

No Neuron hardware is needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/mimo/test/unit/ -v -s --timeout=3600
```

- `test_loading.py`: the registration contract (including `src/plugin.py`
  and the `pyproject.toml` entry point), the config parse, the factory and TP
  size checks, the weight mapping against the checkpoint's tensor names (the
  MTP tensors stay unmapped), the fused QKV bias loader, and a TP 2 and TP 4
  load of a tiny random-weight checkpoint.
- `test_components.py`: RoPE and RMSNorm against HF; the MLP and the
  attention at TP 2 and TP 4, three-way against the HF Qwen2 modules on a tiny
  random-weight checkpoint (a 1024-token flash prefill and a 1224-token
  segmented prefill in 512-token chunks, each followed by decode steps,
  through the NKI simulator and the torch fallbacks); and the padded-prefill
  KV write (slot -1 goes to the null block).
- `test_tiny_e2e.py`: the whole vLLM pipeline at TP 2 on a random-weight
  2-layer MiMo with the same attention layout per rank as the real model at
  TP 8, against HF, through the NKI simulator and the torch fallbacks.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_mimo_src`, so the folder keeps working when it is copied into an
application. `test/mimo_test_utils.py` holds the shared helpers, and
`test/conftest.py` puts `test/` on `sys.path` and shuts down the plugin's
`MPExecutor` worker pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

One run of the code in this folder on one `trn2.48xlarge` at TP 8 and LNC 1:
the unit tests, the integration test, then the serve command under Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0. The checkpoint is
`XiaomiMiMo/MiMo-7B-RL` at the pinned revision
`732bc55e9159c2f11dd049a700af0a3dbf916668`: the integration test read a local
snapshot through `MIMO_7B_RL_CHECKPOINT`, and the server loaded it by its Hub
id with `--revision`. Both ran with `NEURON_LOGICAL_NC_CONFIG=1`,
`VLLM_ENGINE_READY_TIMEOUT_S=7200` and `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`
in the environment; the integration test ran with `--timeout=14400`. In each
integration case and in the server, every worker logged 1.78 GiB of HBM used
(the BF16 weights) and 10.22 GiB free of the 12.00 GiB of a logical core, and
the engine sized the KV cache at 192,928 tokens.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, no Neuron device | 50 passed, 0 failed, 0 skipped (46.73 s): 35 in `test_loading.py`, 13 in `test_components.py`, 2 in `test_tiny_e2e.py` |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, single-step prefill, 2 prompts × 16 greedy tokens, on-device greedy sampling | PASSED (229.419 s) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (331.210 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/mimo` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server; one 1,447-token prompt (a synthetic ledger of 46 depot records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 1,447 prompt tokens, 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length`, 5.4 s |

The integration test took 561.54 s for both cases, including the HuggingFace
reference (computed once, in 27.68 s, then read from the disk cache) and an
engine start of 131.00 s and 127.21 s. The server's engine start took
187.70 s, for one 2,048-token prefill bucket and decode at batch 1, 2 and 4.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0124 at token 12 | 0.0199 at token 9 | 0.0241 at token 13 | 0.0357 at token 14 | 0.0000 at token 2 (within 1 ULP) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | FAILED | 0.0275 at token 8 | 0.0288 at token 7 | 0.0338 at token 7 | 0.0339 at token 11 | 0.5000 (> 1 ULP) at token 8 |
| `[4-2048]` | 1/2 | PASSED | 0.0124 at token 12 | 0.0199 at token 9 | 0.0241 at token 13 | 0.0357 at token 14 | 0.0000 at token 2 (within 1 ULP) |
| `[4-2048]` | 2/2 | FAILED | 0.0275 at token 8 | 0.0288 at token 7 | 0.0338 at token 7 | 0.0339 at token 11 | 0.5000 (> 1 ULP) at token 8 |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). In `[4-2048]` the maxima are the same in all 4 batch rows. Every top-K
error is within `TOL_MAP`.

- Prompt 1: at token 2 Neuron's greedy token is not the CPU BF16 reference's
  top token, at the same Neuron logit (gap 0.0000, within 1 ULP).
- Prompt 2: at token 8 Neuron picks the FP32 reference's token `' German'`
  (its greedy tokens 0 to 14 are the FP32 reference's), and the CPU BF16
  reference's top token is a different one, 0.5000 below `' German'` in the
  Neuron logits. Here the CPU BF16 reference, not Neuron, departs from the
  FP32 greedy sequence.

Both cases pass `result.passed` on the aggregate σ-ratio 0.9894 ≤ 1.0 (1/2
prompts pass the two-way check, and `agg_bc` is FAIL), and the asserted
per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; batch row 0 for `[4-2048]`, the same values in both cases):

| Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|
| 1/2 | 0.0273 | 0.0300 | 1.10x | 0.0234 | 0.0243 | 1.04x |
| 2/2 | 0.0266 | 0.0235 | 0.88x | 0.0176 | 0.0222 | 1.26x |

Token by token, the largest Neuron / CPU BF16 ratio is 1.48x for L-inf and
1.68x for L2, both at prompt 2, token 5. Informational checks, not asserted,
in both cases: `pp_max_linf_2.0x`, `pp_max_l2_2.0x`, `pp_tok_linf_1.5x`,
`pp_static_0.03` and `pp_static_0.05` 2/2; `pp_tok_l2_1.5x` 1/2 (prompt 2,
tokens 4 and 5); `agg_linf_1.5x` and `agg_l2_1.5x` PASS; `agg_linf_1.2x` and
`agg_l2_1.2x` FAIL.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
one request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output. First 60 characters of each output as a Python string literal:

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The city of Paris is located on the river Seine. The'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'  # 斐波那契数列\n    if n == 1:\n        return 1\n    elif n == 2:\n'` |

The third output opens with a comment in Chinese ("Fibonacci sequence"). The
long-prompt completion starts with
`' \nThe ledger provides a detailed record of depot activities '`. None of the
serve outputs is checked against a reference.

### Exceptions

- **Untested configurations:** tensor parallel degrees other than 8 on Neuron
  (TP 2 and TP 4 run only in the CPU unit tests, on a tiny random-weight
  model), LNC 2 (including an environment that presets
  `NEURON_LOGICAL_NC_CONFIG=2`), Trn3, vLLM Neuron and Neuron SDK versions
  other than 0.32.0.1.3.0 and 2.34, prefix caching, asynchronous scheduling,
  segmented prefill on device (it runs only in the CPU unit tests), non-greedy
  on-device sampling, speculative decoding, and checkpoints other than
  `XiaomiMiMo/MiMo-7B-RL` at the pinned revision.
- **Short prompts only.** Logit accuracy is validated only for the two prompts
  of the integration test (6 and 11 tokens), at batch 1 and 4. Model lengths
  above 2,048 (the checkpoint allows 32,768) are untested, and the 1,447-token
  long-prompt smoke checks only that the request completes.
- **Not implemented:** the MTP layer and MTP speculative decoding, quantized
  weights, the FP8 KV cache, LoRA, `inputs_embeds`, pipeline parallelism and
  multimodal input.
- **Offline example not run as written.** The integration test builds
  `LLM(...)` with the same parallelism, length, prefill and LNC arguments, but
  from a local copy of the pinned revision, with its own registration, the
  logit arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`) and one
  decode batch bucket per case.
- **Own logit packing.** The integration test packs logits with its own
  `_full_vocab_generate_fn` instead of the plugin's
  `create_offline_vllm_generate_fn`, because the model scores 151680 ids and
  the tokenizer has 151643 base tokens. The comparison and the tolerance map
  are the plugin's.
- **No dataset evaluation and no performance figures.**
