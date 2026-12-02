# HyperCLOVAX (HyperCLOVAX-SEED-Think-14B)

This folder serves the HyperCLOVAX text model
`naver-hyperclovax/HyperCLOVAX-SEED-Think-14B` (whose `config.json` declares
`HyperCLOVAXForCausalLM`) with vLLM on AWS Trainium through the `vllm-neuron`
plugin. It is a dense decoder with 14.7B parameters: 38 layers, grouped-query
attention with 48 query heads and 8 KV heads (head dimension 128), a SwiGLU
MLP, an untied LM head over a 110,592-id vocabulary, and two
HyperCLOVAX-specific features: MuP scale factors (embedding, attention softmax,
residual branch and logit multipliers) and peri-layer normalization (an extra
RMSNorm on the output of each attention and MLP branch, before the residual
add). The checkpoint stores FP32 weights; the implementation computes in BF16.
The implementation is in `src/`, and [src/README.md](src/README.md) describes
the architecture and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/hyperclovax
```

The install adds a `vllm.general_plugins` entry point (option 3 in
[contrib/README.md](../../README.md)) that registers `HyperCLOVAXForCausalLM`
in every vLLM process, so `vllm serve`, `LLM(...)` and tensor parallelism find
it with no other setup. vLLM maps this architecture name to its own
implementation, and the entry point replaces that mapping while the package is
installed; see [Differences from vLLM's own implementation](#differences-from-vllms-own-implementation).
`pip uninstall vllm-neuron-contrib-hyperclovax` removes it.

The tested setup is TP 8 on one `trn2.48xlarge` at LNC 1, the default of vLLM
Neuron 0.32.0.1.3.0. TP 8 then uses 8 of the 128 logical NeuronCores of the
instance (8 physical NeuronCores), with 12 GiB of HBM per rank. The BF16
weights take about 3.7 GB per rank (14.7B parameters, 29.5 GB in BF16); in
the device run each worker logged 3.44 GiB of model weights.

### Serve with the OpenAI-compatible server

```bash
VLLM_ENGINE_READY_TIMEOUT_S=7200 vllm serve naver-hyperclovax/HyperCLOVAX-SEED-Think-14B \
    --revision 9b74e35d4c7e4ffec489f4171273caca8948a2b9 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1}'
```

- `--dtype bfloat16` keeps vLLM's model dtype equal to the BF16 compute dtype
  of this implementation (the loader casts each FP32 weight to BF16). The
  tests run with it.
- `--max-model-len 2048` and `--max-num-batched-tokens 2048` are the model
  length and the token budget of one step of the integration test. With a
  token budget of at least `--max-model-len`, each prompt prefills in one
  step. A prefill step without segmented prefill attends only to its own
  tokens, so the factory refuses a token budget below the model length (and
  prefix caching) when segmented prefill is off, with an error that starts
  with `HyperCLOVAX on Neuron needs segmented prefill`. Segmented prefill
  (`--max-num-batched-tokens` of 512, 1,024, 2,048, 4,096 or 8,192, smaller
  than `--max-model-len`) runs only in the CPU unit tests, not on Neuron.
- `--no-enable-prefix-caching`: prefix caching is not tested with this model.
- `VLLM_ENGINE_READY_TIMEOUT_S=7200`: the engine compiles the prefill and
  decode graphs of the 14B model before it reports ready. In the device run
  of the validation report that took 398 s (5 prefill buckets and 3 decode
  batch sizes), within vLLM's default 600-second engine start-up wait; the
  variable raises that wait to leave headroom for a slower compile.
- `--additional-config '{"logical_nc_config": 1}'` sets the tested LNC 1. It
  is also the default of vLLM Neuron 0.32.0.1.3.0 when
  `NEURON_LOGICAL_NC_CONFIG` is unset, but on Kubernetes the Neuron device
  plugin sets that variable, to 2 on Trn2 unless the node is configured for
  LNC 1. `logical_nc_config` wins over the variable (see
  `docs/design/vllm/additional-config.md`); the device run of the validation
  report had `NEURON_LOGICAL_NC_CONFIG=2` and ran at LNC 1.
- `config.json` allows 131,072 positions, so a longer `--max-model-len` needs
  no `VLLM_ALLOW_LONG_MAX_MODEL_LEN`. Model lengths above 2,048 are untested.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "naver-hyperclovax/HyperCLOVAX-SEED-Think-14B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

With the folder installed as above, the offline API needs no registration
call:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="naver-hyperclovax/HyperCLOVAX-SEED-Think-14B",
    revision="9b74e35d4c7e4ffec489f4171273caca8948a2b9",
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    additional_config={"logical_nc_config": 1},
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

If you do not install the folder, copy `src/` into your application as an
importable package and register the factory before you construct
`LLM(...)` (option 1 in [contrib/README.md](../../README.md)):

```python
from vllm import ModelRegistry

# Your copy of contrib/models/hyperclovax/src/, under whatever name you gave it.
from your_package.factory import HyperCLOVAXForCausalLM

ModelRegistry.register_model("HyperCLOVAXForCausalLM", HyperCLOVAXForCausalLM)
```

That registration reaches vLLM's engine-core and worker processes only because
the offline path starts them with the `fork` start method (vLLM's default). Do
not set `VLLM_WORKER_MULTIPROC_METHOD=spawn` with it: a spawned child never
runs the call and resolves vLLM's own `HyperCLOVAXForCausalLM` instead. The
installed entry point has no such limit.

The checkpoint's `config.json` has an `auto_map` that names
`configuration_hyperclovax.py` and `modeling_hyperclovax.py`, two files that
the checkpoint repository does not contain. Do not pass
`trust_remote_code=True` (or `--trust-remote-code`): without it, vLLM and
transformers 5.17 use their built-in HyperCLOVAX configuration.

Prefill runs sequence-parallel, so each prefill token bucket must be larger
than the TP degree and divisible by it; the model raises an error otherwise.
The 2,048-token bucket of the integration test is.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`; the tiny end-to-end unit test does exactly that.

### Differences from vLLM's own implementation

vLLM 0.32.0 has its own `HyperCLOVAXForCausalLM`
(`vllm/model_executor/models/hyperclovax.py`), which the installed entry point
replaces. Against that class, this implementation differs in these ways:

- It computes in BF16 only, from an FP32 or a BF16 checkpoint, and has no
  quantization path. The factory rejects other checkpoint dtypes, an attention
  or MLP bias (vLLM's class reads `attention_bias` and `mlp_bias`), a RoPE
  type other than `default` (vLLM's class builds any RoPE that
  `rope_parameters` names), and an activation other than SiLU.
- It supports neither LoRA nor pipeline parallelism (vLLM's class declares
  both).
- It runs the native Neuron route (`VLLM_NEURON_BACKEND=neuron_native`, the
  default of vLLM Neuron 0.32.0.1.3.0) only.
- The TP size must divide the 48 query heads, the MLP intermediate size of
  14,336 and the vocabulary of 110,592, and it must divide the 8 KV heads or
  be a multiple of 8 (each KV head then repeats on TP / 8 ranks).
- It refuses prefix caching, and a token budget below the model length,
  unless segmented prefill is on (see the serve flags above).
- It does not accept `inputs_embeds`.

## Compatibility Matrix

| Instance | Neuron SDK 2.34 (vLLM Neuron 0.32.0.1.3.0) | Neuron SDK 2.33 and earlier |
|---|---|---|
| Trn3 | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 8, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Think-14B>. The
  tests pin revision `9b74e35d4c7e4ffec489f4171273caca8948a2b9`.

The checkpoint is released under the HyperCLOVA X SEED model license
(`license: other`, `license_name: hyperclovax-seed` on the model card), not
under an open-source license. Read the `LICENSE` file of the checkpoint before
you use it.

No other `HyperCLOVAXForCausalLM` checkpoint was run. The factory rejects a
checkpoint with an attention or MLP bias, a RoPE type other than `default`, an
activation other than SiLU, or a dtype other than FP32 or BF16.

## Testing

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_hyperclovax_src`, so the tests work without the folder being
installed and after it is copied out of the repository. `test/conftest.py`
puts `test/` on `sys.path` for `_local_src.py` and the shared helper
`hyperclovax_test_utils.py` (checkpoint resolution), and shuts down the
plugin's worker pool at the end of the session. Every contrib folder has a
`test_model.py`, so run one folder per pytest invocation, or pass
`--import-mode=importlib`.

Tests that need the real checkpoint read it from `HYPERCLOVAX_CHECKPOINT_PATH`,
a local snapshot of the pinned revision (the directory or its `files/`
subdirectory):

```bash
hf download naver-hyperclovax/HyperCLOVAX-SEED-Think-14B \
    --revision 9b74e35d4c7e4ffec489f4171273caca8948a2b9 \
    --local-dir /data/HyperCLOVAX-SEED-Think-14B
export HYPERCLOVAX_CHECKPOINT_PATH=/data/HyperCLOVAX-SEED-Think-14B
```

The integration test serves the model with the offline `LLM(...)` API on one
node at TP 8 and LNC 1, and validates its raw per-token logits for 16
generated tokens against a HuggingFace reference (an FP32 baseline plus a
BF16 pass teacher-forced along the FP32 greedy sequence). It has two cases:

| Case | Prompts | Model length | Token budget of one step | Prefill |
|---|---|---|---|---|
| `test_model_accuracy[1-2048]` | the 2 short prompts of `PROMPTS` | 2,048 | 2,048 | one step |
| `test_model_accuracy[4-2048]` | the same, each in 4 batch rows | 2,048 | 2,048 | one step |

Each case asserts only `result.passed` of `multi_prompt_logit_validation`,
which holds when every prompt passes the two-way check against the BF16
reference (every top-K logit error within its `TOL_MAP` bound and no argmax
divergence beyond 1 BF16 ULP), or when an aggregate check passes (the sigma
ratio at most 1.0, or the Bhattacharyya check `agg_bc`). Both cases passed
on the two-way check; see the validation report.

Without `HYPERCLOVAX_CHECKPOINT_PATH` the test downloads the pinned revision
(about 59 GB). The HF reference runs on the host CPU, first in FP32 and then
in BF16; the FP32 weights alone take about 59 GB of host memory.

```bash
pytest contrib/models/hyperclovax/test/integration/test_model.py \
    -v -s --timeout=14400
```

### Unit tests (CPU mode)

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hyperclovax/test/unit/ -v --timeout=1800
```

The folder has 58 unit tests. Without `HYPERCLOVAX_CHECKPOINT_PATH`, one of
them skips.

- `test_factory.py` (no checkpoint, 46 tests): the registration contract (the
  factory that `src/` exports passes vLLM's model-protocol checks, and the
  `pyproject.toml` entry point registers it), the config validation and parse,
  the checkpoint mappings, the scheduling check (a token budget below the
  model length or prefix caching without segmented prefill, and a segmented
  prefill bucket that is not a multiple of 128, are refused), the O projection
  of `src/o_proj.py` (its FP32-input torch fallback, and the NKI kernel in the
  CPU simulator on the same input), the TP split of the Q and KV heads, the KV
  cache writes of both prefill paths with -1 padding slots, and the uint32 KV
  cache write slots of the decode path.
- `test_checkpoint.py` (4 tests): the config, the 421 weight-index keys and the
  dtype and shape of every tensor of the released checkpoint. Without
  `HYPERCLOVAX_CHECKPOINT_PATH` it downloads only `config.json` and
  `model.safetensors.index.json` and reads the safetensors headers from the
  hub; the one case that reads tensor values skips.
- `test_tiny_hyperclovax_e2e.py` (no checkpoint, no hardware, 8 tests): writes
  a 1-layer random-weight checkpoint in FP32 and in BF16, with MuP multipliers
  other than 1 and distinct post-norm weights, and runs the full vLLM pipeline
  on CPU (NKI kernels in the simulator) at TP 2 and TP 1, plus a 600-token
  prompt at TP 2 with a 512-token step budget (segmented prefill, two steps).
  Each run compares the logits of the first generated token with the
  HuggingFace model in FP32; the segmented run also checks that its logits are
  much closer to that reference than a pass over the second step's tokens
  alone. One more case checks that a 384-token step budget at a model length
  of 1,024 (segmented prefill off) stops at model load. Each case runs in its
  own spawned process. The TP 2 cases start vLLM's multiprocess executor,
  whose message queues need about 240 MiB of `/dev/shm`; in a container, run
  with `--shm-size=1g` (Docker's default is 64 MiB) or `--ipc=host`.

### Optional: module tests

This folder ships no module tests. The tiny end-to-end unit test runs the
decoder on CPU, and the integration test runs the assembled model on Neuron.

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

Checkpoint: [naver-hyperclovax/HyperCLOVAX-SEED-Think-14B](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Think-14B)
at revision `9b74e35d4c7e4ffec489f4171273caca8948a2b9`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `HYPERCLOVAX_CHECKPOINT_PATH`; the server loaded the same
revision by its Hub id with `--revision`.

The environment of the run had `NEURON_LOGICAL_NC_CONFIG=2`. The test and the
server both logged `NEURON_LOGICAL_NC_CONFIG is 2, but
additional_config.logical_nc_config is 1. The LNC degree is 1.` and ran at LNC
1, from the `logical_nc_config` key. Each worker logged 12.00 GiB of HBM per
logical NeuronCore and 3.44 GiB of model weights. TP 8 uses 8 of the 128
logical NeuronCores of the instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (the default `neuron_native` route), with `HYPERCLOVAX_CHECKPOINT_PATH` set | 58 passed, 0 failed, 0 skipped (100.24 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, token budget 2,048 (each prompt prefills in one step), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (218.533 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. The aggregate σ-ratio 0.9312 ≤ 1.0 also passes; `agg_bc` FAIL |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (200.315 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. The aggregate σ-ratio 0.9312 ≤ 1.0 also passes; `agg_bc` FAIL |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/hyperclovax` (the plugin entry point registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 953-token prompt (a synthetic ledger of 35 trade records and a request for a report), `max_tokens` 1024, `temperature` 0, `ignore_eos` | passed: 953 prompt tokens, 1,024 completion tokens (1,977 of the 2,048 positions), `finish_reason` `length`, 13.0 s |

The integration test took 419.75 s for both cases, including the HuggingFace
reference (computed once, in 42.61 s, then read from the cache) and the graph
compilation of each case. It ran before the folder was installed, so it
reached the model through its own in-process registration. The server ran
after the install; its weight loader logged the parameter names of
`src/model.py` (for example `model.layers.0.self_attn.qkv_proj_weight`), and
its engine logged `init engine (profile, create kv cache, warmup model) took
399.50 s (compilation: 398.41 s)` for 5 prefill buckets (128 to 2,048 tokens)
and 3 decode batch sizes (1, 2 and 4).

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`' The ledger contains records from various depots across the '`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0062 at token 4 | 0.0069 at token 1 | 0.0078 at token 9 | 0.0081 at token 4 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0071 at token 0 | 0.0082 at token 14 | 0.0109 at token 0 | 0.0109 at token 0 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0062 at token 4 | 0.0069 at token 1 | 0.0078 at token 9 | 0.0081 at token 4 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0071 at token 0 | 0.0082 at token 14 | 0.0109 at token 0 | 0.0109 at token 0 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed: 16 per prompt in
`[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in `[4-2048]`. In
`[4-2048]` the per-row maxima are the same in all 4 rows, and every value
that the log prints for `[4-2048]` equals the one for `[1-2048]`. Before it
compares, the validator removes a constant shift from the logits; the largest
shift was 0.120395 (prompt 1) and 0.085129 (prompt 2) in both cases. The
FP32 reference continues the prompts with
`' blue because of a process called Rayleigh scattering. This phenomenon occurs when sunlight hits'`
and `' Johannes Gutenberg invented the movable type printing press in the 15th century. This'`.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio is 0.9312 (≤ 1.0) in both
cases, so the aggregate criterion passes as well. `agg_bc` is FAIL in both:
the cross-prompt Bhattacharyya coefficient is below 0.99 at generated tokens
1 (0.9644), 3 (0.9609), 4 (0.9207), 5 (0.9812), 8 (0.9794), 11 (0.9734) and
14 (0.9701). The test asserts only `result.passed`; the per-prompt FP32
checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which the log prints for
information, are 2/2 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0079 | 0.0067 | 0.85x | 0.0138 | 0.0134 | 0.97x |
| `[1-2048]` | 2/2 | 0.0083 | 0.0086 | 1.04x | 0.0407 | 0.0377 | 0.93x |
| `[4-2048]` | 1/2 | 0.0079 | 0.0067 | 0.85x | 0.0138 | 0.0134 | 0.97x |
| `[4-2048]` | 2/2 | 0.0083 | 0.0086 | 1.04x | 0.0407 | 0.0377 | 0.93x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.04x.

Token by token, the largest L-inf ratio is 1.35x (prompt 2, token 14) and the
largest L2 ratio is 1.94x (prompt 2, token 14), in both cases. The per-token
checks that the log prints for information are `pp_tok_linf_1.5x` 2/2,
`pp_tok_l2_1.5x` 0/2 (prompt 1 reaches 1.67x at token 8, prompt 2 1.94x at
token 14), and `pp_tok_linf_2.0x` and `pp_tok_l2_2.0x` 2/2; the cross-prompt
`agg_linf_1.2x` and `agg_linf_1.5x` pass, and `agg_l2_1.2x` and
`agg_l2_1.5x` fail (1.67x at token 8). These values are the same in both
cases. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of Germany is Berlin. The capital of Jap'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 0: \n        return "Invalid input. Please ente'` |

The server logged that the checkpoint's `generation_config.json` overrides
vLLM's default sampling parameters with `{'max_tokens': 256}`; every smoke
request set `max_tokens`.

### Exceptions

Not tested or not supported:

- TP sizes other than 8 on Neuron (TP 1 and TP 2 run only in the CPU unit
  tests, with a tiny model), LNC 2, more than one node, Trn3, and vLLM
  Neuron versions other than 0.32.0.1.3.0.
- Logit accuracy beyond the first 16 generated tokens of the two short
  prompts (sequences of at most 27 tokens), model lengths other than 2,048,
  and batch sizes other than 1 and 4 in the logit test. The 1,024-token
  completion of the long-prompt smoke is not checked against a reference.
  Model lengths above 2,048 tokens (the checkpoint allows 131,072) are
  untested.
- Chunked prefill and segmented prefill on Neuron (segmented prefill runs
  only in the CPU unit tests; the factory refuses a token budget below the
  model length without it), prefix caching, the FP8 KV cache, quantization,
  LoRA, speculative decoding, and pipeline or data parallelism.
- Non-greedy on-device sampling.
- Asynchronous scheduling with a reference comparison. The logit test runs
  with `async_scheduling=False`, which logit validation needs; only the serve
  smokes ran with vLLM's default asynchronous scheduling (the engine logged
  `NeuronAsyncScheduler`).
- `/v1/chat/completions` and the checkpoint's chat template; the serve smoke
  used `/v1/completions` only.
- The offline `LLM(...)` example under Usage was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill, dtype and LNC arguments, but from a local copy of the pinned
  revision, with its own registration, the logit arguments
  (`max_logprobs=-1`, `logprobs_mode="raw_logits"`) and one decode batch
  bucket per case.
- Dataset evaluation (for example GSM8K or MMLU).
- Other HyperCLOVAX checkpoints.
