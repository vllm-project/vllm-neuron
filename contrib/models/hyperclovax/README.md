# HyperCLOVAX (HyperCLOVAX-SEED-Think-14B)

Serve [HyperCLOVAX-SEED-Think-14B](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Think-14B)
(`HyperCLOVAXForCausalLM`) with vLLM on AWS Trainium through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. It is a dense decoder with 14.7B
parameters: 38 layers, grouped-query attention with 48 query heads and 8 KV
heads (head dimension 128), a SwiGLU MLP and an untied LM head over a
110,592-id vocabulary. Two features differ from Llama: MuP scale factors
(embedding, attention softmax, residual branch and logit multipliers) and
peri-layer normalization (an extra RMSNorm on the output of each attention and
MLP branch, before the residual add). The checkpoint stores FP32 weights; the
implementation computes in BF16. [src/README.md](src/README.md) describes the
implementation, the kernels and the status of each feature.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/hyperclovax
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `HyperCLOVAXForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM has its own
`HyperCLOVAXForCausalLM`; while this folder is installed, the entry point
replaces it (see
[Differences from vLLM's own implementation](#differences-from-vllms-own-implementation)).
`pip uninstall vllm-neuron-contrib-hyperclovax` removes it.

Do not pass `trust_remote_code=True` (or `--trust-remote-code`). The
checkpoint's `auto_map` names `configuration_hyperclovax.py` and
`modeling_hyperclovax.py`, which the checkpoint repository does not contain;
without the flag, vLLM and transformers 5.17 use their built-in HyperCLOVAX
configuration.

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

- `VLLM_ENGINE_READY_TIMEOUT_S=7200` raises vLLM's default 600-second engine
  start-up wait, to leave headroom for the compile of the prefill and decode
  graphs.
- TP 8 puts 6 query heads and 1 KV head on each rank. LNC 1 is the default of
  vLLM Neuron 0.32.0.1.3.0; `"logical_nc_config": 1` sets it explicitly
  because a Kubernetes Neuron device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`, and the key takes precedence over the variable.
- `--max-num-batched-tokens` equals `--max-model-len`, so each prompt
  prefills in one step. A one-step prefill attends only to its own tokens, so
  without segmented prefill the factory refuses a smaller token budget and
  prefix caching (`HyperCLOVAX on Neuron needs segmented prefill ...`).
  Segmented prefill (a `--max-num-batched-tokens` of 512, 1,024, 2,048, 4,096
  or 8,192, smaller than `--max-model-len`) runs only in the CPU unit tests.
- Prefill runs sequence-parallel, so each prefill token bucket must be larger
  than the TP degree and divisible by it; the model raises an error otherwise.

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

The checkpoint's `generation_config.json` sets vLLM's default `max_tokens` to
256 for a request that does not set it.

### Offline inference with the Python API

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

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("HyperCLOVAXForCausalLM", HyperCLOVAXForCausalLM)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). That registration reaches vLLM's
engine-core and worker processes only through the default `fork` start
method; under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a child resolves vLLM's own
class, so install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1`, as the tiny
end-to-end unit test does.

### Differences from vLLM's own implementation

vLLM 0.32.0 has its own `HyperCLOVAXForCausalLM`
(`vllm/model_executor/models/hyperclovax.py`), which the entry point replaces.
This implementation:

- computes in BF16 only, from an FP32 or a BF16 checkpoint, with no
  quantization, LoRA or pipeline-parallel path. The factory rejects other
  checkpoint dtypes, an attention or MLP bias (vLLM's class reads
  `attention_bias` and `mlp_bias`), a RoPE type other than `default` (vLLM's
  class builds any RoPE that `rope_parameters` names) and an activation other
  than SiLU;
- runs the native Neuron route (`VLLM_NEURON_BACKEND=neuron_native`, the
  default of vLLM Neuron 0.32.0.1.3.0) only;
- needs a TP size that divides the 48 query heads, the MLP intermediate size of
  14,336 and the vocabulary of 110,592, and that divides the 8 KV heads or is a
  multiple of 8 (each KV head then repeats on TP / 8 ranks);
- refuses prefix caching and a token budget below the model length unless
  segmented prefill is on, and does not accept `inputs_embeds`.

## Compatibility Matrix

| Instance | Neuron SDK 2.34 (vLLM Neuron 0.32.0.1.3.0) | Neuron SDK 2.33 and earlier |
|---|---|---|
| Trn3 | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 8, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Think-14B> at
  revision `9b74e35d4c7e4ffec489f4171273caca8948a2b9`, the revision that the
  tests and the commands above pin.

The checkpoint is released under the HyperCLOVA X SEED model license
(`license: other`, `license_name: hyperclovax-seed` on the model card), not
under an open-source license. Read the `LICENSE` file of the checkpoint before
you use it.

No other `HyperCLOVAXForCausalLM` checkpoint was run. The factory rejects the
configurations listed under Differences above.

## Testing

The integration test serves the model with the offline `LLM(...)` API at TP 8
and LNC 1 on one node and validates its raw per-token logits against a
HuggingFace reference. It needs 8 NeuronCores. It reads the checkpoint from
`HYPERCLOVAX_CHECKPOINT_PATH`, a local snapshot of the pinned revision (the
directory or its `files/` subdirectory), or downloads that revision (about
59 GB). The HF reference runs on the host CPU in FP32 and then in BF16; the
FP32 weights alone take about 59 GB of host memory.

```bash
hf download naver-hyperclovax/HyperCLOVAX-SEED-Think-14B \
    --revision 9b74e35d4c7e4ffec489f4171273caca8948a2b9 \
    --local-dir /data/HyperCLOVAX-SEED-Think-14B
export HYPERCLOVAX_CHECKPOINT_PATH=/data/HyperCLOVAX-SEED-Think-14B

pytest contrib/models/hyperclovax/test/integration/test_model.py \
    -v -s --timeout=14400
```

`test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]` run batch 1
and batch 4 (each prompt in 4 rows) with a 2,048-token model length and token
budget, so each prompt prefills in one step. For the two short prompts of
`PROMPTS` they compare the logits of 16 generated tokens with an FP32 baseline
and a BF16 pass teacher-forced along the FP32 greedy sequence, using the
template's BF16 tolerance map, and assert `result.passed`.

The test does not need the `pip install`: it registers the factory itself,
and the engine-core and worker processes inherit that registration through
the default `fork` start method (the test fails early under another
`VLLM_WORKER_MULTIPROC_METHOD`). Every contrib folder has a `test_model.py`,
so run one folder per pytest invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hyperclovax/test/unit/ -v --timeout=1800
```

The folder has 58 unit tests. Without `HYPERCLOVAX_CHECKPOINT_PATH`, one of
them skips.

- `test_factory.py` (46 tests, no checkpoint): the registration contract and
  the entry point, the config parse and validation, the checkpoint mappings,
  the scheduling check, the FP32-input O projection of `src/o_proj.py` (torch
  fallback and NKI kernel in the simulator), the TP head split, the prefill KV
  cache writes of -1 padding slots and the uint32 decode write slots.
- `test_checkpoint.py` (4 tests): the config, the 421 weight-index keys and the
  dtype and shape of every tensor of the released checkpoint. Without
  `HYPERCLOVAX_CHECKPOINT_PATH` it reads only the metadata from the hub, and
  the case that reads tensor values skips.
- `test_tiny_hyperclovax_e2e.py` (8 tests, no checkpoint): a 1-layer
  random-weight checkpoint in FP32 and in BF16, with MuP multipliers other
  than 1, through the full vLLM pipeline on CPU (NKI kernels in the simulator)
  at TP 2 and TP 1, plus a 600-token prompt at TP 2 with a 512-token step
  budget (segmented prefill, two steps), each compared with HuggingFace in
  FP32; one more case checks that a 384-token step budget at a model length of
  1,024 stops at model load. The TP 2 cases need about 240 MiB of `/dev/shm`;
  under Docker (default 64 MiB) run with `--shm-size=1g` or `--ipc=host`.

The tests load `src/` through `test/_local_src.py` (by file location, as
`contrib_hyperclovax_src`), so they work without the install and after the
folder is copied out of the repository. `test/conftest.py` puts `test/` on
`sys.path` for that loader and `test/hyperclovax_test_utils.py`, and shuts
down the plugin's worker pool at the end of the session. This folder has no
`test/module/` directory.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint `naver-hyperclovax/HyperCLOVAX-SEED-Think-14B` at revision
`9b74e35d4c7e4ffec489f4171273caca8948a2b9`: a local snapshot through
`HYPERCLOVAX_CHECKPOINT_PATH` for the tests, and the Hub id with `--revision`
for the server. The environment had `NEURON_LOGICAL_NC_CONFIG=2`;
`"logical_nc_config": 1` took precedence, and the test and the server both ran
at LNC 1. Each worker logged 12.00 GiB of HBM per logical NeuronCore and
3.44 GiB of model weights.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, default `neuron_native` route, `HYPERCLOVAX_CHECKPOINT_PATH` set | 58 passed, 0 failed, 0 skipped (100.24 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, batch 1, model length 2,048, token budget 2,048, 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (218.533 s), 2/2 prompts within every `TOL_MAP` bound |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (200.315 s), 2/2 prompts within every `TOL_MAP` bound |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/hyperclovax` | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, a 953-token prompt (a synthetic ledger of 35 trade records and a request for a report), `max_tokens` 1024, `temperature` 0, `ignore_eos` | passed: 953 prompt tokens, 1,024 completion tokens (1,977 of the 2,048 positions), `finish_reason` `length`, 13.0 s |

The integration test ran before the install, through its own registration.
The server ran after it, and its weight loader logged the parameter names of
`src/model.py` (for example `model.layers.0.self_attn.qkv_proj_weight`). The
server's engine start took 399.50 s, 398.41 s of it to compile 5 prefill
buckets (128 to 2,048 tokens) and 3 decode batch sizes (1, 2 and 4).

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0062 at token 4 | 0.0069 at token 1 | 0.0078 at token 9 | 0.0081 at token 4 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0071 at token 0 | 0.0082 at token 14 | 0.0109 at token 0 | 0.0109 at token 0 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0062 at token 4 | 0.0069 at token 1 | 0.0078 at token 9 | 0.0081 at token 4 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0071 at token 0 | 0.0082 at token 14 | 0.0109 at token 0 | 0.0109 at token 0 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token is the generated token (0 is the
first). The per-row maxima are the same in all 4 rows of `[4-2048]` and equal
those of `[1-2048]`. Both cases pass on the per-prompt check.

Aggregate σ-ratio 0.9312 ≤ 1.0 in both cases. `agg_bc` FAIL in both: the
cross-prompt Bhattacharyya coefficient is below 0.99 at 7 of the 16 generated
tokens (lowest 0.9207, token 4). `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are
2/2 in both cases. The test asserts only `result.passed`.

Error against the FP32 reference (max over the 16 generated tokens of batch
row 0; `[1-2048]` and `[4-2048]` give the same values):

| Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|
| 1/2 | 0.0079 | 0.0067 | 0.85x | 0.0138 | 0.0134 | 0.97x |
| 2/2 | 0.0083 | 0.0086 | 1.04x | 0.0407 | 0.0377 | 0.93x |

Token by token, the largest ratios are 1.35x in L-inf and 1.94x in L2 (both
prompt 2, token 14). Of the informational checks, `pp_tok_l2_1.5x` is 0/2
(prompt 1 reaches 1.67x at token 8) and `agg_l2_1.2x` and `agg_l2_1.5x` fail;
`pp_tok_linf_1.5x`, `pp_tok_linf_2.0x`, `pp_tok_l2_2.0x`, `agg_linf_1.2x` and
`agg_linf_1.5x` pass.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. One more
request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. The capital of Germany is Berlin. The capital of Jap'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 0: \n        return "Invalid input. Please ente'` |

The long-prompt completion starts
`' The ledger contains records from various depots across the '`; that smoke
checks only the token counts and the finish reason.

### Exceptions

- TP sizes other than 8 on Neuron (TP 1 and TP 2 run only in the CPU unit
  tests, with a tiny model), LNC 2, more than one node, Trn3, and vLLM Neuron
  versions other than 0.32.0.1.3.0 are untested.
- Logit accuracy is validated only for the first 16 generated tokens of the
  two short prompts (sequences of at most 27 tokens), at batch 1 and 4. The
  long-prompt completion is not compared with a reference. Model lengths
  other than 2,048 (the checkpoint allows 131,072) are untested.
- Segmented prefill runs only in the CPU unit tests; without it the factory
  refuses chunked prefill and prefix caching.
- Not supported: quantization, LoRA, pipeline parallelism and `inputs_embeds`.
  Untested: the FP8 KV cache, prefix caching, speculative decoding, data
  parallelism and non-greedy on-device sampling.
- The logit test runs with `async_scheduling=False`, which logit validation
  needs; only the serve smokes ran with vLLM's default asynchronous
  scheduling.
- `/v1/chat/completions` and the checkpoint's chat template, and dataset
  evaluation (for example GSM8K or MMLU), are untested.
- The offline `LLM(...)` example was not run as written; the integration test
  builds an equivalent engine from a local copy of the pinned revision, with
  its own registration, the logit-capture arguments and one decode batch
  bucket per case.
- Other HyperCLOVAX checkpoints are untested.
