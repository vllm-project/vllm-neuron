# GritLM (GritLM-7B, Text)

Serve [GritLM-7B](https://huggingface.co/GritLM/GritLM-7B), a Mistral-7B
decoder fine-tuned for text generation and embedding, for **text generation**
with vLLM on AWS Trainium2 through the `vllm-neuron` plugin, in BF16 with
tensor parallelism. The checkpoint is
[`parasail-ai/GritLM-7B-vllm`](https://huggingface.co/parasail-ai/GritLM-7B-vllm)
(architecture string `GritLM`, `model_type: mistral`, Apache-2.0). GritLM-7B
has the Llama decoder layout and weight names, so `src/` is adapted from the
BF16 path of the plugin's Llama3 model; [src/README.md](src/README.md)
describes the architecture and the per-feature status.

The implementation runs full causal attention, which equals the checkpoint's
4096-token sliding window up to 4096 tokens, so the factory refuses a
`--max-model-len` above 4096. It also refuses `--runner pooling`: the GritLM
embedding mode is not implemented.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/gritlm
```

The install adds a `vllm.general_plugins` entry point (`gritlm_neuron`,
Option 3 in [contrib/README.md](../../README.md)) that registers `GritLM` in
every vLLM process, so `vllm serve` and `LLM(...)` need no other setup.
vLLM 0.32.0 ships no `GritLM` class (it lists the architecture as supported
only up to vLLM 0.28.0), so the install replaces none, and `--runner auto`
resolves to `generate`. `--trust-remote-code` is not needed: vLLM builds the
Neuron class from `src/`. `pip uninstall vllm-neuron-contrib-gritlm` removes
the registration.

### Serve with the OpenAI-compatible server

This is the batch-4 configuration of the integration test. `--host 127.0.0.1`
keeps the server local to the host; it listens on port 8000.

```bash
export VLLM_NEURON_BACKEND=neuron_native

vllm serve parasail-ai/GritLM-7B-vllm \
    --host 127.0.0.1 \
    --revision d6ec7afefec5032020b47db967a86e556312c957 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [4096], "num_seqs_buckets": [4]}}'
```

`"logical_nc_config": 1` is the vLLM Neuron 0.32.0.1.3.0 default, set
explicitly: a rank has 12 GiB of HBM at LNC 1, and the BF16 weights are about
14.5 GB, about 1.8 GB per rank at TP 8. `--max-num-batched-tokens` equals
`--max-model-len`, so every prompt prefills in one step. `"all_greedy": true`
makes on-device sampling greedy for every request, and the two bucket lists
compile one prefill graph and one decode graph.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "parasail-ai/GritLM-7B-vllm",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="parasail-ai/GritLM-7B-vllm",
    revision="d6ec7afefec5032020b47db967a86e556312c957",
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=4096,
    max_num_batched_tokens=4096,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [4096],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, call
`ModelRegistry.register_model("GritLM", GritLMForCausalLM)` with the factory
from your copy of `src/` before you construct `LLM(...)` (Option 1 in
[contrib/README.md](../../README.md)). That reaches vLLM's worker processes
only through the default `fork` start method; `vllm serve` sets
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, so it needs the install.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`; `test/unit/test_tiny_gritlm_e2e.py` shows a complete
CPU-mode configuration.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2 (trn2.48xlarge)   | Working (TP 8, LNC 1)           | Not tested       |

## Example Checkpoints

- <https://huggingface.co/parasail-ai/GritLM-7B-vllm>, the checkpoint the
  tests run. They pin revision `d6ec7afefec5032020b47db967a86e556312c957`.

Other `GritLM` checkpoints are untested. `src/config.py` rejects attention or
MLP biases, a RoPE type other than `default`, an activation other than SiLU, a
quantized checkpoint and a dtype other than bfloat16. The factory also rejects
a `max_model_len` above the checkpoint's `sliding_window`, `--runner pooling`,
a TP size that does not split the attention heads, and
`max_num_batched_tokens` below `max_model_len` unless segmented prefill is on
(`kv_segment_size_buckets`).

## Testing

The integration test runs the serve configuration above (TP 8, LNC 1, one
node) through the offline `LLM(...)` API, with `max_num_seqs` equal to the
batch size, at batch 1 and 4: cases `[1-4096]` and `[4-4096]`. It compares the raw logits of 16 generated
tokens for each of two short prompts with a HuggingFace FP32 baseline and a
BF16 teacher-forced pass, using the template tolerance map. It asserts
`result.passed` (every prompt passes the two-way check, or the aggregate
σ-ratio is at most 1.0, or the aggregate Bhattacharyya check passes), then
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every prompt: the largest Neuron
error against FP32 is below 1.5 times the largest CPU BF16 error. Both cases
pass `result.passed` on the aggregate σ-ratio, because prompt 2 is over K5 and
K50 at one token.

```bash
GRITLM_CHECKPOINT_PATH=/path/to/GritLM-7B-vllm \
    VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/gritlm/test/integration/test_model.py \
    -v -s --timeout=7200
```

Without `GRITLM_CHECKPOINT_PATH` (a local copy of the pinned revision) the test
downloads that revision, about 15 GB. The checkpoint's remote code targets
transformers 4.37, so the reference is the built-in transformers
`MistralForCausalLM` on the same weights. A first run computes the references
on the host CPU (the FP32 model needs about 29 GB of host memory) and compiles
the TP 8 graphs; the test raises the engine-ready, compilation and
model-execution timeouts unless they are set.

The test registers the factory itself, so it does not need the `pip install`.
Leave `VLLM_WORKER_MULTIPROC_METHOD` unset or set to `fork`; the test fails
early with another start method. Run one model folder per pytest invocation
(every contrib folder has a `test_model.py`), or pass
`--import-mode=importlib`.

### Unit tests

The unit tests need no Neuron hardware and no checkpoint download. They read
the pinned `config.json` from `test/gritlm_test_utils.py` and build tiny
random-weight checkpoints in a temporary directory:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/gritlm/test/unit/ -v -s --timeout=3600
```

- `test_gritlm_config.py`: the registration contract, the plugin entry point,
  vLLM's resolution of the pinned config, the config parse and rejected
  options, the factory's engine checks and the pinned revision.
- `test_gritlm_weights.py`: checkpoint key coverage, TP 8 parameter shapes and
  KV spec, and the TP 8 weight shards of ranks 0, 3 and 7.
- `test_gritlm_kv_write.py`: the prefill KV write sends pad slots to the null
  block.
- `test_tiny_gritlm_e2e.py`: the whole vLLM pipeline on a random-weight
  2-layer checkpoint against the HF `MistralForCausalLM`, at TP 2 (the
  per-rank head layout of the real model at TP 8) and TP 1, with single-step
  prefill and with segmented prefill of a 600-token prompt in two chunks. The
  TP 2 cases skip with less than 256 MiB free in `/dev/shm`; start a container
  with `--shm-size` or `--ipc=host`.

The tests reach `src/` through `test/_local_src.py`, which loads it by file
location under the module name `contrib_gritlm_src`, so the folder keeps
working when it is copied into an application. `test/gritlm_test_utils.py`
holds the shared checkpoint, reference and stub helpers; `test/conftest.py`
puts `test/` on `sys.path` and shuts down the plugin's `MPExecutor` worker
pool at the end of the session. There are no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Also in the image: `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0. The checkpoint was the
pinned revision, read from a local snapshot by the integration test and by
Hub id with `--revision` by the server. Both ran with
`VLLM_NEURON_BACKEND=neuron_native` and `NEURON_LOGICAL_NC_CONFIG=1`. Every
worker logged `Neuron HBM: 1.69 GiB used, 10.31 GiB free (trn2, LNC 1)`, and
each engine had a KV cache of 217,024 tokens.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` | 35 passed, 0 failed, 0 skipped (42.46 s) |
| `test_model_accuracy[1-4096]` | TP 8, LNC 1, batch 1, model length 4,096, single-step prefill, 2 prompts (7 and 12 tokens with BOS) × 16 greedy tokens | PASSED (95.083 s) |
| `test_model_accuracy[4-4096]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (113.774 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/gritlm` | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, a 2,993-token prompt, `max_tokens` 1024, `temperature` 0, `ignore_eos` | passed: 1,024 completion tokens (4,017 of the 4,096 positions), `finish_reason` `length`, 16.6 s |

The integration test took 209.74 s for both cases, including graph
compilation and warmup (59.89 s and 50.42 s); the HuggingFace reference logits
came from the golden cache. The long-prompt smoke checks only the token counts
and the finish reason.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2, `The color of the sky is` | PASSED | 0.0052 at token 14 | 0.0053 at token 14 | 0.0054 at token 6 | 0.0090 at token 6 | 0.0000 |
| `[1-4096]` | 2/2, `A short summary of the history of the printing press:` | FAILED | 0.0599 (> 0.03) at token 1 | 0.0599 (> 0.05) at token 1 | 0.0599 at token 1 | 0.0408 at token 1 | 0.0000 |
| `[4-4096]` | 1/2 | PASSED | 0.0052 at token 14 | 0.0053 at token 14 | 0.0054 at token 6 | 0.0090 at token 6 | 0.0000 |
| `[4-4096]` | 2/2 | FAILED | 0.0599 (> 0.03) at token 1 | 0.0599 (> 0.05) at token 1 | 0.0599 at token 1 | 0.0408 at token 1 | 0.0000 |

Neuron against the CPU BF16 reference after the validator's constant-shift
removal (largest shift 0.010492 for prompt 1, 0.061566 for prompt 2); token 0
is the first generated token, and all 4 rows of `[4-4096]` give the same
result.

Prompt 2 is over K5 and K50 at generated token 1 only, the second newline of
the FP32 greedy continuation. At that token the CPU BF16 reference is farther
from FP32 than Neuron is (L-inf 0.1336 against 0.0874, L2 0.2645 against
0.2202). Both cases therefore pass `result.passed` on the aggregate σ-ratio
0.8566 ≤ 1.0 (`agg_bc` FAIL), and the asserted `pp_max_linf_1.5x` and
`pp_max_l2_1.5x` are 2/2 in both.

Error against the FP32 reference, max over the 16 generated tokens, identical
in both cases (`[4-4096]`: batch row 0):

| Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|
| 1/2 | 0.0217 (token 3) | 0.0179 (token 6) | 0.82x | 0.0058 (token 14) | 0.0069 (token 6) | 1.19x |
| 2/2 | 0.1336 (token 1) | 0.0874 (token 1) | 0.65x | 0.2645 (token 1) | 0.2202 (token 1) | 0.83x |

Token by token, the largest ratio is 1.96x (L-inf) and 1.27x (L2), both at
prompt 1, token 6. Informational checks, both cases:
`pp_max_linf_2.0x`, `pp_max_l2_2.0x`, `pp_tok_linf_2.0x`, `pp_tok_l2_1.5x`
and `pp_tok_l2_2.0x` 2/2, `pp_static_0.03` and `pp_static_0.05` 1/2,
`pp_tok_linf_1.5x` 0/2, `agg_l2_1.5x` PASS; `agg_l2_1.2x`, `agg_linf_1.2x` and
`agg_linf_1.5x` FAIL.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
one request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output.

| Prompt | First 60 characters of the output |
|---|---|
| `The capital of France is` | `' a city that is known for its rich history, beautiful archit'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 1:\n        return n\n    else:\n        return fi'` |

### Exceptions

- **Context limit.** The factory refuses contexts beyond 4,096 tokens (the
  checkpoint has 32768 positions): sliding-window attention is not implemented.
- **Not implemented:** embedding mode (`--runner pooling`) and LoRA.
- **Logit accuracy beyond the test prompts.** The logit test covers two short
  prompts with 16 generated tokens at batch 1 and 4; longer sequences up to
  4,096 positions are untested for accuracy, and the serve outputs are not
  checked against a reference.
- **Chunked and segmented prefill** run in the CPU tests only; every device
  run prefills each prompt in one step.
- **Not run:** TP sizes other than 8 on device (TP 1 and 2 run in the CPU
  tests), LNC 2, more than one node, an environment that presets
  `NEURON_LOGICAL_NC_CONFIG` to 2, the offline `LLM(...)` example as written,
  chat completions, other checkpoints, quantization, the FP8 KV cache, prefix
  caching, data and context parallelism, speculative decoding, non-greedy
  on-device sampling, dataset evaluation, performance measurement, Trn3, and
  any vLLM Neuron version other than 0.32.0.1.3.0.
