# Contrib Model: Falcon-40B (Text)

[Falcon-40B](https://huggingface.co/tiiuae/falcon-40b) is a 40B parameter
dense decoder-only model with the Falcon "new decoder architecture": 60
layers, hidden size 8,192, grouped-query attention with 128 query heads and 8
KV heads of size 64, attention and MLP in parallel with a LayerNorm (with
bias) for each branch, a non-gated GELU MLP of size 32,768, default RoPE
(theta 10,000), no linear bias, and a 65,024-entry vocabulary with the LM head
tied to the token embeddings.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. See [src/README.md](src/README.md)
for the architecture, the kernels and the feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/falcon
```

The install adds a `vllm.general_plugins` entry point that registers
`FalconForCausalLM` in every vLLM process (front end, engine core and each
Neuron worker), so `vllm serve` and `LLM(...)` find it with no other setup.
vLLM ships its own `FalconForCausalLM`; the install replaces vLLM's class for
that architecture while the folder is installed, and
`pip uninstall vllm-neuron-contrib-falcon` removes the replacement. vLLM's
class also serves the other Falcon layouts (for example the multi-query
layout of Falcon-7B and ALiBi checkpoints); this folder serves only the new
decoder architecture and refuses the others (see Example Checkpoints).

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 32 at LNC 1 on one `trn2.48xlarge` (32 of
its 128 logical NeuronCores), a 2048-token model length, up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 \
vllm serve tiiuae/falcon-40b \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 05ab2ee8d6b593bdbab17d728de5c028a7a94d83 \
    --tensor-parallel-size 32 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the checkpoint. vLLM reads the config and the tokenizer at
  that revision, and `load_weights` in `src/model.py` downloads and loads the
  safetensors files of the same revision.
- `"logical_nc_config": 1` sets the LNC degree of the server to 1, the
  vLLM Neuron 0.32 default, whatever `NEURON_LOGICAL_NC_CONFIG` the
  environment holds. At LNC 1 a rank has 12 GiB of HBM; at TP 32 the workers
  log 2.53 GiB of model weights per rank (see the validation report).
- `--max-model-len 2048` is `max_position_embeddings` of the checkpoint. The
  logit test checks short prompts only; longer prompts are untested for
  accuracy (see Exceptions). `--max-num-batched-tokens` equals the model
  length, so every prompt is prefilled in one
  step on the full-prefill path, and vLLM Neuron leaves segmented prefill off.
  The factory refuses a smaller `--max-num-batched-tokens` for which vLLM
  Neuron keeps segmented prefill off, because full prefill does not attend to
  the tokens of the earlier prefill steps.
- `--no-enable-prefix-caching` is required: prefix caching needs segmented
  prefill, and the vLLM Neuron model runner refuses to start with prefix
  caching on and segmented prefill off.
- `num_batched_tokens_buckets` and `num_seqs_buckets` compile one prefill
  graph (2048 tokens; shorter prompts are padded to it) and one decode graph
  (batch 4). Prefill is sequence-parallel, so the prefill bucket must be larger
  than the TP degree and a multiple of it.
- `all_greedy` selects greedy on-device sampling, which the tests use.
  Sampled decoding (temperature above 0) is not validated.
- The commands in this README set `VLLM_ENGINE_READY_TIMEOUT_S=3600` and
  `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200` (vLLM's defaults are 600 and 300
  seconds) to give the first compile of the graphs time.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "tiiuae/falcon-40b",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/falcon), the
# plugin entry point registers FalconForCausalLM in every vLLM process.
llm = LLM(
    model="tiiuae/falcon-40b",
    revision="05ab2ee8d6b593bdbab17d728de5c028a7a94d83",
    tensor_parallel_size=32,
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
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and
register the factory before you construct `LLM(...)`:
`ModelRegistry.register_model("FalconForCausalLM", FalconForCausalLM)`
(option 1 in [contrib/README.md](../../README.md)). That registration reaches
vLLM's engine-core and worker processes only through the default `fork` start
method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). `vllm_neuron/envs.py`
lists the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 32, LNC 1) | Not tested |

The software is the 0.32.0.1.3.0 Neuron Deep Learning Container named under
Usage, as shipped: vLLM 0.32.0, vLLM Neuron 0.32.0.1.3.0, transformers 5.17.0,
torch 2.13.0, Python 3.14.6. The code in this folder has run on vLLM Neuron
0.32.0.1.3.0 only. Everything outside the tested cell is untested, not
known-broken.

## Example Checkpoints

- <https://huggingface.co/tiiuae/falcon-40b> at revision
  `05ab2ee8d6b593bdbab17d728de5c028a7a94d83`, the revision the tests pin
  (Apache 2.0 license).

The checkpoint's `config.json` has an `auto_map` to remote modeling code. No
part of this folder uses it: vLLM, the tests and the HF reference of the
integration test use the `FalconConfig` and `FalconForCausalLM` classes of
transformers.

`tiiuae/falcon-40b-instruct` declares the same layout and geometry in its
`config.json`, but it was not run, and no other checkpoint was run either. The
factory refuses a checkpoint with `new_decoder_architecture=False` (for
example `tiiuae/falcon-7b`, which uses multi-query attention),
`parallel_attn=False`, `alibi=True`, `bias=True`, a `num_ln_in_parallel_attn`
other than 2, an activation other than `gelu`, a RoPE type other than
`default`, a dtype other than bfloat16, or a `quantization_config`. The model
refuses a tensor-parallel degree that does not divide the 128 query heads, the
MLP size and the vocabulary, or that is neither a multiple nor a divisor of
the 8 KV heads.

## Testing

The device tests read the checkpoint from `FALCON_CHECKPOINT_PATH` (a local
directory). Without it, they download the JSON and safetensors files of the
pinned revision from the HuggingFace Hub (about 84 GB). The CPU unit tests
need no checkpoint and no download.

### Integration test

Serves the model through vLLM on Neuron at TP 32 and LNC 1 on one
`trn2.48xlarge`, batch 1 and batch 4 at a 2048-token model length. The two
prompts are short and defined in the test ("The color of the sky is" and
"A short summary of the history of the printing press:", 6 and 11 tokens).
Each is prefilled in one step (full prefill), and the raw logits of 16
decoded tokens per prompt are validated against a HuggingFace reference
(`multi_prompt_logit_validation`, three-way: FP32 HF, BF16 HF, Neuron) with the
template's BF16 tolerance map (K5 0.03, K50 0.05, K1000 0.08, All 0.09, atol
1e-5). Batch 4 runs four copies of each prompt. The test asserts
`result.passed`: every prompt passes the two-way check (no argmax divergence
beyond 1 BF16 ULP, every top-K error within the map), or an aggregate
three-way check passes (`agg_sigma_ratio` at most 1.0, or `agg_bc`). The test
prints the prompt lengths in tokens. The HF references run on the host CPU
first.

The logits are checked only at the positions of the two short prompts and
their 16 decoded tokens. Longer prompts, up to the 2,048-token model length,
are untested for accuracy. Falcon-40B uses RoPE with full causal attention (no
sliding window, no ALiBi), so the test has no long-prompt case. The
long-prompt serve smoke in the validation report runs one 1,450-token prompt
on Neuron, without a reference comparison.

```bash
FALCON_CHECKPOINT_PATH=/data/falcon-40b \
VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 \
    pytest contrib/models/falcon/test/integration/test_model.py \
    -v -s --timeout=14400
```

The test registers the factory itself (it does not need the `pip install`),
and the registration reaches the engine processes through the `fork` start
method; the test stops if `VLLM_WORKER_MULTIPROC_METHOD` selects another one.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/falcon/test/unit -v
```

On vLLM Neuron 0.32.0.1.3.0 (the DLC named under Usage, CPU mode): 32 passed,
0 failed.

- `test_registration.py` (26 tests): the `pyproject.toml` entry point and the
  `ModelRegistry` entry that `register()` makes, the config parse of the pinned
  `config.json` and of the old `n_head` names, the factory checks (the pinned
  config passes, 10 unsupported settings are refused), the refusal of chunked
  prefill without segmented prefill (6 configurations), and the revision of the
  weight files (`snapshot_download` replaced by a stub).
- `test_loading.py` (3 tests): the grouped QKV loader at TP 32 and TP 4 against
  the HF `_split_heads` of the Falcon-40B geometry, and the checkpoint mappings
  of the Falcon-40B model built on the meta device on 4 CPU ranks against the
  HF tensor names.
- `test_tiny_model.py` (2 tests): a tiny random-weight checkpoint with the
  Falcon-40B structure (2 layers, hidden size 512, 8 query heads and 2 KV heads
  of size 64) at TP 4 on CPU. Each rank builds the model on the meta device and
  runs `load_weights`, as the model runner does, and every shard is compared
  with the HF layout. Then a 250-token prompt, padded to 256 tokens with
  padding slots (-1), and 16 decode steps give logits that pass the three-way
  check against FP32 and BF16 HF references, and the padding slots leave the
  unused last cache block untouched.
- `test_tiny_e2e.py` (1 test): the same tiny checkpoint through the vLLM
  offline pipeline (`LLM(...)`, TP 4, CPU mode, `enforce_eager=True`) with the
  engine arguments of the integration test at a smaller size: two prompts of
  300 and 200 tokens decoded together (batch 2) in a 512-token model length,
  greedy on-device sampling and raw full-vocabulary logits. The vLLM Neuron
  model runner builds the model, runs `load_weights` and the KV cache, and the
  logits of the 8 decoded tokens of each prompt pass the three-way check
  against FP32 and BF16 HF references.

### Optional: module tests

This folder has no module tests. The unit tests above run the components on
CPU ranks.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_falcon_src`, so no test needs the repository root on `sys.path` or
the folder installed. `test/falcon_test_utils.py` holds the shared helpers
(the pinned checkpoint, the HF reference loader, the tiny checkpoint and the
CPU harness). `test/conftest.py` shuts down the plugin's `MPExecutor` worker
pool when the session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default `prepend` import mode
derives the module name from the file name, so a second folder's files clash
with the first folder's.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code and tests in this
folder on one `trn2.48xlarge`, at TP 32 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 32 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [tiiuae/falcon-40b](https://huggingface.co/tiiuae/falcon-40b) at
revision `05ab2ee8d6b593bdbab17d728de5c028a7a94d83`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`FALCON_CHECKPOINT_PATH`. The server loaded the same revision by its Hub id
with `--revision`; `load_weights` logs
`Resolving tiiuae/falcon-40b at revision 05ab2ee8d6b593bdbab17d728de5c028a7a94d83`.
The unit tests read no checkpoint.

The test and the server set `"logical_nc_config": 1`. The environment of the
run also had `NEURON_LOGICAL_NC_CONFIG=2`, so the plugin logged a warning that
the two settings differ, then
`The LNC degree of this process is 1, from additional_config.logical_nc_config.`
The workers log `Neuron HBM: 2.53 GiB used, 9.47 GiB free (trn2, LNC 1)` after
the weights load, and a KV cache budget from 12.00 GiB of HBM per logical
NeuronCore and 2.53 GiB of model weights; the engine reports a KV cache of
231,520 tokens. TP 32 uses 32 of the 128 logical NeuronCores of the instance
at LNC 1 (32 physical NeuronCores). No log of the run has an `[lnc1-fallback]`
warning.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (the default `neuron_native` route), no checkpoint | 32 passed, 0 failed, 0 skipped (99.70 s) |
| `test_model_accuracy[1-2048]` | TP 32, LNC 1, BF16, batch 1, model length 2,048, full prefill in one step (one 2,048-token prefill graph, segmented prefill off), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (512.753 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Aggregate σ-ratio 1.1618 > 1.0 and `agg_bc` FAIL, so neither aggregate rule passes this case. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (437.522 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence in any row. Aggregate σ-ratio 1.4294 > 1.0 and `agg_bc` FAIL, so neither aggregate rule passes this case. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 1/2, prompt 2 outside (not asserted) |
| `vllm serve` smoke | The serve command under Usage, with the two timeouts above, after `pip install --no-deps -e contrib/models/falcon` (the `falcon_neuron` entry point registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,450-token prompt (a synthetic ledger of 52 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,450 prompt tokens (fewer than `--max-num-batched-tokens`, so one prefill step), 512 completion tokens (1,962 of the 2,048 positions), `finish_reason` `length`, 9.5 s |

The integration test took 951.19 s for both cases, including the HuggingFace
reference (computed once, in 117.71 s, then read from the cache) and the graph
extraction, compilation and warmup of each case (335.68 s for `[1-2048]` and
334.10 s for `[4-2048]` in the worker logs). Both cases and the server warmed
up one prefill graph, `bucket_size=2048, kv_segment_size=0`; the server's
graph extraction, compilation and warmup took 306.13 s.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check, and the content of
the completion is not checked. The first 60 characters of the greedy
completion are
`'\n\nDepot 1: Quito\n\nDepot 2: Lisbon\n\nDepot 3: Hobart\n\nDepot 4:'`. Its
first 400 and last 200 characters are lines of the form `Depot <n>: <city>`;
after `Depot 52` the list starts again at `Depot 1: Quito`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0240 at token 0 | 0.0240 at token 0 | 0.0253 at token 3 | 0.0090 at token 5 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0211 at token 11 | 0.0213 at token 5 | 0.0225 at token 0 | 0.0075 at token 15 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0240 at token 0 | 0.0251 at token 1 | 0.0262 at token 1 | 0.0131 at token 10 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0250 at token 14 | 0.0236 at token 4 | 0.0225 at token 0 | 0.0112 at token 4 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed: 16 per prompt in
`[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in `[4-2048]`. In
`[4-2048]` the per-row maxima above are the same in all 4 rows. Before it
compares, the validator removes a constant shift from the logits; the largest
shift was 0.057886 and 0.069764 (prompts 1 and 2) in `[1-2048]`, and 0.073514
and 0.081359 in `[4-2048]`. The FP32 reference continues the prompts with
`' the color of the sea.\nThe color of the sea is the color of'` and
`'\nThe printing press was invented in the 15th century by Johannes Gutenberg.'`.

No token diverges. The Neuron greedy token equals the CPU BF16 argmax at every
generated token, and the log shows one generate call per prompt in both cases:
the validator never had to re-prompt, so the Neuron greedy tokens follow the
FP32 greedy sequence for all 16 tokens of both prompts, in every batch row.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio is 1.1618 in `[1-2048]` and
1.4294 in `[4-2048]`, both above 1.0, and `agg_bc` is FAIL in both: the
cross-prompt Bhattacharyya coefficient is below 0.99 at 6 of the 16 generated
tokens in `[1-2048]` (lowest 0.8722, token 11) and at 12 in `[4-2048]` (lowest
0.8229, token 10). So neither aggregate criterion holds, and the per-prompt
two-way check alone passes both cases. The test asserts `result.passed` only;
the per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which the
log prints for information, are 2/2 and 2/2 in `[1-2048]`, and 2/2 and 1/2 in
`[4-2048]`.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0095 | 0.0086 | 0.91x | 0.0071 | 0.0069 | 0.97x |
| `[1-2048]` | 2/2 | 0.0061 | 0.0067 | 1.10x | 0.0036 | 0.0053 | 1.47x |
| `[4-2048]` | 1/2 | 0.0095 | 0.0107 | 1.13x | 0.0071 | 0.0078 | 1.10x |
| `[4-2048]` | 2/2 | 0.0061 | 0.0089 | 1.46x | 0.0036 | 0.0062 | 1.72x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. In
`[4-2048]` prompt 2 misses the L2 check: its largest Neuron L2 error (0.0062,
generated token 14) is 1.72x the largest CPU BF16 L2 error (0.0036, generated
token 12). Every other ratio in the table is below 1.5x; the largest, 1.47x,
is the L2 ratio of prompt 2 in `[1-2048]`.

The Neuron error against FP32 is larger in `[4-2048]` than in `[1-2048]`
(σ-ratio 1.4294 against 1.1618). Generated token 0, which comes out of the
prefill, has the same error in both cases (L-inf 0.0058 for prompt 1 and
0.0051 for prompt 2); the two cases differ from token 1 on, in decode.

Token by token, the largest printed L-inf ratio is 1.60x (prompt 2, token 11)
in `[1-2048]` and 1.88x (prompt 2, token 14) in `[4-2048]`; the largest L2
ratio is 2.41x (prompt 2, token 11) and 2.60x (prompt 2, token 4). The
per-token checks that the log prints for information are, in `[1-2048]` and
`[4-2048]`: `pp_tok_linf_1.5x` 1/2 and 0/2, `pp_tok_linf_2.0x` 2/2 and 2/2,
`pp_tok_l2_1.5x` 0/2 and 0/2, and `pp_tok_l2_2.0x` 1/2 and 0/2. The other
aggregate checks that the log prints are `agg_l2_1.2x`, `agg_l2_1.5x` and
`agg_linf_1.2x` FAIL in both cases, and `agg_linf_1.5x` PASS in `[1-2048]` and
FAIL in `[4-2048]`. The test asserts none of them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' a city of romance, art, and history. It is a city of light,'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

### Exceptions

Not tested or not supported:

- Tensor-parallel degrees other than 32 on Neuron (the CPU unit tests run TP 4
  with a tiny model, and the grouped QKV loader at TP 32 and TP 4), LNC 2,
  more than one node, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- Logit accuracy beyond the first 16 generated tokens of the two short
  prompts (sequences of at most 27 tokens, each prefilled in one step), and
  batch sizes other than 1 and 4 in the logit test. Longer prompts, up to the
  2,048-token model length, are untested for accuracy: the long-prompt serve
  smoke (a 1,450-token prompt and 512 generated tokens, 1,962 of the 2,048
  positions) checks the prompt length, the completion length and the finish
  reason, not the logits.
- Segmented (chunked) prefill: the `NF.segmented_attention` path exists, but
  no test sets `--max-num-batched-tokens` below `--max-model-len`.
- Prefix caching: off in every tested configuration (see Usage).
- Model lengths above 2048. They need `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`, and
  RoPE runs past the trained length.
- Sampled (non-greedy) on-device sampling and asynchronous scheduling. Every
  smoke request set `temperature` 0.
- Quantization and the FP8 KV cache (not implemented).
- LoRA, speculative decoding, data parallelism and prompt embeddings.
- The offline `LLM(...)` example under Usage was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, but from a local copy of the pinned revision,
  with its own registration, the logit arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`) and one decode batch bucket per case.
- Checkpoints other than `tiiuae/falcon-40b` at the pinned revision.
- Dataset evaluation (for example GSM8K), latency and throughput.
