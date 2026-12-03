# ERNIE 4.5 MoE (Text)

Serve an ERNIE 4.5 MoE text model (`baidu/ERNIE-4.5-21B-A3B-PT`) with vLLM on
AWS Trainium through the `vllm-neuron` plugin. The implementation is in
`src/`, and `src/README.md` describes the architecture and the per-feature
status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/ernie4_5_moe
```

The install makes `src/` importable as the `ernie4_5_moe_neuron` package and
adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`Ernie4_5_MoeForCausalLM` in every vLLM process. `vllm serve` and `LLM(...)`
then find the architecture with no other setup.

vLLM ships its own `Ernie4_5_MoeForCausalLM` (for GPUs). The install replaces
that registry entry with the Neuron class in this folder. The Neuron class
runs BF16 checkpoints with tensor parallelism only (no expert or pipeline
parallelism, no LoRA), does not load the multi-token prediction weights
(`mtp_*`) and, with segmented prefill off, needs `--max-num-batched-tokens` of
at least `--max-model-len`, so that each prompt prefills in one step.

### Serve with the OpenAI-compatible server

These are the flags of the tested serve run. `--host 127.0.0.1` keeps the
server local to the host; it listens on port 8000. The engine start compiles
the Neuron graphs, so the command raises the engine-start limit (600 s by
default) and the compile limit. It also sets the LNC degree in the environment
to the value of `logical_nc_config`:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600
vllm serve baidu/ERNIE-4.5-21B-A3B-PT \
    --host 127.0.0.1 \
    --revision 87db95487941cb39592ee0abca3b9155a6d19c5c \
    --tensor-parallel-size 4 \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [4096], "num_seqs_buckets": [1, 4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "baidu/ERNIE-4.5-21B-A3B-PT",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `"logical_nc_config": 2` gives each rank 24 GiB of HBM. The model weights
  take 10.31 GiB per rank at TP 4, so the 0.32.0.1.3.0 default, LNC 1 (12 GiB
  per rank), would leave less than 1.7 GiB for the KV cache and the compiled
  graphs. LNC 1 is untested.
- `--tensor-parallel-size 4` uses 4 of the 64 logical NeuronCores of a
  `trn2.48xlarge` (8 physical NeuronCores). Each rank has 5 of the 20 Q heads,
  1 of the 4 KV heads, and all 64 experts with 384 of their 1536 intermediate
  columns.
- `num_batched_tokens_buckets` `[4096]` and `num_seqs_buckets` `[1, 4]`
  compile one prefill graph and two decode graphs. A shorter prompt pads to
  the 4,096-token prefill graph.
- `all_greedy` makes every request greedy, whatever its `temperature`.
  Sampled decoding, asynchronous scheduling and prefix caching are untested.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="baidu/ERNIE-4.5-21B-A3B-PT",
    revision="87db95487941cb39592ee0abca3b9155a6d19c5c",
    tensor_parallel_size=4,
    dtype="bfloat16",
    max_model_len=4096,
    max_num_batched_tokens=4096,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [4096],
            "num_seqs_buckets": [1, 4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 4, LNC 2) | Not tested |

## Example Checkpoints

- <https://huggingface.co/baidu/ERNIE-4.5-21B-A3B-PT> (Apache 2.0), revision
  `87db95487941cb39592ee0abca3b9155a6d19c5c`. The integration test pins this
  revision; set `ERNIE45_MOE_CHECKPOINT_DIR` to a local snapshot of it to skip
  the download.

Other `Ernie4_5_MoeForCausalLM` checkpoints were not run. The factory rejects
a checkpoint that is not BF16, a quantized checkpoint, and a config with
`use_bias=True`, a RoPE type other than `default`, or a `hidden_act` other
than `silu`. The model rejects a tensor-parallel degree that does not divide
the Q heads, the dense and shared MLP intermediate sizes or the expert
intermediate size.

## Testing

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference, computed on the host CPU in FP32
and in BF16. It needs one `trn2.48xlarge` (TP 4 at LNC 2; the test sets
`logical_nc_config` itself). Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the
reference logits between runs.

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    pytest contrib/models/ernie4_5_moe/test/integration/test_model.py \
    -v -s --timeout=14400
```

The integration test does not need the `pip install`: it registers the factory
itself, from the test process, before it builds the engine. vLLM's engine-core
and worker processes inherit that registration through the default `fork`
start method, so the test fails early when `VLLM_WORKER_MULTIPROC_METHOD` is
set to another method.

The two cases, `test_model_accuracy[1-4096]` and `test_model_accuracy[4-4096]`,
run batch 1 and batch 4 at a 4,096-token model length and validate 16 decoded
tokens for the prompts `"The color of the sky is"` and
`"A short summary of the history of the printing press:"`. The test asserts
`result.passed`. `TOL_MAP` is the template map except K5, which is 0.04: at
generated token 1 of prompt 2 the CPU BF16 reference is 0.0391 (L-inf) from
FP32 and Neuron is 0.0079 (batch 1) and 0.0083 (batch 4), and the K5 error
against the BF16 reference there is 0.0332 and 0.0388. There is no
long-prompt case; logit accuracy at longer prompts is untested.

The tokenizer has 100,295 base ids and the model scores 103,424, so the test
packs each logit row at the model's width with its own
`_full_vocab_generate_fn` in place of the plugin's
`create_offline_vllm_generate_fn`. The comparison is the plugin's.

One pytest run can collect only one contrib model's
`test/integration/test_model.py` unless you pass `--import-mode=importlib`.

### Optional: unit tests

`test/unit/` needs no Neuron hardware, no ERNIE weights and no network access:

- `test_registration_config.py`: the entry point, the registration contract,
  the config of the pinned revision, the MoE layer rule, the factory
  rejections and the revision pin of the integration test.
- `test_weight_loading.py`: the checkpoint mapping and the expert, router and
  Q/K weight transforms on a tiny checkpoint in the hub layout, and one MoE
  layer loaded at TP 4 on CPU ranks.
- `test_reference_math.py`: RMSNorm, the interleaved RoPE, the router and the
  sparse MoE block across 4 TP shards against the HF modules, and the prefill
  KV write with padding slots (-1).
- `test_tiny_e2e.py`: a random-weight 3-layer checkpoint served through vLLM
  in CPU mode at TP 1 and TP 4 (LNC 2), with single-step and segmented
  prefill and, at TP 1, the NKI CPU simulator, against HF in FP32 and BF16.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/ernie4_5_moe/test/unit/ -v
```

### Optional: module tests

This folder has no module tests. The unit tests check the components on CPU,
and the integration test checks the assembled model on device.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2` and `NEURON_LOGICAL_NC_CONFIG=2`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0. The checkpoint is revision
`87db95487941cb39592ee0abca3b9155a6d19c5c`: the integration test read a local
snapshot of it through `ERNIE45_MOE_CHECKPOINT_DIR`, and the server loaded it
by its Hub id with `--revision`. The workers log `Neuron HBM: 10.32 GiB used,
13.68 GiB free (trn2, LNC 2)` and 10.31 GiB of model weights per rank.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (the default `neuron_native` backend) | 29 passed (151.33 s) |
| `test_model_accuracy[1-4096]` | TP 4, LNC 2, batch 1, model length 4,096, single-step prefill, 2 prompts (6 and 11 tokens) × 16 greedy tokens | PASSED (229.261 s) |
| `test_model_accuracy[4-4096]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (252.764 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/ernie4_5_moe` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, one 3,492-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 3,492 prompt and 512 completion tokens (4,004 of the 4,096 positions), `finish_reason` `length`, 7.9 s |

The integration test took 482.92 s for both cases, including the graph
compilation and warmup of each case (173.14 s and 145.53 s), with the
HuggingFace reference logits read from the golden cache (`golden_variant`
`rev_87db95487941`). The server compiled and warmed up its graphs (1 prefill
bucket of 4,096 tokens and the 2 decode batch buckets, 1 and 4) in 161.49 s.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.04) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2, `The color of the sky is` | PASSED | 0.0107 at token 4 | 0.0151 at token 11 | 0.0226 at token 4 | 0.0263 at token 14 | 0.0000 (none) |
| `[1-4096]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0332 at token 1 | 0.0332 at token 1 | 0.0332 at token 15 | 0.0382 at token 15 | 0.0000 (none) |
| `[4-4096]` | 1/2, `The color of the sky is` | PASSED | 0.0104 at token 5 | 0.0124 at token 11 | 0.0148 at token 12 | 0.0269 at token 14 | 0.0000 (none) |
| `[4-4096]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0388 at token 1 | 0.0388 at token 1 | 0.0388 at token 1 | 0.0388 at token 1 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token is the generated token (0 is the
first). In `[4-4096]` the maxima are the same in all 4 rows. Both cases pass
on the per-prompt two-way check: the aggregate σ-ratio is 1.0884 (> 1.0) in
`[1-4096]` and 0.7762 in `[4-4096]`, and `agg_bc` is FAIL in both.

Error against the FP32 reference, max over the 16 generated tokens (batch row
0 for `[4-4096]`):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-4096]` | 1/2 | 0.0199 | 0.0246 | 1.24x | 0.0166 | 0.0216 | 1.30x |
| `[1-4096]` | 2/2 | 0.0391 | 0.0324 | 0.83x | 0.0341 | 0.0293 | 0.86x |
| `[4-4096]` | 1/2 | 0.0199 | 0.0252 | 1.27x | 0.0166 | 0.0168 | 1.01x |
| `[4-4096]` | 2/2 | 0.0391 | 0.0118 | 0.30x | 0.0341 | 0.0132 | 0.39x |

`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both cases. At a few
decode tokens where the CPU BF16 error is small, the Neuron error against FP32
is more than 2x it (for example 0.0246 against 0.0070 at token 14 of prompt 1
in `[1-4096]`), within every `TOL_MAP` bound. The test does not assert the
other printed checks: `pp_tok_linf_1.5x` 0/2 in both cases, `pp_tok_l2_1.5x`
0/2 in `[1-4096]` and 1/2 in `[4-4096]`, `pp_static_0.03` 1/2 and 2/2,
`pp_static_0.05` 2/2, and `agg_l2_1.2x`, `agg_l2_1.5x`, `agg_linf_1.2x` and
`agg_linf_1.5x` FAIL in both cases.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
one request with all 3 prompts at `max_tokens` 16 returned a prefix of each
output. First 60 characters of each output, as a Python string literal:

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. Paris is known for its iconic landmarks such as the '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return 0\n    elif n == 1:\n        re'` |

The long-prompt smoke (a synthetic ledger of 103 trade records and a request
for a report) checks the lengths and the finish reason only. Its completion
starts `'\n# Report: Summary of Trade Records by Depot\n\n## Introductio'`.

### Model configuration

The architecture class is `Ernie4_5_MoeForCausalLM` (`src/factory.py`
validates the config and selects `src/model.py`). Every rank holds all 64
experts with 1/4 of the expert intermediate size, and the FP32 router runs the
NKI kernel in `src/kernels/ernie45_router_topk.py`. The tested configuration
is TP 4 at LNC 2 with a 4,096-token model length and a matching batched-token
limit (single-step prefill), one 4,096-token prefill bucket, decode buckets of
1 and 4 sequences, greedy on-device sampling, and prefix caching and
asynchronous scheduling off.

### Exceptions

- **Parallel layouts:** only TP 4 at LNC 2 ran on device (TP 1 runs in the
  CPU unit tests). Other TP degrees, LNC 1 and more than one node are
  untested. Expert and pipeline parallelism are not implemented.
- **Context:** the runs use a 4,096-token model length; the checkpoint allows
  131,072. The logits are validated for two short prompts (6 and 11 tokens)
  only, and the long-prompt serve smoke does not compare its output with a
  reference. Model lengths above 4,096 are untested.
- **Prefill:** prefix caching, chunked and segmented prefill are untested on
  device (segmented prefill runs in the CPU unit tests).
- **Tolerance:** K5 is 0.04, not the template's 0.03 (see Testing).
- **Batch and sampling:** the logit test runs batch 1 and batch 4 only, and
  the serve smoke sends at most 3 prompts in one request. Sampled (non-greedy)
  on-device sampling and asynchronous scheduling are untested.
- **Not implemented:** quantized checkpoints (rejected), the FP8 KV cache (the
  KV writes have no FP8 scales), LoRA, speculative decoding, `inputs_embeds`
  and the multi-token prediction (`mtp_*`) weights.
- **The offline `LLM(...)` example under Usage** was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, plus its own registration and logit arguments.
- **Not covered:** Trn3, other Neuron SDK and plugin versions, other
  checkpoints, dataset evaluation and performance figures.
