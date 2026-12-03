# Contrib Model: Limite 1B Violetto (Text)

[limite-1b-violetto](https://huggingface.co/paradigma-inc/limite-1b-violetto)
(`LimiteForCausalLM`) is a dense decoder-only model with about 1B parameters:
48 layers, hidden size 1280, grouped-query attention with 10 query and 2 KV
heads of size 128, a SwiGLU MLP of size 3328, and a 151680-entry vocabulary
with a tied LM head. Its attention has these additions: local layers with a
1024-token sliding window and interleaved partial RoPE, global layers without
position encoding (every fourth layer), value embeddings, exclusive self
attention, a per-head output gate, learned residual scales, MUDD dense
connections at layers 24 and 47, and a sigmoid soft cap on the logits.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. `src/README.md` describes the
implementation, the kernels it uses and the status of each feature.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install vLLM Neuron 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/limite
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `LimiteForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM 0.32 has no class of its own for
this architecture. `pip uninstall vllm-neuron-contrib-limite` removes the
registration.

transformers has no Limite model: the checkpoint ships its own configuration
and modeling code, so vLLM needs `--trust-remote-code` to load its config.
vLLM Neuron runs the implementation in `src/`, not the modeling code of the
checkpoint. The implementation runs in BF16 only, at TP 1 or 2 (the checkpoint
has 2 KV heads); Example Checkpoints lists the settings it refuses.

### Serve with the OpenAI-compatible server

The serve command of the validation run, at the integration test's settings:

```bash
vllm serve paradigma-inc/limite-1b-violetto \
    --revision 190ee8d9c6777b7c5f8e7592cc00caf495a90ca7 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine (`127.0.0.1:8000`).
- `--revision` pins the config, the tokenizer and the checkpoint code. The
  plugin's checkpoint loader (`vllm_neuron/utils/checkpoints.py`) downloads
  the safetensors files of a Hub id from its default branch; to pin the
  weights too, pass a local snapshot of the revision as the model (the path
  `huggingface_hub.snapshot_download("paradigma-inc/limite-1b-violetto", revision="190ee8d9c6777b7c5f8e7592cc00caf495a90ca7")`
  returns).
- `--tensor-parallel-size 2` with `"logical_nc_config": 1`: each rank holds 5
  of the 10 query heads and 1 of the 2 KV heads. LNC 1 is the default of vLLM
  Neuron 0.32.0.1.3.0; the key sets it explicitly, because a Kubernetes
  Neuron device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-num-batched-tokens 2048` equals the model length, so a prompt
  prefills in one step. The factory refuses a smaller value without
  `kv_segment_size_buckets` (segmented prefill). `num_batched_tokens_buckets:
  [2048]` compiles one prefill graph, so a short prompt is padded to 2048
  tokens; `num_seqs_buckets` gives decode graphs for 1 and 4 sequences.
- `--no-enable-prefix-caching`, `--no-async-scheduling` and `all_greedy`, as
  in the integration test; no test covers prefix-cache hits. With
  `all_greedy` the server samples greedily for every request.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "paradigma-inc/limite-1b-violetto",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/limite), the plugin
# entry point registers LimiteForCausalLM in every vLLM process.
llm = LLM(
    model="paradigma-inc/limite-1b-violetto",
    revision="190ee8d9c6777b7c5f8e7592cc00caf495a90ca7",
    trust_remote_code=True,
    tensor_parallel_size=2,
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

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("LimiteForCausalLM", LimiteForCausalLM)` before
you construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)).
That registration reaches vLLM's engine-core and worker processes only
through the default `fork` start method; with
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 2, LNC 1, one `trn2.48xlarge`) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only.

## Example Checkpoints

- <https://huggingface.co/paradigma-inc/limite-1b-violetto> at revision
  `190ee8d9c6777b7c5f8e7592cc00caf495a90ca7`, the revision that the tests and
  the commands above pin (BF16, one safetensors file, about 2.1 GB, Apache
  2.0 license). Its configuration and modeling code (`configuration_limite.py`,
  `modeling_limite.py`, `registration.py`, `contract.py`) are the HF
  reference of the tests.

Other `LimiteForCausalLM` checkpoints are untested. The factory
(`src/factory.py`) refuses, with a `ValueError`:

- a checkpoint dtype other than BF16, a `quantization_config`, or a
  `neuron_config` quantization other than `bf16`;
- a soft cap other than the sigmoid soft cap with `a`, `b` and `c`, and an
  `lm_head_precision_mode` other than `oracle_exact`;
- a `ve_dim` larger than `head_dim`, and gate channels larger than
  `hidden_size`;
- `mudd_mlp` false, or a `mudd_tap_idx` entry that reads a later layer, has
  more than `mudd_taps` taps or names a layer outside the model;
- a KV cache dtype other than BF16 (`--kv-cache-dtype`);
- a `max_num_batched_tokens` below `max_model_len` without
  `kv_segment_size_buckets`.

The model refuses a TP size that does not divide the 2 KV heads, the 3328
MLP columns and the 151680-entry vocabulary, and `inputs_embeds`.

## Testing

The integration test serves the model through vLLM on Neuron at TP 2 and LNC
1 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from `LIMITE_CHECKPOINT_PATH`
(a local directory), or downloads the pinned revision from the HuggingFace
hub (about 2.1 GB):

```bash
LIMITE_CHECKPOINT_PATH=/path/to/limite-1b-violetto \
    pytest contrib/models/limite/test/integration/test_model.py \
    -v -s --timeout=7200
```

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]`: batch 1 and batch 4 (each prompt in 4
sequences) at a 2048-token model length, each prompt prefilled in one step.
Its three prompts are the two one-sentence prompts of the template and a long
prompt of 1408 to 1472 tokens (a weather station log with a question about
its first lines), cut with the checkpoint's tokenizer. Only the long prompt
crosses the 1025-key window of the local layers, in prefill and in every
decode step.

The HF reference is the checkpoint's modeling code, loaded with a strict
weight load by `load_hf_reference` in `test/limite_test_utils.py`; in BF16 it
keeps the small parameters (scales, gates, residual scales, MUDD weights) in
float32, as `src/model.py` does. The test compares the raw logits of 16
decoded tokens per prompt over all 151680 model ids
(`multi_prompt_logit_validation`, three-way: FP32 HF, BF16 HF and Neuron)
with the template's BF16 tolerance map: top-K bounds 0.03 (K=5), 0.05 (K=50),
0.08 (K=1000) and 0.09 (all), each with an atol of 1e-5. It asserts
`result.passed`, which is true when every prompt passes the two-way check
against the BF16 reference, or the aggregate sigma-ratio is at most 1.0, or
the aggregate Bhattacharyya check passes.

The test does not need the `pip install`: it registers the factory itself,
and vLLM's engine-core and worker processes inherit that registration through
the default `fork` start method (the test stops early under any other
`VLLM_WORKER_MULTIPROC_METHOD`). Every contrib folder has a `test_model.py`,
so collect one model folder per pytest run, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no weight download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/limite/test/unit/ -v --timeout=1800
```

Some tests download the config and the four code files of the pinned
revision (about 70 kB), or the safetensors header, from the HuggingFace hub;
with `LIMITE_CHECKPOINT_PATH` set, they read the config and the code there.

- `test_loading.py`: the plugin entry point and vLLM's model protocol, the
  config parse, the factory refusals listed under Example Checkpoints, the TP 1
  and TP 2 builds of the full-size model, the mapping of all 743 tensors of the
  pinned checkpoint (from the safetensors header), a TP 2 `load_weights` of a
  tiny random-weight checkpoint (scale folding and exact sharding), and the
  null-block write of padding slots (-1).
- `test_components.py`: the RMS norm and the RoPE tables (positions to
  131071) against the checkpoint code, and the decode attention core of
  `src/paged_decode_kernel.py` against an independent float32 reference at
  the TP 2 and TP 1 head geometry, with and without the 1025-key window,
  through the NKI simulator and through the torch fallback.
- `test_tiny_e2e.py`: the full vLLM offline pipeline at TP 2 on a 4-layer tiny
  checkpoint (1 KV head per rank, a 64-token window), with the raw logits of
  every vocabulary id checked against the checkpoint code, for a 150-token
  prompt in one prefill step and a 700-token prompt in two 512-token chunks
  with segmented prefill, through the NKI simulator (`NKI_SIMULATOR=1`) and
  through the torch fallbacks.

All tests load `src/` through `test/_local_src.py` (by file location, as the
module `contrib_limite_src`), so no test needs the repository root on
`sys.path` or the folder installed. `test/limite_test_utils.py` holds the
shared helpers; `test/conftest.py` provides the `dist_cleanup` fixture and
shuts down the plugin's `MPExecutor` worker pool when the session ends. There
is no `test/module/` directory: the per-component comparisons run in CPU mode
in `test/unit/test_components.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 2 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `paradigma-inc/limite-1b-violetto` at revision
`190ee8d9c6777b7c5f8e7592cc00caf495a90ca7`, from a local snapshot in the
integration test and through `--revision` in the server, which loads the
weights of the default branch (at that revision).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU | 49 passed, 0 failed, 0 skipped: 34 in `test_loading.py`, 11 in `test_components.py`, 4 in `test_tiny_e2e.py` |
| `test_model_accuracy[1-2048]` | TP 2, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, one decode bucket of 1, 3 prompts of 6, 11 and 1,442 tokens × 16 greedy tokens, on-device greedy sampling | PASSED, 3/3 prompts |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED, 3/3 prompts |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/limite`; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | Passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server; a 1,447-token prompt (a synthetic ledger of 46 trade records and a question), `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 1,447 prompt tokens, 512 completion tokens, `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` (6 tokens) | PASSED | 0.0144 at token 15 | 0.0272 at token 15 | 0.0290 at token 15 | 0.0293 at token 15 | at token 13, gap 0.0039, and at token 15, gap 0.0771 |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` (11 tokens) | PASSED | 0.0204 at token 13 | 0.0204 at token 13 | 0.0251 at token 13 | 0.0264 at token 13 | none |
| `[1-2048]` | 3/3, the weather station log (1,442 tokens) | PASSED | 0.0269 at token 0 | 0.0285 at token 0 | 0.0285 at token 0 | 0.0285 at token 0 | none |
| `[4-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0132 at token 1 | 0.0229 at token 9 | 0.0284 at token 13 | 0.0289 at token 13 | none |
| `[4-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0147 at token 13 | 0.0165 at token 15 | 0.0228 at token 13 | 0.0228 at token 13 | none |
| `[4-2048]` | 3/3, the weather station log | PASSED | 0.0269 at token 0 | 0.0285 at token 0 | 0.0285 at token 0 | 0.0285 at token 0 | none |

Neuron against the CPU BF16 reference, token 0 being the first generated
token: both cases pass on the per-prompt two-way check (3/3 prompts, with the
same maxima in all 4 rows of `[4-2048]`). The aggregate σ-ratio is 0.8934 in
`[1-2048]` and 0.8686 in `[4-2048]` (≤ 1.0), `agg_bc` is FAIL in both, and
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 3/3 in both cases.

At generated tokens 13 and 15 of prompt 1 in `[1-2048]`, the Neuron greedy
token differs from the token that both references pick (`' is'`, id 374, and
`' '`, id 220, in the FP32 sequence), with Neuron logit gaps of 0.0039 and
0.0771, within 1 BF16 ULP.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' the capital of France, which is the capital of France, whic'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' n(n+1)/2 <= N. For N=1000, solve n^2+n-2000 <=0. Roots:'` (the whole output) |

The long-prompt completion starts
`' Provide a table with columns: Day, Day, Day, Day, Day, Day,'`, and its
recorded start and end repeat `' Day,'`.

### Exceptions

- **Untested on Neuron:** TP 1 (CPU unit tests only), LNC 2, more than one
  node, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- **Lengths and batches:** only a 2048-token model length (of 131072
  positions), prompts up to 1472 tokens, and batch 1 and 4.
- **Not supported:** quantization and the FP8 KV cache (both refused),
  `inputs_embeds` (refused), LoRA, speculative decoding, pipeline parallelism.
- **Untested:** segmented (chunked) prefill on Neuron (CPU unit tests only),
  prefix caching, non-greedy sampling and asynchronous scheduling.
- **Accuracy scope:** 16 generated tokens per prompt (to position 1,458), no
  reference check of the long-prompt completion, and no dataset evaluation.
- **Not run:** the offline `LLM(...)` example as written (the integration test
  builds its own), latency and throughput, and other checkpoints.
