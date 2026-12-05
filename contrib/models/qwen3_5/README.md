# Qwen3.5 (Text, MiniCPM-V-4.6)

Serve the Qwen3.5 dense text stack of
[MiniCPM-V-4.6](https://huggingface.co/openbmb/MiniCPM-V-4.6)
(`MiniCPMV4_6ForConditionalGeneration`) with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, in BF16 with tensor parallelism. The text stack is a
hybrid dense decoder (`qwen3_5_text`): 18 gated-delta-net (GDN)
linear-attention layers with a recurrent state, 6 gated full-attention layers
and a dense SiLU MLP in each layer, with an LM head tied to the embedding.
The vision tower is not implemented: the model takes text prompts only. The
implementation is in `src/`, and [src/README.md](src/README.md) describes the
architecture, the kernels and the feature status.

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
pip install -e contrib/models/qwen3_5
```

The install adds a `vllm.general_plugins` entry point that runs in every vLLM
process and registers `MiniCPMV4_6ForConditionalGeneration`, so `vllm serve`
and `LLM(...)` find the model with no other setup. transformers ships the
`minicpmv4_6` config class, so `--trust-remote-code` is not needed. vLLM 0.32
ships its own `MiniCPMV4_6ForConditionalGeneration`, which also takes images
and video; while this folder is installed, the entry point replaces vLLM's
class for that architecture with this text-only one, and
`pip uninstall vllm-neuron-contrib-qwen3_5` removes the replacement.

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 2 at LNC 1 on one `trn2.48xlarge` (2 of
its 128 logical NeuronCores), a 2048-token model length, up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=3600 \
vllm serve openbmb/MiniCPM-V-4.6 \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 97328f3c2d70c4645b6a35594807eb6932068635 \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the config and the tokenizer. The plugin's checkpoint
  loader downloads the safetensors files of a Hub id from its default branch;
  to pin the weights as well, pass the directory that
  `huggingface_hub.snapshot_download("openbmb/MiniCPM-V-4.6", revision="97328f3c2d70c4645b6a35594807eb6932068635")`
  returns as the model.
- `--tensor-parallel-size 2`: the LM head shares the embedding weight and
  shards the 248,094 vocabulary rows without padding, so the factory accepts
  TP 1 and TP 2 only.
- The model is hybrid, so vLLM Neuron serves it on Model Runner V2 with a
  recurrent state cache. The platform sets the KV block size so that an
  attention page holds one recurrent state page; do not pass `--block-size`.
- `--no-enable-prefix-caching` is required: the factory refuses prefix
  caching, because the GDN layers do not save intermediate state
  checkpoints.
- `--max-num-batched-tokens` equals the model length, so every prompt is
  prefilled in one step. Without segmented prefill
  (`kv_segment_size_buckets`), the factory refuses a smaller value.
- `"logical_nc_config": 1` sets LNC 1 explicitly, because a Kubernetes Neuron
  device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.
- The two bucket lists compile one prefill graph (2048 tokens; shorter
  prompts are padded to it) and one decode graph (batch 4).
- `all_greedy` selects greedy on-device sampling, which the tests use.
- The first start compiles the Neuron graphs. `VLLM_ENGINE_READY_TIMEOUT_S`
  raises vLLM's engine startup timeout (600 s by default) for a cold compile.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "openbmb/MiniCPM-V-4.6",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/qwen3_5), the
# plugin entry point registers the model in every vLLM process.
llm = LLM(
    model="openbmb/MiniCPM-V-4.6",
    revision="97328f3c2d70c4645b6a35594807eb6932068635",
    dtype="bfloat16",
    tensor_parallel_size=2,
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

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("MiniCPMV4_6ForConditionalGeneration", MiniCPMV4_6ForConditionalGeneration)`
before you construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)).
That registration reaches vLLM's engine-core and worker processes only through
the default `fork` start method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`,
install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` (see
`test/unit/test_tiny_e2e.py`). `vllm_neuron/envs.py` lists the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 2, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only (vLLM
0.32.0, transformers 5.17.0, torch 2.13.0, Python 3.14). Everything outside
the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/openbmb/MiniCPM-V-4.6> at revision
  `97328f3c2d70c4645b6a35594807eb6932068635`, the revision the tests pin.
  The checkpoint is published under Apache 2.0.

No other checkpoint was run. The factory refuses a text config other than
`qwen3_5_text` (for example the `qwen3_5_moe_text` MoE stack), a dtype other
than bfloat16, a `quantization_config`, a `neuron_config` quantization other
than `bf16`, attention biases, a RoPE type other than `default`, a head_dim of
128 or less, a recurrent state dtype other than float32, a layer type other
than `linear_attention` and `full_attention`, speculative decoding, prefix
caching and an FP8 KV cache. The model refuses a tensor-parallel degree that
does not divide the 8 attention heads, the 16 GDN key and value heads, the
intermediate dim (3,584) and the vocabulary (248,094), or that is neither a
divisor nor a multiple of the 2 KV heads.

## Testing

### Integration test

The integration test reads the checkpoint from `QWEN3_5_CHECKPOINT` (a local
directory with the pinned revision), or downloads the JSON, tokenizer and
safetensors files of the pinned revision from the HuggingFace Hub (about
2.6 GB). It serves the model through vLLM on Neuron at TP 2 and LNC 1 on one
`trn2.48xlarge`, batch 1 and batch 4 at a 2048-token model length, and
validates the raw logits of 16 decoded tokens for each of two short prompts
(6 and 11 tokens) against a HuggingFace reference
(`multi_prompt_logit_validation`, FP32 and BF16 HF against Neuron) with the
template's BF16 tolerance map. The reference is the
`MiniCPMV4_6ForConditionalGeneration` class of transformers, the default
reference loader of `get_cached_reference_goldens`. Batch 4 runs four copies
of each prompt. Each prompt is prefilled in one step. The test asserts
`result.passed`: every prompt passes the two-way check, or the aggregate
three-way score passes. Longer prompts, up to the 2048-token model length,
are untested for accuracy.

```bash
QWEN3_5_CHECKPOINT=/data/minicpm-v-4.6 \
    pytest contrib/models/qwen3_5/test/integration/test_model.py \
    -v -s --timeout=7200
```

The test registers the factory itself (it does not need the `pip install`).
The registration reaches the engine processes through the `fork` start
method, so the test fails if `VLLM_WORKER_MULTIPROC_METHOD` selects another
one.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen3_5/test/unit -v
```

Result on the 0.32.0.1.3.0 image (host CPU): 40 passed, 0 failed, 0 skipped.

- `test_loading.py` (31 tests): the entry point, the `ModelRegistry` entry
  and the hybrid flags; the config parse of the pinned `config.json`; the
  config, factory and engine-setting refusals; the recurrent state geometry at
  TP 2 from the model and from the factory; the model built on the meta
  device at TP 1 and 2 with the shard shapes of each layer type and the KV
  cache declaration, and refused at TP 3, 4 and 8; the checkpoint mappings
  against the tensor names of the HF text model.
- `test_model_cpu.py` (8 tests): a tiny random-weight checkpoint in the
  layout of the real one, loaded through `load_weights` and run with step
  metadata in the Model Runner V2 format: a prefill in one step or in two
  chunks (the second chunk reads the state and the KV cache of the first),
  then four decode steps with a pad row (pad slot -1, null state page). In
  FP32 at TP 1 and TP 2, the logits of every step match HF
  `Qwen3_5ForCausalLM` within 1e-4 of the largest logit. In BF16 at TP 2,
  the NKI kernels in the simulator (`NKI_SIMULATOR=1`) and the torch paths
  stay within 5x the HF BF16 error against HF FP32.
- `test_tiny_e2e.py` (1 test): a tiny checkpoint through `LLM(...)` on Model
  Runner V2 at TP 2: two prompts (37 and 42 tokens) prefilled and decoded
  together, 4 greedy tokens each, the raw logits of every vocabulary id
  against FP32 and BF16 HF references (at most 5x the BF16 error).

This folder has no module tests.

### Test layout

Every test reaches the implementation through `test/_local_src.py`, which
loads `src/` by file location under the module name `contrib_qwen3_5_src`,
so no test needs the repository root on `sys.path` or the folder installed.
`test/qwen3_5_test_utils.py` holds the pinned config, the HF text-stack
loader and the tiny checkpoint. `test/conftest.py` puts `test/` on
`sys.path`, registers the `integration` marker, and shuts down the plugin's
`MPExecutor` worker pool when the session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default `prepend` import mode gives
those files the same module name.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-05)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 2 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `openbmb/MiniCPM-V-4.6` at the pinned revision
`97328f3c2d70c4645b6a35594807eb6932068635`; the integration test read it
from a local snapshot of that revision through `QWEN3_5_CHECKPOINT`. The
integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1` and
`VLLM_ENGINE_READY_TIMEOUT_S=3600` in the environment. The server ran the
serve command under Usage after `pip install --no-deps -e contrib/models/qwen3_5`.
After the weights load, each of the 2 ranks uses 0.96 GiB of its 12 GiB of
HBM. The platform set the attention block size to 544 tokens.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU | 40 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 2, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts (6 and 11 tokens) × 16 greedy tokens | PASSED in 236.9 s (with the graph compile), on the per-prompt two-way check (2/2 prompts); `agg_bc` also passed |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED in 358.9 s (with the graph compile), on the per-prompt two-way check (2/2 prompts) |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,456-token prompt (a synthetic ledger of 45 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,456 prompt tokens, 512 completion tokens (1,968 of the 2,048 positions), `finish_reason` `length`, 164.8 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0069 at token 12 | 0.0079 at token 12 | 0.0088 at token 8 | 0.0116 at token 12 | 0.0000 (no divergence) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0081 at token 10 | 0.0116 at token 11 | 0.0116 at token 11 | 0.0126 at token 11 | 0.0000 (no divergence) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0079 at token 1 | 0.0084 at token 4 | 0.0092 at token 8 | 0.0110 at token 12 | 0.0000 (no divergence) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0075 at token 12 | 0.0117 at token 11 | 0.0117 at token 11 | 0.0137 at token 7 | 0.0000 (one divergent token, token 8, see below) |

Tokens are generated tokens (0 is the first). All 4 batch rows of `[4-2048]`
give the same values (64 tokens per prompt, 4 × 16). Both cases passed on the
per-prompt two-way check, with both prompts within every bound. The aggregate
`agg_sigma_ratio` is 1.0106 for `[1-2048]` and 1.0051 for `[4-2048]`, above
the 1.0 bound in both. `agg_bc` passed for `[1-2048]`, which also passes that
case, and failed for `[4-2048]`, so `[4-2048]` passed on the per-prompt check
alone. `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both. The test
asserts only `result.passed`.

At generated token 8 of prompt 2 in `[4-2048]`, in all 4 batch rows, the
Neuron greedy token is not the reference token, and Neuron gives the two
tokens the same logit (a gap of 0.0000, within the 1-ULP bound). The
validation goes on along the reference tokens. `[1-2048]` has no divergence.

Error against the FP32 reference, max over the 16 generated tokens of batch
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0079 (token 8) | 0.0080 (token 12) | 1.01x | 0.0150 (token 12) | 0.0160 (token 12) | 1.07x |
| `[1-2048]` | 2/2 | 0.0104 (token 13) | 0.0100 (token 13) | 0.96x | 0.0227 (token 12) | 0.0231 (token 13) | 1.02x |
| `[4-2048]` | 1/2 | 0.0079 (token 8) | 0.0084 (token 1) | 1.06x | 0.0150 (token 12) | 0.0153 (token 12) | 1.02x |
| `[4-2048]` | 2/2 | 0.0104 (token 13) | 0.0131 (token 13) | 1.26x | 0.0227 (token 12) | 0.0243 (token 13) | 1.07x |

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. The capital of Italy is Rome. The capital of Spain i'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output, 32 characters) |
| `def fibonacci(n):` | `'\n    a, b = 0, 1\n    for _ in range(n):\n        yield a\n    '` |

The long-prompt completion starts
`' The following is a detailed report summarizing the ledger o'` and goes on
with a depot-by-depot summary of the records. The serve outputs are not
checked against a reference.

### Model configuration

The architecture class is `MiniCPMV4_6ForConditionalGeneration`
(`src/factory.py` validates the config and builds `src/model.py`). At TP 2
each rank holds 4 query heads and 1 KV head of the attention layers, 8 GDN
key heads and 8 GDN value heads, 1,792 of the 3,584 MLP channels and 124,047
vocabulary rows in the embedding and in the LM head (which keeps its own copy
of the embedding shard), 0.95 GiB of BF16 weights per rank, with 12 GiB of
HBM per rank at LNC 1. The recurrent state of a GDN layer takes one
542,720-byte page per request on each rank (a BF16 conv state and an fp32
delta-rule state).

### Exceptions

- **Device:** TP 2, LNC 1, one `trn2.48xlarge` only. Not tested on device:
  TP 1 (CPU unit tests only, on a tiny random-weight checkpoint), LNC 2,
  LNC 1 set through `"logical_nc_config"` alone (without
  `NEURON_LOGICAL_NC_CONFIG=1`), more than one node, Trn3 and vLLM Neuron
  versions other than 0.32.0.1.3.0. Other TP degrees are refused: TP 3 does
  not divide the heads, and TP 4 and above do not divide the 248,094
  vocabulary rows.
- **Context:** logit accuracy is validated up to 27 positions (11 + 16) only.
  The long-prompt smoke reaches 1,968 positions with no reference check; logit
  accuracy at longer contexts under the 2,048-token model length is untested.
  Model lengths above 2,048 are untested; the config allows 262,144 positions.
- **Not supported:** images and video, quantization and the FP8 KV cache,
  prefix caching and speculative decoding (each refused by the factory),
  LoRA and data parallelism.
- **Untested on Neuron:** chunked prefill with segmented prefill, prompt
  embeddings, non-greedy sampling. The state hand-off between two prefill
  chunks runs only in the CPU unit tests.
- **Also untested:** logit-test batch sizes other than 1 and 4, checkpoints
  other than `openbmb/MiniCPM-V-4.6` at the pinned revision, and the offline
  `LLM(...)` example as written.
- **No dataset evaluation (accuracy-benchmark score) and no performance figures.**
