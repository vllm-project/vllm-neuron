# MiniCPM-V 4.7 (Text, MiniCPM-V-4.7-35B-A3B)

Serve the text stack of
[MiniCPM-V-4.7-35B-A3B](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B)
(`MiniCPMV4_7ForConditionalGeneration`) with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, in BF16 with tensor and expert parallelism. The text
stack is a hybrid MoE decoder (`qwen3_5_moe_text`): 30 gated-delta-net (GDN)
linear-attention layers with a recurrent state, 10 gated full-attention
layers, and a 256-expert MoE block with a shared expert in each layer. The
vision tower is not implemented: the model takes text prompts only. The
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
pip install -e contrib/models/minicpmv4_7
```

The install adds a `vllm.general_plugins` entry point that runs in every vLLM
process. It registers the `minicpmv4_7` config class with
`transformers.AutoConfig` (transformers 5.17 has none, and the checkpoint
ships no remote code) and registers `MiniCPMV4_7ForConditionalGeneration`, so
`vllm serve` and `LLM(...)` find the model with no other setup. vLLM 0.32
ships its own `MiniCPMV4_7ForConditionalGeneration`, which also takes images
and video; while this folder is installed, the entry point replaces vLLM's
class for that architecture with this text-only one, and
`pip uninstall vllm-neuron-contrib-minicpmv4_7` removes the replacement.

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 16 with expert parallelism (EP 16) at
LNC 1 on one `trn2.48xlarge` (16 of its 128 logical NeuronCores), a
2048-token model length, up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=18000 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
vllm serve openbmb/MiniCPM-V-4.7-35B-A3B \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 98e79ba972b586ac6146d3505771ce1467e199ba \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --enable-expert-parallel \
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
  `huggingface_hub.snapshot_download("openbmb/MiniCPM-V-4.7-35B-A3B", revision="98e79ba972b586ac6146d3505771ce1467e199ba")`
  returns as the model.
- `--enable-expert-parallel` splits the 256 experts over the 16 ranks (16
  experts with the full intermediate dim on each rank), so the routed experts
  go through `NF.moe_cte` in prefill and `NF.moe_block_tkg` in decode. At
  LNC 1 both functions run their torch paths, because their BF16 NKI kernels
  need 2 cores (vLLM Neuron logs `[lnc1-fallback]` for each). Without EP,
  each rank keeps all experts with a 32-wide intermediate shard, and the
  routed experts run a dense torch path.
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
- The first start compiles the Neuron graphs. The two environment variables
  raise vLLM's engine startup timeout (600 s by default) and the per-graph
  compile timeout for a cold compile.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "openbmb/MiniCPM-V-4.7-35B-A3B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/minicpmv4_7), the
# plugin entry point registers the config class and the model in every vLLM
# process.
llm = LLM(
    model="openbmb/MiniCPM-V-4.7-35B-A3B",
    revision="98e79ba972b586ac6146d3505771ce1467e199ba",
    dtype="bfloat16",
    tensor_parallel_size=16,
    enable_expert_parallel=True,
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

Without the install, copy `src/` into your application as a package, call its
`register_hf_config()`, and call
`ModelRegistry.register_model("MiniCPMV4_7ForConditionalGeneration", MiniCPMV4_7ForConditionalGeneration)`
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
| Trn2 | Working (TP 16 with EP 16, LNC 1) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B> at revision
  `98e79ba972b586ac6146d3505771ce1467e199ba`, the revision the tests pin.
  The checkpoint is published under Apache 2.0.

No other `MiniCPMV4_7ForConditionalGeneration` checkpoint was run. The
factory refuses a text config other than `qwen3_5_moe_text` (for example the
dense `qwen3_5_text` stack of `openbmb/MiniCPM-V-4.7-1B`), a dtype other than
bfloat16, a `quantization_config`, a `neuron_config` quantization other than
`bf16`, tied embeddings, attention biases, a RoPE type other than `default`,
a head_dim of 128 or less, a recurrent state dtype other than float32, a
layer type other than `linear_attention` and `full_attention`, speculative
decoding, prefix caching and an FP8 KV cache. The model refuses a
tensor-parallel degree that does not divide the 16 attention heads, the 16
GDN key heads, the 32 GDN value heads, the expert and shared-expert
intermediate dims (512) and the vocabulary, or that is neither a divisor nor
a multiple of the 2 KV heads.

## Testing

### Integration test

The integration test reads the checkpoint from `MINICPMV4_7_CHECKPOINT` (a
local directory with the pinned revision), or downloads the JSON, tokenizer
and safetensors files of the pinned revision from the HuggingFace Hub (about
71 GB). It serves the model through vLLM on Neuron at TP 16 with EP 16 and
LNC 1 on one `trn2.48xlarge`, batch 1 and batch 4 at a 2048-token model
length, and validates the raw logits of 16 decoded tokens for each of two
short prompts (6 and 11 tokens) against a HuggingFace reference (`multi_prompt_logit_validation`,
FP32 and BF16 HF against Neuron) with the template's BF16 tolerance map. The
reference is the text stack of the checkpoint loaded as the
`Qwen3_5MoeForCausalLM` of transformers (`load_text_stack_reference` in
`test/minicpmv4_7_test_utils.py`); it needs about 140 GB of host memory for
the FP32 pass. Batch 4 runs four copies of each prompt. Each prompt is
prefilled in one step. The test asserts `result.passed`: every prompt passes
the two-way check, or the aggregate three-way score passes. Longer prompts,
up to the 2048-token model length, are untested for accuracy.

```bash
MINICPMV4_7_CHECKPOINT=/data/minicpm-v-4.7-35b-a3b \
VLLM_ENGINE_READY_TIMEOUT_S=18000 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
    pytest contrib/models/minicpmv4_7/test/integration/test_model.py \
    -v -s --timeout=10800
```

The test registers the factory and the config class itself (it does not need
the `pip install`). The registration reaches the engine processes through the
`fork` start method, so the test fails if `VLLM_WORKER_MULTIPROC_METHOD`
selects another one.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/minicpmv4_7/test/unit -v
```

Result on the 0.32.0.1.3.0 image (host CPU): 47 passed, 0 failed, 0 skipped.

- `test_loading.py` (33 tests): the entry point, the `AutoConfig` and
  `ModelRegistry` entries and the hybrid flags; the config parse of the
  pinned `config.json`; the config, factory and engine-setting refusals; the
  recurrent state geometry at TP 16 from the model and from the factory; the
  model built on the meta device at TP 1, 2, 4, 8 and 16 with the shard
  shapes of each layer type and the KV cache declaration, and refused at
  TP 3 and 32; the checkpoint mappings against the tensor names of the HF
  text model.
- `test_model_cpu.py` (12 tests): a tiny random-weight checkpoint in the
  layout of the real one, loaded through `load_weights` and run with step
  metadata in the Model Runner V2 format: a prefill in one step or in two
  chunks (the second chunk reads the state and the KV cache of the first),
  then four decode steps with a pad row (pad slot -1, null state page). In
  FP32 at TP 1, TP 2 and TP 2 with EP 2, the logits of every step match HF
  `Qwen3_5MoeForCausalLM` within 1e-4 of the largest logit. The same check
  runs at TP 2 with EP 2 on a checkpoint with an expert intermediate dim of
  128, where the routed experts take the MoE kernel dispatch (`NF.moe_cte`
  in prefill, `NF.moe_block_tkg` for the two decode rows) through the torch
  paths of those functions. In BF16 at TP 2,
  the NKI kernels in the simulator (`NKI_SIMULATOR=1`) and the torch paths
  stay within 5x the HF BF16 error against HF FP32.
- `test_tiny_e2e.py` (2 tests): a tiny checkpoint through `LLM(...)` on Model
  Runner V2 at TP 2, without and with expert parallelism: two prompts (37 and
  42 tokens) prefilled and decoded together, 4 greedy tokens each, the raw
  logits of every vocabulary id against FP32 and BF16 HF references (at most
  5x the BF16 error). Its checkpoint routes each token to all 8 experts, so
  BF16 rounding cannot flip a top-k choice; `test_model_cpu.py` checks the
  top-2 routing in FP32.

This folder has no module tests.

### Test layout

Every test reaches the implementation through `test/_local_src.py`, which
loads `src/` by file location under the module name `contrib_minicpmv4_7_src`,
so no test needs the repository root on `sys.path` or the folder installed.
`test/minicpmv4_7_test_utils.py` holds the pinned config, the HF reference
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
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 | 16 with EP 16 (16 of the 128 logical NeuronCores) | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The checkpoint is `openbmb/MiniCPM-V-4.7-35B-A3B` at revision
`98e79ba972b586ac6146d3505771ce1467e199ba`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` | 47 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 16 with EP 16, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts (6 and 11 tokens) × 16 greedy tokens | PASSED in 594 s, per-prompt two-way check 2/2 prompts |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED in 745 s, per-prompt two-way check 2/2 prompts |
| `vllm serve` smoke | The serve command under Usage, `/v1/completions`, `temperature` 0, `max_tokens` 32 | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, one 1,456-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 1,456 prompt and 512 completion tokens (1,968 of the 2,048 positions), `finish_reason` `length`, 18.4 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0126 at token 15 | 0.0182 at token 4 | 0.0493 at token 12 | 0.0827 at token 5 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0167 at token 12 | 0.0195 at token 0 | 0.0329 at token 0 | 0.0387 at token 0 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0215 at row 2, token 15 | 0.0332 at row 0, token 15 | 0.0502 at row 2, token 12 | 0.0878 at row 0, token 5 | 0.0000 (token 2 in rows 0, 1 and 3) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0115 at row 2, token 12 | 0.0195 at row 0, token 0 | 0.0329 at row 0, token 0 | 0.0387 at row 0, token 0 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token 0 is the first generated token.
Both cases pass on the per-prompt two-way check (2/2 prompts within
`TOL_MAP`, no argmax divergence beyond 1 BF16 ULP). The aggregate σ-ratio is
0.7804 in `[1-2048]` and 0.8159 in `[4-2048]` (≤ 1.0), and `agg_bc` is FAIL
in both. In `[4-2048]`, rows 0, 1 and 3 of prompt 1 pick a different greedy
token from the reference at generated token 2, where the Neuron logits of the
two tokens are equal (Δ 0.0000); the check continues along the reference
tokens. Row 2, and the same token in `[1-2048]`, pick the reference token.
The 4 rows of prompt 1 reach Max All 0.0847 to 0.0878; the 4 rows of prompt 2
have the same maxima, except K5 (0.0111 to 0.0115).

Error against the FP32 reference, max over the 16 generated tokens (batch row
0 for `[4-2048]`); `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both
cases:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0912 | 0.0331 | 0.36x | 0.0536 | 0.0435 | 0.81x |
| `[1-2048]` | 2/2 | 0.0377 | 0.0249 | 0.66x | 0.0588 | 0.0429 | 0.73x |
| `[4-2048]` | 1/2 | 0.0912 | 0.0331 | 0.36x | 0.0536 | 0.0435 | 0.81x |
| `[4-2048]` | 2/2 | 0.0377 | 0.0248 | 0.66x | 0.0588 | 0.0429 | 0.73x |

#### Serve smoke

| Prompt | Output, first 60 characters (`max_tokens` 32, `temperature` 0) |
|---|---|
| `The capital of France is` | `' Paris.\nThe capital of France is Paris.\nThe capital of Franc'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n == 0:\n        return 0\n    elif n == 1:\n        re'` |

One batched request with the three prompts (`max_tokens` 16) returns a prefix
of the same text for each. The long-prompt smoke (a synthetic ledger of 45
trade records and a request for a report) checks the lengths and the finish
reason only; its completion starts
`'\n\n</think>\n\n# Depot Trade Ledger Summary Report\n\nThis report'`.

### Model configuration

The architecture class is `MiniCPMV4_7ForConditionalGeneration`
(`src/factory.py` validates the config and builds `src/model.py`). At TP 16
each rank holds 1 query head of the attention layers (each of the 2 KV heads
is on 8 ranks), 1 GDN key head and 2 GDN value heads, 16 of the 256 experts
(EP 16), 32 of the 512 shared-expert channels and 15,509 vocabulary rows.
vLLM Neuron reports 4.14 GiB of model weights on each rank, of the 12 GiB of
HBM per rank at LNC 1. The recurrent state of a GDN layer takes one
134,144-byte page per request on each rank (a BF16 conv state and an fp32
delta-rule state). At LNC 1 the routed experts run the torch paths of
`NF.moe_cte` and `NF.moe_block_tkg`: the BF16 kernels behind them need 2
cores, and the run logs `[lnc1-fallback]` for `moe_cte.shard_on_block` and
`moe_block_tkg`. The tested configuration is a 2,048-token model length and
batched-token limit (single-step prefill), one 2,048-token prefill bucket,
decode buckets of 1 and 4 sequences, greedy on-device sampling, and prefix
caching and asynchronous scheduling off.

### Exceptions

- **Other parallel layouts:** TP degrees other than 16, TP 16 without EP,
  LNC 2 (where the BF16 MoE kernels can run) and more than one node are
  untested on device; TP 1 and 2 run only in the CPU unit tests, on tiny
  random-weight checkpoints.
- **Trn3 and other plugin versions:** untested.
- **Context:** logits are checked on two short prompts (6 and 11 tokens)
  with 16 generated tokens at a 2,048-token model length. The 1,456-token
  serve smoke checks only the lengths and the finish reason. Logit accuracy at
  longer prompts, and model lengths above 2,048 (the config allows 262,144
  positions), are untested.
- **Not supported:** images and video, quantization and the FP8 KV cache,
  prefix caching and speculative decoding (each refused by the factory),
  LoRA and data parallelism.
- **Untested on Neuron:** chunked prefill with segmented prefill, prompt
  embeddings, non-greedy sampling, batch sizes other than 1 and 4. The state
  hand-off between two prefill chunks runs only in the CPU unit tests.
- **Also untested:** checkpoints other than `openbmb/MiniCPM-V-4.7-35B-A3B` at
  the pinned revision, and the offline `LLM(...)` example as written; the
  integration test builds `LLM(...)` with the same parallelism, length and
  LNC arguments.
- **No dataset evaluation (accuracy-benchmark score) and no performance figures.**
