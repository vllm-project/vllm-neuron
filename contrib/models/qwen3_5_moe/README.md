# Qwen3.5 MoE (Text, Qwen3.5-35B-A3B)

Serve the text model of
[Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)
(`Qwen3_5MoeForConditionalGeneration`) with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, in BF16 with tensor and expert parallelism. The text
model is a hybrid MoE decoder (`qwen3_5_moe_text`): 30 gated-delta-net (GDN)
linear-attention layers with a recurrent state, 10 gated full-attention
layers, and a 256-expert MoE block with a shared expert in each layer. The
vision tower and the multi-token-prediction (MTP) head are not implemented:
the model takes text prompts only. The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the kernels and
the feature status.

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
pip install -e contrib/models/qwen3_5_moe
```

The install adds a `vllm.general_plugins` entry point that runs in every vLLM
process and registers `Qwen3_5MoeForConditionalGeneration`, so `vllm serve`
and `LLM(...)` find the model with no other setup. transformers ships the
`qwen3_5_moe` config class, so `--trust-remote-code` is not needed. vLLM 0.32
ships its own `Qwen3_5MoeForConditionalGeneration`, which also takes images
and video; while this folder is installed, the entry point replaces vLLM's
class for that architecture with this text-only one, and
`pip uninstall vllm-neuron-contrib-qwen3_5_moe` removes the replacement.

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 16 with expert parallelism (EP 16) at
LNC 1 on one `trn2.48xlarge` (16 of its 128 logical NeuronCores), a
2048-token model length, up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=18000 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
vllm serve Qwen/Qwen3.5-35B-A3B \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 2508b2437e382c605eb0fc52b83f5545960f6b4a \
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
  `huggingface_hub.snapshot_download("Qwen/Qwen3.5-35B-A3B", revision="2508b2437e382c605eb0fc52b83f5545960f6b4a")`
  returns as the model.
- `--enable-expert-parallel` splits the 256 experts over the 16 ranks (16
  experts with the full intermediate dim on each rank), which the model's
  `moe_cte` and `moe_block_tkg` path needs. At LNC 1 the vLLM Neuron 0.32
  wrappers of those two kernels run their torch implementation for BF16
  weights (a `[lnc1-fallback]` warning in the log). Without EP each rank
  keeps all experts with a 32-wide intermediate shard, and the routed experts
  run a dense torch path.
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
        "model": "Qwen/Qwen3.5-35B-A3B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/qwen3_5_moe), the
# plugin entry point registers the model in every vLLM process.
llm = LLM(
    model="Qwen/Qwen3.5-35B-A3B",
    revision="2508b2437e382c605eb0fc52b83f5545960f6b4a",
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

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("Qwen3_5MoeForConditionalGeneration", Qwen3_5MoeForConditionalGeneration)`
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

- <https://huggingface.co/Qwen/Qwen3.5-35B-A3B> at revision
  `2508b2437e382c605eb0fc52b83f5545960f6b4a`, the revision the tests pin.
  The checkpoint is published under Apache 2.0.

No other `Qwen3_5MoeForConditionalGeneration` checkpoint was run.
`Qwen/Qwen3.6-35B-A3B` has the same architecture and the same text-model
geometry, and is untested. The factory refuses a text config other than
`qwen3_5_moe_text` (for example the dense `qwen3_5_text`), a dtype other than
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

The integration test reads the checkpoint from `QWEN3_5_MOE_CHECKPOINT` (a
local directory with the pinned revision), or downloads the JSON, tokenizer
and safetensors files of the pinned revision from the HuggingFace Hub (about
72 GB). It serves the model through vLLM on Neuron at TP 16 with EP 16 and
LNC 1 on one `trn2.48xlarge`, batch 1 and batch 4 at a 2048-token model
length, and validates the raw logits of 16 decoded tokens for each of two
short prompts (6 and 11 tokens) against a HuggingFace reference
(`multi_prompt_logit_validation`, FP32 and BF16 HF against Neuron) with the
template's BF16 tolerance map. The reference is the text model of the
checkpoint loaded as the `Qwen3_5MoeForCausalLM` of transformers
(`load_text_stack_reference` in `test/qwen3_5_moe_test_utils.py`); it needs
about 140 GB of host memory for the FP32 pass. Batch 4 runs four copies of
each prompt. Each prompt is prefilled in one step. The test asserts
`result.passed`: every prompt passes the two-way check, or the aggregate
three-way score passes. It also asserts, for every prompt, that the largest
L-inf and L2 errors of the Neuron logits against FP32 are below 1.5x those
of the CPU BF16 reference (`pp_max_linf_1.5x`, `pp_max_l2_1.5x`). Longer
prompts, up to the 2048-token model length, are untested for accuracy.

```bash
QWEN3_5_MOE_CHECKPOINT=/data/qwen3.5-35b-a3b \
VLLM_ENGINE_READY_TIMEOUT_S=18000 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
    pytest contrib/models/qwen3_5_moe/test/integration/test_model.py \
    -v -s --timeout=10800
```

`--timeout` comes from the `pytest-timeout` plugin; drop it if the plugin is
not installed. The test registers the factory itself (it does not need the
`pip install`). The registration reaches the engine processes through the
`fork` start method, so the test fails if `VLLM_WORKER_MULTIPROC_METHOD`
selects another one.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen3_5_moe/test/unit -v
```

Result on the 0.32.0.1.3.0 image (host CPU): 48 passed, 0 failed, 0 skipped.

- `test_loading.py` (34 tests): the entry point, the `ModelRegistry`
  entry, the replacement of vLLM's class and the hybrid flags; the config
  parse of the pinned `config.json`; the config, factory and engine-setting
  refusals; the recurrent state geometry at TP 16 from the model and from
  the factory; the model built on the meta device at TP 1, 2, 4, 8 and 16
  with the shard shapes of each layer type and the KV cache declaration, and
  refused at TP 3 and 32; the checkpoint mappings against the tensor names of
  the HF text model.
- `test_model_cpu.py` (12 tests): a tiny random-weight checkpoint
  in the layout of the real one, loaded through `load_weights` and run with
  step metadata in the Model Runner V2 format: a prefill in one step or in
  two chunks (the second chunk reads the state and the KV cache of the
  first), then four decode steps with a pad row (pad slot -1, null state
  page). In FP32 at TP 1, TP 2 and TP 2 with EP 2, the logits of every step
  match HF `Qwen3_5MoeForCausalLM` within 1e-4 of the largest logit. At TP 2
  with EP 2 on a checkpoint whose expert intermediate dim selects the MoE
  kernel paths (`moe_cte` in prefill, `moe_block_tkg` in decode), batch 1 and
  4 (the requests prefilled in one step, then decoded together) match HF in
  FP32 within the same bound. In BF16 at TP 2, the NKI kernels in the
  simulator (`NKI_SIMULATOR=1`) and the torch paths stay within 5x the HF
  BF16 error against HF FP32.
- `test_tiny_e2e.py` (2 tests): a tiny checkpoint through `LLM(...)`
  on Model Runner V2 at TP 2, without and with expert parallelism: two
  prompts (37 and 42 tokens) prefilled and decoded together, 4 greedy tokens
  each, the raw logits of every vocabulary id against FP32 and BF16 HF
  references (at most 5x the BF16 error). Its checkpoint routes each token to
  all 8 experts, so BF16 rounding cannot flip a top-k choice;
  `test_model_cpu.py` checks the top-2 routing in FP32.

This folder has no module tests.

### Test layout

Every test reaches the implementation through `test/_local_src.py`, which
loads `src/` by file location under the module name `contrib_qwen3_5_moe_src`,
so no test needs the repository root on `sys.path` or the folder installed.
`test/qwen3_5_moe_test_utils.py` holds the pinned config, the HF reference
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
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16, with EP 16 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `Qwen/Qwen3.5-35B-A3B` at the pinned revision
`2508b2437e382c605eb0fc52b83f5545960f6b4a`; the integration test read it
from a local snapshot of that revision through `QWEN3_5_MOE_CHECKPOINT`. The
integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1`,
`VLLM_ENGINE_READY_TIMEOUT_S=18000` and
`NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200` in the environment, and every rank
reported LNC 1. The server ran the serve command under Usage after
`pip install --no-deps -e contrib/models/qwen3_5_moe`. After the weights
load, each of the 16 ranks uses 4.15 GiB of its 12 GiB of HBM. The platform
set the attention block size to 160 tokens and padded the recurrent state
page by 22.14% to the size of an attention page.

At LNC 1, the vLLM Neuron 0.32 wrappers of both MoE kernels refuse BF16
weights and log a `[lnc1-fallback]` warning on every rank:
`moe_cte.shard_on_block` ("the non-MX kernel needs 2 cores") and
`moe_block_tkg` ("non-MX weights need 2 cores"). In this run the routed
experts therefore ran the torch implementation of each wrapper, in prefill and
in decode.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU | 48 passed, 0 failed, 0 skipped (34 in `test_loading.py`, 12 in `test_model_cpu.py`, 2 in `test_tiny_e2e.py`) |
| `test_model_accuracy[1-2048]` | TP 16 with EP 16, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts (6 and 11 tokens) × 16 greedy tokens | PASSED in 581.7 s (with the graph compile), on the aggregate `agg_sigma_ratio` 0.7837 ≤ 1.0; per-prompt two-way check 1/2 prompts; asserted `pp_max_linf_1.5x` and `pp_max_l2_1.5x` 2/2 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED in 733.1 s (with the graph compile), on the aggregate `agg_sigma_ratio` 0.8177 ≤ 1.0; per-prompt two-way check 1/2 prompts; asserted `pp_max_linf_1.5x` and `pp_max_l2_1.5x` 2/2 |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,456-token prompt (a synthetic ledger of 45 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,456 prompt tokens, 512 completion tokens (1,968 of the 2,048 positions), `finish_reason` `length`, 18.2 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0095 at token 1 | 0.0181 at token 11 | 0.0493 at token 5 | 0.0539 at token 0 | 0.1250 at token 8 (within 1 ULP) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | FAILED | 0.0300 (> 0.03) at token 5 | 0.0300 at token 5 | 0.0357 at token 1 | 0.0386 at token 1 | 0.3750 (> 1 ULP) at token 14 |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0127 at token 9 | 0.0196 at token 11 | 0.0485 at token 5 | 0.0539 at token 0 | 0.0000 at token 8, rows 0 and 1 (within 1 ULP) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | FAILED | 0.0344 (> 0.03) at token 5, rows 0 and 3 | 0.0344 at token 5 | 0.0377 at token 9 | 0.0449 at token 9 | 0.2500 (> 1 ULP) at token 14, rows 0 to 2 |

Tokens are generated tokens (0 is the first); rows are the batch rows of
`[4-2048]` (64 tokens per prompt, 4 × 16). Prompt 1 passes the two-way check
in both cases. Prompt 2 fails it in both cases, on two tokens. At generated
token 5 its K5 error is over 0.03 (the log rounds the `[1-2048]` value to
0.0300). At generated token 14 the Neuron greedy token is not the CPU BF16
reference token, and the Neuron logits of the two tokens are 0.3750 apart in
`[1-2048]` and 0.2500 apart in rows 0 to 2 of `[4-2048]`, over the 1-ULP
bound (0.1250 in row 3, within it). At that token the Neuron error
against FP32 is below the CPU BF16 error (L-inf 0.0098 against 0.0202 in
`[1-2048]`, 0.0110 against 0.0202 in row 0 of `[4-2048]`). The validation
goes on along the reference tokens. At generated token 8 of prompt 1 the
greedy tokens also differ, within the bound: the Neuron logits are 0.1250
apart in `[1-2048]` and equal in rows 0 and 1 of `[4-2048]`. The 4 rows of
`[4-2048]` do not give identical values for prompt 2: its largest K5 error is
0.0344, 0.0247, 0.0297 and 0.0344 in rows 0 to 3.

Both cases passed on the aggregate `agg_sigma_ratio`, 0.7837 for
`[1-2048]` and 0.8177 for `[4-2048]` (≤ 1.0), with the per-prompt two-way
check at 1/2 prompts; `agg_bc` failed in both. The test also asserts the
per-prompt checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which compare the
largest Neuron error of a prompt over all its tokens and batch rows with 1.5x
the largest CPU BF16 error: both are 2/2 in both cases. The per-token checks
are not asserted: `pp_tok_linf_1.5x` is 1/2 in both cases and
`pp_tok_l2_1.5x` is 2/2 for `[1-2048]` and 1/2 for `[4-2048]`; on single
tokens of prompt 2 the Neuron L-inf error reaches 1.55x the CPU BF16 error
(`[1-2048]`, token 2) and 2.26x (`[4-2048]`, row 0, token 9).

Error against the FP32 reference, max over the 16 generated tokens of batch
row 0 (the log lists the per-token errors of row 0 only):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0501 (token 5) | 0.0394 (token 0) | 0.79x | 0.0568 (token 0) | 0.0467 (token 0) | 0.82x |
| `[1-2048]` | 2/2 | 0.0340 (tokens 0 and 5) | 0.0422 (token 2) | 1.24x | 0.0630 (token 5) | 0.0488 (token 9) | 0.77x |
| `[4-2048]` | 1/2 | 0.0501 (token 5) | 0.0394 (token 0) | 0.79x | 0.0568 (token 0) | 0.0467 (token 0) | 0.82x |
| `[4-2048]` | 2/2 | 0.0340 (tokens 0 and 5) | 0.0430 (token 9) | 1.26x | 0.0630 (token 5) | 0.0693 (token 9) | 1.10x |

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris.\nThe capital of France is Paris.\nThe capital of Franc'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output, 32 characters) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return []\n    elif n == 1:\n        r'` |

The first output repeats the line `The capital of France is Paris.` up to the
32-token limit. The long-prompt completion starts
`'\n\n<think>\n\n</think>\n\n# Depot Trade Ledger Summary Report\n\nTh'` and
goes on with a depot-by-depot list of the records until the 512-token limit.
The serve outputs are not checked against a reference.

### Model configuration

The architecture class is `Qwen3_5MoeForConditionalGeneration`
(`src/factory.py` validates the config and builds `src/model.py`). At TP 16
each rank holds 1 query head of the attention layers (each of the 2 KV heads
is on 8 ranks), 1 GDN key head and 2 GDN value heads, 16 of the 256 experts
(EP 16), 32 of the 512 shared-expert channels and 15,520 vocabulary rows,
4.14 GiB of BF16 weights per rank, with 12 GiB of HBM per rank at LNC 1.
The recurrent state of a GDN layer takes one 134,144-byte page per request on
each rank (a BF16 conv state and an fp32 delta-rule state).

### Exceptions

- **Prompt 2 is outside the two-way bounds** in both cases: K5 over 0.03 at
  generated token 5, and a greedy token that differs from the CPU BF16
  reference by more than 1 ULP at generated token 14. The cases pass on the
  aggregate `agg_sigma_ratio` and on the asserted per-prompt FP32 checks.
- **MoE kernels:** at LNC 1 the routed experts run the torch implementation
  of the `moe_cte` and `moe_block_tkg` wrappers. The NKI MoE kernels, which
  need LNC 2 for BF16 weights, did not run on device.
- **Device:** TP 16 with EP 16, LNC 1, one `trn2.48xlarge` only. Not tested
  on device: other TP degrees (TP 1 and 2 run only in the CPU unit tests, on
  a tiny random-weight checkpoint), TP 16 without EP, LNC 2, LNC 1 set
  through `"logical_nc_config"` alone (without `NEURON_LOGICAL_NC_CONFIG=1`),
  more than one node, Trn3 and vLLM Neuron versions other than 0.32.0.1.3.0.
- **Context:** logit accuracy is validated up to 27 positions (11 + 16) only.
  The long-prompt smoke reaches 1,968 positions with no reference check;
  logit accuracy at longer contexts under the 2,048-token model length is
  untested. Model lengths above 2,048 are untested; the config allows
  262,144 positions.
- **Not supported:** images and video, the MTP head and speculative decoding,
  quantization and the FP8 KV cache, prefix caching (each refused by the
  factory, or not loaded), LoRA and data parallelism.
- **Untested on Neuron:** chunked prefill with segmented prefill, prompt
  embeddings, non-greedy sampling. The state hand-off between two prefill
  chunks runs only in the CPU unit tests.
- **Also untested:** logit-test batch sizes other than 1 and 4, checkpoints
  other than `Qwen/Qwen3.5-35B-A3B` at the pinned revision (for example
  `Qwen/Qwen3.6-35B-A3B`), and the offline `LLM(...)` example as written.
- **No dataset evaluation (accuracy-benchmark score) and no performance figures.**
