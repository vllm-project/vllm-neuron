# Qwen3-Next (Qwen3-Coder-Next)

Serve [Qwen3-Coder-Next](https://huggingface.co/Qwen/Qwen3-Coder-Next)
(`Qwen3NextForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor and expert parallelism. Qwen3-Next is a hybrid MoE
decoder: 36 gated-delta-net (GDN) linear-attention layers with a recurrent
state, 12 gated full-attention layers, and a 512-expert MoE block with a
shared expert in each layer (80B parameters, about 3B active per token). The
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
pip install -e contrib/models/qwen3_next
```

The install adds a `vllm.general_plugins` entry point that registers
`Qwen3NextForCausalLM` in every vLLM process, so `vllm serve` and `LLM(...)`
find the model with no other setup. vLLM 0.32 ships its own
`Qwen3NextForCausalLM`; while this folder is installed, the entry point
replaces vLLM's class for that architecture with the Neuron one, and
`pip uninstall vllm-neuron-contrib-qwen3_next` removes the replacement.
vLLM's class also serves quantized checkpoints, LoRA and speculative
decoding; the Neuron class refuses quantized checkpoints and speculative
decoding, and does not implement LoRA.

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 16 with expert parallelism (EP 16) at
LNC 2 on one `trn2.48xlarge` (16 of its 64 logical NeuronCores), a
2048-token model length, up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=18000 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
vllm serve Qwen/Qwen3-Coder-Next \
    --host 127.0.0.1 \
    --port 8000 \
    --revision a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --enable-expert-parallel \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the config and the tokenizer. The plugin's checkpoint
  loader downloads the safetensors files of a Hub id from its default branch;
  to pin the weights as well, pass the directory that
  `huggingface_hub.snapshot_download("Qwen/Qwen3-Coder-Next", revision="a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb")`
  returns as the model.
- `--tensor-parallel-size 16` is the largest degree that divides the 16
  attention heads and the 16 GDN key heads.
- `--enable-expert-parallel` splits the 512 experts over the 16 ranks (32
  experts with the full intermediate dim on each rank), which the MoE kernels
  need. Without it each rank keeps all experts with a 32-wide intermediate
  shard, and the routed experts run a dense torch path.
- `"logical_nc_config": 2` selects LNC 2 (the vLLM Neuron 0.32 default is
  LNC 1). A rank then has 24 GiB of HBM for about 10 GB of BF16 weights, and
  the `moe_cte` and `moe_tkg` kernels run: for BF16 weights they need 2
  physical cores, and at LNC 1 the routed experts take torch paths.
- The model is hybrid, so vLLM Neuron serves it on Model Runner V2 with a
  recurrent state cache. The platform sets the KV block size so that an
  attention page holds one recurrent state page; do not pass `--block-size`.
- `--no-enable-prefix-caching` is required: the factory refuses prefix
  caching, because the GDN layers do not save intermediate state
  checkpoints.
- `--max-num-batched-tokens` equals the model length, so every prompt is
  prefilled in one step. Without segmented prefill
  (`kv_segment_size_buckets`), the factory refuses a smaller value.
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
        "model": "Qwen/Qwen3-Coder-Next",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/qwen3_next), the
# plugin entry point registers Qwen3NextForCausalLM in every vLLM process.
llm = LLM(
    model="Qwen/Qwen3-Coder-Next",
    revision="a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb",
    dtype="bfloat16",
    tensor_parallel_size=16,
    enable_expert_parallel=True,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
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
`ModelRegistry.register_model("Qwen3NextForCausalLM", Qwen3NextForCausalLM)`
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
| Trn2 | Working (TP 16 with EP 16, LNC 2) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/Qwen/Qwen3-Coder-Next> at revision
  `a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb`, the revision the tests pin.
  The checkpoint is published under Apache 2.0.

No other `Qwen3NextForCausalLM` checkpoint was run;
`Qwen/Qwen3-Next-80B-A3B-Instruct` has the same architecture and is
untested. The factory refuses a dtype other than bfloat16, a
`quantization_config` (for example `Qwen/Qwen3-Coder-Next-FP8`), a
`neuron_config` quantization other than `bf16`, tied embeddings, attention
biases, a RoPE type other than the default, a head_dim of 128 or less, dense
MLP layers (`mlp_only_layers` or a `decoder_sparse_step` other than 1),
`norm_topk_prob` false, a layer type other than `linear_attention` and
`full_attention`, speculative decoding, prefix caching, an FP8 KV cache and a
recurrent state dtype other than BF16 (conv) and float32 (delta rule). The
model refuses a tensor-parallel degree that does not divide the 16 attention
heads, the 16 GDN key heads, the 512 experts, the expert and shared-expert
intermediate dims (512) and the vocabulary, or that is neither a divisor nor
a multiple of the 2 KV heads.

## Testing

### Integration test

The integration test reads the checkpoint from `QWEN3_NEXT_CHECKPOINT` (a
local directory with the pinned revision), or downloads the JSON, tokenizer
and safetensors files of the pinned revision from the HuggingFace Hub (about
160 GB). It serves the model through vLLM on Neuron at TP 16 with EP 16 and
LNC 2 on one `trn2.48xlarge`, batch 1 and batch 4 at a 2048-token model
length, and validates the raw logits of 16 decoded tokens for each of two
short prompts (6 and 11 tokens) against a HuggingFace reference (`multi_prompt_logit_validation`,
FP32 and BF16 HF against Neuron) with the template's BF16 tolerance map. The
reference is the transformers `Qwen3NextForCausalLM` on the host CPU; it
needs about 320 GB of host memory for the FP32 pass. Batch 4 runs four copies
of each prompt. Each prompt is prefilled in one step. The test asserts
`result.passed`: every prompt passes the two-way check, or the aggregate
three-way score passes. Longer prompts, up to the 2048-token model length,
are untested for accuracy.

```bash
QWEN3_NEXT_CHECKPOINT=/data/qwen3-coder-next \
VLLM_ENGINE_READY_TIMEOUT_S=18000 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
    pytest contrib/models/qwen3_next/test/integration/test_model.py \
    -v -s --timeout=14400
```

The test registers the factory itself (it does not need the `pip install`).
The registration reaches the engine processes through the `fork` start
method, so the test fails if `VLLM_WORKER_MULTIPROC_METHOD` selects another
one.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen3_next/test/unit -v
```

Result on the 0.32.0.1.3.0 image (host CPU): 55 passed, 0 failed, 0 skipped.

- `test_loading.py` (41 tests): the entry point, the
  `ModelRegistry` entry and the hybrid flags; the config parse of the pinned
  `config.json`; the config, factory and engine-setting refusals; the
  recurrent state geometry at TP 16 from the model and from the factory; the
  model built on the meta device at TP 1, 2, 4, 8 and 16, with and without
  EP, with the shard shapes of each layer type and the KV cache declaration,
  and refused at TP 3 and 32; the checkpoint mappings at TP 16 against the
  74,391 tensor names of the checkpoint (from the HF model on the meta
  device, in the per-expert layout of the checkpoint): each rank reads only
  its own experts, and the 16 EP ranks together read every tensor.
- `test_model_cpu.py` (12 tests): a tiny random-weight checkpoint in
  the layout of the real one, loaded through `load_weights` and run with step
  metadata in the Model Runner V2 format: a prefill in one step or in two
  chunks (the second chunk reads the state and the KV cache of the first),
  then four decode steps with a pad row (pad slot -1, null state page). In
  FP32 at TP 1, TP 2 and TP 2 with EP 2, the logits of every step match HF
  `Qwen3NextForCausalLM` within 1e-4 of the largest logit; with EP 2 a
  prefill step takes the `moe_cte` path and a decode step the dense torch
  path. In BF16 at TP 2 with EP 2 and LNC 2, the NKI kernels in the
  simulator (`NKI_SIMULATOR=1`: `moe_cte` in prefill, the all-expert
  `moe_tkg` in decode) and the torch paths stay within 5x the HF BF16 error
  against HF FP32, with top-2 routing over 8 experts and with the real
  model's top-10 over 16 experts.
- `test_tiny_e2e.py` (2 tests): a tiny checkpoint through `LLM(...)`
  on Model Runner V2 at TP 2, without and with expert parallelism: two
  prompts (37 and 42 tokens) prefilled and decoded together, 4 greedy tokens
  each, the raw logits of every vocabulary id against FP32 and BF16 HF
  references (at most 5x the BF16 error). Its checkpoint routes each token to
  all 8 experts, so BF16 rounding cannot flip a top-k choice;
  `test_model_cpu.py` checks the top-2 and the top-10 routing.

This folder has no module tests.

### Test layout

Every test reaches the implementation through `test/_local_src.py`, which
loads `src/` by file location under the module name `contrib_qwen3_next_src`,
so no test needs the repository root on `sys.path` or the folder installed.
`test/qwen3_next_test_utils.py` holds the pinned config, the checkpoint
tensor names, the HF reference loader and the tiny checkpoint.
`test/conftest.py` puts `test/` on `sys.path`, registers the `integration`
marker, and shuts down the plugin's `MPExecutor` worker pool when the session
ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default `prepend` import mode gives
those files the same module name.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-05)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 16, with EP 16 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `Qwen/Qwen3-Coder-Next` at the pinned revision
`a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb`; the integration test read it
from a local snapshot of that revision through `QWEN3_NEXT_CHECKPOINT`. The
integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=2`,
`VLLM_ENGINE_READY_TIMEOUT_S=18000` and
`NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200` in the environment. The server ran
the serve command under Usage after
`pip install --no-deps -e contrib/models/qwen3_next`. After the weights load,
each of the 16 ranks uses 9.45 GiB of its 24 GiB of HBM. The platform set the
attention block size to 160 tokens and padded the recurrent state page by
22.14% to the size of an attention page.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU | 55 passed, 0 failed, 0 skipped (41 in `test_loading.py`, 12 in `test_model_cpu.py`, 2 in `test_tiny_e2e.py`) |
| `test_model_accuracy[1-2048]` | TP 16 with EP 16, LNC 2, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts (6 and 11 tokens) × 16 greedy tokens | PASSED in 863.5 s (with the HF reference pass and the graph compile), on the per-prompt two-way check (2/2 prompts) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED in 793.0 s (with the graph compile), on the per-prompt two-way check (2/2 prompts) |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,447-token prompt (a synthetic ledger of 46 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens (1,959 tokens of the 2,048-token model length), `finish_reason` `length`, 25.6 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0171 at token 0 | 0.0306 at token 11 | 0.0326 at token 11 | 0.0462 at token 11 | 0.0000 (no divergence) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0239 at token 2 | 0.0365 at token 13 | 0.0365 at token 13 | 0.0367 at token 7 | 0.0000 (no divergence) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0171 at token 0 | 0.0299 at token 14 | 0.0368 at token 14 | 0.0402 at token 3 | 0.0000 (no divergence) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0293 at token 3 | 0.0293 at token 3 | 0.0301 at token 0 | 0.0351 at token 7 | 0.0000 (no divergence) |

Tokens are generated tokens (0 is the first). All 4 batch rows of `[4-2048]`
give the same values (64 tokens per prompt, 4 × 16). Both cases passed on the
per-prompt two-way check, with both prompts within every bound. The aggregate
`agg_sigma_ratio` is 0.8420 for `[1-2048]` and 0.9224 for `[4-2048]`, also
within the 1.0 bound, so it would pass each case as well; `agg_bc` failed in
both. `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both cases. The
per-token checks `pp_tok_linf_1.5x` and `pp_tok_l2_1.5x` are 1/2 in both: on
single tokens of prompt 1 the Neuron L-inf error reaches 5.01x the CPU BF16
error (`[1-2048]`, token 11) and 3.66x (`[4-2048]`, token 14). The test
asserts only `result.passed`.

Error against the FP32 reference, max over the 16 generated tokens of batch
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0435 (token 3) | 0.0498 (token 11) | 1.14x | 0.0766 (token 10) | 0.0629 (token 11) | 0.82x |
| `[1-2048]` | 2/2 | 0.0598 (token 14) | 0.0571 (token 14) | 0.95x | 0.0594 (token 3) | 0.0553 (token 14) | 0.93x |
| `[4-2048]` | 1/2 | 0.0435 (token 3) | 0.0360 (token 14) | 0.83x | 0.0766 (token 10) | 0.0702 (token 10) | 0.92x |
| `[4-2048]` | 2/2 | 0.0598 (token 14) | 0.0560 (token 14) | 0.94x | 0.0594 (token 3) | 0.0588 (token 3) | 0.99x |

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. The capital of Germany is Berlin. The capital of Ita'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output, 32 characters) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return []\n    elif n == 1:\n        r'` |

The long-prompt completion starts
`' The ledger contains 46 records across 12 depots. The most c'` and then
repeats sentences about the most common item, note and depot until the
512-token limit. The serve outputs are not checked against a reference.

### Model configuration

The architecture class is `Qwen3NextForCausalLM` (`src/factory.py` validates
the config and builds `src/model.py`). At TP 16 each rank holds 1 query head
of the attention layers (each of the 2 KV heads is on 8 ranks), 1 GDN key
head and 2 GDN value heads, 32 of the 512 experts (EP 16), 32 of the 512
shared-expert channels and 9,496 vocabulary rows, about 10 GB of BF16 weights
per rank, with 24 GiB of HBM per rank at LNC 2. The recurrent state of a GDN
layer takes one 134,144-byte page per request on each rank (a BF16 conv state
and an fp32 delta-rule state).

### Exceptions

- **Device:** TP 16 with EP 16, LNC 2, one `trn2.48xlarge` only. Not tested
  on device: other TP degrees (TP 1 and 2 run only in the CPU unit tests, on
  a tiny random-weight checkpoint), TP 16 without EP, LNC 1, LNC 2 set
  through `"logical_nc_config"` alone (without `NEURON_LOGICAL_NC_CONFIG=2`),
  more than one node, Trn3 and vLLM Neuron versions other than 0.32.0.1.3.0.
- **Context:** logit accuracy is validated only on the two short prompts (6
  and 11 tokens) with 16 generated tokens each. The long-prompt smoke runs a
  1,959-token sequence with no reference check; logit accuracy at longer
  contexts under the 2,048-token model length is untested. Model lengths
  above 2,048 are untested; the config allows 262,144 positions.
- **Not supported:** quantized checkpoints (including
  `Qwen/Qwen3-Coder-Next-FP8`) and the FP8 KV cache, prefix caching and
  speculative decoding (each refused by the factory), LoRA and data
  parallelism.
- **Untested on Neuron:** chunked prefill with segmented prefill, prompt
  embeddings, non-greedy sampling. The state hand-off between two prefill
  chunks runs only in the CPU unit tests.
- **Also untested:** logit-test batch sizes other than 1 and 4, checkpoints
  other than `Qwen/Qwen3-Coder-Next` at the pinned revision (for example
  `Qwen/Qwen3-Next-80B-A3B-Instruct`), and the offline `LLM(...)` example as
  written.
- **No dataset evaluation (accuracy-benchmark score) and no performance figures.**
