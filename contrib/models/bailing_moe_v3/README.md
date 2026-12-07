# BailingMoeV3 (Ling-3.0-tiny)

Serve [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny)
(`BailingMoeV3ForCausalLM`) with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, in BF16 with tensor parallelism. The model is a hybrid
mixture-of-experts text decoder of 24 layers: in each group of four layers,
three are Kimi delta attention (KDA) layers, a linear attention with a
recurrent state for each request, and one is multi-latent attention (MLA)
with a per-head output gate. Layer 0 has a dense MLP; layers 1 to 23 have 128
routed experts (top 8, group-limited sigmoid routing with an expert bias) and
one shared expert. The implementation is in `src/`, and
[src/README.md](src/README.md) describes the architecture, the caches, the
numerics and the feature status.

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
pip install -e contrib/models/bailing_moe_v3
```

The install adds a `vllm.general_plugins` entry point that registers
`BailingMoeV3ForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM 0.32 also has its own
`BailingMoeV3ForCausalLM`; this registration replaces it while the package is
installed. vLLM's class also serves configurations that this implementation
refuses: FP8 checkpoints, a SwiGLU clamp (`expert_swiglu_limit_list`), the
MTP draft layers and pipeline parallelism (see Example Checkpoints).

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 8 at LNC 1 on one `trn2.48xlarge` (8 of
its 128 logical NeuronCores), a 2048-token model length, up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
vllm serve inclusionAI/Ling-3.0-tiny \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 9a98e35fe1c9ee255f78dd64771c7ae15a799481 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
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
  `huggingface_hub.snapshot_download("inclusionAI/Ling-3.0-tiny", revision="9a98e35fe1c9ee255f78dd64771c7ae15a799481")`
  returns as the model.
- `--trust-remote-code` is required: the checkpoint config class
  (`configuration_bailing_moe_v3.py` of the checkpoint) is not part of
  transformers.
- `--dtype bfloat16` is the dtype of the checkpoint; the factory refuses
  another serving dtype.
- `"logical_nc_config": 1` sets LNC 1 explicitly, because a Kubernetes Neuron
  device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`. The checkpoint has
  about 7.9 billion parameters (15.8 GB in BF16); at TP 8 a rank holds about
  2 GB of weights, well inside the 12 GiB of HBM of a logical NeuronCore at
  LNC 1.
- `--no-enable-prefix-caching` is required, and `--max-num-batched-tokens`
  must be at least `--max-model-len`, so that every prompt is prefilled in
  one step: the factory refuses prefix caching and a smaller batched-token
  limit.
- No `--block-size`: the platform sets the block so that one MLA cache page
  holds one KDA state page.
- The two bucket lists compile one prefill graph (2048 tokens; shorter
  prompts are padded to it) and one decode graph (batch 4).
- `all_greedy` selects greedy on-device sampling, which the tests use.
- The first start compiles the Neuron graphs. The two environment variables
  raise vLLM's engine startup timeout and the per-graph compile timeout (600 s
  each by default) for a cold compile.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "inclusionAI/Ling-3.0-tiny",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/bailing_moe_v3),
# the plugin entry point registers BailingMoeV3ForCausalLM in every vLLM
# process.
llm = LLM(
    model="inclusionAI/Ling-3.0-tiny",
    revision="9a98e35fe1c9ee255f78dd64771c7ae15a799481",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=8,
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
`ModelRegistry.register_model("BailingMoeV3ForCausalLM", BailingMoeV3ForCausalLM)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). That registration reaches vLLM's
engine-core and worker processes only through the default `fork` start
method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` (see
`test/unit/test_tiny_e2e.py`). `vllm_neuron/envs.py` lists the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 8, LNC 1) | Not tested |

The code in this folder has run on 0.32.0.1.3.0 only, in the Neuron Deep
Learning Container named under Usage: vLLM 0.32.0, transformers 5.17.0,
Python 3.14. Everything outside the tested cell is untested, not
known-broken.

## Example Checkpoints

- <https://huggingface.co/inclusionAI/Ling-3.0-tiny> at revision
  `9a98e35fe1c9ee255f78dd64771c7ae15a799481`, the revision the tests pin. The
  checkpoint is under the MIT license.

No other checkpoint of this architecture was run. `inclusionAI/Ling-3.0-flash`
is refused: its config has no low-rank query projection (`q_lora_rank`), a
SwiGLU clamp and an MTP layer. [src/README.md](src/README.md) lists every
configuration that the factory refuses.

## Testing

### Integration test

The integration test reads the checkpoint from `BAILING_MOE_V3_CHECKPOINT` (a
local directory with the pinned revision), or downloads the pinned revision
from the HuggingFace Hub (about 16 GB). It serves the model at TP 8 and LNC 1
on one `trn2.48xlarge`, batch 1 and batch 4 (four copies of each prompt) at a
2048-token model length, each prompt prefilled in one step, and compares the
raw logits of 16 decoded tokens for each of three prompts (two short prompts
and one of 1,980 tokens, which crosses 30 boundaries between the 64-token KDA
prefill chunks) with the FP32 and BF16 logits of an independent torch
reference of the HF model, under the template's BF16 tolerance map. It asserts
`result.passed` (every prompt passes the two-way check, or the aggregate
three-way score passes) and, for every prompt, `pp_max_linf_1.5x` and
`pp_max_l2_1.5x`: the largest L∞ and L2 errors of the Neuron logits against
FP32 are below 1.5x those of the CPU BF16 reference.

```bash
BAILING_MOE_V3_CHECKPOINT=/data/Ling-3.0-tiny \
VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    pytest contrib/models/bailing_moe_v3/test/integration/test_model.py \
    -v -s --timeout=10800
```

The test registers the factory itself (it does not need the `pip install`).
The registration reaches the engine processes through the `fork` start
method, so the test fails if `VLLM_WORKER_MULTIPROC_METHOD` selects another
one. The HF remote code of the checkpoint imports the `fla` package, which
needs CUDA, so `test/bailing_moe_v3_reference.py` transcribes the HF math in
plain torch and reads the checkpoint directly; the reference needs about 32 GB
of host memory in FP32.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/bailing_moe_v3/test/unit -v
```

- `test_loading.py`: the entry point, the `ModelRegistry` entry and the
  hybrid interface; the config parse of the pinned config; the factory
  refusals of the checkpoint config and of the engine settings; the model
  built on the meta device at TP 1, 2, 4, 8 and 16 with the shard shapes of
  every layer, and refused at TP 3 and 32; the cache declaration and binding;
  the checkpoint mappings against the tensor names of the pinned checkpoint;
  and a TP 2 CPU `load_weights` of a tiny random-weight checkpoint.
- `test_components.py`: the chunked KDA prefill against the token-by-token
  delta rule; one KDA layer, one MLA layer and one MoE block of the tiny
  checkpoint at TP 1 in FP32 against the torch reference (a right-padded
  prefill, then batched decode with a padding row); and the TP 2 shards of
  each component against TP 1.
- `test_tiny_e2e.py`: the tiny checkpoint through `LLM(...)` at TP 2 on Model
  Runner V2: one 150-token prompt, and two prompts in one decode batch, with
  the NKI simulator on and off. The raw logits of every vocabulary id are
  checked against the FP32 and BF16 torch references.

This folder has no module tests.

### Test layout

Every test reaches the implementation through `test/_local_src.py`, which
loads `src/` by file location under the module name
`contrib_bailing_moe_v3_src`, so no test needs the repository root on
`sys.path` or the folder installed. `test/bailing_moe_v3_test_utils.py` holds
the shared helpers, `test/bailing_moe_v3_reference.py` is the torch reference,
and `test/configuration_bailing_moe_v3.py` is the config class of the tiny
checkpoints (the CPU tests load them with `trust_remote_code=True`, as vLLM
loads the real one). `test/conftest.py` puts `test/` on `sys.path`, registers
the `integration` marker, and shuts down the plugin's `MPExecutor` worker pool
when the session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default `prepend` import mode gives
those files the same module name.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-05)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `inclusionAI/Ling-3.0-tiny` at revision `9a98e35fe1c9ee255f78dd64771c7ae15a799481`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU | 59 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 3 prompts (6, 11 and 1,980 tokens) × 16 greedy tokens | PASSED on the aggregate σ-ratio 0.8345 ≤ 1.0, with the asserted `pp_max_linf_1.5x` and `pp_max_l2_1.5x` at 3/3; per-prompt two-way check 0/3 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED on the aggregate σ-ratio 0.8511 ≤ 1.0, with the asserted `pp_max_linf_1.5x` and `pp_max_l2_1.5x` at 3/3; per-prompt two-way check 0/3 |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/bailing_moe_v3`; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | Passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server; a 1,465-token prompt (a synthetic ledger of 45 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 1,465 prompt tokens, 512 completion tokens (1,977 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | FAILED | 0.0397 (> 0.03) at token 9 | 0.0784 (> 0.05) at token 4 | 0.0814 (> 0.08) at token 4 | 0.0935 (> 0.09) at token 4 | 0.0000 (none) |
| `[1-2048]` | 2/3, printing press | FAILED | 0.0432 (> 0.03) at token 4 | 0.0852 (> 0.05) at token 2 | 0.1117 (> 0.08) at token 2 | 0.1336 (> 0.09) at token 2 | 0.0000 (none) |
| `[1-2048]` | 3/3, weather log (1,980 tokens) | FAILED | 0.0661 (> 0.03) at token 7 | 0.0776 (> 0.05) at token 7 | 0.0796 at token 8 | 0.1168 (> 0.09) at token 1 | 0.0000 (none) |
| `[4-2048]` | 1/3, `The color of the sky is` | FAILED | 0.0350 (> 0.03) at token 4 | 0.0634 (> 0.05) at token 4 | 0.0821 (> 0.08) at token 4 | 0.0821 at token 4 | 0.0000 (none) |
| `[4-2048]` | 2/3, printing press | FAILED | 0.0472 (> 0.03) at token 4 | 0.0780 (> 0.05) at token 2 | 0.1126 (> 0.08) at token 2 | 0.1283 (> 0.09) at token 2 | 0.0000 (none) |
| `[4-2048]` | 3/3, weather log (1,980 tokens) | FAILED | 0.0683 (> 0.03) at token 1 | 0.0759 (> 0.05) at token 7 | 0.0759 at token 7 | 0.1195 (> 0.09) at token 1 | 0.0000 (none) |

Neuron against the CPU BF16 reference, token 0 being the first generated
token; the 4 rows of `[4-2048]` have the same maxima. Every prompt is over at
least one top-K bound, so the per-prompt two-way check is 0/3 in both cases,
and both cases pass on the aggregate σ-ratio (0.8345 and 0.8511, ≤ 1.0) with
the asserted `pp_max_linf_1.5x` and `pp_max_l2_1.5x` at 3/3; `agg_bc` is FAIL
in both.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, batch row 0):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.0927 | 0.0740 | 0.80x | 0.0847 | 0.0512 | 0.60x |
| `[1-2048]` | 2/3 | 0.1118 | 0.1157 | 1.03x | 0.0656 | 0.0723 | 1.10x |
| `[1-2048]` | 3/3 | 0.1129 | 0.0846 | 0.75x | 0.1000 | 0.0948 | 0.95x |
| `[4-2048]` | 1/3 | 0.0927 | 0.0851 | 0.92x | 0.0847 | 0.0549 | 0.65x |
| `[4-2048]` | 2/3 | 0.1118 | 0.1173 | 1.05x | 0.0656 | 0.0725 | 1.11x |
| `[4-2048]` | 3/3 | 0.1129 | 0.0760 | 0.67x | 0.1000 | 0.1011 | 1.01x |

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris.\n\nOkay, the user has provided a straightforward state'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    """\n    Calculate the nth Fibonacci number using an ite'` |

After `Paris.` the checkpoint answers the raw prompt as a user message, as the
FP32 CPU reference does after `The color of the sky is`
(`' blue because of Rayleigh scattering.\n\nOkay, the user is stating a'`).
The long-prompt completion starts `'\n\nHmm, the user wants a detailed report summarizing the ledg'`.

### Exceptions

- **Device:** TP 8 at LNC 1 on one `trn2.48xlarge` only. Other TP degrees
  (CPU unit tests only), LNC 2, multi-node, Trn3 and other plugin versions are
  untested.
- **Two-way bounds:** all three prompts are over the template's top-K bounds
  in both cases (see Logit validation).
- **Context:** logits checked on two short prompts and one prompt of 1,980
  tokens, × 16 tokens, at model length 2,048; the long-prompt serve smoke has
  no reference check. Other model lengths, up to the 131,072 positions of the
  config, are untested.
- **Not supported:** prefix caching, chunked and segmented prefill,
  speculative decoding, quantization, the FP8 KV cache and prompt embeddings
  (all refused); LoRA, data, expert and pipeline parallelism.
- **Untested:** non-greedy sampling, checkpoints other than
  `inclusionAI/Ling-3.0-tiny` at the pinned revision, and the offline
  `LLM(...)` example as written.
- **No dataset evaluation (accuracy-benchmark score) and no performance figures.**
