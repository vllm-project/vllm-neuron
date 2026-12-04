# Mamba-1 (Text)

Serve [mamba-130m-hf](https://huggingface.co/state-spaces/mamba-130m-hf)
(`MambaForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. Mamba-1 is a selective state space
model: each of its 24 layers is a gated mixer with a causal depthwise
convolution and a selective scan, and it has no attention. The implementation
is in `src/`, and [src/README.md](src/README.md) describes the architecture,
the state layout, the kernel and the feature status.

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
pip install -e contrib/models/mamba
```

The install adds a `vllm.general_plugins` entry point that registers
`MambaForCausalLM` in every vLLM process, so `vllm serve` and `LLM(...)` find
it with no other setup. vLLM ships its own `MambaForCausalLM`; while this
folder is installed, the entry point replaces vLLM's class for that
architecture, and `pip uninstall vllm-neuron-contrib-mamba` removes the
replacement. vLLM's class declares the model attention-free and keeps its
state in vLLM's Mamba state cache. This implementation instead keeps the state
of each request in the first block of an ordinary paged cache (see
[src/README.md](src/README.md)), which is why it needs 32-token blocks and
cannot use prefix caching.

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 2 at LNC 1 on one `trn2.48xlarge` (2 of
its 128 logical NeuronCores), a 2048-token model length, up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
vllm serve state-spaces/mamba-130m-hf \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 1e76775f628fbf1350fbe4dbb3d971ba64af25a1 \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --block-size 32 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the config and the tokenizer. The plugin's checkpoint
  loader downloads the safetensors files of a Hub id from its default branch;
  to pin the weights as well, pass the directory that
  `huggingface_hub.snapshot_download("state-spaces/mamba-130m-hf", revision="1e76775f628fbf1350fbe4dbb3d971ba64af25a1")`
  returns as the model.
- `--dtype bfloat16` is required: the checkpoint stores FP32 weights, and the
  factory refuses a serving dtype other than BF16.
- `"logical_nc_config": 1` sets LNC 1 explicitly, because a Kubernetes Neuron
  device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.
- `--block-size 32` is the block of the state layout (also the Neuron
  default); the factory refuses another block size.
- `--no-enable-prefix-caching` is required: the factory refuses prefix
  caching.
- `--max-num-batched-tokens` equals the model length, so every prompt is
  prefilled in one step, as in the tests.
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
        "model": "state-spaces/mamba-130m-hf",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/mamba), the
# plugin entry point registers MambaForCausalLM in every vLLM process.
llm = LLM(
    model="state-spaces/mamba-130m-hf",
    revision="1e76775f628fbf1350fbe4dbb3d971ba64af25a1",
    dtype="bfloat16",
    tensor_parallel_size=2,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    block_size=32,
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
`ModelRegistry.register_model("MambaForCausalLM", MambaForCausalLM)` before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)). That
registration reaches vLLM's engine-core and worker processes only through the
default `fork` start method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`,
install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` (see
`test/unit/test_tiny_e2e.py`). `vllm_neuron/envs.py` lists the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 2, LNC 1) | Not tested |

The code in this folder has run on 0.32.0.1.3.0 only, in the Neuron Deep
Learning Container named under Usage: vLLM 0.32.0, transformers 5.17.0, torch
2.13.0, Python 3.14. Everything outside the tested cell is untested, not
known-broken.

## Example Checkpoints

- <https://huggingface.co/state-spaces/mamba-130m-hf> at revision
  `1e76775f628fbf1350fbe4dbb3d971ba64af25a1`, the revision the tests pin.

No other `MambaForCausalLM` checkpoint was run. The factory refuses
`use_bias=True`, a `hidden_act` other than `silu`, a `quantization_config`, a
`neuron_config` quantization other than `bf16`, a serving dtype other than
BF16, a block size other than 32, a KV cache dtype other than BF16, prefix
caching and speculative decoding. The model refuses a tensor-parallel degree
that does not divide the 1,536 mixer channels and the vocabulary of 50,280.

## Testing

### Integration test

The integration test reads the checkpoint from `MAMBA_130M_CHECKPOINT` (a
local directory with the pinned revision), or downloads the JSON and
safetensors files of the pinned revision from the HuggingFace Hub (about
0.5 GB). It serves the model through vLLM on Neuron at TP 2 and LNC 1 on one
`trn2.48xlarge`, batch 1 and batch 4 at a 2048-token model length, and
validates the raw logits of 16 decoded tokens for each of two short prompts
(6 and 11 tokens) against a HuggingFace reference
(`multi_prompt_logit_validation`, FP32 and BF16 HF against Neuron) with the
template's BF16 tolerance map. Batch 4 runs four copies of each prompt. Each
prompt is prefilled in one step. The test asserts `result.passed`: every
prompt passes the two-way check, or the aggregate three-way score passes.
Longer prompts, up to the 2,048-token model length, are untested for
accuracy.

```bash
MAMBA_130M_CHECKPOINT=/data/mamba-130m-hf \
VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    pytest contrib/models/mamba/test/integration/test_model.py \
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
    pytest contrib/models/mamba/test/unit -v
```

- `test_loading.py`: the entry point and the `ModelRegistry` entry; the config
  parse of the pinned `config.json`; the factory refusals of the checkpoint
  config and of the engine settings; the model built on the meta device at
  TP 1, 2, 4 and 8 with the shard shapes of every layer, and refused at TP 5
  and 16; the state cache declaration and binding; the checkpoint mappings;
  the `in_proj` loader at TP 1, 2 and 4; and a TP 2 CPU `load_weights` of a
  tiny random-weight checkpoint.
- `test_state_cache.py`: the state layout in the paged cache: the head count,
  the FP32 round trip through the BF16 K and V blocks, the state block of
  padding rows, and whole-block writes.
- `test_components.py`: one mixer at TP 2 against the HF `MambaMixer` (two
  right-padded prefills, then batched decode with a padding row), a chunked
  prefill against one prefill, and the selective scan NKI kernel in the NKI
  simulator.
- `test_tiny_e2e.py`: a tiny random-weight Mamba checkpoint through
  `LLM(...)` at TP 2: one prompt, two prompts in one decode batch (on Model
  Runner V1 through the NKI kernel in the simulator and through the torch
  loop, and on Model Runner V2 compiled), and a 150-token prompt prefilled in
  three steps. The raw logits of every vocabulary id are checked against FP32
  and BF16 HF `MambaForCausalLM` references.

This folder has no module tests.

### Test layout

Every test reaches the implementation through `test/_local_src.py`, which
loads `src/` by file location under the module name `contrib_mamba_src`, so no
test needs the repository root on `sys.path` or the folder installed.
`test/mamba_test_utils.py` holds the shared helpers. `test/conftest.py` puts
`test/` on `sys.path`, registers the `integration` marker, and shuts down the
plugin's `MPExecutor` worker pool when the session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default `prepend` import mode gives
those files the same module name.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-04)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 2 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `state-spaces/mamba-130m-hf` at the pinned revision
`1e76775f628fbf1350fbe4dbb3d971ba64af25a1`. After the weights load, each of
the 2 ranks uses 0.16 GiB of its 12 GiB of HBM.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU, native backend (the default) | 49 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 2, LNC 1, BF16, batch 1, model length 2,048, single-step prefill, 2 prompts (6 and 11 tokens) × 16 greedy tokens | PASSED in 165.5 s, on the per-prompt two-way check (2/2 prompts) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED in 180.9 s, on the per-prompt two-way check (2/2 prompts) |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,465-token prompt (a synthetic ledger of 54 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,465 prompt tokens, 512 completion tokens (1,977 of the 2,048 positions), `finish_reason` `length`, 11.7 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0188 at token 4 | 0.0211 at token 10 | 0.0254 at token 10 | 0.0219 at token 10 | 0.0000 at token 1 (within 1 ULP) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0208 at token 5 | 0.0208 at token 13 | 0.0233 at token 5 | 0.0221 at token 10 | 0.0000 at tokens 6 and 9 (within 1 ULP) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0188 at token 4 | 0.0211 at token 10 | 0.0254 at token 10 | 0.0219 at token 10 | 0.0000 at token 1 (within 1 ULP) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0214 at token 15 | 0.0219 at token 11 | 0.0238 at token 10 | 0.0238 at token 10 | 0.0000 at token 6 (within 1 ULP) |

Tokens are generated tokens (0 is the first). All 4 batch rows of `[4-2048]`
give the same values. Both cases passed on the per-prompt two-way check, with
both prompts within every bound. Neither aggregate rule passes on its own:
`agg_sigma_ratio` is 1.0903 (`[1-2048]`) and 1.0913 (`[4-2048]`) against 1.0,
and `agg_bc` failed in both. `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2
in both cases; the test asserts only `result.passed`. At each listed
divergence, Neuron's greedy token differs from the top token of the CPU BF16
reference, the gap between the two competing Neuron logits is 0.0000 (within
1 BF16 ULP), and the validation continues along the reference tokens.

Error against the FP32 reference, max over the 16 generated tokens of batch
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0990 (token 2) | 0.0993 (token 2) | 1.00x | 0.4388 (token 2) | 0.4375 (token 2) | 1.00x |
| `[1-2048]` | 2/2 | 0.0694 (token 4) | 0.0709 (token 4) | 1.02x | 0.1541 (token 4) | 0.1521 (token 4) | 0.99x |
| `[4-2048]` | 1/2 | 0.0990 (token 2) | 0.0993 (token 2) | 1.00x | 0.4388 (token 2) | 0.4375 (token 2) | 1.00x |
| `[4-2048]` | 2/2 | 0.0694 (token 4) | 0.0709 (token 4) | 1.02x | 0.1541 (token 4) | 0.1521 (token 4) | 0.99x |

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' in the city of Paris, and the capital of the French Republi'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,'` (the whole output) |
| `def fibonacci(n):` | `'\n    """\n    Compute the Fibonacci number.\n\n    :param n: Th'` |

The long-prompt completion starts
`' The depot in Tbilisi was inspected on day 126. The depot in'`, and its
recorded first 400 and last 200 characters repeat the sentence form
`The depot in <city> was inspected on day <n>.`

### Exceptions

- **Not tested on device:** TP degrees other than 2 (TP 1, 4 and 8 run only
  in the CPU unit tests), LNC 2 (or a preset `NEURON_LOGICAL_NC_CONFIG=2`; the
  run also set the variable to 1), multi-node, Trn3, and vLLM Neuron versions
  other than 0.32.0.1.3.0.
- **Context length:** logit accuracy is validated up to 27 positions (11 + 16)
  only. The long-prompt smoke reaches 1,977 positions with no reference check;
  logit accuracy at longer prompts under the 2,048-token model length, and
  other model lengths, are untested.
- **Not tested:** logit-test batch sizes other than 1 and 4, chunked prefill
  on device (CPU unit tests only) and non-greedy sampling.
- **Not supported:** prefix caching, speculative decoding, quantization, the
  FP8 KV cache, a block size other than 32 (all refused by the factory),
  prompt embeddings (refused by `forward`), LoRA and data parallelism.
- **Also untested:** checkpoints other than `state-spaces/mamba-130m-hf` at the
  pinned revision, and the offline `LLM(...)` example as written.
- **No dataset evaluation and no performance figures.** The serve outputs are
  not checked against a reference.
