# PLaMo-2 (Text)

Serve [PLaMo-2 1B](https://huggingface.co/pfnet/plamo-2-1b)
(`Plamo2ForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. PLaMo-2 is a hybrid decoder: 8 of
its 16 layers have a Mamba-2 mixer and 8 have an attention mixer with one KV
head. The implementation is in `src/`, and [src/README.md](src/README.md)
describes the architecture, the recurrent state, the kernels and the feature
status.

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
pip install -e contrib/models/plamo2
```

The install adds a `vllm.general_plugins` entry point that registers
`Plamo2ForCausalLM` in every vLLM process, so `vllm serve` and `LLM(...)` find
it with no other setup. vLLM 0.32 has no `Plamo2ForCausalLM` of its own.

PLaMo-2 is a hybrid model, so vLLM Neuron serves it on Model Runner V2, which
keeps a recurrent state page for each request in each Mamba layer.

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 8 at LNC 1 on one `trn2.48xlarge` (8 of
its 128 logical NeuronCores), a 2048-token model length, up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
vllm serve pfnet/plamo-2-1b \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 92c75fd6eea9018bcb9c33ee8921589febe071fa \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --block-size 512 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the config, the tokenizer and their remote code. The
  plugin's checkpoint loader downloads the safetensors files of a Hub id from
  its default branch; to pin the weights as well, pass the directory that
  `huggingface_hub.snapshot_download("pfnet/plamo-2-1b", revision="92c75fd6eea9018bcb9c33ee8921589febe071fa")`
  returns as the model.
- `--trust-remote-code` is required: the config class and the tokenizer of the
  checkpoint are remote code. The tokenizer imports `numba`.
- `--dtype bfloat16` serves the float32 checkpoint in BF16.
- `"logical_nc_config": 1` sets LNC 1 explicitly, because a Kubernetes Neuron
  device plugin can set `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-model-len 2048` is the attention window of PLaMo-2. The attention
  layers apply no window mask, so the factory refuses a longer model length.
- `--max-num-batched-tokens` equals the model length, so every prompt is
  prefilled in one step. The factory refuses a smaller value, segmented
  prefill and prefix caching, so `--no-enable-prefix-caching` is required
  (vLLM turns prefix caching on for a hybrid model by default).
- `--block-size 512`: at TP 8 a Mamba state page is 137,216 bytes and one
  attention token is 512 bytes, so a 512-token attention block holds one
  state page. vLLM raises a smaller block to the smallest one that holds a
  state page.
- The two bucket lists compile one prefill graph (2048 tokens; shorter
  prompts are padded to it) and one decode graph (batch 4). Prefill is
  sequence-parallel, so the prefill bucket must be a multiple of the TP degree.
- `all_greedy` selects greedy on-device sampling, which the tests use.
- The first start compiles the Neuron graphs. The two environment variables
  raise vLLM's engine startup timeout and the per-graph compile timeout (600 s
  each by default) for a cold compile.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "pfnet/plamo-2-1b",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/plamo2), the
# plugin entry point registers Plamo2ForCausalLM in every vLLM process.
llm = LLM(
    model="pfnet/plamo-2-1b",
    revision="92c75fd6eea9018bcb9c33ee8921589febe071fa",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    block_size=512,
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
`ModelRegistry.register_model("Plamo2ForCausalLM", Plamo2ForCausalLM)` before
you construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)).
That registration reaches vLLM's engine-core and worker processes only through
the default `fork` start method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`,
install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` (see
`test/unit/test_tiny_e2e.py`). Model Runner V2 compiles the model on CPU as
well, so do not pass `enforce_eager=True`: a hybrid model with it fails at
startup. `vllm_neuron/envs.py` lists the `VLLM_NEURON_*` environment
variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 8, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only (vLLM
0.32.0, transformers 5.17.0, torch 2.13.0, Python 3.14). Everything outside
the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/pfnet/plamo-2-1b> at revision
  `92c75fd6eea9018bcb9c33ee8921589febe071fa`, the revision the tests pin. The
  checkpoint is published under Apache 2.0.

No other `Plamo2ForCausalLM` checkpoint was run. The factory refuses a
checkpoint dtype other than float32 and bfloat16, `mamba_enabled=False`, a
non-empty `full_attention_idx`, quantized evaluation (`eval_attention_n_bit`,
`eval_mlp_n_bit`), an `image_feature_size`, a `quantization_config`, a
`neuron_config` quantization other than `bf16`, a KV cache dtype other than
BF16, a model length above `attention_window_size`, prefix caching, segmented
prefill and a prefill in more than one step. The model refuses a
tensor-parallel degree that does not divide the 16 query heads, the 32 Mamba
heads, the 8,192 MLP columns and the vocabulary, that is neither a multiple
nor a divisor of the KV head count, or that leaves an odd query head count on
a rank.

## Testing

### Integration test

The integration test reads the checkpoint from `PLAMO2_1B_CHECKPOINT` (a local
directory with the pinned revision), or downloads the JSON, safetensors and
remote code files and `tokenizer.jsonl` of the pinned revision from the
HuggingFace Hub (about 5.2 GB). It serves the model through vLLM on Neuron at
TP 8 and LNC 1 on one `trn2.48xlarge`, batch 1 and batch 4 at a 2048-token
model length, and validates the raw logits of 16 decoded tokens for each of
two short prompts (6 and 8 tokens, each prefilled in one step; batch 4 runs
four copies of each) with `multi_prompt_logit_validation`, FP32 and BF16 CPU
reference against Neuron, and the template's BF16 tolerance map. The HF
remote code needs the `mamba_ssm` and `causal_conv1d` packages, so the
reference is `test/plamo2_reference.py`, a plain torch transcription of the
HF math that reads the checkpoint. The test asserts `result.passed`: every
prompt passes the two-way check, or one of the aggregate three-way checks
(σ-ratio ≤ 1.0, `agg_bc`) passes. Longer prompts, up to the 2048-token model
length, are untested for accuracy.

```bash
PLAMO2_1B_CHECKPOINT=/data/plamo-2-1b \
VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    pytest contrib/models/plamo2/test/integration/test_model.py \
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
    pytest contrib/models/plamo2/test/unit -v
```

- `test_loading.py`: the entry point and the hybrid model interface; the
  config parse of the pinned `config.json`; the factory refusals; the model
  built on the meta device at TP 1, 2, 4 and 8 with the shard shapes of every
  layer, and refused at TP 3 and 16; the KV cache and recurrent state
  declaration and the state page size at TP 8, with `bind_kv_cache` on state
  views carved as the runner carves them; the checkpoint mappings; and a TP 2
  CPU `load_weights` of a tiny random-weight checkpoint.
- `test_components.py`: the Mamba-2 operations against a step-by-step
  recurrence and `F.conv1d`; the Mamba mixer on recurrent state pages (an
  11-token prefill padded to 16 tokens and 3 decode steps, with a pad row)
  against the reference; and the attention prefill with pad slots (-1).
- `test_tiny_e2e.py`: a tiny random-weight PLaMo-2 checkpoint through
  `LLM(...)` at TP 2 and LNC 1 on Model Runner V2: one 37-token prompt, and a
  37-token and a 20-token prompt at once, each through the NKI kernels in the
  simulator and through the torch fallbacks. The raw logits of every vocabulary id are
  checked against the FP32 and BF16 reference.

This folder has no module tests.

### Test layout

Every test reaches the implementation through `test/_local_src.py`, which
loads `src/` by file location under the module name `contrib_plamo2_src`, so
no test needs the repository root on `sys.path` or the folder installed.
`test/plamo2_test_utils.py` holds the shared helpers and the tiny checkpoint,
`test/configuration_plamo2.py` is the config class of the tiny checkpoint, and
`test/plamo2_reference.py` is the reference model. `test/conftest.py` puts
`test/` on `sys.path`, registers the `integration` marker, and shuts down the
plugin's `MPExecutor` worker pool when the session ends.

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

Checkpoint: [pfnet/plamo-2-1b](https://huggingface.co/pfnet/plamo-2-1b) at
revision `92c75fd6eea9018bcb9c33ee8921589febe071fa`, a local snapshot through
`PLAMO2_1B_CHECKPOINT` for the integration test and the Hub id with
`--revision` for the server (the Hub's default branch is at that revision).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU, native backend (the default), no checkpoint weights | 35 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts of 6 and 8 tokens × 16 greedy tokens | PASSED, 2/2 prompts within the bounds |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED, 2/2 prompts within the bounds in all 4 rows |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/plamo2` | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server: one 1,472-token prompt (a synthetic ledger of 55 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,472 prompt tokens in one prefill step, 512 completion tokens (1,984 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0094 at token 15 | 0.0123 at token 14 | 0.0347 at token 5 | 0.0272 at token 11 | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0097 at token 11 | 0.0157 at token 0 | 0.0162 at token 8 | 0.0307 at token 6 | none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0100 at token 5 | 0.0111 at token 7 | 0.0407 at token 12 | 0.0314 at token 10 | none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0116 at token 9 | 0.0157 at token 0 | 0.0170 at token 6 | 0.0356 at token 6 | none |

Both cases pass on the per-prompt two-way check: 2/2 prompts within every
bound (Neuron against the CPU BF16 reference, token 0 the first generated
token, the same maxima in all 4 rows of `[4-2048]`), with no argmax
divergence. The aggregate σ-ratio, 0.9712 (`[1-2048]`) and 0.8948
(`[4-2048]`), is also ≤ 1.0; `agg_bc` is FAIL in both, and `pp_max_linf_1.5x`
and `pp_max_l2_1.5x` are 2/2 in both.

#### Serve smoke

| Prompt | `/v1/completions`, `temperature` 0, `max_tokens` 32: first 60 characters |
|---|---|
| `The capital of France is` | `' Paris, a city of 12 million people, with 10 million tourist'` |
| `1, 2, 3, 4, 5,` | `' ...\n\n\n1, 2, 3, 4, 5, ...\n\n\n1, 2, 3, 4, 5, ...\n\n\n1, 2, 3, 4,'` |
| `def fibonacci(n):` | `'\n    """Generate Fibonacci sequence up to n terms."""\n    fi'` |

The long-prompt smoke checks the token counts and the finish reason only; its
completion starts
`' \n1. Depot in Quito weighed 955 units of tea on day 126.\n2. '`.

### Exceptions

- TP degrees other than 8 on Neuron (TP 1, 2 and 4 only in the CPU unit tests),
  LNC 2, multi-node, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- Logit accuracy past the two short prompts and 16 generated tokens, at batch
  sizes other than 1 and 4, and with different prompts in one batch.
- Model lengths other than 2,048 (one above the attention window is refused),
  multi-step (chunked) and segmented prefill, and prefix caching (refused).
- Quantization, FP8 KV cache, speculative decoding, prompt embeddings, the
  image projector and `full_attention_idx` (refused); LoRA, data parallelism.
- Non-greedy on-device sampling, async scheduling, other checkpoints, and the
  offline `LLM(...)` example as written.
- Dataset evaluation, latency and throughput.
