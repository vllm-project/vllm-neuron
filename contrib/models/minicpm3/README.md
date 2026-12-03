# MiniCPM3 (Text)

Serve [MiniCPM3-4B](https://huggingface.co/openbmb/MiniCPM3-4B) with vLLM on
AWS Trainium through the `vllm-neuron` plugin, in BF16 with tensor
parallelism. MiniCPM3-4B is a 4B-parameter dense decoder (62 layers, hidden
size 2560, an MLP of size 6400, a 73,448-entry vocabulary and tied
embeddings) with multi-head latent attention (MLA): low-rank Q and KV
projections with 40 heads, LongRoPE on 32 rotary channels per head, and muP
scaling of the embeddings, the residual branches and the logits. The
implementation is in `src/`, and `src/README.md` describes how MLA maps onto
the fused multi-head kernels and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/minicpm3
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `MiniCPM3ForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM ships its own
`MiniCPM3ForCausalLM`; while this package is installed, the entry point
replaces that registry entry with the Neuron class.
`pip uninstall vllm-neuron-contrib-minicpm3` removes the registration.

`--trust-remote-code` is not needed: vLLM reads the config through the
MiniCPM3 support built into transformers. The checkpoint's remote modeling
code (`modeling_minicpm.py`, written for transformers 4.41) does not import on
the transformers 5.17 of vLLM Neuron 0.32.0.1.3.0, and nothing in this folder
uses it.

### Serve with the OpenAI-compatible server

```bash
vllm serve openbmb/MiniCPM3-4B \
    --revision d6b14ddaefdb11c624dd75c3c779549bc90b08cb \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"quantization": "bf16", "on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

`--host 127.0.0.1` keeps the server on the local machine; it listens on port
8000. The prefill bucket (2,048 tokens) and the decode batch buckets (1 and 4)
are the shapes of the two integration test cases; each bucket compiles its
own graph.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "openbmb/MiniCPM3-4B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder pip-installed, the plugin entry point has already
# registered MiniCPM3ForCausalLM.
llm = LLM(
    model="openbmb/MiniCPM3-4B",
    revision="d6b14ddaefdb11c624dd75c3c779549bc90b08cb",
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "quantization": "bf16",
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

Without the install, copy `src/` into your application and call
`ModelRegistry.register_model("MiniCPM3ForCausalLM", <the factory class>)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). This reaches the engine core and the
workers only when they are forked, not under
`VLLM_WORKER_MULTIPROC_METHOD=spawn`.

Configuration notes:

- **Weights.** The published checkpoint has one `pytorch_model.bin` (about
  8 GB, BF16) and no `.safetensors` file. `src/bin_checkpoint.py` loads it, so
  no conversion step is needed. With a Hub id, the loader downloads the file
  at `--revision`. A checkpoint with `.safetensors` files goes through the
  plugin's own loader.
- **Greedy sampling.** `all_greedy` on-device sampling makes every request
  greedy. The checkpoint's `generation_config.json` asks for sampling
  (temperature 0.8, top-p 0.8); sampled requests are untested.
- **Context length.** `max_position_embeddings` is 32,768. The commands above
  use a 2,048-token model length, the length that the tests run; longer model
  lengths are untested.
- **Prefill steps.** Without segmented prefill, a prefill step attends only to
  its own tokens, so the factory refuses a `--max-num-batched-tokens` below
  `--max-model-len` unless segmented prefill is on. The commands above
  prefill every prompt in one step.
- **Tensor parallelism.** The tensor-parallel size must divide 40 (the head
  count), 6,400 (the MLP size) and 73,448 (the vocabulary), so it is 1, 2, 4
  or 8. Prefill is sequence-parallel, so a prefill bucket must be a multiple
  of the tensor-parallel size and larger than it.
- **LNC.** The commands set `"logical_nc_config": 1`, the default of vLLM
  Neuron 0.32.0.1.3.0, explicitly. TP 8 then uses 8 of the 128 logical
  NeuronCores of a `trn2.48xlarge`, each with 12 GiB of HBM; the BF16 weights
  take about 1.8 GB per rank. On Kubernetes, read "LNC on Kubernetes" in
  `docs/guides/features-guide.md` first.
- **Startup time.** The first start compiles the Neuron graphs. vLLM waits
  `VLLM_ENGINE_READY_TIMEOUT_S` seconds (600 by default) for the engine core,
  and one graph compile may take `NEURON_LIBTORCH_COMPILATION_TIMEOUT`
  seconds (600 by default). The test command below sets 7200 and 2400.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1`. See the
top-level `README.md` for the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 8, LNC 1) | Not tested |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only; everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/openbmb/MiniCPM3-4B> at revision
  `d6b14ddaefdb11c624dd75c3c779549bc90b08cb`, which the tests pin. Set
  `MINICPM3_CHECKPOINT_PATH` to a local snapshot of that revision to skip the
  download.

**License.** The model card releases the repository under Apache 2.0, and
states that the use of the weights must follow the
[MiniCPM Model License](https://github.com/OpenBMB/MiniCPM/blob/main/MiniCPM%20Model%20License.md):
free for academic research, and free for commercial use after a registration
questionnaire. Check that license before you use the weights.

Other `MiniCPM3ForCausalLM` checkpoints are untested. The factory refuses a
checkpoint that is not BF16, has no `q_lora_rank`, or has an attention or MLP
bias, a `quantization` other than `"bf16"` in `neuron_config`, an FP8 KV
cache, and a prompt that can take more than one prefill step without
segmented prefill. The model refuses LongRoPE with different long and short
factors when `max_position_embeddings` is above
`original_max_position_embeddings`.

## Testing

The tests load `src/` by file location through `test/_local_src.py`, so they
need neither the repository root on `sys.path` nor the `pip install`;
`test/minicpm3_test_utils.py` holds the shared helpers. Every contrib folder
has a `test_model.py`, so run one model's tests per pytest invocation, or pass
`--import-mode=importlib`.

The reference of every test is the `MiniCPM3ForCausalLM` built into
transformers, not the checkpoint's remote code.

### Integration test

`test/integration/test_model.py` serves the model through the offline
`LLM(...)` API at TP 8 and LNC 1 in two cases, `test_model_accuracy[1-2048]`
and `[4-2048]` (batch 1 and 4, model length 2,048, each prompt prefilled in
one step). Each case validates the raw logits of the two prompts
`The color of the sky is` and
`A short summary of the history of the printing press:`, 16 generated tokens
each, three ways (Neuron against the CPU BF16 and CPU FP32 HuggingFace
references) with the template tolerance map, and asserts `result.passed`. The
model scores 73,448 ids and the tokenizer reports a base vocabulary of 73,440,
so the test requests the logits of all 73,448 ids itself. It needs 8
NeuronCores.

The test reads the checkpoint from `MINICPM3_CHECKPOINT_PATH`, or downloads
the pinned revision without it:

```bash
hf download openbmb/MiniCPM3-4B \
    --revision d6b14ddaefdb11c624dd75c3c779549bc90b08cb \
    --local-dir /data/MiniCPM3-4B
export MINICPM3_CHECKPOINT_PATH=/data/MiniCPM3-4B

NEURON_LOGICAL_NC_CONFIG=1 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
pytest contrib/models/minicpm3/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Optional: unit tests

`test/unit/` needs no Neuron hardware and downloads nothing: the tests build
small random-weight checkpoints with the MiniCPM3-4B geometry, saved as
`pytorch_model.bin` like the published checkpoint.

- `test_loading.py`: registration and the vLLM model protocol, the plugin
  entry point, the factory checks (checkpoint and engine settings), config and
  padded head layout, RoPE buffers, checkpoint key coverage, the `.bin`
  loader of `src/bin_checkpoint.py`, the prefill KV write with padding slots,
  the KV mapping that decode passes to `NF.attention_decode`, and the fused
  MLA weight math in FP32 against the HF attention.
- `test_components.py`: CPU ranks under `MPExecutor`. Layer-0 attention
  against HF at TP 4, in two flows: a 128-token prefill followed by 8 decode
  steps through the paged KV cache, and a 1,536-token prefill in three
  512-token chunks through the segmented-prefill attention. The layer-0 MLP
  against HF at TP 4, and a 2-layer model loaded through `load_weights` with
  its prefill and decode logits against HF at TP 8. All checks are three-way
  (FP32 HF, BF16 HF, this implementation). The single-layer checks run at
  TP 4: at 8 CPU ranks the BF16 rounding of the collectives alone exceeds the
  three-way bound for one layer.
- `test_tiny_e2e.py`: the full vLLM `LLM(...)` pipeline on a tiny random
  checkpoint at TP 1 and TP 2 (5 heads per rank, as at TP 8 on the real
  model); the first generated token must match the FP32 HF reference. The
  TP 2 case needs about 640 MiB of `/dev/shm` and skips on a smaller one.

Two tests need the real weights and skip unless `MINICPM3_CHECKPOINT_PATH` is
set: the 746-key coverage check in `test_loading.py`, and the full-model
logits of the 62-layer checkpoint at TP 8 in `test_components.py` (an FP32 HF
reference of the full model, so several tens of GB of host memory).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/minicpm3/test/unit/ -v --timeout=1800
```

On CPU, `NF.segmented_attention` and `NF.attention_decode` run their torch
fallbacks, so the unit tests cover how the model drives these kernels and not
the NKI kernels.

### Optional: module tests

This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `openbmb/MiniCPM3-4B` at the pinned revision
`d6b14ddaefdb11c624dd75c3c779549bc90b08cb`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `MINICPM3_CHECKPOINT_PATH` set | 38 passed, 0 failed, 0 skipped: 31 in `test_loading.py`, 5 in `test_components.py`, 2 in `test_tiny_e2e.py` |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts of 7 and 12 tokens × 16 greedy tokens | PASSED, per-prompt two-way check 2/2 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, per-prompt two-way check 2/2 |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server; one 1,453-token prompt (43 synthetic trade records and a question), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,453 prompt tokens, 512 completion tokens (1,965 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` (7 tokens) | PASSED | 0.0112 at token 0 | 0.0152 at token 0 | 0.0171 at token 0 | 0.0211 at token 0 | 0.0000 |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` (12 tokens) | PASSED | 0.0092 at token 15 | 0.0135 at token 1 | 0.0154 at token 1 | 0.0195 at token 1 | 0.0000 |
| `[4-2048]` | 1/2, `The color of the sky is`, each of the 4 rows | PASSED | 0.0112 at token 0 | 0.0152 at token 0 | 0.0171 at token 0 | 0.0211 at token 0 | 0.0000 |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:`, each of the 4 rows | PASSED | 0.0092 at token 15 | 0.0135 at token 1 | 0.0154 at token 1 | 0.0195 at token 1 | 0.0000 |

Both cases pass on the per-prompt two-way check (2/2 prompts, no argmax
divergence); the aggregate σ-ratio is 0.5273 (≤ 1.0), `agg_bc` failed, and
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in each case. Token 0 is the
first generated token.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris.\n\n- Paris, the capital of France, is a global city kn'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return []\n    elif n == 1:\n        r'` |

The long-prompt smoke checks only the token counts and the finish reason, not
the text.

### Model configuration

The architecture class is `MiniCPM3ForCausalLM` (`src/factory.py` validates
the config and selects `src/model.py`). At TP 8 each rank holds 5 attention
heads (and 5 KV heads, because MLA expands K and V per head), 800 of the
6,400 MLP channels and 9,181 vocabulary rows; the latent projection and the
two low-rank norms are replicated. The head dimension is padded to 128 in the
KV cache. The residual stream stays in FP32.

### Exceptions

- **Not tested on device:** TP 1, 2 and 4 (CPU unit tests only), LNC 2, more
  than one node, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- **Context:** logits are validated for two short prompts at a 2,048-token
  model length; the long-prompt smoke reaches 1,965 positions without a logit
  check. Longer model lengths, up to the checkpoint's 32,768, are untested.
- **Not supported:** quantized or non-BF16 weights and the FP8 KV cache (the
  factory rejects them), and `inputs_embeds`.
- **Not tested:** prefix caching, chunked and segmented prefill (segmented
  prefill runs only in the CPU unit tests), LoRA, speculative decoding,
  non-greedy sampling and async scheduling.
- **No dataset evaluation and no performance figures.** The serve outputs are
  not compared with a reference.
- **Not run:** other `MiniCPM3ForCausalLM` checkpoints, and the offline
  `LLM(...)` example as written.
