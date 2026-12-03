# Llama-3.3-Nemotron-Super-49B-v1 (Text)

Serve [Llama-3.3-Nemotron-Super-49B-v1](https://huggingface.co/nvidia/Llama-3_3-Nemotron-Super-49B-v1)
(`DeciLMForCausalLM`, `model_type: nemotron-nas`) with vLLM on AWS Trainium2
through the `vllm-neuron` plugin, in BF16 with tensor parallelism. The model is
a 49B dense decoder derived from Llama-3.3-70B-Instruct by a neural
architecture search: each of its 80 layers has its own geometry, given by
`block_configs` in `config.json`. 49 layers have grouped-query attention (64
query heads, 8 KV heads, head_dim 128), the other 31 have no attention block,
and the SwiGLU MLP width varies from 2816 to 28672. The implementation is in
`src/`, and [src/README.md](src/README.md) describes the architecture, the
parallel layout and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

**Checkpoint license.** The model card names the NVIDIA Open Model License as
the governing terms of the weights, with the Llama 3.3 Community License
Agreement as additional information. Read both before you use the weights. The
code in this folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/nemotron_nas
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `DeciLMForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` need no other setup.

vLLM 0.32.0 has its own `DeciLMForCausalLM`; while this package is installed,
its registration replaces that entry. Compared with vLLM's class, this
implementation runs BF16 weights only, supports only full-attention, no-op
attention and dense MLP blocks, takes `input_ids` only (no `inputs_embeds`),
and has no LoRA and no pipeline parallelism.

### Serve with the OpenAI-compatible server

This is the command of the serve smoke in the validation report. It runs on
one trn2.48xlarge at TP 8 and LNC 2. At TP 8 the BF16 weights take about
12.5 GB (11.6 GiB) per rank. At the default of LNC 1 a rank has 12 GiB of HBM,
which leaves almost nothing for the KV cache and the compiled graphs; at LNC 2
a rank has 24 GiB.

```bash
NEURON_LOGICAL_NC_CONFIG=2 \
VLLM_ENGINE_READY_TIMEOUT_S=10800 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
vllm serve nvidia/Llama-3_3-Nemotron-Super-49B-v1 \
    --revision 387156d8d6868c19f3472fa607aa9bfc4f662333 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"num_batched_tokens_buckets": [2048]}}'
```

- `--trust-remote-code` is required: the checkpoint config is HuggingFace
  remote code, and transformers has no built-in class for `nemotron-nas`.
- `--max-num-batched-tokens` equal to `--max-model-len` prefills every prompt
  in one step. The factory refuses a smaller value unless
  `kv_segment_size_buckets` turns on segmented prefill, which is not run on
  device.
- The first start compiles the 80-layer graphs (306 s in the validation run).
  The three timeout variables add margin over the vLLM and compiler defaults.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "nvidia/Llama-3_3-Nemotron-Super-49B-v1",
        "prompt": "The color of the sky is",
        "max_tokens": 32
    }'
```

### Offline inference with the Python API

Set `NEURON_LOGICAL_NC_CONFIG=2` in the environment as for `vllm serve`:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="nvidia/Llama-3_3-Nemotron-Super-49B-v1",
    revision="387156d8d6868c19f3472fa607aa9bfc4f662333",
    trust_remote_code=True,
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {"num_batched_tokens_buckets": [2048]},
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The color of the sky is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, register the factory from your own script before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)):

```python
from vllm import ModelRegistry

# Your copy of contrib/models/nemotron_nas/src/, under whatever name you gave it.
from your_package.factory import DeciLMForCausalLM

ModelRegistry.register_model("DeciLMForCausalLM", DeciLMForCausalLM)
```

That registration reaches the engine-core and worker processes only through
the default `fork` start method. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a
child resolves vLLM's own `DeciLMForCausalLM`; use the package install instead.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 8, LNC 2) | Not tested |

## Example Checkpoints

- <https://huggingface.co/nvidia/Llama-3_3-Nemotron-Super-49B-v1>, revision
  `387156d8d6868c19f3472fa607aa9bfc4f662333`. The tests pin this revision.

Other `nemotron-nas` checkpoints were not tested. The config and the factory
reject a non-BF16 or quantized checkpoint, a RoPE type other than `default`
and `llama3`, an activation other than SiLU, attention or MLP biases, and the
block features that the implementation does not have (linear-replacement
attention or MLP, a no-op MLP, a sliding window, sink tokens, sparsity). The
TP size must be a multiple of the KV head count of every attention layer and
split the query heads, every MLP width and the vocabulary evenly; for this
checkpoint that is TP 8, 16, 32 and 64.

## Testing

The tests read the checkpoint from `NEMOTRON_NAS_CHECKPOINT_DIR`, a local copy
of the pinned revision. Without it, the integration test downloads the pinned
revision (about 100 GB). The unit tests need no download: they use the pinned
`config.json` (kept in `test/nemotron_nas_test_utils.py`) and tiny
random-weight checkpoints.

### Integration test

Serves the model through vLLM on Neuron at TP 8 and LNC 2 and validates the
raw logits of 16 decoded tokens for 2 short prompts against an FP32 and a BF16
reference on the host CPU. The two cases are `[1-2048]` and `[4-2048]` (batch
1 and batch 4, model length 2048, each prompt prefilled in one step). Every
attention layer is full causal attention and the Llama-3 RoPE scaling applies
at every position, so there is no separate long-prompt case. The tolerance map
is the template's BF16 map, and the test asserts `result.passed` of
`multi_prompt_logit_validation`.

- transformers has no built-in class for this architecture, so the reference
  is `test/decilm_reference.py`, an independent torch transcription of the
  checkpoint's modeling code.
- The model scores 128256 ids and the tokenizer reports 128000 base tokens, so
  the test packs logits with its own `_full_vocab_generate_fn` in place of
  `create_offline_vllm_generate_fn`.

It needs 8 logical NeuronCores at LNC 2:

```bash
NEURON_LOGICAL_NC_CONFIG=2 \
NEMOTRON_NAS_CHECKPOINT_DIR=/path/to/Llama-3_3-Nemotron-Super-49B-v1 \
    pytest contrib/models/nemotron_nas/test/integration/test_model.py \
    -v -s --timeout=21600
```

A first run computes the references on the host CPU (the FP32 reference holds
about 200 GB of weights in host memory) and compiles the TP 8 graphs. The test
raises the compile timeouts unless they are already set. Set
`VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the references for later runs.

### Unit tests

No Neuron hardware and no checkpoint download are needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/nemotron_nas/test/unit/ -v -s --timeout=3600
```

- `test_loading.py`: the registration contract and the entry point, the config
  parse, the factory checks, the meta-device build at TP 8, 16, 32 and 64, the
  refused TP sizes, the weight mapping against the 568 tensors of the
  checkpoint index, and a TP 2 and TP 4 CPU load of a tiny checkpoint.
- `test_components.py`: the Llama-3 scaled RoPE tables, the padded-prefill KV
  write, and a tiny 3-layer model (two attention layers around a no-op
  attention layer) compared three-way with the torch reference, for
  single-step prefill and decode at TP 2 and TP 4 and for segmented prefill
  then decode at TP 2.

All test directories load `src/` through `test/_local_src.py` under the module
name `contrib_nemotron_nas_src`, so the folder keeps working when it is copied
into an application. `test/conftest.py` puts `test/` on `sys.path` and shuts
down the plugin's `MPExecutor` worker pool at the end of the session. Run one
contrib model per pytest invocation, or pass `--import-mode=importlib`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0. The checkpoint is the pinned
revision `387156d8d6868c19f3472fa607aa9bfc4f662333`, read by the integration
test from a local snapshot (`NEMOTRON_NAS_CHECKPOINT_DIR`) and by the server
from the Hub. Both ran with the environment of the serve command under Usage.

Every worker logs 24.00 GiB of HBM per logical NeuronCore and 11.61 GiB of
model weights per rank (11.62 GiB used, 12.38 GiB free after the load), and
vLLM logs a KV cache of 283,488 tokens. Graph extraction, compilation and
warmup took 213.47 s and 213.61 s in the two integration cases and 305.99 s in
the server; the references took 144.29 s on the host CPU.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, native route (the default) | 46 passed, 0 failed, 0 skipped (17.84 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 2, batch 1, model length 2,048, one 2,048-token prefill bucket, 2 prompts of 7 and 12 tokens × 16 greedy tokens | PASSED (450.634 s) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (423.282 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/nemotron_nas` | Passed, 3 of 3 prompts, 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, a 1,454-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | Passed: 1,454 prompt tokens, 512 completion tokens, `finish_reason` `length`, 13.4 s |

pytest reports `2 passed` for the integration test in 874.83 s.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0071 at token 1 | 0.0072 at token 13 | 0.0076 at token 14 | 0.0085 at token 0 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0062 at token 12 | 0.0064 at token 4 | 0.0073 at token 1 | 0.0077 at token 14 | none (max 0.0000) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0065 at token 13 (row 0) | 0.0065 at token 13 (row 0) | 0.0081 at token 3 (row 0) | 0.0117 at token 3 (row 0) | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0063 at token 11 (row 1) | 0.0065 at token 9 (row 1) | 0.0074 at token 1 (row 0) | 0.0111 at token 14 (row 0) | none in any of the 4 rows (max 0.0000) |

Neuron against the CPU BF16 reference; token 0 is the first generated token.
Both cases pass `result.passed` on the per-prompt two-way check. `[1-2048]`
also passes on the aggregate σ-ratio (0.9793 ≤ 1.0) and `agg_bc`; `[4-2048]`
does not (σ-ratio 1.0143, `agg_bc` FAIL with 0.9854 at generated token 14,
below 0.99). For prompt
1, the Neuron greedy token differs from the FP32 token at generated token 1 in
both cases and matches the CPU BF16 argmax there.

Error against the FP32 reference, per prompt (max over the 16 generated tokens
of batch row 0, the row the log prints):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0075 (token 2) | 0.0067 (token 0) | 0.89x | 0.0146 (token 5) | 0.0145 (token 5) | 0.99x |
| `[1-2048]` | 2/2 | 0.0071 (token 6) | 0.0068 (tokens 6 and 14) | 0.96x | 0.0151 (token 1) | 0.0152 (token 1) | 1.01x |
| `[4-2048]` | 1/2 | 0.0075 (token 2) | 0.0077 (token 3) | 1.03x | 0.0146 (token 5) | 0.0140 (token 5) | 0.96x |
| `[4-2048]` | 2/2 | 0.0071 (token 6) | 0.0126 (token 14) | 1.77x | 0.0151 (token 1) | 0.0163 (token 6) | 1.08x |

Informational per-prompt checks (not asserted): `pp_max_l2_1.5x` 2/2 in both
cases; `pp_max_linf_1.5x` 2/2 in `[1-2048]` and 1/2 in `[4-2048]`, with
`pp_max_linf_2.0x` 2/2.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt.
The smoke checks that each output is non-empty. One more request with all 3
prompts at `max_tokens` 16 returned a prefix of each output.

| Prompt | Start of the completion (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris, which is also the most populous city in the country.'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' \n    fib_sequence = [0, 1]\n    while len(fib_sequence) < n:'` |

The long-prompt smoke (a synthetic ledger of 54 trade records and a question)
starts `' Below is a detailed report summarizing the ledger by depot,'`. It
checks the token counts and the finish reason only.

### Exceptions

- **Untested configurations.** TP sizes other than 8 on device (TP 16, 32 and
  64 are built only on the meta device, and TP 2 and TP 4 run only on a tiny
  model in CPU mode), LNC 1, more than one node, Trn3, other vLLM Neuron and
  Neuron SDK versions, and other checkpoints.
- **Short prompts only.** Logit accuracy is validated for two prompts of 7 and
  12 tokens with 16 generated tokens each, at a 2,048-token model length.
  Model lengths above 2,048 (the checkpoint allows 131,072) are untested,
  including every length past the 8,192-token
  `original_max_position_embeddings` of the RoPE scaling.
- **Batches.** Batch sizes other than 1 and 4 in the logit test, and batches
  of different prompts, are not compared with a reference.
- **Not run on device:** segmented (chunked) prefill, prefix caching,
  asynchronous scheduling, non-greedy sampling, speculative decoding. The
  offline `LLM(...)` example under Usage was not run as written; the
  `[4-2048]` case builds `LLM(...)` with the same parallelism, length, batch,
  LNC and bucket arguments.
- **Not supported:** quantization and the FP8 KV cache (BF16 only),
  `inputs_embeds`, multimodal input, LoRA, pipeline parallelism, and the
  `block_configs` features listed under Example Checkpoints.
- **No accuracy-benchmark score and no performance figures.**
