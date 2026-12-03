# Qianfan-OCR (Text)

Serve the text path of `baidu/Qianfan-OCR` (a dense 36-layer Qwen3 text
decoder and a separate LM head over 153,678 ids, in BF16) with vLLM on AWS
Trainium through the `vllm-neuron` plugin. The checkpoint is a document OCR
model that reads images through an InternViT vision tower and a pixel-shuffle
projector. Those two parts are not implemented here: the model takes text in
and gives text out, so it does not do OCR. `src/README.md` describes the
architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/qianfan_ocr
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `QianfanOCRForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process. `vllm serve` and
`LLM(...)` then find the architecture with no other setup.

vLLM has its own class for `QianfanOCRForConditionalGeneration` (an
InternVL-family model that takes image input). While this package is
installed, the registration replaces it for every checkpoint with that
architecture; `pip uninstall vllm-neuron-contrib-qianfan-ocr` removes it. The
differences from vLLM's class:

- Text input only. The factory does not implement vLLM's multimodal
  interface, so vLLM serves the checkpoint as a text model. The vision
  tensors (`vision_model.*` and `mlp1.*`) are not loaded.
- BF16 KV cache only. The factory rejects another `--kv-cache-dtype`.

transformers 5.17 has the configuration class of `model_type` `qianfan_ocr`,
so vLLM reads `config.json` without `--trust-remote-code`. The tokenizer is
the `Qwen2Tokenizer` of transformers, with 151,643 base ids and 1,045 added
tokens.

### Serve with the OpenAI-compatible server

These are the flags of the tested serve run: TP 8 at LNC 1 on one
`trn2.48xlarge` (8 of its 128 logical NeuronCores), a 2048-token model
length, and each prompt prefilled in one step. The first start compiles the
model graphs, which can take longer than the default timeouts of vLLM and of
the Neuron compiler; the integration test raises them to these values unless
they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve baidu/Qianfan-OCR \
    --host 127.0.0.1 --port 8000 \
    --revision 623bf5d20d446abdb36606aa4547cd0c18886fe5 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--max-num-batched-tokens` must not be smaller than `--max-model-len` while
  segmented prefill is off: the prefill attention sees only the current step,
  so the factory rejects a smaller value. Segmented prefill is untested on a
  device.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the Hub's default
  branch, which at the time of writing is the pinned revision. To serve the
  weights of the pinned revision in any case, download that revision and pass
  its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "baidu/Qianfan-OCR",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="baidu/Qianfan-OCR",
    revision="623bf5d20d446abdb36606aa4547cd0c18886fe5",
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
for output in llm.generate(["The capital of France is"], sampling_params):
    print(output.outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

## Example Checkpoints

- <https://huggingface.co/baidu/Qianfan-OCR/tree/623bf5d20d446abdb36606aa4547cd0c18886fe5>
  — the checkpoint with recorded runs, at revision
  `623bf5d20d446abdb36606aa4547cd0c18886fe5`, which the tests pin. The model
  card lists the Apache-2.0 license.

Other Qianfan-OCR checkpoints are untested. The config and the factory reject
the settings that this implementation does not cover, such as a
`text_config` whose `model_type` is not `qwen3`, a sliding window, RoPE
scaling, tied embeddings, a quantized checkpoint or a TP degree that does not
fit the heads or the MLP; `src/README.md` ("Limits") lists them all.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model uses the same test
file names, so collect one model per pytest invocation, or pass
`--import-mode=importlib`. The tests read the pinned checkpoint from
`QIANFAN_OCR_CHECKPOINT_DIR` (a local snapshot of the pinned revision) when it
is set, and from the HuggingFace Hub otherwise; the unit tests read only the
`config.json`, the `model.safetensors.index.json` and the tokenizer files.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 1 and validates its logits against a HuggingFace reference: two short
text prompts with 16 generated tokens each, at a 2048-token model length,
batch 1 and batch 4. The reference is the transformers `Qwen3ForCausalLM`
built from the checkpoint's `text_config` with the checkpoint's text weights,
which for a text prompt is the computation of the checkpoint's own
transformers class. The test needs 8 NeuronCores of one `trn2.48xlarge`. It
registers the architecture in its own process and fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/qianfan_ocr/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory (a text generation model with no
  multimodal interface), and the pinned revision.
- `test_config.py`: the config parse, the rejected configurations, the TP
  layout of the heads and of the padded vocabulary, and the prefill chunking
  rule.
- `test_weight_mapping.py`: every text tensor of the checkpoint index maps to
  one parameter, and only the vision tensors stay unmapped.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the checkpoint's
  head geometry and a 1022-id vocabulary on 8 CPU ranks: the reassembled
  weight shards, and logits against the transformers `Qwen3ForCausalLM` (FP32 and BF16,
  three-way) for a padded prefill, a two-chunk segmented prefill and batch-2
  decode.
- `test_engine_cpu.py`: a tiny random checkpoint with the full 153,678-id
  vocabulary and the pinned tokenizer in a CPU-mode vLLM `LLM(...)` engine at
  TP 8: the raw logits of 4 generated tokens per test prompt have the model's
  width and match `Qwen3ForCausalLM` (FP32 and BF16, three-way).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qianfan_ocr/test/unit -v
```

This folder has no module tests; `test/unit/test_tiny_model_cpu.py` checks
the assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `baidu/Qianfan-OCR` at the pinned revision. The tests read a local
snapshot of it through `QIANFAN_OCR_CHECKPOINT_DIR`; the server loaded it by
its Hub id with `--revision`. The integration test and the server ran with
`NEURON_LOGICAL_NC_CONFIG=1`, `VLLM_NEURON_BACKEND=neuron_native` and the
three timeouts under Usage (`neuron-ls` reported a default
`logical-neuroncore-config` of 2). Every worker logged
`Neuron HBM: 1.03 GiB used, 10.97 GiB free (trn2, LNC 1)`, and the engine
reported a KV cache of 192,928 tokens.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native`, host CPU, `QIANFAN_OCR_CHECKPOINT_DIR` set | 24 passed, 0 failed, 0 skipped (102.35 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, one-step prefill, 2 prompts of 6 and 11 tokens × 16 greedy tokens | PASSED (118.940 s) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (113.377 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/qianfan_ocr` (the package declares no dependencies) | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, one 1,447-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: prefilled in one step; 512 completion tokens (1,959 of the 2,048 positions), `finish_reason` `length`, 4.7 s |

Graph compilation took 65.90 s and 64.06 s in the engine starts of the two
integration cases and 64.96 s in the server start.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0182 at token 14 (`' scattered'`) | 0.0206 at token 10 (`' Short'`) | 0.0262 at token 10 (`' Short'`) | 0.0356 at token 10 (`' Short'`) | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0136 at token 5 (`'0'`) | 0.0136 at token 5 (`'0'`) | 0.0136 at token 5 (`'0'`) | 0.0136 at token 5 (`'0'`) | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0231 at token 10 (`' Short'`) | 0.0231 at token 10 (`' Short'`) | 0.0324 at token 10 (`' Short'`) | 0.0366 at token 10 (`' Short'`) | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0074 at token 1 (`' '`) | 0.0097 at token 4 (`'5'`) | 0.0108 at token 13 (`','`) | 0.0147 at token 3 (`'4'`) | 0.0000 (none) |

Neuron against the CPU BF16 reference, over the 16 generated tokens of each
prompt (token 0 is the first; its text is from the FP32 reference sequence).
In `[4-2048]` all 4 batch rows have the same maxima. No generated token has
an argmax divergence.

Both cases pass on the per-prompt two-way check (2/2 prompts within every
`TOL_MAP` bound); `[4-2048]` also passes on the aggregate σ-ratio, 0.9795 ≤
1.0, while `[1-2048]` has 1.0633. `agg_bc` is FAIL in both (cross-prompt
Bhattacharyya coefficient 0.9476 at token 4 and 0.9739 at token 14 in
`[1-2048]`, 0.9772 at token 4 and 0.9888 at token 12 in `[4-2048]`).

Error against the FP32 reference, max over the 16 generated tokens of batch
row 0. The informational checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`
(Neuron maximum below 1.5 × the CPU BF16 maximum) are 2/2 in both cases:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0236 | 0.0221 | 0.94x | 0.0347 | 0.0378 | 1.09x |
| `[1-2048]` | 2/2 | 0.0108 | 0.0106 | 0.98x | 0.0307 | 0.0296 | 0.96x |
| `[4-2048]` | 1/2 | 0.0236 | 0.0201 | 0.85x | 0.0347 | 0.0319 | 0.92x |
| `[4-2048]` | 2/2 | 0.0108 | 0.0104 | 0.96x | 0.0307 | 0.0297 | 0.97x |

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. One request
with all 3 prompts at `max_tokens` 16 returned a prefix of each output.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' in Paris. Paris is located in the northwestern region of Fr'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n<=0: \n        return "Input should be a positive i'` |

The long-prompt completion (a synthetic ledger of 46 trade records and a
request for a report) starts
`' \n\n**Quito Depot:**\n- Day 126: Weighed 955 units of tea. The'`. That
smoke checks the prompt length, the completion length and the finish reason
only; the logit test is the accuracy check.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `QianfanOCRForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Text decoder and LM head, BF16 |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (4 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`, each prompt prefilled in one step (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/qianfan_ocr` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--no-enable-prefix-caching`, `--no-async-scheduling`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- **No image input, so no OCR.** The vision tower and the projector of the
  checkpoint are not part of this folder.
- **One device configuration.** Only TP 8 at LNC 1 on one `trn2.48xlarge`
  ran on a device. Other TP degrees (the model also accepts TP 1, 2, 4, 16
  and 32), LNC 2, Trn3 and vLLM Neuron versions other than 0.32.0.1.3.0 are
  untested.
- **Short logit validation.** Logit accuracy is checked for the first 16
  generated tokens of the two short prompts (sequences of at most 27 tokens)
  at batch 1 and 4. The long-prompt serve smoke (1,959 positions) does not
  compare text against a reference. Model lengths above 2048 tokens are
  untested; the checkpoint's `max_position_embeddings` is 32768.
- **Only `/v1/completions` ran.** The chat template of the checkpoint and
  `/v1/chat/completions` are untested.
- **Not tested:** quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, decode context-length buckets, LoRA,
  speculative decoding, async scheduling, non-greedy on-device sampling, and
  a dataset accuracy evaluation.
- **Usage examples.** The offline `LLM(...)` example was not run as written.
  The integration test builds its engine with the same TP, LNC and lengths,
  from a local snapshot, with its own registration, the logit-validation
  arguments and one decode batch bucket per case. The serve smoke sent the
  `curl` request body with a Python HTTP client.
- **Logit packing.** The integration test packs the logits with its own
  `_full_vocab_generate_fn` instead of the plugin's
  `create_offline_vllm_generate_fn`, because the model scores 153,678 ids and
  the tokenizer has 151,643 base ids. The comparison and the tolerance map are
  the plugin's.
