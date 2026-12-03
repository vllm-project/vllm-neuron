# Qwen2.5-VL (Text decoder)

Serve the text path of Qwen2.5-VL (`Qwen/Qwen2.5-VL-3B-Instruct`) with vLLM on
AWS Trainium through the `vllm-neuron` plugin: the text decoder and the tied
LM head, in BF16. The vision encoder is not implemented, so the model takes
text in and gives text out. The implementation is in `src/`, and
`src/README.md` describes the architecture, the kernel paths and the
per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/qwen2_5_vl
```

The install makes `src/` importable as the `qwen2_5_vl_neuron` package and
adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`Qwen2_5_VLForConditionalGeneration`, the architecture in the checkpoint's
`config.json`, in every vLLM process. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `Qwen2_5_VLForConditionalGeneration` (its
multimodal Qwen2.5-VL model). While this package is installed, the
registration replaces it for every checkpoint with that architecture. The
factory does not implement vLLM's multimodal interface, so vLLM creates no
multimodal processor and serves the checkpoint as a text model; the vision
tower tensors (`visual.*`) are not loaded. The positions are 1D: for text
input the three M-RoPE sections get the same position, so the result is the
same as M-RoPE.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which takes longer than the default
timeouts of vLLM and of the Neuron compiler. The integration test raises them
to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

This is the command of the tested serve run. `--host 127.0.0.1` keeps the
server on the loopback interface.

```bash
vllm serve Qwen/Qwen2.5-VL-3B-Instruct \
    --host 127.0.0.1 --port 8000 \
    --revision 66285546d2b821cf421d4f5eb2576359d3770cd3 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. Without segmented prefill the factory rejects a smaller
  value, because a later chunk would not see the earlier ones.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the vLLM
  Neuron 0.32 default, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader downloads the safetensors files of a Hub id from the default branch,
  without a revision. To serve the weights of the pinned revision, download
  that revision and pass its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen2.5-VL-3B-Instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen2.5-VL-3B-Instruct",
    revision="66285546d2b821cf421d4f5eb2576359d3770cd3",
    tensor_parallel_size=4,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Working (TP 4, LNC 1)                 | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only.

## Example Checkpoints

- <https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3>
  — the only checkpoint with recorded runs, at revision
  `66285546d2b821cf421d4f5eb2576359d3770cd3`, which the tests pin. The
  checkpoint is not under Apache-2.0: its model card names the Qwen Research
  License (`license_name: qwen-research`), and the repository's `LICENSE`
  file, the "Qwen RESEARCH LICENSE AGREEMENT", holds the terms. Read them
  before you use the weights.

Other Qwen2.5-VL checkpoints are untested. The code also maps a checkpoint
with a separate `lm_head.weight` and one in the transformers 5.x key layout
(`model.language_model.*`), in the CPU unit tests only. `src/README.md`
("Limits") lists the configurations that the config and the factory reject.

## Testing

The tests load this folder's code by file location through
`test/_local_src.py`, so they need neither the `pip install` nor the
repository root on `sys.path`. They read the pinned checkpoint from
`QWEN2_5_VL_CHECKPOINT_DIR` (a local snapshot of the pinned revision) when it
is set, and from the HuggingFace Hub otherwise. Every contrib model has a
`test/integration/test_model.py`, so collect one model per pytest invocation,
or pass `--import-mode=importlib`.

The integration test builds a vLLM engine with `LLM(...)` at TP 4 and LNC 1
and validates its logits against the HuggingFace reference: two short text
prompts with 16 generated tokens each, a 2,048-token model length, batch 1 and
batch 4. It needs 4 NeuronCores of one `trn2.48xlarge`. It registers the
architecture in its own process, so it fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/qwen2_5_vl/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests

`test/unit/` needs no Neuron hardware:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (text generation, not pooling
  or multimodal).
- `test_config.py`: the text config from each config form, the rejected
  configurations, the TP head layout, and the pinned revision.
- `test_weight_mapping.py`: the weight mappings against the pinned checkpoint
  index, and the two key layouts.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the 3B head geometry
  on 4 CPU ranks. The rank shards give back the checkpoint, and the logits
  match HF (FP32 and BF16, three-way) for a padded prefill, a two-chunk
  segmented prefill and batch-2 decode.
- `test_engine_cpu.py`: a tiny checkpoint with the full vocabulary and the
  pinned tokenizer, served by `LLM(...)` in CPU mode at TP 4 with the
  logit-test arguments; the raw logits of 4 generated tokens per prompt match
  HF (three-way).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen2_5_vl/test/unit -v --timeout=1800
```

This folder has no module tests; `test_tiny_model_cpu.py` checks the assembled
decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: the pinned revision; the default branch of the Hub repository is
at that revision, so the server, which reads the weights by Hub id, ran the
same weights as the tests.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native`, host CPU of the instance | 28 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 4, LNC 1, BF16, batch 1, model length 2,048 (one 2,048-token prefill bucket), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED, per-prompt two-way check 2/2 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED, per-prompt two-way check 2/2 |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server: a 1,447-token prompt (a synthetic ledger of 46 trade records), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens, `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0127 at token 3 (`' color'`) | 0.0127 at token 3 (`' color'`) | 0.0127 at token 3 (`' color'`) | 0.0134 at token 14 (`' sky'`) | none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0080 at token 2 (`' press'`) | 0.0090 at token 9 (`' the'`) | 0.0116 at token 10 (`' '`) | 0.0116 at token 10 (`' '`) | none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0094 at token 0 (`' blue'`) | 0.0099 at token 15 (`' is'`) | 0.0121 at token 6 (`' ocean'`) | 0.0130 at token 14 (`' sky'`) | none in all 4 rows |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0079 at token 12 (`'5'`) | 0.0092 at token 15 (`'.'`) | 0.0115 at token 10 (`' '`) | 0.0117 at token 6 (`' Johannes'`) | none in all 4 rows |

The table compares Neuron with the CPU BF16 reference over the 16 generated
tokens of each prompt (token 0 is the first, with the FP32 greedy token in
parentheses; in `[4-2048]` the maxima are the same in all 4 rows). Both cases
pass on the per-prompt two-way check (2/2 prompts), while the aggregate
σ-ratio is 1.0115 (`[1-2048]`) and 1.0065 (`[4-2048]`), above 1.0, `agg_bc` is
PASS, and `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both cases.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. The capital of the United States is Washington, D.C.'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 1: \n        return n \n    else: \n        retur'` |

The long-prompt smoke checks lengths and the finish reason only; its
completion starts `' To summarize the ledger of trade records from the network o'`.

### Model configuration

The architecture class is `Qwen2_5_VLForConditionalGeneration`, the
`architectures` field of the checkpoint (`src/factory.py` validates the config
and builds the BF16 text decoder of `src/model.py`). The tested serving
configuration is TP 4 at LNC 1 on one `trn2.48xlarge` (4 Q heads and 1 KV
head per rank; two ranks share each KV head), a 2,048-token model length with
a matching batched-token limit (one-step prefill), `--max-num-seqs` 1 or 4,
prefix caching off, and one prefill and one decode bucket.

### Exceptions

Not tested or not supported:

- TP 1, 2, 8 and 16 (the model accepts them), LNC 2, more than one node, Trn3,
  and vLLM Neuron versions other than 0.32.0.1.3.0.
- Logit checks past 16 tokens of two short prompts, batch sizes other than 1
  and 4, and model lengths above 2,048 tokens (checkpoint: 128000).
- Image and video input (not implemented), and `/v1/chat/completions` with the
  checkpoint's chat template (only `/v1/completions` ran).
- Quantization, the FP8 KV cache, prefix caching, segmented (chunked) prefill
  on a device, decode context-length buckets, LoRA and speculative decoding.
- Non-greedy on-device sampling and dataset evaluation (for example GSM8K or
  MMLU).
- Other Qwen2.5-VL checkpoints, and the offline `LLM(...)` example as written
  (the integration test builds its engine with its own registration).
