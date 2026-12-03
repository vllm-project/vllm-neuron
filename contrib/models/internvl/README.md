# InternVL3 (text decoder, InternVL3-1B-hf)

Serve the text path of `OpenGVLab/InternVL3-1B-hf` with vLLM on AWS Trainium
through the `vllm-neuron` plugin: the Qwen2 text decoder and the `lm_head`, in
BF16. The InternViT vision tower and the multimodal projector are not
implemented, so the model takes text in and gives text out. The implementation
is in `src/`, and `src/README.md` describes the architecture, the padding and
the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/internvl
```

The install makes `src/` importable as the `internvl_neuron` package and adds a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`InternVLForConditionalGeneration`, the architecture in the checkpoint's
`config.json`, in every vLLM process. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM maps `InternVLForConditionalGeneration` to its own multimodal class. While
this package is installed, the entry point replaces that mapping with the
Neuron class, which does not implement vLLM's multimodal interface, so vLLM
serves the checkpoint as a text model. `InternVLChatModel`, the other InternVL
architecture string in vLLM's registry, keeps vLLM's class.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

These are the flags of the tested serve run, TP 2 at LNC 1. `--host 127.0.0.1`
keeps the server local to the host.

```bash
vllm serve OpenGVLab/InternVL3-1B-hf \
    --host 127.0.0.1 --port 8000 \
    --revision 014c0583a0d4bedf29fbe2dbff4f865eb998e171 \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a smaller value unless segmented
  prefill (`kv_segment_size_buckets`) is on, because a later chunk would not
  see the earlier ones. Segmented prefill is untested on a device.
- `--max-model-len` must be 32768 or less. The checkpoint's dynamic RoPE
  scaling (factor 2) changes the RoPE only above 32768, and this model
  implements unscaled RoPE, so the factory rejects a longer length that vLLM
  would otherwise accept (up to 65536).
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the Hub's default
  branch, so to serve the weights of the pinned revision, download that
  revision and pass its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "OpenGVLab/InternVL3-1B-hf",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="OpenGVLab/InternVL3-1B-hf",
    revision="014c0583a0d4bedf29fbe2dbff4f865eb998e171",
    dtype="bfloat16",
    tensor_parallel_size=2,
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
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 2, LNC 1)           | Not tested       |

Tested in the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`
with vLLM 0.32.0.

## Example Checkpoints

- <https://huggingface.co/OpenGVLab/InternVL3-1B-hf/tree/014c0583a0d4bedf29fbe2dbff4f865eb998e171>
  — the only checkpoint with recorded runs. The tests pin revision
  `014c0583a0d4bedf29fbe2dbff4f865eb998e171`. The model card lists the license
  as `other` (`license_name: qwen`) and says that the project is released under
  the MIT License and its Qwen2.5 component under the Qwen License.

Other InternVL checkpoints are untested. The config and the factory reject a
text model type other than `qwen2`, an activation other than SiLU, a sliding
window, a RoPE type other than `default` or `dynamic`, a checkpoint dtype
other than bfloat16, a model length above the unscaled RoPE range, a
quantization other than BF16, an `encoder_neuron_config`, a TP degree that
does not shard the heads, the intermediate size or the vocabulary, and a
chunked prefill without segmented prefill.

## Testing

The integration test serves the model through vLLM on Neuron at TP 2 and LNC 1
and validates its logits against a HuggingFace reference (the `transformers`
`InternVLForConditionalGeneration` of the checkpoint, which runs its Qwen2
language model and `lm_head` on a text-only prompt). It needs 2 NeuronCores of
one `trn2.48xlarge`:

```bash
VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/internvl/test/integration/test_model.py \
    -v -s --timeout=7200
```

The integration test does not need the `pip install`: it registers the factory
itself before it builds the engine, and vLLM's engine core and workers inherit
that registration through the `fork` start method. The test fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.

The tests read the pinned checkpoint from `INTERNVL_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
at the pinned revision otherwise.

### Unit tests (CPU mode)

`test/unit/` runs the registration contract, the config parse and the rejected
configurations, the TP and length checks, the weight mapping against the
pinned checkpoint's tensor names and shapes, and the padded attention loaders
at TP 1 and TP 2. `test_tiny_model_cpu.py` builds a tiny random checkpoint with
the InternVL3-1B text decoder geometry on 2 CPU ranks and checks the weight
shards and the logits against the HF reference (FP32 and BF16, three-way) for a
padded prefill, a two-chunk segmented prefill and batch-2 decode steps. It
needs no Neuron hardware:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/internvl/test/unit -v --timeout=1800
```

This folder has no module tests.

The tests load this folder's code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model has a
`test/integration/test_model.py`, so collect one model per pytest invocation,
or pass `--import-mode=importlib`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

One run on one `trn2.48xlarge` at TP 2 and LNC 1: the CPU unit tests, the
integration test, then the serve command under Usage.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 2 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [OpenGVLab/InternVL3-1B-hf](https://huggingface.co/OpenGVLab/InternVL3-1B-hf)
at revision `014c0583a0d4bedf29fbe2dbff4f865eb998e171`. The integration test
read a local snapshot of it through `INTERNVL_CHECKPOINT_DIR`. The server read
the Hub id with `--revision`, and the Hub's default branch is at the same
revision, so the server loaded the same weights.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance; the
integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1` and
`"logical_nc_config": 1`. Every worker logs `trn2, LNC 1`, 12.00 GiB of HBM per
logical NeuronCore and 0.66 GiB of model weights per rank, and vLLM logs a KV
cache of 578,784 tokens. Both ran with `VLLM_NEURON_BACKEND=neuron_native` and
the three timeouts under Usage; pytest ran with `--timeout=14400`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, default `neuron_native` backend | 31 passed, 0 failed, 0 skipped (23.62 s) |
| `test_model_accuracy[1-2048]` | TP 2, LNC 1, BF16, batch 1, model length 2,048 (one 2,048-token prefill bucket), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (132.050 s) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (242.324 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/internvl` | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, `/v1/completions` with a 1,447-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens, `finish_reason` `length`, 3.5 s |

Both logit cases pass on the per-prompt two-way check (2/2 prompts within
every `TOL_MAP` bound, no argmax divergence) and on the aggregate σ-ratio rule
(0.8516 ≤ 1.0); either one passes a case.

The long-prompt smoke sends a synthetic ledger of 46 trade records and a
question; the prompt and the completion hold 1,959 of the 2,048 tokens. It
checks the token counts and the finish reason only. The completion starts
`' The ledger of trade records from a network of depots provid'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0071 at token 4 | 0.0078 at token 11 | 0.0107 at token 12 | 0.0145 at token 12 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0130 at token 8 | 0.0170 at token 9 | 0.0170 at token 9 | 0.0194 at token 10 | none (max 0.0000) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0071 at token 4 | 0.0078 at token 11 | 0.0107 at token 12 | 0.0145 at token 12 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0130 at token 8 | 0.0170 at token 9 | 0.0170 at token 9 | 0.0194 at token 10 | none in any of the 4 rows (max 0.0000) |

Neuron against the CPU BF16 reference, 16 generated tokens per prompt (token 0
is the first); in `[4-2048]` every batch row has the `[1-2048]` maxima. Prompt
1 follows the FP32 greedy tokens at all 16 positions. For prompt 2 the Neuron
greedy token and the CPU BF16 argmax both differ from the FP32 token at token
10 (FP32 continues `' 14'` with `'th'`), so the validator prompts again from
there along the FP32 sequence.

Error against the FP32 reference, max over the 16 generated tokens of batch
row 0 (identical in `[1-2048]` and `[4-2048]`):

| Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|
| 1/2 | 0.0143 (token 4) | 0.0148 (token 12) | 1.03x | 0.0191 (token 4) | 0.0175 (token 12) | 0.92x |
| 2/2 | 0.0132 (token 13) | 0.0134 (token 10) | 1.02x | 0.0219 (token 8) | 0.0161 (token 8) | 0.74x |

Informational checks, not asserted, the same in both cases:
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` 2/2; `pp_tok_linf_1.5x` 1/2 (token 12
of prompt 1, L-inf 0.0148 against 0.0097, 1.53x); `pp_tok_l2_1.5x`,
`pp_tok_linf_2.0x`, `pp_tok_l2_2.0x`, `pp_static_0.03` and `pp_static_0.05`
2/2; `agg_bc` FAIL (cross-prompt Bhattacharyya coefficient below 0.99 at 8 of
the 16 generated tokens, lowest 0.9612 at token 0); `agg_linf_1.2x`,
`agg_linf_1.5x` and `agg_l2_1.2x` FAIL; `agg_l2_1.5x` PASS.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
32 completion tokens each. The table shows the first 60 characters of each
output as a Python string literal. One more request with all 3 prompts at
`max_tokens` 16 returned a prefix of each output. The smoke checks only that
each output is non-empty.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. It is the largest city in France and the second larg'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 0: \n        return 0\n    elif n == 1: \n       '` |

### Model configuration

The architecture class is `InternVLForConditionalGeneration` (`src/factory.py`
validates the config and builds `src/model.py`), a dense Qwen2 text decoder in
BF16 with the hidden size padded from 896 to 1024. Every recorded run used TP 2
at LNC 1 on one `trn2.48xlarge` (2 of its 128 logical NeuronCores): each rank
holds 7 Q heads, padded to 8 with one zero head, and 1 KV head. The tested
serving configuration is a model length of 2048 with a matching batched-token
limit, `--max-num-seqs` 1 or 4, one prefill and one decode bucket, and prefix
caching and async scheduling off.

### Exceptions

- **Tested parallelism.** Only TP 2 at LNC 1 on one `trn2.48xlarge`. TP 1,
  which the code accepts, runs only in the CPU unit tests of the loaders and
  the TP check. LNC 2, more than one node, Trn3 and vLLM Neuron versions other
  than 0.32.0.1.3.0 are untested.
- **Accuracy on short prompts only.** The logit test covers two prompts of 6
  and 11 tokens with 16 generated tokens each, and the same prompt in every
  batch row. Longer prompts, batch sizes other than 1 and 4, and batches of
  different prompts are not accuracy-tested; the long-prompt serve smoke
  checks token counts and the finish reason only. Model lengths above 2048
  are untested (the checkpoint's `max_position_embeddings` is 32768).
- **No image or video input.** vLLM Neuron 0.32.0.1.3.0 reads the vision merge
  factor, the encoder budget and the encoder cache layout of a model from its
  own model list (`vllm_neuron/model/registry.py`), which a contrib folder does
  not change, so this folder serves the text path only.
- **Completions only.** The checkpoint's chat template and
  `/v1/chat/completions` are untested.
- **Not tested:** quantization, the FP8 KV cache, prefix caching, segmented
  prefill on a device, LoRA, speculative decoding, non-greedy on-device
  sampling, asynchronous scheduling, a dataset accuracy evaluation, latency
  and throughput.
- **Offline example.** The `LLM(...)` example in Usage was not run as written.
  The `[4-2048]` integration case builds `LLM(...)` with the same TP, LNC,
  lengths and buckets, from a local snapshot of the pinned revision, with its
  own registration and the logit-validation arguments.
