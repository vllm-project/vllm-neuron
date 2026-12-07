# SmolVLM (Text decoder)

Serve the Llama text decoder of a SmolVLM checkpoint
(`HuggingFaceTB/SmolVLM2-2.2B-Instruct`, `SmolVLMForConditionalGeneration`)
with vLLM on AWS Trainium through the `vllm-neuron` plugin, for **text prompts
only**: the SigLIP vision encoder and the pixel-shuffle connector are not
implemented, so image inputs are not supported. The implementation is in
`src/`, and `src/README.md` describes the architecture and the per-feature
status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/smolvlm
```

The install makes `src/` importable as the `smolvlm_neuron` package and adds a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers
`SmolVLMForConditionalGeneration` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM ships its own
`SmolVLMForConditionalGeneration`, which accepts images; while the package is
installed, this registration replaces it with the Neuron text decoder, which
declares no multimodal support and does not load the vision weights.
`pip uninstall vllm-neuron-contrib-smolvlm` removes the registration.

Three settings are specific to this model:

- **Serve in BF16** (`--dtype bfloat16`). The checkpoint stores FP32 weights;
  the factory rejects other served dtypes, and the loader casts each weight to
  BF16.
- **Use a TP degree that divides the 32 heads, the intermediate size of 8192
  and the 49280-token vocabulary.** The tested degree is TP 16 (2 query heads
  and 2 KV heads per rank).
- **Set `--max-num-batched-tokens` equal to `--max-model-len`**, so every
  prompt prefills in one step. A smaller budget needs segmented prefill, which
  is untested; the factory rejects a chunked configuration without it (see
  [src/README.md](src/README.md#prefill-attention)).

### Serve with the OpenAI-compatible server

This is the command of the tested serve run. `--host 127.0.0.1` keeps the
server local to the host; it listens on port 8000.

```bash
vllm serve HuggingFaceTB/SmolVLM2-2.2B-Instruct \
    --revision be92141c8d0ceb98596a923c308ac2bbb4a7c466 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `"logical_nc_config": 1` selects LNC 1, the default of vLLM Neuron
  0.32.0.1.3.0. It is set explicitly so that a `NEURON_LOGICAL_NC_CONFIG` from
  the environment does not change it. At LNC 1, TP 16 uses 16 of the 128
  logical NeuronCores of a `trn2.48xlarge`, with 12 GiB of HBM per rank.
- The two bucket lists compile one prefill graph and one decode graph instead
  of a ladder of each.
- `all_greedy` makes every request greedy; sampled requests are untested.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
        "prompt": "The color of the sky is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="HuggingFaceTB/SmolVLM2-2.2B-Instruct",
    revision="be92141c8d0ceb98596a923c308ac2bbb4a7c466",
    tensor_parallel_size=16,
    dtype="bfloat16",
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
outputs = llm.generate(["The color of the sky is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application and call
`ModelRegistry.register_model("SmolVLMForConditionalGeneration", SmolVLMForConditionalGeneration)`
before you build `LLM(...)` (option 1 in [contrib/README.md](../../README.md)).
The engine core and the TP workers inherit that registration only under the
default `fork` start method, so leave `VLLM_WORKER_MULTIPROC_METHOD` unset.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True`, as `test/unit/test_smolvlm_tiny_e2e.py` does.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 16, LNC 1) | Not tested |

The code in this folder has run on 0.32.0.1.3.0 only; everything outside the
tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct> (Apache 2.0) —
  the only checkpoint with recorded runs. The tests pin revision
  `be92141c8d0ceb98596a923c308ac2bbb4a7c466`.

Other `SmolVLMForConditionalGeneration` checkpoints are untested. The factory
rejects a served dtype other than BF16, a quantization other than `bf16`, a
non-default RoPE type (for example `llama3` scaling), attention or MLP bias,
an activation other than `silu`, and a TP degree that does not divide the
heads, the intermediate size or the vocabulary.

## Testing

The integration test serves the model through vLLM in the tested
configuration (see the validation report) and validates its logits against a
HuggingFace reference, the built-in transformers
`SmolVLMForConditionalGeneration` on text input, with the template's
tolerance map. It asserts `result.passed`: every prompt passes the two-way
check against the CPU BF16 reference, or the aggregate σ-ratio is at most
1.0, or the aggregate Bhattacharyya check passes. It needs 16 logical
NeuronCores; the HF reference runs on the host CPU in FP32 and BF16:

```bash
SMOLVLM_CHECKPOINT_PATH=/path/to/SmolVLM2-2.2B-Instruct \
VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/smolvlm/test/integration/test_model.py -v -s --timeout=7200
```

Without `SMOLVLM_CHECKPOINT_PATH` the test downloads the pinned revision. It
does not need the `pip install`: it registers the factory itself, and vLLM's
engine-core and worker processes inherit that registration through the
default `fork` start method (the test fails early under another start method).

All tests reach the implementation through `test/_local_src.py`, which loads
`src/` by file location under the unique module name `contrib_smolvlm_src`.
`test/conftest.py` puts `test/` on `sys.path` and shuts down the plugin's
`MPExecutor` worker pool at the end of the session, without which pytest does
not exit. Run one contrib folder per pytest invocation, or pass
`--import-mode=importlib`, because every folder has a
`test/integration/test_model.py`.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint download are needed. The tests read the
pinned `config.json` from `test/smolvlm_test_utils.py` and build a tiny
random-weight checkpoint with the SmolVLM2 text layout in a temporary
directory:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
pytest contrib/models/smolvlm/test/unit/ -v -s --timeout=1800
```

| File | Covers |
|---|---|
| `test_smolvlm_config.py` | Plugin entry point and vLLM model protocol (text generation, no multimodal support), the pinned revision, config parse, factory guards, RoPE against the HF Llama RoPE, weight-map coverage (the vision keys are not read), the TP 16 head split and the weight-loader shards on each TP 16 rank |
| `test_smolvlm_tiny_e2e.py` | The full vLLM pipeline at TP 2 (2 KV heads per rank, the decode branch of TP 16): FP32-to-BF16 load, prefill with padding slots, 8 decode steps across a KV block boundary, on-device greedy sampling, full-vocabulary raw logits against HF teacher forcing |

The tiny end-to-end test starts vLLM worker processes, whose message queues
reserve a few hundred MiB of `/dev/shm`. It skips itself when less than
512 MiB is free (for example, use `docker run --shm-size=1g`).

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The integration test read a local snapshot of the pinned revision
`be92141c8d0ceb98596a923c308ac2bbb4a7c466` through `SMOLVLM_CHECKPOINT_PATH`,
and the server loaded the Hub id with that `--revision`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` | 16 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 16, LNC 1, BF16, batch 1, model length 2,048 (one 2,048-token prefill bucket), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED, 2/2 prompts |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED, 2/2 prompts |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/smolvlm`; `/v1/completions`, `temperature` 0, `max_tokens` 32, 3 prompts | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server; one 1,450-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,450 prompt tokens, 512 completion tokens, `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0122 at token 9 | 0.0124 at token 12 | 0.0128 at token 8 | 0.0210 at token 8 | none (0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0127 at token 9 | 0.0183 at token 14 | 0.0366 at token 0 | 0.0260 at token 9 | none (0.0000) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0122 at token 9 | 0.0124 at token 12 | 0.0128 at token 8 | 0.0210 at token 8 | none (0.0000) in all 4 rows |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0127 at token 9 | 0.0183 at token 14 | 0.0366 at token 0 | 0.0260 at token 9 | none (0.0000) in all 4 rows |

Neuron against the CPU BF16 reference; token 0 is the first generated token,
and every batch row of `[4-2048]` has the `[1-2048]` maxima. Both cases pass on
the per-prompt two-way check (2/2 prompts) and on the aggregate σ-ratio (0.8399
≤ 1.0); `agg_bc` fails, and `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2.

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. It is a city with a rich history and culture. Paris '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return []\n    elif n == 1:\n        r'` |

The long-prompt smoke (a synthetic ledger of 44 trade records and a question)
began `'\nAssistant: Depot 1: On day 126, the depot in Quito weighed '`; it is not
compared with a reference.

### Exceptions

- **Text only:** the SigLIP vision encoder and the pixel-shuffle connector are not implemented,
  and no test sends an image.
- **One setup:** TP 16 at LNC 1 on one node, vLLM Neuron 0.32.0.1.3.0. Other TP degrees, LNC 2,
  multiple nodes, Trn3 and other plugin versions are untested (the CPU tests run TP 2 with a tiny model).
- **Context:** logits are checked on prompts of 6 and 11 tokens and 16 generated tokens. Longer
  prompts and model lengths above 2,048 (up to the checkpoint's 8192 positions) are untested.
- **Prefill and scheduling:** segmented (chunked) prefill, prefix caching and async scheduling are
  untested; every test sets `max_num_batched_tokens` to `max_model_len` and turns the other two off.
- **Offline example:** the `LLM(...)` example was not run as written; the `[4-2048]` case has the
  same TP, LNC, lengths, buckets and sampling arguments.
- **Not tested:** non-greedy sampling, quantization, the FP8 KV cache, LoRA, speculative decoding,
  data parallelism, prompt embeddings, other checkpoints; no dataset evaluation or performance figures.
