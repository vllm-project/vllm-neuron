# Bloom (Text)

Serve a Bloom text model (`bigscience/bloom-560m`, a 559M-parameter
multilingual decoder trained on 2,048-token sequences) with vLLM on AWS
Trainium2 through the `vllm-neuron` plugin, in BF16. Bloom uses ALiBi position
biases instead of RoPE. The plugin's attention kernels have no bias input, so
the implementation puts ALiBi into pad dims of each attention head, where the
kernels compute it as part of the QK dot product. [src/README.md](src/README.md)
describes the architecture, the ALiBi layout and the feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

The checkpoint is published under the
[BigScience RAIL License v1.0](https://huggingface.co/spaces/bigscience/license)
(`bigscience-bloom-rail-1.0`), which restricts some uses of the model. Read it
before you use the weights. The code in this folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/bloom
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `BloomForCausalLM` in every vLLM process (the front end, the engine
core and each Neuron worker), so `vllm serve` and `LLM(...)` find it with no
other setup. vLLM ships its own `BloomForCausalLM`; while this folder is
installed, the registration replaces vLLM's class with this implementation.
`pip uninstall vllm-neuron-contrib-bloom` removes the registration.

### Serve with the OpenAI-compatible server

This is the command of the serve smoke in the validation report:

```bash
vllm serve bigscience/bloom-560m \
    --revision ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 1 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1}'
```

- `--dtype bfloat16`: the checkpoint stores FP16 weights, and the
  implementation computes in BF16.
- `"logical_nc_config": 1`: keeps LNC 1, the default of vLLM Neuron
  0.32.0.1.3.0, when the environment presets `NEURON_LOGICAL_NC_CONFIG` to
  another degree. TP 1 then uses one logical NeuronCore.
- `--max-num-batched-tokens` equal to `--max-model-len`: without segmented
  prefill the prefill path attends only to the tokens of its own step, so
  `src/factory.py` rejects a smaller value.
- `--no-enable-prefix-caching`: prefix caching needs segmented prefill, which
  the plugin leaves off when `--max-num-batched-tokens` is not smaller than
  `--max-model-len`; it then refuses to start with prefix caching on.

`--revision` pins the config and the tokenizer, but the plugin's weight loader
reads `model.safetensors` of a Hub id from the default branch (at the time of
writing, the pinned revision is its head). To pin the weights as well,
download the revision and serve the local directory:

```bash
hf download bigscience/bloom-560m \
    --revision ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971 \
    --include "*.json" "model.safetensors" \
    --local-dir /data/bloom-560m
```

`config.json` of this checkpoint has no length field: without
`--max-model-len` vLLM logs a warning and assumes 2,048, and it accepts a
larger value without `VLLM_ALLOW_LONG_MAX_MODEL_LEN` (the
`bigscience/bloomz-560m` config sets `seq_length` to 2048, so there a larger
value needs `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`). Only 2,048 was tested, and
`src/factory.py` rejects lengths above 65,536, the limit of the exact ALiBi
position features.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "bigscience/bloom-560m",
        "prompt": "The capital of France is",
        "max_tokens": 32
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With `pip install -e contrib/models/bloom`, the entry point registers the
# architecture in this process and in the engine and worker processes.
llm = LLM(
    model="bigscience/bloom-560m",
    revision="ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971",
    tensor_parallel_size=1,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    additional_config={"logical_nc_config": 1},
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

The integration test uses these engine arguments, plus its compile buckets and
the logit-validation settings.

Without the install, call `ModelRegistry.register_model("BloomForCausalLM",
BloomForCausalLM)` with the factory from your copy of `src/` before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)), as
`test/integration/test_model.py` does. The engine-core and worker processes
see that registration only when they are `fork`ed from your process (the
default). A process that misses it resolves vLLM's own `BloomForCausalLM`,
which has no `from_configs`, and the Neuron model runner fails. Under
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, and for `vllm serve`, use the install.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 1, LNC 1) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only; everything
outside the tested cell is untested, not known-broken. Other TP degrees that
divide the 16 heads are accepted but not tested. `src/README.md` lists the
status of each feature.

## Example Checkpoints

- <https://huggingface.co/bigscience/bloom-560m> at revision
  `ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971`, the checkpoint and revision
  that the tests pin.

Other Bloom checkpoints share the architecture but were not run, for example
`bigscience/bloomz-560m`, which has the same geometry. The factory rejects a
`quantization_config` and a head dimension above 123, because the ALiBi
layout needs 5 free dims of the 128-dim padded head. `bigscience/bloom-7b1`
(32 heads of 128 dims) is therefore rejected.

## Testing

The tests read the checkpoint from `BLOOM_CHECKPOINT_PATH` (a local directory
of the pinned revision, see the download command above), or download the
pinned revision from the Hugging Face Hub. They reach the implementation
through `test/_local_src.py`, which loads `src/` by file location under the
module name `contrib_bloom_src`, so they need neither the install nor the
repository root on `sys.path`.

### Integration test

The test serves the model with the offline `LLM(...)` API at TP 1 and LNC 1
on one node, at batch 1 and batch 4 with a 2,048-token model length, and
validates its logits against a Hugging Face reference. It needs one logical
NeuronCore:

```bash
BLOOM_CHECKPOINT_PATH=/data/bloom-560m \
    pytest contrib/models/bloom/test/integration/test_model.py \
    -v -s --timeout=7200
```

`--timeout` comes from the `pytest-timeout` plugin; drop it if the plugin is
not installed.

- Prompts: two short prompts (6 and 11 tokens) and a 2,016-token prompt
  built from fixed word lists, which with its 16 generated tokens reaches
  position 2,031 of the 2,048-token context.
- Reference: 16 greedy tokens per prompt, against an FP32 baseline and a BF16
  pass teacher-forced along the FP32 sequence, both with eager attention (the
  Hugging Face Bloom classes have no SDPA). `TOL_MAP` is the template's BF16
  dense map.
- Assertions: `result.passed` (every prompt passes the two-way check against
  `TOL_MAP`, or the aggregate sigma ratio is at most 1.0, or the aggregate
  Bhattacharyya check passes), then `pp_max_linf_1.5x` and `pp_max_l2_1.5x`
  for every prompt.
- The model scores 250,880 ids, but the tokenizer has 250,680 and no string
  for the 200 padding ids, so the test requests the logits of every id with
  `detokenize=False` instead of using the plugin's generic helper.

### Optional: unit tests

`test/unit/` runs in CPU mode, with no Neuron hardware:

- `test_config.py` (4 tests): the registration contract (architecture,
  exported factory, vLLM's model protocol, the entry point), the config parse
  of the pinned `config.json`, and the configurations that the factory
  rejects (a quantized checkpoint, a head dimension above 123, a split prefill
  without segmented prefill, a model length above 65,536).
- `test_alibi.py` (9 tests): the ALiBi slopes and the augmented attention
  against Hugging Face at TP 1 and TP 2, the BF16 error of the bias, the
  position features and the prefill QKV column tiles.
- `test_tiny_model.py` (7 tests): on a tiny random checkpoint in the
  published layout, `load_weights` at TP 1 and TP 2; a 300-token prefill and
  4 decode steps against Hugging Face (FP32 and BF16, three-way) at TP 1,
  TP 2 and with `apply_residual_connection_post_layernorm=True`; and pad
  slots (-1) in prefill and decode, which must leave the live sequence
  unchanged.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/bloom/test/unit/ -v
```

The unit tests pass with `NEURON_LOGICAL_NC_CONFIG` unset, `1` or `2`. Every
contrib folder has a `test/integration/test_model.py`, so collect one model
folder per pytest invocation, or pass `--import-mode=importlib`.

### Optional: module tests

This folder has no module tests. The unit tests compare the attention layout
and the full model with Hugging Face on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 1 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `bigscience/bloom-560m` at the pinned revision
`ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, no Neuron device | 20 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 1, LNC 1, BF16, batch 1, model length 2,048, single-step prefill, 3 prompts (6, 11 and 2,016 tokens) × 16 greedy tokens | PASSED, two-way validation 2/3 prompts |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, two-way validation 2/3 prompts |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,855-token prompt (a synthetic ledger of 73 trade records and a request for a report), `max_tokens` 128, `temperature` 0, `ignore_eos` | passed: 1,855 prompt tokens, 128 completion tokens (1,983 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0079 at token 9 | 0.0128 at token 9 | 0.0128 at token 9 | 0.0128 at token 9 | 2.0000 at token 3 (within 1 ULP) |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | PASSED | 0.0046 at token 4 | 0.0050 at token 0 | 0.0050 at token 0 | 0.0050 at token 0 | 0.0000 |
| `[1-2048]` | 3/3, 2,016-token ledger | FAILED | 0.0449 (> 0.03) at token 6 | 0.0545 (> 0.05) at token 14 | 0.0545 at token 14 | 0.0849 at token 14 | 14.0000 (> 1 ULP) at token 6 |
| `[4-2048]` | 1/3 | PASSED | 0.0071 at token 9 | 0.0071 at token 9 | 0.0071 at token 9 | 0.0071 at token 9 | 2.0000 at token 3 (within 1 ULP) |
| `[4-2048]` | 2/3 | PASSED | 0.0048 at token 8 | 0.0050 at token 0 | 0.0050 at token 0 | 0.0091 at token 4 | 0.0000 |
| `[4-2048]` | 3/3 | FAILED | 0.0452 (> 0.03) at token 6 | 0.0547 (> 0.05) at token 14 | 0.0547 at token 14 | 0.0849 at token 6 | 14.0000 (> 1 ULP) at token 6 |

Both cases passed on the aggregate `agg_sigma_ratio` (0.7378 and 0.7504,
against 1.0) together with the asserted `pp_max_linf_1.5x` and
`pp_max_l2_1.5x` (3/3 in both), not on the per-prompt two-way check (2/3
prompts); `agg_bc` failed in both. On prompt 3 the argmax divergence is over
1 ULP at generated tokens 6, 7, 11 and 15 (0 is the first) in both cases, with
gaps of 14.0000, 4.0000, 6.0000 and 4.0000, where the Neuron L-inf error
against FP32 is below the CPU BF16 one: 0.0141 against 0.0972 (token 6),
0.0071 against 0.0390 (token 7), 0.0062 and 0.0064 against 0.0399 (token 11),
and 0.0163 against 0.0553 (token 15).

Error against the FP32 reference, max over the 16 generated tokens (the
`[4-2048]` rows are batch row 0):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.0084 | 0.0061 | 0.73x | 0.0046 | 0.0045 | 0.98x |
| `[1-2048]` | 2/3 | 0.0067 | 0.0035 | 0.52x | 0.0030 | 0.0018 | 0.60x |
| `[1-2048]` | 3/3 | 0.1172 | 0.0371 | 0.32x | 0.0607 | 0.0466 | 0.77x |
| `[4-2048]` | 1/3 | 0.0084 | 0.0056 | 0.67x | 0.0046 | 0.0031 | 0.67x |
| `[4-2048]` | 2/3 | 0.0067 | 0.0032 | 0.48x | 0.0030 | 0.0016 | 0.53x |
| `[4-2048]` | 3/3 | 0.1172 | 0.0383 | 0.33x | 0.0607 | 0.0481 | 0.79x |

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. Paris is the largest city in France with a populatio'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,'` (the whole output) |
| `def fibonacci(n):` | `'\n    """\n    Returns the fibonacci coefficient for a given n'` |

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; its greedy completion copies the opening of the prompt.

### Exceptions

- **Prompt 3 is over the two-way K5 and K50 bounds and over 1 ULP in argmax
  divergence** in both cases; both pass on the aggregate σ-ratio.
- **Not tested on device:** TP degrees other than 1 (TP 2 runs only in the CPU
  unit tests), LNC 2, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- **Not tested:** model lengths above 2,048, logit-test batch sizes other than
  1 and 4, prefix caching, chunked and segmented prefill, LoRA, speculative
  decoding and non-greedy sampling.
- **Not implemented:** quantized checkpoints and the FP8 KV cache. Only
  `bigscience/bloom-560m` ran; the factory rejects head dimensions above 123.
- **No dataset evaluation and no performance figures.** The serve outputs are
  not checked against a reference.
- **The offline `LLM(...)` example under Usage was not run as written**; the
  integration test uses the same parallelism, length, prefill and LNC arguments.
