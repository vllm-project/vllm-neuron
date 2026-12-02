# Contrib Model: Bloom (bloom-560m, Text)

[bigscience/bloom-560m](https://huggingface.co/bigscience/bloom-560m) is a
559M-parameter multilingual decoder-only language model: 24 layers, hidden
size 1024, multi-head attention with 16 heads, ALiBi position biases instead
of RoPE, LayerNorm with bias (also directly after the word embedding), a
non-gated GELU MLP of size 4096 and a 250,880-id vocabulary with tied
embeddings. The BLOOM models were trained on 2,048-token sequences.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16. The plugin's attention kernels have no bias input, so the
implementation puts ALiBi into pad dims of each attention head, where the
kernels compute it as part of the QK dot product. See
[src/README.md](src/README.md) for the architecture, the ALiBi layout and the
feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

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

This is the serve command that the serve smoke of the validation report runs:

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
- `--tensor-parallel-size 1` with `"logical_nc_config": 1`: one logical
  NeuronCore at LNC 1, of the 128 logical NeuronCores that a `trn2.48xlarge`
  has at LNC 1. LNC 1 is the default of vLLM Neuron 0.32.0.1.3.0; the
  explicit value keeps it when the environment presets
  `NEURON_LOGICAL_NC_CONFIG` to another degree. The model has about 1.1 GB of
  BF16 weights, which fit in the HBM of one logical core at LNC 1.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`: every prompt
  prefills in one step. Without segmented prefill, the prefill path attends
  only to the tokens of its own step, so `src/factory.py` rejects a smaller
  value unless segmented prefill is on.
- `--no-enable-prefix-caching`: prefix caching needs segmented prefill. The
  plugin leaves segmented prefill off when `--max-num-batched-tokens` is not
  smaller than `--max-model-len`, and then refuses to start with prefix
  caching on.

The plugin's weight loader reads `model.safetensors` of a Hub id from the
default branch; `--revision` pins the config and the tokenizer. The pinned
revision was the head of the default branch when this README was written. To
pin the weights as well, download the revision and serve the local directory:

```bash
hf download bigscience/bloom-560m \
    --revision ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971 \
    --include "*.json" "model.safetensors" \
    --local-dir /data/bloom-560m
```

The repository also holds `pytorch_model.bin`, Flax and ONNX copies of the
weights, which are not needed.

`config.json` of this checkpoint has no length field. Without
`--max-model-len`, vLLM logs a warning and assumes 2,048; it also accepts a
larger `--max-model-len` without `VLLM_ALLOW_LONG_MAX_MODEL_LEN`, because it
derives no limit from this config. Only 2,048 was tested: longer lengths are
untested, and `src/factory.py` rejects lengths above 65,536 (the limit of the
exact ALiBi position features). The `bigscience/bloomz-560m` config sets
`seq_length` to 2048, so for that checkpoint a larger `--max-model-len` also
needs `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`.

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

Without the install, register the factory from your own script before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)), as
`test/integration/test_model.py` does:

```python
from vllm import ModelRegistry

# Your copy of contrib/models/bloom/src/, under whatever name you gave it.
from your_package.factory import BloomForCausalLM

ModelRegistry.register_model("BloomForCausalLM", BloomForCausalLM)
```

That registration reaches the engine-core and worker processes only because
they are `fork`ed from your process (the default). Because vLLM ships its own
`BloomForCausalLM`, a process that misses it does not report an unknown
architecture: it resolves vLLM's class, which has no `from_configs`, so the
Neuron model runner fails. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn`, and for
`vllm serve`, use the install above.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

The matrix is keyed on the Neuron SDK of the container and the vLLM Neuron
plugin version. The code in this folder targets vLLM Neuron 0.32.0.1.3.0
only. Everything outside the tested cell is untested, not known-broken.

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | TP 1, LNC 1: device results pending | Not tested |

| Feature | Status |
|---|---|
| BF16 compute (FP16 checkpoint) | The tested configuration |
| Tensor parallelism | TP 1 is the tested configuration. TP 2 runs in the CPU unit tests only. Other degrees that divide the 16 heads are accepted and not tested |
| Max model length | 2,048 tested. Longer lengths up to 65,536 are accepted and not tested |
| Prefix caching, segmented prefill | Code path present, not tested: disable prefix caching as above |
| Speculative decoding, quantized checkpoints, FP8 KV cache | Not supported or not tested |

## Example Checkpoints

- <https://huggingface.co/bigscience/bloom-560m> at revision
  `ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971`, the checkpoint and revision
  that the tests pin.

Other Bloom checkpoints share the architecture but were not run, for example
`bigscience/bloomz-560m`, which has the same geometry. The factory rejects
configurations that the implementation does not handle: a
`quantization_config`, and a head dimension above 123, because the ALiBi
layout needs 5 free dims of the 128-dim padded head. `bigscience/bloom-7b1`
(32 heads of 128 dims) is therefore rejected.

## Testing

The tests read the checkpoint from `BLOOM_CHECKPOINT_PATH` (a local directory
of the pinned revision, see the download command above). Without it they
download the pinned revision from the Hugging Face Hub. The tests reach the
implementation through `test/_local_src.py`, which loads `src/` by file
location under the module name `contrib_bloom_src`, so they need neither the
install nor the repository root on `sys.path`.

### Integration test

Serves the model through vLLM on Neuron at TP 1 and LNC 1 on one node (one
NeuronCore) with the offline `LLM(...)` API. It validates the raw logits of 16
greedy tokens for each of three prompts against a Hugging Face reference (an
FP32 baseline, and a BF16 pass teacher-forced along the FP32 sequence) with
`multi_prompt_logit_validation`, at batch 1 and batch 4 with a 2,048-token
model length:

```bash
BLOOM_CHECKPOINT_PATH=/data/bloom-560m \
    pytest contrib/models/bloom/test/integration/test_model.py \
    -v -s --timeout=7200
```

`--timeout` comes from the `pytest-timeout` plugin (`pip install
pytest-timeout`); drop it if the plugin is not installed.

- The prompts are two short prompts (30 and 24 tokens) and one long prompt of
  2,016 tokens, built in the test from fixed word lists. With its 16 generated
  tokens, the long prompt reaches position 2,031 of the 2,048-token context.
- The test asserts `result.passed`, and then the per-prompt FP32 checks
  `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every prompt (3/3).
  `result.passed` is true when every prompt passes the two-way check against
  `TOL_MAP`, or when the aggregate sigma ratio is at most 1.0, or when the
  aggregate Bhattacharyya check passes.
- The tolerance map is the template's BF16 dense map: argmax divergence bound
  `1e-5`, top-K logit bounds 0.03 (K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09
  (all).
- The Hugging Face Bloom classes do not support SDPA, so the reference loads
  with eager attention.
- The model scores 250,880 ids, but the tokenizer has 250,680. The test
  requests the logits of every id with `detokenize=False`, because the
  plugin's generic helper sizes each row from the tokenizer, and the tokenizer
  has no string for the 200 padding ids. `ignore_eos=True` decodes all 16
  tokens, as the reference does.

### Optional: unit tests

`test/unit/` runs in CPU mode, with no Neuron hardware:

- `test_config.py` (4 tests): the registration contract (the architecture of
  the pinned `config.json`, the exported factory, vLLM's text-generation
  model protocol, the entry point in `pyproject.toml` and `src/plugin.py`),
  the config parse of the pinned `config.json`, and the configurations that
  the factory rejects (a quantized checkpoint, a head dimension above 123, a
  split prefill without segmented prefill, a model length above 65,536).
- `test_alibi.py` (9 tests): the ALiBi slopes against Hugging Face, the
  augmented attention against the Hugging Face ALiBi attention for one rank
  of TP 1 and of TP 2, the BF16 error of the bias, the position features and
  the prefill QKV column tiles.
- `test_tiny_model.py` (7 tests): on a tiny random checkpoint in the
  published layout, the full `load_weights` path at TP 1 and TP 2 against the
  checkpoint tensors; a 300-token prefill and 4 decode steps against the
  Hugging Face model (FP32 and BF16, three-way) at TP 1, TP 2 and with
  `apply_residual_connection_post_layernorm=True`; and pad slots (-1) in a
  padded prefill and a padded decode batch, which must leave the logits and
  the KV cache of the live sequence unchanged.

`test_config.py` reads `config.json` from `BLOOM_CHECKPOINT_PATH`, or
downloads that one file at the pinned revision.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/bloom/test/unit/ -v
```

The unit tests pass with `NEURON_LOGICAL_NC_CONFIG` unset, `1` or `2`: the
decode steps of `test_tiny_model.py` use a context of 512 cache slots, which
the CPU fallback of the decode attention mask accepts at LNC 1 and LNC 2.

Every contrib folder has a `test/integration/test_model.py`, so collect one
model folder per pytest invocation, or pass `--import-mode=importlib`.

### Optional: module tests

This folder has no module tests. The unit tests compare the attention layout
and the full model with Hugging Face on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Device results pending. The CPU unit tests below ran on 2026-12-02 in the
image of the environment table, without Neuron devices.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` | `trn2.48xlarge`, 1 node | 1 | 1 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0 | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `bigscience/bloom-560m` at revision
`ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native`, the image above without Neuron devices | 20 passed, 0 failed |
| Integration logit test, `test_model_accuracy[1-2048]` | batch 1, max model length 2,048, TP 1, LNC 1 | Device results pending |
| Integration logit test, `test_model_accuracy[4-2048]` | batch 4, max model length 2,048, TP 1, LNC 1 | Device results pending |
| `vllm serve` smoke | the serve command under Usage, three short `/v1/completions` requests | Device results pending |
| `vllm serve` long-prompt smoke | the serve command under Usage, one prompt of at most 1,856 tokens with `max_tokens` 128 | Device results pending |

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending.

### Exceptions

- Device results are pending for every device row above.
- Tensor parallel degrees other than 1 on device, and Trn3.
- vLLM Neuron versions other than 0.32.0.1.3.0.
- Model lengths above 2,048.
- Checkpoints other than `bigscience/bloom-560m`.
- Quantized checkpoints and the FP8 KV cache (not implemented).
- Prefix caching, chunked and segmented prefill (the segmented-attention path
  is in `src/model.py`, not tested).
- LoRA, speculative decoding (the rejection-sampler branch is not exercised),
  and non-greedy on-device sampling.
- Dataset evaluations and performance figures: none are stated.
