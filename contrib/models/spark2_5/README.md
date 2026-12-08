# Spark2.5 (Text)

Serve a Spark2.5 text model (`XHToken/Spark-X2.5-4B`) with vLLM on AWS
Trainium through the `vllm-neuron` plugin. The implementation is in `src/`,
and `src/README.md` describes the architecture and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/spark2_5
```

The install makes `src/` importable as the `spark2_5_neuron` package and adds
a `vllm.general_plugins` entry point (`src/plugin.py`) that registers two
things in every vLLM process: `Spark2_5ForCausalLM`, and the config class
`Spark2_5HFConfig` (`src/hf_config.py`) for the model type `spark2_5`.
`vllm serve` and `LLM(...)` then find the architecture with no other setup.

The checkpoint ships its configuration code through `auto_map`
(`configuration_spark.py`). With the transformers 5.17.0 of the release that
class does not load (`AttributeError: 'float' object has no attribute 'get'`
from `validate_rope`), so the installed config class parses `config.json`
instead, and no remote code runs. `--trust-remote-code` is not needed; the
installed class is used with or without it. vLLM has no class of its own for
`Spark2_5ForCausalLM`.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host; it listens on port 8000. The first start compiles one
prefill graph and two decode graphs. The timeout variables raise vLLM's limits
for the engine start (600 s by default) and for one model execution (300 s by
default). `VLLM_NEURON_DISABLE_PARALLEL_TRACE=1` traces the warmup graphs one
at a time; the parallel trace is untested for this model:

```bash
export NEURON_LOGICAL_NC_CONFIG=1
export VLLM_NEURON_DISABLE_PARALLEL_TRACE=1
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
vllm serve XHToken/Spark-X2.5-4B \
    --host 127.0.0.1 \
    --revision 0bcb35678590218655dff3765b9e61c83b35e9c4 \
    --tensor-parallel-size 2 \
    --dtype bfloat16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "XHToken/Spark-X2.5-4B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--tensor-parallel-size 2` at LNC 1 uses 2 of the 128 logical NeuronCores
  of a `trn2.48xlarge` (2 physical NeuronCores, 12 GiB of HBM per rank). Each
  rank holds 8 of the 16 Q heads, 2 of the 4 KV heads and 4.16 GiB of model
  weights.
- `"logical_nc_config": 1` is the 0.32.0.1.3.0 default, set explicitly so
  that an inherited `NEURON_LOGICAL_NC_CONFIG` does not change it.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. The factory rejects a smaller value while segmented
  prefill is off.
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[1, 4]` limit
  the compile to one prefill graph and two decode graphs; a shorter prompt
  pads to the 2,048-token prefill graph.
- `all_greedy` makes every request greedy, whatever its `temperature`.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="XHToken/Spark-X2.5-4B",
    revision="0bcb35678590218655dff3765b9e61c83b35e9c4",
    tensor_parallel_size=2,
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
            "num_seqs_buckets": [1, 4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 2, LNC 1) | Not tested |

The Trn2 cell is TP 2 at LNC 1 on one `trn2.48xlarge`, the configuration of
the validation report below; everything outside that cell is untested, not
known-broken. The code in this folder has run on 0.32.0.1.3.0 only.

## Example Checkpoints

- <https://huggingface.co/XHToken/Spark-X2.5-4B>, revision
  `0bcb35678590218655dff3765b9e61c83b35e9c4`. The tests pin this revision
  (set `SPARK2_5_CHECKPOINT_PATH` to a local snapshot of it to skip the
  download). The checkpoint license is Apache 2.0.

Other checkpoints with the `Spark2_5ForCausalLM` architecture were not run.
The factory rejects a checkpoint that is not BF16, a quantized checkpoint,
and a config with `hidden_act` other than `gelu`,
`headwise_attn_output_gate=False`, a `gate_attn_act_mode` other than
`sigmoid`, `attention_bias=True`, `mlp_bias=True`,
`tie_word_embeddings=False`, a layer type other than `sliding_attention` or
`full_attention`, or a RoPE type other than `default`. It also rejects a
tensor-parallel degree that does not divide the Q heads, the MLP, the
vocabulary or the KV heads.

## Testing

The integration test serves the model through vLLM on Neuron and validates
its logits against a reference: `test/spark2_5_reference.py`, an independent
torch transcription of the checkpoint's modeling code (the checkpoint's own
configuration code does not load with transformers 5.17.0), run on the host
CPU in FP32 and in BF16. On a CPU host with transformers 4.57.1 and the pinned
weights, its logits for the test prompts are bitwise equal to those of the
checkpoint's `modeling_spark.py`, in FP32 and in BF16 (for the 1,198-token
prompt, when the modeling code's cache keeps every key). The test needs one
`trn2.48xlarge` (TP 2 at LNC 1). Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep
the reference logits between runs and `SPARK2_5_CHECKPOINT_PATH` to a local
snapshot of the pinned revision. The test sets `logical_nc_config` to 1
itself:

```bash
NEURON_LOGICAL_NC_CONFIG=1 VLLM_NEURON_BACKEND=neuron_native \
VLLM_NEURON_DISABLE_PARALLEL_TRACE=1 VLLM_ENGINE_READY_TIMEOUT_S=7200 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 \
    pytest contrib/models/spark2_5/test/integration/test_model.py \
    -v -s --timeout=10800
```

The integration test does not need the `pip install`: it registers the config
class and the factory itself, from the test process, before it builds the
engine. vLLM's engine-core and worker processes inherit those registrations
through the default `fork` start method, so the test fails early when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The two cases, `test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]`
(batch 1 and batch 4, 2,048-token model length), each validate 16 decoded
tokens for three prompts with the template tolerance map (K5 0.03, K50 0.05,
K1000 0.08, All 0.09, atol 1e-5): two one-sentence prompts and one prompt of
1,152 to 1,248 tokens (1,198 with the pinned tokenizer). 27 of the 36 layers
attend to a 512-token sliding window, so the long prompt crosses the window in
prefill and in every decode step. The test asserts `result.passed`: every
prompt passes its two-way check against the tolerance map, or the aggregate
sigma ratio is at most 1.0, or the aggregate Bhattacharyya check passes. It
also asserts the per-prompt checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for
every prompt: the largest L-inf and L2 errors of the Neuron logits against
FP32 are below 1.5x those of the CPU BF16 reference.

One pytest run can collect only one contrib model's
`test/integration/test_model.py` unless you pass `--import-mode=importlib`,
because every contrib model has a file with that name.

### Optional: unit tests

`test/unit/` needs no Neuron hardware and no Spark2.5 weights:

- `test_loading.py`: the entry point and the registration contract, the
  config class against the pinned `config.json` (also with
  `trust_remote_code=True`), the config mapping, the factory rejections, the
  model at TP 2 on the meta device (shapes, KV spec, and weight mappings
  against the tensors of the published checkpoint), and the fused QKV, gate,
  output projection and MLP weight loaders.
- `test_components.py`: a sliding-window and a full-attention layer through
  prefill (padded with -1 slots) and a batch-2 decode on scrambled block
  tables, against the reference, with the decode of the sliding layer on the
  block table trimmed to the window; the cached K/V of the decode step; a
  sliding decode that ignores the keys before the window; the partial RoPE,
  the RMSNorm and the chunked prefill MLP.
- `test_tiny_e2e.py`: a random-weight tiny Spark2.5 checkpoint (a 32-token
  window) served through vLLM in CPU mode at TP 2 and TP 1, with prompts of
  150 and 70 tokens at batch 1 and batch 2, its logits checked against the
  reference in FP32 and BF16; and the factory stopping an engine that would
  split a prompt without segmented prefill.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/spark2_5/test/unit/ -v --timeout=1800
```

CPU mode runs the PyTorch paths of the kernels, so the unit tests check the
model code and the weight layout, not the NKI kernels.

### Optional: module tests

This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-05)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 2 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [XHToken/Spark-X2.5-4B](https://huggingface.co/XHToken/Spark-X2.5-4B)
at the pinned revision `0bcb35678590218655dff3765b9e61c83b35e9c4`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` | 52 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 2, LNC 1, BF16, batch 1, model length 2,048, 3 prompts (6, 11 and 1,198 tokens) × 16 greedy tokens | PASSED, aggregate σ-ratio 0.8395 ≤ 1.0; per-prompt 2/3 |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED, aggregate σ-ratio 0.8395 ≤ 1.0; per-prompt 2/3 |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32 | passed (3/3 prompts), 32 completion tokens each, the same tokens as the checkpoint's `modeling_spark.py` in BF16 on a CPU host |
| `vllm serve` long-prompt smoke | The same server, a 1,240-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,240 prompt tokens, 512 completion tokens (1,752 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | PASSED | 0.0268 at token 15 | 0.0184 at token 15 | 0.0258 at token 14 | 0.0121 at token 13 | none |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | FAILED | 0.0445 (> 0.03) at token 0 | 0.0296 at token 0 | 0.0400 at token 0 | 0.0247 at token 0 | none |
| `[1-2048]` | 3/3, 1,198-token inventory list | PASSED | 0.0273 at token 0 | 0.0175 at token 6 | 0.0248 at token 8 | 0.0169 at token 8 | none |
| `[4-2048]` | 1/3 | PASSED | 0.0268 at token 15 | 0.0184 at token 15 | 0.0258 at token 14 | 0.0121 at token 13 | none |
| `[4-2048]` | 2/3 | FAILED | 0.0445 (> 0.03) at token 0 | 0.0296 at token 0 | 0.0400 at token 0 | 0.0247 at token 0 | none |
| `[4-2048]` | 3/3 | PASSED | 0.0273 at token 0 | 0.0175 at token 6 | 0.0248 at token 8 | 0.0169 at token 8 | none |

Tokens are generated tokens (0 is the first), and all 4 batch rows of
`[4-2048]` give the `[1-2048]` values. Both cases passed on the aggregate
`agg_sigma_ratio`, 0.8395 ≤ 1.0, with the asserted `pp_max_linf_1.5x` and
`pp_max_l2_1.5x` at 3/3; `agg_bc` fails, and the per-prompt two-way check is
2/3 because prompt 2 is over the K5 bound at generated tokens 0, 4 and 12.

Error against the FP32 reference per prompt: the maximum over the 16
generated tokens, at the token in parentheses (`[4-2048]`: batch row 0).

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.0174 (13) | 0.0092 (13) | 0.53x | 0.0189 (13) | 0.0097 (13) | 0.51x |
| `[1-2048]` | 2/3 | 0.0178 (0) | 0.0223 (1) | 1.25x | 0.0248 (1) | 0.0298 (1) | 1.20x |
| `[1-2048]` | 3/3 | 0.0184 (8) | 0.0216 (8) | 1.17x | 0.0059 (8) | 0.0057 (8) | 0.97x |
| `[4-2048]` | 1/3 | 0.0174 (13) | 0.0092 (13) | 0.53x | 0.0189 (13) | 0.0097 (13) | 0.51x |
| `[4-2048]` | 2/3 | 0.0178 (0) | 0.0223 (1) | 1.25x | 0.0248 (1) | 0.0298 (1) | 1.20x |
| `[4-2048]` | 3/3 | 0.0184 (8) | 0.0216 (8) | 1.17x | 0.0059 (8) | 0.0057 (8) | 0.97x |

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris.\nující\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n'` (the whole output) |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'nnnnnnnnnnnnnnnnnnnnnnnnnNnNnNnN'` (the whole output) |

The long-prompt smoke (a synthetic ledger of 36 trade records and a request
for a report) checks token counts and the finish reason only; its completion
starts `' Here is a detailed report summarizing the ledger of trade r'`.

### Model configuration

The architecture class is `Spark2_5ForCausalLM` (`src/factory.py` validates
the config and selects `src/model.py`). The residual stream is FP32, as in
the checkpoint's modeling code, and the tensor-parallel partial sums of the
output projection and of the MLP are reduced in FP32. The LM head computes
in BF16 from the BF16 output of the final norm.

### Exceptions

- **Not tested on device:** TP degrees other than 2 (TP 1 runs only in the CPU
  unit tests), LNC 2, data parallelism, more than one node, Trn3 and other
  vLLM Neuron versions.
- **Context length:** every run uses a 2,048-token model length, and the
  logits are validated to position 1,214 (1,198 + 16). Longer prompts and
  model lengths above 2,048, up to 1,048,576, are untested.
- **Not supported:** weight quantization; the factory rejects a quantized
  checkpoint.
- **Not tested:** the FP8 KV cache, prefix caching, chunked and segmented
  prefill, LoRA, speculative decoding, non-greedy sampling, async scheduling
  and the parallel warmup trace.
- **No dataset evaluation and no performance figures.**
