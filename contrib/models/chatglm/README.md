# Contrib Model: ChatGLM (ChatGLM3-6B, Text)

Serve [zai-org/chatglm3-6b](https://huggingface.co/zai-org/chatglm3-6b), a
6.2B-parameter bilingual (Chinese and English) dialogue model, with vLLM on AWS
Trainium2 through the `vllm-neuron` plugin, in BF16. It is a dense decoder with
2 KV groups, a QKV bias and rotary embeddings on half of each head. The
implementation is in `src/`, and [src/README.md](src/README.md) describes the
architecture, the weight layout and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

The weights are published under the ChatGLM3-6B Model License
(`MODEL_LICENSE` in the checkpoint repository): free for academic research,
registration required for commercial use, and some uses forbidden. Read it
before you use the weights. The code in this folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/chatglm
```

The install adds `src/` as the package `chatglm_neuron` and a
`vllm.general_plugins` entry point (`src/plugin.py`) that registers the factory
for `ChatGLMModel` (the architecture in the checkpoint's `config.json`) and
`ChatGLMForConditionalGeneration` in every vLLM process, so `vllm serve` and
`LLM(...)` need no other setup. vLLM ships its own ChatGLM class for both
names; while this folder is installed, the registration replaces it.
`pip uninstall vllm-neuron-contrib-chatglm` removes the registration.

### Serve with the OpenAI-compatible server

This is the command of the serve smoke in the validation report:

```bash
vllm serve zai-org/chatglm3-6b \
    --revision e9e0406d062cdb887444fe5bd546833920abd4ac \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048]}}'
```

- `--trust-remote-code` is for the checkpoint's tokenizer
  (`tokenization_chatglm.py`); vLLM reads `config.json` with its own
  `ChatGLMConfig`.
- `--dtype bfloat16`: the checkpoint stores FP16 weights and the
  implementation computes in BF16.
- `--tensor-parallel-size 8` at `"logical_nc_config": 1` puts 4 query heads
  and one KV head on each of 8 logical NeuronCores, about 1.6 GB of the 12.5 GB
  of BF16 weights per rank. LNC 1 is the plugin default; the explicit value
  keeps it when the environment presets `NEURON_LOGICAL_NC_CONFIG`.
- `--max-num-batched-tokens` equal to `--max-model-len` prefills every prompt
  in one step. Without segmented prefill the prefill path attends only to its
  own step, so `src/factory.py` rejects a smaller value.
- `--no-enable-prefix-caching`: at these settings the plugin leaves segmented
  prefill off, and then refuses to start with prefix caching on.

`--host 127.0.0.1` keeps the server on the loopback interface. `--revision`
pins the config and the tokenizer, but the plugin's weight loader reads the
safetensors shards of a Hub id from the default branch. To pin the weights as
well, download the revision and serve the local directory:

```bash
hf download zai-org/chatglm3-6b \
    --revision e9e0406d062cdb887444fe5bd546833920abd4ac \
    --include "*.json" "*.safetensors" "*.py" "tokenizer.model" \
    --local-dir /data/chatglm3-6b
```

`config.json` sets `seq_length` to 8,192, which vLLM takes as the maximum
model length; a larger `--max-model-len` needs
`VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`. Only 2,048 was tested.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "zai-org/chatglm3-6b",
        "prompt": "The capital of France is",
        "max_tokens": 32
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="zai-org/chatglm3-6b",
    revision="e9e0406d062cdb887444fe5bd546833920abd4ac",
    trust_remote_code=True,
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {"num_batched_tokens_buckets": [2048]},
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, register the factory from your own script before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)), as
`test/integration/test_model.py` does:

```python
from vllm import ModelRegistry

# Your copy of contrib/models/chatglm/src/, under whatever name you gave it.
from your_package.factory import ChatGLMForCausalLM

for arch in ("ChatGLMModel", "ChatGLMForConditionalGeneration"):
    ModelRegistry.register_model(arch, ChatGLMForCausalLM)
```

The engine-core and worker processes inherit that registration only when
they are `fork`ed (the default); a process that misses it resolves vLLM's own
ChatGLM class and fails at model load. For `vllm serve` or
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, use the install.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Working (TP 8, LNC 1) | Not tested |

## Example Checkpoints

- <https://huggingface.co/zai-org/chatglm3-6b> at revision
  `e9e0406d062cdb887444fe5bd546833920abd4ac`, the only checkpoint with
  recorded runs and the revision that the tests pin.

Other ChatGLM2 and ChatGLM3 checkpoints share the architecture but were not
run. The factory rejects `original_rope=False`, `rmsnorm=False` (LayerNorm),
`post_layer_norm=False`, `apply_residual_connection_post_layernorm=True`,
`add_bias_linear=True`, `quantization_bit`, a `quantization_config`,
`pre_seq_len` (P-tuning), a `kv_channels` above 128 or not a multiple of 4, and
a TP degree that gives an odd number of query heads per rank or does not split
the KV groups, the MLP width or the vocabulary. ChatGLM3-6B uses none of these.

## Testing

The tests read the checkpoint from `CHATGLM3_6B_CHECKPOINT_PATH` (a local copy
of the pinned revision), or download the pinned revision from the Hub. They
load `src/` by file location through `test/_local_src.py`, under the module
name `contrib_chatglm_src`, so they need neither the install nor the
repository root on `sys.path`. No test runs the checkpoint's remote code.

### Integration test

Serves the model through vLLM on Neuron at TP 8 and LNC 1 (8 logical
NeuronCores on one node) and validates the raw logits of 16 greedy tokens for
each of two prompts with `multi_prompt_logit_validation`, at batch 1 and
batch 4 with a 2,048-token model length:

```bash
CHATGLM3_6B_CHECKPOINT_PATH=/data/chatglm3-6b VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/chatglm/test/integration/test_model.py \
    -v -s --timeout=7200
```

`--timeout` needs the `pytest-timeout` plugin.

- The prompts are `"The color of the sky is"` (8 tokens) and `"A short
  summary of the history of the printing press:"` (13 tokens), counting the
  `[gMASK] sop` prefix. The test tokenizes them with sentencepiece
  (`tokenizer.model`) and runs the engine with `skip_tokenizer_init=True`.
- The reference is `test/chatglm_reference.py`, a torch transcription of the
  checkpoint's modeling code (FP32 baseline, BF16 pass teacher-forced along
  the FP32 sequence), which the unit tests check against transformers'
  `GlmForCausalLM`.
- `TOL_MAP` bounds the top-K logit error at 0.03 (K5), 0.05 (K50), 0.08
  (K1000) and 0.09 (all); an argmax divergence passes within 1 BF16 ULP. The
  test asserts `result.passed`: every prompt within `TOL_MAP`, or an
  aggregate σ-ratio of at most 1.0, or a passing aggregate Bhattacharyya check.
- The model scores 65,024 ids and the tokenizer has 64,798, so each logit row
  has the model's width.

### Optional: unit tests

`test/unit/` needs no Neuron hardware. It covers the registration contract
and the entry point, the config parse and the configurations the factory
rejects (`test_config.py`), the QKV row selection, the permuted RoPE and
`linear_fp32_acc` (`test_layers.py`), the reference against transformers'
`GlmForCausalLM` (`test_reference.py`), and, on a tiny random checkpoint, the
weight load, prefill, decode and pad slots at TP 1, 2 and 4
(`test_tiny_model.py`) and a run through vLLM's `LLM(...)` at TP 1
(`test_vllm_engine.py`). Only `test_config.py` reads the real checkpoint
(`config.json`, `tokenizer_config.json` and `tokenizer.model`).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/chatglm/test/unit/ -v
```

One pytest invocation can collect only one contrib model's
`test/integration/test_model.py` unless you pass `--import-mode=importlib`.

This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint at revision `e9e0406d062cdb887444fe5bd546833920abd4ac` (the server
read the weights from the default branch, which was at that revision).
`VLLM_NEURON_BACKEND=neuron_native` and `NEURON_LOGICAL_NC_CONFIG=1` were set.
Each worker logged `Neuron HBM: 1.50 GiB used, 10.50 GiB free (trn2, LNC 1)`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `CHATGLM3_6B_CHECKPOINT_PATH` set | 36 passed, 0 failed, 0 skipped (320.81 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, 2 prompts × 16 greedy tokens | PASSED (104.187 s) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (156.876 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/chatglm` | passed (3/3 prompts) |
| `vllm serve` long-prompt smoke | The same server, a 1,706-token prompt (one prefill step), `max_tokens` 256, `temperature` 0, `ignore_eos` | passed: 256 completion tokens (1,962 of the 2,048 positions), `finish_reason` `length`, 2.9 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0094 at token 11 | 0.0094 at token 11 | 0.0118 at token 9 | 0.0128 at token 1 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0087 at token 4 | 0.0087 at token 4 | 0.0103 at token 0 | 0.0155 at token 0 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0087 at row 3, token 8 | 0.0101 at row 1, token 4 | 0.0135 at row 3, token 11 | 0.0154 at row 3, token 11 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0095 at row 0, token 3 | 0.0101 at row 0, token 10 | 0.0104 at row 3, token 15 | 0.0155 at row 0, token 0 | 0.0000 (one divergence, at row 3, token 5) |

Neuron against the CPU BF16 reference; token is the generated token (0 is the
first), row is the batch row. Both cases passed `result.passed` on the
per-prompt two-way check (2/2 prompts); the aggregate σ-ratio is 0.9547
(`[1-2048]`) and 0.9212 (`[4-2048]`), and `agg_bc` is PASS in both.

`[4-2048]` prompt 2: at generated token 5 of batch row 3, Neuron's greedy
token is not the argmax of the CPU BF16 reference. Neuron's logits for the two
tokens tie (gap 0.0000, within 1 ULP), and the validator continues along the
FP32 reference tokens. No other row or case diverges.

Error against the FP32 reference (max over the 16 generated tokens; the log
prints these for batch row 0 only):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0106 | 0.0101 | 0.95x | 0.0169 | 0.0180 | 1.07x |
| `[1-2048]` | 2/2 | 0.0107 | 0.0105 | 0.98x | 0.0178 | 0.0161 | 0.90x |
| `[4-2048]` | 1/2 | 0.0106 | 0.0107 | 1.01x | 0.0169 | 0.0153 | 0.91x |
| `[4-2048]` | 2/2 | 0.0107 | 0.0105 | 0.98x | 0.0178 | 0.0155 | 0.87x |

Informational checks that `result.passed` does not use: `pp_max_linf_1.5x`,
`pp_max_l2_1.5x`, `pp_tok_linf_1.5x` and `pp_tok_l2_1.5x` are 2/2 in both
cases; `agg_linf_1.2x` is FAIL in both (up to 1.25x in `[1-2048]` and 1.27x in
`[4-2048]`).

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
3, 32 and 32 completion tokens. Graph compilation and warmup took 128.882 s.

| Prompt | First 60 characters of the completion |
|---|---|
| `The capital of France is` | `' Paris.'` (the whole output, 3 tokens) |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 1:\n        return n\n    else:\n        return fi'` |

One request with all three prompts at `max_tokens` 16 returned a prefix of
each output. The long-prompt smoke (a synthetic ledger of 49 trade records)
checks the lengths and the finish reason only; its completion starts
`' The following is a summary of the ledger of trade records f'`.

### Exceptions

- **Untested configurations.** TP sizes other than 8 on Neuron (TP 1, 2 and
  4 run only in the CPU unit tests, on a tiny random checkpoint), LNC 2,
  Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- **Short-prompt logit validation only.** Logits are validated for the first
  16 generated tokens of the two prompts (sequences of at most 29 tokens) at
  batch 1 and 4. No Neuron run goes past 1,962 positions; model lengths other
  than 2,048, up to the 8,192 of `seq_length`, are untested.
- **Not supported:** quantized checkpoints, the FP8 KV cache, LoRA and
  pipeline parallelism.
- **Not tested:** prefix caching, chunked and segmented prefill (the
  segmented-attention path is in `src/model.py`), speculative decoding,
  asynchronous scheduling, non-greedy sampling, the chat template and
  `/v1/chat/completions`, and checkpoints other than `zai-org/chatglm3-6b`.
- **Usage examples.** The offline `LLM(...)` example and the `curl` request
  were not run as written; the integration test builds `LLM(...)` with the
  same parallelism, length, prefill and LNC arguments.
- **No accuracy-benchmark score and no performance figures.**
