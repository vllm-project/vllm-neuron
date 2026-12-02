# Contrib Model: ChatGLM (ChatGLM3-6B, Text)

[zai-org/chatglm3-6b](https://huggingface.co/zai-org/chatglm3-6b) is a
6.2B-parameter bilingual (Chinese and English) dialogue model of the ChatGLM
family: 28 decoder layers, hidden size 4096, 32 query heads that share 2 KV
groups (head dim 128) with a bias on the fused QKV projection, rotary position
embeddings on half of each head, RMSNorm, a SwiGLU MLP of size 13,696, an
untied output layer and a 65,024-id vocabulary. `config.json` sets
`seq_length` to 8,192.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16. See [src/README.md](src/README.md) for the architecture, the
weight layout and the feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

The weights are published under the ChatGLM3-6B Model License
(`MODEL_LICENSE` in the checkpoint repository). It permits free use for
academic research, requires a registration for commercial use, and forbids
some uses (for example military or illegal purposes). Read it before you use
the weights. The code in this folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/chatglm
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers the factory for `ChatGLMModel` (the architecture in the
checkpoint's `config.json`) and `ChatGLMForConditionalGeneration` in every
vLLM process (the front end, the engine core and each Neuron worker), so
`vllm serve` and `LLM(...)` find it with no other setup. vLLM ships its own
ChatGLM class for both names; while this folder is installed, the
registration replaces it with this implementation.
`pip uninstall vllm-neuron-contrib-chatglm` removes the registration.

This implementation differs from vLLM's own ChatGLM class: it rejects
`original_rope=False`, `rmsnorm=False` (LayerNorm),
`apply_residual_connection_post_layernorm=True`, `add_bias_linear=True`,
`post_layer_norm=False`, quantized checkpoints and P-tuning prefixes
(`pre_seq_len`), and it has no LoRA or pipeline-parallel support. ChatGLM3-6B
uses none of these.

### Serve with the OpenAI-compatible server

This is the serve command that the serve smoke of the validation report runs:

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

- `--trust-remote-code`: the tokenizer of the checkpoint is remote code
  (`tokenization_chatglm.py`). vLLM reads `config.json` with its own
  `ChatGLMConfig`, so the model config needs no remote code. The serve smoke
  is the only run in the validation report that loads this tokenizer; the
  integration test tokenizes with sentencepiece and gives the engine token
  ids.
- `--dtype bfloat16`: the checkpoint stores FP16 weights, and the
  implementation computes in BF16.
- `--tensor-parallel-size 8` with `"logical_nc_config": 1`: 8 logical
  NeuronCores at LNC 1, of the 128 logical NeuronCores that a
  `trn2.48xlarge` has at LNC 1. Each rank holds 4 of the 32 query heads and
  one KV head; each of the 2 KV groups is on 4 ranks. LNC 1 is the default of
  vLLM Neuron 0.32.0.1.3.0; the explicit value keeps it when the environment
  presets `NEURON_LOGICAL_NC_CONFIG` to another degree. The model has about
  12.5 GB of BF16 weights, about 1.6 GB per rank at TP 8: in the validation
  run each worker logged 1.50 GiB of model weights of the 12.00 GiB of HBM of
  one logical core at LNC 1.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`: every prompt
  prefills in one step. Without segmented prefill, the prefill path attends
  only to the tokens of its own step, so `src/factory.py` rejects a smaller
  value unless segmented prefill is on.
- `--no-enable-prefix-caching`: prefix caching needs segmented prefill. The
  plugin leaves segmented prefill off when `--max-num-batched-tokens` is not
  smaller than `--max-model-len`, and then refuses to start with prefix
  caching on.
- `--no-async-scheduling` and `"num_batched_tokens_buckets": [2048]`: the
  scheduling and the one prefill shape of the integration test.

The plugin's weight loader reads the safetensors shards of a Hub id from the
default branch; `--revision` pins the config and the tokenizer. The pinned
revision was the head of the default branch when this README was written, so
the serve smoke of the validation report read the weights of the pinned
revision. To pin the weights as well, download the revision and serve the
local directory:

```bash
hf download zai-org/chatglm3-6b \
    --revision e9e0406d062cdb887444fe5bd546833920abd4ac \
    --include "*.json" "*.safetensors" "*.py" "tokenizer.model" \
    --local-dir /data/chatglm3-6b
```

The repository also holds `pytorch_model-*.bin` copies of the weights, which
are not needed.

`config.json` sets `seq_length` to 8,192, which vLLM takes as the maximum
model length; a larger `--max-model-len` needs
`VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`. Only a model length of 2,048 was tested:
longer lengths are untested.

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

# With `pip install -e contrib/models/chatglm`, the entry point registers the
# architecture in this process and in the engine and worker processes.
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

The integration test uses these engine arguments, with
`skip_tokenizer_init=True` instead of `trust_remote_code=True`, plus its
compile buckets and the logit-validation settings.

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

That registration reaches the engine-core and worker processes only because
they are `fork`ed from your process (the default). Because vLLM ships its own
ChatGLM class, a process that misses it does not report an unknown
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
| Trn2 (`trn2.48xlarge`) | Working (TP 8, LNC 1) | Not tested |

| Feature | Status |
|---|---|
| BF16 compute (FP16 checkpoint) | The tested configuration |
| Tensor parallelism | TP 8 is the tested configuration. TP 1, 2 and 4 run in the CPU unit tests only. Other degrees that the factory accepts are not tested |
| Max model length | 2,048 tested, with prompts of 8 and 13 tokens and 16 generated tokens in the logit test, and one prompt of 1,706 tokens with 256 generated tokens (1,962 positions) in the long-prompt serve smoke, which has no reference comparison. Longer lengths up to 8,192 are accepted and not tested |
| Prefix caching, segmented prefill | Code path present, not tested: disable prefix caching as above |
| Speculative decoding, quantized checkpoints, FP8 KV cache, LoRA | Not supported or not tested |

## Example Checkpoints

- <https://huggingface.co/zai-org/chatglm3-6b> at revision
  `e9e0406d062cdb887444fe5bd546833920abd4ac`, the checkpoint and revision
  that the tests pin.

Other ChatGLM2 and ChatGLM3 checkpoints share the architecture but were not
run. For example, the `config.json` of `zai-org/chatglm2-6b` has the same
layer geometry and sets `seq_length` to 32,768. The factory rejects
configurations that the implementation does not handle: `original_rope=False`,
`rmsnorm=False`, `post_layer_norm=False`,
`apply_residual_connection_post_layernorm=True`, `add_bias_linear=True`,
`quantization_bit`, a `quantization_config`, `pre_seq_len`, a `kv_channels`
above 128 or not a multiple of 4, and a TP degree that gives an odd number of
query heads per rank or does not split the KV groups, the MLP width or the
vocabulary.

## Testing

The tests read the checkpoint from `CHATGLM3_6B_CHECKPOINT_PATH` (a local
directory of the pinned revision, see the download command above). Without it
they download the pinned revision from the Hugging Face Hub. The tests reach
the implementation through `test/_local_src.py`, which loads `src/` by file
location under the module name `contrib_chatglm_src`, so they need neither the
install nor the repository root on `sys.path`. No test runs the remote code of
the checkpoint.

### Integration test

Serves the model through vLLM on Neuron at TP 8 and LNC 1 on one node (8
logical NeuronCores) with the offline `LLM(...)` API. It validates the raw
logits of 16 greedy tokens for each of two prompts against a CPU reference
(an FP32 baseline, and a BF16 pass teacher-forced along the FP32 sequence)
with `multi_prompt_logit_validation`, at batch 1 and batch 4 with a
2,048-token model length:

```bash
CHATGLM3_6B_CHECKPOINT_PATH=/data/chatglm3-6b VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/chatglm/test/integration/test_model.py \
    -v -s --timeout=7200
```

`--timeout` comes from the `pytest-timeout` plugin (`pip install
pytest-timeout`); drop it if the plugin is not installed.

- The prompts are `"The color of the sky is"` (8 tokens) and `"A short
  summary of the history of the printing press:"` (13 tokens), with the
  `[gMASK] sop` prefix of the ChatGLM3 tokenizer. Context lengths above these
  prompts plus 16 generated tokens are not logit-validated.
- The test asserts `result.passed`. `result.passed` is true when every prompt
  passes the two-way check against `TOL_MAP`, or when the aggregate sigma
  ratio is at most 1.0, or when the aggregate Bhattacharyya check passes.
- The tolerance map is the template's BF16 dense map: an absolute term of
  `1e-5` on every key, and relative top-K logit bounds 0.03 (K=5), 0.05
  (K=50), 0.08 (K=1000) and 0.09 (all). An argmax divergence passes when
  Neuron's logits for its own token and for the reference's token differ by
  at most 1 BF16 ULP, the default of `multi_prompt_logit_validation`.
- The reference is `test/chatglm_reference.py`, a torch transcription of the
  checkpoint's modeling code, which the tests do not run. The unit tests
  check it against transformers' `GlmForCausalLM` in FP32.
- The test tokenizes with sentencepiece (`tokenizer.model`) and the
  `[gMASK] sop` prefix, and the engine runs with `skip_tokenizer_init=True`.
- The model scores 65,024 ids, but the tokenizer has 64,798. The test
  requests the logits of every id with `detokenize=False` and builds each row
  with the model's width. `ignore_eos=True` decodes all 16 tokens, as the
  reference does.

### Optional: unit tests

`test/unit/` runs in CPU mode, with no Neuron hardware:

- `test_config.py` (14 tests): the registration contract (the architecture
  of the pinned `config.json`, the exported factory, vLLM's text-generation
  model protocol, the entry point in `pyproject.toml` and `src/plugin.py`
  for both architecture strings), the config parse of the pinned
  `config.json` as a dict and as vLLM's `ChatGLMConfig`, the configurations
  and TP degrees that the factory rejects, the split-prefill rule, and the
  special token ids of the test tokenizer against `tokenizer_config.json`.
- `test_layers.py` (10 tests): the QKV row selection at TP 1, 2, 4, 8 and 16,
  the permuted RoPE against the interleaved RoPE of the reference (FP32 and
  BF16), the RoPE pass dims, and `linear_fp32_acc` (one rounding, FP32
  output, the kernel module).
- `test_reference.py` (3 tests): the reference against transformers'
  `GlmForCausalLM` in FP32, and its KV-cached decode against one call over
  the whole sequence in FP32 and BF16.
- `test_tiny_model.py` (8 tests): on a tiny random checkpoint in the
  published layout, the full `load_weights` path at TP 1, 2 and 4 against the
  checkpoint tensors; a 96-token prefill and 4 decode steps against the
  reference (FP32 and BF16, three-way) at TP 1, 2 and 4; and pad slots (-1)
  in a padded prefill and a padded decode batch, which must leave the logits
  and the KV cache of the live sequence unchanged.
- `test_vllm_engine.py` (1 test): the tiny checkpoint through vLLM's offline
  `LLM(...)` with the engine arguments of the integration test at TP 1, two
  prompts in one batch, 8 greedy tokens, against the reference (three-way).

`test_config.py` reads `config.json`, `tokenizer_config.json` and
`tokenizer.model` from `CHATGLM3_6B_CHECKPOINT_PATH`, or downloads those
three files at the pinned revision.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/chatglm/test/unit/ -v
```

Every contrib folder has a `test/integration/test_model.py`, so collect one
model folder per pytest invocation, or pass `--import-mode=importlib`.

### Optional: module tests

This folder has no module tests. The unit tests compare the layers and the
full model with the reference on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code and tests in this
folder on one `trn2.48xlarge`, at TP 8 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [zai-org/chatglm3-6b](https://huggingface.co/zai-org/chatglm3-6b)
at revision `e9e0406d062cdb887444fe5bd546833920abd4ac`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `CHATGLM3_6B_CHECKPOINT_PATH`. The server read the config and
the tokenizer of that revision through `--revision`, and the weights from the
default branch, which is at the same revision.

The integration test and the server ran with
`VLLM_NEURON_BACKEND=neuron_native` and `NEURON_LOGICAL_NC_CONFIG=1` in the
environment, and with `"logical_nc_config": 1`. Each worker logged
`Neuron HBM: 1.50 GiB used, 10.50 GiB free (trn2, LNC 1)`, and the KV cache
budget line gives 12.00 GiB of HBM per logical NeuronCore and 1.50 GiB of
model weights per rank. TP 8 uses 8 of the 128 logical NeuronCores of the
instance.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (no `VLLM_NEURON_BACKEND`, so the default `neuron_native` route), with `CHATGLM3_6B_CHECKPOINT_PATH` set | 36 passed, 0 failed, 0 skipped (320.81 s), of which `test_offline_llm_logits_match_reference` took 308.59 s |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, `max_num_batched_tokens` 2,048 (each prompt prefills in one step), 2 prompts of 8 and 13 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (104.187 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. Aggregate σ-ratio 0.9547 ≤ 1.0 and `agg_bc` PASS as well |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (156.876 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound. One argmax divergence (prompt 2, batch row 3, generated token 5) with a Neuron logit gap of 0.0000, within the 1-ULP bound. Aggregate σ-ratio 0.9212 ≤ 1.0 and `agg_bc` PASS as well |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/chatglm`, which adds the `chatglm_neuron.plugin:register` entry point to `vllm.general_plugins` | passed (3/3 prompts), with 3, 32 and 32 completion tokens. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,706-token prompt (a synthetic ledger of 49 trade records and a request for a report), `max_tokens` 256, `temperature` 0, `ignore_eos` | passed: 1,706 prompt tokens, under the 2,048-token step budget, so one prefill step; 256 completion tokens (1,962 of the 2,048 positions), `finish_reason` `length`, 2.9 s |

The prompt lengths count the two prefix tokens (`[gMASK]` and `sop`) that the
tokenizer adds. The integration test took 261.97 s for both cases, including
the CPU reference (computed once, in 19.10 s, then read from the cache) and
the engine start of each case, mostly graph compilation (57.173 s and
119.881 s). The server's graph compilation and warmup took 128.882 s.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`' The following is a summary of the ledger of trade records f'`. The
completion then restates records of the prompt one per line, starting at
record 1, with the day, the action, the quantity and the item as the prompt
gives them, but lists them all under one heading, `Depot in Quito` (the depot
of record 1), instead of grouping them by depot.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0094 at token 11 | 0.0094 at token 11 | 0.0118 at token 9 | 0.0128 at token 1 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0087 at token 4 | 0.0087 at token 4 | 0.0103 at token 0 | 0.0155 at token 0 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0087 at row 3, token 8 | 0.0101 at row 1, token 4 | 0.0135 at row 3, token 11 | 0.0154 at row 3, token 11 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0095 at row 0, token 3 | 0.0101 at row 0, token 10 | 0.0104 at row 3, token 15 | 0.0155 at row 0, token 0 | 0.0000 (one divergence, at row 3, token 5) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first), row = batch row. Every generated token of every prompt passed: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the four rows of a prompt do not give identical
logits: the per-row maxima of prompt 1 range from 0.0081 to 0.0087 for K5
and from 0.0123 to 0.0154 for All, and those of prompt 2 from 0.0083 to
0.0095 for K5, with All 0.0155 in every row. Before it compares, the
validator removes a constant shift from the logits; the largest shift was
0.028795 (prompt 1) and 0.028530 (prompt 2) in `[1-2048]`, and 0.037794 and
0.026059 in `[4-2048]`.

At generated token 5 of prompt 2 in batch row 3 of `[4-2048]`, the token that
Neuron picked greedily is not the argmax of the CPU BF16 reference. The
validator measures the gap between Neuron's logits for the two tokens: it is
0.0000, so the two tokens tie in Neuron's BF16 logits, and a gap of up to 1
BF16 ULP passes. The top-K errors at that token are K5 0.0040, K50 0.0040,
K1000 0.0080 and All 0.0099. The validator then continues along the FP32
reference tokens (teacher forcing), so tokens 6 to 15 of that row are scored
on the reference sequence as well. Rows 0 to 2 of `[4-2048]` and the
`[1-2048]` case have no divergence. The log prints the gap but not the two
token ids or their FP32 and CPU BF16 logits.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The other two criteria of `result.passed` hold as
well: the aggregate σ-ratio is 0.9547 (`[1-2048]`) and 0.9212 (`[4-2048]`),
at most 1.0, and `agg_bc` is PASS in both cases (the lowest cross-prompt
Bhattacharyya coefficient in the log is 0.9968, at generated token 15, and
0.9954, at generated token 7, against the threshold of 0.99). The test
asserts only `result.passed`; the per-prompt FP32 checks `pp_max_linf_1.5x`
and `pp_max_l2_1.5x`, which the log prints for information, are 2/2 in both
cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0106 | 0.0101 | 0.95x | 0.0169 | 0.0180 | 1.07x |
| `[1-2048]` | 2/2 | 0.0107 | 0.0105 | 0.98x | 0.0178 | 0.0161 | 0.90x |
| `[4-2048]` | 1/2 | 0.0106 | 0.0107 | 1.01x | 0.0169 | 0.0153 | 0.91x |
| `[4-2048]` | 2/2 | 0.0107 | 0.0105 | 0.98x | 0.0178 | 0.0155 | 0.87x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.07x.

Token by token, the largest L-inf ratio is 1.35x and the largest L2 ratio is
1.20x, both at prompt 2, token 2 of `[1-2048]`; in row 0 of `[4-2048]` they
are 1.28x (prompt 1, token 4) and 1.07x (prompt 2, token 8). The per-token
checks `pp_tok_linf_1.5x` and `pp_tok_l2_1.5x` are 2/2 in both cases. The
cross-prompt check `agg_linf_1.2x` is FAIL in both cases: the larger Neuron
L-inf of the two prompts is at least 1.2 × the larger CPU BF16 L-inf at
generated tokens 7, 12 and 13 of `[1-2048]` (up to 1.25x) and at token 4 of
`[4-2048]` (1.27x). `result.passed` does not use these checks, and the test
does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.'` (the whole output, 3 tokens) |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 1:\n        return n\n    else:\n        return fi'` |

The third output continues with the recursive call and is cut off by the
32-token limit. The request with all three prompts at `max_tokens` 16
returned `' Paris.'`, `' 6, 7, 8, 9, 10,'` and
`'\n    if n <= 1:\n        return n\n    else:'`.

### Exceptions

Not tested or not supported:

- TP sizes other than 8 on Neuron (TP 1, 2 and 4 run only in the CPU unit
  tests, on a tiny random checkpoint), LNC 2, Trn3, and vLLM Neuron versions
  other than 0.32.0.1.3.0.
- Logit accuracy beyond the first 16 generated tokens of the two short
  prompts (sequences of at most 29 tokens), and batch sizes other than 1 and
  4 in the logit test. The 1,706-token prompt ran only in the long-prompt
  smoke, whose 256-token completion is not checked against a reference.
- Model lengths other than 2,048. `config.json` allows 8,192 positions, but
  no Neuron run goes past 1,962 positions.
- Checkpoints other than `zai-org/chatglm3-6b`.
- Quantized checkpoints and the FP8 KV cache (not implemented).
- Prefix caching, chunked and segmented prefill (the segmented-attention path
  is in `src/model.py`, not tested).
- LoRA, pipeline parallelism, speculative decoding (the rejection-sampler
  branch is not exercised), asynchronous scheduling and non-greedy sampling.
- The chat template and chat requests (`/v1/chat/completions`).
- The offline `LLM(...)` example and the `curl` request under Usage were not
  run as written. The integration test builds `LLM(...)` with the same
  parallelism, length, prefill and LNC arguments, but from a local snapshot
  of the pinned revision, with `skip_tokenizer_init=True` in place of
  `trust_remote_code=True`, its own registration, the logit arguments
  (`max_logprobs=-1`, `logprobs_mode="raw_logits"`) and `max_num_seqs` equal
  to the batch size. The serve smoke sent the three prompts above with
  `temperature` 0.
- Dataset evaluations and performance figures: none are stated.
