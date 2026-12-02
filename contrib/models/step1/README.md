# Contrib Model: Step1 (Step-Audio-EditX LLM, Text)

[stepfun-ai/Step-Audio-EditX](https://huggingface.co/stepfun-ai/Step-Audio-EditX)
is an audio editing and text-to-speech model built around a 3B-parameter
language model, `Step1ForCausalLM` (`model_type: step1`): 32 layers, hidden
size 3072, grouped-query attention with 48 Q heads and 4 KV heads, a
square-root ALiBi position bias instead of RoPE, RMSNorm, a SwiGLU MLP of size
8192 and an untied LM head over a 74,752-id vocabulary of text and audio
tokens.

This folder serves that language model with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, in BF16. It takes token IDs (text, or the audio token
IDs of the Step-Audio-EditX tokenizer) and generates token IDs. The audio
tokenizer and the audio decoder of Step-Audio-EditX are not part of this
folder, and the tests use text prompts only. The plugin's attention kernels
pass no bias, so the folder adds the bias path of the NKI `attention_cte`
kernel (`src/attention_bias_kernel.py`). See [src/README.md](src/README.md)
for the architecture, the attention path and the feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

The model card states that the code of the Step-Audio-EditX repository is
licensed under Apache 2.0. The code in this folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/step1
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Step1ForCausalLM` in every vLLM process (the front end, the engine
core and each Neuron worker), so `vllm serve` and `LLM(...)` find it with no
other setup. vLLM ships its own `Step1ForCausalLM`; while this folder is
installed, the registration replaces vLLM's class with this implementation.
`pip uninstall vllm-neuron-contrib-step1` removes the registration.

Differences from vLLM's `Step1ForCausalLM` (both use the same square-root
ALiBi slopes): this implementation runs tensor parallelism only (vLLM's class
also supports pipeline parallelism and EAGLE drafts), takes `input_ids` only
(no `inputs_embeds`), and rejects quantized checkpoints, projection biases
(`attention_bias`, `mlp_bias`), tied embeddings, non-BF16 checkpoints,
prefix caching and any prefill that spans more than one step.

### Serve with the OpenAI-compatible server

This is the serve command that the serve smoke of the validation report runs:

```bash
vllm serve stepfun-ai/Step-Audio-EditX \
    --revision 5fe2f8a05c2353301ad47d3c1747b262115da138 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1}'
```

- `--trust-remote-code`: the Step1 config class is remote code of the
  checkpoint (`configuration_step1.py`); transformers has no `step1` model
  type.
- `--tensor-parallel-size 8` with `"logical_nc_config": 1`: 8 logical
  NeuronCores at LNC 1, of the 128 logical NeuronCores that a
  `trn2.48xlarge` has at LNC 1. Each rank holds 6 Q heads and 1 KV head (each
  KV head is on 2 ranks). LNC 1 is the default of vLLM Neuron 0.32.0.1.3.0;
  the explicit value keeps it when the environment presets
  `NEURON_LOGICAL_NC_CONFIG` to another degree. The model has about 7.1 GB of
  BF16 weights. In the validation run, each rank logged 0.83 GiB of model
  weights in the 12.00 GiB of HBM of its logical NeuronCore.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`: every prompt
  prefills in one step. Step1 has no segmented prefill (the plugin's
  segmented attention kernel has no bias input), so `src/factory.py` rejects
  a smaller value.
- `--no-enable-prefix-caching`: prefix caching needs segmented prefill, and
  the plugin refuses to start with prefix caching on when segmented prefill
  is off.
- `--no-async-scheduling`: the integration test runs with synchronous
  scheduling (logit validation needs it), and the serve smoke runs the same
  way. Asynchronous scheduling is not tested.

The plugin's weight loader reads the `.safetensors` files of a Hub id from
the default branch; `--revision` pins the config, the remote code and the
tokenizer. The pinned revision was the head of the default branch when this
README was written. To pin the weights as well, download the revision and
serve the local directory:

```bash
hf download stepfun-ai/Step-Audio-EditX \
    --revision 5fe2f8a05c2353301ad47d3c1747b262115da138 \
    --include "*.json" "*.py" "*.safetensors" "tokenizer.model" \
    --local-dir /data/step-audio-editx
```

The repository also holds the audio decoder (`CosyVoice-300M-25Hz/`), which
this folder does not use.

`config.json` sets `max_seq_len` to 32,768, so vLLM accepts a
`--max-model-len` up to 32,768 without `VLLM_ALLOW_LONG_MAX_MODEL_LEN`. Only a
2,048-token model length was tested: longer lengths are untested. The prefill
bias is a dense `[heads, T, T]` tensor per rank, so its size grows with the
square of the prefill bucket.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "stepfun-ai/Step-Audio-EditX",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With `pip install -e contrib/models/step1`, the entry point registers the
# architecture in this process and in the engine and worker processes.
llm = LLM(
    model="stepfun-ai/Step-Audio-EditX",
    revision="5fe2f8a05c2353301ad47d3c1747b262115da138",
    trust_remote_code=True,
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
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

# Your copy of contrib/models/step1/src/, under whatever name you gave it.
from your_package.factory import Step1ForCausalLM

ModelRegistry.register_model("Step1ForCausalLM", Step1ForCausalLM)
```

That registration reaches the engine-core and worker processes only because
they are `fork`ed from your process (the default). Because vLLM ships its own
`Step1ForCausalLM`, a process that misses it does not report an unknown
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
| BF16 compute (BF16 checkpoint) | The tested configuration |
| Tensor parallelism | TP 8 is the tested configuration. TP 1, 2 and 4 run in the CPU unit tests only (tiny model). TP 16 is accepted and not tested |
| Max model length | 2,048 tested. Longer lengths up to 32,768 are accepted and not tested |
| Batch size | 1 and 4 tested |
| Text prompts | Tested. Audio token prompts are accepted and not tested |
| Prefix caching, chunked and segmented prefill | Rejected: disable prefix caching and keep `--max-num-batched-tokens` at `--max-model-len` as above |
| Speculative decoding, quantized checkpoints, FP8 KV cache | Not supported or not tested |

## Example Checkpoints

- <https://huggingface.co/stepfun-ai/Step-Audio-EditX> at revision
  `5fe2f8a05c2353301ad47d3c1747b262115da138`, the checkpoint and revision
  that the tests pin.

Other checkpoints of the `step1` model type were not run. The factory rejects
configurations that the implementation does not handle: a
`quantization_config`, `attention_bias` or `mlp_bias` set to true,
`tie_word_embeddings` set to true, a checkpoint dtype other than BF16, a
hidden size that does not divide by the head count, and a head count that
does not divide by `num_attention_groups`. The model rejects a TP degree that
does not shard the heads, the KV heads, the MLP and the vocabulary (for
Step-Audio-EditX: 1, 2, 4, 8 and 16 are valid).

## Testing

The tests read the checkpoint from `STEP1_CHECKPOINT_PATH` (a local directory
of the pinned revision, see the download command above). Without it they
download the pinned revision from the Hugging Face Hub. The tests reach the
implementation through `test/_local_src.py`, which loads `src/` by file
location under the module name `contrib_step1_src`, so they need neither the
install nor the repository root on `sys.path`.

### Integration test

Serves the model through vLLM on Neuron at TP 8 and LNC 1 on one node (8
logical NeuronCores) with the offline `LLM(...)` API. It validates the raw
logits of 16 greedy tokens for each of three prompts against a Hugging Face
reference (an FP32 baseline, and a BF16 pass teacher-forced along the FP32
sequence) with `multi_prompt_logit_validation`, at batch 1 and batch 4 with a
2,048-token model length:

```bash
STEP1_CHECKPOINT_PATH=/data/step-audio-editx \
    pytest contrib/models/step1/test/integration/test_model.py \
    -v -s --timeout=10800
```

`--timeout` comes from the `pytest-timeout` plugin (`pip install
pytest-timeout`); drop it if the plugin is not installed.

- The prompts are two short prompts (`"The color of the sky is"` and
  `"A short summary of the history of the printing press:"`, 7 and 12
  tokens) and one long prompt of 2,002 tokens, built in the test from fixed
  word lists (the test asserts 1,952 to 2,016 tokens). Step1 has no RoPE: its
  position signal is the ALiBi bias of the query-key distance, which the
  short prompts reach only up to a distance of 26. With its 16 generated
  tokens (15 of them fed back in decode steps), the long prompt exercises
  every distance up to 2,016, in all 16 query tiles of the 2,048-token
  prefill bucket and in the decode steps.
- The test asserts `result.passed`, and that the result has one entry per
  prompt. `result.passed` is true when every prompt passes the two-way check
  against `TOL_MAP`, or when the aggregate sigma ratio is at most 1.0, or
  when the aggregate Bhattacharyya check passes. The test does not assert
  the per-prompt FP32 checks (`pp_max_linf_1.5x`, `pp_max_l2_1.5x`); the
  validation report gives their values.
- The tolerance map is the template's BF16 dense map: argmax divergence bound
  `1e-5`, top-K logit bounds 0.03 (K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09
  (all).
- The reference is the remote code of the checkpoint (`modeling_step1.py`)
  on the CPU, loaded with `trust_remote_code=True` and eager attention: the
  remote classes do not declare SDPA support, so transformers rejects
  `attn_implementation="sdpa"`. Their attention module computes the ALiBi
  bias and calls SDPA itself either way.
- The test decodes with `ignore_eos=True`, so every prompt gets all 16
  tokens, as the reference does. Otherwise vLLM would stop at `</s>` (id 2)
  or at `<|EOT|>` (id 3, the `eos_token_id` of `config.json`).

### Optional: unit tests

`test/unit/` runs in CPU mode, with no Neuron hardware:

- `test_config.py` (12 tests): the registration contract (the architecture of
  the pinned `config.json`, the exported factory, vLLM's text-generation
  model protocol, the entry point in `pyproject.toml` and `src/plugin.py`,
  and the replacement of vLLM's own class), the config parse of the pinned
  `config.json`, the configurations that the factory rejects (7 cases, plus
  segmented prefill), the split-prefill engine check, and the valid TP
  degrees.
- `test_alibi.py` (8 tests): the ALiBi slopes of 48, 12 and 8 heads against
  the formula of the checkpoint's `modeling_step1.py`, the prefill bias of
  one, two packed and one bucket-padded sequence, and the decode bias for
  the head split of TP 1, 8 and 16.
- `test_attention_bias_kernel.py` (20 tests): the PyTorch path of
  `flash_attention_with_bias` against SDPA in the prefill and decode layouts
  (FP32 and BF16), the unscaled bias against the plugin's causal
  `NF.flash_attention`, the kernel eligibility rules, and the query group
  packing and the LNC grid of the kernel path with a stand-in kernel.
- `test_tiny_model.py` (8 tests): on a tiny random checkpoint in the
  published layout (12 heads on 2 KV heads, 2 layers), the full
  `load_weights` path at TP 1, 2 and 4 against the checkpoint tensors and the
  KV cache spec; two prompts (300 and 200 tokens) prefilled one per step and
  4 batched decode steps against an independent transcription of the HF
  forward pass (FP32 and BF16, three-way, prefill and decode rows checked
  separately) at TP 1, 2 and 4; and pad slots (-1) in a padded prefill and a
  padded decode batch, which must leave the logits and the KV cache of the
  live sequences unchanged.

`test_config.py` reads `config.json` from `STEP1_CHECKPOINT_PATH`, or
downloads that one file at the pinned revision. The other unit tests need no
checkpoint and run no remote code.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/step1/test/unit/ -v
```

Every contrib folder has a `test/integration/test_model.py`, so collect one
model folder per pytest invocation, or pass `--import-mode=importlib`.

### Optional: module tests

This folder has no module tests. The unit tests compare the ALiBi bias, the
attention path and the full model with references on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code in this folder at
this revision on one `trn2.48xlarge`, at TP 8 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint: [stepfun-ai/Step-Audio-EditX](https://huggingface.co/stepfun-ai/Step-Audio-EditX)
at revision `5fe2f8a05c2353301ad47d3c1747b262115da138`, the revision that the
tests pin. The unit tests and the integration test read a local snapshot of
that revision through `STEP1_CHECKPOINT_PATH`; the server loaded the model by
its Hub id with `--revision` (see Usage for the weights).

The integration test ran with `--timeout=14400` in place of the 10800 of the
command under Testing. The integration test and the server ran with
`VLLM_NEURON_BACKEND=neuron_native` and `NEURON_LOGICAL_NC_CONFIG=1` in the
environment, in addition to `"logical_nc_config": 1`. Each of the 8 workers
of each integration case and of the server logged `Neuron HBM: 0.84 GiB used,
11.16 GiB free (trn2, LNC 1)`, with 0.83 GiB of model weights in the 12.00 GiB
of HBM of its logical core, and each engine logged a KV cache of 434,080
tokens. TP 8 uses 8 of the 128 logical NeuronCores of the instance. The logs
have no `[lnc1-fallback]` warning.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the same instance (`VLLM_NEURON_BACKEND` unset, so the default native route) | 48 passed, 0 failed, 0 skipped (29.23 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, single-step prefill (`max_num_batched_tokens` 2,048), 3 prompts (7, 12 and 2,002 tokens) × 16 greedy tokens, on-device greedy sampling | PASSED (338.105 s) on the per-prompt two-way check: 3/3 prompts within `TOL_MAP` at all 16 tokens, argmax divergence 0.0000. Aggregate σ-ratio 0.8361 (≤ 1.0), `agg_bc` FAIL, `pp_max_linf_1.5x` 3/3 and `pp_max_l2_1.5x` 3/3 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (227.841 s) on the per-prompt two-way check: 3/3 prompts within `TOL_MAP` at all 64 tokens (16 tokens × 4 rows), argmax divergence 0.0000. Aggregate σ-ratio 0.8359 (≤ 1.0), `agg_bc` FAIL, `pp_max_linf_1.5x` 3/3 and `pp_max_l2_1.5x` 3/3 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/step1` (the plugin entry point registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,855-token prompt (a synthetic ledger of 45 trade records and a request for a report), `max_tokens` 128, `temperature` 0, `ignore_eos` | passed: 1,855 prompt tokens, 128 completion tokens (1,983 of the 2,048 positions), `finish_reason` `length`, 1.3 s |

The integration test took 566.85 s for both cases. `[1-2048]` includes the
Hugging Face reference, computed once on the CPU in 196.99 s and read from the
cache in `[4-2048]`. Engine start-up took 74.38 s in `[1-2048]` and 83.93 s in
`[4-2048]` (graph compilation 73.10 s and 82.64 s), and 125.12 s for the
server (compilation 123.27 s).

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. Its first 60
characters are `'\nRecord 1: On day 126, the depot in Quito weighed 955 units '`:
the 305-character greedy completion repeats records 1 to 3 of the prompt word
for word, then the start of record 4.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` (7 tokens) | PASSED | 0.0105 at token 6 | 0.0105 at token 6 | 0.0124 at token 14 | 0.0107 at token 15 | 0.0000 |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` (12 tokens) | PASSED | 0.0111 at token 0 | 0.0132 at token 7 | 0.0132 at token 7 | 0.0140 at token 3 | 0.0000 |
| `[1-2048]` | 3/3, 2,002-token ledger | PASSED | 0.0098 at token 0 | 0.0126 at token 13 | 0.0135 at token 1 | 0.0134 at token 1 | 0.0000 |
| `[4-2048]` | 1/3 | PASSED | 0.0091 at token 12 | 0.0098 at token 0 | 0.0098 at token 0 | 0.0103 at token 15 | 0.0000 |
| `[4-2048]` | 2/3 | PASSED | 0.0111 at token 0 | 0.0111 at token 0 | 0.0111 at token 0 | 0.0137 at token 0 | 0.0000 |
| `[4-2048]` | 3/3 | PASSED | 0.0134 at token 13 | 0.0160 at token 13 | 0.0160 at token 13 | 0.0160 at token 13 | 0.0000 |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). In `[4-2048]` the validator reports the same maxima for each of the 4
batch rows. The argmax divergence is 0.0000 for every prompt: at every
generated token of every batch row, the token that Neuron sampled is the
argmax of the CPU BF16 reference. Before it compares, the validator removes a
constant shift from the logits; the largest shift was 0.053229, 0.036374 and
0.138527 (prompts 1 to 3) in `[1-2048]`, and 0.061578, 0.026607 and 0.164144
in `[4-2048]`.

Both cases passed `result.passed` on the per-prompt two-way check: every
prompt is within `TOL_MAP` at every generated token, with no argmax divergence
(3/3 prompts). The aggregate σ-ratio, 0.8361 in `[1-2048]` and 0.8359 in
`[4-2048]`, is also ≤ 1.0, and `agg_bc` is FAIL in both cases. Besides
`result.passed`, the test asserts only that there is one result per prompt;
it does not assert the per-prompt FP32 checks. For information,
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 3/3 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.0127 | 0.0100 | 0.79x | 0.0234 | 0.0203 | 0.87x |
| `[1-2048]` | 2/3 | 0.0117 | 0.0089 | 0.76x | 0.0116 | 0.0094 | 0.81x |
| `[1-2048]` | 3/3 | 0.0235 | 0.0168 | 0.71x | 0.0234 | 0.0166 | 0.71x |
| `[4-2048]` | 1/3 | 0.0127 | 0.0129 | 1.02x | 0.0234 | 0.0196 | 0.84x |
| `[4-2048]` | 2/3 | 0.0117 | 0.0092 | 0.79x | 0.0116 | 0.0091 | 0.78x |
| `[4-2048]` | 3/3 | 0.0235 | 0.0173 | 0.74x | 0.0234 | 0.0145 | 0.62x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
3/3 for L-inf and for L2 in both cases. The largest ratio above is 1.02x.

Token by token, the largest Neuron / CPU BF16 ratio is 1.45x for L-inf
(`[4-2048]`, prompt 1, token 8) and 1.58x for L2 (`[1-2048]`, prompt 2, token
8). The other checks that the log prints for information, and that the test
does not assert, are: in `[1-2048]`, `pp_tok_linf_1.5x` 3/3, `pp_tok_l2_1.5x`
2/3 (prompt 2, token 8), `pp_static_0.03` and `pp_static_0.05` 3/3, and
`agg_linf_1.2x`, `agg_linf_1.5x`, `agg_l2_1.2x` and `agg_l2_1.5x` PASS; in
`[4-2048]`, `pp_tok_linf_1.5x`, `pp_tok_l2_1.5x`, `pp_static_0.03` and
`pp_static_0.05` 3/3, `agg_linf_1.2x` FAIL (token 8), and `agg_linf_1.5x`,
`agg_l2_1.2x` and `agg_l2_1.5x` PASS.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris.\n\nThe capital of France is Paris.\n\nThe capital of Fra'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 1:\n        return n\n    else:\n        return fi'` |

### Exceptions

Not tested or not supported:

- Tensor parallel degrees other than 8 on Neuron (TP 1, 2 and 4 run only in
  the CPU unit tests, on a tiny model), LNC 2, Trn3, and vLLM Neuron versions
  other than 0.32.0.1.3.0.
- Model lengths above 2,048 (the longest sequence is the 2,002 + 16 tokens of
  the integration test), and batch sizes other than 1 and 4 in the logit
  test.
- The case of an environment that presets `NEURON_LOGICAL_NC_CONFIG` to 2:
  the run set it to 1 as well as `"logical_nc_config": 1`.
- Checkpoints other than `stepfun-ai/Step-Audio-EditX`.
- Audio token prompts, and the audio tokenizer and audio decoder of
  Step-Audio-EditX (not in this folder).
- Quantized checkpoints and the FP8 KV cache (not implemented).
- Prefix caching, chunked and segmented prefill (rejected).
- Asynchronous scheduling.
- LoRA, pipeline parallelism, speculative decoding (the rejection-sampler
  branch is not exercised), and non-greedy on-device sampling.
- The serve outputs and the 128-token completion of the long-prompt smoke are
  not checked against a reference.
- The offline `LLM(...)` example under Usage was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, but from a local copy of the pinned revision,
  with its own registration, the logit arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`), on-device greedy sampling and one compile
  bucket per case.
- Dataset evaluations and performance figures: none are stated.
