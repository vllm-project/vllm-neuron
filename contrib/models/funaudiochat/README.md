# Fun-Audio-Chat (text decoder, Fun-Audio-Chat-8B)

This folder serves the text path of Fun-Audio-Chat with vLLM on AWS Trainium
through the `vllm-neuron` plugin: the text decoder and the `lm_head` of
`FunAudioLLM/Fun-Audio-Chat-8B`, in BF16. The decoder is a dense Qwen3
decoder with the Qwen3-8B geometry: 36 layers, hidden size 4096, GQA
attention (32 Q heads, 8 KV heads, head_dim 128) with a per-head RMSNorm on Q
and K before RoPE, no bias, a SiLU gated MLP (intermediate size 12288), 1D
RoPE (theta 5e6) and a separate `lm_head`. The audio towers of the checkpoint
are not implemented: the model takes text in and gives text out.
`src/README.md` describes the architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/funaudiochat
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `FunAudioChatForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `FunAudioChatForConditionalGeneration`, a
multimodal model that takes audio and text input. This registration replaces
it while the package is installed. The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal config for the model
  and serves the checkpoint as a text model. Audio input is not accepted
  while the package is installed.
- The weight loading reads the `language_model.model.*` text decoder tensors
  and `language_model.lm_head.weight`, and skips the
  `continuous_audio_tower.*`, `audio_tower.*` and `audio_invert_tower.*`
  tensors.
- vLLM still reads the nested `config.json` (`model_type` `funaudiochat`)
  with its own `FunAudioChatConfig`; the model reads its `text_config`.

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 1 on one `trn2.48xlarge`: 8 logical NeuronCores (8
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 32 Q heads and 8 KV heads give each rank 4 Q heads and 1 KV head. The
BF16 text decoder, embedding and `lm_head` (about 16.4 GB in total) take
1.91 GiB of the 12 GiB of HBM of each rank: every worker of the validation
run logs 1.91 GiB of model weights. The model length is 2048 tokens, and a
prompt prefills in one step (`--max-num-batched-tokens` equals
`--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve FunAudioLLM/Fun-Audio-Chat-8B \
    --host 127.0.0.1 --port 8000 \
    --revision 7bf72dc7c705493f817178a0859efff91e9cf73c \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on
  (`kv_segment_size_buckets`), because a later chunk would not see the
  earlier ones. Segmented prefill is untested on a device.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the Hub's default
  branch (it downloads them without a revision). To serve the weights of the
  pinned revision, download that revision and pass its local directory as the
  model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "FunAudioLLM/Fun-Audio-Chat-8B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="FunAudioLLM/Fun-Audio-Chat-8B",
    revision="7bf72dc7c705493f817178a0859efff91e9cf73c",
    dtype="bfloat16",
    tensor_parallel_size=8,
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
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)                 | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/FunAudioLLM/Fun-Audio-Chat-8B/tree/7bf72dc7c705493f817178a0859efff91e9cf73c>
  — the checkpoint that the tests use, at revision
  `7bf72dc7c705493f817178a0859efff91e9cf73c`, which the tests pin. Its
  `config.json` nests the Qwen3 text decoder config under `text_config` and
  the audio tower config under `audio_config`, and its weights are four
  safetensors files with an index. The model card gives the Apache License
  2.0.

Other Fun-Audio-Chat checkpoints are untested. The config and the factory
reject a config without `text_config`, a text model type other than `qwen3`,
a sliding window, an attention bias, an activation other than SiLU, a RoPE
type other than `default`, a quantization other than BF16, an FP8 KV cache,
an `encoder_neuron_config`, a TP degree that does not divide the Q heads, the
intermediate size or the vocabulary (or that the KV heads and the TP degree
do not divide one into the other), and a chunked prefill without segmented
prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `FUNAUDIOCHAT_CHECKPOINT_PATH` (a
local snapshot of the pinned revision) when it is set, and from the
HuggingFace Hub otherwise. The unit tests read only the configs, the index
and the tokenizer of the checkpoint, not its weights.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 1 and validates its logits against the HF reference of the text
decoder (the HF `Qwen3ForCausalLM` built from the checkpoint's `text_config`,
with its `language_model.model.*` tensors and `language_model.lm_head.weight`),
with two short prompts (6 and 11 tokens) and 16 generated tokens each at a
2048-token model length, batch 1 and batch 4. The engine requests ignore the
end-of-sequence tokens, so it generates the 16 tokens of each prompt, as the
reference does. It asserts `result.passed` of
`multi_prompt_logit_validation`. It needs 8 NeuronCores of one
`trn2.48xlarge`. The test registers the architecture in its own process and
fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/funaudiochat/test/integration/test_model.py \
    -v -s --timeout=10800
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, vLLM's own (multimodal) class for
  the architecture, the lazy and repeatable `register()`, and vLLM's view of
  the factory (a text generation model, not a pooling or multimodal model).
- `test_config.py`: the text config of the pinned checkpoint from each config
  form (vLLM's `FunAudioChatConfig`, the `config.json` dict and the
  checkpoint path), the rejected configurations, the tied and untied head
  settings, the TP head layout, the pinned revision in the tests and this
  README, and the token counts of the integration test prompts.
- `test_weight_mapping.py`: the weight mappings against the tensor names of
  the pinned revision (the `lm_head` reads `language_model.lm_head.weight`,
  and the audio tower tensors stay unread).
- `test_prefill_attention.py`: the prefill attention of
  `src/prefill_attention.py` (the softmax scale given to the kernel) against
  a float64 reference, once through the kernel in the NKI simulator and once
  through the torch fallback.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the head layout of
  Fun-Audio-Chat-8B (32 Q heads, 8 KV heads) on 8 CPU ranks (TP 8). It
  checks that the shards of the production `load_weights` put back together
  give the checkpoint (and `language_model.lm_head.weight` for the
  `lm_head`), and that the logits match the HF reference (FP32 and BF16,
  three-way) for a padded prefill whose padding slots (-1) do not write the
  last KV block, a two-chunk segmented prefill and batch-2 decode steps.
- `test_tiny_e2e.py`: a tiny random checkpoint with the nested config and
  the two-file index layout of the checkpoint, served by vLLM on 2 CPU ranks
  (TP 2, 4 Q heads and 1 KV head per rank). It checks that vLLM reads the
  config, and that the vLLM logits of a 37-token prompt and 4 decode steps
  match the HF reference (FP32 and BF16, three-way), once through the NKI
  kernels in the simulator and once through the torch fallbacks.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/funaudiochat/test/unit -v --timeout=3600
```

Result on vLLM Neuron 0.32.0.1.3.0 (CPU mode): 26 passed, 0 failed, 0 skipped
(4 in `test_registration.py`, 13 in `test_config.py`, 2 in
`test_weight_mapping.py`, 2 in `test_prefill_attention.py`, 2 in
`test_tiny_model_cpu.py`, 3 in `test_tiny_e2e.py`), both on a host with no
Neuron device (the configs, the index and the tokenizer of the pinned
revision from the HuggingFace Hub) and on the host CPU of the
`trn2.48xlarge` of the [validation report](#validation-report) (a local
snapshot of the pinned revision through `FUNAUDIOCHAT_CHECKPOINT_PATH`).

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` and
`test/unit/test_tiny_e2e.py` check the assembled decoder on the CPU paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code and the tests in
this folder on one `trn2.48xlarge`, at TP 8 and LNC 1: the CPU unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1` and `NEURON_LOGICAL_NC_CONFIG=1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [FunAudioLLM/Fun-Audio-Chat-8B](https://huggingface.co/FunAudioLLM/Fun-Audio-Chat-8B)
at revision `7bf72dc7c705493f817178a0859efff91e9cf73c`, the revision that the
tests pin. The CPU unit tests and the integration test read a local snapshot
of that revision through `FUNAUDIOCHAT_CHECKPOINT_PATH`. The server read the
Hub id with `--revision 7bf72dc7c705493f817178a0859efff91e9cf73c`. At the
time of the run, the default branch of the Hub repository was at that
revision (its last change is from 2025-12-24), so the safetensors files that
the weight loader downloads without a revision were those of the pinned
revision.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance. The
integration test and the server set LNC 1, and every worker logs
`trn2, LNC 1`, 12.00 GiB of HBM per logical NeuronCore and 1.91 GiB of model
weights. TP 8 uses 8 of the 128 logical NeuronCores of the instance. vLLM
logs a KV cache of 192,928 tokens. The integration test and the server ran
with
`VLLM_NEURON_BACKEND=neuron_native NEURON_LOGICAL_NC_CONFIG=1 VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600`,
and pytest with `--timeout=14400`. The first case computed the HuggingFace
references of the two prompts (FP32 and CPU BF16) on the host CPU, and the
second case read them back from the plugin's golden cache: the log shows
`[GoldenCache] Disk hit` with the same cache key.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU of the instance, `FUNAUDIOCHAT_CHECKPOINT_PATH` set, pytest `--timeout=1800`; `NEURON_LOGICAL_NC_CONFIG` not set by the run | 26 passed, 0 failed, 0 skipped (59.624 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (159.698 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. The aggregate σ-ratio 0.8773 ≤ 1.0 also passes; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (printed, not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (201.887 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound in all 4 rows (64 of 64 tokens per prompt), no argmax divergence. The aggregate σ-ratio 0.8973 ≤ 1.0 also passes; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (printed, not asserted) |
| `vllm serve` smoke | The serve command under Usage, with the environment variables above, after `pip install --no-deps -e contrib/models/funaudiochat` (the entry point `funaudiochat_neuron.plugin:register` registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,447-token prompt (a synthetic ledger of 46 trade records and a question), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens, `finish_reason` `length`, 5.2 s |

The long-prompt smoke checks the token counts only: at least 1,280 prompt
tokens and all 512 completion tokens. It records the finish reason but does
not check it, and the logit test is the accuracy check. The prompt and the
completion together fill 1,959 of the 2,048 positions, and the prompt
prefills in one step. The question asks for a report of the ledger depot by
depot, and the completion is a list of dated entries under depot headings.
The run records its first 400 and last 200 characters. Of the five complete
entries in the first 400 characters, three match records of the prompt
(records 1, 13 and 2), one is record 17 with day 171 in place of day 32, and
one is record 12, a Tbilisi record, listed under Quito. The first 60 characters are
`' \n\n**Depot in Quito:**\n- **Day 126:** Weighed 955 units of t'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0056 at token 2 | 0.0103 at token 11 | 0.0103 at token 11 | 0.0103 at token 11 | 0.0000, none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0105 at token 5 | 0.0105 at token 5 | 0.0105 at token 5 | 0.0108 at token 7 | 0.0000, none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0063 at token 3 | 0.0087 at token 15 | 0.0087 at token 15 | 0.0087 at token 15 | 0.0000, none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0096 at token 2 | 0.0098 at token 3 | 0.0098 at token 3 | 0.0100 at token 7 | 0.0000, none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the per-row maxima are the same in all 4 rows. They
differ from the `[1-2048]` values: each case compiles its own graphs, with a
decode batch of 1 or 4. Before it compares, the validator removes a constant
shift from the logits; the largest shift was 0.023762 (prompt 1) and
0.028596 (prompt 2) in `[1-2048]`, and 0.021868 and 0.028728 in `[4-2048]`.

The validator follows the FP32 greedy sequence and prompts again after the
first token where the Neuron greedy token differs from it. The log shows one
generate call per prompt in both cases, so the Neuron greedy tokens equal the
FP32 greedy tokens at all 16 positions of both prompts, in every batch row.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio, 0.8773 in `[1-2048]` and
0.8973 in `[4-2048]`, is also ≤ 1.0. `agg_bc` is FAIL in both: the
cross-prompt Bhattacharyya coefficient is below 0.99 at 1 of the 16
generated tokens in `[1-2048]` (0.9633, token 7) and at 2 in `[4-2048]`
(0.9859 at token 6, 0.9838 at token 7). The test asserts only
`result.passed`; it does not assert the per-prompt FP32 checks, which the log
prints for information.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0092 | 0.0082 | 0.89x | 0.0165 | 0.0162 | 0.98x |
| `[1-2048]` | 2/2 | 0.0118 | 0.0131 | 1.11x | 0.0211 | 0.0161 | 0.76x |
| `[4-2048]` | 1/2 | 0.0092 | 0.0073 | 0.79x | 0.0165 | 0.0150 | 0.91x |
| `[4-2048]` | 2/2 | 0.0118 | 0.0131 | 1.11x | 0.0211 | 0.0179 | 0.85x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases; the largest ratio above is 1.11x
(prompt 2, where the Neuron L-inf maximum is at generated token 0 and the CPU
BF16 maximum at token 7). Token by token, the largest printed L-inf ratio is
1.68x in `[1-2048]` (prompt 1, token 11) and 1.49x in `[4-2048]` (prompt 2,
token 0), so the informational per-token check `pp_tok_linf_1.5x` is 1/2 in
`[1-2048]` and 2/2 in `[4-2048]`. `pp_tok_l2_1.5x` is 2/2 in both. The test
does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The smoke
checks that each output is not empty (each request returned 32 completion
tokens); it does not compare the text with a reference.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. What is the capital of Italy?\n\nThe capital of Italy '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return []\n    elif n == 1:\n        r'` |

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `FunAudioChatForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Text decoder and `lm_head`, BF16 |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (4 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test uses two short prompts (6 and 11 tokens), and the long-prompt serve smoke one prompt of 1,447 tokens (token counts only) |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/funaudiochat` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--dtype bfloat16`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 8 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees and LNC 2 are untested on a device.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers only the two short prompts (6 and 11 tokens, plus 16
  generated tokens each). The long-prompt serve smoke (a 1,447-token prompt
  and 512 completion tokens) checks the token counts, not the logits.
  Accuracy at positions past the short prompts is untested, and model lengths
  above 2048 tokens are untested. The checkpoint's `max_position_embeddings`
  is 262144.
- Audio input is not implemented. vLLM Neuron 0.32.0.1.3.0 reads the
  encoder budget and the encoder-cache layout of a multimodal model from its
  own model list (`get_max_encoder_embed_budget` and
  `get_encoder_cache_layout_model` in `vllm_neuron/utils/mm_utils.py` look the
  architecture up in `vllm_neuron.model.registry.get_models()`), which a
  contrib folder does not change, so this folder serves the text path only.
  The speech output path of the checkpoint (`audio_invert_tower`) is not
  implemented either.
- Only `/v1/completions` is exercised. The chat template of the checkpoint and
  `/v1/chat/completions` are untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, decode context-length buckets, LoRA,
  speculative decoding, non-greedy on-device sampling, and a dataset accuracy
  evaluation.
- The offline `LLM(...)` example in Usage was not run as written. The
  integration test builds `LLM(...)` with the same TP, LNC, model length and
  prefill bucket, but (in the validation run) from a local snapshot of the
  pinned revision, with one decode bucket per case (1 or 4), its own
  registration and the logit-validation arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`, `async_scheduling=False`).
- Other Fun-Audio-Chat checkpoints are untested.
