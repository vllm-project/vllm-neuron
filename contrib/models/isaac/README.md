# Isaac (text decoder, Isaac-0.2-2B-Preview)

This folder serves the text path of Isaac with vLLM on AWS Trainium through
the `vllm-neuron` plugin: the text decoder and the `lm_head` of
`PerceptronAI/Isaac-0.2-2B-Preview`, in BF16. The decoder is a dense Qwen3
decoder with 28 layers, GQA attention (16 Q heads, 8 KV heads, head_dim 128)
with a per-head RMSNorm on Q and K before RoPE, no bias, a SiLU gated MLP, an
untied `lm_head` and M-RoPE (theta 1e6), which is equal to 1D RoPE for text
input. The checkpoint stores FP32 weights; the model loads them in BF16. The
SigLIP2 vision tower and the pixel-shuffle projector are not implemented: the
model takes text in and gives text out. `src/README.md` describes the
architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/isaac
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `IsaacForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `IsaacForConditionalGeneration` (its Isaac model,
which takes image input). This registration replaces it while the package is
installed. The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal config for the model and
  serves the checkpoint as a text model. The weight loading reads the text
  decoder and the `lm_head` and skips the vision tower and the projector.
- vLLM's class adds an M-RoPE section to the config when it builds the
  model, to place the image tokens. This model has no image tokens and
  computes the RoPE angles from the sequence positions, which for text gives
  the same angles.

vLLM loads the checkpoint config with its own `IsaacConfig`, and the
tokenizer is a `Qwen2Tokenizer`, so the commands below need no
`--trust-remote-code`. The modeling code of the checkpoint is not used.

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 1 on one `trn2.48xlarge`: 8 logical NeuronCores (8
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 16 Q heads and 8 KV heads give each rank 2 Q heads and 1 KV head, and
the BF16 text decoder and `lm_head` weights take about 0.5 GB of the 12 GiB of
HBM of each rank. The model length is 2048 tokens, and a prompt prefills in
one step (`--max-num-batched-tokens` equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve PerceptronAI/Isaac-0.2-2B-Preview \
    --host 127.0.0.1 --port 8000 \
    --revision 938e8b6db01f37fe4c13ff240e14151085923ca0 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--dtype bfloat16` is the dtype that the model computes in. `auto` resolves
  to the same dtype for the FP32 checkpoint; the factory rejects any other.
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
        "model": "PerceptronAI/Isaac-0.2-2B-Preview",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="PerceptronAI/Isaac-0.2-2B-Preview",
    revision="938e8b6db01f37fe4c13ff240e14151085923ca0",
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 8, LNC 1)           | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/PerceptronAI/Isaac-0.2-2B-Preview/tree/938e8b6db01f37fe4c13ff240e14151085923ca0>
  — the checkpoint that the tests use, at revision
  `938e8b6db01f37fe4c13ff240e14151085923ca0`, which the tests pin. The model
  card's license is CC BY-NC 4.0 (non-commercial use).

Other Isaac checkpoints are untested. The config and the factory reject a
text model type other than `qwen3`, tied embeddings (the model loads the
separate `lm_head.weight`), a sliding window, an attention bias, an activation
other than SiLU, a RoPE type other than `default` or RoPE scaling, a
quantization other than BF16, an engine dtype other than BF16, a TP degree
that does not divide the heads, the intermediate size or the vocabulary, and a
chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `ISAAC_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and download the files of the
pinned revision from the HuggingFace Hub otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 1 on a local snapshot of the pinned revision and validates its logits
against the HF reference of the text decoder (the HF `Qwen3ForCausalLM` with
the checkpoint's text decoder and `lm_head` tensors), with two short prompts
and 16 generated tokens each at a 2048-token model length, batch 1 and batch
4. It asserts `result.passed` of `multi_prompt_logit_validation`. It needs 8
NeuronCores of one `trn2.48xlarge`. The test registers the architecture in its
own process and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or
`fork`:

```bash
pytest contrib/models/isaac/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not a
  pooling or multimodal model).
- `test_config.py`: the config of the pinned checkpoint from each config form
  (including the top-level config that vLLM loads), the tokenizer, the
  rejected configurations, the TP head layout, and the pinned revision in the
  tests and this README.
- `test_weight_mapping.py`: the weight mappings against the checkpoint index
  of the pinned revision.
- `test_tiny_model_cpu.py`: a tiny random FP32 checkpoint with the head
  geometry of Isaac-0.2-2B-Preview on 8 CPU ranks (TP 8). It checks that the
  shards of the production `load_weights` put back together give the
  checkpoint in BF16, and that the logits match the HF reference (FP32 and
  BF16, three-way) for a padded prefill, a two-chunk segmented prefill and
  batch-2 decode steps.
- `test_tiny_engine_cpu.py`: the same tiny checkpoint, with the tokenizer
  files of the pinned checkpoint, served by the vLLM engine (`LLM(...)`, TP 2,
  CPU mode): vLLM's `IsaacConfig`, the tokenizer without remote code, the
  registry replacement, the model build through the Neuron model runner,
  prefill, decode and greedy sampling, with the raw logits compared with the
  HF reference three-way.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/isaac/test/unit -v
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-03)

Every result in this section comes from one run of the code and tests in
this folder on one `trn2.48xlarge`: the CPU unit tests, the integration test
at TP 8 and LNC 1, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1` and `NEURON_LOGICAL_NC_CONFIG=1`) | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [PerceptronAI/Isaac-0.2-2B-Preview](https://huggingface.co/PerceptronAI/Isaac-0.2-2B-Preview)
at revision `938e8b6db01f37fe4c13ff240e14151085923ca0`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `ISAAC_CHECKPOINT_DIR`. The server read the Hub id with
`--revision 938e8b6db01f37fe4c13ff240e14151085923ca0`; its weight loader read
the safetensors files of the Hub's default branch, which is at the same
revision.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance. The
integration test and the server set LNC 1, and every worker logs `trn2, LNC 1`,
12.00 GiB of HBM per logical NeuronCore and 0.47 GiB of model weights. TP 8
uses 8 of the 128 logical NeuronCores of the instance. vLLM logs a KV cache of
248,032 tokens. The integration test and the server ran with
`VLLM_NEURON_BACKEND=neuron_native NEURON_LOGICAL_NC_CONFIG=1 VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600`,
and pytest with `--timeout=7200`. The `[1-2048]` case computed the
HuggingFace references of the two prompts (FP32 and CPU BF16) on the host
CPU, and the `[4-2048]` case read them from the plugin's golden cache (the log
shows `[GoldenCache] Disk hit` with the same cache key).

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, default `neuron_native` backend | 23 passed, 0 failed, 0 skipped (74.59 s) |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, BF16, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (132.626 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. The aggregate σ-ratio 0.9924 ≤ 1.0 also passes; `agg_bc` FAIL. `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (189.777 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound in all 4 rows (64 of 64 tokens per prompt), no argmax divergence. The aggregate σ-ratio 0.9924 ≤ 1.0 also passes; `agg_bc` FAIL. `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, with the environment variables above, after `pip install --no-deps -e contrib/models/isaac` (the entry point `isaac_neuron.plugin:register` registers the model) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,447-token prompt (a synthetic ledger of 46 trade records and a question), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens, `finish_reason` `length`, 2.1 s |

The long-prompt smoke checks the token counts only: at least 1,280 prompt
tokens and all 512 completion tokens. It records the finish reason but does
not check it, and the logit test is the accuracy check. The completion is the
two characters `el` repeated: its first 400 and last 200 characters, which
the run records, hold nothing else. Its first 60 characters are
`'elelelelelelelelelelelelelelelelelelelelelelelelelelelelelel'`.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0184 at token 12 | 0.0191 at token 12 | 0.0284 at token 0 | 0.0250 at token 5 | 0.0000, none |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0118 at token 3 | 0.0133 at token 15 | 0.0197 at token 5 | 0.0208 at token 14 | 0.0000, none |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0184 at token 12 | 0.0191 at token 12 | 0.0284 at token 0 | 0.0250 at token 5 | 0.0000, none |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0118 at token 3 | 0.0133 at token 15 | 0.0197 at token 5 | 0.0208 at token 14 | 0.0000, none |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the per-row maxima are the same in all 4 rows and
equal to the `[1-2048]` values. Before it compares, the validator removes a
constant shift from the logits; the largest shift was 0.009892 (prompt 1) and
0.011801 (prompt 2) in both cases.

The validator follows the FP32 greedy sequence and prompts again after the
first token where the Neuron greedy token differs from it. The log shows one
generate call per prompt in both cases, so the Neuron greedy tokens equal the
FP32 greedy tokens at all 16 positions of both prompts, in every batch row.
For these two plain-text prompts the FP32 greedy sequence of the HuggingFace
reference is one token repeated 16 times: token 48735 (`' shoppers'`) for
prompt 1 and token 24660 (`' polar'`) for prompt 2.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio is 0.9924 in both cases, also
≤ 1.0. `agg_bc` is FAIL in both: the cross-prompt Bhattacharyya coefficient
is below 0.99 at 11 of the 16 generated tokens (lowest 0.9297, token 7). The
test asserts `result.passed` only; it does not assert the per-prompt FP32
checks below, which the log prints for information.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The `[4-2048]` log prints one table
per prompt, with the same L-inf and L2 values as `[1-2048]`:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0225 | 0.0286 | 1.27x | 0.0290 | 0.0296 | 1.02x |
| `[1-2048]` | 2/2 | 0.0217 | 0.0222 | 1.02x | 0.0208 | 0.0187 | 0.90x |
| `[4-2048]` | 1/2 | 0.0225 | 0.0286 | 1.27x | 0.0290 | 0.0296 | 1.02x |
| `[4-2048]` | 2/2 | 0.0217 | 0.0222 | 1.02x | 0.0208 | 0.0187 | 0.90x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum. It is 2/2 for L-inf and for L2 in both cases; the largest
ratio above is 1.27x (prompt 1, L-inf: the Neuron maximum is at generated
token 13 and the CPU BF16 maximum at token 5). Token by token, the largest
printed ratio is 1.30x (L-inf, prompt 1, token 13). The per-token checks
`pp_tok_linf_1.5x` and `pp_tok_l2_1.5x` are 2/2 in both cases. Of the
cross-prompt checks, `agg_linf_1.2x` is FAIL and `agg_linf_1.5x`,
`agg_l2_1.2x` and `agg_l2_1.5x` pass.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The smoke
checks that each output is not empty (each request returned 32 completion
tokens); it does not compare the text with a reference. The outputs repeat
one or two tokens, as the HuggingFace reference does for the plain-text
prompts of the logit test (see Logit validation).

| Prompt | Output |
|---|---|
| `The capital of France is` | `'awayawayawayawayawayawayawayawayawayawayawayawayawayawayaway'` |
| `1, 2, 3, 4, 5,` | `'atsatsatsatsatsatsatsatsatsatsatsatsatsatsatsatsatsatsatsats'` |
| `def fibonacci(n):` | `' shoppers sou sou sou sou sou sou sou sou sou sou sou sou so'` |

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `IsaacForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Text decoder and `lm_head`, BF16 (from the FP32 checkpoint) |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test uses two short prompts |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/isaac` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--dtype bfloat16`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 8 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees and LNC 2 are untested on a device.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers prompts of 6 and 11 tokens plus 16 generated tokens
  at a 2,048-token model length. The `vllm serve` long-prompt smoke (a
  1,447-token prompt and 512 completion tokens) checks the token counts, not
  the logits or the text. Accuracy at positions past the logit-test prompts
  is untested, and model lengths above 2,048 tokens (up to
  `max_position_embeddings` 40,960) are untested.
- Image input is not implemented. vLLM Neuron 0.32.0.1.3.0 sizes the
  on-device encoder cache and the encoder budget from the models in its own
  model list (`vllm_neuron/model/registry.py`), which a contrib folder does
  not change, and its V1 model runner reads the M-RoPE switch from the
  checkpoint config when it starts, before the model is built. So this folder
  serves the text path only.
- Only `/v1/completions` with plain-text prompts is exercised. The chat
  template of the checkpoint and `/v1/chat/completions` are untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, decode context-length buckets, LoRA,
  speculative decoding, non-greedy on-device sampling, data parallelism,
  multi-node serving, a dataset accuracy evaluation, latency and
  throughput.
- The offline `LLM(...)` example in Usage was not run as written. The
  `[4-2048]` case of the integration test builds its engine with the same
  TP, LNC, lengths and buckets, on a local snapshot of the pinned revision,
  plus the logit-validation arguments and its own registration.
- Other Isaac checkpoints are untested.
