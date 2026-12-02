# InternVL3 (text decoder, InternVL3-1B-hf)

This folder serves the text path of InternVL3 with vLLM on AWS Trainium
through the `vllm-neuron` plugin: the text decoder and the `lm_head` of
`OpenGVLab/InternVL3-1B-hf`, in BF16. The decoder is a dense Qwen2 decoder
with 24 layers, hidden size 896, GQA attention (14 Q heads, 2 KV heads,
head_dim 64) with a bias on Q, K and V, a SiLU gated MLP of size 4864, RMSNorm,
1D RoPE (theta 1e6) and a separate `lm_head` over 151,674 ids. The InternViT
vision tower and the multimodal projector are not implemented: the model
takes text in and gives text out. `src/README.md` describes the architecture
and the kernel paths.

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

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `InternVLForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM maps `InternVLForConditionalGeneration` to its own class (its Intern-S1
model in `vllm/model_executor/models/interns1.py`, which takes image and video
input). This registration replaces that mapping while the package is
installed. The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal config for the model and
  serves the checkpoint as a text model. The weight loading reads the text
  decoder and the `lm_head` and skips the vision tower and the projector.
- The install registers `InternVLForConditionalGeneration` only.
  `InternVLChatModel`, the other InternVL architecture string in vLLM's model
  registry, keeps vLLM's class.

The configuration of the tests and of the commands below is tensor
parallelism 2 at LNC 1 on one `trn2.48xlarge`: 2 logical NeuronCores (2
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 14 Q heads and 2 KV heads give each rank 7 Q heads and 1 KV head; the
model adds one zero Q head on each rank (see `src/README.md`). In the
validation run, each worker logs 0.66 GiB of model weights (the BF16 text
decoder and `lm_head`, with the padding) in the 12 GiB of HBM of its rank. The
model length is 2048 tokens, and a prompt prefills in one step
(`--max-num-batched-tokens` equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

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

The model-specific arguments:

- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on
  (`kv_segment_size_buckets`), because a later chunk would not see the
  earlier ones. Segmented prefill is untested on a device.
- `--max-model-len` must be 32768 or less. The checkpoint sets a dynamic RoPE
  scaling with factor 2, so vLLM accepts lengths up to 65536, but the scaling
  changes the RoPE only above 32768 and this model implements unscaled RoPE.
  The factory rejects a longer model length. Lengths above 2048 are untested.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--no-enable-prefix-caching` and `--no-async-scheduling` keep the setup of
  the integration test.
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

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/OpenGVLab/InternVL3-1B-hf/tree/014c0583a0d4bedf29fbe2dbff4f865eb998e171>
  — the checkpoint that the tests use, at revision
  `014c0583a0d4bedf29fbe2dbff4f865eb998e171`, which the tests pin. The model
  card's metadata lists the license as `other` (`license_name: qwen`, with a
  link to the Qwen2.5 license), and its License section says that the project
  is released under the MIT License and that its Qwen2.5 component is licensed
  under the Qwen License. Read both before use.

Other InternVL checkpoints are untested. The config and the factory reject a
text model type other than `qwen2`, an activation other than SiLU, a sliding
window, a RoPE type other than `default` or `dynamic`, a checkpoint dtype
other than bfloat16, a model length above the unscaled RoPE range, a
quantization other than BF16, an `encoder_neuron_config`, a TP degree that
does not shard the heads, the intermediate size or the vocabulary, and a
chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `INTERNVL_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
at the pinned revision otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 2
and LNC 1 from a local snapshot of the pinned revision and validates its
logits against the HF reference (the `transformers`
`InternVLForConditionalGeneration` of the checkpoint, which runs its Qwen2
language model and `lm_head` on a text-only prompt), with two short prompts
and 16 generated tokens each at a 2048-token model length, batch 1 and batch
4. It asserts `result.passed` of `multi_prompt_logit_validation`. It needs 2
NeuronCores of one `trn2.48xlarge`. The test registers the architecture in its
own process and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or
`fork`:

```bash
VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/internvl/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()` that replaces vLLM's mapping of the architecture, and vLLM's
  view of the factory (a text generation model, not a pooling or multimodal
  model).
- `test_config.py`: the config of the pinned checkpoint from each config form
  (including the `transformers` `InternVLConfig` that the model runner
  passes), the hidden padding, the rejected configurations, the TP degrees,
  the prefill and model length checks, and the pinned revision in the tests
  and the READMEs.
- `test_weight_mapping.py`: the weight mapping against the tensor names and
  shapes of the pinned checkpoint, and the padded attention loaders at TP 1
  and TP 2 against an independent reference.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the text decoder
  geometry of InternVL3-1B on 2 CPU ranks (TP 2). It checks that the shards of
  the production `load_weights` put back together give the checkpoint, and
  that the logits match the HF reference (FP32 and BF16, three-way) for a
  padded prefill, a two-chunk segmented prefill and batch-2 decode steps.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/internvl/test/unit -v --timeout=1800
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 2 and LNC 1: the CPU unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 2 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [OpenGVLab/InternVL3-1B-hf](https://huggingface.co/OpenGVLab/InternVL3-1B-hf)
at revision `014c0583a0d4bedf29fbe2dbff4f865eb998e171`, the revision that the
tests pin. The integration test read a local snapshot of that revision
through `INTERNVL_CHECKPOINT_DIR`. The server read the Hub id with
`--revision 014c0583a0d4bedf29fbe2dbff4f865eb998e171`; its weight loader reads
the Hub's default branch, which is at the same revision, so the server loaded
the same weights.

`neuron-ls` reports a logical NeuronCore config of 2 for the instance. The
integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1` in the
environment and `"logical_nc_config": 1` in `additional_config`. Every worker
logs `trn2, LNC 1`, 12.00 GiB of HBM per logical NeuronCore and 0.66 GiB of
model weights per rank. TP 2 uses 2 of the 128 logical NeuronCores of the
instance. vLLM logs a KV cache of 578,784 tokens. The integration test and the
server ran with `VLLM_NEURON_BACKEND=neuron_native` and the three timeouts
under Usage, and pytest with `--timeout=14400`. The first case computed the
HuggingFace references on the host CPU (7.96 s), and the second case read
them back from the golden cache.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance, default `neuron_native` backend | 31 passed, 0 failed, 0 skipped (23.62 s) |
| `test_model_accuracy[1-2048]` | TP 2, LNC 1, BF16, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (132.050 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. The aggregate σ-ratio is 0.8516, at most 1.0, so the σ-ratio rule passes the case as well; `agg_bc` FAIL. `pp_max_l2_1.5x` 2/2 and `pp_max_linf_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (242.324 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence in any row. The aggregate σ-ratio is 0.8516, at most 1.0, so the σ-ratio rule passes the case as well; `agg_bc` FAIL. `pp_max_l2_1.5x` 2/2 and `pp_max_linf_1.5x` 2/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, with `VLLM_NEURON_BACKEND=neuron_native` and `NEURON_LOGICAL_NC_CONFIG=1`, after `pip install --no-deps -e contrib/models/internvl` (the entry point `internvl_neuron.plugin:register` registers the model) | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,447-token prompt (a synthetic ledger of 46 trade records and a question), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens, `finish_reason` `length`, 3.5 s |

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The prompt and the
completion together hold 1,959 of the 2,048 tokens of the model length. The
first 60 characters of the completion are
`' The ledger of trade records from a network of depots provid'`. The parts of
the completion that the run log keeps (its first 400 and last 200 characters)
restate record 1 (day 126, Quito, 955 units of tea) and record 9 (day 330,
Perth, 439 units) as the prompt has them; the smoke does not check the
content.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0071 at token 4 | 0.0078 at token 11 | 0.0107 at token 12 | 0.0145 at token 12 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0130 at token 8 | 0.0170 at token 9 | 0.0170 at token 9 | 0.0194 at token 10 | none (max 0.0000) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0071 at token 4 | 0.0078 at token 11 | 0.0107 at token 12 | 0.0145 at token 12 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0130 at token 8 | 0.0170 at token 9 | 0.0170 at token 9 | 0.0194 at token 10 | none in any of the 4 rows (max 0.0000) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the per-row maxima are the same in all 4 rows, and
they equal the `[1-2048]` maxima. Before it compares, the validator removes a
constant shift from the logits; the largest shift was 0.029168 (prompt 1) and
0.046832 (prompt 2) in both cases. The FP32 reference continues the prompts
with `' always changing. The color of the sky is always changing. The color of the'`
and `' The printing press was invented in the 14th century by Johannes Gutenberg.'`.

No generated token of either prompt has an argmax divergence in either case:
the Neuron greedy token equals the CPU BF16 argmax at every token. The
validator follows the FP32 greedy sequence, and it prompts again only after
the first token where the Neuron greedy token differs from the FP32 token. For
prompt 1 the log shows one generate call in each case, so the Neuron greedy
tokens equal the FP32 greedy tokens at all 16 positions, in every batch row.
For prompt 2 the log shows two generate calls in each case. By its progress
line, the second call has 22 input tokens: the 11 prompt tokens and the first
11 FP32 tokens. So the Neuron greedy token first differs from the FP32 token
at token 10, where the FP32 reference continues `' 14'` with `'th'`. The Neuron
token there equals the CPU BF16 argmax, so the CPU BF16 reference also differs
from FP32 at that token; the log does not record the logits of the two
candidate tokens. Tokens 11 to 15 of prompt 2 come from the second call, which
continues along the FP32 sequence.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts) and on the σ-ratio rule: the aggregate σ-ratio, the
RMS of the Neuron error against FP32 over the RMS of the CPU BF16 error, is
0.8516 in both cases, at most 1.0. Either one passes a case. `agg_bc` is FAIL
in both: the cross-prompt Bhattacharyya coefficient is below 0.99 at 8 of the
16 generated tokens (tokens 0, 1, 2, 7, 8, 9, 11 and 13; lowest 0.9612, token
0). The test asserts only `result.passed`; the per-prompt FP32 checks
`pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which the log prints for information,
are 2/2 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are row
0; they equal the `[1-2048]` rows:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0143 (token 4) | 0.0148 (token 12) | 1.03x | 0.0191 (token 4) | 0.0175 (token 12) | 0.92x |
| `[1-2048]` | 2/2 | 0.0132 (token 13) | 0.0134 (token 10) | 1.02x | 0.0219 (token 8) | 0.0161 (token 8) | 0.74x |
| `[4-2048]` | 1/2 | 0.0143 (token 4) | 0.0148 (token 12) | 1.03x | 0.0191 (token 4) | 0.0175 (token 12) | 0.92x |
| `[4-2048]` | 2/2 | 0.0132 (token 13) | 0.0134 (token 10) | 1.02x | 0.0219 (token 8) | 0.0161 (token 8) | 0.74x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It
holds for both prompts, in L-inf (1.03x and 1.02x) and in L2 (0.92x and
0.74x).

Token by token, in both cases, the Neuron error is 1.5 × the CPU BF16 error or
more at one token only: token 12 of prompt 1 in L-inf (0.0148 against 0.0097,
1.53x). Its L2 ratio there, 1.29x (0.0175 against 0.0136), is the largest L2
ratio. The largest ratios of prompt 2 are 1.29x (L-inf) and 1.10x (L2), both
at token 10. The per-token checks that the log prints for information are
`pp_tok_linf_1.5x` 1/2, `pp_tok_l2_1.5x` 2/2, `pp_tok_linf_2.0x` 2/2 and
`pp_tok_l2_2.0x` 2/2; the static checks are `pp_static_0.03` 2/2 and
`pp_static_0.05` 2/2; and the cross-prompt checks are `agg_linf_1.2x` FAIL,
`agg_linf_1.5x` FAIL, `agg_l2_1.2x` FAIL and `agg_l2_1.5x` PASS. The test does
not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The smoke
checks that each request returns a non-empty output; it does not compare the
text with a reference. Each request returned 32 completion tokens.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. It is the largest city in France and the second larg'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 0: \n        return 0\n    elif n == 1: \n       '` |

One more request sent all 3 prompts at `max_tokens` 16. For each prompt it
returned a prefix of the output above.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `InternVLForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Qwen2 text decoder and `lm_head`, BF16, hidden size padded from 896 to 1024 |
| Parallelism | TP 2 at LNC 1 on one `trn2.48xlarge` (7 Q heads, padded to 8, and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the logit test uses two short prompts (6 and 11 tokens), and the long-prompt serve smoke one 1,447-token prompt |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/internvl` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 2 at LNC 1 on one `trn2.48xlarge` is the tested setup. TP 1, which
  the code accepts, runs only in the CPU unit tests of the loaders and the TP
  check. LNC 2 and more than one node are untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers only the two short prompts (6 and 11 tokens, each
  with 16 generated tokens). Accuracy on longer prompts is untested: the
  long-prompt serve smoke (one 1,447-token prompt, 512 generated tokens)
  checks only the token counts and the finish reason, not the logits or the
  text. Model lengths above 2048 tokens are untested. The checkpoint's
  `max_position_embeddings` is 32768.
- Batch sizes other than 1 and 4 in the logit test, and batches that hold
  different prompts: the logit test puts the same prompt in every batch row,
  and the 3-prompt serve request is not compared with a reference.
- Image and video input are not implemented. vLLM Neuron 0.32.0.1.3.0 reads
  the vision merge factor, the encoder budget and the encoder cache layout of
  a model from the models in its own model list
  (`vllm_neuron/model/registry.py`, read in `vllm_neuron/utils/mm_utils.py`),
  which a contrib folder does not change, so this folder serves the text path
  only.
- Only `/v1/completions` is exercised. The chat template of the checkpoint and
  `/v1/chat/completions` are untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, LoRA, speculative decoding, non-greedy
  on-device sampling, asynchronous scheduling, and a dataset accuracy
  evaluation. Latency and throughput were not measured.
- The offline `LLM(...)` example in Usage was not run as written. The
  `[4-2048]` case of the integration test builds `LLM(...)` with the same TP,
  LNC, lengths and buckets, but from a local snapshot of the pinned revision,
  with its own registration and the logit-validation arguments
  (`max_logprobs=-1`, `logprobs_mode="raw_logits"` and on-device greedy
  sampling).
- Other InternVL checkpoints are untested.
