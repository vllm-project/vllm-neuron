# Qwen2-VL (text decoder, MinerU2.5-Pro-2605-1.2B)

This folder serves the text path of Qwen2-VL with vLLM on AWS Trainium
through the `vllm-neuron` plugin: the text decoder and the tied LM head of
`opendatalab/MinerU2.5-Pro-2605-1.2B`, a `Qwen2VLForConditionalGeneration`
checkpoint, in BF16. The decoder is a dense Qwen2 decoder with 24 layers, GQA
attention (14 Q heads, 2 KV heads, head_dim 64) with a bias on Q, K and V, a
SiLU gated MLP, tied embeddings and M-RoPE, which is equal to 1D RoPE for
text input. The vision encoder is not implemented: the model takes text in
and gives text out. `src/README.md` describes the architecture and the
kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/qwen2_vl
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Qwen2VLForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `Qwen2VLForConditionalGeneration` (its Qwen2-VL
model, which takes image and video input). This registration replaces it for
every checkpoint with that architecture while the package is installed. The
differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal processor for the
  model and serves the checkpoint as a text model. The vision tower tensors
  of the checkpoint (`visual.*`) are not loaded.
- The positions are 1D text positions. For text input, the three M-RoPE
  sections get the same position, so the result is the same as M-RoPE.

The configuration of the tests and of the commands below is tensor
parallelism 2 at LNC 2 on one `trn2.48xlarge`: 2 logical NeuronCores (4
physical NeuronCores) of the 64 logical NeuronCores that the instance has at
LNC 2. 14 Q heads and 2 KV heads give each rank 7 Q heads and 1 KV head. Each
rank also holds the full MLP and O projection weights; in the validation run
each worker logs 0.99 GiB of model weights in the 24 GiB of HBM of its rank.
At LNC 2 the decode kernels shard the hidden dim over the two physical cores
of a rank, so the model pads the hidden size 896 to 1024 (`src/README.md`).
The model length is 2048 tokens, and a prompt prefills in one step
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
vllm serve opendatalab/MinerU2.5-Pro-2605-1.2B \
    --host 127.0.0.1 --port 8000 \
    --revision 08aaea840498d49ce16247b6263196cf02814885 \
    --tensor-parallel-size 2 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `"logical_nc_config": 2` sets the LNC degree of the tested setup. vLLM
  Neuron 0.32 defaults to LNC 1, which is untested on a device for this
  model.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on
  (`kv_segment_size_buckets`), because a later chunk would not see the
  earlier ones. Segmented prefill is untested on a device.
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
        "model": "opendatalab/MinerU2.5-Pro-2605-1.2B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="opendatalab/MinerU2.5-Pro-2605-1.2B",
    revision="08aaea840498d49ce16247b6263196cf02814885",
    tensor_parallel_size=2,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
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
| Trn2                   | Working (TP 2, LNC 2)                 | Not tested       |

The code in this folder has run on 0.32.0.1.3.0 only. Everything outside the
tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B/tree/08aaea840498d49ce16247b6263196cf02814885>
  — the checkpoint that the tests use, at revision
  `08aaea840498d49ce16247b6263196cf02814885`, which the tests pin. The model
  card gives the license as Apache 2.0. The checkpoint is a document-parsing
  vision-language model; this folder serves only its text path.

Other Qwen2-VL checkpoints are untested. The config and the factory reject a
sliding window (`use_sliding_window`), an activation other than SiLU, a RoPE
type other than `default`, M-RoPE sections that do not cover
`head_dim / 2`, a quantization other than BF16, a TP degree that does not
divide the heads or the vocabulary, and a chunked prefill without segmented
prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `QWEN2_VL_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 2
and LNC 2 and validates its logits against the HF reference
(`Qwen2VLForConditionalGeneration` with text-only input), with two short
prompts (6 and 11 tokens) and 16 generated tokens each at a 2048-token model
length, batch 1 and batch 4. It asserts `result.passed` of
`multi_prompt_logit_validation`. It needs 2 logical NeuronCores at LNC 2 of
one `trn2.48xlarge`. The test registers the architecture in its own process
and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/qwen2_vl/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not a
  pooling or multimodal model).
- `test_config.py`: the config of the pinned checkpoint from each config form,
  the rejected configurations, the TP head layout, the hidden-dim padding at
  LNC 1 and LNC 2, and the pinned revision in the tests and this README.
- `test_weight_mapping.py`: the weight mappings and the tensor shapes against
  the safetensors header of the pinned revision.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the text head
  geometry of the 1.2B model on 2 CPU ranks (TP 2), at LNC 1 and at LNC 2. It
  checks that the shards of the production `load_weights` put back together
  give the checkpoint, and that the logits match the HF
  `Qwen2VLForConditionalGeneration` (FP32 and BF16, three-way) for a padded
  prefill, a two-chunk segmented prefill and batch-2 decode steps.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen2_vl/test/unit -v --timeout=1800
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 2 and LNC 2: the CPU unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 2 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [opendatalab/MinerU2.5-Pro-2605-1.2B](https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B)
at revision `08aaea840498d49ce16247b6263196cf02814885`, the revision that the
tests pin. The unit tests and the integration test read a local snapshot of
that revision through `QWEN2_VL_CHECKPOINT_DIR`. The server read the Hub id
with `--revision 08aaea840498d49ce16247b6263196cf02814885`, which pins the
config and the tokenizer; the vLLM Neuron weight loader took
`model.safetensors` from the Hub's default branch (see Usage).

`neuron-ls` reports a logical NeuronCore config of 2 for the instance. The
test and the server set `"logical_nc_config": 2`, and the run also had
`NEURON_LOGICAL_NC_CONFIG=2` in the environment of both, the same degree.
Every worker logs `trn2, LNC 2`, 24.00 GiB of HBM per logical NeuronCore and
0.99 GiB of model weights per rank, and no log has an `[lnc1-fallback]`
warning. TP 2 uses 2 of the 64 logical NeuronCores of the instance at LNC 2
(4 physical NeuronCores). vLLM logs a KV cache of 1,157,600 tokens. The
integration test and the server ran on the plugin's default native route
(`neuron_native`), and pytest ran the integration test with
`--timeout=14400`. The first case computed the HuggingFace references on the
host CPU, and the second case read them back from the golden cache. The
engine start, which compiles the graphs, took 205.12 s and 202.08 s in the
two cases and 206.62 s in the server.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU of the instance | 19 passed, 0 failed, 0 skipped (11.37 s) |
| `test_model_accuracy[1-2048]` | TP 2, LNC 2, BF16, batch 1, model length 2,048, each prompt prefilled in one step (one 2,048-token prefill bucket), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (268.486 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. The aggregate σ-ratio is 1.0482, above 1.0, so the σ-ratio rule does not pass the case; `agg_bc` FAIL. `pp_max_l2_1.5x` 2/2 and `pp_max_linf_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED (342.130 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence in any row. The aggregate σ-ratio is 1.0388, above 1.0; `agg_bc` FAIL. `pp_max_l2_1.5x` 2/2 and `pp_max_linf_1.5x` 2/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, with `NEURON_LOGICAL_NC_CONFIG=2` and the timeouts under Usage in its environment, after `pip install --no-deps -e contrib/models/qwen2_vl` (the entry point `qwen2_vl_neuron.plugin:register` registers the model) | passed (3/3 prompts), 32 completion tokens each; every output repeats one token or phrase (Serve smoke) |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,447-token prompt (a synthetic ledger of 46 trade records and a question), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,447 prompt tokens, 512 completion tokens, `finish_reason` `length`, 3.8 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0166 at token 14 | 0.0199 at token 1 | 0.0199 at token 1 | 0.0199 at token 1 | none (max 0.0000) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0103 at token 7 | 0.0158 at token 6 | 0.0177 at token 6 | 0.0186 at token 6 | none (max 0.0000) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0184 at token 5 | 0.0199 at token 1 | 0.0199 at token 1 | 0.0211 at token 14 | none in any of the 4 rows (max 0.0000) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0118 at token 6 | 0.0144 at token 4 | 0.0180 at token 10 | 0.0201 at token 10 | none in any of the 4 rows (max 0.0000) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the per-row maxima are the same in all 4 rows. They
differ slightly from the `[1-2048]` maxima; the two cases compile separate
graphs (a decode batch of 1 and of 4). Before it compares, the validator
removes a constant shift from the logits; the largest shift was 0.100999
(prompt 1) and 0.055812 (prompt 2) in `[1-2048]`, and 0.122797 and 0.055812
in `[4-2048]`. The FP32 reference continues the prompts with
`' the sky is the sky is the sky is the sky is the sky is the'` and
`' the history of the printing press: the history of the printing press: the history'`:
on these plain-text prompts the checkpoint repeats the end of the prompt.

No generated token of either prompt has an argmax divergence in either case:
the Neuron argmax equals the CPU BF16 argmax at every token. The validator
follows the FP32 greedy sequence and prompts again only after the first token
where the Neuron greedy token differs from the FP32 token. The log shows one
generate call per prompt in both cases, so the Neuron greedy tokens equal the
FP32 greedy tokens at all 16 positions of both prompts, in every batch row.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio, the RMS of the Neuron error
against FP32 over the RMS of the CPU BF16 error, is 1.0482 in `[1-2048]` and
1.0388 in `[4-2048]`. It is above 1.0, so the σ-ratio rule does not pass
either case. `agg_bc` is FAIL in both: the cross-prompt Bhattacharyya
coefficient is below 0.99 at 8 of the 16 generated tokens in `[1-2048]`
(tokens 3, 5, 7, 8, 10, 12, 13 and 15; lowest 0.9332, token 15) and at 9 in
`[4-2048]` (tokens 5, 7 to 9 and 11 to 15; lowest 0.9407, token 5). The test
asserts only `result.passed`; the per-prompt FP32 checks `pp_max_linf_1.5x`
and `pp_max_l2_1.5x`, which the log prints for information, are 2/2 in both
cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, with the token where it peaks; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are row
0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0205 (token 1) | 0.0219 (token 7) | 1.07x | 0.0315 (token 4) | 0.0366 (token 4) | 1.16x |
| `[1-2048]` | 2/2 | 0.0318 (token 1) | 0.0301 (token 4) | 0.95x | 0.0438 (token 1) | 0.0405 (token 1) | 0.92x |
| `[4-2048]` | 1/2 | 0.0205 (token 1) | 0.0215 (tokens 4 and 13) | 1.05x | 0.0315 (token 4) | 0.0345 (token 4) | 1.10x |
| `[4-2048]` | 2/2 | 0.0318 (token 1) | 0.0283 (token 4) | 0.89x | 0.0438 (token 1) | 0.0405 (token 1) | 0.92x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It
holds for both prompts in both cases, in L-inf and in L2.

Token by token, the Neuron error is at least 1.5 × the CPU BF16 error at a
few tokens. In `[1-2048]`: tokens 8 and 15 of prompt 1 in L-inf (1.66x and
2.29x) and tokens 13 and 15 in L2 (1.79x and 2.33x); no token of prompt 2
(largest 1.37x in L-inf and 1.43x in L2, token 8). In `[4-2048]`, row 0:
tokens 8 and 15 of prompt 1 in L-inf (1.62x and 1.96x) and tokens 13 and 15
in L2 (1.76x and 2.00x as printed), and token 8 of prompt 2 in L2 (1.55x).
The per-token checks that the log prints for information are, in
`[1-2048]`, `pp_tok_linf_1.5x` 1/2, `pp_tok_l2_1.5x` 1/2, `pp_tok_linf_2.0x`
1/2 and `pp_tok_l2_2.0x` 1/2, and in `[4-2048]`, 1/2, 0/2, 2/2 and 2/2. The
static checks are `pp_static_0.03` 1/2 in `[1-2048]` (the Neuron L-inf of
prompt 2 is 0.0301 at token 4) and 2/2 in `[4-2048]`, and `pp_static_0.05`
2/2 in both. The cross-prompt checks `agg_linf_1.2x` and `agg_l2_1.2x` are
FAIL in both cases, `agg_linf_1.5x` is PASS in both, and `agg_l2_1.5x` is
PASS in `[1-2048]` and FAIL in `[4-2048]`. The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal. The smoke
checks that each request returns a non-empty output; it does not compare the
text with a reference. Each request returned 32 completion tokens.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' is is is is is is is is is is is is is is is is is is is is'` (the output is `' is'` 32 times) |
| `1, 2, 3, 4, 5,` | `' 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5'` (the whole output) |
| `def fibonacci(n):` | `'11111111111111111111111111111111'` (the whole output) |

Every output repeats one token or phrase. The checkpoint is a
document-parsing model, and on the plain-text prompts of the logit test its
FP32 HuggingFace reference also repeats the end of the prompt (Logit
validation), with the Neuron greedy tokens equal to the FP32 tokens at every
position. The run has no reference output for these three prompts.

One more request sent all 3 prompts at `max_tokens` 16. Each of its outputs
is a prefix of the output above: `' is'` 16 times,
`' 5, 5, 5, 5, 5, '` and `'1111111111111111'`.

The long-prompt request (Results) returned a completion that starts with
`' Write a detailed report that summarizes the ledger above, d'`. The
completion repeats the question line of the prompt (`Write a detailed report
that summarizes the ledger above, depot by depot.`, then `Answer:`) until the
512-token limit (the request sets `ignore_eos`). This smoke checks the prompt
length, the completion length and the finish reason only; the logit test is
the accuracy check.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `Qwen2VLForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Text decoder and tied LM head, BF16 |
| Parallelism | TP 2 at LNC 2 on one `trn2.48xlarge` (7 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test prompts have 6 and 11 tokens, and the long-prompt serve smoke has 1,447 prompt tokens and 512 generated tokens |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/qwen2_vl` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

Not tested or not supported:

- TP degrees other than 2 on Neuron (TP 1 and TP 14 pass the config checks,
  but no device run uses them; the CPU unit tests run TP 2 at LNC 1 and
  LNC 2), LNC 1 on a device, more than one node, Trn3, and vLLM Neuron
  versions other than 0.32.0.1.3.0.
- The commands under Usage set the LNC degree only through
  `"logical_nc_config": 2`. The validation run also had
  `NEURON_LOGICAL_NC_CONFIG=2` in the environment of the test and the server,
  so a run with the key alone was not made.
- Accuracy of prompts longer than the two short prompts of the integration
  test (6 and 11 tokens, each with 16 generated tokens). The long-prompt serve
  smoke (one 1,447-token prompt, 512 generated tokens) checks only the token
  counts and the finish reason, not the logits or the text. Model lengths
  above 2048 tokens are untested. The checkpoint's `max_position_embeddings`
  is 32768 at the top level of `config.json` and 8192 in its `text_config`.
- The quality of the generated text. Every serve output repeats one token or
  phrase, and no serve output is compared with a reference.
- Batch sizes other than 1 and 4 in the logit test, and batches that hold
  different prompts: the logit test puts the same prompt in every batch row,
  and the 3-prompt serve request is not compared with a reference.
- Image and video input (not implemented).
- Endpoints other than `/v1/completions`. The chat template of the checkpoint
  and `/v1/chat/completions` are untested.
- Quantization, the FP8 KV cache, prefix caching, segmented (chunked)
  prefill on a device, decode context-length buckets, LoRA, speculative
  decoding, pipeline parallelism, non-greedy on-device sampling and
  asynchronous scheduling.
- Dataset evaluation (for example GSM8K or MMLU), latency and throughput.
- Serving the weights of the pinned revision with `vllm serve`: the server
  took the weights from the Hub's default branch (see Usage), and only the
  integration test read a local snapshot of the pinned revision.
- The offline `LLM(...)` example under Usage was not run as written. The
  `[4-2048]` case of the integration test builds `LLM(...)` with the same
  parallelism, LNC, length and batch arguments and the same bucket lists, but
  from a local snapshot of the pinned revision, with its own registration and
  the logit arguments (`max_logprobs=-1`, `logprobs_mode="raw_logits"`,
  on-device greedy sampling).
- Other Qwen2-VL checkpoints.
