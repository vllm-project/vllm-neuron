# HyperCLOVAX-SEED-Vision (text decoder, HyperCLOVAX-SEED-Vision-Instruct-3B)

This folder serves the text path of HyperCLOVAX-SEED-Vision with vLLM on AWS
Trainium through the `vllm-neuron` plugin: the text decoder and the `lm_head`
of `naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B`, in BF16. The
decoder is a dense Llama decoder with 32 layers, hidden size 3072, GQA
attention (24 Q heads, 8 KV heads, head_dim 128) without bias, a SiLU gated
MLP of size 7168, RMSNorm, unscaled 1D RoPE (theta 1e8) and an `lm_head` tied
to the token embedding over 110,592 ids. The SigLIP vision tower, the
C-Abstractor projector and the image newline embedding are not implemented:
the model takes text in and gives text out. `src/README.md` describes the
architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/hyperclovax_vision
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
runs in every vLLM process: the front end, the engine core and each Neuron
worker. It registers two things:

- The factory of this folder for `HCXVisionForCausalLM`, the architecture in
  the checkpoint's `config.json`. vLLM 0.32.0 has no class for this
  architecture (its model registry lists it as supported until vLLM 0.28.0).
- The config class of `src/hf_config.py` for the model type `hyperclovax_vlm`,
  with `transformers.AutoConfig`. The checkpoint's `config.json` names its
  config class through `auto_map`, which is remote code. `AutoConfig` prefers
  a registered class from outside the `transformers` package over an
  `auto_map` entry, so vLLM parses the config with this class and does not
  run the remote code. `--trust-remote-code` is not needed, and the command
  below does not pass it.

`vllm serve` and `LLM(...)` then find the architecture with no other setup.
The model takes text input only. The factory does not implement vLLM's
multimodal interface, so vLLM creates no multimodal config for the model and
serves the checkpoint as a text model. The weight loading reads the text
decoder and skips the vision tower, the projector and `image_newline`.

The configuration of the tests and of the commands below is tensor
parallelism 4 at LNC 1 on one `trn2.48xlarge`: 4 logical NeuronCores (4
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 24 Q heads and 8 KV heads give each rank 6 Q heads and 2 KV heads. The
checkpoint stores FP32 tensors; the model loads them in BF16
(`--dtype bfloat16`), which is about 1.8 GB of text decoder and `lm_head`
weights per rank (computed from the tensor shapes) in the 12 GiB of HBM of
each rank; in the device run of the validation report the workers logged
1.68 GiB of model weights. The model length is 2048 tokens, and a prompt
prefills in one step (`--max-num-batched-tokens` equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs before the engine reports ready. In
the device run of the validation report that took 51 to 55 s per engine (one
prefill size and one decode batch size). The integration test raises the
vLLM and Neuron compiler timeouts to these values unless they are set, as
headroom for a slower compile, and the run set them for the server too:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B \
    --host 127.0.0.1 --port 8000 \
    --revision a78900bdac94cabc4648fe42c9ed31c3f4d522bd \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--dtype bfloat16` serves the FP32 checkpoint in BF16. The config rejects
  another text dtype.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on
  (`kv_segment_size_buckets`), because a later chunk would not see the
  earlier ones. Segmented prefill is untested on a device.
- `--max-model-len` up to 131072 (`max_position_embeddings`) is accepted.
  Lengths above 2048 are untested.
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
        "model": "naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B",
    revision="a78900bdac94cabc4648fe42c9ed31c3f4d522bd",
    dtype="bfloat16",
    tensor_parallel_size=4,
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
| Trn2                   | Working (TP 4, LNC 1)           | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B/tree/a78900bdac94cabc4648fe42c9ed31c3f4d522bd>
  — the checkpoint that the tests use, at revision
  `a78900bdac94cabc4648fe42c9ed31c3f4d522bd`, which the tests pin. The model
  card's metadata lists the license as `other` (`license_name:
  hyperclovax-seed`) and links to the `LICENSE` file of the repository. Read
  it before use.

Other HyperCLOVAX-SEED-Vision checkpoints are untested. The config and the
factory reject a text model type other than `llama`, an activation other
than SiLU, a RoPE scaling, a projection bias, an untied `lm_head`, a
`logits_scaling` other than 1.0, a text dtype other than bfloat16, a
quantization other than BF16, an FP8 or packed FP8 KV cache, attention, MLP,
embedding or LM head data parallelism, decode context parallelism, a TP
degree that does not shard the heads, the intermediate size or the
vocabulary, and a chunked prefill without segmented prefill.

vLLM Neuron passes an `encoder_neuron_config` to the model factory only for a
model that declares vLLM's multimodal interface, so the factory of this
folder never receives one. Because the checkpoint config has a
`vision_config`, vLLM Neuron still generates and logs encoder buckets at
start-up (`Auto-generated encoder buckets [2048]` in the device run), but it
builds no encoder graph: the workers logged 0.00 GiB of encoder cache and
warmed up one prefill size and one decode batch size.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `HCX_VISION_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
at the pinned revision otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 4
and LNC 1 from a local snapshot of the pinned revision and validates its
logits against the HF reference (the `transformers` `LlamaForCausalLM` with
the `language_model.*` tensors of the checkpoint and the `lm_head` tied to the
token embedding, which is the language model that the checkpoint's own model
runs on a text-only prompt), with two short prompts and 16 generated tokens
each at a 2048-token model length, batch 1 and batch 4. Each case asserts
only `result.passed` of `multi_prompt_logit_validation`, which holds when
every prompt passes the two-way check against the CPU BF16 reference (every
top-K logit error within its `TOL_MAP` bound and no argmax divergence beyond
1 BF16 ULP), or when an aggregate check passes (the σ-ratio at most 1.0, or
the Bhattacharyya check `agg_bc`). Both cases passed on the two-way check;
see the validation report. It needs 4 NeuronCores of one `trn2.48xlarge`
(4 of the 128 logical NeuronCores at LNC 1). The test registers the config
class and the architecture in its own process and fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hyperclovax_vision/test/integration/test_model.py \
    -v -s --timeout=10800
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()` of the architecture and the config class, the config parse
  without the checkpoint's remote code (with and without
  `trust_remote_code`, through `transformers` and through vLLM), and vLLM's
  view of the factory (a text generation model, not a pooling or multimodal
  model). It also checks that the tests and the READMEs pin the same revision.
- `test_config.py`: the config of the pinned checkpoint from each config form
  (including the `transformers` config of the registered class), the rejected
  configurations, the TP degrees, and the prefill, KV cache dtype and decode
  context parallel checks of the factory.
- `test_weight_mapping.py`: the weight mapping against the tensor names and
  shapes of the pinned checkpoint, and the attention loaders at TP 1, 2, 4
  and 8 against an independent reference.
- `test_tiny_model_cpu.py`: a tiny random FP32 checkpoint with the text
  decoder geometry of HyperCLOVAX-SEED-Vision-Instruct-3B on 4 CPU ranks
  (TP 4). It checks that the shards of the production `load_weights` put back
  together give the checkpoint, and that the logits match the HF reference
  (FP32 and BF16, three-way) for a padded prefill, a two-chunk segmented
  prefill and batch-2 decode steps.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hyperclovax_vision/test/unit -v --timeout=1800
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of the code and tests in this
folder on one `trn2.48xlarge`, at TP 4 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1` and `NEURON_LOGICAL_NC_CONFIG=1`) | 4 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B)
at revision `a78900bdac94cabc4648fe42c9ed31c3f4d522bd`, the revision that the
tests pin. The unit and integration tests read a local snapshot of that
revision through `HCX_VISION_CHECKPOINT_DIR`; the server loaded the model by
its Hub id with `--revision` (see the `--revision` note under Usage).

The integration test and the server ran with `NEURON_LOGICAL_NC_CONFIG=1` in
the environment and `"logical_nc_config": 1` in `additional_config`. The
workers logged `Neuron HBM: 1.68 GiB used, 10.32 GiB free (trn2, LNC 1)` and
a KV cache budget from 12.00 GiB of HBM per logical NeuronCore and 1.68 GiB
of model weights. TP 4 uses 4 of the 128 logical NeuronCores of the instance
(4 physical NeuronCores). The log has no `[lnc1-fallback]` warning.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` on the host CPU of the instance (the default `neuron_native` route), with `HCX_VISION_CHECKPOINT_DIR` set | 35 passed, 0 failed, 0 skipped (57.52 s) |
| `test_model_accuracy[1-2048]` | TP 4, LNC 1, BF16, batch 1, model length 2,048, token budget 2,048 (each prompt prefills in one step), 2 prompts of 6 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (173.165 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. The aggregate σ-ratio 0.7766 ≤ 1.0 also passes; `agg_bc` FAIL |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (172.613 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence. The aggregate σ-ratio 0.7766 ≤ 1.0 also passes; `agg_bc` FAIL |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/hyperclovax_vision` (the plugin entry point registers the model and the config class) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,453-token prompt (a synthetic ledger of 54 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,453 prompt tokens, 512 completion tokens (1,965 of the 2,048 positions), `finish_reason` `length`, 5.9 s |

The integration test took 346.72 s for both cases, including the HuggingFace
reference (computed once, in 65.19 s, then read from the cache) and the graph
compilation of each case: the engine logged `init engine (profile, create kv
cache, warmup model) took 55.41 s (compilation: 54.70 s)` for batch 1 and
`51.43 s (compilation: 50.72 s)` for batch 4. The test ran before the folder
was installed, so it reached the model through its own in-process
registration. The server ran after the install, without
`--trust-remote-code`: it logged `Resolved architecture:
HCXVisionForCausalLM`, its weight loader logged the parameter names of
`src/model.py` (for example `language_model.layers.5.input_layernorm.weight`)
as it cast the FP32 checkpoint tensors to BF16, and its engine logged `init
engine (profile, create kv cache, warmup model) took 55.41 s (compilation:
54.71 s)` for one prefill size (2,048 tokens) and one decode batch size (4).

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. The first 60
characters of its completion are
`' \nDepot in Quito: On day 126, the depot weighed 955 units of'`. The
completion continues the ledger instead of writing the requested report, and
its last 200 characters repeat one sentence with a growing day number (`On
day 438, the depot weighed 476 units of barley.`).

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0113 at token 10 | 0.0113 at token 10 | 0.0130 at token 1 | 0.0130 at token 1 | 0.0000 (none) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0161 at token 0 | 0.0161 at token 0 | 0.0161 at token 0 | 0.0179 at token 0 | 0.0000 (none) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0113 at token 10 | 0.0113 at token 10 | 0.0130 at token 1 | 0.0130 at token 1 | 0.0000 (none) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0161 at token 0 | 0.0161 at token 0 | 0.0161 at token 0 | 0.0179 at token 0 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed: 16 per prompt in
`[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in `[4-2048]`. In
`[4-2048]` the per-row maxima are the same in all 4 rows, and every value
that the log prints for `[4-2048]` equals the one for `[1-2048]`. Before it
compares, the validator removes a constant shift from the logits; the largest
shift was 0.095738 (prompt 1) and 0.049458 (prompt 2) in both cases. The
FP32 reference continues the prompts with
`" a deep, rich blue, and it's a beautiful contrast to the bright white"`
and `' The invention of the printing press by Johannes Gutenberg in the 15th century revolution'`.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). The aggregate σ-ratio is 0.7766 (≤ 1.0) in both
cases, so the aggregate criterion passes as well. `agg_bc` is FAIL in both:
the cross-prompt Bhattacharyya coefficient is below 0.99 at generated tokens
0 to 14 (0.9619 to 0.9863) and 0.9929 at token 15. The test asserts only
`result.passed`; the per-prompt FP32 checks `pp_max_linf_1.5x` and
`pp_max_l2_1.5x`, which the log prints for information, are 2/2 in both
cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0111 | 0.0071 | 0.64x | 0.0142 | 0.0118 | 0.83x |
| `[1-2048]` | 2/2 | 0.0174 | 0.0108 | 0.62x | 0.0250 | 0.0194 | 0.78x |
| `[4-2048]` | 1/2 | 0.0111 | 0.0071 | 0.64x | 0.0142 | 0.0118 | 0.83x |
| `[4-2048]` | 2/2 | 0.0174 | 0.0108 | 0.62x | 0.0250 | 0.0194 | 0.78x |

`pp_max_*_1.5x` holds for a prompt when the largest Neuron error is below 1.5
× the largest CPU BF16 error. It is 2/2 for L-inf and for L2 in both cases;
the largest ratio above is 0.83x. Token by token, the largest L-inf ratio is
1.00x (prompt 1, token 10) and the largest L2 ratio is 0.90x (prompt 2,
token 15), in both cases. The other checks that the log prints for
information all pass in both cases: `pp_tok_linf_*`, `pp_tok_l2_*`,
`pp_max_*_2.0x` and `pp_static_*` 2/2, and `agg_linf_*` and `agg_l2_*` PASS.
The test does not assert them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris. Paris is a city of culture, art, and history. It is '` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `' # 첫 n개 피보나치 수 반환\n    if n <= 0:\n        return []\n    elif '` |

The comment in the third output is Korean ("return the first n Fibonacci
numbers").

### Exceptions

Not tested or not supported:

- **Image input.** The vision tower, the projector and the image newline
  embedding are not implemented. A request with an image is not supported.
- **Other tensor-parallel sizes.** TP 4 is the only device setup. TP 4 also
  runs in the CPU tests; TP 1, 2 and 8 are built only in the loader tests and
  are untested on a device. More than one node is untested.
- **LNC 2, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0** are
  untested.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 6 and 11 tokens with 16 generated tokens (27 positions at most)
  under a 2,048-token `max_model_len`. Logit accuracy for longer sequences, up
  to the 2,048 positions, is untested. The long-prompt serve smoke reaches
  1,965 of the 2,048 positions (1,453 prompt and 512 generated tokens) and
  checks only the prompt and completion lengths and the finish reason, not
  the output.
- **Context beyond 2,048 tokens.** `max_position_embeddings` is 131,072, and
  every length above 2,048 is untested.
- **Batch sizes** other than 1 and 4 in the logit test, and more than 4
  sequences at once (`--max-num-seqs 4`), are untested.
- **Chunked and segmented prefill.** Every device test sets
  `max_num_batched_tokens` to `max_model_len`, so each prompt prefills in one
  step. The segmented prefill path runs only in the CPU test. Without
  segmented prefill, the factory rejects `max_num_batched_tokens` below
  `max_model_len`.
- **Prefix caching** is untested; every test turns it off.
- **Quantization.** BF16 weights only. The factory rejects an FP8 KV cache.
- **Sampling.** The logit test uses greedy on-device sampling (`"all_greedy":
  true`), and the serve smokes `temperature` 0; non-greedy sampling is
  untested.
- **Asynchronous scheduling.** The logit test runs with
  `async_scheduling=False`, which logit validation needs, and the serve
  command and both serve smokes use `--no-async-scheduling`. vLLM's default
  asynchronous scheduling is untested with this model.
- **Chat template.** The tests send raw prompts to `/v1/completions`. A
  `/v1/chat/completions` request through the checkpoint's chat template is
  untested.
- **The offline `LLM(...)` example** under Usage was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill, dtype and LNC arguments, but from a local snapshot of the pinned
  revision, with its own registration, the logit arguments
  (`max_logprobs=-1`, `logprobs_mode="raw_logits"`) and one decode batch size
  per case.
- **LoRA, speculative decoding, and dataset evaluation** (for example GSM8K
  or MMLU) are untested.
- **Other HyperCLOVAX-SEED-Vision checkpoints** are untested.
