# DeepSeek-V3 (ByteDance-Seed/academic-ds-9B, Text)

This folder serves the DeepSeek-V3 architecture (`DeepseekV3ForCausalLM`) with
vLLM on AWS Trainium2 through the `vllm-neuron` plugin, in BF16 with tensor
and expert parallelism on one `trn2.48xlarge`. The validated checkpoint is
[ByteDance-Seed/academic-ds-9B](https://huggingface.co/ByteDance-Seed/academic-ds-9B),
a 9.4B-parameter (18.7 GB in BF16) model of this architecture: 16 layers,
hidden size 2048, multi-head latent attention (MLA) with 16 heads, a query
LoRA of rank 1024, a 512-wide compressed KV latent and a 64-wide rotary key
part, YaRN RoPE (factor 40), and in layers 1 to 15 a MoE block with 64 routed
SiLU experts (8 per token from the 4 best of 8 expert groups, sigmoid
`noaux_tc` router) plus 2 shared experts. Layer 0 has a dense MLP. It has
RMSNorm and a 129,280-entry vocabulary with an untied LM head.

`src/README.md` describes the implementation, the kernels it uses and the
status of each feature.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install vLLM Neuron 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/deepseek_v3
```

The install makes `src/` importable as the `deepseek_v3_neuron` package and
adds a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`DeepseekV3ForCausalLM`, the architecture in the checkpoint's `config.json`,
in every vLLM process (the front end, the engine core and each Neuron worker),
so `vllm serve` and `LLM(...)` find the model with no other setup.

vLLM 0.32.0 ships its own `DeepseekV3ForCausalLM`. While this folder is
installed, its entry point replaces vLLM's class with the Neuron
implementation. Compared with vLLM's class, this one loads BF16 weights only
(no FP8 or other quantized checkpoints), does not load the multi-token
prediction layers (no speculative decoding), and keeps the latent KV cache in
BF16. `pip uninstall vllm-neuron-contrib-deepseek-v3` removes the
replacement.

### Serve with the OpenAI-compatible server

This is the tested configuration: TP 16 at LNC 1 on one `trn2.48xlarge`, a
2048-token model length, prefill in steps of 1024 tokens, up to 4 sequences.

```bash
VLLM_NEURON_BACKEND=neuron_native VLLM_ENGINE_READY_TIMEOUT_S=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
vllm serve ByteDance-Seed/academic-ds-9B \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 2a205727f616995ad4aba57806f8e2d0d2f28743 \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [1024], "kv_segment_size_buckets": [1024], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the checkpoint. `load_weights` downloads the safetensors
  files of the same revision that vLLM uses for the config and tokenizer.
- `"logical_nc_config": 1` runs at LNC 1 (12 GiB of HBM per rank) whatever
  `NEURON_LOGICAL_NC_CONFIG` the environment holds; the plugin logs a warning
  when the two differ.
- `--tensor-parallel-size 16` gives each rank 1 of the 16 attention heads and
  4 of the 64 routed experts of each MoE layer, on 16 of the 128 logical
  NeuronCores of the instance at LNC 1.
- `--max-num-batched-tokens 1024` with `"kv_segment_size_buckets": [1024]`
  prefills in steps of up to 1024 tokens with segmented prefill, where each
  step reads the earlier steps from the paged KV cache. Without segmented
  prefill the factory requires `--max-num-batched-tokens` of at least
  `--max-model-len`.
- `num_batched_tokens_buckets` and `num_seqs_buckets` compile one prefill
  graph (1024 tokens) and one decode graph (batch 4).
- The timeout variables raise the defaults (600, 300 and 600 seconds) to give
  the first graph compilation time.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "ByteDance-Seed/academic-ds-9B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="ByteDance-Seed/academic-ds-9B",
    revision="2a205727f616995ad4aba57806f8e2d0d2f28743",
    dtype="bfloat16",
    tensor_parallel_size=16,
    max_model_len=2048,
    max_num_batched_tokens=1024,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [1024],
            "kv_segment_size_buckets": [1024],
            "num_seqs_buckets": [4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("DeepseekV3ForCausalLM", DeepseekV3ForCausalLM)`
before you construct `LLM(...)` (option 1 in
[contrib/README.md](../../README.md)). That registration reaches the engine
processes only through the default `fork` start method; with
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 16, LNC 1) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/ByteDance-Seed/academic-ds-9B> at revision
  `2a205727f616995ad4aba57806f8e2d0d2f28743`, the revision that the tests and
  the commands above pin (BF16, 4 safetensors files, Apache-2.0 license).

Other `DeepseekV3ForCausalLM` checkpoints are untested:

- `deepseek-ai/DeepSeek-V3` and `deepseek-ai/DeepSeek-V3-0324` (671B
  parameters): untested. Their published weights are FP8 (e4m3) with 128×128
  block scales, declared in a `quantization_config`, which the factory
  rejects; a BF16 copy of their weights is untested as well.
- `moonshotai/Moonlight-16B-A3B` and other checkpoints with a direct query
  projection (`q_lora_rank` null), default RoPE and one expert group:
  untested on device. The CPU unit tests cover these code paths with a tiny
  random-weight model.

The config (`src/config.py`) and the factory (`src/factory.py`) reject:

- a checkpoint dtype other than BF16 and a `quantization_config`;
- a RoPE type other than `default` or `yarn`;
- a router other than `noaux_tc` with `sigmoid` scores, an `n_group` that does
  not split the routed experts into groups of at least 2, a `topk_group`
  outside `[1, n_group]`, a `num_experts_per_tok` above the experts of
  `topk_group` groups, and `moe_layer_freq` other than 1;
- a `hidden_act` other than `silu`, `attention_bias`, and
  `tie_word_embeddings`;
- a KV cache dtype other than `auto` or `bfloat16`, and a
  `max_num_batched_tokens` below `max_model_len` without
  `kv_segment_size_buckets`.

The model raises `ValueError` when the TP size does not divide the attention
heads, the routed experts, the MLP sizes or the vocabulary.

## Testing

The device tests read the checkpoint from `DEEPSEEK_V3_CHECKPOINT_PATH` (a
local directory), or download the pinned revision from the HuggingFace Hub
(about 19 GB). The CPU unit tests need no checkpoint.

### Integration test

The test serves the model through vLLM on Neuron at TP 16 and LNC 1, batch 1
and batch 4 at a 2048-token model length, with segmented prefill in
1024-token steps. Two prompts of 24 and 11 tokens are decoded for 16 tokens
each, and the raw logits are compared with a HuggingFace reference
(`multi_prompt_logit_validation`, three-way: FP32 HF, BF16 HF, Neuron) with
the template's BF16 tolerance map. The HF reference is the
`DeepseekV3ForCausalLM` class of transformers with the checkpoint's weights,
because the checkpoint's remote modeling code (`modeling_deepseek.py`) does
not import with transformers 5.17.0: `ImportError: cannot import name
'is_torch_fx_available' from 'transformers.utils.import_utils'`. The test
asserts `result.passed`.

The prompts are the genome sentence and the printing-press prompt. The
template's `The color of the sky is` is not used: with this checkpoint, at
generated token 1 of that prompt the FP32 reference's top two logits,
`' beautiful'` (34.0056) and `' deep'` (33.9079), are 0.0977 apart, less than
the BF16 step of 0.25 at that magnitude, and the CPU BF16 reference gives
both 34.0000, so its argmax leaves the FP32 sequence at that token. With
transformers 5.17.0 the checkpoint's tokenizer adds no BOS token, in the test
and in `vllm serve` alike.

The tokenizer reports 128,000 ids (128,815 with its added tokens) and the
model scores 129,280, so the test packs the vLLM logprobs into rows of 129,280
ids, the width of the HF reference rows.

```bash
DEEPSEEK_V3_CHECKPOINT_PATH=/data/academic-ds-9B \
VLLM_NEURON_BACKEND=neuron_native VLLM_ENGINE_READY_TIMEOUT_S=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    pytest contrib/models/deepseek_v3/test/integration/test_model.py \
    -v -s --timeout=14400
```

The test registers the factory itself, so it does not need the `pip install`.
The registration reaches the engine processes through the `fork` start
method; the test stops if `VLLM_WORKER_MULTIPROC_METHOD` selects another one.

### Unit tests

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/deepseek_v3/test/unit -v
```

- `test_registration.py`: the plugin entry point and registration, the
  config parse of the pinned `config.json` and of a direct-`q_proj` config,
  the factory and engine checks, the revision of the weight files, and the
  RoPE tables, the cos/sin scale and the softmax scale against the
  transformers modules.
- `test_loading.py`: the checkpoint mappings of the full-size model at TP 16
  on the meta device against the tensor list of the pinned revision, and
  `load_weights` on tiny checkpoints at TP 4 (query LoRA and direct
  `q_proj`), every shard against the HF layout.
- `test_components.py`: on a tiny checkpoint with the router geometry of the
  pinned checkpoint (8 of 64 experts from 4 of 8 groups) at TP 4, the router
  and the MoE block against the HF modules.
- `test_tiny_model.py`: tiny random-weight checkpoints at TP 4 on CPU ranks
  (query LoRA with YaRN RoPE, and direct `q_proj` with default RoPE), full
  prefill and segmented prefill followed by 16 decode steps, three-way
  against FP32 and BF16 HF references, and the padding-slot cache write.
- `test_tiny_e2e.py`: a tiny checkpoint (query LoRA, default RoPE) through
  the vLLM offline pipeline (`LLM(...)`, TP 4, CPU mode): prompts of 700 and
  200 tokens decoded together with 512-token segmented prefill steps,
  three-way against HF references.

The tiny checkpoints of `test_tiny_model.py` and `test_tiny_e2e.py` route
every token to all 8 routed experts, so a BF16 rounding difference cannot
change the expert choice; `test_components.py` checks the choice. The
checkpoint of `test_tiny_e2e.py` uses default RoPE because in CPU mode the
plugin's PyTorch attention path rounds the scaled scores to BF16 before the
softmax, and with the YaRN softmax scale and random weights that gives a
larger error over its 8 compared tokens than the HF BF16 reference, which
keeps the scores in fp32.

### Test layout

This folder has no module tests. The test directories reach the
implementation through `test/_local_src.py`, which loads `src/` by file
location under the module name `contrib_deepseek_v3_src`, so no test needs the
repository root on `sys.path` or the folder installed.
`test/deepseek_v3_test_utils.py` holds the shared helpers (the pinned
checkpoint, the HF reference loader, the tiny checkpoints and the CPU
harnesses), and `test/conftest.py` shuts down the plugin's `MPExecutor`
worker pool when the session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default import mode derives the
module name from the file name.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-04)

Every result in this section comes from one run of the code and tests in this
folder on one `trn2.48xlarge`, at TP 16 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: [ByteDance-Seed/academic-ds-9B](https://huggingface.co/ByteDance-Seed/academic-ds-9B)
at revision `2a205727f616995ad4aba57806f8e2d0d2f28743`, the revision that the
tests pin. The integration test read a local snapshot of that revision
through `DEEPSEEK_V3_CHECKPOINT_PATH`; the server loaded the same revision by
its Hub id with `--revision`. The unit tests read no checkpoint weights.

The environment of the run had `NEURON_LOGICAL_NC_CONFIG=2`. The test and the
server set `"logical_nc_config": 1`, and both logs show that the key wins:
`NEURON_LOGICAL_NC_CONFIG is 2, but additional_config.logical_nc_config is 1.
The LNC degree is 1.` Neither log has an `[lnc1-fallback]` line. The workers
log `Neuron HBM: 1.19 GiB used, 10.81 GiB free (trn2, LNC 1)` after the
weights load, and a KV cache budget from 12.00 GiB of HBM per logical
NeuronCore and 1.19 GiB of model weights. TP 16 uses 16 of the 128 logical
NeuronCores of the instance at LNC 1.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU of the instance | 42 passed, 0 failed, 0 skipped (184.18 s) |
| `test_model_accuracy[1-2048]` | TP 16, LNC 1, BF16, batch 1, model length 2,048, segmented prefill in 1,024-token steps (each prompt prefills in one step), 2 prompts of 24 and 11 tokens × 16 greedy tokens, on-device greedy sampling | PASSED (188.168 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, one argmax divergence (prompt 1, generated token 15) with a gap of 0.0000, within the 1-ULP bound. The aggregate σ-ratio, 1.1242, is above 1.0, and `agg_bc` is FAIL |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (255.778 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, two argmax divergences (generated token 15 of prompt 1 and of prompt 2, in all 4 rows) with gaps of 0.0000, within the 1-ULP bound. The aggregate σ-ratio, 1.0155, is above 1.0, and `agg_bc` is FAIL |
| `vllm serve` smoke | The serve command under Usage, with the timeout variables, after `pip install --no-deps -e contrib/models/deepseek_v3`, which adds the `deepseek_v3_neuron` entry point (the folder declares no dependencies) | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,451-token prompt (a synthetic ledger of 54 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,451 prompt tokens (two prefill steps under the 1,024-token step budget), 512 completion tokens (1,963 of the 2,048 positions), `finish_reason` `length`, 10.8 s |

The integration test took 444.85 s for both cases. The HuggingFace reference
was computed in the first case and read from the cache in the second. Both
cases and the server warmed up one prefill graph, `bucket_size=1024,
kv_segment_size=1024`, and one decode graph: batch 1 and batch 4 in the two
integration cases, batch 4 in the server. The server reports a KV cache of
192,928 tokens.

The long-prompt smoke checks the prompt length and the completion length only;
the logit test is the accuracy check, and the content of the completion is not
checked. The first 60 characters of the completion are
`' The ledger above shows the trade records of a network of de'`; the rest of
the completion describes depots of the ledger, with details that do not all
match its records.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The human genome contains approximately three billion base pairs …` | PASSED | 0.0075 at token 8 | 0.0088 at token 3 | 0.0088 at token 3 | 0.0117 at token 12 | at token 15, gap 0.0000 |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0209 at token 13 | 0.0268 at token 13 | 0.0350 at token 13 | 0.0501 at token 13 | none |
| `[4-2048]` | 1/2, `The human genome contains approximately three billion base pairs …` | PASSED | 0.0100 at token 1 | 0.0100 at token 1 | 0.0100 at token 1 | 0.0106 at token 11 | at token 15 in all 4 rows, gap 0.0000 |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0218 at token 13 | 0.0218 at token 13 | 0.0379 at token 13 | 0.0439 at token 13 | at token 15 in all 4 rows, gap 0.0000 |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt is within every bound: 16 per
prompt in `[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in
`[4-2048]`. In `[4-2048]` the per-row maxima are the same in all 4 rows.
Before it compares, the validator removes a constant shift from the logits;
the largest shift was 0.142713 (prompt 1) and 0.471655 (prompt 2) in
`[1-2048]`, and 0.128114 and 0.577574 in `[4-2048]`. The FP32 reference
continues the prompts with
`' The process of sequencing the human genome was completed in 2003, and since'`
and `' The printing press was invented in the 15th century by Johannes Gutenberg,'`.

The argmax divergence is the gap between the Neuron logits of the Neuron
greedy token and of the CPU BF16 argmax, where the two tokens differ. All
three divergences are at generated token 15, the last compared token, and in
each the two Neuron logits tie (0.0000), within the 1-ULP bound. The log does
not name the two tokens or print their FP32 and CPU BF16 logits.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). Neither aggregate rule passes them: the aggregate
σ-ratio is 1.1242 in `[1-2048]` and 1.0155 in `[4-2048]`, above 1.0, and
`agg_bc` is FAIL in both. The test asserts only `result.passed`; the
per-prompt FP32 checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`, which the
log prints for information, are 2/2 in both cases.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens, at the token in parentheses; ratio of the two printed maxima). The
log prints these metrics for batch row 0 only, so the `[4-2048]` rows are
row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0532 (13) | 0.0531 (13) | 1.00x | 0.0898 (6) | 0.0885 (6) | 0.99x |
| `[1-2048]` | 2/2 | 0.0579 (13) | 0.0433 (13) | 0.75x | 0.0403 (13) | 0.0514 (13) | 1.28x |
| `[4-2048]` | 1/2 | 0.0532 (13) | 0.0532 (13) | 1.00x | 0.0898 (6) | 0.0884 (6) | 0.98x |
| `[4-2048]` | 2/2 | 0.0579 (13) | 0.0276 (13) | 0.48x | 0.0403 (13) | 0.0482 (13) | 1.20x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.28x.

Token by token, the largest ratios are at generated token 12 of prompt 2 in
`[1-2048]`: 4.55x for L-inf (CPU BF16 0.0094, Neuron 0.0426) and 4.89x for
L2 (0.0094 and 0.0459). In `[4-2048]` the largest are 2.80x for L-inf and
2.29x for L2, at token 0 of prompt 2. The per-token checks that the log
prints for information, `pp_tok_linf_1.5x`, `pp_tok_l2_1.5x`,
`pp_tok_linf_2.0x` and `pp_tok_l2_2.0x`, are 1/2 in both cases. The static
checks are `pp_static_0.03` 0/2 in `[1-2048]` and 1/2 in `[4-2048]`, and
`pp_static_0.05` 1/2 in both; the CPU BF16 reference itself has L-inf maxima
of 0.0532 and 0.0579. The test does not assert these checks.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' a city that is known for its rich history, culture, and arc'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `'\r\n    if n <= 1:\r\n        return n\r\n    else:\r\n        retur'` |

### Exceptions

- **Other checkpoints:** only `ByteDance-Seed/academic-ds-9B` ran on device.
  `deepseek-ai/DeepSeek-V3` and `deepseek-ai/DeepSeek-V3-0324` are untested,
  and their FP8 weights are not supported.
- **Layouts and versions:** only TP 16 at LNC 1 on one Trn2 node is the tested
  setup. Other TP degrees (TP 4 runs only in the CPU unit tests), LNC 2,
  multiple nodes, Trn3, and other Neuron SDK and plugin versions are untested.
- **Context and prefill:** logits are validated for two short prompts (24 and
  11 tokens, 16 generated tokens each), each in one prefill step. A
  multi-step segmented prefill runs on device only in the long-prompt smoke
  (1,451 tokens in two steps, 1,963 of the 2,048 positions), which checks the
  lengths, not the logits or the text. Model lengths above 2,048, and so the
  positions past the 4,096 of `original_max_position_embeddings`, are
  untested.
- **Batches:** batch sizes other than 1 and 4 in the logit test, and batches
  that hold different prompts, are untested: the logit test puts the same
  prompt in every batch row.
- **Untested features:** prefix caching, non-greedy on-device sampling,
  asynchronous scheduling, the chat endpoint, and the `LLM(...)` example
  under Usage as written. The `[4-2048]` case of the integration test builds
  `LLM(...)` with the same parallelism, length, batch, LNC and prefill
  arguments, but from a local snapshot of the pinned revision, with its own
  registration and the logit arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`).
- **Not implemented:** quantization, the FP8 KV cache, LoRA, data
  parallelism, speculative decoding with the multi-token prediction layers,
  and prompt embeddings.
- **No dataset evaluation and no latency or throughput figures.**
