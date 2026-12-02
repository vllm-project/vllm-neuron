# Contrib Model: Kimi-VL-A3B-Thinking-2506 (Text)

[Kimi-VL-A3B-Thinking-2506](https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking-2506)
is a vision-language model: a MoonViT vision encoder and a projector in front
of a DeepSeek-V3 style mixture-of-experts text decoder. This folder serves the
**text decoder only**: 27 layers, hidden size 2,048, multi-head latent
attention (MLA) with 16 heads, a direct `q_proj` (`q_lora_rank` null), a
512-wide compressed KV latent and a 64-wide rotary key part, a dense MLP of
size 11,264 in layer 0, and in layers 1 to 26 a mixture of experts with 64
routed experts of size 1,408 (6 per token, sigmoid router with a correction
bias, `noaux_tc`, one group) plus 2 shared experts, default RoPE (theta
800,000), and a 163,840-entry vocabulary with an untied LM head. The vision
encoder and the projector are not implemented, so the model takes text
prompts only.

This folder serves the text decoder with vLLM on AWS Trainium2 through the
`vllm-neuron` plugin, in BF16 with tensor parallelism and expert parallelism
over the tensor-parallel group. See [src/README.md](src/README.md) for the
architecture, the kernels and the feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

## Usage

Install `vllm-neuron` 0.32.0.1.3.0 in your Neuron environment (see the
top-level `README.md`), for example the Neuron Deep Learning Container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`,
then install this folder:

```bash
pip install -e contrib/models/kimi_vl
```

The install adds a `vllm.general_plugins` entry point that registers
`KimiVLForConditionalGeneration`, the architecture in the checkpoint's
`config.json`, in every vLLM process (front end, engine core and each Neuron
worker), so `vllm serve` and `LLM(...)` find it with no other setup.

vLLM ships its own `KimiVLForConditionalGeneration`, which takes text, image
and video input. The install replaces vLLM's class for that architecture while
the folder is installed, and `pip uninstall vllm-neuron-contrib-kimi-vl`
removes the replacement. The differences against vLLM's class:

- Text only. This folder has no vision encoder and no projector, and its class
  does not declare multimodal support to vLLM, so vLLM serves the checkpoint
  as a text model. Image and video input are not supported, and the vision
  tower and projector weights stay unused.
- The checkpoint name `KimiVLForConditionalGeneration` routes to this
  implementation for every checkpoint with that architecture. The factory
  refuses the configurations it does not support (see Example Checkpoints).

vLLM reads the `kimi_vl` config with its own config class. The checkpoint's
tokenizer is remote code (`tokenization_moonshot.py`, which the `auto_map` of
`tokenizer_config.json` names), so the commands below pass
`--trust-remote-code` (`trust_remote_code=True`).

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 16 at LNC 1 on one `trn2.48xlarge` (16 of
its 128 logical NeuronCores), a 2048-token model length, prefill in steps of
1024 tokens, up to 4 sequences.

```bash
VLLM_NEURON_BACKEND=neuron_native VLLM_ENGINE_READY_TIMEOUT_S=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
vllm serve moonshotai/Kimi-VL-A3B-Thinking-2506 \
    --host 127.0.0.1 \
    --port 8000 \
    --revision aa1730989e7558695b44ee493623e03bd325a994 \
    --trust-remote-code \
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
- `--revision` pins the checkpoint. vLLM reads the config and the tokenizer at
  that revision, and `load_weights` in `src/model.py` downloads and loads the
  safetensors files of the same revision.
- `--trust-remote-code` is for the tokenizer (see above).
- `"logical_nc_config": 1` sets the LNC degree of the server to 1, the vLLM
  Neuron 0.32 default, whatever `NEURON_LOGICAL_NC_CONFIG` the environment
  holds. At LNC 1 a rank has 12 GiB of HBM; at TP 16 the workers of the
  validation run log 1.92 GiB of model weights per rank. Each rank keeps the
  full 576-wide latent KV row of every token (about 31 KB per token over the
  27 layers).
- `--tensor-parallel-size 16` gives each rank 1 of the 16 attention heads and
  4 of the 64 routed experts of each MoE layer (expert parallelism over the
  TP group).
- `--max-model-len 2048` is the tested model length (the checkpoint's
  `max_position_embeddings` is 131,072). The logit test checks short prompts
  only; longer prompts are untested for accuracy (see Exceptions).
- `--max-num-batched-tokens 1024` with `"kv_segment_size_buckets": [1024]`
  prefills a prompt in steps of up to 1024 tokens with segmented prefill: each
  prefill step reads the latent rows of the prompt's earlier steps from the
  paged KV cache. The factory refuses a `--max-num-batched-tokens` below
  `--max-model-len` when segmented prefill is off, because full prefill does
  not attend to the tokens of the earlier prefill steps.
- `--no-enable-prefix-caching`: prefix caching is untested.
- `num_batched_tokens_buckets` and `num_seqs_buckets` compile one prefill
  graph (1024 tokens; shorter prompts are padded to it) and one decode graph
  (batch 4).
- `all_greedy` selects greedy on-device sampling, which the tests use.
  Sampled decoding (temperature above 0) is not validated.
- The commands in this README set `VLLM_ENGINE_READY_TIMEOUT_S=7200`,
  `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200` and
  `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400` (the defaults are 600, 300 and
  600 seconds) to give the first compile of the graphs time.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "moonshotai/Kimi-VL-A3B-Thinking-2506",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/kimi_vl), the
# plugin entry point registers KimiVLForConditionalGeneration in every vLLM
# process.
llm = LLM(
    model="moonshotai/Kimi-VL-A3B-Thinking-2506",
    revision="aa1730989e7558695b44ee493623e03bd325a994",
    trust_remote_code=True,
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

Without the install, copy `src/` into your application as a package and
register the factory before you construct `LLM(...)`:
`ModelRegistry.register_model("KimiVLForConditionalGeneration", KimiVLForConditionalGeneration)`
(option 1 in [contrib/README.md](../../README.md)). That registration reaches
vLLM's engine-core and worker processes only through the default `fork` start
method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). `vllm_neuron/envs.py`
lists the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Working (TP 16, LNC 1) | Not tested |

The software is the 0.32.0.1.3.0 Neuron Deep Learning Container named under
Usage, as shipped: vLLM 0.32.0, vLLM Neuron 0.32.0.1.3.0, transformers 5.17.0,
torch 2.13.0, Python 3.14. The code in this folder has run on 0.32.0.1.3.0
only. Everything outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking-2506> at revision
  `aa1730989e7558695b44ee493623e03bd325a994`, the revision the tests pin (MIT
  license). Text prompts only.

The checkpoint's `config.json` has an `auto_map` to remote modeling code. This
folder does not use it: vLLM builds its own `KimiVLConfig`, and the HF
reference of the integration test is the `DeepseekV3ForCausalLM` class of
transformers (the `model_type` of the checkpoint's `text_config` is
`deepseek_v3`) with the `language_model.*` weights of the checkpoint. The
remote modeling code does not import with transformers 5.17.0, which has no
`is_torch_fx_available`.

No other checkpoint was run. Other Kimi-VL checkpoints with the same text
decoder layout are untested. The factory refuses a checkpoint with a
`q_lora_rank` (a low-rank query projection), a RoPE type other than `default`
(for example YaRN), `n_group` or `topk_group` other than 1, a router other
than `noaux_tc` with `sigmoid` scores, an activation other than `silu`,
`attention_bias=True`, a dtype other than bfloat16, or a
`quantization_config`. It also refuses an FP8 KV cache (`--kv-cache-dtype`)
and a `--max-num-batched-tokens` below `--max-model-len` without segmented
prefill. The model refuses a tensor-parallel degree that does not divide the
16 heads, the 64 routed experts, the MLP sizes and the vocabulary.

## Testing

The device tests read the checkpoint from `KIMI_VL_CHECKPOINT_PATH` (a local
directory). Without it, they download the config, tokenizer and safetensors
files of the pinned revision from the HuggingFace Hub (about 33 GB). The CPU
unit tests need no checkpoint and no download.

### Integration test

Serves the model through vLLM on Neuron at TP 16 and LNC 1 on one
`trn2.48xlarge`, batch 1 and batch 4 at a 2048-token model length, with
prefill in steps of 1024 tokens and segmented prefill. The two prompts are
single sentences of 27 and 24 tokens, defined in the test ("The Sahara is
the largest hot desert in the world, ..." and "The human genome contains
approximately three billion base pairs of DNA, ..."). The comment above
`PROMPTS` in the test says why it does not use the sky and printing press
prompts of the olmo2 and phi3 folders. Each prompt fits in one prefill step,
and the raw logits of 16 decoded tokens per prompt are validated against a
HuggingFace reference (`multi_prompt_logit_validation`, three-way: FP32 HF,
BF16 HF, Neuron) with the template's BF16 tolerance map (K5 0.03, K50 0.05,
K1000 0.08, All 0.09, atol 1e-5). Batch 4 runs four copies of each prompt. The
test asserts `result.passed`: every prompt passes the two-way check (no
argmax divergence beyond 1 BF16 ULP, every top-K error within the map), or an
aggregate three-way check passes (`agg_sigma_ratio` at most 1.0, or
`agg_bc`). The test prints the prompt lengths in tokens. The HF references run
on the host CPU first.

The tokenizer reports 163,842 ids (163,584 base tokens and 258 reserved
special tokens), and the model scores 163,840. The test therefore packs the
vLLM logprobs into rows of the model's 163,840 ids (`_full_vocab_generate_fn`),
the width of the HF reference rows. The tolerance map does not change.

The logits are checked only at the positions of the two short prompts and
their 16 decoded tokens. Longer prompts, up to the 2,048-token model length,
are untested for accuracy. The decoder uses RoPE with full causal attention
(no sliding window, no ALiBi, no chunked attention), so the test has no
long-prompt case.

```bash
KIMI_VL_CHECKPOINT_PATH=/data/Kimi-VL-A3B-Thinking-2506 \
VLLM_NEURON_BACKEND=neuron_native VLLM_ENGINE_READY_TIMEOUT_S=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    pytest contrib/models/kimi_vl/test/integration/test_model.py \
    -v -s --timeout=14400
```

The test registers the factory itself (it does not need the `pip install`),
and the registration reaches the engine processes through the `fork` start
method; the test stops if `VLLM_WORKER_MULTIPROC_METHOD` selects another one.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/kimi_vl/test/unit -v
```

On vLLM Neuron 0.32.0.1.3.0 (the DLC named under Usage, CPU mode): 35 passed,
0 failed (see the validation report).

- `test_registration.py` (28 tests): the `pyproject.toml` entry point and the
  `ModelRegistry` entry that `register()` makes, the absence of multimodal
  support in the class, the config parse of the pinned `config.json` (through
  vLLM's `KimiVLConfig`, the JSON file and a dict), the factory checks (the
  pinned config passes, 9 unsupported settings are refused), the engine checks
  (6 configurations of the prefill step budget, segmented prefill and the KV
  cache dtype), the revision of the weight files (`snapshot_download` replaced
  by a stub), and the HF reference config.
- `test_loading.py` (2 tests): the checkpoint mappings of the pinned-size
  model, built on the meta device on 16 CPU ranks (TP 16), against the text
  decoder tensors of the pinned revision (names, shapes and dtypes, from the
  safetensors headers), and `load_weights` on a tiny checkpoint at TP 4, every
  shard against the HF layout.
- `test_components.py` (2 tests): on a tiny checkpoint with the router of
  Kimi-VL (6 of 64 experts) at TP 4, the router against the HF router (the
  same experts and weights for 512 tokens), and the MoE block against the HF
  MoE block (three-way).
- `test_tiny_model.py` (2 tests): a tiny random-weight checkpoint with the
  Kimi-VL text structure (3 layers, hidden size 128, 4 MLA heads) at TP 4 on
  CPU. Each rank builds the model on the meta device and runs `load_weights`,
  as the model runner does. A 250-token prompt, padded to 256 tokens with
  padding slots (-1), and 16 decode steps give logits that pass the three-way
  check against FP32 and BF16 HF references, and the padding slots leave the
  unused last cache block untouched. The second test prefills the same prompt
  in two segmented-prefill steps of 128 tokens, then decodes.
- `test_tiny_e2e.py` (1 test): a tiny checkpoint in the Kimi-VL `config.json`
  layout (with a `vision_config`) through the vLLM offline pipeline
  (`LLM(...)`, TP 4, CPU mode, `enforce_eager=True`): two prompts of 700 and
  200 tokens decoded together (batch 2) in a 1024-token model length, with
  512-token prefill steps and segmented prefill, greedy on-device sampling and
  raw full-vocabulary logits. The logits of the 8 decoded tokens of each
  prompt pass the three-way check against FP32 and BF16 HF references.

Every token of the tiny checkpoint of `test_tiny_model.py` and
`test_tiny_e2e.py` uses all 8 of its routed experts. With random router
weights, a BF16 rounding difference changes the top-k choice of a token when
two experts score almost the same, and the logits of that token then differ
far more than BF16 rounding, in the HF BF16 reference as well. The top-k
choice is checked in `test_components.py` instead, where both routers get the
same input.

### Optional: module tests

This folder has no module tests. The unit tests above run the components on
CPU ranks.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name
`contrib_kimi_vl_src`, so no test needs the repository root on `sys.path` or
the folder installed. `test/kimi_vl_test_utils.py` holds the shared helpers
(the pinned checkpoint, the HF reference loader, the tiny checkpoints and the
CPU harnesses). `test/conftest.py` shuts down the plugin's `MPExecutor` worker
pool when the session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default `prepend` import mode
derives the module name from the file name, so a second folder's files clash
with the first folder's.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Every result in this section comes from one run of this folder at this
revision on one `trn2.48xlarge`, at TP 16 and LNC 1: the unit tests, the
integration test, then the serve command under Usage with the requests
described below.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0.

Checkpoint: [moonshotai/Kimi-VL-A3B-Thinking-2506](https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking-2506)
at revision `aa1730989e7558695b44ee493623e03bd325a994`, the revision that the
tests pin. The integration test read a local snapshot of that revision through
`KIMI_VL_CHECKPOINT_PATH`; the server loaded the same revision by its Hub id
with `--revision` (`Resolving moonshotai/Kimi-VL-A3B-Thinking-2506 at revision
aa1730989e7558695b44ee493623e03bd325a994` in the server log).

The test and the server both ran at LNC 1. In the environment of the run
`NEURON_LOGICAL_NC_CONFIG` was 2, and `"logical_nc_config": 1` overrode it:
the processes log `NEURON_LOGICAL_NC_CONFIG is 2, but
additional_config.logical_nc_config is 1. The LNC degree is 1.` and `The LNC
degree of this process is 1, from additional_config.logical_nc_config.` The
workers log `Compiling at logical NC config 1` and `Neuron HBM: 1.92 GiB used,
10.08 GiB free (trn2, LNC 1)`, with 12.00 GiB of HBM per logical NeuronCore
and 1.92 GiB of model weights per rank, and a KV cache of 114,304 tokens. TP
16 uses 16 of the 128 logical NeuronCores of the instance (16 physical
NeuronCores). No log of the run has an `[lnc1-fallback]` warning.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` on the host CPU of the instance, in the image | 35 passed, 0 failed, 0 skipped (150.48 s) |
| `test_model_accuracy[1-2048]` | TP 16, LNC 1, BF16, batch 1, model length 2,048, prefill steps of 1,024 tokens with segmented prefill (`kv_segment_size_buckets` [1024]), 2 prompts (27 and 24 tokens) × 16 greedy tokens, on-device greedy sampling, `TOL_MAP` K5 0.03, K50 0.05, K1000 0.08, All 0.09 | PASSED (248.958 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, one argmax divergence within 1 BF16 ULP (prompt 2, generated token 13, Δ 0.0000). Aggregate σ-ratio 1.1991 > 1.0 and `agg_bc` FAIL, so neither aggregate criterion holds. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (276.444 s) on the per-prompt two-way check: 2/2 prompts within every `TOL_MAP` bound, no argmax divergence in any row. The aggregate σ-ratio 0.9565 ≤ 1.0 holds as well; `agg_bc` FAIL. `pp_max_linf_1.5x` 2/2 and `pp_max_l2_1.5x` 2/2 (not asserted) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/kimi_vl` (the plugin entry point `kimi_vl_neuron.plugin:register` registers the model; the server log names the module `kimi_vl_neuron.model`) | passed (3/3 prompts): 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server. `/v1/completions` with a 1,467-token prompt (a synthetic ledger of 55 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,467 prompt tokens, 512 completion tokens (1,979 of the 2,048 positions), `finish_reason` `length`, 15.1 s |

The integration test took 526.29 s for both cases, including the graph
compilation and warmup of each case (`init engine` 148.04 s and 176.78 s, of
which 146.59 s and 175.34 s compilation, in the engine logs). The first case
computed the HuggingFace FP32 and BF16 reference logits of both prompts on the
host CPU (33.27 s) into the golden cache (`VLLM_NEURON_GOLDEN_CACHE_DIR`), and
the second case read them from it. The cache key covers the model, the dtype,
the prompts, the 16-token output length and the `golden_variant`
`transformers-deepseek-v3-sdpa-rev-aa1730989e75` (the reference loader and the
pinned revision). The server compiled and warmed up its graphs (1 prefill
bucket of 1,024 tokens and 1 decode bucket of 4 sequences) in 100.62 s, of
which 99.14 s compilation.

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; the logit test is the accuracy check. Its 1,467-token
prompt is longer than the 1,024-token prefill step, so it is the only request
of the run that prefills in more than one step (segmented prefill). The first
60 characters of its greedy completion are
`"◁think▷Okay, let's tackle this problem. The user wants a det"`. Its last 200
characters repeat the depot names `Cusco, Nairobi, Windhoek, Hanoi, Tbilisi`
in a loop (`ignore_eos` is set, so the request always runs to 512 tokens).

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The Sahara is the largest hot desert in the world, …` | PASSED | 0.0123 at token 12 | 0.0262 at token 12 | 0.0265 at token 12 | 0.0235 at token 1 | 0.0000 (none) |
| `[1-2048]` | 2/2, `The human genome contains approximately three billion base pairs of DNA, …` | PASSED | 0.0108 at token 15 | 0.0246 at token 13 | 0.0246 at token 13 | 0.0312 at token 5 | 0.0000 (one divergence, at token 13) |
| `[4-2048]` | 1/2, `The Sahara is the largest hot desert in the world, …` | PASSED | 0.0151 at token 13 | 0.0291 at token 12 | 0.0291 at token 12 | 0.0264 at token 11 | 0.0000 (none) |
| `[4-2048]` | 2/2, `The human genome contains approximately three billion base pairs of DNA, …` | PASSED | 0.0211 at token 5 | 0.0290 at token 5 | 0.0399 at token 5 | 0.0537 at token 5 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token = generated token (0 is the
first). Every generated token of every prompt passed: 16 per prompt in
`[1-2048]` and 64 per prompt (16 in each of 4 batch rows) in `[4-2048]`. In
`[4-2048]` the per-row maxima above are the same in all 4 rows. Before it
compares, the validator removes a constant shift from the logits; the largest
shift was 0.029871 and 0.052170 (prompts 1 and 2) in `[1-2048]`, and 0.022990
and 0.040230 in `[4-2048]`.

**Argmax divergence.** In `[1-2048]`, at generated token 13 of prompt 2, the
Neuron greedy token is not the argmax of the CPU BF16 reference. The log
prints `✓ Acceptable divergence Δ = 0.0000` for that token, with K5 0.0055,
K50 0.0246, K1000 0.0246 and All 0.0246. Δ is the gap between the Neuron
logits of the Neuron greedy token and of the CPU BF16 argmax, so 0.0000 is a
tie in the Neuron logits, within the bound of 1 BF16 ULP. The FP32 greedy
token at that position is id 318 (`' of'` in `' each of which is'`). The log
shows two generate calls for this prompt, so the Neuron greedy sequence left
the FP32 greedy sequence once, and the validator continued along the FP32
sequence after it (teacher forcing). The log does not print the Neuron token
id or the FP32 and CPU BF16 logits of the two candidates. In `[4-2048]` each
prompt took one generate call, and no row diverges.

Both cases passed `result.passed` on the per-prompt two-way check (two-way
validation 2/2 prompts). In `[1-2048]` the aggregate σ-ratio is 1.1991, above
1.0, and `agg_bc` is FAIL, so that case passed on the per-prompt two-way check
alone. In `[4-2048]` the aggregate σ-ratio, 0.9565, is also at most 1.0;
`agg_bc` is FAIL. The test asserts `result.passed` only; the per-prompt FP32
checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both cases but are
not asserted.

Error against the FP32 reference, per prompt (max over the 16 generated
tokens; ratio of the two printed maxima). The log prints these metrics for
batch row 0 only, so the `[4-2048]` rows are row 0:

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0250 | 0.0276 | 1.10x | 0.0527 | 0.0267 | 0.51x |
| `[1-2048]` | 2/2 | 0.0434 | 0.0529 | 1.22x | 0.0656 | 0.0669 | 1.02x |
| `[4-2048]` | 1/2 | 0.0250 | 0.0252 | 1.01x | 0.0527 | 0.0249 | 0.47x |
| `[4-2048]` | 2/2 | 0.0434 | 0.0335 | 0.77x | 0.0656 | 0.0636 | 0.97x |

`pp_max_*_1.5x` holds for a prompt when the Neuron maximum is below 1.5 × the
CPU BF16 maximum, both taken over every batch row and generated token. It is
2/2 for L-inf and for L2 in both cases. The largest ratio above is 1.22x
(prompt 2 of `[1-2048]`, L-inf).

At some decode steps the Neuron error against FP32 is more than 2x the CPU
BF16 error, at tokens where the CPU BF16 error is small. In `[1-2048]`:
prompt 1 at generated tokens 3, 6, 8, 11 and 15 (L-inf 2.05x to 2.85x; the
largest Neuron L-inf there is 0.0220 at token 11, against 0.0097 for CPU
BF16; L2 above 2x at tokens 6, 8, 11 and 15, up to 2.75x), and prompt 2 at
token 10 (L-inf 0.0195 against 0.0072, 2.71x; L2 0.0556 against 0.0257,
2.17x). In row 0 of `[4-2048]`: prompt 1 at tokens 8 and 11 (L-inf 2.25x and
2.60x, L2 2.09x and 2.78x), and prompt 2 at token 15 (L-inf 2.03x). These
tokens stay within every `TOL_MAP` bound and have no argmax divergence. The
first generated token comes from the prefill graph and has the same errors in
both cases (L-inf 0.0134 and 0.0159 for prompts 1 and 2); the later tokens
come from the decode graph of each batch size and differ between the cases.
The per-token checks that the log prints for information are
`pp_tok_linf_1.5x` and `pp_tok_l2_1.5x` 0/2 in both cases. The other checks
that the log prints are `pp_max_linf_2.0x` and `pp_max_l2_2.0x` 2/2,
`pp_tok_linf_2.0x` 0/2 and `pp_static_0.03` 1/2 in both cases;
`pp_tok_l2_2.0x` 0/2 in `[1-2048]` and 1/2 in `[4-2048]`; `pp_static_0.05`
1/2 in `[1-2048]` and 2/2 in `[4-2048]`; and `agg_l2_1.2x`, `agg_l2_1.5x`,
`agg_linf_1.2x` and `agg_linf_1.5x` FAIL in both cases. The test asserts none
of them.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output as a Python string literal.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris, and the capital of the United States is Washington D'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `'  \n    if n <= 0:  \n        return 0  \n    elif n == 1:  \n  '` |

### Exceptions

Not tested or not supported:

- **Image and video input:** the vision encoder and the projector are not
  implemented.
- **Other parallel layouts:** tensor-parallel degrees other than 16 on Neuron
  (TP 4 runs only in the CPU unit tests), LNC 2, more than one node, and
  pipeline and data parallelism are untested.
- **Trn3 and other plugin versions:** untested. The code in this folder has
  run on vLLM Neuron 0.32.0.1.3.0 only. Other Neuron SDK versions are
  untested.
- **Full prefill** (the path with segmented prefill off) on device: the device
  configuration turns segmented prefill on. Only the CPU unit tests run full
  prefill.
- **Prefill in more than one step:** on device, only the long-prompt serve
  smoke prefills in more than one 1,024-token step, and its output is not
  compared with a reference. Every prompt of the logit test fits in one step.
- **Prefix caching:** off in every tested configuration.
- **Context:** the logits are validated for the two single-sentence prompts
  of the integration test (27 and 24 tokens) and their 16 decoded tokens only.
  Logit accuracy at longer prompts is untested, up to the 2,048-token model
  length. The long-prompt serve smoke reaches 1,979 of the 2,048 positions
  (1,467 prompt tokens and 512 generated tokens) and checks only the lengths
  and the finish reason; its completion ends in a loop of five depot names
  (see Results). Model lengths above 2,048 (the checkpoint's
  `max_position_embeddings` is 131,072) are untested.
- **Batch sizes:** the logit test runs batch 1 and batch 4 only. The serve
  smoke sends at most 3 prompts in one request, with `--max-num-seqs 4`.
- **Sampled (non-greedy) on-device sampling and asynchronous scheduling:**
  untested.
- **Quantization and the FP8 KV cache:** not implemented (the factory rejects
  them).
- **Not implemented:** LoRA, speculative decoding and prompt embeddings
  (`forward` rejects `spec_decode_metadata` and `inputs_embeds`).
- **The offline `LLM(...)` example under Usage** was not run as written. The
  integration test builds `LLM(...)` with the same parallelism, length,
  prefill and LNC arguments, but from a local snapshot of the pinned revision,
  with its own registration, the logit arguments (`max_logprobs=-1`,
  `logprobs_mode="raw_logits"`) and one decode batch bucket for each case.
- **Other checkpoints:** checkpoints other than
  `moonshotai/Kimi-VL-A3B-Thinking-2506` at the pinned revision were not run.
- **No dataset evaluation (for example GSM8K) and no latency or throughput
  figures.**
