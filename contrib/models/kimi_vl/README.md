# Kimi-VL-A3B-Thinking-2506 (Text)

Serve the text decoder of
[Kimi-VL-A3B-Thinking-2506](https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking-2506)
with vLLM on AWS Trainium2 through the `vllm-neuron` plugin, in BF16 with
tensor parallelism and expert parallelism over the tensor-parallel group.

Kimi-VL is a vision-language model: a MoonViT vision encoder and a projector
in front of a DeepSeek-V3 style mixture-of-experts text decoder. This folder
implements the **text decoder only**: 27 layers, hidden size 2,048, multi-head
latent attention (MLA) with 16 heads and a 576-wide latent KV row, a dense MLP
in layer 0, and in layers 1 to 26 a mixture of experts with 64 routed experts
(6 per token, sigmoid `noaux_tc` router) plus 2 shared experts. The model takes
text prompts only. See [src/README.md](src/README.md) for the architecture,
the kernels and the feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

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
`config.json`, in every vLLM process, so `vllm serve` and `LLM(...)` find it
with no other setup.

vLLM ships its own `KimiVLForConditionalGeneration` (text, image and video).
While this folder is installed, its entry point replaces vLLM's class with the
Neuron text decoder, which does not declare multimodal support, so vLLM serves
the checkpoint as a text model and the vision weights stay unused.
`pip uninstall vllm-neuron-contrib-kimi-vl` removes the replacement.

The checkpoint's tokenizer is remote code (`tokenization_moonshot.py`), so the
commands below pass `--trust-remote-code` (`trust_remote_code=True`).

### Serve with the OpenAI-compatible server

This is the tested configuration: TP 16 at LNC 1 on one `trn2.48xlarge`, a
2048-token model length, prefill in steps of 1024 tokens, up to 4 sequences.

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
- `--revision` pins the checkpoint. `load_weights` downloads the safetensors
  files of the same revision that vLLM uses for the config and tokenizer.
- `"logical_nc_config": 1` runs at LNC 1 (12 GiB of HBM per rank) whatever
  `NEURON_LOGICAL_NC_CONFIG` the environment holds.
- `--tensor-parallel-size 16` gives each rank 1 of the 16 attention heads and
  4 of the 64 routed experts of each MoE layer.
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
        "model": "moonshotai/Kimi-VL-A3B-Thinking-2506",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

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

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("KimiVLForConditionalGeneration", KimiVLForConditionalGeneration)`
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

Tested in the 0.32.0.1.3.0 Neuron Deep Learning Container named under Usage,
with vLLM 0.32.0, transformers 5.17.0, torch 2.13.0 and Python 3.14.

## Example Checkpoints

- <https://huggingface.co/moonshotai/Kimi-VL-A3B-Thinking-2506> at revision
  `aa1730989e7558695b44ee493623e03bd325a994`, the revision the tests pin (MIT
  license). No other checkpoint was run.

The factory rejects a checkpoint with a `q_lora_rank`, a RoPE type other than
`default`, `n_group` or `topk_group` other than 1, a router other than
`noaux_tc` with `sigmoid` scores, an activation other than `silu`,
`attention_bias=True`, a dtype other than bfloat16 or a `quantization_config`,
and an FP8 KV cache (`--kv-cache-dtype`). The TP degree must divide the 16
heads, the 64 routed experts, the MLP sizes and the vocabulary.

## Testing

The device tests read the checkpoint from `KIMI_VL_CHECKPOINT_PATH` (a local
directory), or download the pinned revision from the HuggingFace Hub (about
33 GB). The CPU unit tests need no checkpoint.

### Integration test

The test serves the model through vLLM on Neuron at TP 16 and LNC 1, batch 1
and batch 4 at a 2048-token model length, with segmented prefill in
1024-token steps. Two single-sentence prompts of 27 and 24 tokens are decoded
for 16 tokens each, and the raw logits are compared with a HuggingFace
reference (`multi_prompt_logit_validation`, three-way: FP32 HF, BF16 HF,
Neuron) with the template's BF16 tolerance map. The HF reference is the
`DeepseekV3ForCausalLM` class of transformers with the checkpoint's
`language_model.*` weights, because the checkpoint's remote modeling code does
not import with transformers 5.17.0. The test asserts `result.passed`.

The tokenizer reports 163,842 ids and the model scores 163,840, so the test
packs the vLLM logprobs into rows of 163,840 ids, the width of the HF
reference rows.

```bash
KIMI_VL_CHECKPOINT_PATH=/data/Kimi-VL-A3B-Thinking-2506 \
VLLM_NEURON_BACKEND=neuron_native VLLM_ENGINE_READY_TIMEOUT_S=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    pytest contrib/models/kimi_vl/test/integration/test_model.py \
    -v -s --timeout=14400
```

The test registers the factory itself, so it does not need the `pip install`.
The registration reaches the engine processes through the `fork` start
method; the test stops if `VLLM_WORKER_MULTIPROC_METHOD` selects another one.

### Unit tests

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/kimi_vl/test/unit -v
```

- `test_registration.py`: the plugin entry point and registration, the
  absence of multimodal support, the config parse of the pinned `config.json`,
  the factory and engine checks, the revision of the weight files, and the HF
  reference config.
- `test_loading.py`: the checkpoint mappings of the full-size model at TP 16
  on the meta device against the tensor list of the pinned revision, and
  `load_weights` on a tiny checkpoint at TP 4, every shard against the HF
  layout.
- `test_components.py`: on a tiny checkpoint with the Kimi-VL router (6 of 64
  experts) at TP 4, the router and the MoE block against the HF modules.
- `test_tiny_model.py`: a tiny random-weight checkpoint at TP 4 on CPU ranks,
  full prefill and segmented prefill followed by 16 decode steps, three-way
  against FP32 and BF16 HF references, and the padding-slot cache write.
- `test_tiny_e2e.py`: a tiny checkpoint in the Kimi-VL `config.json` layout
  through the vLLM offline pipeline (`LLM(...)`, TP 4, CPU mode): prompts of
  700 and 200 tokens decoded together with 512-token segmented prefill steps,
  three-way against HF references.

The tiny checkpoints of `test_tiny_model.py` and `test_tiny_e2e.py` route
every token to all 8 routed experts, so a BF16 rounding difference cannot
change the top-k choice; `test_components.py` checks the top-k choice.

### Test layout

This folder has no module tests. The test directories reach the
implementation through `test/_local_src.py`, which loads `src/` by file
location under the module name `contrib_kimi_vl_src`, so no test needs the
repository root on `sys.path` or the folder installed.
`test/kimi_vl_test_utils.py` holds the shared helpers (the pinned checkpoint,
the HF reference loader, the tiny checkpoints and the CPU harnesses), and
`test/conftest.py` shuts down the plugin's `MPExecutor` worker pool when the
session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default import mode derives the
module name from the file name.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 1 (`"logical_nc_config": 1`) | 16 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

The image also has `nki` 0.8.0+44686950052.g5b291982 and
`libtorch-neuronx-lite` 2.13.0.1.0.4452+284c23a0. The checkpoint is
`moonshotai/Kimi-VL-A3B-Thinking-2506` at revision
`aa1730989e7558695b44ee493623e03bd325a994`, as a local snapshot for the
integration test and by Hub id with `--revision` for the server.

`NEURON_LOGICAL_NC_CONFIG` was 2 in the environment, and
`"logical_nc_config": 1` overrode it: the workers log
`Compiling at logical NC config 1` and
`Neuron HBM: 1.92 GiB used, 10.08 GiB free (trn2, LNC 1)` (the model weights
of one rank), and the KV cache holds 114,304 tokens. TP 16 uses 16 of the 128
logical NeuronCores of the instance. No log of the run has an
`[lnc1-fallback]` warning.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native` | 35 passed, 0 failed, 0 skipped (150.48 s) |
| `test_model_accuracy[1-2048]` | TP 16, LNC 1, batch 1, model length 2,048, 1,024-token segmented prefill steps, 2 prompts × 16 greedy tokens | PASSED (248.958 s) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (276.444 s) |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/kimi_vl` | passed (3/3 prompts), 32 completion tokens each; one request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,467-token prompt, `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,467 prompt tokens, 512 completion tokens, `finish_reason` `length`, 15.1 s |

Graph compilation took 146.59 s and 175.34 s in the two test cases and
99.14 s in the server. The HF FP32 and BF16 references took 33.27 s on the
host CPU in the first case and were read from the golden cache in the second.

The long-prompt smoke is the only request of the run that prefills in more
than one step. It checks the lengths and the finish reason only. Its greedy
completion starts `"◁think▷Okay, let's tackle this problem. The user wants a det"`
and, with `ignore_eos`, ends repeating depot names from the prompt.

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The Sahara is the largest hot desert in the world, …` | PASSED | 0.0123 at token 12 | 0.0262 at token 12 | 0.0265 at token 12 | 0.0235 at token 1 | 0.0000 (none) |
| `[1-2048]` | 2/2, `The human genome contains approximately three billion base pairs of DNA, …` | PASSED | 0.0108 at token 15 | 0.0246 at token 13 | 0.0246 at token 13 | 0.0312 at token 5 | 0.0000 (one divergence, at token 13) |
| `[4-2048]` | 1/2, `The Sahara is the largest hot desert in the world, …` | PASSED | 0.0151 at token 13 | 0.0291 at token 12 | 0.0291 at token 12 | 0.0264 at token 11 | 0.0000 (none) |
| `[4-2048]` | 2/2, `The human genome contains approximately three billion base pairs of DNA, …` | PASSED | 0.0211 at token 5 | 0.0290 at token 5 | 0.0399 at token 5 | 0.0537 at token 5 | 0.0000 (none) |

Neuron against the CPU BF16 reference; token is the generated token (0 is the
first). In `[4-2048]` the maxima are the same in all 4 rows. The one argmax
divergence (`[1-2048]`, prompt 2, token 13) is a tie in the Neuron logits
(Δ 0.0000), within 1 BF16 ULP; the validator continues along the FP32
sequence after it.

Both cases pass `result.passed` on the per-prompt two-way check. `[1-2048]`
does not pass the aggregate check (σ-ratio 1.1991 > 1.0, `agg_bc` FAIL);
`[4-2048]` also passes it (σ-ratio 0.9565 ≤ 1.0).

Error against the FP32 reference, max over the 16 generated tokens (batch row
0 for `[4-2048]`):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2 | 0.0250 | 0.0276 | 1.10x | 0.0527 | 0.0267 | 0.51x |
| `[1-2048]` | 2/2 | 0.0434 | 0.0529 | 1.22x | 0.0656 | 0.0669 | 1.02x |
| `[4-2048]` | 1/2 | 0.0250 | 0.0252 | 1.01x | 0.0527 | 0.0249 | 0.47x |
| `[4-2048]` | 2/2 | 0.0434 | 0.0335 | 0.77x | 0.0656 | 0.0636 | 0.97x |

`pp_max_linf_1.5x` and `pp_max_l2_1.5x` are 2/2 in both cases (not asserted).
At a few decode tokens where the CPU BF16 error is small, the Neuron error
against FP32 is more than 2x the CPU BF16 error (up to 2.85x; for example
L-inf 0.0195 against 0.0072 at token 10 of prompt 2 in `[1-2048]`). Those
tokens are within every `TOL_MAP` bound.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt;
first 60 characters of each output.

| Prompt | Output |
|---|---|
| `The capital of France is` | `' Paris, and the capital of the United States is Washington D'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16'` (the whole output) |
| `def fibonacci(n):` | `'  \n    if n <= 0:  \n        return 0  \n    elif n == 1:  \n  '` |

### Exceptions

- **Image and video input:** not implemented (no vision encoder or projector).
- **Parallel layouts:** only TP 16 at LNC 1 on one node ran on device (TP 4
  runs in the CPU unit tests). LNC 2, multiple nodes, and pipeline and data
  parallelism are untested.
- **Context:** logits are validated only for the two short prompts and their
  16 decoded tokens, each prompt within one prefill step. On device,
  multi-step prefill ran only in the long-prompt serve smoke, which is not
  compared with a reference, and full prefill (segmented prefill off) runs
  only in the CPU unit tests. Model lengths above 2,048 (the checkpoint's
  `max_position_embeddings` is 131,072) are untested.
- **Untested features:** prefix caching, sampled (non-greedy) on-device
  sampling, asynchronous scheduling, and batch sizes other than 1 and 4 in
  the logit test.
- **Not implemented:** quantization, the FP8 KV cache, LoRA, speculative
  decoding and prompt embeddings (`forward` rejects `spec_decode_metadata`
  and `inputs_embeds`).
- **Offline example:** the `LLM(...)` example under Usage was not run as
  written. The integration test uses the same parallelism, length, prefill
  and LNC arguments with its own registration and logit arguments.
- **Versions:** Trn3, other Neuron SDK versions and other plugin versions are
  untested.
- **No dataset evaluation and no latency or throughput figures.**
