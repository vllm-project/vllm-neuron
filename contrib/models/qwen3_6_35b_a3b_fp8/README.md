# Qwen3.6-35B-A3B-FP8 (Text)

Serve the text model of
[`Qwen/Qwen3.6-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8)
(architecture `Qwen3_5MoeForConditionalGeneration`) with vLLM on AWS Trainium2
through the `vllm-neuron` plugin. The decoder has 40 layers: 30 Gated DeltaNet
linear-attention layers and 10 gated full-attention layers, each with a
256-expert MoE block (top 8) and a shared expert. The checkpoint stores most
projections in FP8 with 128 x 128 block scales; the model dequantizes them to
BF16 at load time and computes in BF16. The vision tower of the checkpoint is
not implemented: the model takes text in and gives text out. The
implementation is in `src/`, and `src/README.md` describes the architecture,
the kernel paths and the status of each feature.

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
pip install -e contrib/models/qwen3_6_35b_a3b_fp8
```

The install makes `src/` importable as the `qwen3_6_35b_a3b_fp8_neuron`
package and adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Qwen3_5MoeForConditionalGeneration` in every vLLM process.
`vllm serve` and `LLM(...)` then find the architecture with no other setup.

vLLM has its own class for `Qwen3_5MoeForConditionalGeneration`, which takes
image and video input, keeps the linear-attention state in vLLM's hybrid
cache and supports MTP speculative decoding. While this package is installed,
the registration replaces that class for every checkpoint with this
architecture: vLLM serves the checkpoint as a text model, the vision tower
(`model.visual.*`) and the MTP head (`mtp.*`) are not loaded, and prefix
caching and speculative decoding are refused (see `src/README.md`).
`pip uninstall vllm-neuron-contrib-qwen3-6-35b-a3b-fp8` removes the
registration.

The tested configuration is tensor parallelism 16 at LNC 2 on one
`trn2.48xlarge`: 16 logical NeuronCores, which are 32 physical NeuronCores,
with 24 GiB of HBM each. Each rank holds 1 query head, 1 KV head, 1 key head
and 2 value heads of the linear attention, 16 of the 256 experts and the
shared expert: about 4.7 GB of BF16 weights after the FP8 dequantization, and
about 1.9 GiB of linear-attention state for 512 KV blocks. LNC 1 is the
default of vLLM Neuron 0.32.0.1.3.0; the commands set LNC 2 with
`NEURON_LOGICAL_NC_CONFIG=2` and with the top-level `"logical_nc_config": 2`
key of `--additional-config`, because the plugin runs the MoE prefill kernel
(`moe_cte`) at LNC 2 only.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and the Neuron compiler. The integration test uses
the three timeouts below unless they are already set. The tested setup also
set `NEURON_LOGICAL_NC_CONFIG=2` and `VLLM_NEURON_BACKEND=neuron_native` in
the environment:

```bash
export NEURON_LOGICAL_NC_CONFIG=2 VLLM_NEURON_BACKEND=neuron_native \
    VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve Qwen/Qwen3.6-35B-A3B-FP8 \
    --revision c653bba46dfa06e9658dcc0b0dc87fe4685f14a2 \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --num-gpu-blocks-override 512 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --hf-overrides '{"quantization_config": {}}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

`--host 127.0.0.1` keeps the server local to the host; it listens on port
8000. The other flags:

- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the default branch, so
  to serve the weights of the pinned revision after the default branch moves,
  download that revision and pass its local directory as the model.
- `--hf-overrides '{"quantization_config": {}}'` is required. The checkpoint
  config declares the `fp8` method, which vLLM Neuron 0.32.0.1.3.0 does not
  list among its quantization methods, and vLLM stops at start with "fp8
  quantization is currently not supported in neuron". The model finds the FP8
  weights and their scales in the checkpoint tensors and dequantizes them
  itself.
- `--num-gpu-blocks-override 512` sets the KV block count. The model keeps
  one linear-attention state row (about 3.8 MiB on each rank at TP 16) for
  each KV block, and vLLM sizes the KV cache without that state. The model
  refuses a state larger than 8 GiB on a rank.
- `--max-model-len 2048` is the tested model length; the config allows
  262,144 positions, and longer lengths are untested.
- `--max-num-batched-tokens 2048` equals the model length, so every prompt
  prefills in one step. The two bucket lists compile one prefill graph (2048
  tokens) and one decode graph (4 sequences).
- `--no-enable-prefix-caching` is required: a request keeps its
  linear-attention state in the row of its first KV block, so a block cannot
  be shared. `--no-async-scheduling` and `all_greedy` match the integration
  test; with `all_greedy` every request samples greedily.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen3.6-35B-A3B-FP8",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the environment above for the first, compiling run):

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3.6-35B-A3B-FP8",
    revision="c653bba46dfa06e9658dcc0b0dc87fe4685f14a2",
    dtype="bfloat16",
    tensor_parallel_size=16,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    num_gpu_blocks_override=512,
    enable_prefix_caching=False,
    async_scheduling=False,
    hf_overrides={"quantization_config": {}},
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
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
`ModelRegistry.register_model("Qwen3_5MoeForConditionalGeneration",
Qwen36MoeForConditionalGeneration)` before you construct `LLM(...)` (option 1
in [contrib/README.md](../../README.md)). That registration reaches vLLM's
engine-core and worker processes only through the default `fork` start
method; with `VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Working (TP 16, LNC 2)          | Not tested       |

The code in this folder has run on vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken. The Trn2 cell is the
configuration of the integration test and the serve smoke in the validation
report below.

## Example Checkpoints

- <https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8/tree/c653bba46dfa06e9658dcc0b0dc87fe4685f14a2>
  at revision `c653bba46dfa06e9658dcc0b0dc87fe4685f14a2`, the revision that
  the tests and the commands above pin (FP8 e4m3 with 128 x 128 block scales,
  about 37.5 GB in 64,196 tensors, including the vision tower and the MTP
  head). The model card gives the license as Apache 2.0.

Other `Qwen3_5MoeForConditionalGeneration` checkpoints are untested. The
config (`src/config.py`) raises a `ValueError` for a quantization method other
than `fp8` with a 128 x 128 block size and for a `layer_types` list of the
wrong length. The factory (`src/factory.py`) refuses a dtype other than BF16,
tied embeddings, an attention without the output gate, a RoPE type other than
`default`, a head dimension above 512, value heads that are not a multiple of
the key heads, prefix caching, an FP8 KV cache, LoRA, speculative decoding,
pipeline parallelism and a TP size other than 1, 2, 4, 8 or 16. The modules
also refuse a TP size that does not divide the heads, the 256 experts or the
vocabulary.

## Testing

The integration test serves the model through vLLM on Neuron at TP 16 and LNC
2 on one `trn2.48xlarge` and validates its per-token logits against a
HuggingFace reference. It reads the checkpoint from
`QWEN3_6_35B_A3B_FP8_CHECKPOINT_PATH` (a local snapshot of the pinned
revision), or downloads the pinned revision from the Hub (about 37.5 GB).

```bash
QWEN3_6_35B_A3B_FP8_CHECKPOINT_PATH=/path/to/Qwen3.6-35B-A3B-FP8 \
    NEURON_LOGICAL_NC_CONFIG=2 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen3_6_35b_a3b_fp8/test/integration/test_model.py \
    -v -s --timeout=14400 > /tmp/test_output.txt 2>&1
```

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]`: batch 1 and batch 4 (each prompt in all 4
rows) at a 2048-token model length, with the prompts `"The color of the sky
is"` and `"A short summary of the history of the printing press:"`. It decodes
16 greedy tokens per prompt and compares the raw logits over the 248,320
model ids with FP32 and BF16 passes of the transformers
`Qwen3_5MoeForConditionalGeneration` on the host CPU through
`multi_prompt_logit_validation`, with the template's BF16 tolerance map
(top-K bounds 0.03, 0.05, 0.08 and 0.09 for K=5, 50, 1000 and all; argmax
bound 1e-5). It asserts `result.passed`: every prompt passes the two-way
check, or the aggregate σ-ratio is at most 1.0, or the aggregate
Bhattacharyya check passes. The FP8 loader of transformers needs
`accelerate`, which the vLLM Neuron image does not install, so the reference
loader (`load_hf_reference` in `test/qwen36_test_utils.py`) loads the
checkpoint without its quantization config and applies each block scale with
the FP8 dequantization of transformers (`Fp8Dequantize`) in the dtype of each
pass. The FP32 pass of the 35B checkpoint needs about 140 GB of host memory.

The test registers the factory itself, so it needs no `pip install`. vLLM's
engine-core and worker processes inherit that registration only through the
default `fork` start method, so the test stops early when
`VLLM_WORKER_MULTIPROC_METHOD` names another method. Collect one contrib model
folder per pytest invocation, or pass `--import-mode=importlib`. `--timeout`
comes from the `pytest-timeout` plugin.

### Unit tests (CPU mode)

The unit tests need no Neuron hardware and no download. They build random
tiny checkpoints of the architecture (an FP8 one in the layout of the
published checkpoint, and a BF16 one) and carry a copy of the pinned
`text_config`.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen3_6_35b_a3b_fp8/test/unit -v
```

- `test_registration.py` (4 tests): the entry point, `register()`, vLLM's
  view of the factory as a text model that is not hybrid, and the pinned
  revision.
- `test_config.py` (21 tests): the pinned config, the quantization config
  checks, the factory refusals of model and engine settings, and the
  linear-attention state size at TP 16.
- `test_weights.py` (9 tests): the FP8 block dequantization of a shard
  against transformers, the scale check, the FP8 detection, and the mapping
  coverage of the FP8 and BF16 tiny checkpoints at TP 2.
- `test_layers.py` (9 tests): the kernel-order RoPE, the chunked and
  recurrent gated delta rule, the causal convolution and the norms against
  the transformers Qwen3.5-MoE functions.
- `test_tiny_e2e.py` (7 tests): the full vLLM pipeline at TP 2 and LNC 2 on
  the tiny checkpoints (one prompt, a batch of two, the BF16 checkpoint, and
  a three-step chunked prefill, each with decode), checked against HF; the
  engine config with and without `hf_overrides`; and the HF reference path of
  the integration test on the FP8 checkpoint.

`test/_local_src.py` loads `src/` by file location (module name
`contrib_qwen3_6_35b_a3b_fp8_src`), so the tests need neither the repository
root on `sys.path` nor the install. `test/qwen36_test_utils.py` holds the
pinned revision and config and writes the tiny checkpoints, and
`test/conftest.py` shuts down the plugin's `MPExecutor` worker pool at the end
of the session.

### Module tests

This folder has no `test/module/`; the per-component comparisons against HF
are in `test/unit/test_layers.py`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-05)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`NEURON_LOGICAL_NC_CONFIG=2` and `"logical_nc_config": 2`) | 16 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `Qwen/Qwen3.6-35B-A3B-FP8` at the pinned revision
`c653bba46dfa06e9658dcc0b0dc87fe4685f14a2`. The integration test and the
server ran with the environment under Usage and compiled every graph at LNC 2.
The server ran the serve command under Usage after
`pip install --no-deps -e contrib/models/qwen3_6_35b_a3b_fp8`.

vLLM ran with no quantization config (`--hf-overrides`). Each rank read the
FP8 weights of its shard with their block scales and dequantized them to BF16
as it loaded them. After the weights load, each of the 16 ranks uses
4.37 GiB of its 24 GiB of HBM, and the linear-attention state adds
2,064,476,160 bytes (1.92 GiB) on each rank for 512 KV blocks of 32 tokens.
The CPU references load the same checkpoint files and apply the same block
scales to all 30,970 FP8 weights of the text model, once in FP32 and once in
BF16.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native`, on the host CPU | 50 passed, 0 failed, 0 skipped (4 registration, 21 config, 9 weights, 9 layers, 7 tiny end-to-end) |
| `test_model_accuracy[1-2048]` | TP 16, LNC 2, BF16, batch 1, model length 2,048, 512 KV blocks, one 2,048-token prefill bucket, 2 prompts (6 and 11 tokens) × 16 greedy tokens | PASSED in 360.6 s, which includes the CPU reference passes and the graph compile. The per-prompt two-way check passed (2/2 prompts) |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows, one decode bucket of 4) | PASSED in 426.2 s, which includes the graph compile (the CPU references come from the cache). The per-prompt two-way check passed (2/2 prompts) |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each. One request with all 3 prompts at `max_tokens` 16 returned a prefix of each output |
| `vllm serve` long-prompt smoke | The same server, a 1,456-token prompt (a synthetic ledger of 45 trade records and a request for a report), `max_tokens` 512, `temperature` 0, `ignore_eos` | passed: 1,456 prompt tokens, 512 completion tokens (1,968 of the 2,048 positions), `finish_reason` `length`, 16.1 s |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0165 at token 14 | 0.0352 at token 10 | 0.0441 at token 10 | 0.0573 at token 10 | 0.0000 (no divergence) |
| `[1-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0199 at token 3 | 0.0246 at token 3 | 0.0326 at token 9 | 0.0339 at token 9 | 0.0000 (no divergence) |
| `[4-2048]` | 1/2, `The color of the sky is` | PASSED | 0.0165 at token 14 | 0.0352 at token 10 | 0.0441 at token 10 | 0.0573 at token 10 | 0.0000 (no divergence) |
| `[4-2048]` | 2/2, `A short summary of the history of the printing press:` | PASSED | 0.0199 at token 3 | 0.0246 at token 3 | 0.0326 at token 9 | 0.0339 at token 9 | 0.0000 (no divergence) |

Tokens are generated tokens (0 is the first). All 4 batch rows of `[4-2048]`
give the same values as `[1-2048]` (64 tokens per prompt, 4 × 16). Both cases
passed on the per-prompt two-way check, with both prompts within every bound
and no argmax divergence. The aggregate `agg_sigma_ratio` is 0.7063 in both
cases (≤ 1.0, also a pass), `agg_bc` failed in both, and `pp_max_linf_1.5x`
and `pp_max_l2_1.5x` are 2/2 in both. The test asserts only `result.passed`.

Error against the FP32 reference, max over the 16 generated tokens of batch
row 0 (the same values in both cases):

| Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|
| 1/2 | 0.0717 (token 10) | 0.0431 (token 11) | 0.60x | 0.1155 (token 10) | 0.0708 (token 10) | 0.61x |
| 2/2 | 0.0318 (token 9) | 0.0318 (token 2) | 1.00x | 0.0637 (token 3) | 0.0550 (token 3) | 0.86x |

#### Serve smoke

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris, a city renowned for its iconic landmarks such as the'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output, 32 characters) |
| `def fibonacci(n):` | `'\n    if n <= 0:\n        return []\n    elif n == 1:\n        r'` |

The long-prompt completion starts
`"\n\n<think>\nHere's a thinking process:\n\n1.  **Understand User "` and goes
on to group the 45 records by depot. The checkpoint writes the `<think>` block
itself: its chat template opens the assistant turn with `<think>` unless
`enable_thinking` is false, and on a raw prompt the model opens the block
without the template. The FP32 transformers reference of the logit test does
the same after prompt 2, whose 16 reference tokens are
`'\n\n<think>\n\n</think>\n\nThe history of the printing press is a pivotal chapter in'`,
and Neuron gives the same tokens. The serve outputs are not checked against a
reference.

### Model configuration

| Item | Value |
|---|---|
| Implementation | Text decoder and LM head of `Qwen3_5MoeForConditionalGeneration`; FP8 weights dequantized to BF16 at load time |
| Parallelism | TP 16 at LNC 2 on one `trn2.48xlarge` (1 Q head, 1 KV head, 1 key and 2 value heads of the linear attention, and 16 experts per rank) |
| Context length | `--max-model-len 2048`; logits validated up to 27 positions (11 prompt tokens and 16 generated tokens); the long-prompt smoke reaches 1,968 positions |
| Prefill | One step per prompt |
| KV cache | 512 blocks of 32 tokens (`--num-gpu-blocks-override`), one linear-attention state row per block |
| Sampling | Greedy on-device sampling (`all_greedy`) |
| Registration | `pip install -e contrib/models/qwen3_6_35b_a3b_fp8` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |

### Exceptions

- **Text only.** No image or video input: the vision tower is not loaded, and
  the factory does not implement vLLM's multimodal interface. The MTP head is
  not loaded.
- **Device:** TP 16, LNC 2, one `trn2.48xlarge` only, with
  `NEURON_LOGICAL_NC_CONFIG=2` in the environment. Not tested on device: other
  TP sizes (TP 2 runs in the CPU unit tests only), LNC 1, LNC 2 set through
  `"logical_nc_config"` alone, multi-node, Trn3 and vLLM Neuron versions other
  than 0.32.0.1.3.0.
- **Context:** logit accuracy is validated up to 27 positions only. The
  long-prompt smoke reaches 1,968 positions with no reference check; logit
  accuracy at longer contexts under the 2,048-token model length is untested.
  Model lengths above 2,048 are untested; the config allows 262,144 positions.
- **Prefill and caching:** on device each prompt prefills in one step;
  chunked prefill runs only in the CPU tests, and segmented prefill is
  untested. Prefix caching is not supported (the factory refuses it).
- **Quantization:** the FP8 checkpoint is dequantized to BF16 at load time,
  so there is no FP8 compute. Other quantization methods and the FP8 KV cache
  are refused.
- **Not supported:** LoRA, speculative decoding and pipeline parallelism (all
  refused).
- **Untested:** logit-test batch sizes other than 1 and 4, non-greedy
  sampling, asynchronous scheduling, the chat template and
  `/v1/chat/completions`, checkpoints other than `Qwen/Qwen3.6-35B-A3B-FP8` at
  the pinned revision, and the offline `LLM(...)` example as written (the test
  builds the engine with its own registration and a local snapshot).
- **No dataset evaluation (accuracy-benchmark score) and no performance figures.**
