# Contrib Model: MiMo-V2 (XiaomiMiMo/MiMo-V2.5, text decoder)

Serve the text decoder of [MiMo-V2.5](https://huggingface.co/XiaomiMiMo/MiMo-V2.5)
(architecture `MiMoV2ForCausalLM`, `model_type: mimo_v2`) with vLLM on AWS
Trainium2 through the `vllm-neuron` plugin. It is a sparse mixture-of-experts
decoder with 308.8B text parameters: 48 layers, hidden size 4096, and hybrid
attention with 64 query heads in every layer. 9 full-attention layers have 4
KV heads and 39 sliding-window layers (a 128-token window with a learned sink
logit per head) have 8. The Q/K head dimension is 192 with RoPE on its first
64 dimensions, and the V head dimension is 128. Layer 0 has a dense MLP; the
other 47 layers have 256 routed experts (top 8, sigmoid router with a
selection-only correction bias). The model dequantizes the block-scaled FP8
checkpoint weights to BF16 at load time and runs with tensor parallelism on
one `trn2.48xlarge`. [src/README.md](src/README.md) describes the
architecture, the parallel layout and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

The checkpoint is released under the MIT license (`license: mit` on the model
card). The code in this folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/mimo_v2_5_pro
```

The install adds a `vllm.general_plugins` entry point (`mimo_v2_5_pro_neuron`,
in `src/plugin.py`) that registers `MiMoV2ForCausalLM` in every vLLM process,
so `vllm serve` and `LLM(...)` find it with no other setup.

vLLM 0.32.0 has its own `MiMoV2ForCausalLM` class (and resolves a MiMo-V2
config with a `vision_config` as `MiMoV2OmniForCausalLM`); while this package
is installed, its entry point maps `MiMoV2ForCausalLM` to the Neuron class of
this folder instead. That class serves the text decoder in BF16: it does not
load the vision tower, the audio encoder or the multi-token-prediction
layers, and it supports neither speculative decoding, prefix caching nor
chunked prefill.

### Serve with the OpenAI-compatible server

This is the command of the serve smoke in the validation report: TP 64 at
LNC 2 (all 64 logical NeuronCores of one `trn2.48xlarge`), a 2048-token model
length and up to 4 sequences. The first start compiles the 48-layer graphs,
so raise the default timeouts:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=14400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
export VLLM_NEURON_BARRIER_TIMEOUT=14400

vllm serve XiaomiMiMo/MiMo-V2.5 \
    --revision e810e497e21470fcaa726f403ecbf2c369cddb13 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 64 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --hf-overrides '{"quantization_config": {}, "vision_config": null, "audio_config": null}' \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

Model-specific arguments:

- `"logical_nc_config": 2` sets LNC 2 (the 0.32.0.1.3.0 default is LNC 1). A
  rank holds about 10 GB of BF16 weights: in the validation run each rank had
  9.39 GiB of its 24 GiB of HBM in use after the weight load. LNC 1 gives a
  rank 12 GiB and is untested.
- `--tensor-parallel-size 64` gives each rank one of the 64 query heads, a
  replica of one KV head, and 4 complete experts of the 256 in each MoE layer.
- `--trust-remote-code` loads the `MiMoV2Config` class of the checkpoint;
  vLLM has no config class for `mimo_v2`.
- `--hf-overrides` hides three parts of the config from vLLM. Without the
  quantization config, vLLM does not try to serve the FP8 weights; the model
  dequantizes them itself. Without the vision and audio configs, vLLM keeps
  the `MiMoV2ForCausalLM` architecture of this folder instead of
  `MiMoV2OmniForCausalLM`.
- `--no-enable-prefix-caching` and `--max-num-batched-tokens 2048` (equal to
  the model length) are required: the prefill attends to the tokens of one
  step only, so the factory rejects prefix caching and chunked prefill.
- `"all_greedy": true` makes every request greedy. The two bucket lists
  compile one 2048-token prefill graph and one 4-sequence decode graph.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "XiaomiMiMo/MiMo-V2.5",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model (set
the four timeouts above for the first, compiling run). This example was not
run as written: the `[4-2048]` integration case builds an `LLM(...)` with the
same parallelism, length, batch, LNC and sampling arguments, from a local
snapshot and with the logit arguments.

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="XiaomiMiMo/MiMo-V2.5",
    revision="e810e497e21470fcaa726f403ecbf2c369cddb13",
    trust_remote_code=True,
    tensor_parallel_size=64,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    hf_overrides={"quantization_config": {}, "vision_config": None, "audio_config": None},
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

Without the install, register the factory with
`ModelRegistry.register_model("MiMoV2ForCausalLM", <factory class>)` before
you build `LLM(...)` (option 1 in [contrib/README.md](../../README.md)), as
the integration test does. That registration reaches the engine-core and
worker processes only through the default `fork` start method, so use the
package install for `spawn` and for `vllm serve`. To iterate without Neuron
hardware, set `VLLM_NEURON_CPU_MODE=1`; see
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md)
for the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested | Not tested |
| Trn2                   | Working (TP 64, LNC 2) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/XiaomiMiMo/MiMo-V2.5> at revision
  `e810e497e21470fcaa726f403ecbf2c369cddb13`, which the tests and the commands
  above pin. Its text decoder has 308.8B parameters: 312 GB of FP8 weights
  with [128, 128] block scales, 617.6 GB once dequantized to BF16. The model
  reads only the text tensors; the vision tower, the audio encoder and the
  multi-token-prediction layers of the checkpoint stay unread.

Untested checkpoints of the same architecture (`MiMoV2ForCausalLM`):

- [XiaomiMiMo/MiMo-V2.5-Pro](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro):
  70 layers, hidden size 6144, 128 query heads and 384 experts: 1.02T
  parameters, about 2.0 TB in BF16, more than the 1.5 TiB of HBM of one
  trn2.48xlarge.
- [XiaomiMiMo/MiMo-V2.6-Flash-RL](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL):
  the 48-layer geometry of MiMo-V2.5, with the routed experts stored as
  MXFP4 (`store_dtype` `mxfp4` in its `quantization_config`), a format that
  `src/weights.py` does not implement.
- [XiaomiMiMo/MiMo-V2.6-Pro-RL](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL):
  the 70-layer, 384-expert geometry of MiMo-V2.5-Pro (too large for one
  trn2.48xlarge in BF16), with MXFP4 routed experts.
- The other `MiMoV2ForCausalLM` checkpoints.

The config (`src/config.py`) and the factory (`src/factory.py`) refuse a dtype
other than bfloat16; a router other than `sigmoid` with `noaux_tc`, one group
and normalized top-k weights; an activation other than SiLU; attention bias;
tied embeddings; split q/k/v projections (`attention_projection_layout`
other than `fused_qkv`); a RoPE type other than the default; a TP size that
does not divide the heads, the experts, the dense MLP and the vocabulary, or
that gives the full-attention and the sliding-window layers a different KV
head count per rank (TP 8, 16, 32 and 64 are accepted); prefix caching; a
`max_num_batched_tokens` below the model length; `inputs_embeds`; and
speculative decoding.

## Testing

The integration test serves the model at TP 64 and LNC 2 on one
`trn2.48xlarge` and validates its per-token logits against a HuggingFace
reference. It reads the checkpoint from `MIMO_V2_5_CHECKPOINT_DIR` (a local
copy of the pinned revision), or downloads the text weights of the pinned
revision (about 314 GB):

```bash
MIMO_V2_5_CHECKPOINT_DIR=/path/to/MiMo-V2.5 \
NEURON_LOGICAL_NC_CONFIG=2 \
    pytest contrib/models/mimo_v2_5_pro/test/integration/test_model.py \
    -v -s --timeout=36000 > /tmp/test_output.txt 2>&1
```

It has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1, and batch 4 with each prompt in all 4
rows), in the configuration of the serve example with `max_num_seqs` equal to
the batch size. Each case runs three prompts: `"The color of the sky is"` (6
tokens), `"A short summary of the history of the printing press:"` (11
tokens), and a log of tide-gauge readings (1,991 tokens; the test asserts
1,900 to 2,000) that crosses the 128-token window of the sliding-window
layers.

The test compares the raw logits of 16 greedy tokens per prompt three ways
(FP32 HF, BF16 HF and Neuron, `multi_prompt_logit_validation`) with the
template's BF16 tolerance map: top-K bounds 0.03 (K=5), 0.05 (K=50), 0.08
(K=1000) and 0.09 (all), each with an atol of 1e-5. It asserts
`result.passed`: every prompt within the two-way and argmax bounds, or the
aggregate σ-ratio at most 1.0, or the aggregate Bhattacharyya check passes.
It also asserts `pp_max_linf_1.5x` and `pp_max_l2_1.5x` for every prompt: the
largest L-inf and L2 errors of the Neuron logits against FP32 are below 1.5
times those of the CPU BF16 reference for the same prompt.

The reference is built by `load_hf_reference` in `test/mimo_v2_test_utils.py`
and does not use `src/`. It runs the remote-code `MiMoV2DecoderLayer`,
`MiMoV2RMSNorm` and `MiMoV2RotaryEmbedding` modules of the checkpoint with
eager attention, in FP32 and in BF16. The remote-code `MiMoV2Model.forward`
stops with transformers 5.17.0
(`TypeError: create_causal_mask() got an unexpected keyword argument
'input_embeds'`), so the reference gives each layer an explicit causal and
sliding-window mask. The loader changes the fused qkv weights from the 4 row
chunks of the checkpoint to the [Q | K | V] layout of the remote code and
dequantizes each FP8 weight with its block scale; the routed experts keep
their FP8 values and dequantize at each call, so the host needs about 330 GB
of memory. The first run computes the reference on the host CPU and caches it
in `VLLM_NEURON_GOLDEN_CACHE_DIR`. The test packs the logits of all 152,576
ids (`tokenizer.vocab_size` is 151,643) with `full_vocab_generate_fn`
instead of `create_offline_vllm_generate_fn`.

The test registers the factory itself, so it needs no `pip install`. It stops
early when `VLLM_WORKER_MULTIPROC_METHOD` is set to anything but `fork`, and
sets the four timeouts of the serve example unless they are already set.
Collect one contrib model folder per pytest invocation (each has a
`test_model.py`), or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

No Neuron hardware and no checkpoint weights. Some tests read the pinned
`config.json`, `model.safetensors.index.json` and the two remote-code files
(about 7 MB) from `MIMO_V2_5_CHECKPOINT_DIR`, or download only these files:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/mimo_v2_5_pro/test/unit/ -v --timeout=1800
```

`test_config_and_registration.py` (18 tests) covers the registration
contract and the entry point, the config of the pinned checkpoint, the
accepted TP sizes, the configs and scheduler settings that the factory
rejects, the qkv chunk count of the weight index and the pinned revision.
`test_checkpoint_layout.py` (4 tests) checks the TP 64 weight mapping of all
64 ranks on the meta device (every text tensor of the pinned index loads on
some rank), the fused qkv layout of the checkpoint, and that the reference
loader maps every reference parameter. `test_components.py` (10 tests) writes
a 4-layer random-weight checkpoint in the real format and checks at TP 4 the
rank shards of the loaders, the KV-cache write of a padding slot (-1), and
the attention (a full-attention and a sliding-window layer, prefill and
decode), the dense MLP, the MoE block and the router against the remote-code
modules. `test_tiny_model.py` (2 tests) serves that checkpoint through
`LLM()` at TP 4 and validates 8 greedy tokens of two prompts three ways, with
on-device and with host sampling. Its fixture sets
`NEURON_LOGICAL_NC_CONFIG=2`, so the prefill MoE runs the NKI `moe_cte`
kernel in the simulator on every host; the tiny hidden size (512) is a
multiple of the 512-column tile of that kernel. The tests load `src/` through
`test/_local_src.py` (module name `contrib_mimo_v2_5_pro_src`), so the folder
works when copied into an application.

### Optional: module tests

This folder has no `test/module/` directory. The component checks against
the remote code run in CPU mode in `test/unit/`.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-04)

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34, Python 3.14.6) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 64 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0+cpu | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `XiaomiMiMo/MiMo-V2.5` at the pinned revision
`e810e497e21470fcaa726f403ecbf2c369cddb13`. TP 64 at LNC 2 uses all 64
logical NeuronCores of the instance; each rank had 9.39 GiB of its 24 GiB of
HBM in use after the weight load.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native`, no Neuron device | 34 passed, 0 failed, 0 skipped |
| `test_model_accuracy[1-2048]` | TP 64, LNC 2, BF16, batch 1, model length 2,048, prompts of 6, 11 and 1,991 tokens × 16 greedy tokens, each prompt prefilled in one step | PASSED (1,094.5 s) on the aggregate σ-ratio 0.7629 ≤ 1.0, with `pp_max_linf_1.5x` and `pp_max_l2_1.5x` 3/3; two-way validation 0/3 prompts |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | PASSED (1,089.2 s) on the aggregate σ-ratio 0.8190 ≤ 1.0, with `pp_max_linf_1.5x` and `pp_max_l2_1.5x` 3/3; two-way validation 0/3 prompts |
| `vllm serve` smoke | The serve command under Usage, after `pip install --no-deps -e contrib/models/mimo_v2_5_pro`; `/v1/completions`, `temperature` 0, `max_tokens` 32, one request per prompt | passed (3/3 prompts), 32 completion tokens each |
| `vllm serve` long-prompt smoke | The same server, a 1,851-token prompt (a synthetic ledger of 59 trade records and a request for a report), `max_tokens` 128, `temperature` 0, `ignore_eos` | passed: 1,851 prompt tokens, 128 completion tokens (1,979 of the 2,048 positions), `finish_reason` `length` |

#### Logit validation

| Case | Prompt | Overall Status | Max K5 (≤ 0.03) | Max K50 (≤ 0.05) | Max K1000 (≤ 0.08) | Max All (≤ 0.09) | Argmax divergence (≤ 1 ULP) |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3, `The color of the sky is` | FAILED | 0.0413 (> 0.03) at token 13 | 0.0486 at token 1 | 0.0607 at token 1 | 0.0916 (> 0.09) at token 1 | 0.0000 |
| `[1-2048]` | 2/3, `A short summary of the history of the printing press:` | FAILED | 0.0598 (> 0.03) at token 9 | 0.1401 (> 0.05) at token 0 | 0.1401 (> 0.08) at token 0 | 0.1322 (> 0.09) at token 0 | 0.0000 |
| `[1-2048]` | 3/3, 1,991-token tide-gauge log | FAILED | 0.0755 (> 0.03) at token 13 | 0.1175 (> 0.05) at token 5 | 0.1311 (> 0.08) at token 11 | 0.1603 (> 0.09) at token 5 | 1.0680 (> 1 ULP) at token 0 |
| `[4-2048]` | 1/3 | FAILED | 0.0462 (> 0.03) at token 13 (row 3) | 0.0514 (> 0.05) at token 13 (row 3) | 0.0612 at token 1 (row 3) | 0.1000 (> 0.09) at token 1 (row 2) | 0.0000 |
| `[4-2048]` | 2/3 | FAILED | 0.0619 (> 0.03) at token 9 (row 0) | 0.1401 (> 0.05) at token 0 (all rows) | 0.1401 (> 0.08) at token 0 (all rows) | 0.1322 (> 0.09) at token 0 (all rows) | 0.0000 |
| `[4-2048]` | 3/3 | FAILED | 0.0741 (> 0.03) at token 11 (row 3) | 0.1346 (> 0.05) at token 5 (row 1) | 0.1361 (> 0.08) at token 11 (row 3) | 0.1715 (> 0.09) at token 7 (row 0) | 1.0680 (> 1 ULP) at token 0 (all rows) |

Neuron against the CPU BF16 reference; token is the generated token (0 is the
first), and the `[4-2048]` maxima are taken over the 4 rows. Both cases passed
on the aggregate σ-ratio of `multi_prompt_logit_validation` (0.7629 and
0.8190, against 1.0), and both meet the asserted per-prompt checks
`pp_max_linf_1.5x` and `pp_max_l2_1.5x` (3/3). Neither passed on the
per-prompt two-way check (0/3 prompts within the bounds) or on `agg_bc` (FAIL
in both).

In both cases the 16 tokens that Neuron generated for each prompt and row are
the greedy tokens of the FP32 reference (`multi_prompt_logit_validation` ran
one generation per prompt; it generates again from the first token that
differs from FP32). The argmax divergence at generated token 0 of prompt 3 is
therefore against the CPU BF16 reference, whose argmax there is another
token; the Neuron logits of the two tokens are 1.0680 apart. At that token the
Neuron error against FP32 is 0.0931 (L-inf) and 0.0765 (L2), against 0.0856
and 0.0803 for CPU BF16 (`[1-2048]`).

Error against the FP32 reference, max over the 16 generated tokens (the
`[4-2048]` rows are batch row 0; the asserted checks take the max over all 4
rows):

| Case | Prompt | CPU BF16 L-inf | Neuron L-inf | Neuron / CPU BF16 | CPU BF16 L2 | Neuron L2 | Neuron / CPU BF16 |
|---|---|---|---|---|---|---|---|
| `[1-2048]` | 1/3 | 0.0990 | 0.0452 | 0.46x | 0.0864 | 0.0493 | 0.57x |
| `[1-2048]` | 2/3 | 0.0774 | 0.1156 | 1.49x | 0.0719 | 0.0713 | 0.99x |
| `[1-2048]` | 3/3 | 0.1551 | 0.1304 | 0.84x | 0.1413 | 0.1214 | 0.86x |
| `[4-2048]` | 1/3 | 0.0990 | 0.0584 | 0.59x | 0.0864 | 0.0647 | 0.75x |
| `[4-2048]` | 2/3 | 0.0774 | 0.1156 | 1.49x | 0.0719 | 0.0712 | 0.99x |
| `[4-2048]` | 3/3 | 0.1551 | 0.1926 | 1.24x | 0.1413 | 0.1860 | 1.32x |

Prompt 2 has the smallest margin: its Neuron L-inf maximum (0.1156, at
generated token 0) is 1.49 times the CPU BF16 maximum (0.0774), against the
1.5 of `pp_max_linf_1.5x`.

#### Serve smoke

`/v1/completions`, `temperature` 0, `max_tokens` 32; the first 60 characters
of each output as a Python string literal.

| Prompt | Output (first 60 characters) |
|---|---|
| `The capital of France is` | `' Paris. It is located in the north-central part of the count'` |
| `1, 2, 3, 4, 5,` | `' 6, 7, 8, 9, 10, 11, 12, 13, 14,'` (the whole output) |
| `def fibonacci(n):` | `' \n    if n <= 0: \n        return 0 \n    elif n == 1: \n      '` |

The long-prompt smoke checks the prompt length, the completion length and the
finish reason only; its completion starts with
`' Here is a detailed report summarizing the ledger, depot by '`.

### Exceptions

- **Not tested on device:** other TP sizes (TP 4 runs on CPU only), LNC 1,
  more than one node, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- **Context and batch:** logits are validated up to a 1,991-token prompt at
  batch 1 and 4 and a 2,048-token model length; the long-prompt serve smoke
  reaches 1,979 positions with no reference comparison. Longer contexts are
  untested (the config allows 1,048,576).
- **Not implemented:** image, video and audio input (the vision tower and the
  audio encoder are not loaded), the multi-token-prediction layers, and the
  FP8 KV cache (the KV cache is BF16).
- **Not supported:** prefix caching, chunked and segmented prefill,
  speculative decoding and `inputs_embeds` (all rejected), quantized serving,
  and LoRA.
- **Not tested:** non-greedy sampling, asynchronous scheduling and the chat
  endpoint.
- **No dataset evaluation and no performance figures.** The serve outputs are
  not compared with a reference.
- **Not run:** `XiaomiMiMo/MiMo-V2.5-Pro`, `XiaomiMiMo/MiMo-V2.6-Flash-RL`,
  `XiaomiMiMo/MiMo-V2.6-Pro-RL` and the other `MiMoV2ForCausalLM`
  checkpoints, and the `LLM(...)` example as written (the integration test
  uses the same parallelism, length and LNC).
