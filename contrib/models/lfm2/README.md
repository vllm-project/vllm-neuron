# Contrib Model: LFM2-1.2B (Text)

[LFM2-1.2B](https://huggingface.co/LiquidAI/LFM2-1.2B) is a 1.2B parameter
hybrid decoder-only model (`Lfm2ForCausalLM`): 16 layers, of which 10 are
gated short-convolution layers (a depthwise causal convolution with 3 taps)
and 6 are grouped-query attention layers (layers 2, 5, 8, 10, 12 and 14, 32
query heads and 8 KV heads of size 64, per-head QK RMSNorm, default RoPE with
theta 1,000,000), hidden size 2,048, a SwiGLU MLP of width 8,192, RMSNorm,
and a 65,536-entry vocabulary with the LM head tied to the token embeddings.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. See [src/README.md](src/README.md)
for the architecture, the kernels and the feature status.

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
pip install -e contrib/models/lfm2
```

The install adds a `vllm.general_plugins` entry point that registers
`Lfm2ForCausalLM` in every vLLM process (front end, engine core and each
Neuron worker), so `vllm serve` and `LLM(...)` find it with no other setup.
vLLM ships its own `Lfm2ForCausalLM`; the install replaces vLLM's class for
that architecture while the folder is installed, and
`pip uninstall vllm-neuron-contrib-lfm2` removes the replacement. Against
vLLM's class, this implementation serves BF16 checkpoints only, refuses
`conv_bias=True`, a RoPE type other than `default` and quantized checkpoints,
keeps the conv state in a paged per-token cache that shares the block table
of the attention KV cache, and refuses prefix caching and multi-step prefill
unless segmented prefill is on (see Example Checkpoints).

### Serve with the OpenAI-compatible server

The configuration of the tests: TP 2 at LNC 1 on one `trn2.48xlarge` (2 of
its 128 logical NeuronCores), a 2048-token model length, up to 4 sequences.

```bash
VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
vllm serve LiquidAI/LFM2-1.2B \
    --host 127.0.0.1 \
    --port 8000 \
    --revision 40f3da0d0164913923aee9462c23077868b816a3 \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --block-size 32 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--host 127.0.0.1` keeps the server on the local machine.
- `--revision` pins the config and the tokenizer that vLLM reads. The plugin's
  checkpoint loader (`vllm_neuron/utils/checkpoints.py`) downloads the
  safetensors files of a Hub id from its default branch. For an exact pin of
  the weights as well, download the revision first and pass its directory as
  the model, for example the directory that
  `huggingface_hub.snapshot_download("LiquidAI/LFM2-1.2B", revision="40f3da0d0164913923aee9462c23077868b816a3")`
  returns.
- `--tensor-parallel-size 2` with `"logical_nc_config": 1`: each rank holds
  16 of the 32 query heads, 4 of the 8 KV heads, 1,024 of the 2,048 conv
  channels, 4,096 MLP columns and 32,768 LM head rows. At LNC 1 a
  `trn2.48xlarge` has 128 logical NeuronCores, and TP 2 uses 2 of them (2
  physical NeuronCores, 12 GiB of HBM per rank); the BF16 weights of one rank
  take about 1.3 GB. LNC 1 is the default of vLLM Neuron 0.32.0.1.3.0; the key
  sets it explicitly, because a Kubernetes Neuron device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-model-len 2048` is far below the 128,000 positions of the config, so
  `VLLM_ALLOW_LONG_MAX_MODEL_LEN` is not needed. The logit test checks short
  prompts only; longer prompts are untested for accuracy (see Exceptions).
  Model lengths other than 2048 are untested.
- `--max-num-batched-tokens` equals the model length, so every prompt is
  prefilled in one step and segmented prefill stays off. The factory refuses a
  smaller `--max-num-batched-tokens` without `kv_segment_size_buckets`,
  because a prefill step without segmented prefill does not attend to the
  tokens of the earlier steps.
- `--no-enable-prefix-caching` is required in this configuration: the factory
  refuses prefix caching without segmented prefill.
- `--block-size 32` is the block size of the attention KV cache and of the
  conv state cache, which share one block table.
- `num_batched_tokens_buckets` and `num_seqs_buckets` compile one prefill
  graph (2048 tokens; shorter prompts are padded to it) and one decode graph
  (batch 4). Prefill is sequence-parallel, so the prefill bucket must be a
  multiple of the TP degree.
- `all_greedy` selects greedy on-device sampling, which the tests use.
  Sampled decoding (temperature above 0) is not validated.
- **Startup time.** The first start compiles the Neuron graphs. vLLM waits
  `VLLM_ENGINE_READY_TIMEOUT_S` seconds (600 by default) for the engine core
  to start, and the Neuron backend gives one graph compile
  `NEURON_LIBTORCH_COMPILATION_TIMEOUT` seconds (600 by default). The command
  raises them to 7200 and 2400 for a cold compile.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "LiquidAI/LFM2-1.2B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With this folder installed (pip install -e contrib/models/lfm2), the
# plugin entry point registers Lfm2ForCausalLM in every vLLM process.
llm = LLM(
    model="LiquidAI/LFM2-1.2B",
    revision="40f3da0d0164913923aee9462c23077868b816a3",
    dtype="bfloat16",
    tensor_parallel_size=2,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    block_size=32,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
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

Without the install, copy `src/` into your application as a package and
register the factory before you construct `LLM(...)`:
`ModelRegistry.register_model("Lfm2ForCausalLM", Lfm2ForCausalLM)`
(option 1 in [contrib/README.md](../../README.md), "How do I register a
custom model with vLLM?"). That registration reaches vLLM's engine-core and
worker processes only through the default `fork` start method; with
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). `vllm_neuron/envs.py`
lists the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Device results pending (TP 2, LNC 1) | Not tested |

The software is the 0.32.0.1.3.0 Neuron Deep Learning Container named under
Usage, as shipped: vLLM 0.32.0, vLLM Neuron 0.32.0.1.3.0, transformers 5.17.0,
torch 2.13.0, Python 3.14. The
code in this folder has run on 0.32.0.1.3.0 only. Everything outside the
tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/LiquidAI/LFM2-1.2B> at revision
  `40f3da0d0164913923aee9462c23077868b816a3`, the revision the tests pin.

**License.** The checkpoint is published under the LFM Open License v1.0
(`license: other`, `license_name: lfm1.0` on the Hub; the `LICENSE` file of
the repository), not under Apache 2.0. Read its terms, including its
commercial-use conditions, before you use the weights. The code in this
folder is Apache 2.0.

Other `Lfm2ForCausalLM` checkpoints were not run. The factory refuses a
checkpoint with a dtype other than bfloat16, a `quantization_config`, a
`neuron_config` quantization other than `bf16`, `conv_bias=True`, a RoPE type
other than `default`, or a layer type other than `conv` and
`full_attention`. It also refuses a KV cache dtype other than BF16, and a
`--max-num-batched-tokens` below `--max-model-len` or prefix caching while
segmented prefill (`kv_segment_size_buckets`) is off. The model refuses a
tensor-parallel degree that does not divide the 32 query heads, the 2,048
conv channels, the 8,192 MLP columns and the vocabulary, or that is neither a
multiple nor a divisor of the 8 KV heads.

## Testing

The device test reads the checkpoint from `LFM2_1_2B_CHECKPOINT` (a local
directory with the pinned revision). Without it, it downloads the JSON and
safetensors files of the pinned revision from the HuggingFace Hub (about
2.3 GB). The CPU unit tests need no checkpoint and no download.

### Integration test

Serves the model through vLLM on Neuron at TP 2 and LNC 1 on one
`trn2.48xlarge`, batch 1 and batch 4 at a 2048-token model length. The two
prompts are short and defined in the test ("The color of the sky is" and
"A short summary of the history of the printing press:"). Each is prefilled in
one step (full prefill), and the raw logits of 16 decoded tokens per prompt are
validated against a HuggingFace reference (`multi_prompt_logit_validation`,
three-way: FP32 HF, BF16 HF, Neuron) with the template's BF16 tolerance map
(K5 0.03, K50 0.05, K1000 0.08, All 0.09, atol 1e-5). Batch 4 runs four copies
of each prompt. The test asserts `result.passed`: every prompt passes the
two-way check (no argmax divergence beyond 1 BF16 ULP, every top-K error within
the map), or an aggregate three-way check passes (`agg_sigma_ratio` at most
1.0, or `agg_bc`). The test prints the prompt lengths in tokens.

The logits are checked only at the positions of the two short prompts and
their 16 decoded tokens. Longer prompts, up to the 2,048-token model length,
are untested for accuracy. LFM2 has full causal attention with RoPE (no sliding
window, no ALiBi, no chunked or local attention), and the 3-tap short
convolution is crossed by any prompt of more than 2 tokens, so the test has no
long-prompt case.

```bash
LFM2_1_2B_CHECKPOINT=/data/lfm2-1.2b \
VLLM_ENGINE_READY_TIMEOUT_S=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    pytest contrib/models/lfm2/test/integration/test_model.py \
    -v -s --timeout=7200
```

The test registers the factory itself (it does not need the `pip install`),
and the registration reaches the engine processes through the `fork` start
method; the test stops if `VLLM_WORKER_MULTIPROC_METHOD` selects another one.

### Unit tests (CPU mode)

No Neuron hardware and no download:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/lfm2/test/unit -v
```

On vLLM Neuron 0.32.0.1.3.0 (the DLC named under Usage, CPU mode): 39 passed,
0 failed.

- `test_loading.py` (35 tests): the `pyproject.toml` entry point and the
  `ModelRegistry` entry that `register()` makes; the config parse of the
  pinned `config.json` (layer types, MLP width, legacy key names, RoPE theta);
  the factory checks (conv bias, dtype, quantization, RoPE type, layer types,
  the FP8 KV cache, and multi-step prefill or prefix caching without segmented
  prefill); the model built on the meta device at TP 1, 2, 4, 8 and 16 with
  the shard shapes of every layer, and refused at TP 3 and 64 and for KV heads
  that do not split; the KV cache declaration (one K/V cache per attention
  layer, one key-only state cache per conv layer); the checkpoint mappings
  against the HF tensor names, tied and untied; the `in_proj` and conv weight
  loaders at TP 1, 2 and 4; and a TP 2 CPU `load_weights` of a tiny
  random-weight checkpoint, checked against the safetensors file.
- `test_tiny_e2e.py` (4 tests): a tiny random-weight checkpoint with the LFM2
  structure (2 conv and 2 attention layers, hidden size 512, 8 query heads and
  4 KV heads of size 64, 2 KV heads per rank) through the vLLM offline pipeline
  (`LLM(...)`, TP 2, CPU mode, `enforce_eager=True`): a 37-token prompt
  prefilled in one step, and a 514-token prompt prefilled in two steps with
  segmented prefill, each run through the NKI kernels in the simulator and
  through the torch fallbacks. The raw logits of every vocabulary id are
  checked three-way against FP32 and BF16 HF `Lfm2ForCausalLM` references.

### Optional: module tests

This folder has no module tests. The unit tests above run the components on
CPU ranks.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the module name `contrib_lfm2_src`,
so no test needs the repository root on `sys.path` or the folder installed.
`test/lfm2_test_utils.py` holds the shared helpers (the pinned checkpoint and
config, the tiny checkpoint and the cache metadata). `test/conftest.py` puts
`test/` on `sys.path`, registers the `integration` marker, and shuts down the
plugin's `MPExecutor` worker pool when the session ends.

Collect one contrib model per pytest invocation, or pass
`--import-mode=importlib`: every contrib folder has a
`test/integration/test_model.py`, and the default `prepend` import mode
derives the module name from the file name, so a second folder's files clash
with the first folder's.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending.

### Exceptions

- Tensor-parallel degrees other than 2, LNC 2, and more than one node.
- Trn3, and every vLLM Neuron version other than 0.32.0.1.3.0.
- Segmented (chunked) prefill on device: it runs only in the CPU unit tests
  (`test_tiny_e2e.py`); no device test sets `--max-num-batched-tokens` below
  `--max-model-len`.
- Prefix caching: off in every tested configuration (see Usage).
- Accuracy of prompts longer than the two single-sentence prompts of the
  integration test: positions past those prompts and their 16 decoded tokens
  are untested, up to the 2,048-token model length. The long-prompt serve
  smoke (one prompt of at most 1,472 tokens, 512 generated tokens) checks only
  that the server returns every token, not the logits.
- Model lengths above 2048 (the config allows 128,000 positions).
- Sampled (non-greedy) on-device sampling.
- Quantization and the FP8 KV cache (not implemented).
- LoRA, speculative decoding, data parallelism and prompt embeddings.
- Checkpoints other than `LiquidAI/LFM2-1.2B` at the pinned revision.
- Dataset evaluation (for example GSM8K), latency and throughput.
