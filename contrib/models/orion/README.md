# Orion (Orion-14B-Base)

Serve [Orion-14B-Base](https://huggingface.co/OrionStarAI/Orion-14B-Base)
(`OrionForCausalLM`) with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16 with tensor parallelism. It is a dense decoder with about
14.5B parameters: 40 layers, hidden size 5120, multi-head attention with 40
query and 40 KV heads of size 128, LayerNorm with a weight and a bias, a SiLU
gated MLP of size 15360, RoPE with theta 10000 over 4096 positions, and an
84608-entry vocabulary with an untied LM head. `src/README.md` describes the
implementation, the kernels and the status of each feature.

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
pip install -e contrib/models/orion
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `OrionForCausalLM` in every vLLM process, so `vllm serve` and
`LLM(...)` find it with no other setup. vLLM ships its own
`OrionForCausalLM` class; while this folder is installed, the Neuron
implementation replaces that class for every checkpoint with this
architecture string. `pip uninstall vllm-neuron-contrib-orion` removes it.

The checkpoint ships its own config and tokenizer code, so every command
below passes `--trust-remote-code` (`trust_remote_code=True`). Its weights are
PyTorch `.bin` shards, which `src/bin_checkpoint.py` reads (see
`src/README.md`, "Weight loading").

### Serve with the OpenAI-compatible server

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve OrionStarAI/Orion-14B-Base \
    --revision b988a511e9c880a465e704c57e3f297a3e7ef282 \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [4096]}}'
```

- The three timeouts (defaults 600 s, 600 s and 300 s) give the first start
  time to compile the 40-layer graphs.
- `--host 127.0.0.1` keeps the server local; it listens on port 8000.
- TP 8 at LNC 1 puts 5 query heads and 5 KV heads on each rank and uses 8
  logical NeuronCores (8 physical cores) of the 128 logical cores that a
  `trn2.48xlarge` has at LNC 1. LNC 1 is the 0.32.0.1.3.0 default; it is set
  explicitly because a Kubernetes Neuron device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `--max-model-len 4096` is the context length of the checkpoint
  (`max_position_embeddings`). `--max-num-batched-tokens` equals it, so every
  prompt prefills in one step into the single 4096-token prefill bucket.
  Without segmented prefill (`kv_segment_size_buckets`) the factory refuses a
  smaller value.
- With `all_greedy` the server samples greedily for every request.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "OrionStarAI/Orion-14B-Base",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="OrionStarAI/Orion-14B-Base",
    revision="b988a511e9c880a465e704c57e3f297a3e7ef282",
    trust_remote_code=True,
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=4096,
    max_num_batched_tokens=4096,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [4096],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, copy `src/` into your application as a package and call
`ModelRegistry.register_model("OrionForCausalLM", OrionForCausalLM)` before
you construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)).
That registration reaches vLLM's engine-core and worker processes only
through the default `fork` start method; with
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, install the folder instead.

To iterate without Neuron hardware, set `VLLM_NEURON_CPU_MODE=1` and pass
`enforce_eager=True` (see `test/unit/test_tiny_e2e.py`). The `VLLM_NEURON_*`
environment variables are listed in
[docs/guides/reference-configuration.md](../../../docs/guides/reference-configuration.md).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | Device results pending (TP 8, LNC 1) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only, on one
`trn2.48xlarge`. Everything outside the tested cell is untested, not known to
be broken.

## Example Checkpoints

- <https://huggingface.co/OrionStarAI/Orion-14B-Base> at revision
  `b988a511e9c880a465e704c57e3f297a3e7ef282`, the revision that the tests and
  the commands above pin (BF16, about 29.0 GB in two `.bin` shards). The model
  weights are under the Orion-14B Series Models Community License Agreement,
  which requires a registration with the licensor for commercial use; the
  checkpoint's code files are Apache 2.0.

Other `OrionForCausalLM` checkpoints are untested. The factory
(`src/factory.py`) raises a `ValueError` for a non-BF16 or quantized
checkpoint, a `hidden_act` other than `silu`, `attention_bias` set, tied word
embeddings, any `rope_scaling`, `pretraining_tp` other than 1, a KV cache
dtype other than BF16, `max_num_batched_tokens` below `max_model_len` without
segmented prefill, `neuron_config` data-parallel sizes above 1, and decode
context parallelism. The model refuses a TP size that does not divide the 40
heads, the 15360 MLP columns or the 84608-entry vocabulary, or that leaves
fewer than 2 KV heads on a rank; TP 1, 2, 4 and 8 pass these checks. The
weight loader reads `pytorch_model*.bin` shards only.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 and validates its per-token logits against a reference on the host CPU. It
needs 8 NeuronCores. It reads the checkpoint from `ORION_CHECKPOINT_PATH` (a
local copy of the pinned revision), or downloads the pinned revision from the
HuggingFace hub (about 29 GB).

```bash
ORION_CHECKPOINT_PATH=/path/to/Orion-14B-Base VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/orion/test/integration/test_model.py \
    -v -s --timeout=10800 > /tmp/test_output.txt 2>&1
```

`test_model_accuracy[1-4096]` and `test_model_accuracy[4-4096]` run batch 1
and batch 4 (each prompt in 4 sequences) at a 4096-token model length, with
two short prompts (`The color of the sky is` and
`A short summary of the history of the printing press:`) and 16 decoded
tokens per prompt, and compare the raw logits with FP32 and BF16 references
using the template's BF16 tolerance map. The test asserts `result.passed`. It
raises the three timeouts under Usage unless they are already set.

The remote modeling code does not import with transformers 5.17 (it imports
`is_flash_attn_available` from `transformers.utils`), and transformers has no
built-in Orion model. The reference is therefore `OrionReference` in
`test/orion_test_utils.py`, a PyTorch transcription of the HF modeling code
of the pinned revision (LayerNorm with bias, `rotate_half` RoPE, FP32
softmax), with its own golden cache key. The tokenizer decodes all 84608 ids
that the model scores.

The test does not need the `pip install`: it registers the factory itself,
and the engine-core and worker processes inherit that registration through
the default `fork` start method (the test fails early under another
`VLLM_WORKER_MULTIPROC_METHOD`). Collect one contrib folder per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

The unit tests need no Neuron hardware and no weight download. They read the
metadata of the pinned revision (about 3 MB) from `ORION_CHECKPOINT_PATH`, or
from the HuggingFace hub.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/orion/test/unit/ -v --timeout=1800
```

- `test_loading.py`: the plugin entry point, the pinned config and weight
  index, the remote tokenizer, the config parse, every factory check, the TP
  head split, the weight shapes at TP 2, 4 and 8, the checkpoint mapping
  coverage, the `.bin` reader, and a TP 2 load of a tiny random-weight
  checkpoint.
- `test_components.py`: the LayerNorm against `torch.nn.LayerNorm`, the RoPE
  tables at positions 0 to 4095, the prefill KV write of padding slots, and
  layer-0 attention against the reference at TP 2 (5 query and 5 KV heads
  per rank, the per-rank head count of TP 8), including a segmented prefill.
- `test_tiny_e2e.py`: the full vLLM offline pipeline at TP 2 on the tiny
  checkpoint, with the raw logits checked against the reference.

The attention and end-to-end cases run through both the NKI kernels in the
simulator (`NKI_SIMULATOR=1`) and the torch fallbacks, and require the L-inf
error against FP32 to be at most 5x that of the BF16 reference. This folder
has no `test/module/` directory.

The tests load `src/` through `test/_local_src.py` (by file location, as
`contrib_orion_src`), so they do not need the repository root on `sys.path`.
`test/conftest.py` puts `test/` on `sys.path` for that loader and
`test/orion_test_utils.py`, and shuts down the plugin's `MPExecutor` worker
pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC
(`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`)
on one `trn2.48xlarge` at LNC 1 and TP 8, with the checkpoint at the pinned
revision. It runs the unit tests, the two integration test cases and a serve
smoke: the serve command under Usage, the three prompts
`The capital of France is`, `1, 2, 3, 4, 5,` and `def fibonacci(n):` to
`/v1/completions` with `temperature` 0 and `max_tokens` 32, then one prompt of
about 3,000 tokens with `max_tokens` 1024.

### Exceptions

- TP sizes other than 8 on Neuron (TP 2 runs on CPU, TP 4 and TP 8 are only
  built there), LNC 2, more than one node, Trn3, and other vLLM Neuron
  versions.
- Logit accuracy past the two short prompts and 16 generated tokens, at batch
  sizes other than 1 and 4, and for batches of different prompts. Prompts
  longer than the long-prompt serve smoke are untested.
- Model lengths other than 4096 on Neuron, prefix caching, and chunked
  prefill with segmented prefill (CPU unit tests only).
- Not supported: quantization, the FP8 KV cache, LoRA, prompt embeddings,
  pipeline parallelism and `.safetensors` checkpoints.
- Untested: speculative decoding, non-greedy on-device sampling and
  asynchronous scheduling.
- Other checkpoints, the offline `LLM(...)` example as written, dataset
  evaluation, latency and throughput.
