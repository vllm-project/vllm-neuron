# MiniCPM-o 2.6 (text decoder, MiniCPM-o-2_6)

Serve the text path of MiniCPM-o 2.6 (`openbmb/MiniCPM-o-2_6`) with vLLM on
AWS Trainium through the `vllm-neuron` plugin: the Qwen2 text decoder (28
layers, 28 Q heads and 4 KV heads of dimension 128, a QKV bias, 1D RoPE) and
its separate `lm_head`, in BF16. The SigLIP vision tower, the resampler, the
Whisper audio tower and its projector, and the TTS head are not implemented:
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
pip install -e contrib/models/minicpmo
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `MiniCPMO`, the architecture in the checkpoint's `config.json`, in
every vLLM process. `vllm serve` and `LLM(...)` then find the architecture
with no other setup.

vLLM has its own class for `MiniCPMO` (its multimodal MiniCPM-o model), and
this registration replaces it while the package is installed. The factory
does not implement vLLM's multimodal interface, so vLLM serves the checkpoint
as a text model that takes text prompts only, where vLLM's class also takes
image, video and audio input.

The commands below use the configuration that the tests set up: TP 4 at LNC 1
on one `trn2.48xlarge` (4 of its 128 logical NeuronCores; 7 Q heads and 1 KV
head per rank), a 2048-token model length and one-step prefill. Each rank
holds about 3.9 GB of the BF16 text decoder and `lm_head` weights in its
12 GiB of HBM.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve openbmb/MiniCPM-o-2_6 \
    --host 127.0.0.1 --port 8000 \
    --revision cf0b69a6118cd3b2c90bb37f3f4366e2fba802ab \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--trust-remote-code`: the checkpoint's config class (`MiniCPMOConfig`) and
  tokenizer class (`MiniCPMOTokenizerFast`) are code files of the checkpoint.
  Without the flag, vLLM stops with "The repository ... contains custom code
  which must be executed to correctly load the model". The model code of
  this folder does not use the checkpoint's modeling code.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. Unless segmented prefill is on
  (`kv_segment_size_buckets`), the factory rejects a smaller value, because a
  later chunk would not see the earlier ones.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config, the code files and the tokenizer. The weight
  loader reads the safetensors files of a Hub id from the Hub's default
  branch, so to serve the weights of the pinned revision, download that
  revision and pass its local directory as the model.

Then send a chat request. MiniCPM-o 2.6 is a chat model, and
`/v1/chat/completions` applies the chat template of the checkpoint's
tokenizer. Raw completions of short code prompts can loop: for
`def fibonacci(n):` the HF FP32 reference of the checkpoint continues with
`# # Fibonacci sequence` and then repeats `#`.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "openbmb/MiniCPM-o-2_6",
        "messages": [{"role": "user", "content": "def fibonacci(n):"}],
        "max_tokens": 64,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="openbmb/MiniCPM-o-2_6",
    revision="cf0b69a6118cd3b2c90bb37f3f4366e2fba802ab",
    trust_remote_code=True,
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

sampling_params = SamplingParams(temperature=0.0, max_tokens=64)
messages = [{"role": "user", "content": "def fibonacci(n):"}]
for output in llm.chat(messages, sampling_params):
    print(output.outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2 (`trn2.48xlarge`) | Device results pending (TP 4, LNC 1)  | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only; everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/openbmb/MiniCPM-o-2_6/tree/cf0b69a6118cd3b2c90bb37f3f4366e2fba802ab>
  — the revision that the tests pin. Set `MINICPMO_CHECKPOINT_DIR` to a local
  snapshot of that revision to skip the download. The model card releases the
  weights and the code under the Apache License 2.0.

Other MiniCPM-o and MiniCPM-V checkpoints are untested. The config and the
factory reject tied embeddings (the model loads the separate
`llm.lm_head.weight`), `use_sliding_window=True`, a `hidden_act` other than
`silu`, a RoPE type other than `default`, a quantization other than BF16, a
TP degree that does not divide the Q heads, the KV heads (or a multiple of
them), the MLP intermediate size or the vocabulary, and a prompt that can
take more than one prefill step without segmented prefill.

## Testing

The tests load `src/` by file location through `test/_local_src.py`, so they
need neither the repository root on `sys.path` nor the `pip install`.
`test/minicpmo_reference.py` holds the pinned revision, the HF reference
loader, the tiny random checkpoints and the attention metadata of the CPU
tests. Every contrib model has a `test/integration/test_model.py`, so collect
one model per pytest invocation, or pass `--import-mode=importlib`.

The HF reference of every test is the transformers `Qwen2ForCausalLM` with the
`llm.*` tensors of the checkpoint. The HF `MiniCPMO` class keeps its text
decoder as a `Qwen2ForCausalLM` and runs it on the token embeddings of a
text-only prompt. The checkpoint's own modeling code does not import in the
vLLM Neuron 0.32 image: it imports `soundfile`, which the image does not have,
and `WHISPER_ATTENTION_CLASSES`, which transformers 5 removed.

### Integration test

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 4
and LNC 1 in two cases, `test_model_accuracy[1-2048]` and `[4-2048]` (batch 1
and batch 4, model length 2,048, each prompt prefilled in one step). Each case
validates the raw logits of the two prompts `The color of the sky is` and
`A short summary of the history of the printing press:` (6 and 11 tokens),
16 generated tokens each, against the HF reference (Neuron, CPU BF16 and CPU
FP32) with the template tolerance map, and asserts `result.passed`. The model
scores 151,700 ids and the tokenizer reports a base vocabulary of 151,643, so
the test requests the logits of all 151,700 ids itself. It needs 4
NeuronCores of one `trn2.48xlarge`:

```bash
export MINICPMO_CHECKPOINT_DIR=/path/to/MiniCPM-o-2_6  # optional
pytest contrib/models/minicpmo/test/integration/test_model.py \
    -v -s --timeout=7200
```

Without `MINICPMO_CHECKPOINT_DIR`, the test downloads the configs, the code
files, the tokenizer and the safetensors shards of the pinned revision (about
17 GB). The test registers the architecture in its own process, so it does
not need the `pip install`. vLLM's engine-core and worker processes inherit
that registration through the `fork` start method, and the test fails early
unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware. It reads `config.json`, the config
code files and `model.safetensors.index.json` of the pinned revision from
`MINICPMO_CHECKPOINT_DIR`, or downloads them from the Hub (no weights).

- `test_registration.py`: the entry point, the lazy `register()`, vLLM's own
  `MiniCPMO` class that the registration replaces, and vLLM's view of the
  factory (a text generation model, not a pooling or multimodal model).
- `test_config.py`: the text config of the pinned checkpoint from the HF
  config object (with `trust_remote_code=True`), the `config.json` dict and
  the checkpoint path; the rejected configurations; the TP head layout and
  the MLP chunks; the zero padding of the MLP loaders; and the pinned revision
  in the tests and this README.
- `test_decode_qkv_bias.py`: the decode attention kernel in the NKI CPU
  simulator on the TP 4 layout of one rank, with a K bias of the size of the
  MiniCPM-o 2.6 one (up to 164). With the FP32 bias of `decode_qkv_bias` the
  K that the kernel writes into the cache is the single BF16 rounding of the
  FP32 projection plus bias, and the torch fallback keeps the BF16 bias.
- `test_weight_mapping.py`: the mappings read exactly the 339 `llm.*` tensors
  of the checkpoint index and none of the vision, resampler, audio, audio
  projector or TTS tensors.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the head geometry of
  MiniCPM-o 2.6 on 4 CPU ranks (TP 4) under `MPExecutor`. It checks that the
  shards of `load_weights` put back together give the checkpoint, and
  compares the logits with the HF reference (FP32 and BF16, three-way) for a
  padded prefill whose padding slots (-1) must not reach the last KV block, a
  two-chunk segmented prefill and batch-2 decode steps.
- `test_vllm_engine_cpu.py`: a tiny random checkpoint with the config of the
  pinned revision (and its config code files) through the vLLM `LLM(...)`
  pipeline at TP 1, with `trust_remote_code=True`: the architecture resolves
  to this folder's factory as a text model, the factory ignores the default
  encoder config that the plugin fills in for a config with a `vision_config`,
  and the first greedy token matches the FP32 HF reference. The engine core
  runs in the test process, so this file runs after `test_tiny_model_cpu.py`,
  whose forked ranks need a clean distributed state (pytest runs the files in
  name order).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/minicpmo/test/unit -v
```

In `test_tiny_model_cpu.py` the NKI kernels run their torch fallbacks, and
`test_decode_qkv_bias.py` and `test_vllm_engine_cpu.py` run them in the NKI
CPU simulator. The unit tests thus cover how the model drives the kernels,
not the compiled device graphs.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC
(`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`)
on one `trn2.48xlarge` at LNC 1 and TP 4, with the checkpoint at the pinned
revision. It runs the unit tests, the two integration test cases and a serve
smoke: the serve command under Usage, the three prompts
`The capital of France is`, `1, 2, 3, 4, 5,` and `def fibonacci(n):` to
`/v1/completions` with `temperature` 0 and `max_tokens` 32, then one prompt of
about 1,470 tokens with `max_tokens` 512.

### Model configuration

The architecture class is `MiniCPMO`, the `architectures` field of the
checkpoint (`src/factory.py` validates the config and builds `src/model.py`).
It is a dense model, so there is no expert parallelism. At TP 4 each rank holds
7 Q heads, 1 KV head, 4,736 of the 18,944 MLP columns (padded with zeros to two
chunks of 2,432) and 37,925 vocabulary rows of the embedding and the
`lm_head`.

### Exceptions

Not tested or not supported:

- **Text only.** Image, video and audio input and speech output are not
  implemented; the checkpoint's vision, resampler, audio and TTS tensors are
  not loaded.
- TP 1 (it runs only in the CPU unit tests) and TP 2 (the model accepts it),
  LNC 2, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- Logit checks of longer prompts or beyond 16 tokens; a sequence that fills
  all 2,048 positions; model lengths above 2048 (the checkpoint has 32768).
- Quantization, the FP8 KV cache, prefix caching, LoRA, speculative decoding,
  and segmented (chunked) prefill on a device (it runs only in the CPU unit
  tests).
- Non-greedy on-device sampling, asynchronous scheduling, and dataset
  accuracy evaluation.
- Other MiniCPM-o and MiniCPM-V checkpoints. The serve smoke sends raw
  prompts to `/v1/completions`; the `/v1/chat/completions` request and the
  offline `LLM(...)` example above are not part of the device run.
