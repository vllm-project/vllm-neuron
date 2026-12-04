# MiniCPM-V 4 (text decoder, MiniCPM-V-4)

Serve the text path of MiniCPM-V 4 (`openbmb/MiniCPM-V-4`) with vLLM on AWS
Trainium through the `vllm-neuron` plugin: the Llama text decoder (32 layers,
hidden size 2560, 32 Q heads and 2 KV heads of dimension 128, a SiLU MLP of
10,240 columns, LongRoPE with theta 10,000) and its separate `lm_head` over
73,448 ids, in BF16. The SigLIP vision tower and the resampler are not
implemented: the model takes text in and gives text out. `src/README.md`
describes the architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/minicpmv
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `MiniCPMV`, the architecture in the checkpoint's `config.json`, in
every vLLM process. `vllm serve` and `LLM(...)` then find the architecture
with no other setup.

vLLM has its own class for `MiniCPMV` (its multimodal MiniCPM-V model, which
covers several MiniCPM-V versions), and this registration replaces it while
the package is installed. The factory does not implement vLLM's multimodal
interface, so vLLM serves the checkpoint as a text model that takes text
prompts only, where vLLM's class also takes image and video input. The
factory accepts only MiniCPM-V version 4.0, whose text decoder is Llama.

The commands below use the configuration that the tests set up: TP 4 at LNC 1
on one `trn2.48xlarge` (4 of its 128 logical NeuronCores; 8 Q heads and 1 KV
head per rank, each KV head on 2 ranks), a 2048-token model length and
one-step prefill. Each rank holds about 1.8 GB of the BF16 text decoder and
`lm_head` weights in its 12 GiB of HBM.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve openbmb/MiniCPM-V-4 \
    --host 127.0.0.1 --port 8000 \
    --revision c0d840f2874630f618bb5e6b23c697de4d76f055 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--trust-remote-code`: the checkpoint's config class (`MiniCPMVConfig`)
  and tokenizer class (`MiniCPMVTokenizerFast`) are code files of the
  checkpoint (`auto_map` in `config.json` and `tokenizer_config.json`), and
  transformers has no `minicpmv` config class of its own. The model code of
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

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "openbmb/MiniCPM-V-4",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="openbmb/MiniCPM-V-4",
    revision="c0d840f2874630f618bb5e6b23c697de4d76f055",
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

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
for output in llm.generate(["The capital of France is"], sampling_params):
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

- <https://huggingface.co/openbmb/MiniCPM-V-4/tree/c0d840f2874630f618bb5e6b23c697de4d76f055>
  — the revision that the tests pin (BF16, about 8.1 GB with the vision tower
  and the resampler, of which the text decoder and `lm_head` are about
  7.2 GB). Set `MINICPMV_CHECKPOINT_DIR` to a local snapshot of that revision
  to skip the download. The model card releases the weights and the code
  under the Apache License 2.0.

Other MiniCPM-V checkpoints are untested. The `MiniCPMV` architecture string
also names MiniCPM-V 2.6 (a Qwen2 decoder) and MiniCPM-V 4.5 (a Qwen3
decoder), which have other text decoders; the config refuses every `version`
other than 4.0, and a config without a `version`. The config and the factory
also reject tied embeddings (the model loads the separate
`llm.lm_head.weight`), `attention_bias` or `mlp_bias`, a `hidden_act` other
than `silu`, a RoPE type other than `default` and `longrope`, a non-BF16 or
quantized checkpoint, a KV cache dtype other than BF16, a TP degree that does
not divide the 32 Q heads, the MLP intermediate size or the vocabulary, or
that is neither a divisor nor a multiple of the 2 KV heads, and a prompt that
can take more than one prefill step without segmented prefill.

## Testing

The tests load `src/` by file location through `test/_local_src.py`, so they
need neither the repository root on `sys.path` nor the `pip install`.
`test/minicpmv_reference.py` holds the pinned revision, the HF reference
loader, the tiny random checkpoints and the attention metadata of the CPU
tests. Every contrib model has a `test/integration/test_model.py`, so collect
one model per pytest invocation, or pass `--import-mode=importlib`.

The HF reference of every test is the transformers `LlamaForCausalLM` with the
`llm.*` tensors of the checkpoint and a `LlamaConfig` built from the Llama
fields of `config.json`. The HF `MiniCPMV` class of the checkpoint keeps its
text decoder as a `LlamaForCausalLM` built from its `MiniCPMVConfig` (a
`LlamaConfig` subclass) and runs it on the token embeddings of a text-only
prompt; its full model would also build the vision tower and the resampler.

### Integration test

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 4
and LNC 1 in two cases, `test_model_accuracy[1-2048]` and `[4-2048]` (batch 1
and batch 4, model length 2,048, each prompt prefilled in one step). Each case
validates the raw logits of the two prompts `The human genome contains
approximately three billion base pairs of DNA, encoding the genetic
instructions for building and maintaining a human organism.` and `A short
summary of the history of the printing press:` (25 and 12 tokens with the BOS
token), 16 generated tokens each, against the HF reference (Neuron,
CPU BF16 and CPU FP32) with the template tolerance map, and asserts
`result.passed`. The model scores 73,448 ids and the tokenizer reports a base
vocabulary of 73,440, so the test requests the logits of all 73,448 ids
itself.

The template's `The color of the sky is` is not used: with this checkpoint, at
generated token 2 of that prompt the FP32 reference's top two logits, `The`
(26.1606) and the newline (26.1375), are 0.0231 apart, less than the BF16 step
of 0.125 at that magnitude, and the CPU BF16 reference gives both 26.2500, so
its argmax (the newline) leaves the FP32 sequence at that token.

The test needs 4 NeuronCores of one `trn2.48xlarge`:

```bash
export MINICPMV_CHECKPOINT_DIR=/path/to/MiniCPM-V-4  # optional
pytest contrib/models/minicpmv/test/integration/test_model.py \
    -v -s --timeout=7200
```

Without `MINICPMV_CHECKPOINT_DIR`, the test downloads the configs, the code
files, the tokenizer and the safetensors shards of the pinned revision (about
8.1 GB). The test registers the architecture in its own process, so it does
not need the `pip install`. vLLM's engine-core and worker processes inherit
that registration through the `fork` start method, and the test fails early
unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware and runs no code of the checkpoint. It
reads `config.json` and `model.safetensors.index.json` of the pinned revision
from `MINICPMV_CHECKPOINT_DIR`, or downloads them from the Hub (no weights).

- `test_registration.py`: the entry point, the lazy `register()`, vLLM's own
  `MiniCPMV` class that the registration replaces, and vLLM's view of the
  factory (a text generation model, not a pooling or multimodal model).
- `test_config.py`: the text config of the pinned checkpoint from the
  `config.json` dict, from the transformers `LlamaConfig` object of the same
  dict (the base class of the checkpoint's config) and from the checkpoint
  path; the refused versions and RoPE settings; every factory check; the
  factory call with the encoder config that the plugin fills in; the TP head
  layout and weight shapes at TP 2, 4 and 8; the RoPE tables against the
  transformers Llama rotary embedding with the checkpoint's LongRoPE settings
  at positions 0 to 4,095 and 32,640 to 32,767; and the pinned revision in the
  tests and this README.
- `test_weight_mapping.py`: the mappings read exactly the 291 `llm.*` tensors
  of the checkpoint index and none of the vision tower or resampler tensors.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the head geometry of
  MiniCPM-V 4 and the LongRoPE settings of the pinned config (with long
  factors that differ from the short ones) on 4 CPU ranks (TP 4) under
  `MPExecutor`. It checks that the shards of `load_weights` put back together
  give the checkpoint, and compares the logits with the HF reference (FP32
  and BF16, three-way) for a padded prefill whose padding slots (-1) must not
  reach the last KV block, a two-chunk segmented prefill and batch-2 decode
  steps.
- `test_vllm_engine_cpu.py`: a tiny random checkpoint through the vLLM
  `LLM(...)` pipeline at TP 1. Its `config.json` keeps the `MiniCPMV`
  architecture, the `version` and the `vision_config` of the pinned revision
  with `model_type` `llama`, so vLLM reads it with the transformers
  `LlamaConfig`. It checks that the architecture resolves to this folder's
  factory as a text model, and that the raw logits of 4 greedy steps are
  within 5x the BF16 error of the FP32 HF reference. The engine core runs in
  the test process, so this file runs after `test_tiny_model_cpu.py`, whose
  forked ranks need a clean distributed state (pytest runs the files in name
  order).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/minicpmv/test/unit -v
```

In `test_tiny_model_cpu.py` the NKI kernels run their torch fallbacks, and
`test_vllm_engine_cpu.py` runs them in the NKI CPU simulator. The unit tests
thus cover how the model drives the kernels, not the compiled device graphs.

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

The architecture class is `MiniCPMV`, the `architectures` field of the
checkpoint (`src/factory.py` validates the config and builds `src/model.py`).
It is a dense model, so there is no expert parallelism. At TP 4 each rank holds
8 Q heads, 1 KV head (each of the 2 KV heads on 2 ranks), 2,560 of the 10,240
MLP columns and 18,362 vocabulary rows of the embedding and the `lm_head`.

### Exceptions

Not tested or not supported:

- **Text only.** Image and video input are not implemented; the checkpoint's
  vision tower (`vpm.*`) and resampler (`resampler.*`) tensors are not loaded.
- TP 1 (it runs only in the CPU engine test), TP 2 and TP 8 (the model
  accepts them), LNC 2, Trn3, and vLLM Neuron versions other than
  0.32.0.1.3.0.
- Logit checks of longer prompts or beyond 16 tokens; a sequence that fills
  all 2,048 positions; model lengths above 2048 (the checkpoint has 32768).
- Quantization, the FP8 KV cache, prefix caching, LoRA, speculative decoding,
  and segmented (chunked) prefill on a device (it runs only in the CPU unit
  tests).
- Non-greedy on-device sampling, asynchronous scheduling, and dataset
  accuracy evaluation.
- Other MiniCPM-V checkpoints (MiniCPM-V 2.6 and 4.5 are refused),
  `/v1/chat/completions` with the chat template, and the offline `LLM(...)`
  example as written.
