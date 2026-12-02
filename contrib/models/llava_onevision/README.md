# LLaVA-OneVision (language model, llava-onevision-qwen2-7b-ov-hf)

This folder serves the language model of LLaVA-OneVision with vLLM on AWS
Trainium through the `vllm-neuron` plugin: the Qwen2 text decoder and the LM
head of `llava-hf/llava-onevision-qwen2-7b-ov-hf`, a
`LlavaOnevisionForConditionalGeneration` checkpoint, in BF16. The decoder has
28 layers, hidden size 3584, grouped-query attention (28 Q heads, 4 KV heads,
head_dim 128) with a bias on Q, K and V, a SiLU gated MLP of size 18944,
RMSNorm, RoPE with theta 1e6, and a 152,128-id vocabulary with an untied LM
head. The SigLIP vision tower and the projector are not implemented: the
model takes text in and gives text out. `src/README.md` describes the
architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/llava_onevision
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `LlavaOnevisionForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup. `pip uninstall vllm-neuron-contrib-llava-onevision`
removes the registration.

vLLM has its own class for `LlavaOnevisionForConditionalGeneration` (its
LLaVA-OneVision model, which takes image and video input). This registration
replaces it for every checkpoint with that architecture while the package is
installed. The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal processor for the model
  and serves the checkpoint as a text model; a request with multimodal data
  fails (`test/unit/test_tiny_e2e.py` checks this with an image). The vision
  tower, projector and `image_newline` tensors of the checkpoint are not
  loaded.
- The engine must run in BF16. The checkpoint stores FP16 weights and its
  `config.json` says `float16`, so pass `--dtype bfloat16`; the factory
  refuses another model dtype. The loader casts each weight to BF16.

The configuration of the tests and of the commands below is tensor
parallelism 4 at LNC 1 on one `trn2.48xlarge`: 4 logical NeuronCores (4
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1, with 12 GiB of HBM per rank. The 28 Q heads and 4 KV heads give each
rank 7 Q heads and 1 KV head; the BF16 weights of the language model are
about 15.2 GB, about 3.8 GB per rank. The model length is 2048 tokens (the
checkpoint's `max_position_embeddings` is 32768), and a prompt prefills in
one step (`--max-num-batched-tokens` equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve llava-hf/llava-onevision-qwen2-7b-ov-hf \
    --host 127.0.0.1 --port 8000 \
    --revision 0d50680527681998e456c7b78950205bedd8a068 \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--dtype bfloat16`: the model runs in BF16 (see above).
- `"logical_nc_config": 1` sets the LNC degree of the tested setup. It is the
  vLLM Neuron 0.32 default, set explicitly here because the environment of a
  Neuron host can set another degree (`NEURON_LOGICAL_NC_CONFIG`).
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on
  (`kv_segment_size_buckets`), because a later chunk would not see the
  earlier ones. Segmented prefill is untested on a device.
- `--no-enable-prefix-caching`: the plugin needs segmented prefill for prefix
  caching.
- `"all_greedy": true` selects greedy on-device sampling, so send
  `temperature` 0. The bucket lists compile one prefill size and one decode
  batch size.
- `--revision` pins the config and the tokenizer of the tested revision.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="llava-hf/llava-onevision-qwen2-7b-ov-hf",
    revision="0d50680527681998e456c7b78950205bedd8a068",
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
            "on_device_sampling_config": {"all_greedy": True},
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Device results pending (TP 4, LNC 1)  | Not tested       |

The code in this folder has run on 0.32.0.1.3.0 only (CPU mode so far).
Everything outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf/tree/0d50680527681998e456c7b78950205bedd8a068>
  — the checkpoint that the tests use, at revision
  `0d50680527681998e456c7b78950205bedd8a068`, which the tests pin. The model
  card gives the license as Apache 2.0. The checkpoint is a vision-language
  model; this folder serves only its language model with text input.

Other `LlavaOnevisionForConditionalGeneration` checkpoints are untested. The
config and the factory reject a RoPE type other than `default`, an activation
other than SiLU, a sliding window (`use_sliding_window` or a
`sliding_attention` layer), a quantization other than BF16, a model dtype
other than BF16, a TP degree that does not divide the Q heads, the MLP size or
the vocabulary (or that neither divides nor is a multiple of the KV head
count), and a chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `LLAVA_ONEVISION_CHECKPOINT_PATH` (a
local snapshot of the pinned revision) when it is set, and from the
HuggingFace Hub otherwise. The unit tests read only the JSON and tokenizer
files of the pinned revision and the safetensors headers; they download no
weights.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 4
and LNC 1 and validates its logits against the HF reference
(`LlavaOnevisionForConditionalGeneration` with text-only input, which runs its
Qwen2 language model; FP32 baseline and BF16 teacher-forced pass), with two
short prompts (`The color of the sky is` and
`A short summary of the history of the printing press:`) and 16 generated
tokens each at a 2048-token model length, batch 1 and batch 4. It asserts
`result.passed` of `multi_prompt_logit_validation` with the template's BF16
tolerance map (atol 1e-5 on every key; top-5 0.03, top-50 0.05, top-1000
0.08, all 0.09). It needs 4 logical NeuronCores at LNC 1 of one
`trn2.48xlarge`. The test registers the architecture in its own process and
fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/llava_onevision/test/integration/test_model.py \
    -v -s --timeout=10800
```

A first run computes the HuggingFace references on the host CPU (the FP32
model, then the BF16 model) and compiles the graphs.

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not
  a pooling or multimodal model, in place of vLLM's multimodal class).
- `test_config.py`: the text config of the pinned `config.json` from each
  config form, the rejected configurations (also the model dtype and prefill
  chunking checks that `from_configs` runs inside an engine), the TP 4 head
  and MLP layout and the rejected TP degrees, and the pinned revision in the
  tests and this README.
- `test_weight_mapping.py`: the weight mappings and the tensor shapes against
  the safetensors headers of the pinned revision (the 339 language model
  tensors of the 765).
- `test_tiny_model_cpu.py`: a tiny random FP16 checkpoint with the text head
  geometry of the 7B model at TP 4 (head_dim 128, 2 Q heads and 1 KV head per
  rank, 4736 MLP columns per rank) on 4 CPU ranks at LNC 1. It checks that the
  shards of the production `load_weights` put back together give the
  checkpoint, and that the logits match the HF
  `LlavaOnevisionForConditionalGeneration` (FP32 and BF16, three-way) for a
  padded prefill, a two-chunk segmented prefill and batch-2 decode steps.
- `test_tiny_e2e.py`: the whole vLLM pipeline in CPU mode at TP 4 on a tiny
  checkpoint with the geometry above, the 152,128-id vocabulary and the
  pinned tokenizer, and the refusal of a request with image data. It runs the
  integration test's `_full_vocab_generate_fn` on its two prompts (batch 2,
  16 greedy tokens each) and checks the logits against the HF reference,
  teacher-forced along the vLLM tokens: per prompt, the L-inf and L2 errors
  against FP32 are at most 5x and 3x those of the CPU BF16 reference, and the
  greedy tokens are the FP32 argmax wherever the FP32 top-2 margin is clear.
  On these short prompts the sigma-ratio is about 1.2, at the threshold of
  the distribution check, which `test_tiny_model_cpu.py` asserts on longer
  sequences.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/llava_onevision/test/unit -v --timeout=1800
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending: the integration test, the CPU unit tests on the
device host and the serve smoke (the serve command under Usage, three
`/v1/completions` requests at `temperature` 0 and `max_tokens` 32, and one
long-prompt request) have not run on a `trn2.48xlarge` yet. This section
will hold the environment, the results, the per-prompt logit validation and
the serve outputs of that run.

CPU mode on vLLM Neuron 0.32.0.1.3.0 (vLLM 0.32.0, transformers 5.17.0,
Python 3.14): `test/unit/` gives 16 passed, 0 failed, 0 skipped.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `LlavaOnevisionForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Qwen2 text decoder and untied LM head, BF16; text input only |
| Parallelism | TP 4 at LNC 1 on one `trn2.48xlarge` (7 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test prompts are short (two sentences) plus 16 generated tokens |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/llava_onevision` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--dtype bfloat16`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

Not tested or not supported:

- Image and video input (not implemented: the vision tower and the projector
  are not built).
- TP degrees other than 4 on Neuron (the CPU unit tests run TP 4 only), LNC 2,
  more than one node, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- Accuracy of prompts longer than the two short prompts of the integration
  test (each with 16 generated tokens). Contexts longer than those prompts are
  untested by the logit test, and model lengths above 2048 tokens are
  untested.
- Batch sizes other than 1 and 4, and batches that hold different prompts:
  the logit test puts the same prompt in every batch row.
- Endpoints other than `/v1/completions`. The chat template of the checkpoint
  and `/v1/chat/completions` are untested.
- Quantization, the FP8 KV cache, prefix caching, segmented (chunked)
  prefill on a device, prompt embeddings, decode context-length buckets, LoRA,
  speculative decoding, pipeline parallelism, non-greedy on-device sampling
  and asynchronous scheduling.
- Dataset evaluation (for example GSM8K or MMLU), latency and throughput.
- Other `LlavaOnevisionForConditionalGeneration` checkpoints.
