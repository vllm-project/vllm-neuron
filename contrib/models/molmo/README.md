# Molmo (text decoder, Molmo-7B-D-0924)

Serve the text path of `allenai/Molmo-7B-D-0924` (the Qwen2-style text decoder
and its LM head, in BF16) with vLLM on AWS Trainium through the `vllm-neuron`
plugin. The vision backbone (the CLIP ViT, the 2x2 attention pooling and the
image projector) is not implemented: the model takes text in and gives text
out. The implementation is in `src/`, and `src/README.md` describes the
architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/molmo
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
runs in every vLLM process (the front end, the engine core and each Neuron
worker) and registers the factory of this folder for `MolmoForCausalLM`, the
architecture in the checkpoint's `config.json`. vLLM ships its own class for
this architecture, which takes text and image input. While the package is
installed, this registration replaces it with the Neuron text decoder, so
vLLM does not accept image input for the architecture. The factory does not
implement vLLM's multimodal interface, so vLLM serves the checkpoint as a text
model, and the weight loading skips the vision backbone tensors.

The checkpoint's config class is remote code (`config_molmo.py`), so the
commands below pass `--trust-remote-code`. The tokenizer is the
`Qwen2Tokenizer` of the checkpoint's `tokenizer.json`.

The configuration of the tests and of the commands below is tensor
parallelism 4 at LNC 1 on one `trn2.48xlarge`: 4 logical NeuronCores (4
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 28 Q heads and 4 KV heads give each rank 7 Q heads and 1 KV head. The
BF16 text decoder and LM head weights are about 3.8 GB per rank (computed from
the tensor shapes) in the 12 GiB of HBM of each rank. The model length is 2048
tokens, and a prompt prefills in one step (`--max-num-batched-tokens` equals
`--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the graphs before the engine reports ready. The
integration test raises these timeouts unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve allenai/Molmo-7B-D-0924 \
    --host 127.0.0.1 --port 8000 \
    --revision cab33fb7f1a40091911f81165f8481920621948f \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--trust-remote-code` loads the checkpoint's config class.
- `--dtype bfloat16` is the dtype that the model computes in. The checkpoint
  stores FP32 weights, and the loader casts them to BF16. The factory rejects
  another dtype.
- `--max-num-batched-tokens` equal to `--max-model-len` prefills a prompt in
  one step. Without segmented prefill (`kv_segment_size_buckets`), the
  factory rejects a smaller token budget.
- `"logical_nc_config": 1` sets LNC 1 explicitly. It is the default of vLLM
  Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config, the remote code and the tokenizer only: the
  vLLM Neuron weight loader reads the safetensors files of a Hub id from the
  default branch. To serve the pinned weights, download that revision and
  pass its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "allenai/Molmo-7B-D-0924",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

The prompt is tokenized as given. The checkpoint's HF processor, which this
folder does not use, adds a leading space and an `<|endoftext|>` token before
its prompts (`preprocessing_molmo.py`).

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="allenai/Molmo-7B-D-0924",
    revision="cab33fb7f1a40091911f81165f8481920621948f",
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Device results pending (TP 4, LNC 1) | Not tested  |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/allenai/Molmo-7B-D-0924/tree/cab33fb7f1a40091911f81165f8481920621948f>
  — the checkpoint that the tests use, at revision
  `cab33fb7f1a40091911f81165f8481920621948f`, which the tests pin.

License: the model card lists Apache 2.0 and states that the model is
intended for research and educational use, with a link to the publisher's
Responsible Use Guidelines.

Other Molmo checkpoints are untested. The config and the factory reject a
norm type other than RMSNorm, `norm_after`, `attention_layer_norm`,
`clip_qkv`, a checkpoint without a QKV bias, tied embeddings (`weight_tying`
or `tie_word_embeddings`), RoPE scaling, an `embedding_size` other than
`vocab_size`, a checkpoint dtype other than FP32 or BF16, a serving dtype
other than BF16, quantization, an FP8 KV cache, prompt embeddings, data or
decode context parallelism, and a TP degree that does not give one KV head to
each rank.

## Testing

The integration test builds a vLLM engine with `LLM(...)` at TP 4 and LNC 1
and validates its logits against a HuggingFace reference: the `Molmo` module
of the checkpoint's own `modeling_molmo.py` (its remote code) with the decoder
tensors, without the vision backbone, which is what the checkpoint's model
runs on a text-only prompt. It runs two short prompts with 16 generated
tokens each at a 2048-token model length, batch 1 and batch 4, and asserts
`result.passed` of `multi_prompt_logit_validation`. It needs 4 NeuronCores of
one `trn2.48xlarge`:

```bash
VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/molmo/test/integration/test_model.py \
    -v -s --timeout=10800
```

The test registers the architecture in its own process, so it does not need
the `pip install`. vLLM's engine core and workers inherit that registration
through the `fork` start method; the test fails early when
`VLLM_WORKER_MULTIPROC_METHOD` is set to anything else.

The tests read the pinned checkpoint from `MOLMO_CHECKPOINT_PATH` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
at the pinned revision otherwise. They load `src/` by file location through
`test/_local_src.py`, so they need no particular working directory. Collect
one contrib model per pytest invocation, or pass `--import-mode=importlib`,
because every contrib model has a `test/integration/test_model.py`.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device. It reads the config, the remote code and
the safetensors headers of the pinned checkpoint, not its weights:

- `test_registration.py`: the entry point, `register()` (which replaces vLLM's
  class), vLLM's view of the factory as a text generation model, the config
  parse with the remote config class, and the pinned revision.
- `test_config.py`: the config of the pinned checkpoint in each form, the
  rejected configurations, the TP degrees, the MLP kernel chunks and the
  factory's checks.
- `test_weight_mapping.py`: the weight mapping against the tensor names and
  shapes of the pinned checkpoint, the fused QKV loaders at TP 4, and the
  SwiGLU branch loaders in kernel chunks.
- `test_decode_attention.py`: the torch paths of the decode attention on a
  block KV cache and of the FP32 output projection.
- `test_tiny_model_cpu.py`: a tiny random FP32 checkpoint with the decoder
  geometry of Molmo-7B-D (head_dim 128, 4 KV heads, intermediate size 37888)
  and 2 layers, on 4 CPU ranks. It checks that the weight shards reassemble
  the checkpoint and that the bound K and V caches are the only module
  tensors on the KV storage, and it compares the logits with the HF reference
  in FP32 and BF16 for a padded prefill, a two-chunk segmented prefill and
  batch-2 decode. On CPU, the fused QKV projection runs a torch fallback that
  normalizes in BF16, so the test bounds the error of each logit vector
  against FP32 (L-inf below 5x and L2 below 3x the BF16 reference error) and
  the RMS error ratio of each group (below 1.6), instead of the overlap
  criterion of `assert_close_three_way`.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/molmo/test/unit -v --timeout=1800
```

This folder has no module tests.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC
(`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`)
on one `trn2.48xlarge` at LNC 1 and TP 4.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending: the three prompts `The capital of France is`,
`1, 2, 3, 4, 5,` and `def fibonacci(n):` at `max_tokens` 32 and `temperature`
0, and one long-prompt request (a 1,472-token prompt, `max_tokens` 512) that
checks the prompt and completion lengths only.

### Exceptions

- **Image input.** The vision backbone (ViT, attention pooling, projector) is
  not implemented, and the 128 extra embedding rows of the image tokens are
  not loaded. A request with an image is not supported. A prompt that holds
  an image token (ids 152064 to 152068, for example the text `<im_patch>`) is
  not supported either: the vLLM Neuron model runner raises a `ValueError`
  for a token id at or above `vocab_size` (152064).
- **Other tensor-parallel sizes.** TP 4 is the only TP degree that the model
  accepts for this checkpoint: the TP degree must divide the 28 Q heads and
  give one KV head to each rank.
- **LNC 2, Trn3, more than one node, and other plugin versions** are
  untested.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 6 and 11 tokens with 16 generated tokens (26 positions at most)
  under a 2,048-token `max_model_len`. Logit accuracy for longer sequences, up
  to the 2,048 positions, is untested; the long-prompt serve smoke checks only
  the prompt and completion lengths, not the output.
- **Context beyond 2,048 tokens.** `max_position_embeddings` is 4,096, and
  every length above 2,048 is untested.
- **Chunked and segmented prefill.** Every device test sets
  `max_num_batched_tokens` to `max_model_len`, so each prompt prefills in one
  step. The segmented prefill path runs only in the CPU test. Without
  segmented prefill, the factory rejects `max_num_batched_tokens` below
  `max_model_len`.
- **Prefix caching** is untested; every test turns it off.
- **Quantization.** BF16 compute only. The factory rejects quantization and
  an FP8 KV cache.
- **Sampling.** The tests use greedy on-device sampling (`"all_greedy":
  true`); non-greedy on-device sampling is untested.
- **Chat template.** The tests send raw prompts. A chat request through the
  checkpoint's chat template is untested.
- **Prompt embeddings, LoRA, speculative decoding, and dataset evaluation**
  are not supported or untested. The factory rejects prompt embeddings, and
  the model rejects speculative decoding.
