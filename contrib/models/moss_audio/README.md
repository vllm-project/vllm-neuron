# MOSS-Audio (text decoder, MOSS-Audio-4B-Instruct)

Serve the text path of `OpenMOSS-Team/MOSS-Audio-4B-Instruct` with vLLM on AWS
Trainium through the `vllm-neuron` plugin: the dense Qwen3 text decoder
(Qwen3-4B geometry: 36 layers, hidden size 2560, 32 Q heads, 8 KV heads,
head_dim 128, QK norm) and its separate `lm_head`, in BF16. The audio encoder,
the audio adapter and the DeepStack mergers of the checkpoint are not
implemented: the model takes text in and gives text out. The implementation
is in `src/`, and `src/README.md` describes the architecture and the kernel
paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/moss_audio
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `MossAudioModel`, the architecture in the checkpoint's
`config.json`, in every vLLM process. `vllm serve` and `LLM(...)` then find
the architecture with no other setup.

vLLM has its own class for `MossAudioModel`, a multimodal model that takes
audio and text input. While this package is installed, the registration
replaces it: vLLM serves the checkpoint as a text model and does not accept
audio input. The weight loading reads the `language_model.*` decoder tensors
and `lm_head.weight`, and skips the `audio_encoder.*`, `audio_adapter.*` and
`deepstack_audio_merger_list.*` tensors.

The checkpoint's `config.json` names its own config class
(`configuration_moss_audio.py`, through `auto_map`), and transformers has no
built-in class for `model_type` `moss_audio`, so vLLM needs
`--trust-remote-code` (`trust_remote_code=True`) to read the config. The
checkpoint has no remote model code: the model is the one in `src/`.

### Serve with the OpenAI-compatible server

These are the flags of the tested setup. `--host 127.0.0.1` keeps the server
local to the host. The first start compiles the model graphs, which can take
longer than the default timeouts of vLLM and of the Neuron compiler. The
integration test raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve OpenMOSS-Team/MOSS-Audio-4B-Instruct \
    --host 127.0.0.1 --port 8000 \
    --revision 3d06de33e750be89cf13630274d90fcee81d128f \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--trust-remote-code` lets vLLM load the checkpoint's config class (see
  above).
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. Without segmented prefill (`kv_segment_size_buckets`,
  untested on a device) the factory rejects a smaller value, because a later
  chunk would not see the earlier ones.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader downloads the safetensors files of a Hub id from the default branch,
  without a revision. To serve the weights of the pinned revision, download
  that revision and pass its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "OpenMOSS-Team/MOSS-Audio-4B-Instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="OpenMOSS-Team/MOSS-Audio-4B-Instruct",
    revision="3d06de33e750be89cf13630274d90fcee81d128f",
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=8,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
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
| Trn2                   | TP 8, LNC 1 (device results pending)  | Not tested       |

"Not tested" means untested, not known to fail. The code in this folder
targets vLLM Neuron 0.32.0.1.3.0 only.

## Example Checkpoints

- <https://huggingface.co/OpenMOSS-Team/MOSS-Audio-4B-Instruct/tree/3d06de33e750be89cf13630274d90fcee81d128f>
  — the target checkpoint, at revision
  `3d06de33e750be89cf13630274d90fcee81d128f`, which the tests pin. Its
  `config.json` nests the Qwen3 decoder config under `language_config` and the
  audio encoder config under `audio_config`, and keeps `tie_word_embeddings`
  (false) and `dtype` (`bfloat16`) at the top level. The model card gives the
  Apache License 2.0.

Other MOSS-Audio checkpoints are untested. The config and the factory reject
what this implementation does not cover, for example a text model type other
than `qwen3`, a sliding window, an attention bias, RoPE scaling, a
quantization other than BF16, an FP8 KV cache or a TP degree that does not fit
the heads; `src/README.md` lists every check under Limits.

## Testing

The integration test serves the model through vLLM on Neuron at TP 8 and LNC
1 and validates its logits against a HuggingFace reference of the text
decoder: the HF `Qwen3ForCausalLM` built from the checkpoint's
`language_config`, with the `language_model.*` tensors and `lm_head.weight`.
It runs two short prompts (6 and 11 tokens) with 16 generated tokens each, at
batch 1 and batch 4 and a 2048-token model length, and asserts
`result.passed` of `multi_prompt_logit_validation`. It needs 8 NeuronCores of
one `trn2.48xlarge`:

```bash
pytest contrib/models/moss_audio/test/integration/test_model.py \
    -v -s --timeout=10800
```

The integration test does not need the `pip install`: it registers the
factory itself, and vLLM's engine core and workers inherit the registration
through the default `fork` start method, so the test fails early if
`VLLM_WORKER_MULTIPROC_METHOD` is anything else.

The tests read the pinned checkpoint from `MOSS_AUDIO_CHECKPOINT_PATH` (a
local snapshot) when it is set, and from the HuggingFace Hub otherwise. They
load this folder's code by file location through `test/_local_src.py`, so
nothing needs to be on `sys.path`. Collect one contrib model per pytest
invocation, or pass `--import-mode=importlib`.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device and reads only the configs (with the
remote-code config file), the index and the tokenizer of the checkpoint, not
its weights:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory as a text generation model.
- `test_config.py`: the text config from each config form, the rejected
  configurations, the TP head layout, and the pinned revision and prompt token
  counts in the tests and this README.
- `test_weight_mapping.py`: the weight mappings against the tensor names of
  the pinned revision; the audio tensors stay unread.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the 4B head layout
  at TP 8 on CPU: weight sharding, and logits against the HF reference
  (three-way) for a padded prefill, a two-chunk segmented prefill and batch-2
  decode.
- `test_tiny_e2e.py`: a tiny checkpoint with the nested config and the
  remote-code config class, served by vLLM at TP 2 on CPU, with logits
  against the HF reference (three-way) in the NKI simulator and through the
  torch fallbacks.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/moss_audio/test/unit -v --timeout=3600
```

This folder has no module tests; the two tiny-model tests check the assembled
decoder on the CPU paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC
(`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`)
on one `trn2.48xlarge` at LNC 1 and TP 8, with the checkpoint at the pinned
revision. It runs the unit tests, the two integration test cases and a serve
smoke: the serve command under Usage, the three prompts
`The capital of France is`, `1, 2, 3, 4, 5,` and `def fibonacci(n):` to
`/v1/completions` with `temperature` 0 and `max_tokens` 32, then one prompt of
about 1,470 tokens with `max_tokens` 512.

### Model configuration

The architecture class is `MossAudioModel` (`src/factory.py` validates the
config and builds `src/model.py`), a dense model with tensor parallelism
only: TP 8 at LNC 1 gives each rank 4 Q heads and 1 KV head, on 8 of the 128
logical NeuronCores of the instance. The BF16 text decoder and `lm_head` are
4.41 billion parameters (8.8 GB), about 1.1 GB per rank of the 12 GiB of HBM
that a rank has at LNC 1. The tested serving configuration is a
2,048-token model length with `--max-num-batched-tokens 2048` (one prefill
step per prompt), one prefill bucket and one decode bucket, prefix caching
off and `"logical_nc_config": 1`.

### Exceptions

- **One tested setup.** TP 8, LNC 1, one `trn2.48xlarge`, vLLM Neuron
  0.32.0.1.3.0. Other TP degrees, LNC 2, Trn3 and other plugin versions are
  untested.
- **Short logit test.** Two prompts of 6 and 11 tokens, 16 generated tokens
  each. Later positions and model lengths above 2,048 (the config allows
  40960) are untested.
- **No audio.** Audio input is not implemented: vLLM Neuron 0.32.0.1.3.0
  sizes each row of its on-device encoder cache as the text hidden size for a
  model without a `vision_config`, while a MOSS-Audio row holds the adapter
  output and 3 DeepStack levels, and it reads a multimodal model's encoder
  budget from `vllm_neuron.model.registry.get_models()`. A contrib folder
  changes neither.
- **Not tested:** quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, decode context-length buckets, LoRA,
  speculative decoding, non-greedy on-device sampling and a dataset accuracy
  evaluation.
- **Completions only.** The chat template and `/v1/chat/completions` are
  untested, as are other MOSS-Audio checkpoints.
- **Offline example not run as written.** The integration test builds
  `LLM(...)` with the same TP, LNC, model length and prefill bucket, but from a
  local snapshot.
