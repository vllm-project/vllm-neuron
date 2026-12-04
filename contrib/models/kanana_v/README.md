# Kanana-1.5-V (text decoder, kanana-1.5-v-3b-instruct)

Serve the text path of `kakaocorp/kanana-1.5-v-3b-instruct` (the Llama text
decoder and its `lm_head`, in BF16) with vLLM on AWS Trainium through the
`vllm-neuron` plugin. The Qwen2-VL vision encoder and the C-Abstractor
projector are not implemented: the model takes text in and gives text out.
The implementation is in `src/`, and `src/README.md` describes the
architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/kanana_v
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
runs in every vLLM process (the front end, the engine core and each Neuron
worker) and registers two things:

- The factory of this folder for `KananaVForConditionalGeneration`, the
  architecture in the checkpoint's `config.json`. vLLM ships its own class for
  this architecture, which takes text and image input. While the package is
  installed, this registration replaces it with the Neuron text decoder, so
  vLLM does not accept image input for the architecture.
- The config class of `src/hf_config.py` for the model type `kanana-1.5-v`,
  with `transformers.AutoConfig`. The checkpoint names its config class
  through `auto_map` (remote code); `AutoConfig` prefers the registered class,
  so `--trust-remote-code` is not needed, and the commands below do not pass
  it. The tokenizer loads from the checkpoint's `tokenizer.json`.

`vllm serve` and `LLM(...)` then find the architecture with no other setup.
The factory does not implement vLLM's multimodal interface, so vLLM serves the
checkpoint as a text model, and the weight loading skips the vision tensors.

The configuration of the tests and of the commands below is tensor
parallelism 4 at LNC 1 on one `trn2.48xlarge`: 4 logical NeuronCores (4
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 32 Q heads and 8 KV heads give each rank 8 Q heads and 2 KV heads. The
BF16 text decoder and `lm_head` weights are about 1.5 GB per rank (computed
from the tensor shapes) in the 12 GiB of HBM of each rank. The model length is
2048 tokens, and a prompt prefills in one step (`--max-num-batched-tokens`
equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the graphs before the engine reports ready. The
integration test raises these timeouts unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve kakaocorp/kanana-1.5-v-3b-instruct \
    --host 127.0.0.1 --port 8000 \
    --revision 2e00ef13ccec2e99459a8eada18a1bfd05bff44b \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--dtype bfloat16` is the dtype of the checkpoint. The config rejects
  another text dtype.
- `--max-num-batched-tokens` equal to `--max-model-len` prefills a prompt in
  one step. Without segmented prefill (`kv_segment_size_buckets`), the
  factory rejects a smaller token budget.
- `"logical_nc_config": 1` sets LNC 1 explicitly. It is the default of vLLM
  Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer only: the vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the default branch. To
  serve the pinned weights, download that revision and pass its local
  directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "kakaocorp/kanana-1.5-v-3b-instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="kakaocorp/kanana-1.5-v-3b-instruct",
    revision="2e00ef13ccec2e99459a8eada18a1bfd05bff44b",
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

- <https://huggingface.co/kakaocorp/kanana-1.5-v-3b-instruct/tree/2e00ef13ccec2e99459a8eada18a1bfd05bff44b>
  — the checkpoint that the tests use, at revision
  `2e00ef13ccec2e99459a8eada18a1bfd05bff44b`, which the tests pin.

License: the model card lists the license as `other` (`license_name:
kanana`) and links to the repository's `LICENSE` file, the Kanana License
Agreement. It is not an open-source license: it restricts use to its use
policy, sets conditions on redistribution, and requires a separate commercial
license to offer the model or derivative works to third parties as a service
(through an API or a cloud platform, as an on-premise or system-integration
deployment, or on a device) or for a provider whose services have more than
10 million monthly active users. Read it before use.

Other Kanana-1.5-V checkpoints are untested. The config and the factory
reject an activation other than SiLU, RoPE scaling, projection bias, a dtype
or quantization other than BF16, an FP8 KV cache, structured outputs, data or
decode context parallelism, and a TP degree that does not shard the heads and
the intermediate size.

## Testing

The integration test builds a vLLM engine with `LLM(...)` at TP 4 and LNC 1
and validates its logits against a HuggingFace reference: `transformers`'
`LlamaForCausalLM` with the checkpoint's `language_model.*` tensors (the
decoder and the untied `lm_head`), which is what the checkpoint's own model
runs on a text-only prompt. It runs two short prompts with 16 generated
tokens each at a 2048-token model length, batch 1 and batch 4, and asserts
`result.passed` of `multi_prompt_logit_validation` (every prompt within the
tolerance map, or the aggregate σ-ratio at most 1.0, or the aggregate
Bhattacharyya check) and, for every prompt, the per-prompt checks
`pp_max_linf_1.5x` and `pp_max_l2_1.5x`: the largest L-inf and L2 errors of the
Neuron logits against FP32 are below 1.5x those of the CPU BF16 reference. It
needs 4 NeuronCores of one `trn2.48xlarge`:

```bash
VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/kanana_v/test/integration/test_model.py \
    -v -s --timeout=10800
```

The test registers the config class and the architecture in its own process,
so it does not need the `pip install`. vLLM's engine core and workers inherit
that registration through the `fork` start method; the test fails early when
`VLLM_WORKER_MULTIPROC_METHOD` is set to anything else.

The tests read the pinned checkpoint from `KANANA_V_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
at the pinned revision otherwise. They load `src/` by file location through
`test/_local_src.py`, so they need no particular working directory. Collect
one contrib model per pytest invocation, or pass `--import-mode=importlib`,
because every contrib model has a `test/integration/test_model.py`.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron device:

- `test_registration.py`: the entry point, `register()` (which replaces vLLM's
  class), the config parse without remote code (through `transformers` and
  through vLLM), vLLM's view of the factory as a text generation model, and
  the pinned revision.
- `test_config.py`: the config of the pinned checkpoint in each form, the
  rejected configurations, the TP degrees, the vocabulary padding and the
  factory's checks.
- `test_weight_mapping.py`: the weight mapping against the tensor names and
  shapes of the pinned checkpoint, the attention loaders at TP 1, 2, 4, 8 and
  16, the padded `lm_head` loader and the pad-logit mask.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the 3B text decoder
  geometry and a vocabulary that TP 4 does not divide, on 4 CPU ranks. It
  checks that the weight shards reassemble the checkpoint and that the logits
  match the HF reference (three-way) for a padded prefill, a two-chunk
  segmented prefill and batch-2 decode.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/kanana_v/test/unit -v --timeout=1800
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

- **Image input.** The Qwen2-VL vision encoder and the C-Abstractor projector
  are not implemented. A request with an image is not supported.
- **Other tensor-parallel sizes.** TP 4 is the only device setup. TP 4 also
  runs in the CPU tests; TP 1, 2, 8 and 16 are built only in the loader tests
  and are untested on a device.
- **LNC 2, Trn3, more than one node, and other plugin versions** are
  untested.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 7 and 12 tokens with 16 generated tokens (28 positions at most)
  under a 2,048-token `max_model_len`. Logit accuracy for longer sequences, up
  to the 2,048 positions, is untested; the long-prompt serve smoke checks only
  the prompt and completion lengths, not the output.
- **Context beyond 2,048 tokens.** `max_position_embeddings` is 32,768, and
  every length above 2,048 is untested.
- **Chunked and segmented prefill.** Every device test sets
  `max_num_batched_tokens` to `max_model_len`, so each prompt prefills in one
  step. The segmented prefill path runs only in the CPU test. Without
  segmented prefill, the factory rejects `max_num_batched_tokens` below
  `max_model_len`.
- **Prefix caching** is untested; every test turns it off.
- **Quantization.** BF16 weights only. The factory rejects an FP8 KV cache.
- **Structured outputs** are rejected: the padded vocabulary of the LM head
  has columns that the structured-output mask does not cover.
- **Sampling.** The tests use greedy on-device sampling (`"all_greedy":
  true`); non-greedy on-device sampling is untested.
- **Chat template.** The tests send raw prompts. A chat request through the
  checkpoint's chat template is untested.
- **LoRA, speculative decoding, and dataset evaluation** are untested.
