# HyperCLOVAX-SEED-Vision (text decoder, HyperCLOVAX-SEED-Vision-Instruct-3B)

This folder serves the text path of HyperCLOVAX-SEED-Vision with vLLM on AWS
Trainium through the `vllm-neuron` plugin: the text decoder and the `lm_head`
of `naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B`, in BF16. The
decoder is a dense Llama decoder with 32 layers, hidden size 3072, GQA
attention (24 Q heads, 8 KV heads, head_dim 128) without bias, a SiLU gated
MLP of size 7168, RMSNorm, unscaled 1D RoPE (theta 1e8) and an `lm_head` tied
to the token embedding over 110,592 ids. The SigLIP vision tower, the
C-Abstractor projector and the image newline embedding are not implemented:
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
pip install -e contrib/models/hyperclovax_vision
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
runs in every vLLM process: the front end, the engine core and each Neuron
worker. It registers two things:

- The factory of this folder for `HCXVisionForCausalLM`, the architecture in
  the checkpoint's `config.json`. vLLM 0.32.0 has no class for this
  architecture (its model registry lists it as supported until vLLM 0.28.0).
- The config class of `src/hf_config.py` for the model type `hyperclovax_vlm`,
  with `transformers.AutoConfig`. The checkpoint's `config.json` names its
  config class through `auto_map`, which is remote code. `AutoConfig` prefers
  a registered class from outside the `transformers` package over an
  `auto_map` entry, so vLLM parses the config with this class and does not
  run the remote code. `--trust-remote-code` is not needed, and the command
  below does not pass it.

`vllm serve` and `LLM(...)` then find the architecture with no other setup.
The model takes text input only. The factory does not implement vLLM's
multimodal interface, so vLLM creates no multimodal config for the model and
serves the checkpoint as a text model. The weight loading reads the text
decoder and skips the vision tower, the projector and `image_newline`.

The configuration of the tests and of the commands below is tensor
parallelism 4 at LNC 1 on one `trn2.48xlarge`: 4 logical NeuronCores (4
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 24 Q heads and 8 KV heads give each rank 6 Q heads and 2 KV heads. The
checkpoint stores FP32 tensors; the model loads them in BF16
(`--dtype bfloat16`), which is about 1.8 GB of text decoder and `lm_head`
weights per rank (computed from the tensor shapes) in the 12 GiB of HBM of
each rank. The model length is 2048 tokens, and a prompt prefills in one step
(`--max-num-batched-tokens` equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B \
    --host 127.0.0.1 --port 8000 \
    --revision a78900bdac94cabc4648fe42c9ed31c3f4d522bd \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--dtype bfloat16` serves the FP32 checkpoint in BF16. The config rejects
  another text dtype.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on
  (`kv_segment_size_buckets`), because a later chunk would not see the
  earlier ones. Segmented prefill is untested on a device.
- `--max-model-len` up to 131072 (`max_position_embeddings`) is accepted.
  Lengths above 2048 are untested.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--no-enable-prefix-caching` and `--no-async-scheduling` keep the setup of
  the integration test.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the Hub's default
  branch (it downloads them without a revision). To serve the weights of the
  pinned revision, download that revision and pass its local directory as the
  model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B",
    revision="a78900bdac94cabc4648fe42c9ed31c3f4d522bd",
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
`VLLM_NEURON_CPU_MODE=1` in the environment. See the top-level `README.md` for
the `VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3                   | Not tested                      | Not tested       |
| Trn2                   | Device results pending (TP 4, LNC 1) | Not tested  |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Vision-Instruct-3B/tree/a78900bdac94cabc4648fe42c9ed31c3f4d522bd>
  — the checkpoint that the tests use, at revision
  `a78900bdac94cabc4648fe42c9ed31c3f4d522bd`, which the tests pin. The model
  card's metadata lists the license as `other` (`license_name:
  hyperclovax-seed`) and links to the `LICENSE` file of the repository. Read
  it before use.

Other HyperCLOVAX-SEED-Vision checkpoints are untested. The config and the
factory reject a text model type other than `llama`, an activation other
than SiLU, a RoPE scaling, a projection bias, an untied `lm_head`, a
`logits_scaling` other than 1.0, a text dtype other than bfloat16, a
quantization other than BF16, an FP8 or packed FP8 KV cache, attention, MLP,
embedding or LM head data parallelism, decode context parallelism, an
`encoder_neuron_config`, a TP degree that does not shard the heads, the
intermediate size or the vocabulary, and a chunked prefill without segmented
prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `HCX_VISION_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
at the pinned revision otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 4
and LNC 1 from a local snapshot of the pinned revision and validates its
logits against the HF reference (the `transformers` `LlamaForCausalLM` with
the `language_model.*` tensors of the checkpoint and the `lm_head` tied to the
token embedding, which is the language model that the checkpoint's own model
runs on a text-only prompt), with two short prompts and 16 generated tokens
each at a 2048-token model length, batch 1 and batch 4. It asserts
`result.passed` of `multi_prompt_logit_validation`. It needs 4 NeuronCores of
one `trn2.48xlarge`. The test registers the config class and the architecture
in its own process and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is
unset or `fork`:

```bash
VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hyperclovax_vision/test/integration/test_model.py \
    -v -s --timeout=10800
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()` of the architecture and the config class, the config parse
  without the checkpoint's remote code (with and without
  `trust_remote_code`, through `transformers` and through vLLM), and vLLM's
  view of the factory (a text generation model, not a pooling or multimodal
  model). It also checks that the tests and the READMEs pin the same revision.
- `test_config.py`: the config of the pinned checkpoint from each config form
  (including the `transformers` config of the registered class), the rejected
  configurations, the TP degrees, and the prefill, KV cache dtype and decode
  context parallel checks of the factory.
- `test_weight_mapping.py`: the weight mapping against the tensor names and
  shapes of the pinned checkpoint, and the attention loaders at TP 1, 2, 4
  and 8 against an independent reference.
- `test_tiny_model_cpu.py`: a tiny random FP32 checkpoint with the text
  decoder geometry of HyperCLOVAX-SEED-Vision-Instruct-3B on 4 CPU ranks
  (TP 4). It checks that the shards of the production `load_weights` put back
  together give the checkpoint, and that the logits match the HF reference
  (FP32 and BF16, three-way) for a padded prefill, a two-chunk segmented
  prefill and batch-2 decode steps.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/hyperclovax_vision/test/unit -v --timeout=1800
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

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

- **Image input.** The vision tower, the projector and the image newline
  embedding are not implemented. A request with an image is not supported.
- **Other tensor-parallel sizes.** TP 4 is the only device setup. TP 4 also
  runs in the CPU tests; TP 1, 2 and 8 are built only in the loader tests and
  are untested on a device.
- **LNC 2, Trn3, and other plugin versions** are untested.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 6 and 11 tokens with 16 generated tokens (27 positions at most)
  under a 2,048-token `max_model_len`. Logit accuracy for longer sequences, up
  to the 2,048 positions, is untested; the long-prompt serve smoke checks only
  the prompt and completion lengths, not the output.
- **Context beyond 2,048 tokens.** `max_position_embeddings` is 131,072, and
  every length above 2,048 is untested.
- **Chunked and segmented prefill.** Every device test sets
  `max_num_batched_tokens` to `max_model_len`, so each prompt prefills in one
  step. The segmented prefill path runs only in the CPU test. Without
  segmented prefill, the factory rejects `max_num_batched_tokens` below
  `max_model_len`.
- **Prefix caching** is untested; every test turns it off.
- **Quantization.** BF16 weights only. The factory rejects an FP8 KV cache.
- **Sampling.** The tests use greedy on-device sampling (`"all_greedy":
  true`); non-greedy on-device sampling is untested.
- **Chat template.** The tests send raw prompts. A chat request through the
  checkpoint's chat template is untested.
- **LoRA, speculative decoding, and dataset evaluation** are untested.
