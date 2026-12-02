# Mistral-Small-3.1 (text, Mistral-Small-3.1-24B-Instruct-2503)

This folder serves the text path of Mistral-Small-3.1 with vLLM on AWS
Trainium through the `vllm-neuron` plugin: the text decoder and the `lm_head`
of `mistralai/Mistral-Small-3.1-24B-Instruct-2503`
(`Mistral3ForConditionalGeneration`), in BF16. The decoder is a dense Mistral
decoder with 40 layers, hidden size 5120, GQA attention (32 Q heads, 8 KV
heads, head_dim 128) without bias, a SiLU gated MLP of size 32768, RMSNorm,
unscaled 1D RoPE (theta 1e9), full causal attention on every layer, and a
separate `lm_head` over 131,072 ids. The Pixtral vision tower and the
multimodal projector are not implemented: the model takes text in and gives
text out. `src/README.md` describes the architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/mistral3
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Mistral3ForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `Mistral3ForConditionalGeneration`, which also
takes images. This registration replaces it while the package is installed.
The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal config for the model and
  serves the checkpoint as a text model. vLLM rejects a request with an image
  (`ValueError: Multi-modal processor not available for text-only models`).
- The weight loading reads the text decoder and the `lm_head` from the
  HuggingFace-format shards (`model-0000N-of-00010.safetensors`, listed in
  `model.safetensors.index.json`). It skips the vision tower and the projector
  tensors, and it does not read `consolidated.safetensors`, the second copy of
  the weights in the Mistral format.
- A prompt prefills in one step. The factory refuses segmented prefill, a
  `--max-num-batched-tokens` below `--max-model-len`, and prefix caching,
  because the prefill attention sees only the tokens of its own step.

The configuration of the tests and of the commands below is tensor
parallelism 16 at LNC 1 on one `trn2.48xlarge`: 16 logical NeuronCores (16
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. The 32 Q heads and 8 KV heads give each rank 2 Q heads and 1 KV head
(each KV head is on 2 ranks). The BF16 text decoder and `lm_head` weights are
about 3.0 GB per rank (computed from the tensor shapes), in the 12 GiB of HBM
of each rank. The model length is 2048 tokens, and a prompt prefills in one
step (`--max-num-batched-tokens` equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=10800 NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve mistralai/Mistral-Small-3.1-24B-Instruct-2503 \
    --host 127.0.0.1 --port 8000 \
    --revision 6422280d08bb8453a133c022ef110d6fdef41559 \
    --config-format hf --tokenizer-mode hf \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--config-format hf --tokenizer-mode hf` read the HuggingFace config and
  tokenizer. The repository also has the Mistral-format files
  (`params.json`, `tekken.json`, `consolidated.safetensors`); the model
  implements the HuggingFace format.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a smaller value.
- `--no-enable-prefix-caching` is required: the factory rejects prefix
  caching.
- `--max-model-len` up to 131072 (`max_position_embeddings`) is accepted.
  Lengths above 2048 are untested.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--no-async-scheduling` keeps the setup of the integration test.
- `--revision` pins the config and the tokenizer. For a Hub id, the weight
  loading of this folder downloads the index shards at the same revision.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="mistralai/Mistral-Small-3.1-24B-Instruct-2503",
    revision="6422280d08bb8453a133c022ef110d6fdef41559",
    config_format="hf",
    tokenizer_mode="hf",
    dtype="bfloat16",
    tensor_parallel_size=16,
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
| Trn2                   | Device results pending (TP 16, LNC 1) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/tree/6422280d08bb8453a133c022ef110d6fdef41559>
  — the checkpoint that the tests use, at revision
  `6422280d08bb8453a133c022ef110d6fdef41559`, which the tests pin. The model
  card lists the license as Apache 2.0.

Other Mistral3 checkpoints are untested. The config and the factory reject a
text config with a sliding window, a RoPE type other than the default, an
activation other than SiLU, a projection bias, a tied `lm_head`, a quantized
checkpoint, a quantization other than BF16, an FP8 or packed FP8 KV cache,
attention, MLP, embedding or LM head data parallelism, decode context
parallelism, speculative decoding, LoRA, a TP degree that does not shard the
heads or the MLP, segmented prefill, a chunked prefill and prefix caching.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `MISTRAL3_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
at the pinned revision otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 16
and LNC 1 from a local snapshot of the pinned revision and validates its
logits against the HF reference (the `transformers`
`Mistral3ForConditionalGeneration` on the host CPU, FP32 and BF16), with two
short prompts and 16 generated tokens each at a 2048-token model length,
batch 1 and batch 4. It asserts `result.passed` of
`multi_prompt_logit_validation`. It needs 16 NeuronCores of one
`trn2.48xlarge`, and about 100 GB of host memory for the FP32 reference. The
test registers the architecture in its own process and fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/mistral3/test/integration/test_model.py \
    -v -s --timeout=18000
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device. It downloads the index,
config and tokenizer files of the pinned revision (no weights) unless
`MISTRAL3_CHECKPOINT_DIR` is set:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, an import-free `src/__init__.py`, and vLLM's view of the
  factory (a text generation model, not a pooling or multimodal model, in
  place of vLLM's own class). It also checks that the tests and the READMEs
  pin the same revision.
- `test_config.py`: the config of the pinned checkpoint (as a dict and as the
  `transformers` config), the rejected configurations, the head split at
  TP 16, and the prefill, KV cache dtype, speculative decoding, LoRA and
  decode context parallel checks of the factory.
- `test_weights.py`: the weight mappings against the index of the pinned
  checkpoint, and the selection of the index shards next to
  `consolidated.safetensors`.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the per-rank head
  geometry of the 24B model at TP 16 (2 Q heads and 1 KV head per rank, each
  KV head on 2 ranks) on 4 CPU ranks (TP 4). It checks that the HF reference
  keeps the separate `lm_head`, that the shards of the production
  `load_weights` put back together give the checkpoint, and that the logits
  of a padded prefill and two decode steps match the HF reference (FP32 and
  BF16, three-way), with the padding writes kept out of the KV cache.
- `test_tiny_e2e_cpu.py`: the same tiny checkpoint served through vLLM on CPU
  at TP 2 with the engine arguments above: two text requests whose raw
  logits match the HF reference, and a rejected request with an image.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/mistral3/test/unit -v --timeout=1800
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC
(`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`)
on one `trn2.48xlarge` at LNC 1 and TP 16.

#### Results

Device results pending. The CPU unit tests: 35 passed, 0 failed.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending: the three prompts `The capital of France is`,
`1, 2, 3, 4, 5,` and `def fibonacci(n):` at `max_tokens` 32 and `temperature`
0, and one long-prompt request (a 1,472-token prompt, `max_tokens` 512) that
checks the prompt and completion lengths only.

### Exceptions

- **Image input.** The Pixtral vision tower and the multimodal projector are
  not implemented. vLLM rejects a request with an image.
- **Other tensor-parallel sizes.** TP 16 is the only device setup. The CPU
  tests run TP 2 and TP 4 on a tiny checkpoint only.
- **LNC 2, Trn3, and other plugin versions** are untested.
- **Contexts longer than the tested prompts.** The logit test validates
  prompts of 7 and 12 tokens with 16 generated tokens (28 positions at most)
  under a 2,048-token `max_model_len`. Logit accuracy for longer sequences, up
  to the 2,048 positions, is untested; the long-prompt serve smoke checks only
  the prompt and completion lengths, not the output.
- **Context beyond 2,048 tokens.** `max_position_embeddings` is 131,072, and
  every length above 2,048 is untested.
- **Chunked and segmented prefill, and prefix caching**, are not supported:
  the factory rejects them.
- **Quantization.** BF16 weights only. The factory rejects an FP8 KV cache.
- **Sampling.** The logit test uses greedy on-device sampling (`"all_greedy":
  true`), and the serve smoke sends greedy requests; non-greedy on-device
  sampling is untested.
- **Chat template.** The tests send raw prompts. A chat request through the
  checkpoint's chat template is untested.
- **LoRA, speculative decoding, and dataset evaluation** are not supported or
  untested.
