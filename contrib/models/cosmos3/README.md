# Cosmos3 (text decoder, Cosmos3-Nano)

This folder serves the text path of Cosmos3 with vLLM on AWS Trainium through
the `vllm-neuron` plugin: the text decoder and the LM head of
`nvidia/Cosmos3-Nano`, in BF16. The text decoder is the Qwen3-VL text decoder:
36 layers, GQA attention (32 Q heads, 8 KV heads, head_dim 128) with a
per-head RMSNorm on Q and K, a SiLU gated MLP, a separate LM head and
interleaved M-RoPE, which is equal to 1D RoPE for text input. The vision tower
and the generation tower of the checkpoint (the video, sound and action
outputs) are not implemented: the model takes text in and gives text out.
`src/README.md` describes the architecture, the checkpoint layout and the
kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/cosmos3
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Cosmos3ForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `Cosmos3ForConditionalGeneration` (its Qwen3-VL
based model, which takes image and video input). This registration replaces
it for every checkpoint with that architecture while the package is
installed. The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal processor for the model
  and serves the checkpoint as a text model. The vision tower
  (`vision_encoder/`) is not loaded.
- The positions are 1D text positions. For text input, the three M-RoPE
  sections get the same position, so the result is the same as M-RoPE.
- The weights load from the `transformer/` directory of the checkpoint, which
  also holds the generation tower. The loader skips the generation tower
  tensors. For a Hub id it downloads only `transformer/*.safetensors` and
  `transformer/*.json`, at `--revision`.

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 1 on one `trn2.48xlarge`: 8 logical NeuronCores (8
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 32 Q heads and 8 KV heads give each rank 4 Q heads and 1 KV head, and
the BF16 text weights (about 16.4 GB) take about 2.0 GB of the 12 GiB of HBM
of each rank. The model length is 2048 tokens, and a prompt prefills in one
step (`--max-num-batched-tokens` equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs. The integration test raises the
vLLM and Neuron compiler timeouts to these values unless they are set, as a
margin for that compilation:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve nvidia/Cosmos3-Nano \
    --host 127.0.0.1 --port 8000 \
    --revision 45666784803b3a7ad577e0def405f9afcc3bddb2 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

`--host 127.0.0.1` keeps the server on the loopback interface. The
model-specific arguments:

- `--revision` pins the config, the tokenizer and the weights: the weight
  loader of this folder downloads the `transformer/` files of that revision.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` when segmented prefill is off, because a
  later chunk would not see the earlier ones. Segmented prefill is untested
  on a device.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "nvidia/Cosmos3-Nano",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="nvidia/Cosmos3-Nano",
    revision="45666784803b3a7ad577e0def405f9afcc3bddb2",
    dtype="bfloat16",
    tensor_parallel_size=8,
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Device results pending (TP 8, LNC 1)  | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/nvidia/Cosmos3-Nano/tree/45666784803b3a7ad577e0def405f9afcc3bddb2>
  — the checkpoint that the tests use, at revision
  `45666784803b3a7ad577e0def405f9afcc3bddb2`, which the tests pin. The model
  card lists the OpenMDW 1.1 license (`license: other`,
  `license_name: openmdw1.1-license`).

Other Cosmos3 checkpoints are untested. The code also builds a checkpoint
with tied embeddings (`tie_word_embeddings` true); that mapping runs only in
the CPU unit tests. The config and the factory reject a config without
`text_config`, a sliding window, an activation other than SiLU, an attention
bias, a RoPE type other than the default, a RoPE scaling factor, an
`mrope_section` that does not sum to `head_dim / 2`, a quantized checkpoint
(`quantization_config`), a quantization other than BF16, a TP degree that
does not divide the Q heads, the intermediate size or the vocabulary, a TP
degree that neither divides the KV heads nor is a multiple of them, and a
chunked prefill without segmented prefill. The weight load rejects a
`transformer/` tensor that is neither a text tensor nor a generation tower
tensor.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `COSMOS3_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise. The unit tests read only small files of the checkpoint: the
`config.json`, the two safetensors indexes (`model.safetensors.index.json` and
`transformer/diffusion_pytorch_model.safetensors.index.json`) and the
tokenizer files.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 1 and validates its logits against the HF reference, with two short
text prompts and 16 generated tokens each at a 2048-token model length, batch
1 and batch 4. The reference is transformers'
`Cosmos3OmniForConditionalGeneration`, which loads the checkpoint in its own
layout, with text-only input. The test asserts `result.passed` of
`multi_prompt_logit_validation`. It needs 8 NeuronCores of one
`trn2.48xlarge`. The test registers the architecture in its own process and
fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/cosmos3/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory (a text generation model, with no
  multimodal or M-RoPE interface), and the pinned revision in the tests and
  both READMEs.
- `test_config.py`: the text config of the pinned checkpoint from each config
  form (a dict, a path, and transformers' `Cosmos3OmniConfig`), the rejected
  configurations, the TP head layout, the prefill chunking rule, and the
  resolution of the `transformer/` directory for a local snapshot, a Hub id
  and `--load-format dummy`.
- `test_weight_mapping.py`: the weight mappings against the checkpoint
  indexes of the pinned revision: every text tensor maps to one parameter,
  only the generation tower tensors of `transformer/` stay unmapped, and every
  mapped tensor is in a file that the loader downloads.
- `test_tiny_model_cpu.py`: a tiny random checkpoint in the Cosmos3 layout
  with the head geometry of Cosmos3-Nano on 8 CPU ranks (TP 8). It checks that
  the shards of the production `load_weights` put back together give the
  checkpoint, and that the logits match transformers'
  `Cosmos3OmniForConditionalGeneration` (FP32 and BF16, three-way) for a
  padded prefill (the padding slots of -1 do not reach the last KV block), a
  two-chunk segmented prefill and batch-2 decode steps.
- `test_engine_cpu.py`: a tiny random checkpoint in the Cosmos3 layout with
  the full vocabulary and the tokenizer of the pinned checkpoint, served by a
  vLLM `LLM(...)` engine in CPU mode at TP 4 with the logit-test arguments. It
  checks that vLLM serves the checkpoint as a text model, and that the raw
  logits of 4 generated tokens for each of the two test prompts match
  transformers' `Cosmos3OmniForConditionalGeneration` along the generated
  tokens (FP32 and BF16, three-way). `test_tiny_model_cpu.py` checks the
  TP 8 shards and logits.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/cosmos3/test/unit -v --timeout=1800
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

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

### Exceptions

- **Not tested on device:** TP degrees other than 8, LNC 2 (or a preset
  `NEURON_LOGICAL_NC_CONFIG=2`), Trn3, and vLLM Neuron versions other than
  0.32.0.1.3.0.
- **Context length:** logit accuracy is validated only for the two short test
  prompts and their 16 generated tokens; longer contexts under the 2,048-token
  `max_model_len` are untested. A `--max-model-len` above 2,048 (up to the
  262,144 of `config.json`) is untested.
- **Not tested:** logit-test batch sizes other than 1 and 4, segmented
  prefill on a device (CPU unit test only), prefix caching, LoRA, speculative
  decoding and non-greedy sampling.
- **Not implemented:** image and video input (the vision tower in
  `vision_encoder/`), the video, sound and action outputs of the generation
  tower, quantized weights and an FP8 KV cache.
- **No dataset evaluation and no performance figures.**
