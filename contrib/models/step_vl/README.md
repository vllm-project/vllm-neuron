# Step3-VL (text decoder, Step3-VL-10B)

Serve the text path of Step3-VL (`stepfun-ai/Step3-VL-10B`) with vLLM on AWS
Trainium through the `vllm-neuron` plugin: the text decoder and the `lm_head`,
in BF16. The decoder is a dense Qwen3 decoder (36 layers, GQA with 32 Q heads
and 8 KV heads, per-head RMSNorm on Q and K before RoPE). The vision encoder,
its two downsamplers and the projector are not implemented, so the model takes
text in and gives text out. `src/README.md` describes the architecture and the
kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/step_vl
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `StepVLForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process. `vllm serve` and `LLM(...)`
then find the architecture with no other setup.

vLLM has its own multimodal class for `StepVLForConditionalGeneration` (image
and text input), and this registration replaces it while the package is
installed. The factory does not implement vLLM's multimodal interface, so vLLM
serves the checkpoint as a text model: a request with an image is not
accepted, and the weight loading skips the vision encoder and the projector.

The top-level config class of the checkpoint is remote code
(`configuration_step_vl.py`), so the commands below pass
`--trust-remote-code`; the checkpoint's modeling code is not used.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs. Raise the start, compile and
execution timeouts of vLLM and the Neuron compiler to the values that the
integration test sets:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve stepfun-ai/Step3-VL-10B \
    --host 127.0.0.1 --port 8000 \
    --revision 5026053b0c2f5dfaa08fc2d149384162c3c8bca1 \
    --trust-remote-code \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

`--host 127.0.0.1` keeps the server on the loopback interface. The
model-specific arguments:

- `--tensor-parallel-size 8` gives each rank 4 Q heads and 1 KV head.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. Without segmented prefill (`kv_segment_size_buckets`)
  the factory rejects a smaller value, because a later chunk would not see the
  earlier ones.
- `"logical_nc_config": 1` sets LNC 1 explicitly. It is the vLLM Neuron 0.32
  default, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the default branch, so
  to serve the weights of the pinned revision, download that revision and pass
  its local directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "stepfun-ai/Step3-VL-10B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="stepfun-ai/Step3-VL-10B",
    revision="5026053b0c2f5dfaa08fc2d149384162c3c8bca1",
    trust_remote_code=True,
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

The integration test builds `LLM(...)` with these arguments (`max_num_seqs`
and the decode bucket set to its batch size) plus its logit-capture settings;
this example was not run as written.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)       | 2.33 and earlier |
| ---------------------- | ------------------------------------- | ---------------- |
| Trn3                   | Not tested                            | Not tested       |
| Trn2                   | Device results pending (TP 8, LNC 1)  | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/stepfun-ai/Step3-VL-10B/tree/5026053b0c2f5dfaa08fc2d149384162c3c8bca1>
  at revision `5026053b0c2f5dfaa08fc2d149384162c3c8bca1`, which the tests pin.
  The model card's license is Apache 2.0.

Other Step3-VL checkpoints are untested. The config and the factory reject a
text model type other than `qwen3`, tied embeddings, a sliding window
(`use_sliding_window` or a `layer_types` entry other than `full_attention`),
an attention bias, an activation other than SiLU, a RoPE type other than
`default`, a text config without `rope_theta`, a quantization other than
BF16, a TP degree that does not divide the heads, the intermediate size or
the vocabulary, and a chunked prefill without segmented prefill.

## Testing

The tests read the pinned checkpoint from `STEP_VL_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise. They load this folder's code by file location through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor the `pip install`. Every contrib model has a
`test/integration/test_model.py`, so collect one model per pytest invocation,
or pass `--import-mode=importlib`.

The integration test builds a vLLM engine with `LLM(...)` at TP 8 and LNC 1
and validates its logits against a HuggingFace reference, with two short
prompts and 16 generated tokens each, at batch 1 and batch 4. It needs 8
NeuronCores of one `trn2.48xlarge`:

```bash
pytest contrib/models/step_vl/test/integration/test_model.py \
    -v -s --timeout=7200
```

The test registers the architecture in its own process, so it fails early
unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`. It asserts
`result.passed`. The HF reference is transformers' `Qwen3ForCausalLM` with the
checkpoint's text decoder and `lm_head` tensors, because the installed
transformers has no `step_robotics` model type; for text input, the
checkpoint's own model runs the same Qwen3 decoder and head. The model scores
151,936 ids and the tokenizer has 151,643 base tokens, so the test packs the
logits with its own `_full_vocab_generate_fn` instead of the plugin's
`create_offline_vllm_generate_fn`; the comparison and the tolerance map are
the plugin's.

### Unit tests

`test/unit/` needs no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not a
  pooling or multimodal model).
- `test_config.py`: the config of the pinned checkpoint from each config form,
  the rejected configurations, the TP head layout, and the pinned revision in
  the tests and this README.
- `test_weight_mapping.py`: the weight mappings against the checkpoint index
  of the pinned revision.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the head geometry of
  Step3-VL-10B on 8 CPU ranks (TP 8). It checks that the loaded shards put
  back together give the checkpoint, and that the logits match the HF
  reference (FP32 and BF16, three-way) for a padded prefill, a two-chunk
  segmented prefill and batch-2 decode steps.
- `test_tiny_vllm_cpu.py`: the same tiny checkpoint, with the checkpoint's
  remote config class, served through vLLM's `LLM(...)` at TP 2 on Model
  Runner V2 and on Model Runner V1 (`enforce_eager=True`). The raw logits of
  4 greedy steps match the HF reference (FP32 and BF16, three-way).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/step_vl/test/unit -v --timeout=1800
```

On the host CPU (no Neuron device) with vLLM Neuron 0.32.0.1.3.0: 21 passed.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

Device results pending. The run uses the vLLM Neuron 0.32.0.1.3.0 DLC
(`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04`)
on one `trn2.48xlarge` at LNC 1 and TP 8 (8 of its 128 logical NeuronCores),
with the checkpoint at the pinned revision. It runs the unit tests, the two
integration test cases and a serve smoke: the serve command under Usage, the
three prompts `The capital of France is`, `1, 2, 3, 4, 5,` and
`def fibonacci(n):` to `/v1/completions` with `temperature` 0 and
`max_tokens` 32, then one prompt of about 1,470 tokens with `max_tokens` 512.

### Model configuration

The architecture class is `StepVLForConditionalGeneration` (`src/factory.py`
validates the config and builds `src/model.py`), a dense BF16 text decoder.
The configuration under test is TP 8 at LNC 1 on one `trn2.48xlarge`, a
2,048-token model length with a 2,048-token batched-token limit (one-step
prefill), one prefill bucket, one decode batch bucket (1 or 4 in the test, 4
in the server) and prefix caching off.

### Exceptions

- **Not implemented:** image input (the vision encoder, the downsamplers and
  the projector), quantized weights, FP8 KV cache, LoRA. vLLM Neuron
  0.32.0.1.3.0 reads the encoder-cache layout of a multimodal model only for
  the models in `vllm_neuron/model/registry.py`.
- **Device:** TP 8 at LNC 1 only. The CPU unit tests run a tiny model at TP 8
  and TP 2 and check the TP 1, 4 and 16 head layouts; LNC 2, Trn3, other vLLM
  Neuron and Neuron SDK versions are untested.
- **Context and batches:** the logit test validates two short prompts (6 and
  11 tokens, 16 generated tokens each, 27 positions at most) at model length
  2,048, batch 1 and 4. Logit accuracy for longer contexts, model lengths
  above 2,048 (up to the checkpoint's 65,536) and other batch sizes are
  untested.
- **Untested on Neuron:** prefix caching, segmented (chunked) prefill (CPU unit
  tests only), non-greedy sampling, speculative decoding.
- **Also untested:** other checkpoints, `/v1/chat/completions` and the chat
  template, and logit accuracy with async scheduling.
- **No dataset evaluation (accuracy-benchmark score) and no performance figures.**
