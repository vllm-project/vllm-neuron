# BAGEL (Text, BAGEL-7B-MoT)

Serve the text path of BAGEL (`ByteDance-Seed/BAGEL-7B-MoT`) with vLLM on AWS
Trainium through the `vllm-neuron` plugin: the language model and the LM head,
in BF16. The language model is a Qwen2 decoder with 28 layers, hidden size
3584, GQA attention (28 Q heads, 4 KV heads, head_dim 128) with a bias on Q, K
and V and a per-head RMSNorm on Q and K before RoPE (`qk_norm`), a SiLU gated
MLP of size 18944, RoPE with theta 1e6 and a separate LM head over 152,064 ids.
Each layer of the checkpoint has understanding and image generation weights;
text generation uses the understanding weights. The SigLIP vision tower, the
connector, the VAE and the image generation path are not implemented: the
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
pip install -e contrib/models/bagel
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `BagelForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process. `vllm serve` and `LLM(...)`
then find the architecture with no other setup.

vLLM has its own `BagelForConditionalGeneration` class, which takes image
input. While this package is installed, the registration replaces it for every
checkpoint with that architecture:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal processor and serves the
  checkpoint as a text model.
- The weight loading reads the understanding weights of the language model
  and the LM head. It skips the vision tower (`vit_model.*`), the connector,
  the vision position table and, as vLLM's class does, the generation weights
  (`*_moe_gen`), the VAE and the other image generation tensors.

Both classes apply the per-head QK RMSNorm that `llm_config` sets
(`qk_norm: true`).

The commands below use tensor parallelism 4 at LNC 1 on one `trn2.48xlarge`
(4 of its 128 logical NeuronCores): 7 Q heads and 1 KV head per rank, and
about 3.8 GB of BF16 weights per rank, of the 12 GiB of HBM of a logical core.

### Serve with the OpenAI-compatible server

The first start compiles the model graphs. The integration test raises the
start, compile and execution timeouts of vLLM and of the Neuron compiler to
these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve ByteDance-Seed/BAGEL-7B-MoT \
    --host 127.0.0.1 --port 8000 \
    --revision 5019f57d168e5816e8f3f701b17cc816bb7cf24b \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. Without segmented prefill (`kv_segment_size_buckets`)
  the factory rejects a smaller value, because a later chunk would not see the
  earlier ones. Segmented prefill is untested on a device.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `"on_device_sampling_config": {"all_greedy": true}` compiles the greedy
  on-device sampler of the integration test, so every request is decoded
  greedily. Non-greedy sampling is untested.
- The bucket lists compile one prefill size and one decode batch size.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the default branch, so
  to serve the weights of the pinned revision, download that revision and pass
  its local directory as the model.

Then send a chat request. `/v1/chat/completions` formats the messages with
the chat template in the checkpoint's `tokenizer_config.json`, which frames
each turn with `<|im_start|>` and `<|im_end|>`:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "ByteDance-Seed/BAGEL-7B-MoT",
        "messages": [{"role": "user", "content": "The capital of France is"}],
        "max_tokens": 32,
        "temperature": 0
    }'
```

BAGEL's own inference code frames every text input as an `<|im_start|>` ...
`<|im_end|>` turn. A plain prompt without these markers, as a
`/v1/completions` request sends it, gets a degenerate greedy continuation
from this checkpoint: for the integration test prompt
`The color of the sky is`, the HF FP32 reference of the test gives ` is`
sixteen times.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="ByteDance-Seed/BAGEL-7B-MoT",
    revision="5019f57d168e5816e8f3f701b17cc816bb7cf24b",
    dtype="bfloat16",
    tensor_parallel_size=4,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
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
messages = [{"role": "user", "content": "The capital of France is"}]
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
| Trn2                   | Device results pending (TP 4, LNC 1)  | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only.

## Example Checkpoints

- <https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT/tree/5019f57d168e5816e8f3f701b17cc816bb7cf24b>
  — the checkpoint of the tests, pinned at revision
  `5019f57d168e5816e8f3f701b17cc816bb7cf24b`. The model card's license is
  Apache 2.0. The model reads `ema.safetensors`, which holds the language
  model; the VAE weights in `ae.safetensors` are not used.

Other BAGEL checkpoints are untested. The config and the factory reject a
model type other than `bagel`, an `llm_config` without `qk_norm: true`, tied
embeddings, a sliding window, an activation other than SiLU, a RoPE type other
than `default`, a checkpoint dtype or quantization other than BF16, an
`encoder_neuron_config`, a TP degree that does not fit the heads, the
intermediate size and the vocabulary (TP 1, 2 and 4 pass), and a chunked
prefill without segmented prefill.

## Testing

The tests load this folder's code by file location (`test/_local_src.py`), so
they need neither the repository root on `sys.path` nor a particular working
directory. Contrib models use the template's test file names, and pytest's
default `prepend` import mode keys a test module on its basename, so collect
one model per invocation or pass `--import-mode=importlib`. The tests read the
pinned checkpoint from `BAGEL_CHECKPOINT_DIR` (a local snapshot of the pinned
revision) when it is set, and from the HuggingFace Hub otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 4
and LNC 1 and validates its logits against the HF reference of the language
model (the HF `Qwen3ForCausalLM` with the QKV bias, a zero output projection
bias and the understanding tensors), with two short prompts (6 and 11 tokens)
and 16 generated tokens each at a 2048-token model length, batch 1 and batch
4. It asserts `result.passed` of `multi_prompt_logit_validation` and, for
every prompt, the per-prompt checks `pp_max_linf_1.5x` and `pp_max_l2_1.5x`
(the largest L-inf and L2 errors against FP32 are below 1.5x those of the CPU
BF16 reference). It needs 4 NeuronCores of one `trn2.48xlarge`. The test
registers the architecture in its own process, so
`VLLM_WORKER_MULTIPROC_METHOD` must be unset or `fork`:

```bash
VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/bagel/test/integration/test_model.py \
    -v -s --timeout=14400
```

### Unit tests (CPU mode)

`test/unit/` runs with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not
  a pooling or multimodal model).
- `test_config.py`: the text config of the pinned checkpoint from each config
  form, the rejected configurations, the TP head layout, and the pinned
  revision in the tests and this README.
- `test_weight_mapping.py`: against the checkpoint index of the pinned
  revision, every understanding tensor of the language model and the LM head
  is read, and no generation, vision or VAE tensor.
- `test_components.py`: the float32-output projection and MLP helpers against
  float64 references, the CTE kernel limits of each MLP chunk at TP 4, and
  the layout helpers.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the head geometry
  of BAGEL-7B-MoT on 4 CPU ranks (TP 4): the weight shards put back together
  give the checkpoint, and the logits match the HF reference (FP32 and BF16,
  three-way) for a padded prefill, a two-chunk segmented prefill and batch-2
  decode steps.
- `test_engine_cpu.py`: a tiny random checkpoint with the full vocabulary and
  the tokenizer of the pinned checkpoint, served by `LLM(...)` in CPU mode at
  TP 4 with the logit-test arguments: vLLM serves it as a text model, and the
  raw logits of 4 generated tokens for each test prompt match the HF
  reference (FP32 and BF16, three-way).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/bagel/test/unit -v --timeout=1800
```

Result on a CPU host with vLLM Neuron 0.32.0.1.3.0: 28 passed, 0 failed, 0
skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled language model on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

The environment, results, logit validation and serve smoke of the Trn2 run
are pending.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `BagelForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Language model (understanding weights) and LM head, BF16 |
| Parallelism | TP 4 at LNC 1 on one `trn2.48xlarge` (7 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test uses two short prompts (6 and 11 tokens) with 16 generated tokens each |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/bagel` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 4 at LNC 1 on one `trn2.48xlarge` is tested. TP 1 and TP 2, which
  the model also accepts, and LNC 2 are untested. The CPU unit tests build the
  head geometry of the checkpoint at TP 4 only.
- No Trn3 run, and no vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers only the two short prompts. Longer contexts up to the
  2048-token model length, and model lengths above 2048 tokens (up to the
  checkpoint's `max_position_embeddings` of 32768), are untested.
- Image input, image generation and the vision tower are not implemented.
- The serve smoke sends plain `/v1/completions` prompts, which this
  checkpoint continues degenerately (see Usage). `/v1/chat/completions` and
  the chat template of the checkpoint are untested on a device.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, decode context-length buckets, LoRA,
  speculative decoding, non-greedy on-device sampling, host sampling
  (`"on_device_sampling_config": null`), and a dataset accuracy evaluation.
- The offline `LLM(...)` example is not run as written. The integration test
  builds its engine with the same TP, LNC, lengths and buckets, plus the
  logit-validation arguments.
- Other BAGEL checkpoints are untested.
