# InternVL3 (text decoder, InternVL3-1B-hf)

This folder serves the text path of InternVL3 with vLLM on AWS Trainium
through the `vllm-neuron` plugin: the text decoder and the `lm_head` of
`OpenGVLab/InternVL3-1B-hf`, in BF16. The decoder is a dense Qwen2 decoder
with 24 layers, hidden size 896, GQA attention (14 Q heads, 2 KV heads,
head_dim 64) with a bias on Q, K and V, a SiLU gated MLP of size 4864, RMSNorm,
1D RoPE (theta 1e6) and a separate `lm_head` over 151,674 ids. The InternViT
vision tower and the multimodal projector are not implemented: the model
takes text in and gives text out. `src/README.md` describes the architecture
and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/internvl
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `InternVLForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM maps `InternVLForConditionalGeneration` to its own class (its Intern-S1
model in `vllm/model_executor/models/interns1.py`, which takes image and video
input). This registration replaces that mapping while the package is
installed. The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal config for the model and
  serves the checkpoint as a text model. The weight loading reads the text
  decoder and the `lm_head` and skips the vision tower and the projector.
- The install registers `InternVLForConditionalGeneration` only.
  `InternVLChatModel`, the other InternVL architecture string in vLLM's model
  registry, keeps vLLM's class.

The configuration of the tests and of the commands below is tensor
parallelism 2 at LNC 1 on one `trn2.48xlarge`: 2 logical NeuronCores (2
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 14 Q heads and 2 KV heads give each rank 7 Q heads and 1 KV head; the
model adds one zero Q head on each rank (see `src/README.md`). The BF16 text
decoder and `lm_head` weights take about 0.7 GB of the 12 GiB of HBM of each
rank, with the padding. The model length is 2048 tokens, and a prompt prefills
in one step (`--max-num-batched-tokens` equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve OpenGVLab/InternVL3-1B-hf \
    --host 127.0.0.1 --port 8000 \
    --revision 014c0583a0d4bedf29fbe2dbff4f865eb998e171 \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on
  (`kv_segment_size_buckets`), because a later chunk would not see the
  earlier ones. Segmented prefill is untested on a device.
- `--max-model-len` must be 32768 or less. The checkpoint sets a dynamic RoPE
  scaling with factor 2, so vLLM accepts lengths up to 65536, but the scaling
  changes the RoPE only above 32768 and this model implements unscaled RoPE.
  The factory rejects a longer model length. Lengths above 2048 are untested.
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
        "model": "OpenGVLab/InternVL3-1B-hf",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="OpenGVLab/InternVL3-1B-hf",
    revision="014c0583a0d4bedf29fbe2dbff4f865eb998e171",
    dtype="bfloat16",
    tensor_parallel_size=2,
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
| Trn2                   | Device results pending (TP 2, LNC 1)  | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/OpenGVLab/InternVL3-1B-hf/tree/014c0583a0d4bedf29fbe2dbff4f865eb998e171>
  — the checkpoint that the tests use, at revision
  `014c0583a0d4bedf29fbe2dbff4f865eb998e171`, which the tests pin. The model
  card's metadata lists the license as `other` (`license_name: qwen`, with a
  link to the Qwen2.5 license), and its License section says that the project
  is released under the MIT License and that its Qwen2.5 component is licensed
  under the Qwen License. Read both before use.

Other InternVL checkpoints are untested. The config and the factory reject a
text model type other than `qwen2`, an activation other than SiLU, a sliding
window, a RoPE type other than `default` or `dynamic`, a checkpoint dtype
other than bfloat16, a model length above the unscaled RoPE range, a
quantization other than BF16, an `encoder_neuron_config`, a TP degree that
does not shard the heads, the intermediate size or the vocabulary, and a
chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `INTERNVL_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
at the pinned revision otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 2
and LNC 1 from a local snapshot of the pinned revision and validates its
logits against the HF reference (the `transformers`
`InternVLForConditionalGeneration` of the checkpoint, which runs its Qwen2
language model and `lm_head` on a text-only prompt), with two short prompts
and 16 generated tokens each at a 2048-token model length, batch 1 and batch
4. It asserts `result.passed` of `multi_prompt_logit_validation`. It needs 2
NeuronCores of one `trn2.48xlarge`. The test registers the architecture in its
own process and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or
`fork`:

```bash
VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/internvl/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()` that replaces vLLM's mapping of the architecture, and vLLM's
  view of the factory (a text generation model, not a pooling or multimodal
  model).
- `test_config.py`: the config of the pinned checkpoint from each config form
  (including the `transformers` `InternVLConfig` that the model runner
  passes), the hidden padding, the rejected configurations, the TP degrees,
  the prefill and model length checks, and the pinned revision in the tests
  and the READMEs.
- `test_weight_mapping.py`: the weight mapping against the tensor names and
  shapes of the pinned checkpoint, and the padded attention loaders at TP 1
  and TP 2 against an independent reference.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the text decoder
  geometry of InternVL3-1B on 2 CPU ranks (TP 2). It checks that the shards of
  the production `load_weights` put back together give the checkpoint, and
  that the logits match the HF reference (FP32 and BF16, three-way) for a
  padded prefill, a two-chunk segmented prefill and batch-2 decode steps.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/internvl/test/unit -v --timeout=1800
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending: three short `/v1/completions` prompts with
`max_tokens` 32 and `temperature` 0, and one long prompt of 1,280 to 1,472
tokens with `max_tokens` 512, against the serve command in Usage.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `InternVLForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Qwen2 text decoder and `lm_head`, BF16, hidden size padded from 896 to 1024 |
| Parallelism | TP 2 at LNC 1 on one `trn2.48xlarge` (7 Q heads, padded to 8, and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test uses two short prompts |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/internvl` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 2 at LNC 1 on one `trn2.48xlarge` is the tested setup. TP 1, which
  the code accepts, and LNC 2 are untested on a device.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers only the two short prompts (plus 16 generated
  tokens). Longer contexts are untested by the logit test: the long-prompt
  serve smoke checks only the generated text of one prompt of 1,280 to 1,472
  tokens. Model lengths above 2048 tokens are untested. The checkpoint's
  `max_position_embeddings` is 32768.
- Image and video input are not implemented. vLLM Neuron 0.32.0.1.3.0 reads
  the vision merge factor, the encoder budget and the encoder cache layout of
  a model from the models in its own model list
  (`vllm_neuron/model/registry.py`, read in `vllm_neuron/utils/mm_utils.py`),
  which a contrib folder does not change, so this folder serves the text path
  only.
- Only `/v1/completions` is exercised. The chat template of the checkpoint and
  `/v1/chat/completions` are untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, LoRA, speculative decoding, non-greedy
  on-device sampling, and a dataset accuracy evaluation.
- The offline `LLM(...)` example in Usage was not run as written. The
  integration test builds its engine with the same TP, LNC, lengths and
  buckets from a local snapshot of the pinned revision, plus the
  logit-validation arguments and its own registration.
- Other InternVL checkpoints are untested.
