# GLM-4.6V (text decoder, GLM-4.6V-Flash)

This folder serves the text path of GLM-4.6V with vLLM on AWS Trainium
through the `vllm-neuron` plugin: the text decoder and the LM head of
`zai-org/GLM-4.6V-Flash`, a `Glm4vForConditionalGeneration` checkpoint, in
BF16. The decoder is a dense decoder with 40 layers, GQA attention (32 Q
heads, 2 KV heads, head_dim 128) with a bias on Q, K and V, four RMSNorms in
each layer (sandwich norms), a SiLU gated MLP, an untied LM head and a
partial M-RoPE (the first 64 of 128 head dims), which is equal to 1D RoPE for
text input. The vision tower is not implemented: the model takes text in and
gives text out. `src/README.md` describes the architecture and the kernel
paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/glm4v
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Glm4vForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `Glm4vForConditionalGeneration` (in
`vllm/model_executor/models/glm4_1v.py`, which takes image and video input).
This registration replaces it for every checkpoint with that architecture
while the package is installed. The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal processor for the
  model and serves the checkpoint as a text model. The vision tower tensors
  of the checkpoint (`model.visual.*`) are not loaded.
- The positions are 1D text positions. For text input, the three M-RoPE
  sections get the same position, so the result is the same as M-RoPE.

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 1 on one `trn2.48xlarge`: 8 logical NeuronCores (8
physical NeuronCores, one Trainium2 chip) of the 128 logical NeuronCores
that the instance has at LNC 1. 32 Q heads and 2 KV heads give each rank 4 Q
heads and 1 KV head; each KV head is on 4 ranks. The BF16 text weights take
about 2.4 GB of the 12 GiB of HBM of each rank. The model length is 2048
tokens, and a prompt prefills in one step (`--max-num-batched-tokens` equals
`--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve zai-org/GLM-4.6V-Flash \
    --host 127.0.0.1 --port 8000 \
    --revision 411bb4d77144a3f03accbf4b780f5acb8b7cde4e \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `"logical_nc_config": 1` sets the LNC degree of the tested setup. It is
  the vLLM Neuron 0.32 default; the command sets it so that the environment
  does not change it.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on
  (`kv_segment_size_buckets`), because a later chunk would not see the
  earlier ones. Segmented prefill is untested.
- The bucket lists compile one prefill size and one decode batch size.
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
        "model": "zai-org/GLM-4.6V-Flash",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="zai-org/GLM-4.6V-Flash",
    revision="411bb4d77144a3f03accbf4b780f5acb8b7cde4e",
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

- <https://huggingface.co/zai-org/GLM-4.6V-Flash/tree/411bb4d77144a3f03accbf4b780f5acb8b7cde4e>
  — the checkpoint that the tests use, at revision
  `411bb4d77144a3f03accbf4b780f5acb8b7cde4e`, which the tests pin. The model
  card gives the license as MIT. The checkpoint is a vision-language model;
  this folder serves only its text path.

Other `Glm4vForConditionalGeneration` checkpoints are untested. The factory
rejects a dtype other than bfloat16, an activation other than SiLU, a RoPE
type other than `default`, a rotary dimension that is odd or larger than
`head_dim`, M-RoPE sections that do not cover the rotary frequencies, a
quantized checkpoint (`quantization_config`), a quantization other than BF16,
a TP degree that does not divide the heads, the MLP or the vocabulary, and a
chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `GLM4V_CHECKPOINT_PATH` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 1 and validates its logits against the HF reference
(`Glm4vForConditionalGeneration` with text-only input), with two short
prompts and 16 generated tokens each at a 2048-token model length, batch 1
and batch 4. It asserts `result.passed` of `multi_prompt_logit_validation`.
It needs 8 logical NeuronCores at LNC 1 of one `trn2.48xlarge`. The test
registers the architecture in its own process and fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/glm4v/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not a
  pooling or multimodal model).
- `test_config.py`: the text config of the pinned checkpoint from each config
  form, the rejected configurations, the prefill chunking check, the TP
  degrees that the model accepts and rejects, and the pinned revision in the
  tests and the READMEs.
- `test_components.py`: the Q/K RoPE permutation against the HF M-RoPE for
  text positions, the RoPE frequencies, the RMSNorm against HF, the fused QKV
  and gate/up loaders at TP 8, the weight mapping against the checkpoint
  index of the pinned revision, the prefill KV write of a padding slot, and
  the segmented-prefill block table.
- `test_tiny_e2e.py`: a tiny random `Glm4vForConditionalGeneration`
  checkpoint served through vLLM in CPU mode at TP 4 (4 Q heads and 1 KV head
  per rank, as the real model at TP 8): two prompts in one batch, prefill and
  decode logits against the HF model in FP32 and BF16 with text-only input.
  It also checks that the incremental HF decode of the golden reference gives
  the logits of one full HF forward.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/glm4v/test/unit -v --timeout=1800
```

With vLLM Neuron 0.32.0.1.3.0 on a host CPU, the unit tests give 49 passed,
0 failed and 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_e2e.py` checks the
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
| Architecture class | `Glm4vForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Text decoder and untied LM head, BF16 |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (4 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test uses two short prompts |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/glm4v` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 8 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees and LNC 2 are untested on a device; the CPU unit tests run TP 4
  with a tiny checkpoint.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers only the two short prompts plus 16 generated tokens.
  Longer contexts are untested by the logit test: the long-prompt serve smoke
  checks only the generated text of one prompt of 1,280 to 1,472 tokens.
  Model lengths above 2048 tokens are untested; the checkpoint's
  `max_position_embeddings` is 131072.
- Image and video input are not implemented.
- Only `/v1/completions` is exercised. The chat template of the checkpoint and
  `/v1/chat/completions` are untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill, decode context-length buckets, LoRA, speculative
  decoding, non-greedy on-device sampling, and a dataset accuracy evaluation.
- The offline `LLM(...)` example in Usage was not run as written. The
  integration test builds its engine with the same TP, LNC, lengths and
  buckets, plus the logit-validation arguments and its own registration.
- Other `Glm4vForConditionalGeneration` checkpoints are untested.
