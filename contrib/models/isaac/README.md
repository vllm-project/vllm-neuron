# Isaac (text decoder, Isaac-0.2-2B-Preview)

This folder serves the text path of Isaac with vLLM on AWS Trainium through
the `vllm-neuron` plugin: the text decoder and the `lm_head` of
`PerceptronAI/Isaac-0.2-2B-Preview`, in BF16. The decoder is a dense Qwen3
decoder with 28 layers, GQA attention (16 Q heads, 8 KV heads, head_dim 128)
with a per-head RMSNorm on Q and K before RoPE, no bias, a SiLU gated MLP, an
untied `lm_head` and M-RoPE (theta 1e6), which is equal to 1D RoPE for text
input. The checkpoint stores FP32 weights; the model loads them in BF16. The
SigLIP2 vision tower and the pixel-shuffle projector are not implemented: the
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
pip install -e contrib/models/isaac
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `IsaacForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `IsaacForConditionalGeneration` (its Isaac model,
which takes image input). This registration replaces it while the package is
installed. The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal config for the model and
  serves the checkpoint as a text model. The weight loading reads the text
  decoder and the `lm_head` and skips the vision tower and the projector.
- vLLM's class adds an M-RoPE section to the config when it builds the
  model, to place the image tokens. This model has no image tokens and
  computes the RoPE angles from the sequence positions, which for text gives
  the same angles.

vLLM loads the checkpoint config with its own `IsaacConfig`, and the
tokenizer is a `Qwen2Tokenizer`, so the commands below need no
`--trust-remote-code`. The modeling code of the checkpoint is not used.

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 1 on one `trn2.48xlarge`: 8 logical NeuronCores (8
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 16 Q heads and 8 KV heads give each rank 2 Q heads and 1 KV head, and
the BF16 text decoder and `lm_head` weights take about 0.5 GB of the 12 GiB of
HBM of each rank. The model length is 2048 tokens, and a prompt prefills in
one step (`--max-num-batched-tokens` equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve PerceptronAI/Isaac-0.2-2B-Preview \
    --host 127.0.0.1 --port 8000 \
    --revision 938e8b6db01f37fe4c13ff240e14151085923ca0 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--dtype bfloat16` is the dtype that the model computes in. `auto` resolves
  to the same dtype for the FP32 checkpoint; the factory rejects any other.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on
  (`kv_segment_size_buckets`), because a later chunk would not see the
  earlier ones. Segmented prefill is untested on a device.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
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
        "model": "PerceptronAI/Isaac-0.2-2B-Preview",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="PerceptronAI/Isaac-0.2-2B-Preview",
    revision="938e8b6db01f37fe4c13ff240e14151085923ca0",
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

- <https://huggingface.co/PerceptronAI/Isaac-0.2-2B-Preview/tree/938e8b6db01f37fe4c13ff240e14151085923ca0>
  — the checkpoint that the tests use, at revision
  `938e8b6db01f37fe4c13ff240e14151085923ca0`, which the tests pin. The model
  card's license is CC BY-NC 4.0 (non-commercial use).

Other Isaac checkpoints are untested. The config and the factory reject a
text model type other than `qwen3`, tied embeddings (the model loads the
separate `lm_head.weight`), a sliding window, an attention bias, an activation
other than SiLU, a RoPE type other than `default` or RoPE scaling, a
quantization other than BF16, an engine dtype other than BF16, a TP degree
that does not divide the heads, the intermediate size or the vocabulary, and a
chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `ISAAC_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and download the files of the
pinned revision from the HuggingFace Hub otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 1 on a local snapshot of the pinned revision and validates its logits
against the HF reference of the text decoder (the HF `Qwen3ForCausalLM` with
the checkpoint's text decoder and `lm_head` tensors), with two short prompts
and 16 generated tokens each at a 2048-token model length, batch 1 and batch
4. It asserts `result.passed` of `multi_prompt_logit_validation`. It needs 8
NeuronCores of one `trn2.48xlarge`. The test registers the architecture in its
own process and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or
`fork`:

```bash
pytest contrib/models/isaac/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not a
  pooling or multimodal model).
- `test_config.py`: the config of the pinned checkpoint from each config form
  (including the top-level config that vLLM loads), the tokenizer, the
  rejected configurations, the TP head layout, and the pinned revision in the
  tests and this README.
- `test_weight_mapping.py`: the weight mappings against the checkpoint index
  of the pinned revision.
- `test_tiny_model_cpu.py`: a tiny random FP32 checkpoint with the head
  geometry of Isaac-0.2-2B-Preview on 8 CPU ranks (TP 8). It checks that the
  shards of the production `load_weights` put back together give the
  checkpoint in BF16, and that the logits match the HF reference (FP32 and
  BF16, three-way) for a padded prefill, a two-chunk segmented prefill and
  batch-2 decode steps.
- `test_tiny_engine_cpu.py`: the same tiny checkpoint, with the tokenizer
  files of the pinned checkpoint, served by the vLLM engine (`LLM(...)`, TP 2,
  CPU mode): vLLM's `IsaacConfig`, the tokenizer without remote code, the
  registry replacement, the model build through the Neuron model runner,
  prefill, decode and greedy sampling, with the raw logits compared with the
  HF reference three-way.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/isaac/test/unit -v
```

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU fallback paths.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (device results pending)

#### Environment

Device results pending.

#### Results

| Test | Configuration | Result |
|---|---|---|
| `test/unit/` | Host CPU, `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native` | 23 passed, 0 failed |
| `test_model_accuracy[1-2048]` | TP 8, LNC 1, `trn2.48xlarge` | Device results pending |
| `test_model_accuracy[4-2048]` | TP 8, LNC 1, `trn2.48xlarge` | Device results pending |

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending: three short `/v1/completions` prompts with
`max_tokens` 32 and `temperature` 0, and one long prompt of 1,280 to 1,472
tokens with `max_tokens` 512, against the serve command in Usage.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `IsaacForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Text decoder and `lm_head`, BF16 (from the FP32 checkpoint) |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (2 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test uses two short prompts |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/isaac` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--dtype bfloat16`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 8 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees and LNC 2 are untested on a device.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers only the two short prompts (plus 16 generated
  tokens). Longer contexts are untested by the logit test: the long-prompt
  serve smoke checks only the generated text of one prompt of 1,280 to 1,472
  tokens. Model lengths above 2048 tokens are untested. The checkpoint's
  `max_position_embeddings` is 40960.
- Image input is not implemented. vLLM Neuron 0.32.0.1.3.0 sizes the
  on-device encoder cache and the encoder budget from the models in its own
  model list (`vllm_neuron/model/registry.py`), which a contrib folder does
  not change, and its V1 model runner reads the M-RoPE switch from the
  checkpoint config when it starts, before the model is built. So this folder
  serves the text path only.
- Only `/v1/completions` is exercised. The chat template of the checkpoint and
  `/v1/chat/completions` are untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, decode context-length buckets, LoRA,
  speculative decoding, non-greedy on-device sampling, and a dataset accuracy
  evaluation.
- The offline `LLM(...)` example in Usage was not run as written. The
  integration test builds its engine with the same TP, LNC, lengths and
  buckets, on a local snapshot of the pinned revision, plus the
  logit-validation arguments and its own registration.
- Other Isaac checkpoints are untested.
