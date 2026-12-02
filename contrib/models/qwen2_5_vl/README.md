# Qwen2.5-VL (text decoder, Qwen2.5-VL-3B-Instruct)

This folder serves the text path of Qwen2.5-VL with vLLM on AWS Trainium
through the `vllm-neuron` plugin: the text decoder and the tied LM head of
`Qwen/Qwen2.5-VL-3B-Instruct`, in BF16. The decoder is a dense Qwen2 decoder
with 36 layers, GQA attention (16 Q heads, 2 KV heads, head_dim 128) with a
bias on Q, K and V, a SiLU gated MLP, tied embeddings and M-RoPE, which is
equal to 1D RoPE for text input. The vision encoder is not implemented: the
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
pip install -e contrib/models/qwen2_5_vl
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Qwen2_5_VLForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `Qwen2_5_VLForConditionalGeneration` (its
Qwen2.5-VL model, which takes image and video input). This registration
replaces it for every checkpoint with that architecture while the package is
installed. The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal processor for the
  model and serves the checkpoint as a text model. The vision tower tensors
  of the checkpoint (`visual.*`) are not loaded.
- The positions are 1D text positions. For text input, the three M-RoPE
  sections get the same position, so the result is the same as M-RoPE.

The configuration of the tests and of the commands below is tensor
parallelism 4 at LNC 1 on one `trn2.48xlarge`: 4 logical NeuronCores (4
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 16 Q heads and 2 KV heads give each rank 4 Q heads and 1 KV head (two
ranks share each KV head), and the BF16 text weights take about 1.7 GB of the
12 GiB of HBM of each rank. The model length is 2048 tokens, and a prompt
prefills in one step (`--max-num-batched-tokens` equals `--max-model-len`).

### Serve with the OpenAI-compatible server

The first start compiles the model graphs, which can take longer than the
default timeouts of vLLM and of the Neuron compiler. The integration test
raises them to these values unless they are set:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=5400 NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
```

```bash
vllm serve Qwen/Qwen2.5-VL-3B-Instruct \
    --host 127.0.0.1 --port 8000 \
    --revision 66285546d2b821cf421d4f5eb2576359d3770cd3 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` when segmented prefill is off, because a
  later chunk would not see the earlier ones. Segmented prefill is untested
  on a device.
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
        "model": "Qwen/Qwen2.5-VL-3B-Instruct",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen2.5-VL-3B-Instruct",
    revision="66285546d2b821cf421d4f5eb2576359d3770cd3",
    tensor_parallel_size=4,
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
| Trn2                   | Device results pending (TP 4, LNC 1)  | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3>
  — the checkpoint that the tests use, at revision
  `66285546d2b821cf421d4f5eb2576359d3770cd3`, which the tests pin. The
  checkpoint is not under Apache-2.0: its model card names the Qwen Research
  License (`license: other`, `license_name: qwen-research`), and its `LICENSE`
  file holds the terms. Read them before you use the weights.

Other Qwen2.5-VL checkpoints are untested. The code also builds a checkpoint
with a separate `lm_head.weight` (`tie_word_embeddings` false) and a
checkpoint with the transformers 5.x key layout (`model.language_model.*`);
both paths run only in the CPU unit tests. The config and the factory reject
a sliding window (`use_sliding_window` true), an activation other than SiLU,
a RoPE type other than the Qwen2.5-VL M-RoPE, a checkpoint dtype other than
BF16, a quantization other than BF16, a TP degree that does not divide the
heads, the intermediate size or the vocabulary, and a chunked prefill
without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `QWEN2_5_VL_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 4
and LNC 1 and validates its logits against the HF reference, with two short
text prompts and 16 generated tokens each at a 2048-token model length, batch
1 and batch 4. It asserts `result.passed` of `multi_prompt_logit_validation`.
It needs 4 NeuronCores of one `trn2.48xlarge`. The test registers the
architecture in its own process and fails early unless
`VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/qwen2_5_vl/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's own multimodal class for the architecture before the
  registration, and vLLM's view of the factory (a text generation model, not
  a pooling or multimodal model).
- `test_config.py`: the text config of the pinned checkpoint from each config
  form, the rejected configurations, the TP head layout, and the pinned
  revision in the tests and both READMEs.
- `test_weight_mapping.py`: the weight mappings against the checkpoint index
  of the pinned revision, and the two key layouts.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the head geometry
  of the 3B model on 4 CPU ranks (TP 4). It checks that the shards of the
  production `load_weights` put back together give the checkpoint, and that
  the logits match the HF model (FP32 and BF16, three-way) for a padded
  prefill, a two-chunk segmented prefill and batch-2 decode steps.
- `test_engine_cpu.py`: a tiny random checkpoint with the full vocabulary and
  the tokenizer of the pinned checkpoint, served by a vLLM `LLM(...)` engine
  in CPU mode at TP 4 with the logit-test arguments. It checks that vLLM
  serves the checkpoint as a text model, and that the raw logits of 4
  generated tokens for each of the two test prompts match the HF model along
  the generated tokens (FP32 and BF16, three-way).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen2_5_vl/test/unit -v --timeout=1800
```

Result on the host CPU: 28 passed, 0 failed.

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
| Architecture class | `Qwen2_5_VLForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Text decoder and tied LM head, BF16 |
| Parallelism | TP 4 at LNC 1 on one `trn2.48xlarge` (4 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test uses two short prompts |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/qwen2_5_vl` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 4 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees (the model also accepts TP 1, 2, 8 and 16) and LNC 2 are untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers only the two short prompts (plus 16 generated
  tokens). Longer contexts are untested by the logit test: the long-prompt
  serve smoke checks only the generated text of one prompt of 1,280 to 1,472
  tokens. Model lengths above 2048 tokens are untested. The checkpoint's
  `max_position_embeddings` is 128000.
- Image and video input are not implemented.
- Only `/v1/completions` is exercised. The chat template of the checkpoint and
  `/v1/chat/completions` are untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, decode context-length buckets, LoRA,
  speculative decoding, non-greedy on-device sampling, and a dataset accuracy
  evaluation.
- The offline `LLM(...)` example in Usage was not run as written. The
  integration test builds its engine with the same TP, LNC, lengths and
  buckets, plus the logit-validation arguments and its own registration.
- Other Qwen2.5-VL checkpoints are untested, including the checkpoints with a
  separate `lm_head.weight`.
