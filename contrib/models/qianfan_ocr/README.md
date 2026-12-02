# Qianfan-OCR (text decoder, Qianfan-OCR)

This folder serves the text path of Qianfan-OCR with vLLM on AWS Trainium
through the `vllm-neuron` plugin: the text decoder and the LM head of
`baidu/Qianfan-OCR`, in BF16. The decoder is a dense Qwen3 decoder with 36
layers, hidden size 2560, GQA attention (32 Q heads, 8 KV heads, head_dim 128)
with a per-head RMSNorm on Q and K, a SiLU gated MLP of size 9728, 1D RoPE
(`rope_theta` 5e6) and a separate LM head over 153,678 ids. The checkpoint is
a document OCR model that reads images through an InternViT vision tower and a
pixel-shuffle projector. Those two parts are not implemented here: the model
takes text in and gives text out, so it does not do OCR. `src/README.md`
describes the architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/qianfan_ocr
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `QianfanOCRForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup. `pip uninstall vllm-neuron-contrib-qianfan-ocr`
removes the registration.

vLLM has its own class for `QianfanOCRForConditionalGeneration` (in
`vllm/model_executor/models/qianfan_ocr.py`, an InternVL-family model that
takes image input). This registration replaces it for every checkpoint with
that architecture while the package is installed. The differences from vLLM's
class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal processor for the model
  and serves the checkpoint as a text model. Image input is not supported.
  The vision tensors of the checkpoint (`vision_model.*` and `mlp1.*`) are
  not loaded.
- The KV cache is BF16 only. The factory rejects another `--kv-cache-dtype`.

transformers (5.17 in the vLLM Neuron 0.32.0.1.3.0 image) has the
configuration class of `model_type` `qianfan_ocr`, so vLLM reads `config.json`
without `--trust-remote-code`. The tokenizer is the `Qwen2Tokenizer` of
transformers, with 151,643 base ids and 1,045 added tokens; the model scores
153,678 ids.

The configuration of the tests and of the commands below is tensor
parallelism 8 at LNC 1 on one `trn2.48xlarge`: 8 logical NeuronCores (8
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 32 Q heads and 8 KV heads give each rank 4 Q heads and 1 KV head. The
153,678 vocabulary ids do not divide by 8, so each rank holds 19,210 columns
of the embedding and of the LM head, and the last rank 2 zero pad columns,
which the model masks. The BF16 text weights (about 8.8 GB) take about 1.1 GB
of the 12 GiB of HBM of each rank. The model length is 2048 tokens, and a
prompt prefills in one step (`--max-num-batched-tokens` equals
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
vllm serve baidu/Qianfan-OCR \
    --host 127.0.0.1 --port 8000 \
    --revision 623bf5d20d446abdb36606aa4547cd0c18886fe5 \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--host 127.0.0.1` keeps the server on the local machine. It listens on
  port 8000.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` when segmented prefill is off, because a
  later chunk would not see the earlier ones. Segmented prefill is untested
  on a device.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--no-enable-prefix-caching` and `--no-async-scheduling` keep the setup of
  the integration test.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the Hub's default
  branch (it downloads them without a revision). At the time of writing the
  default branch is the pinned revision. To serve the weights of the pinned
  revision in any case, download that revision and pass its local directory
  as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "baidu/Qianfan-OCR",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="baidu/Qianfan-OCR",
    revision="623bf5d20d446abdb36606aa4547cd0c18886fe5",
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

- <https://huggingface.co/baidu/Qianfan-OCR/tree/623bf5d20d446abdb36606aa4547cd0c18886fe5>
  — the checkpoint that the tests use, at revision
  `623bf5d20d446abdb36606aa4547cd0c18886fe5`, which the tests pin. The model
  card lists the Apache-2.0 license.

Other Qianfan-OCR checkpoints are untested. The config and the factory reject
a `text_config` whose `model_type` is not `qwen3`, an activation other than
SiLU, an attention bias, a sliding window (`use_sliding_window` true), a RoPE
type other than the default, a RoPE scaling factor, tied embeddings
(`tie_word_embeddings` true), a quantized checkpoint (`quantization_config`),
a quantization other than BF16, a KV cache dtype other than BF16, a TP degree
that does not divide the Q heads or the intermediate size, a TP degree that
neither divides the KV heads nor is a multiple of them, and a chunked prefill
without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `QIANFAN_OCR_CHECKPOINT_DIR` (a
local snapshot of the pinned revision) when it is set, and from the
HuggingFace Hub otherwise. The unit tests read only small files of the
checkpoint: the `config.json`, the `model.safetensors.index.json` and the
tokenizer files.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 8
and LNC 1 and validates its logits against the HF reference, with two short
text prompts and 16 generated tokens each at a 2048-token model length, batch
1 and batch 4. The reference is the `Qwen3ForCausalLM` class of transformers,
built from the checkpoint's `text_config`, with the text weights of the
checkpoint. For a text prompt that is the computation of the checkpoint's own
transformers class. The test asserts `result.passed` of
`multi_prompt_logit_validation`. It needs 8 NeuronCores of one
`trn2.48xlarge`. The test registers the architecture in its own process and
fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/qianfan_ocr/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's view of the factory (a text generation model, with no
  multimodal interface), and the pinned revision in the tests and both
  READMEs.
- `test_config.py`: the text config of the pinned checkpoint from each config
  form (a dict, a path, and the transformers config of `qianfan_ocr`), the
  rejected configurations, the TP layout of the heads and of the padded
  vocabulary, and the prefill chunking rule.
- `test_weight_mapping.py`: the weight mappings against the checkpoint index
  of the pinned revision: every text tensor maps to one parameter, and only
  the vision tensors stay unmapped.
- `test_tiny_model_cpu.py`: a tiny random checkpoint in the Qianfan-OCR
  layout with the head geometry of the checkpoint and a 1022-id vocabulary
  that does not divide by 8, on 8 CPU ranks (TP 8). It checks that the shards
  of the production `load_weights` put back together give the checkpoint
  (with zero pad rows and columns), and that the logits match the transformers
  `Qwen3ForCausalLM` (FP32 and BF16, three-way) for a padded prefill (the
  padding slots of -1 do not reach the last KV block), a two-chunk segmented
  prefill and batch-2 decode steps.
- `test_engine_cpu.py`: a tiny random checkpoint with the full 153,678-id
  vocabulary and the tokenizer of the pinned checkpoint, served by a vLLM
  `LLM(...)` engine in CPU mode at TP 8 with the logit-test arguments. It
  checks that vLLM serves the checkpoint as a text model, and that the raw
  logits of 4 generated tokens for each of the two test prompts have the
  model's width and match the transformers `Qwen3ForCausalLM` along the
  generated tokens (FP32 and BF16, three-way).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qianfan_ocr/test/unit -v
```

Result on the host CPU: 24 passed, 0 failed, 0 skipped.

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
| Architecture class | `QianfanOCRForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Text decoder and LM head, BF16 |
| Parallelism | TP 8 at LNC 1 on one `trn2.48xlarge` (4 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test uses two short prompts |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/qianfan_ocr` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 8 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees (the model also accepts TP 1, 2, 4, 16 and 32) and LNC 2 are
  untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers only the two short prompts (plus 16 generated
  tokens). Longer contexts are untested by the logit test: the long-prompt
  serve smoke checks only the generated text of one prompt of 1,280 to 1,472
  tokens. Model lengths above 2048 tokens are untested. The checkpoint's
  `max_position_embeddings` is 32768.
- Image input, and with it OCR, is not implemented: the vision tower and the
  projector of the checkpoint are not part of this folder.
- Only `/v1/completions` is exercised. The chat template of the checkpoint and
  `/v1/chat/completions` are untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, decode context-length buckets, LoRA,
  speculative decoding, async scheduling, non-greedy on-device sampling, and
  a dataset accuracy evaluation.
- The offline `LLM(...)` example in Usage was not run as written. The
  integration test builds its engine with the same TP, LNC, lengths and
  buckets, plus the logit-validation arguments and its own registration.
- Other Qianfan-OCR checkpoints are untested.
