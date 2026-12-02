# Qwen2-VL (text decoder, MinerU2.5-Pro-2605-1.2B)

This folder serves the text path of Qwen2-VL with vLLM on AWS Trainium
through the `vllm-neuron` plugin: the text decoder and the tied LM head of
`opendatalab/MinerU2.5-Pro-2605-1.2B`, a `Qwen2VLForConditionalGeneration`
checkpoint, in BF16. The decoder is a dense Qwen2 decoder with 24 layers, GQA
attention (14 Q heads, 2 KV heads, head_dim 64) with a bias on Q, K and V, a
SiLU gated MLP, tied embeddings and M-RoPE, which is equal to 1D RoPE for
text input. The vision encoder is not implemented: the model takes text in
and gives text out. `src/README.md` describes the architecture and the
kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/qwen2_vl
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `Qwen2VLForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `Qwen2VLForConditionalGeneration` (its Qwen2-VL
model, which takes image and video input). This registration replaces it for
every checkpoint with that architecture while the package is installed. The
differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal processor for the
  model and serves the checkpoint as a text model. The vision tower tensors
  of the checkpoint (`visual.*`) are not loaded.
- The positions are 1D text positions. For text input, the three M-RoPE
  sections get the same position, so the result is the same as M-RoPE.

The configuration of the tests and of the commands below is tensor
parallelism 2 at LNC 2 on one `trn2.48xlarge`: 2 logical NeuronCores (4
physical NeuronCores) of the 64 logical NeuronCores that the instance has at
LNC 2. 14 Q heads and 2 KV heads give each rank 7 Q heads and 1 KV head. Each
rank also holds the full MLP and O projection weights, and the BF16 text
weights take about 1.1 GB of the 24 GiB of HBM of each rank. At LNC 2 the
decode kernels shard the hidden dim over the two physical cores of a rank,
so the model pads the hidden size 896 to 1024 (`src/README.md`). The model
length is 2048 tokens, and a prompt prefills in one step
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
vllm serve opendatalab/MinerU2.5-Pro-2605-1.2B \
    --host 127.0.0.1 --port 8000 \
    --revision 08aaea840498d49ce16247b6263196cf02814885 \
    --tensor-parallel-size 2 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `"logical_nc_config": 2` sets the LNC degree of the tested setup. vLLM
  Neuron 0.32 defaults to LNC 1, which is untested for this model.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on
  (`kv_segment_size_buckets`), because a later chunk would not see the
  earlier ones. Segmented prefill is untested on a device.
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
        "model": "opendatalab/MinerU2.5-Pro-2605-1.2B",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="opendatalab/MinerU2.5-Pro-2605-1.2B",
    revision="08aaea840498d49ce16247b6263196cf02814885",
    tensor_parallel_size=2,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=2048,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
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
| Trn2                   | Device results pending (TP 2, LNC 2)  | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B/tree/08aaea840498d49ce16247b6263196cf02814885>
  — the checkpoint that the tests use, at revision
  `08aaea840498d49ce16247b6263196cf02814885`, which the tests pin. The model
  card gives the license as Apache 2.0. The checkpoint is a document-parsing
  vision-language model; this folder serves only its text path.

Other Qwen2-VL checkpoints are untested. The config and the factory reject a
sliding window (`use_sliding_window`), an activation other than SiLU, a RoPE
type other than `default`, M-RoPE sections that do not cover
`head_dim / 2`, a quantization other than BF16, a TP degree that does not
divide the heads or the vocabulary, and a chunked prefill without segmented
prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `QWEN2_VL_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 2
and LNC 2 and validates its logits against the HF reference
(`Qwen2VLForConditionalGeneration` with text-only input), with two short
prompts (6 and 11 tokens) and 16 generated tokens each at a 2048-token model
length, batch 1 and batch 4. It asserts `result.passed` of
`multi_prompt_logit_validation`. It needs 2 logical NeuronCores at LNC 2 of
one `trn2.48xlarge`. The test registers the architecture in its own process
and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/qwen2_vl/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not a
  pooling or multimodal model).
- `test_config.py`: the config of the pinned checkpoint from each config form,
  the rejected configurations, the TP head layout, the hidden-dim padding at
  LNC 1 and LNC 2, and the pinned revision in the tests and this README.
- `test_weight_mapping.py`: the weight mappings and the tensor shapes against
  the safetensors header of the pinned revision.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the text head
  geometry of the 1.2B model on 2 CPU ranks (TP 2), at LNC 1 and at LNC 2. It
  checks that the shards of the production `load_weights` put back together
  give the checkpoint, and that the logits match the HF
  `Qwen2VLForConditionalGeneration` (FP32 and BF16, three-way) for a padded
  prefill, a two-chunk segmented prefill and batch-2 decode steps.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/qwen2_vl/test/unit -v --timeout=1800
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
| Architecture class | `Qwen2VLForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Text decoder and tied LM head, BF16 |
| Parallelism | TP 2 at LNC 2 on one `trn2.48xlarge` (7 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test prompts have 6 and 11 tokens |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/qwen2_vl` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 2 at LNC 2 on one `trn2.48xlarge` is the tested setup. TP 1 and
  LNC 1 are untested on a device; the CPU unit tests run TP 2 at LNC 1 and
  LNC 2.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers only the two short prompts (6 and 11 tokens, plus
  16 generated tokens). Longer contexts are untested by the logit test: the
  long-prompt serve smoke checks only the generated text of one prompt of
  1,280 to 1,472 tokens. Model lengths above 2048 tokens are untested. The
  checkpoint's `max_position_embeddings` is 32768 at the top level of
  `config.json` and 8192 in its `text_config`.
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
- Other Qwen2-VL checkpoints are untested.
