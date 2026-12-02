# Granite Speech Plus (text decoder, granite-speech-4.1-2b-plus)

This folder serves the text path of Granite Speech Plus with vLLM on AWS
Trainium through the `vllm-neuron` plugin: the text decoder and the `lm_head`
of `ibm-granite/granite-speech-4.1-2b-plus`, in BF16. The decoder is a Granite
decoder with 40 layers, GQA attention (16 Q heads, 4 KV heads, head_dim 128),
no attention or MLP bias, a SiLU gated MLP, the default RoPE with `rope_theta`
10000, tied embeddings, and the four scalar multipliers of Granite
(`embedding_multiplier` 12, `attention_multiplier` 1/128 as the softmax scale,
`residual_multiplier` 0.22, and `logits_scaling` 8, which the model does not
apply; see below). The Conformer audio encoder and the QFormer projector are
not implemented: the model takes text in and gives text out. `src/README.md`
describes the architecture and the kernel paths.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/granite_speech_plus
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `GraniteSpeechPlusForConditionalGeneration`, the architecture in the
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `GraniteSpeechPlusForConditionalGeneration`, which
takes audio and text input. This registration replaces it while the package is
installed. The differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal config for the model and
  serves the checkpoint as a text model. The audio encoder and projector
  tensors of the checkpoint are not loaded.
- The logits are `lm_head(hidden)`, not divided by `logits_scaling` (8). This
  is the output of the HF `GraniteSpeechPlusForConditionalGeneration`
  (transformers 5.17), the reference of the tests. vLLM's class computes its
  logits with the Granite language model of vLLM, which divides them by
  `logits_scaling`. Greedy decoding picks the same tokens either way; the
  logprobs and the sampling at a temperature above 0 differ.
- For a Hub id, the model downloads the safetensors files at `--revision`
  (`resolve_checkpoint_dir` in `src/model.py`), so the weights and the config
  are of the same revision. The shared safetensors loader of vLLM Neuron reads
  the files of the Hub's default branch, and the default branch of this
  repository has other weights (see Example Checkpoints).

The configuration of the tests and of the commands below is tensor
parallelism 16 at LNC 1 on one `trn2.48xlarge`: 16 logical NeuronCores (16
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 16 Q heads and 4 KV heads give each rank 1 Q head and 1 KV head; each KV
head is on 4 ranks. The BF16 weights of one rank (the text decoder shard, the
embedding shard and the `lm_head` shard) are about 0.26 GB, in the 12 GiB of
HBM of each rank. The model length is 2048 tokens (the checkpoint's
`max_position_embeddings` is 4096), and a prompt prefills in one step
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
vllm serve ibm-granite/granite-speech-4.1-2b-plus \
    --host 127.0.0.1 --port 8000 \
    --revision 1454e6e1e33845ca9280ff65f52cf1141ba6e6e2 \
    --dtype bfloat16 \
    --tensor-parallel-size 16 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--revision` pins the config, the tokenizer and the weights (see above).
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on, because a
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
        "model": "ibm-granite/granite-speech-4.1-2b-plus",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="ibm-granite/granite-speech-4.1-2b-plus",
    revision="1454e6e1e33845ca9280ff65f52cf1141ba6e6e2",
    dtype="bfloat16",
    tensor_parallel_size=16,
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)        | 2.33 and earlier |
| ---------------------- | -------------------------------------- | ---------------- |
| Trn3                   | Not tested                             | Not tested       |
| Trn2                   | Device results pending (TP 16, LNC 1)  | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/ibm-granite/granite-speech-4.1-2b-plus/tree/1454e6e1e33845ca9280ff65f52cf1141ba6e6e2>
  — the checkpoint that the tests use, at revision
  `1454e6e1e33845ca9280ff65f52cf1141ba6e6e2`, which the tests pin. The model
  card gives the Apache License 2.0.

The default branch of the repository is at a later commit (`e69efe37`, "Model
weights and configuration updates"), with other weights and YaRN RoPE scaling
in `text_config.rope_parameters` (`rope_type` `yarn`, `factor` 4). The config
of this folder rejects that revision, because the model applies the default
RoPE. Other Granite Speech checkpoints are untested.

The config and the factory reject a RoPE type other than `default`, an
activation other than SiLU, an attention or MLP bias, a checkpoint dtype other
than BF16, a config without `text_config`, a quantization other than BF16, an
FP8 KV cache, an `encoder_neuron_config`, a TP degree that does not divide the
Q heads or the intermediate size (or that the KV heads and the TP degree do not
divide one into the other), and a chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from
`GRANITE_SPEECH_PLUS_CHECKPOINT_PATH` (a local snapshot of the pinned
revision) when it is set, and from the HuggingFace Hub otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 16
and LNC 1 and validates its logits against the HF reference of
`GraniteSpeechPlusForConditionalGeneration` on text input, with two short
prompts (6 and 11 tokens; the tokenizer adds no BOS token) and 16 generated
tokens each at a 2048-token model length, batch 1 and batch 4. It asserts
`result.passed` of `multi_prompt_logit_validation`. The tokenizer reports
100,352 ids and the model scores 100,353, so the test requests the logprobs
of all 100,353 ids for each step. It needs 16 NeuronCores of one
`trn2.48xlarge`. The test registers the architecture in its own process and
fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/granite_speech_plus/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not a
  pooling or multimodal model).
- `test_config.py`: the text config of the pinned checkpoint from each config
  form, the rejected configurations (YaRN RoPE, bias, activation, dtype,
  quantization, `encoder_neuron_config`), the prefill check of the factory,
  and the TP head layout.
- `test_fp32_projections.py`: the FP32-output output projection and MLP of
  `src/fp32_projections.py` on their torch paths and, in the NKI simulator, on
  their kernel paths at 1, 4 and 128 tokens; and the vocabulary padding of the
  `lm_head`.
- `test_loading.py`: the weight mappings against the checkpoint index and the
  tensor shapes of the pinned revision, the TP 16 shards of the weight loaders
  (with each KV head on 4 ranks), the padding slot of the KV write, the
  checkpoint directory of a local path, and the pinned revision and the prompt
  lengths that this README states.
- `test_tiny_e2e.py`: a tiny random checkpoint with the tensor names, the
  files, the tied head, the Granite multipliers and head_dim 128 of the real
  checkpoint, served by vLLM on 2 CPU ranks (TP 2, with the one KV head on both
  ranks). It checks that HF loads every tensor of the tiny checkpoint, that the
  golden loader of the integration test runs the HF model on text input, and
  that the vLLM logits of a 37-token prompt and 4 decode steps match the HF
  model (FP32 and BF16, three-way), once through the NKI kernels in the
  simulator and once through the torch fallbacks.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/granite_speech_plus/test/unit -v --timeout=1800
```

On vLLM Neuron 0.32.0.1.3.0 (CPU mode, host CPU): 24 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_e2e.py` checks the
assembled decoder on the CPU paths.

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
| Architecture class | `GraniteSpeechPlusForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Text decoder and tied `lm_head`, BF16 |
| Parallelism | TP 16 at LNC 1 on one `trn2.48xlarge` (1 Q head and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test prompts have 6 and 11 tokens |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/granite_speech_plus` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--revision`, `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 16 at LNC 1 on one `trn2.48xlarge` is the tested setup. Other TP
  degrees (the model also accepts TP 1, 2, 4 and 8) and LNC 2 are untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers only the two short prompts (6 and 11 tokens, plus
  16 generated tokens). Longer contexts are untested by the logit test: the
  long-prompt serve smoke checks only the generated text of one prompt of
  1,280 to 1,472 tokens. Model lengths above 2048 tokens (up to the
  checkpoint's 4096) are untested.
- Audio input (the audio encoder and the projector) is not implemented.
- Only `/v1/completions` is exercised. The chat template of the checkpoint
  and `/v1/chat/completions` are untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, prompt embeddings, decode context-length
  buckets, LoRA, speculative decoding, non-greedy on-device sampling, and a
  dataset accuracy evaluation.
- The offline `LLM(...)` example in Usage was not run as written. The
  integration test builds its engine from a local snapshot of the pinned
  revision with the same TP, LNC, lengths and buckets, plus the
  logit-validation arguments and its own registration.
- The default branch of the checkpoint repository and other Granite Speech
  checkpoints are untested.
