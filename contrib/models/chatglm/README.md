# Contrib Model: ChatGLM (ChatGLM3-6B, Text)

[zai-org/chatglm3-6b](https://huggingface.co/zai-org/chatglm3-6b) is a
6.2B-parameter bilingual (Chinese and English) dialogue model of the ChatGLM
family: 28 decoder layers, hidden size 4096, 32 query heads that share 2 KV
groups (head dim 128) with a bias on the fused QKV projection, rotary position
embeddings on half of each head, RMSNorm, a SwiGLU MLP of size 13,696, an
untied output layer and a 65,024-id vocabulary. `config.json` sets
`seq_length` to 8,192.

This folder serves it with vLLM on AWS Trainium2 through the `vllm-neuron`
plugin, in BF16. See [src/README.md](src/README.md) for the architecture, the
weight layout and the feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

The weights are published under the ChatGLM3-6B Model License
(`MODEL_LICENSE` in the checkpoint repository). It permits free use for
academic research, requires a registration for commercial use, and forbids
some uses (for example military or illegal purposes). Read it before you use
the weights. The code in this folder is Apache-2.0.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/chatglm
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers the factory for `ChatGLMModel` (the architecture in the
checkpoint's `config.json`) and `ChatGLMForConditionalGeneration` in every
vLLM process (the front end, the engine core and each Neuron worker), so
`vllm serve` and `LLM(...)` find it with no other setup. vLLM ships its own
ChatGLM class for both names; while this folder is installed, the
registration replaces it with this implementation.
`pip uninstall vllm-neuron-contrib-chatglm` removes the registration.

This implementation differs from vLLM's own ChatGLM class: it rejects
`original_rope=False`, `rmsnorm=False` (LayerNorm),
`apply_residual_connection_post_layernorm=True`, `add_bias_linear=True`,
`post_layer_norm=False`, quantized checkpoints and P-tuning prefixes
(`pre_seq_len`), and it has no LoRA or pipeline-parallel support. ChatGLM3-6B
uses none of these.

### Serve with the OpenAI-compatible server

This is the serve command that the serve smoke of the validation report runs:

```bash
vllm serve zai-org/chatglm3-6b \
    --revision e9e0406d062cdb887444fe5bd546833920abd4ac \
    --host 127.0.0.1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048]}}'
```

- `--trust-remote-code`: the tokenizer of the checkpoint is remote code
  (`tokenization_chatglm.py`). vLLM reads `config.json` with its own
  `ChatGLMConfig`, so the model config needs no remote code. The serve smoke
  is the only run in the validation report that loads this tokenizer; the
  integration test tokenizes with sentencepiece and gives the engine token
  ids.
- `--dtype bfloat16`: the checkpoint stores FP16 weights, and the
  implementation computes in BF16.
- `--tensor-parallel-size 8` with `"logical_nc_config": 1`: 8 logical
  NeuronCores at LNC 1, of the 128 logical NeuronCores that a
  `trn2.48xlarge` has at LNC 1. Each rank holds 4 of the 32 query heads and
  one KV head; each of the 2 KV groups is on 4 ranks. LNC 1 is the default of
  vLLM Neuron 0.32.0.1.3.0; the explicit value keeps it when the environment
  presets `NEURON_LOGICAL_NC_CONFIG` to another degree. The model has about
  12.5 GB of BF16 weights, about 1.6 GB per rank at TP 8, which fits in the
  HBM of one logical core at LNC 1.
- `--max-num-batched-tokens 2048`, equal to `--max-model-len`: every prompt
  prefills in one step. Without segmented prefill, the prefill path attends
  only to the tokens of its own step, so `src/factory.py` rejects a smaller
  value unless segmented prefill is on.
- `--no-enable-prefix-caching`: prefix caching needs segmented prefill. The
  plugin leaves segmented prefill off when `--max-num-batched-tokens` is not
  smaller than `--max-model-len`, and then refuses to start with prefix
  caching on.
- `--no-async-scheduling` and `"num_batched_tokens_buckets": [2048]`: the
  scheduling and the one prefill shape of the integration test.

The plugin's weight loader reads the safetensors shards of a Hub id from the
default branch; `--revision` pins the config and the tokenizer. The pinned
revision was the head of the default branch when this README was written. To
pin the weights as well, download the revision and serve the local directory:

```bash
hf download zai-org/chatglm3-6b \
    --revision e9e0406d062cdb887444fe5bd546833920abd4ac \
    --include "*.json" "*.safetensors" "*.py" "tokenizer.model" \
    --local-dir /data/chatglm3-6b
```

The repository also holds `pytorch_model-*.bin` copies of the weights, which
are not needed.

`config.json` sets `seq_length` to 8,192, which vLLM takes as the maximum
model length; a larger `--max-model-len` needs
`VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`. Only a model length of 2,048 was tested:
longer lengths are untested.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "zai-org/chatglm3-6b",
        "prompt": "The capital of France is",
        "max_tokens": 32
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

# With `pip install -e contrib/models/chatglm`, the entry point registers the
# architecture in this process and in the engine and worker processes.
llm = LLM(
    model="zai-org/chatglm3-6b",
    revision="e9e0406d062cdb887444fe5bd546833920abd4ac",
    trust_remote_code=True,
    tensor_parallel_size=8,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 1,
        "neuron_config": {"num_batched_tokens_buckets": [2048]},
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

The integration test uses these engine arguments, with
`skip_tokenizer_init=True` instead of `trust_remote_code=True`, plus its
compile buckets and the logit-validation settings.

Without the install, register the factory from your own script before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)), as
`test/integration/test_model.py` does:

```python
from vllm import ModelRegistry

# Your copy of contrib/models/chatglm/src/, under whatever name you gave it.
from your_package.factory import ChatGLMForCausalLM

for arch in ("ChatGLMModel", "ChatGLMForConditionalGeneration"):
    ModelRegistry.register_model(arch, ChatGLMForCausalLM)
```

That registration reaches the engine-core and worker processes only because
they are `fork`ed from your process (the default). Because vLLM ships its own
ChatGLM class, a process that misses it does not report an unknown
architecture: it resolves vLLM's class, which has no `from_configs`, so the
Neuron model runner fails. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn`, and for
`vllm serve`, use the install above.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

The matrix is keyed on the Neuron SDK of the container and the vLLM Neuron
plugin version. The code in this folder targets vLLM Neuron 0.32.0.1.3.0
only. Everything outside the tested cell is untested, not known-broken.

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 (`trn2.48xlarge`) | TP 8, LNC 1: device results pending | Not tested |

| Feature | Status |
|---|---|
| BF16 compute (FP16 checkpoint) | The tested configuration |
| Tensor parallelism | TP 8 is the tested configuration. TP 1, 2 and 4 run in the CPU unit tests only. Other degrees that the factory accepts are not tested |
| Max model length | 2,048 tested, with prompts of 8 and 13 tokens in the logit test and one prompt of at most 1,728 tokens in the serve smoke. Longer lengths up to 8,192 are accepted and not tested |
| Prefix caching, segmented prefill | Code path present, not tested: disable prefix caching as above |
| Speculative decoding, quantized checkpoints, FP8 KV cache, LoRA | Not supported or not tested |

## Example Checkpoints

- <https://huggingface.co/zai-org/chatglm3-6b> at revision
  `e9e0406d062cdb887444fe5bd546833920abd4ac`, the checkpoint and revision
  that the tests pin.

Other ChatGLM2 and ChatGLM3 checkpoints share the architecture but were not
run. For example, the `config.json` of `zai-org/chatglm2-6b` has the same
layer geometry and sets `seq_length` to 32,768. The factory rejects
configurations that the implementation does not handle: `original_rope=False`,
`rmsnorm=False`, `post_layer_norm=False`,
`apply_residual_connection_post_layernorm=True`, `add_bias_linear=True`,
`quantization_bit`, a `quantization_config`, `pre_seq_len`, a `kv_channels`
above 128 or not a multiple of 4, and a TP degree that gives an odd number of
query heads per rank or does not split the KV groups, the MLP width or the
vocabulary.

## Testing

The tests read the checkpoint from `CHATGLM3_6B_CHECKPOINT_PATH` (a local
directory of the pinned revision, see the download command above). Without it
they download the pinned revision from the Hugging Face Hub. The tests reach
the implementation through `test/_local_src.py`, which loads `src/` by file
location under the module name `contrib_chatglm_src`, so they need neither the
install nor the repository root on `sys.path`. No test runs the remote code of
the checkpoint.

### Integration test

Serves the model through vLLM on Neuron at TP 8 and LNC 1 on one node (8
logical NeuronCores) with the offline `LLM(...)` API. It validates the raw
logits of 16 greedy tokens for each of two prompts against a CPU reference
(an FP32 baseline, and a BF16 pass teacher-forced along the FP32 sequence)
with `multi_prompt_logit_validation`, at batch 1 and batch 4 with a
2,048-token model length:

```bash
CHATGLM3_6B_CHECKPOINT_PATH=/data/chatglm3-6b \
    pytest contrib/models/chatglm/test/integration/test_model.py \
    -v -s --timeout=7200
```

`--timeout` comes from the `pytest-timeout` plugin (`pip install
pytest-timeout`); drop it if the plugin is not installed.

- The prompts are `"The color of the sky is"` (8 tokens) and `"A short
  summary of the history of the printing press:"` (13 tokens), with the
  `[gMASK] sop` prefix of the ChatGLM3 tokenizer. Context lengths above these
  prompts plus 16 generated tokens are not logit-validated.
- The test asserts `result.passed`. `result.passed` is true when every prompt
  passes the two-way check against `TOL_MAP`, or when the aggregate sigma
  ratio is at most 1.0, or when the aggregate Bhattacharyya check passes.
- The tolerance map is the template's BF16 dense map: argmax divergence bound
  `1e-5`, top-K logit bounds 0.03 (K=5), 0.05 (K=50), 0.08 (K=1000) and 0.09
  (all).
- The reference is `test/chatglm_reference.py`, a torch transcription of the
  checkpoint's modeling code, which the tests do not run. The unit tests
  check it against transformers' `GlmForCausalLM` in FP32.
- The test tokenizes with sentencepiece (`tokenizer.model`) and the
  `[gMASK] sop` prefix, and the engine runs with `skip_tokenizer_init=True`.
- The model scores 65,024 ids, but the tokenizer has 64,798. The test
  requests the logits of every id with `detokenize=False` and builds each row
  with the model's width. `ignore_eos=True` decodes all 16 tokens, as the
  reference does.

### Optional: unit tests

`test/unit/` runs in CPU mode, with no Neuron hardware:

- `test_config.py` (14 tests): the registration contract (the architecture
  of the pinned `config.json`, the exported factory, vLLM's text-generation
  model protocol, the entry point in `pyproject.toml` and `src/plugin.py`
  for both architecture strings), the config parse of the pinned
  `config.json` as a dict and as vLLM's `ChatGLMConfig`, the configurations
  and TP degrees that the factory rejects, the split-prefill rule, and the
  special token ids of the test tokenizer against `tokenizer_config.json`.
- `test_layers.py` (10 tests): the QKV row selection at TP 1, 2, 4, 8 and 16,
  the permuted RoPE against the interleaved RoPE of the reference (FP32 and
  BF16), the RoPE pass dims, and `linear_fp32_acc` (one rounding, FP32
  output, the kernel module).
- `test_reference.py` (3 tests): the reference against transformers'
  `GlmForCausalLM` in FP32, and its KV-cached decode against one call over
  the whole sequence in FP32 and BF16.
- `test_tiny_model.py` (8 tests): on a tiny random checkpoint in the
  published layout, the full `load_weights` path at TP 1, 2 and 4 against the
  checkpoint tensors; a 96-token prefill and 4 decode steps against the
  reference (FP32 and BF16, three-way) at TP 1, 2 and 4; and pad slots (-1)
  in a padded prefill and a padded decode batch, which must leave the logits
  and the KV cache of the live sequence unchanged.
- `test_vllm_engine.py` (1 test): the tiny checkpoint through vLLM's offline
  `LLM(...)` with the engine arguments of the integration test at TP 1, two
  prompts in one batch, 8 greedy tokens, against the reference (three-way).

`test_config.py` reads `config.json`, `tokenizer_config.json` and
`tokenizer.model` from `CHATGLM3_6B_CHECKPOINT_PATH`, or downloads those
three files at the pinned revision.

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/chatglm/test/unit/ -v
```

The unit tests pass with `NEURON_LOGICAL_NC_CONFIG` unset or `2`.

Every contrib folder has a `test/integration/test_model.py`, so collect one
model folder per pytest invocation, or pass `--import-mode=importlib`.

### Optional: module tests

This folder has no module tests. The unit tests compare the layers and the
full model with the reference on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0 (2026-12-02)

Device results pending. The CPU unit tests below ran on 2026-12-02 in the
image of the environment table, without Neuron devices.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` | `trn2.48xlarge`, 1 node | 1 | 8 | 0.32.0 | 0.32.0.1.3.0 | 2.13.0 | 5.17.0 | 2.29.16866.0+afdc7c06 |

Checkpoint: `zai-org/chatglm3-6b` at revision
`e9e0406d062cdb887444fe5bd546833920abd4ac`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1`, `VLLM_NEURON_BACKEND=neuron_native`, the image above without Neuron devices | 36 passed, 0 failed |
| Integration logit test, `test_model_accuracy[1-2048]` | batch 1, max model length 2,048, TP 8, LNC 1 | Device results pending |
| Integration logit test, `test_model_accuracy[4-2048]` | batch 4, max model length 2,048, TP 8, LNC 1 | Device results pending |
| `vllm serve` smoke | the serve command under Usage, three short `/v1/completions` requests | Device results pending |
| `vllm serve` long-prompt smoke | the serve command under Usage, one prompt of at most 1,728 tokens with `max_tokens` 256 | Device results pending |

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending.

### Exceptions

- Device results are pending for every device row above.
- Tensor parallel degrees other than 8 on device, and Trn3.
- vLLM Neuron versions other than 0.32.0.1.3.0.
- Model lengths above 2,048, and logit validation of prompts longer than 13
  tokens.
- Checkpoints other than `zai-org/chatglm3-6b`.
- Quantized checkpoints and the FP8 KV cache (not implemented).
- Prefix caching, chunked and segmented prefill (the segmented-attention path
  is in `src/model.py`, not tested).
- LoRA, pipeline parallelism, speculative decoding (the rejection-sampler
  branch is not exercised), and non-greedy on-device sampling.
- The chat template and chat requests (`/v1/chat/completions`).
- Dataset evaluations and performance figures: none are stated.
