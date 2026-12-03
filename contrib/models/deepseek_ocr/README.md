# DeepSeek-OCR (Text)

This folder serves the text path of DeepSeek-OCR with vLLM on AWS Trainium
through the `vllm-neuron` plugin: the text decoder and the LM head of
`deepseek-ai/DeepSeek-OCR`, in BF16. The decoder is a DeepseekV2 decoder
without multi-head latent attention: 12 layers, multi-head attention (10 Q
heads, 10 KV heads, head_dim 128), a dense SiLU MLP in layer 0 and a mixture
of experts in layers 1-11 (64 routed experts with top-6 softmax routing and 2
shared experts), and a separate LM head. The SAM and CLIP vision encoder is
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
pip install -e contrib/models/deepseek_ocr
```

The install adds a `vllm.general_plugins` entry point (`src/plugin.py`) that
registers `DeepseekOCRForCausalLM`, the architecture in the checkpoint's
`config.json`, in every vLLM process: the front end, the engine core and each
Neuron worker. `vllm serve` and `LLM(...)` then find the architecture with no
other setup.

vLLM has its own class for `DeepseekOCRForCausalLM`, which takes image input.
This registration replaces it while the package is installed. The
differences from vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal config for the model
  and serves the checkpoint as a text model. The vision encoder, projector
  and image separator weights of the checkpoint are not loaded.
- Expert parallelism is not implemented: the factory rejects
  `--enable-expert-parallel`. The experts shard on their intermediate
  dimension across the tensor parallel group.

vLLM reads the checkpoint's `config.json` (`model_type` `deepseek_vl_v2`)
with its own config class, and the tokenizer is a `LlamaTokenizerFast`, so
the commands below need no `--trust-remote-code`.

The configuration of the tests and of the commands below is tensor
parallelism 2 at LNC 1 on one `trn2.48xlarge`: 2 logical NeuronCores (2
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 10 Q heads and 10 KV heads give each rank 5 Q heads and 5 KV heads.
The BF16 text decoder and LM head weights are about 5.9 GB, so each rank
holds about 3 GB of the 12 GiB of HBM that a rank has at LNC 1. The model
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

`--host 127.0.0.1` keeps the server local to the host; it listens on port
8000.

```bash
vllm serve deepseek-ai/DeepSeek-OCR \
    --host 127.0.0.1 --port 8000 \
    --revision 9f30c71f441d010e5429c532364a86705536c53a \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 2048 \
    --no-enable-prefix-caching --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

The model-specific arguments:

- `--max-num-batched-tokens 2048`, equal to `--max-model-len`, prefills a
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on, because a
  later chunk would not see the earlier ones. Segmented prefill is untested
  on a device.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- The bucket lists compile one prefill size and one decode batch size.
- `--no-enable-prefix-caching` and `--no-async-scheduling` keep the setup of
  the integration test, which needs `--no-async-scheduling` for the
  logprobs.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors file of a Hub id from the Hub's default
  branch (it downloads it without a revision). To serve the weights of the
  pinned revision in any case, download that revision and pass its local
  directory as the model.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "deepseek-ai/DeepSeek-OCR",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="deepseek-ai/DeepSeek-OCR",
    revision="9f30c71f441d010e5429c532364a86705536c53a",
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

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0)      | 2.33 and earlier |
| ---------------------- | ------------------------------------ | ---------------- |
| Trn3                   | Not tested                           | Not tested       |
| Trn2                   | Device results pending (TP 2, LNC 1) | Not tested       |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/deepseek-ai/DeepSeek-OCR/tree/9f30c71f441d010e5429c532364a86705536c53a>
  — the checkpoint that the tests use, at revision
  `9f30c71f441d010e5429c532364a86705536c53a`, which the tests pin. The
  checkpoint's `LICENSE` file is the MIT license.

Other DeepSeek-OCR checkpoints are untested. The config and the factory
reject multi-head latent attention (`use_mla` true), Q or KV LoRA ranks, a
router other than the greedy top-k over softmax scores, group-limited
routing, top-k normalization, a routed scale other than 1.0, attention bias,
an activation other than SiLU, tied embeddings, a RoPE type other than
`default`, a dtype other than BF16, a quantization other than BF16, expert
parallelism, a TP degree that does not divide the heads, the intermediate sizes or the vocabulary (TP 1 and 2 fit), and a
chunked prefill without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `DEEPSEEK_OCR_CHECKPOINT_DIR` (a
local snapshot of the pinned revision) when it is set, and from the
HuggingFace Hub otherwise. The unit tests read only small files of the
checkpoint: the `model.safetensors.index.json` and the tokenizer files.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 2
and LNC 1 and validates its logits, with two short text prompts and 16
generated tokens each at a 2048-token model length, batch 1 and batch 4. The
checkpoint's HF modeling code is remote code with no `AutoModelForCausalLM`
entry, and the transformers `DeepseekV2ForCausalLM` implements only the
latent-attention variant, so the golden reference is the `model_loader` of
`test/deepseek_ocr_reference.py`: an independent PyTorch transcription of
the upstream DeepseekV2 text decoder without latent attention, which reads
the checkpoint directly. The goldens are an FP32 greedy baseline and a BF16
pass teacher-forced along it. The test asserts `result.passed` of
`multi_prompt_logit_validation`. It needs 2 logical NeuronCores at LNC 1 of
one `trn2.48xlarge`. The test registers the architecture in its own process
and fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
pytest contrib/models/deepseek_ocr/test/integration/test_model.py \
    -v -s --timeout=7200
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, and vLLM's view of the factory (a text generation model, not
  a pooling or multimodal model).
- `test_config.py`: the text config of the pinned checkpoint from each config
  form (vLLM's `DeepseekVLV2Config`, a dict, a path and a directory), the
  rejected configurations, the TP degrees, the prefill chunking rule, and
  the pinned revision in the tests and the READMEs.
- `test_weight_mapping.py`: the weight mappings against the checkpoint index
  of the pinned revision: every text tensor maps to one parameter, and only
  the vision tensors stay unmapped.
- `test_tiny_model_cpu.py`: a tiny random checkpoint in the DeepSeek-OCR
  layout with the attention geometry of the checkpoint (3 layers, 8 routed
  experts) on 2 CPU ranks (TP 2). It checks that the shards of the production
  `load_weights` put back together give the checkpoint, that the router gives
  the affinities of the reference gate bit for bit, and that the logits match
  the reference (FP32 and BF16, three-way) for a padded prefill (the padding
  slots of -1 do not reach the last KV block), a two-chunk segmented prefill
  and batch-2 decode steps. The ranks run with one CPU thread each, so the
  test runs the reference gate with the same thread count: the BLAS does not
  promise the same float32 GEMM bits at another thread count, and on some
  hosts the many-thread GEMM sums the gate logits in another order.
- `test_engine_cpu.py`: the tiny checkpoint with the full 129,280-id
  vocabulary and the tokenizer of the pinned checkpoint, served by a vLLM
  `LLM(...)` engine in CPU mode at TP 2 with the logit-test arguments. It
  checks that vLLM serves the checkpoint as a text model, and that the raw
  logits of 4 generated tokens for each of the two test prompts have the
  model's width and match the reference along the generated tokens (FP32 and
  BF16, three-way).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/deepseek_ocr/test/unit -v --timeout=1800
```

Result on the host CPU (vLLM Neuron 0.32.0.1.3.0): 31 passed, 0 failed, 0 skipped.

### Module tests

This folder has no module tests. `test/unit/test_tiny_model_cpu.py` checks the
assembled decoder on the CPU paths of the kernels.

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
| Architecture class | `DeepseekOCRForCausalLM` (the `architectures` field of the checkpoint) |
| Implementation | Text decoder and LM head, BF16 |
| Parallelism | TP 2 at LNC 1 on one `trn2.48xlarge` (5 Q heads and 5 KV heads per rank; every rank holds all 64 experts with half of their intermediate dimension) |
| Context length | `--max-model-len 2048`; the integration test uses two short prompts |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/deepseek_ocr` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, `--no-async-scheduling`, and `logical_nc_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 2 at LNC 1 on one `trn2.48xlarge` is the tested setup. TP 1 (the
  only other degree that the sizes allow) and LNC 2 are untested. Expert
  parallelism is not implemented.
- At LNC 1 the plugin runs the prefill MoE (`moe_cte`, `shard_on_block`) and
  the decode MoE block (`moe_block_tkg`) on their PyTorch fallbacks, because
  those kernels need 2 cores for BF16 weights. The kernel paths of these two
  calls are untested.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers only the two short prompts (plus 16 generated
  tokens). Longer contexts are untested by the logit test: the long-prompt
  serve smoke checks only the generated text of one prompt of 1,280 to 1,472
  tokens. Model lengths above 2048 tokens are untested. The checkpoint's
  `max_position_embeddings` is 8192.
- Image input, and with it OCR, is not implemented: the SAM and CLIP vision
  encoder, the projector and the image separator tensors of the checkpoint
  are not part of this folder.
- Only `/v1/completions` is exercised. The checkpoint's prompt format for
  OCR and `/v1/chat/completions` are untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, decode context-length buckets, LoRA,
  speculative decoding, async scheduling, non-greedy on-device sampling, and
  a dataset accuracy evaluation.
- The offline `LLM(...)` example in Usage was not run as written. The
  integration test builds its engine with the same TP, LNC, lengths and
  buckets, plus the logit-validation arguments and its own registration.
- Other DeepSeek-OCR checkpoints are untested.
