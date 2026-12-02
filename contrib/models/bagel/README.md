# BAGEL (Text, BAGEL-7B-MoT)

This folder serves the text path of BAGEL with vLLM on AWS Trainium through
the `vllm-neuron` plugin: the language model and the LM head of
`ByteDance-Seed/BAGEL-7B-MoT`, in BF16. The language model is a Qwen2 decoder
with 28 layers, hidden size 3584, GQA attention (28 Q heads, 4 KV heads,
head_dim 128) with a bias on Q, K and V and a per-head RMSNorm on Q and K
before RoPE (`qk_norm`), a SiLU gated MLP of size 18944, RoPE with theta 1e6
and a separate LM head over 152,064 ids. Each layer of the checkpoint has two
sets of weights, one for understanding and one for image generation; text
generation uses the understanding weights. The SigLIP vision tower, the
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
checkpoint's `config.json`, in every vLLM process: the front end, the engine
core and each Neuron worker. `vllm serve` and `LLM(...)` then find the
architecture with no other setup.

vLLM has its own class for `BagelForConditionalGeneration` (its BAGEL model,
which takes image input). This registration replaces it for every checkpoint
with that architecture while the package is installed. The differences from
vLLM's class:

- The model takes text input only. The factory does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal processor for the model
  and serves the checkpoint as a text model.
- The weight loading reads the understanding weights of the language model
  and the LM head. It skips the vision tower (`vit_model.*`), the connector,
  the vision position table and, as vLLM's class does, the generation weights
  (`*_moe_gen`), the VAE and the other image generation tensors.

Both classes apply the per-head QK RMSNorm that `llm_config` sets
(`qk_norm: true`); vLLM's class does so through its Qwen2 model, which reads
`qk_norm` from the config.

The configuration of the tests and of the commands below is tensor
parallelism 4 at LNC 1 on one `trn2.48xlarge`: 4 logical NeuronCores (4
physical NeuronCores) of the 128 logical NeuronCores that the instance has at
LNC 1. 28 Q heads and 4 KV heads give each rank 7 Q heads and 1 KV head. The
BF16 language model and LM head weights are about 3.8 GB per rank, of the
12 GiB of HBM of a logical core at LNC 1. The model length is 2048 tokens,
and a prompt prefills in one step (`--max-num-batched-tokens` equals
`--max-model-len`).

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
  prompt in one step. The factory rejects a `--max-num-batched-tokens`
  smaller than `--max-model-len` unless segmented prefill is on
  (`kv_segment_size_buckets`), because a later chunk would not see the
  earlier ones. Segmented prefill is untested on a device.
- `"logical_nc_config": 1` sets the LNC degree explicitly. It is the default
  of vLLM Neuron 0.32, but a Kubernetes device plugin can set
  `NEURON_LOGICAL_NC_CONFIG=2`.
- `"on_device_sampling_config": {"all_greedy": true}` compiles the greedy
  on-device sampler, the sampler of the integration test. Every request is
  then decoded greedily. Non-greedy sampling is untested.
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
        "model": "ByteDance-Seed/BAGEL-7B-MoT",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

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

- <https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT/tree/5019f57d168e5816e8f3f701b17cc816bb7cf24b>
  — the checkpoint that the tests use, at revision
  `5019f57d168e5816e8f3f701b17cc816bb7cf24b`, which the tests pin. The model
  card's license is Apache 2.0. The model reads `ema.safetensors`, which
  holds the language model; the VAE weights in `ae.safetensors` are not
  used.

Other BAGEL checkpoints are untested. The config and the factory reject a
model type other than `bagel`, an `llm_config` without `qk_norm: true`, tied
embeddings (the model loads the separate `language_model.lm_head.weight`), a
sliding window (`use_sliding_window` true), an activation other than SiLU, a
RoPE type other than `default`, a checkpoint dtype other than BF16, a
quantization other than BF16, an `encoder_neuron_config`, a TP degree that
does not divide the Q heads, the intermediate size or the vocabulary or does
not fit the KV heads (TP 1, 2 and 4 pass these checks), and a chunked prefill
without segmented prefill.

## Testing

The tests load this folder's own code by file location, through
`test/_local_src.py`, so they need neither the repository root on `sys.path`
nor a particular working directory. Every contrib model names its tests after
the template, and pytest's default `prepend` import mode keys a test module on
its basename, so collect one model per invocation, or pass
`--import-mode=importlib`.

The tests read the pinned checkpoint from `BAGEL_CHECKPOINT_DIR` (a local
snapshot of the pinned revision) when it is set, and from the HuggingFace Hub
otherwise.

`test/integration/test_model.py` builds a vLLM engine with `LLM(...)` at TP 4
and LNC 1 and validates its logits against the HF reference of the language
model (the HF `Qwen3ForCausalLM` with the QKV bias, a zero output projection
bias and the understanding tensors of the language model and the LM head),
with two short prompts (6 and 11 tokens) and 16 generated tokens each at a
2048-token model length, batch 1 and batch 4. It asserts `result.passed` of
`multi_prompt_logit_validation`. It needs 4 NeuronCores of one
`trn2.48xlarge`. The test registers the architecture in its own process and
fails early unless `VLLM_WORKER_MULTIPROC_METHOD` is unset or `fork`:

```bash
VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/bagel/test/integration/test_model.py \
    -v -s --timeout=14400
```

### Unit tests (CPU mode)

`test/unit/` runs on one host with no Neuron device:

- `test_registration.py`: the entry point, the lazy and repeatable
  `register()`, vLLM's own multimodal class for the architecture before the
  registration, and vLLM's view of the factory (a text generation model, not
  a pooling or multimodal model).
- `test_config.py`: the text config of the pinned checkpoint from each config
  form (including vLLM's BAGEL config class), the rejected configurations,
  the TP head layout, and the pinned revision in the tests and this README.
- `test_weight_mapping.py`: the weight mappings against the checkpoint index
  of the pinned revision: every understanding tensor of the language model
  and the LM head is read, and no generation, vision or VAE tensor.
- `test_components.py`: the float32-output projection and MLP helpers
  against float64 references on their torch paths, the CTE kernel limits for
  each MLP chunk at TP 4, and the layout helpers.
- `test_tiny_model_cpu.py`: a tiny random checkpoint with the head geometry
  of BAGEL-7B-MoT and the BAGEL key layout on 4 CPU ranks (TP 4). It checks
  that the shards of the production `load_weights` put back together give the
  checkpoint, and that the logits match the HF reference (FP32 and BF16,
  three-way) for a padded prefill, a two-chunk segmented prefill and batch-2
  decode steps.
- `test_engine_cpu.py`: a tiny random checkpoint with the full vocabulary and
  the tokenizer of the pinned checkpoint, served by a vLLM `LLM(...)` engine
  in CPU mode at TP 4 with the logit-test arguments. It checks that vLLM
  serves the checkpoint as a text model, and that the raw logits of 4
  generated tokens for each of the two test prompts match the HF reference
  along the generated tokens (FP32 and BF16, three-way).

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

#### Environment

Device results pending.

#### Results

Device results pending.

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending.

### Model configuration

| Item | Value |
|---|---|
| Architecture class | `BagelForConditionalGeneration` (the `architectures` field of the checkpoint) |
| Implementation | Language model (understanding weights) and LM head, BF16 |
| Parallelism | TP 4 at LNC 1 on one `trn2.48xlarge` (7 Q heads and 1 KV head per rank) |
| Context length | `--max-model-len 2048`; the integration test uses two short prompts (6 and 11 tokens) with 16 generated tokens each; the logit accuracy of longer contexts is untested |
| Prefill | One step per prompt (`--max-num-batched-tokens 2048`) |
| Registration | `pip install -e contrib/models/bagel` (a `vllm.general_plugins` entry point); not in `vllm_neuron/model/registry.py` |
| Model-specific serving args | `--max-num-batched-tokens 2048`, `--no-enable-prefix-caching`, and `logical_nc_config`, `on_device_sampling_config`, `num_batched_tokens_buckets` and `num_seqs_buckets` in `--additional-config` |

### Exceptions

- Only TP 4 at LNC 1 on one `trn2.48xlarge` is the tested setup. TP 1 and
  TP 2, which the model also accepts, and LNC 2 are untested. The CPU unit
  tests build the head geometry of the checkpoint at TP 4 only.
- No Trn3 run, and no run on a vLLM Neuron version other than 0.32.0.1.3.0.
- The logit test covers only the two short prompts (6 and 11 tokens, plus 16
  generated tokens). The accuracy of longer contexts, up to the 2048-token
  model length, is untested. Model lengths above 2048 tokens, up to the
  checkpoint's `max_position_embeddings` of 32768, are untested.
- Image input, image generation and the vision tower are not implemented.
- Only `/v1/completions` is exercised. The chat template of the checkpoint and
  `/v1/chat/completions` are untested.
- Not tested: quantization, the FP8 KV cache, prefix caching, segmented
  (chunked) prefill on a device, decode context-length buckets, LoRA,
  speculative decoding, non-greedy on-device sampling, host sampling
  (`"on_device_sampling_config": null`), and a dataset accuracy evaluation.
- The offline `LLM(...)` example in Usage is not run as written. The
  integration test builds its engine with the same TP, LNC, lengths and
  buckets, plus the logit-validation arguments and its own registration.
- Other BAGEL checkpoints are untested.
