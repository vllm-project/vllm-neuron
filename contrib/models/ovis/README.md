# Contrib Model: Ovis2-1B (Text)

[Ovis2-1B](https://huggingface.co/AIDC-AI/Ovis2-1B) is an image and text model
with an AIMv2 visual tokenizer and a Qwen2 text decoder of 0.5B parameters:
24 layers, hidden size 896, grouped-query attention with 14 query heads and 2
KV heads (head_dim 64) and a QKV bias, RoPE (theta 1,000,000), a SwiGLU MLP of
size 4864, RMSNorm and a 151936-id vocabulary with an LM head tied to the
embedding. This folder serves the **text decoder only** (architecture `Ovis`)
with vLLM on AWS Trainium2 through the `vllm-neuron` plugin, in BF16 with
tensor parallelism: text in, text out. The visual tokenizer is not
implemented, and the model takes no image input. The implementation is in
`src/`, and [src/README.md](src/README.md) describes the architecture, the
padded hidden size and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix and the
> validation report below record exactly what was tested.

The checkpoint is released under the Apache-2.0 license.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/ovis
```

The install adds a `vllm.general_plugins` entry point (`ovis_neuron`) that
registers `Ovis` in every vLLM process (the front end, the engine core and
each Neuron worker), so `vllm serve` and `LLM(...)` with tensor parallelism
find it with no other setup. `pip uninstall vllm-neuron-contrib-ovis` removes
it.

vLLM 0.32.0 ships its own class for `Ovis`, an image and text model. While
this package is installed, its registration replaces that class for the
architecture string, and the behaviour differs from vLLM's class:

- The factory does not implement vLLM's multimodal interface, so vLLM serves
  the checkpoint as a text generation model with no image input, and the
  load skips the visual tokenizer weights (`visual_tokenizer.*` and `vte.*`).
- For a prompt with no image, the checkpoint's own model code
  (`modeling_ovis.py`, `merge_multimodal`) runs the Qwen2 decoder on the
  token embeddings alone. That is the computation of this folder.
- The factory rejects a `neuron_config` `quantization` other than `bf16` and
  an `encoder_neuron_config`, and the model has no LoRA and no pipeline
  parallelism.

### Serve with the OpenAI-compatible server

The configuration below runs on one trn2.48xlarge node at TP 2 and LNC 1
(`"logical_nc_config": 1`, the default of vLLM Neuron 0.32.0.1.3.0, set
explicitly). TP 2 uses 2 of the node's 128 logical NeuronCores; at LNC 1 a
logical NeuronCore is one physical NeuronCore with 12 GiB of HBM, and the
BF16 weights of the text decoder take less than 1 GB per rank. These are the
flags of the serve smoke in the validation report:

```bash
export VLLM_NEURON_BACKEND=neuron_native

vllm serve AIDC-AI/Ovis2-1B \
    --revision 642d0807bf09b89ed52ea97230ceab26c9a6ed2d \
    --host 127.0.0.1 \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 1, "neuron_config": {"num_batched_tokens_buckets": [2048], "num_seqs_buckets": [4]}}'
```

- `--max-model-len 2048` is the model length of the integration test. It is
  below the checkpoint's `max_position_embeddings` (32768), so no
  `VLLM_ALLOW_LONG_MAX_MODEL_LEN` is needed. Model lengths above 2048 are
  untested. The logits are validated only for the two short prompts of the
  integration test (6 and 11 tokens); accuracy at longer prompts is
  untested.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so a prompt
  prefills in one step. The factory rejects a `--max-num-batched-tokens`
  below `--max-model-len` unless `kv_segment_size_buckets` turns segmented
  prefill on, because a prefill chunk would otherwise not attend to the
  earlier chunks of its prompt. `num_batched_tokens_buckets` `[2048]` keeps
  prefill to one 2048-token graph, and `num_seqs_buckets` `[4]` keeps decode
  to one batch-4 graph.
- Prefix caching and asynchronous scheduling are off in every tested run.
- The model needs no `--trust-remote-code`: vLLM reads the `Ovis` config with
  its own config class, and the tokenizer is a Qwen2 tokenizer.
- The first start compiles the graphs, which can take longer than vLLM's
  600 s engine start timeout. Raise it with `VLLM_ENGINE_READY_TIMEOUT_S=5400`,
  and the 600 s compile timeout of one graph with
  `NEURON_LIBTORCH_COMPILATION_TIMEOUT=2400`. The serve smoke of the
  validation report sets both, and `NEURON_LOGICAL_NC_CONFIG=1` to the same
  degree as `logical_nc_config`.

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "AIDC-AI/Ovis2-1B",
        "prompt": "The color of the sky is",
        "max_tokens": 32
    }'
```

### Offline inference with the Python API

With the package installed, nothing else is needed to register the model:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="AIDC-AI/Ovis2-1B",
    revision="642d0807bf09b89ed52ea97230ceab26c9a6ed2d",
    tensor_parallel_size=2,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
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
outputs = llm.generate(["The color of the sky is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

Without the install, register the factory from your own script before you
construct `LLM(...)` (option 1 in [contrib/README.md](../../README.md)), as
`test/integration/test_model.py` does:

```python
from vllm import ModelRegistry

# Your copy of contrib/models/ovis/src/, under whatever name you gave it.
from your_package.factory import Ovis

ModelRegistry.register_model("Ovis", Ovis)
```

That registration reaches vLLM's engine-core and worker processes only
because the offline path starts them with the `fork` start method, the default
for a Python script. Under `VLLM_WORKER_MULTIPROC_METHOD=spawn` a child
re-imports from scratch and resolves vLLM's own `Ovis` class; use the package
install in that case.

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

The matrix is keyed on the Neuron SDK of the container and the vLLM Neuron
plugin version it ran.

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Device results pending (TP 2, LNC 1) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/AIDC-AI/Ovis2-1B>, revision
  `642d0807bf09b89ed52ea97230ceab26c9a6ed2d`. The tests pin this revision.

Other Ovis2 checkpoints (for example `AIDC-AI/Ovis2-2B` to `AIDC-AI/Ovis2-34B`)
also have a Qwen2 decoder, but none was tested; a checkpoint whose head counts
do not divide by the TP size needs another TP size. The config rejects a
decoder other than Qwen2 (older Ovis releases use other decoders), an
activation other than SiLU, a RoPE type other than the default, and a sliding
window. The factory rejects a `neuron_config` `quantization` other than
`bf16` and an `encoder_neuron_config`. The model rejects a tensor parallel
size that does not split the query heads, the KV heads, the MLP size or the
vocabulary evenly; for Ovis2-1B it accepts TP 1 and 2.

## Testing

The tests read the checkpoint from `OVIS2_CHECKPOINT_DIR`, a local snapshot of
the pinned revision. Without it, the integration test downloads the pinned
revision (about 2.5 GB) from the HuggingFace Hub, and the unit tests read
only `config.json` and the safetensors header of the weights.

Every contrib folder has a `test/integration/test_model.py`, so run one model
folder per pytest invocation, or pass `--import-mode=importlib`.

### Integration test

Serves the text decoder through vLLM on Neuron at TP 2 and LNC 1 on one node,
with the offline `LLM(...)` API, and validates the raw logits of 16 decoded
tokens for 2 short text prompts (6 and 11 tokens) against a HuggingFace
reference (an FP32 baseline and a BF16 pass teacher-forced along the FP32
tokens). The reference is `transformers`' `Qwen2ForCausalLM` built from the
checkpoint's `llm_config` with its `llm.*` tensors, because the checkpoint's
own model code is remote code. The test runs two cases, `[1-2048]` (batch 1)
and `[4-2048]` (batch 4, four copies of each prompt), both at a 2048-token
model length; each prompt prefills in one step. The decoder has full causal
attention on every layer (no sliding window, chunked or local attention, and
no ALiBi), so the test has no long-prompt case. The tolerance map is the bf16
dense-golden map of the template (argmax bound 1e-5; top-5 0.03, top-50 0.05,
top-1000 0.08, all 0.09). The test asserts `result.passed` of
`multi_prompt_logit_validation`: every prompt passes the two-way check
against the tolerance map, or the aggregate σ-ratio is at most 1.0, or the
aggregate Bhattacharyya check passes. It needs 2 logical NeuronCores at
LNC 1, which are 2 physical NeuronCores:

```bash
OVIS2_CHECKPOINT_DIR=/path/to/Ovis2-1B \
    pytest contrib/models/ovis/test/integration/test_model.py \
    -v -s --timeout=7200
```

A first run computes the HuggingFace references on the host CPU and compiles
the TP 2 graphs. The test raises `VLLM_ENGINE_READY_TIMEOUT_S`,
`NEURON_LIBTORCH_COMPILATION_TIMEOUT` and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`
unless they are already set. Set `VLLM_NEURON_GOLDEN_CACHE_DIR` to keep the
references for later runs.

### Unit tests (CPU mode)

No Neuron hardware is needed:

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/ovis/test/unit/ -v -s --timeout=3600
```

- `test_registration.py`: the `pyproject.toml` entry point, the lazy and
  idempotent `register()`, and vLLM's view of the factory (a text generation
  model that is not multimodal).
- `test_config.py`: the config parse of the pinned checkpoint from its
  `config.json` and from vLLM's `OvisConfig`, the config rejections, the
  tensor parallel size check, the factory checks (quantization, encoder
  config, chunked prefill without segmented prefill) and the pinned revision.
- `test_weight_mapping.py`: the weight mappings against the tensor names and
  shapes of the pinned checkpoint.
- `test_tiny_model_cpu.py`: a random-weight 2-layer model with the decoder
  geometry of Ovis2-1B at TP 2 on 2 CPU ranks: the weight shards rebuild the
  checkpoint, and the logits match the HF Qwen2 model three-way for a padded
  prefill (write slot -1), a segmented prefill in two chunks, and 3 batch-2
  decode steps.

The CPU run on vLLM Neuron 0.32.0.1.3.0 gives 29 passed, 0 failed.

All test directories reach the implementation through `test/_local_src.py`,
which loads `src/` by file location under the unique module name
`contrib_ovis_src`, so the folder keeps working when it is copied into an
application. `test/ovis_reference.py` holds the shared checkpoint helpers, the
HF reference loader and the tiny checkpoint, and `test/conftest.py` shuts down
the plugin's `MPExecutor` worker pool at the end of the session.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending. This section will record the environment (image,
instance, LNC, TP and versions), the results of the unit tests, of
`test_model_accuracy[1-2048]` and `test_model_accuracy[4-2048]`, the
per-prompt logit tables and the criterion that passed each case, and two
serve smokes with the command under Usage: three short `/v1/completions`
prompts (`max_tokens` 32, `temperature` 0), and one prompt of 1,280 to 1,472
tokens with 512 generated tokens. The long-prompt smoke checks that the
request completes; its output is not compared with a reference.

### Exceptions

- Not implemented: image input (the visual tokenizer), quantized weights,
  LoRA and pipeline parallelism.
- Untested: tensor parallel sizes other than 2 on device, LNC 2, Trn3, other
  vLLM Neuron and Neuron SDK versions, and other checkpoints of the
  architecture.
- Untested: logit accuracy for prompts longer than the two short prompts of
  the integration test (6 and 11 tokens), and model lengths above 2048
  tokens (the checkpoint allows 32768).
- Untested on device: segmented (chunked) prefill (`kv_segment_size_buckets`).
  It runs only in the CPU unit tests on a tiny random-weight model.
- Untested: prefix caching, asynchronous scheduling, non-greedy on-device
  sampling, speculative decoding, the FP8 KV cache and dataset evaluation.
- The integration test packs logits with its own `_full_vocab_generate_fn`
  instead of the plugin's `create_offline_vllm_generate_fn`, because the
  model scores 151936 ids and the tokenizer has 151643 base tokens; see the
  function's docstring. The comparison and the tolerance map are the
  plugin's.
