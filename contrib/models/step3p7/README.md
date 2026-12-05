# Step-3.7-Flash (stepfun-ai/Step-3.7-Flash, text decoder)

Serve the text decoder of Step-3.7-Flash (`stepfun-ai/Step-3.7-Flash`,
architecture `Step3p7ForConditionalGeneration`) with vLLM on AWS Trainium
through the `vllm-neuron` plugin: 45 decoder layers with mixed full and
sliding-window attention, a 288-expert MoE and the LM head, in BF16. The
vision tower and the vision projector are not implemented, so the model takes
text in and gives text out. The implementation is in `src/`, and
`src/README.md` describes the architecture, the parallel layout, the kernels
and the per-feature status.

> **Note:** Contrib models are community contributions and may have limited
> testing or performance optimization compared to the officially-supported
> models under `vllm_neuron/model/`. The compatibility matrix below records
> exactly what was tested.

## Usage

Install `vllm-neuron` in your Neuron environment (see the top-level
`README.md`), then install this folder:

```bash
pip install -e contrib/models/step3p7
```

The install makes `src/` importable as the `step3p7_neuron` package and adds
a `vllm.general_plugins` entry point (`src/plugin.py`) that registers
`Step3p7ForConditionalGeneration` in every vLLM process. `vllm serve` and
`LLM(...)` then find the architecture with no other setup.
`pip uninstall vllm-neuron-contrib-step3p7` removes the registration.

vLLM 0.32.0 ships its own multimodal `Step3p7ForConditionalGeneration` (image
and text input). The install replaces that registry entry with the Neuron
class in this folder, which differs from vLLM's class in these ways:

- It serves the text decoder only. The class does not implement vLLM's
  multimodal interface, so vLLM creates no multimodal config, a request with
  an image is not accepted, and the weight loading skips the vision tensors.
- It runs the BF16 checkpoint in BF16 only and rejects quantized checkpoints.
- It does not use the multi-token prediction (MTP) layers of the checkpoint,
  and it has no speculative decoding, no LoRA and no `inputs_embeds` input.
- It splits the TP group into replicas of a 4-rank attention sub-group and
  shards the routed experts over the replicas inside the model (see
  `src/README.md`), so the serve command has no `--enable-expert-parallel`.

The top-level config class of the checkpoint is remote code
(`configuration_step3p7.py`), so the commands below pass
`--trust-remote-code`; the checkpoint's modeling code is not used. Without it,
transformers 5.17 builds its own `Step3p7Config`, whose text config has
per-layer head counts, and vLLM stops when it reads `num_attention_heads`
from it.

### Serve with the OpenAI-compatible server

These flags match the setup of the integration test. `--host 127.0.0.1` keeps
the server local to the host; it listens on port 8000. The first start loads
about 400 GB of BF16 weights and compiles the Neuron graphs, which takes
longer than the vLLM default of 600 s, so the commands raise the time limits
and set the LNC degree in the environment as well:

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=14400
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
vllm serve stepfun-ai/Step-3.7-Flash \
    --host 127.0.0.1 \
    --revision 5f6244077ac62e04eec3f320501ff8c2b293373a \
    --trust-remote-code \
    --tensor-parallel-size 64 \
    --dtype bfloat16 \
    --max-model-len 2048 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 4 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --additional-config '{"logical_nc_config": 2, "neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_buckets": [2048], "num_seqs_buckets": [1, 4]}}'
```

Then send a request:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "stepfun-ai/Step-3.7-Flash",
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0
    }'
```

Model-specific serving arguments:

- `--tensor-parallel-size 64` at LNC 2 uses all 64 logical NeuronCores of a
  `trn2.48xlarge`. The model splits the 64 ranks into 16 replicas of a 4-rank
  sub-group: each rank holds 16 (full-attention layers) or 24 (sliding-window
  layers) of the 64 or 96 Q heads, 2 of the 8 KV heads, and 18 of the 288
  routed experts. `num_attention_heads` (64) divides by 64, so vLLM accepts
  the TP degree.
- `"logical_nc_config": 2` gives each rank 24 GiB of HBM; the BF16 weights of
  a rank come to about 9 GB (computed from the shard shapes). At LNC 1, the default of vLLM Neuron 0.32.0.1.3.0, the
  plugin runs the prefill MoE kernel in its torch fallback; LNC 1 is untested.
- `--trust-remote-code` loads the config class of the checkpoint (see above).
- `--dtype bfloat16`: the model computes in BF16, with the norms, the router
  and the partial sums of the dense layers in FP32. The router precision
  follows the checkpoint config (`need_fp32_gate`) and its own modeling code.
- `--max-num-batched-tokens 2048` equals `--max-model-len`, so each prompt
  prefills in one step. The factory rejects a smaller value unless segmented
  prefill (`kv_segment_size_buckets`) is set. Model lengths above 2,048 (the
  checkpoint config allows 262,144) are untested.
- `num_batched_tokens_buckets` `[2048]` and `num_seqs_buckets` `[1, 4]` limit
  the compile to one prefill graph and two decode graphs.
- `all_greedy` makes every request greedy, whatever its `temperature`.
  Sampled decoding, asynchronous scheduling and prefix caching are untested.
- `--revision` pins the config and the tokenizer. The vLLM Neuron weight
  loader reads the safetensors files of a Hub id from the default branch, so
  to serve the weights of the pinned revision, download that revision and pass
  its local directory as the model.

### Offline inference with the Python API

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="stepfun-ai/Step-3.7-Flash",
    revision="5f6244077ac62e04eec3f320501ff8c2b293373a",
    trust_remote_code=True,
    tensor_parallel_size=64,
    dtype="bfloat16",
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    async_scheduling=False,
    additional_config={
        "logical_nc_config": 2,
        "neuron_config": {
            "on_device_sampling_config": {"all_greedy": True},
            "num_batched_tokens_buckets": [2048],
            "num_seqs_buckets": [1, 4],
        },
    },
)

sampling_params = SamplingParams(temperature=0.0, max_tokens=32)
outputs = llm.generate(["The capital of France is"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

To iterate without Neuron hardware, run in CPU mode by setting
`VLLM_NEURON_CPU_MODE=1`. See the top-level `README.md` for the
`VLLM_NEURON_*` environment variables.

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM Neuron 0.32.0.1.3.0) | 2.33 and earlier |
| ---------------------- | ------------------------------- | ---------------- |
| Trn3 | Not tested | Not tested |
| Trn2 | Device results pending (TP 64, LNC 2) | Not tested |

The code in this folder targets vLLM Neuron 0.32.0.1.3.0 only. Everything
outside the tested cell is untested, not known-broken.

## Example Checkpoints

- <https://huggingface.co/stepfun-ai/Step-3.7-Flash>, revision
  `5f6244077ac62e04eec3f320501ff8c2b293373a`, which the tests pin (set
  `STEP3P7_CHECKPOINT_DIR` to a local snapshot of it to skip the download).
  BF16 weights, about 403 GB with the MTP layers and the vision tower. The Hub
  lists its license as Apache-2.0.

Other `Step3p7ForConditionalGeneration` checkpoints were not run. The factory
rejects a `quantization_config`, a `quantization` other than `"bf16"` in
`neuron_config`, a model dtype other than BF16, attention sinks
(`sink: true`), a config without the head-wise attention gate or the router
bias, a router activation other than sigmoid, a config without the
zero-centered norms or the QK norm, tied embeddings, attention data
parallelism, and a `max_num_batched_tokens` below `max_model_len` without
segmented prefill. The model rejects a layout whose `tp_sub` does not divide
the Q and KV head counts, an `ep_degree` that does not divide the expert count
or is not a power of 2, speculative decoding and `inputs_embeds`.

## Testing

Run each command from the repository root. Every contrib folder has a
`test/integration/test_model.py`, so collect one model folder for each pytest
run (or pass `--import-mode=importlib`).

The integration test serves the model through vLLM on Neuron and validates
its logits against a HuggingFace reference. It needs one `trn2.48xlarge` and
sets TP 64 and `logical_nc_config` 2 itself:

```bash
NEURON_LOGICAL_NC_CONFIG=2 VLLM_ENGINE_READY_TIMEOUT_S=14400 \
NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
    pytest contrib/models/step3p7/test/integration/test_model.py \
    -v -s --timeout=28800
```

transformers 5.17 has the Step-3.7-Flash model, so
`test/helpers/reference.py` builds its text model (`Step3p7TextModel`) with
eager attention from the `text_config` of the checkpoint, loads the
checkpoint into it and adds the untied `lm_head`; the remote code of the
checkpoint is not used for the reference. The router weight and bias stay in
FP32 in both reference passes, as `need_fp32_gate` specifies. The reference
runs on the host CPU: the FP32 pass needs about 790 GB of host memory, and the
BF16 pass runs after it frees that memory. Set `VLLM_NEURON_GOLDEN_CACHE_DIR`
to keep the reference logits between runs.

The test does not need the `pip install`: it registers the factory from the
test process, and vLLM's engine-core and worker processes inherit that
registration through the default `fork` start method. It fails early when
`VLLM_WORKER_MULTIPROC_METHOD` is set to another method.

The test has two cases, `test_model_accuracy[1-2048]` and
`test_model_accuracy[4-2048]` (batch 1 and batch 4, 2,048-token model length).
Each case validates 16 decoded tokens for three prompts:
`"The color of the sky is"`,
`"A short summary of the history of the printing press:"`, and a 718-token
prose prompt (`LONG_PROMPT`; the test checks that it has 650 to 800 tokens).
The test tokenizes with the checkpoint's `tokenizer.json` as it is
(`TokenizersBackend`, as the vLLM engine does for this model type) and checks
that every prompt decodes back to its text.
Only the long prompt crosses the 512-token sliding window of 33 of the 45
layers, in the prefill and in every decode step. With the template tolerance
map (K5 0.03, K50 0.05, K1000 0.08, All 0.09, atol 1e-5), the test asserts
`result.passed`: every prompt passes its two-way check, or the aggregate sigma
ratio is at most 1.0, or the aggregate Bhattacharyya check passes.

### Unit tests (CPU mode)

`test/unit/` needs no Neuron hardware and no Step-3.7-Flash weights. The tests
rebuild the published `config.json` (`test/helpers/tiny.py`) and write a
seeded 5-layer checkpoint in the layout of the published one: a top-level
multimodal config with the text config nested in it, two full-attention
layers with partial RoPE and llama3 scaling, three sliding-window layers with
a 16-token window and 24 Q heads (16 in the full layers), two dense layers, three MoE layers with
stacked expert tensors, a BF16 router weight and an FP32 router bias, SwiGLU
clamps, one MTP layer and a vision shard. The tiny checkpoint gets a remote
config module that builds the config the way the published one does (raw
field names, untrimmed per-layer lists, a vision config object).

```bash
VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \
    pytest contrib/models/step3p7/test/unit/ -v
```

- `test_registration.py` (6 tests): the entry point, the lazy `register()`,
  the text-only interface of the registered class, the factory guards, the
  chunked-prefill guard, and the imports of `src/` (shared plugin modules
  only).
- `test_config.py` (5 tests): the published config in its raw, remote-code and
  transformers forms, layer by layer (including the llama3 scaling of the
  full-attention layers); vLLM's config load with `trust_remote_code`, and its
  stop on the transformers config without it; the TP 64 layout; the
  checkpoint key mappings.
- `test_components.py` (15 tests): the zero-centered RMSNorm, the RoPE
  frequencies, the permuted partial RoPE, the router, the SwiGLU clamps, the
  dense MLP and the MoE block against transformers, the TP 64 expert shards,
  and the KV write of a padding slot.
- `test_tiny_engine.py` (1 test): the tiny checkpoint through `LLM(...)` at
  TP 8 with `trust_remote_code` and the default layout of the model, as in
  the serving setup (2 replicas of a 4-rank sub-group, 2 KV heads per rank as
  at TP 64): `load_weights`, prefill, batched decode past the
  window, greedy on-device sampling and raw logits, against transformers in
  FP32 and BF16.

CPU mode runs the PyTorch paths, so these tests check the model code, the
checkpoint layout and the tensor and expert split, not the NKI kernels. All
tests load `src/` through `test/_local_src.py` under the module name
`contrib_step3p7_src`, so the folder keeps working when it is copied into an
application; `test/conftest.py` shuts down the plugin's worker pool at the end
of the session.

### Optional: module tests

This folder has no `test/module/` tests; `test_components.py` checks the
components against the transformers modules on CPU.

## Validation report

### vLLM Neuron 0.32.0.1.3.0

Device results pending.

#### Environment

| Image | Instance | LNC | TP | vLLM | vllm-neuron | torch | transformers | neuronx-cc |
|---|---|---|---|---|---|---|---|---|
| `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (Neuron SDK 2.34) | 1 × `trn2.48xlarge` | 2 (`"logical_nc_config": 2`) | 64 | 0.32.0 | 0.32.0.1.3.0 | pending | 5.17.0 | pending |

Checkpoint: `stepfun-ai/Step-3.7-Flash` at the pinned revision
`5f6244077ac62e04eec3f320501ff8c2b293373a`.

#### Results

| Test | Configuration | Result |
|---|---|---|
| CPU unit tests, `test/unit/` | `VLLM_NEURON_CPU_MODE=1` | pending |
| `test_model_accuracy[1-2048]` | TP 64, LNC 2, BF16, batch 1, model length 2,048, single-step prefill, 3 prompts (7, 12 and 718 tokens) × 16 greedy tokens | Device results pending |
| `test_model_accuracy[4-2048]` | The same, batch 4 (each prompt in all 4 rows) | Device results pending |
| `vllm serve` smoke | The serve command under Usage; `/v1/completions`, `temperature` 0, `max_tokens` 32 | Device results pending |

#### Logit validation

Device results pending.

#### Serve smoke

Device results pending. The smoke sends `The capital of France is`,
`1, 2, 3, 4, 5,` and `def fibonacci(n):` to `/v1/completions` with
`temperature` 0 and `max_tokens` 32.

### Exceptions

- **Not tested on device:** other TP and `ep_degree` values, LNC 1, more than
  one node, Trn3, and vLLM Neuron versions other than 0.32.0.1.3.0.
- **Context and batch:** logits are validated up to a 718-token prompt at batch
  1 and 4 and a 2,048-token model length (the config allows 262,144).
- **Not implemented:** image input (the vision tower and the projector).
- **Not supported:** quantized checkpoints and speculative decoding (both
  rejected), the MTP layers (not loaded), LoRA and `inputs_embeds`.
- **Not tested:** the FP8 KV cache, prefix caching, chunked and segmented
  prefill, non-greedy sampling and asynchronous scheduling.
- **No dataset evaluation and no performance figures.** The serve outputs are
  not compared with a reference.
- **Not run:** other `Step3p7ForConditionalGeneration` checkpoints, and the
  `LLM(...)` example as written (the integration test uses the same
  parallelism, length and LNC).
